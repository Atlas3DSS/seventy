#include "common.cuh"

#include <type_traits>

/*
 * Hyper-connections (Qwen4-Exp): the residual is hc streams of `hidden` values per token, FP32 [rows, hc * hidden].
 * Around the two products of a hyper-connection (seventy.model.qwen4_exp.HyperConnection, through
 * seventy_dense_gemm), these kernels do the rest:
 *
 * seventy_hc_norm: n = rms_norm of each stream (group of `hidden` values) times weight (already 1 + w), FP16 out.
 * seventy_hc_act: from d = [down(n) | inject(n)] FP32 [rows, rank + hc]: s = silu(d[:rank] / hc) as FP16 [rows,
 *   rank], and the injection weights 2 sigmoid(d[rank:] / hc) as FP32 [rows, hc] (with hc_inject 0: none).
 * seventy_hc_combine: the block input x[t, j] = mean over streams i of sigmoid(u[t, i * hidden + j]) *
 *   n[t, i * hidden + j], FP16 [rows, hidden], from u = up(s) FP32 [rows, hc * hidden].
 * seventy_hc_inject: h[t, i * hidden + j] += y[t, j] * w[t, i] for a block output y FP16 [rows, hidden].
 *
 * For 1 to 8 rows seventy_hc_down and seventy_hc_up_combine do all of it in two launches, with FP32 activations
 * (the norm folds into the first product), FP16 row-major weights and FP32 sums.
 */

namespace seventy {
namespace {

__global__ void __launch_bounds__(256) hc_norm_kernel(half *out, const float *h, const float *weight, int hc,
                                                     int hidden, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x / hc, g = blockIdx.x % hc;
  const float *src = h + (static_cast<int64_t>(row) * hc + g) * hidden;
  float ss = 0.0f;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) ss += src[j] * src[j];
  ss = block_sum(ss, scratch);
  const float inv = rsqrtf(ss / hidden + eps);
  half *dst = out + (static_cast<int64_t>(row) * hc + g) * hidden;
  const float *w = weight + static_cast<int64_t>(g) * hidden;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) dst[j] = __float2half_rn(src[j] * inv * w[j]);
}

__global__ void hc_act_kernel(half *s, float *inject, const float *d, int rows, int rank, int hc, int ld,
                              int with_inject) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = rank + (with_inject ? hc : 0);
  if (i >= rows * width) return;
  const int t = i / width, c = i % width;
  const float v = d[static_cast<int64_t>(t) * ld + c] / hc;
  if (c < rank) {
    s[static_cast<int64_t>(t) * rank + c] = __float2half_rn(v / (1.0f + expf(-v)));
  } else {
    inject[static_cast<int64_t>(t) * hc + (c - rank)] = 2.0f / (1.0f + expf(-v));
  }
}

__global__ void hc_combine_kernel(half *x, const float *u, const half *n, int rows, int hc, int hidden) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * hidden) return;
  const int t = i / hidden, j = i % hidden;
  float acc = 0.0f;
  for (int g = 0; g < hc; ++g) {
    const int64_t at = (static_cast<int64_t>(t) * hc + g) * hidden + j;
    acc += __half2float(n[at]) / (1.0f + expf(-u[at]));
  }
  x[i] = __float2half_rn(acc / hc);
}

__global__ void hc_inject_kernel(float *h, const half *y, const float *w, int rows, int hc, int hidden) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(rows) * hc * hidden) return;
  const int j = static_cast<int>(i % hidden);
  const int64_t tg = i / hidden;
  const int t = static_cast<int>(tg / hc), g = static_cast<int>(tg % hc);
  h[i] += __half2float(y[static_cast<int64_t>(t) * hidden + j]) * w[static_cast<int64_t>(t) * hc + g];
}


/*
 * The sums of 8 independent values across a warp at once: in each lane, the total of value (lane >> 2) & 7. The same
 * additions as a butterfly per value, with 4 + 2 + 1 + 1 + 1 shuffles instead of 40. From Strata's warp_sum8
 * (github.com/Niko1221/Strata, engine/src/kernels/cuda/fused_gr.cu, MIT License).
 */
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
  const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
  float b[4], c[2];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
    b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
    c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
  float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  d += __shfl_xor_sync(0xffffffffu, d, 2);
  d += __shfl_xor_sync(0xffffffffu, d, 1);
  return d;
}

/*
 * hc_down_kernel (1 to 8 rows, R): the norm, the first product and the act step of a hyper-connection in one launch,
 * in FP32 (the activations are never rounded to FP16), after Strata's gr_down_staged_kernel (github.com/Niko1221/
 * Strata, engine/src/kernels/cuda/fused_gr.cu, MIT License): warp w of block b takes the whole weight row c = 8 b + w
 * of first (FP16, row-major [c_used, k]; the last block's rows are the injection rows), the block stages the streams h
 * FP32 [R, k] times the norm weight in tiles of T values (half a stream: T = 1280 for a hidden size of 2560, 1024
 * for 2048; hc_tile) in two shared-memory buffers (the
 * next tile's loads in flight in registers, Volta has no cp.async; float4 planes as Strata's stage_htile), and each
 * lane takes 5 runs of 8 values per tile with the next tile's weights already loaded. Since the stream scale rs =
 * rsqrt(mean square + eps) is one number per row and stream, the warp keeps one dot product per stream and the
 * block the sums of squares of the staged values; at the end d = sum over streams of rs times the dot products, and
 * lane t writes s = silu(d / hc) FP32 [R, rank] or inject = 2 sigmoid(d / hc) FP32 [R, hc] (block 0 also rs FP32
 * [R, hc]).
 */
constexpr int kHcTileWide = 1280;
constexpr int kHcTileNarrow = 1024;
constexpr int kHcMaxRows = 8;
constexpr int kHcMaxStreams = 8;
constexpr int kHcMaxTiles = 16;

template <int R, int T>
__global__ void __launch_bounds__(256) hc_down_kernel(float *rs_out, float *s, float *inject, const float *h,
                                                      const float *norm, const half *first, int k, int hidden,
                                                      int c_used, int rank, int hc, float eps) {
  constexpr int kRuns = T / 256;
  extern __shared__ __align__(16) float4 hbuf[];
  __shared__ float ssw[kHcMaxTiles][R][8];
  __shared__ float dots[8][kHcMaxStreams][R];
  __shared__ float rs_s[R][kHcMaxStreams];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x * 8 + warp;
  const bool active = row < c_used;
  const uint4 *w4 = reinterpret_cast<const uint4 *>(first + static_cast<int64_t>(active ? row : 0) * k);
  const int tiles = k / T, tps = hidden / T;
  constexpr int kQ4 = T / 4;
  constexpr int kPer = (kQ4 + 255) / 256;
  float4 xr[R][kPer], gr[kPer];
  auto load_tile = [&](int tile) {
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
      const int s4 = tid + 256 * m;
      if (s4 < kQ4) {
        gr[m] = __ldg(reinterpret_cast<const float4 *>(norm + tile * T) + s4);
#pragma unroll
        for (int t = 0; t < R; ++t)
          xr[t][m] = __ldg(reinterpret_cast<const float4 *>(h + static_cast<int64_t>(t) * k + tile * T) + s4);
      }
    }
  };
  auto store_tile = [&](int tile, float4 *buf) {
    float sq[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) sq[t] = 0.0f;
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
      const int s4 = tid + 256 * m;
      if (s4 < kQ4) {
#pragma unroll
        for (int t = 0; t < R; ++t) {
          const float4 r = xr[t][m], g = gr[m];
          sq[t] = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sq[t]))));
          buf[t * kQ4 + (s4 & 1) * (kQ4 / 2) + (s4 >> 1)] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
      }
    }
    const float tot = warp_sum8(sq, lane);
    const int tt = (lane >> 2) & 7;
    if ((lane & 3) == 0 && tt < R) ssw[tile][tt][warp] = tot;
  };
  uint4 wv[kRuns], wn[kRuns];
#pragma unroll
  for (int q = 0; q < kRuns; ++q) wv[q] = active ? __ldg(w4 + lane + 32 * q) : make_uint4(0, 0, 0, 0);
  load_tile(0);
  store_tile(0, hbuf);
  if (tiles > 1) {
    load_tile(1);
    store_tile(1, hbuf + R * kQ4);
  }
  float acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    if (tile + 2 < tiles) load_tile(tile + 2);
    if (active && tile + 1 < tiles) {
#pragma unroll
      for (int q = 0; q < kRuns; ++q) wn[q] = __ldg(w4 + (tile + 1) * (T / 8) + lane + 32 * q);
    }
    __syncthreads();
    const float4 *cur = hbuf + (tile & 1) * R * kQ4;
#pragma unroll
    for (int q = 0; q < kRuns; ++q) {
      const int j = lane + 32 * q;
      const half2 *hw = reinterpret_cast<const half2 *>(&wv[q]);
      float w[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(hw[i]);
        w[2 * i] = f.x;
        w[2 * i + 1] = f.y;
      }
#pragma unroll
      for (int t = 0; t < R; ++t) {
        const float4 x0 = cur[t * kQ4 + j], x1 = cur[t * kQ4 + kQ4 / 2 + j];
        float a = acc[t];
        a = fmaf(w[0], x0.x, a);
        a = fmaf(w[1], x0.y, a);
        a = fmaf(w[2], x0.z, a);
        a = fmaf(w[3], x0.w, a);
        a = fmaf(w[4], x1.x, a);
        a = fmaf(w[5], x1.y, a);
        a = fmaf(w[6], x1.z, a);
        a = fmaf(w[7], x1.w, a);
        acc[t] = a;
      }
    }
    if ((tile + 1) % tps == 0) {
      const float tot = warp_sum8(acc, lane);
      const int tt = (lane >> 2) & 7;
      if ((lane & 3) == 0 && tt < R) dots[warp][tile / tps][tt] = tot;
#pragma unroll
      for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    }
    __syncthreads();
    if (tile + 2 < tiles) store_tile(tile + 2, hbuf + (tile & 1) * R * kQ4);
    if (tile + 1 < tiles) {
#pragma unroll
      for (int q = 0; q < kRuns; ++q) wv[q] = wn[q];
    }
  }
  __syncthreads();
  if (tid < R * hc) {
    const int t = tid / hc, g = tid % hc;
    float ss = 0.0f;
    for (int tile = g * tps; tile < (g + 1) * tps; ++tile)
#pragma unroll
      for (int w = 0; w < 8; ++w) ss += ssw[tile][t][w];
    const float rs = rsqrtf(ss / hidden + eps);
    rs_s[t][g] = rs;
    if (blockIdx.x == 0) rs_out[t * hc + g] = rs;
  }
  __syncthreads();
  if (!active || lane >= R) return;
  const int t = lane;
  float d = 0.0f;
  for (int g = 0; g < hc; ++g) d = fmaf(rs_s[t][g], dots[warp][g][t], d);
  const float v = d / hc;
  if (row < rank)
    s[static_cast<int64_t>(t) * rank + row] = v / (1.0f + expf(-v));
  else
    inject[static_cast<int64_t>(t) * hc + (row - rank)] = 2.0f / (1.0f + expf(-v));
}

/*
 * hc_down_split_kernel (1 to 8 rows, R): hc_down with each weight row cut into slices of T values, for more
 * blocks than rows / 8 (41 blocks of 8 rows leave half of the SMs idle): block (g, z) takes rows 8 g .. 8 g + 7 over
 * slice z, stages h times the norm weight of the slice (FP32) and the sums of squares of the slice, and writes the
 * slice's dot products and sums of squares to the workspace (dot_part [groups][slices][8][8], ss_part
 * [groups][slices][8]). The last block of each row group (counters[g], back to 0 after) adds them up in slice order:
 * rs = rsqrt(sum of squares of the stream / hidden + eps), d = sum over streams of rs times the dots of its slices,
 * and writes s, inject and (group 0) rs as hc_down does.
 */
template <int R, int T>
__global__ void __launch_bounds__(128) hc_down_split_kernel(float *rs_out, float *s, float *inject, const float *h,
                                                            const float *norm, const half *first, int k, int hidden,
                                                            int c_used, int rank, int hc, float eps, float *dot_part,
                                                            float *ss_part, int *counters) {
  constexpr int kRuns = T / 256;
  constexpr int kQ4 = T / 4;
  __shared__ float rs_s[R][kHcMaxStreams];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grp = blockIdx.x, z = blockIdx.y, slices = gridDim.y;
  const int row0 = grp * 8 + 2 * warp;
  const int k0 = z * T;
  uint4 wv[2][kRuns];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const bool on = row0 + u < c_used;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(first + static_cast<int64_t>(on ? row0 + u : 0) * k + k0);
#pragma unroll
    for (int q = 0; q < kRuns; ++q) wv[u][q] = on ? __ldg(w4 + lane + 32 * q) : make_uint4(0, 0, 0, 0);
  }
  float acc[2][8], sq[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) acc[0][t] = acc[1][t] = sq[t] = 0.0f;
  const float4 *hn = reinterpret_cast<const float4 *>(norm + k0);
#pragma unroll
  for (int q = 0; q < kRuns; ++q) {
    const int j = lane + 32 * q;
    const float4 g0 = __ldg(hn + 2 * j), g1 = __ldg(hn + 2 * j + 1);
    float w[2][8];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const half2 *hw = reinterpret_cast<const half2 *>(&wv[u][q]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(hw[i]);
        w[u][2 * i] = f.x;
        w[u][2 * i + 1] = f.y;
      }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
      const float4 *ht = reinterpret_cast<const float4 *>(h + static_cast<int64_t>(t) * k + k0);
      const float4 r0 = __ldg(ht + 2 * j), r1 = __ldg(ht + 2 * j + 1);
      sq[t] = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, sq[t]))));
      sq[t] = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq[t]))));
      const float x[8] = {r0.x * g0.x, r0.y * g0.y, r0.z * g0.z, r0.w * g0.w,
                          r1.x * g1.x, r1.y * g1.y, r1.z * g1.z, r1.w * g1.w};
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        float a = acc[u][t];
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaf(w[u][i], x[i], a);
        acc[u][t] = a;
      }
    }
  }
  const int tt = (lane >> 2) & 7;
  const int64_t cell = static_cast<int64_t>(grp) * slices + z;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const float dot = warp_sum8(acc[u], lane);
    if ((lane & 3) == 0 && tt < R) dot_part[cell * 64 + tt * 8 + 2 * warp + u] = dot;
  }
  {
    const float tot = warp_sum8(sq, lane);
    if (warp == 0 && (lane & 3) == 0 && tt < R) ss_part[cell * 8 + tt] = tot;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(counters + grp, 1) == slices - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int per = hidden / T;
  const int64_t base = static_cast<int64_t>(grp) * slices;
  if (tid < R * hc) {
    const int t = tid / hc, g = tid % hc;
    float ss = 0.0f;
    for (int zz = g * per; zz < (g + 1) * per; ++zz) ss += __ldcg(ss_part + (base + zz) * 8 + t);
    const float r = rsqrtf(ss / hidden + eps);
    rs_s[t][g] = r;
    if (grp == 0) rs_out[t * hc + g] = r;
  }
  __syncthreads();
  if (tid < 8 * R) {
    const int w = tid & 7, t = tid >> 3, c = grp * 8 + w;
    if (c < c_used) {
      float d = 0.0f;
      for (int g = 0; g < hc; ++g) {
        float part = 0.0f;
        for (int zz = g * per; zz < (g + 1) * per; ++zz) part += __ldcg(dot_part + (base + zz) * 64 + t * 8 + w);
        d = fmaf(rs_s[t][g], part, d);
      }
      const float v = d / hc;
      if (c < rank)
        s[static_cast<int64_t>(t) * rank + c] = v / (1.0f + expf(-v));
      else
        inject[static_cast<int64_t>(t) * hc + (c - rank)] = 2.0f / (1.0f + expf(-v));
    }
  }
  if (tid == 0) counters[grp] = 0;
}

constexpr int kUpStreams = 4;

template <int R>
__global__ void __launch_bounds__(128) hc_up_combine_kernel(half *x, const float *s, const half *up, const float *h,
                                                            const float *norm, const float *rs, int rank, int hc,
                                                            int hidden) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * (blockDim.x >> 5) + warp;
  if (j >= hidden) return;
  constexpr int kPairs = 5;
  float2 sv[R][kPairs];
#pragma unroll
  for (int t = 0; t < R; ++t)
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      sv[t][i] = r < rank ? *reinterpret_cast<const float2 *>(s + static_cast<int64_t>(t) * rank + r)
                          : make_float2(0.0f, 0.0f);
    }
  const int tt = (lane >> 2) & 7;
  const bool own = (lane & 3) == 0 && tt < R;
  float out = 0.0f;
  __half2 wq[kUpStreams][kPairs];
#pragma unroll
  for (int g = 0; g < kUpStreams; ++g)
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      wq[g][i] = g < hc && r < rank
                     ? __ldg(reinterpret_cast<const __half2 *>(up + static_cast<int64_t>(g * hidden + j) * rank + r))
                     : __float2half2_rn(0.0f);
    }
#pragma unroll
  for (int g = 0; g < kUpStreams; ++g) {
    if (g >= hc) break;
    const int row = g * hidden + j;
    float2 w[kPairs];
#pragma unroll
    for (int i = 0; i < kPairs; ++i) w[i] = __half22float2(wq[g][i]);
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      acc[t] = 0.0f;
      if (t < R) {
#pragma unroll
        for (int i = 0; i < kPairs; ++i)
          acc[t] = fmaf(w[i].x, sv[t < R ? t : 0][i].x, fmaf(w[i].y, sv[t < R ? t : 0][i].y, acc[t]));
      }
    }
    const float u = warp_sum8(acc, lane);
    if (own) {
      const float n = h[(static_cast<int64_t>(tt) * hc + g) * hidden + j] * rs[tt * hc + g] * norm[row];
      out += n / (1.0f + expf(-u));
    }
  }
  if (own) x[static_cast<int64_t>(tt) * hidden + j] = __float2half_rn(out / hc);
}

template <class Fn>
bool hc_rows(int rows, Fn &&f) {
  switch (rows) {
    case 1: f(std::integral_constant<int, 1>{}); return true;
    case 2: f(std::integral_constant<int, 2>{}); return true;
    case 3: f(std::integral_constant<int, 3>{}); return true;
    case 4: f(std::integral_constant<int, 4>{}); return true;
    case 5: f(std::integral_constant<int, 5>{}); return true;
    case 6: f(std::integral_constant<int, 6>{}); return true;
    case 7: f(std::integral_constant<int, 7>{}); return true;
    case 8: f(std::integral_constant<int, 8>{}); return true;
    default: return false;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_hc_norm(void *out, const float *h, const float *weight, int rows, int hc, int hidden,
                                float eps, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || h == nullptr || weight == nullptr || rows < 0 || hc < 1 || hidden < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  hc_norm_kernel<<<rows * hc, 256, 0, stream>>>(static_cast<half *>(out), h, weight, hc, hidden, eps);
  return launch_status();
}

SEVENTY_API int seventy_hc_act(void *s, float *inject, const float *d, int rows, int rank, int hc, int ld,
                               cudaStream_t stream) {
  using namespace seventy;
  if (s == nullptr || d == nullptr || rows < 0 || rank < 1 || hc < 1 || ld < rank) return SEVENTY_ERR_INVALID_ARGUMENT;
  const int width = rank + (inject != nullptr ? hc : 0);
  if (rows == 0) return SEVENTY_OK;
  hc_act_kernel<<<(rows * width + 255) / 256, 256, 0, stream>>>(static_cast<half *>(s), inject, d, rows, rank, hc,
                                                                 ld, inject != nullptr);
  return launch_status();
}

SEVENTY_API int seventy_hc_combine(void *x, const float *u, const void *n, int rows, int hc, int hidden,
                                   cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || u == nullptr || n == nullptr || rows < 0 || hc < 1 || hidden < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  hc_combine_kernel<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(static_cast<half *>(x), u,
                                                                      static_cast<const half *>(n), rows, hc, hidden);
  return launch_status();
}

SEVENTY_API int seventy_hc_inject(float *h, const void *y, const float *w, int rows, int hc, int hidden,
                                  cudaStream_t stream) {
  using namespace seventy;
  if (h == nullptr || y == nullptr || w == nullptr || rows < 0 || hc < 1 || hidden < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int64_t total = static_cast<int64_t>(rows) * hc * hidden;
  if (total == 0) return SEVENTY_OK;
  hc_inject_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(h, static_cast<const half *>(y), w,
                                                                                    rows, hc, hidden);
  return launch_status();
}

/* The tile of the hc_down kernels for a hidden size: 1280 values when it divides it, else 1024; 0 when neither
   does. */
static int hc_tile(int hidden) {
  using namespace seventy;
  return hidden % kHcTileWide == 0 ? kHcTileWide : hidden % kHcTileNarrow == 0 ? kHcTileNarrow : 0;
}

template <class F>
static void hc_tiles(int tile, F &&f) {
  using namespace seventy;
  if (tile == kHcTileWide)
    f(std::integral_constant<int, kHcTileWide>{});
  else
    f(std::integral_constant<int, kHcTileNarrow>{});
}

SEVENTY_API int seventy_hc_down(float *rs, float *s, float *inject, const float *h, const float *norm,
                                const void *first, int rows, int k, int hidden, int c_used, int rank, int hc, float eps,
                                cudaStream_t stream) {
  using namespace seventy;
  if (rs == nullptr || s == nullptr || h == nullptr || norm == nullptr || first == nullptr || rows < 1 ||
      rows > kHcMaxRows || hc_tile(hidden) == 0 || k != hc * hidden || hc < 1 || hc > kHcMaxStreams ||
      k / hc_tile(hidden) > kHcMaxTiles || rank < 1 || c_used < rank || (c_used > rank && inject == nullptr) ||
      !aligned(h, 16) || !aligned(first, 16) || k % 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int code = SEVENTY_OK;
  hc_tiles(hc_tile(hidden), [&](auto tile) {
    constexpr int T = decltype(tile)::value;
    hc_rows(rows, [&](auto r) {
      constexpr int R = decltype(r)::value;
      const int smem = 2 * R * T * static_cast<int>(sizeof(float));
      static bool attr = false;
      if (!attr && smem > 48 * 1024) {
        if (cudaFuncSetAttribute(hc_down_kernel<R, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
            cudaSuccess)
          code = SEVENTY_ERR_INVALID_ARGUMENT;
        attr = true;
      }
      hc_down_kernel<R, T><<<(c_used + 7) / 8, 256, smem, stream>>>(rs, s, inject, h, norm,
                                                                    static_cast<const half *>(first), k, hidden,
                                                                    c_used, rank, hc, eps);
    });
  });
  if (code != SEVENTY_OK) return code;
  return launch_status();
}

SEVENTY_API int64_t seventy_hc_split_workspace(int c_used, int k) {
  using namespace seventy;
  const int64_t cells = static_cast<int64_t>((c_used + 7) / 8) * (k / kHcTileNarrow);
  return cells * (64 + 8) * static_cast<int64_t>(sizeof(float)) +
         ((c_used + 7) / 8) * static_cast<int64_t>(sizeof(int));
}

SEVENTY_API int seventy_hc_down_split(float *rs, float *s, float *inject, const float *h, const float *norm,
                                      const void *first, int rows, int k, int hidden, int c_used, int rank, int hc,
                                      float eps, void *workspace, int64_t workspace_bytes, int *counters,
                                      cudaStream_t stream) {
  using namespace seventy;
  if (rs == nullptr || s == nullptr || h == nullptr || norm == nullptr || first == nullptr || rows < 1 ||
      rows > kHcMaxRows || hc_tile(hidden) == 0 || k != hc * hidden || hc < 1 || hc > kHcMaxStreams || rank < 1 ||
      c_used < rank || (c_used > rank && inject == nullptr) || !aligned(h, 16) || !aligned(first, 16) ||
      workspace == nullptr || counters == nullptr || !aligned(workspace, 16) ||
      workspace_bytes < seventy_hc_split_workspace(c_used, k) - ((c_used + 7) / 8) * static_cast<int64_t>(sizeof(int)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int groups = (c_used + 7) / 8, slices = k / hc_tile(hidden);
  float *dot_part = static_cast<float *>(workspace);
  float *ss_part = dot_part + static_cast<int64_t>(groups) * slices * 64;
  hc_tiles(hc_tile(hidden), [&](auto tile) {
    constexpr int T = decltype(tile)::value;
    hc_rows(rows, [&](auto r) {
      constexpr int R = decltype(r)::value;
      hc_down_split_kernel<R, T><<<dim3(groups, slices), 128, 0, stream>>>(
          rs, s, inject, h, norm, static_cast<const half *>(first), k, hidden, c_used, rank, hc, eps, dot_part,
          ss_part, counters);
    });
  });
  return launch_status();
}

SEVENTY_API int seventy_hc_up_combine(void *x, const float *s, const void *up, const float *h, const float *norm,
                                      const float *rs, int rows, int rank, int hc, int hidden, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || s == nullptr || up == nullptr || h == nullptr || norm == nullptr || rs == nullptr || rows < 1 ||
      rows > kHcMaxRows || rank % 64 || rank > 320 || hc < 1 || hc > kUpStreams || hidden < 1 || (hc * hidden) % 32)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  hc_rows(rows, [&](auto r) {
    constexpr int R = decltype(r)::value;
    hc_up_combine_kernel<R><<<(hidden + 3) / 4, 128, 0, stream>>>(static_cast<half *>(x), s,
                                                                  static_cast<const half *>(up), h, norm, rs, rank,
                                                                  hc, hidden);
  });
  return launch_status();
}

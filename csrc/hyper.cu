#include "common.cuh"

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
 * For decode (1 or 2 rows) seventy_hc_down and seventy_hc_up_combine do the two products with the act and combine
 * steps in two launches, reading the weights as seventy_dense_gemm keeps them (FP16 weights, FP32 sums, s in FP16
 * as before).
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
 * The fused decode path (1 or 2 rows) reads the weights as seventy_dense_gemm keeps them (DenseWeight): FP16 tiles
 * [n_padded / 32, k / 64, 32 lanes, 64 values], row r of a tile in lane slot (r % 4) + 4 (r / 8) + 16 ((r / 4) % 2).
 */
__device__ __forceinline__ const half *dense_at(const half *wpk, int k, int r, int c) {
  const int in = r & 31;
  const int slot = (in & 3) + 4 * (in >> 3) + 16 * ((in >> 2) & 1);
  return wpk + ((static_cast<int64_t>(r >> 5) * (k / 64) + c / 64) * 32 + slot) * 64 + (c & 63);
}

/*
 * hc_down_kernel (decode, 1 or 2 rows): block (chunk, group) takes values [chunk * 512, (chunk + 1) * 512) of the
 * normalized streams n FP16 [rows, k] (staged in shared memory) and the weight rows c = group * warps + warp,
 * + groups * warps, ... of first (packed, see dense_at; 32 bytes per lane and row); its sums go to part[chunk][t][c].
 * The last block to finish (a counter) adds the chunks in order and writes s = silu(d / hc) FP16 [rows, rank] and
 * inject = 2 sigmoid(d / hc) FP32 [rows, hc] (the work of seventy_hc_act), then resets the counter.
 */
constexpr int kHcChunk = 512;
constexpr int kHcRows = 2;

__global__ void __launch_bounds__(256) hc_down_kernel(float *part, half *s, float *inject, unsigned *counter,
                                                      const half *n, const half *first, int rows, int k, int cp,
                                                      int c_used, int rank, int hc) {
  __shared__ uint4 xs[kHcRows][kHcChunk / 8];
  __shared__ bool last;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int chunk = blockIdx.x, group = blockIdx.y, groups = gridDim.y;
  for (int i = threadIdx.x; i < rows * (kHcChunk / 8); i += blockDim.x) {
    const int t = i / (kHcChunk / 8), v = i % (kHcChunk / 8);
    xs[t][v] = __ldg(reinterpret_cast<const uint4 *>(n + static_cast<int64_t>(t) * k + chunk * kHcChunk) + v);
  }
  __syncthreads();
  for (int c = group * warps + warp; c < c_used; c += groups * warps) {
    const uint4 *wr = reinterpret_cast<const uint4 *>(dense_at(first, k, c, chunk * kHcChunk + 16 * lane));
    const uint4 q0 = __ldg(wr), q1 = __ldg(wr + 1);
    const half2 *h0 = reinterpret_cast<const half2 *>(&q0), *h1 = reinterpret_cast<const half2 *>(&q1);
#pragma unroll
    for (int t = 0; t < kHcRows; ++t) {
      if (t >= rows) break;
      const uint4 v0 = xs[t][2 * lane], v1 = xs[t][2 * lane + 1];
      const half2 *g0 = reinterpret_cast<const half2 *>(&v0), *g1 = reinterpret_cast<const half2 *>(&v1);
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a0 = __half22float2(h0[i]), a1 = __half22float2(h1[i]);
        const float2 b0 = __half22float2(g0[i]), b1 = __half22float2(g1[i]);
        acc = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, acc));
        acc = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc));
      }
      acc = warp_sum(acc);
      if (lane == 0) part[(static_cast<int64_t>(chunk) * rows + t) * cp + c] = acc;
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x * gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int chunks = gridDim.x;
  for (int i = threadIdx.x; i < rows * c_used; i += blockDim.x) {
    const int t = i / c_used, c = i % c_used;
    const float *src = part + static_cast<int64_t>(t) * cp + c;
    const int64_t stride = static_cast<int64_t>(rows) * cp;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int q = 0;
    for (; q + 4 <= chunks; q += 4) {
      d0 += __ldcg(src + q * stride);
      d1 += __ldcg(src + (q + 1) * stride);
      d2 += __ldcg(src + (q + 2) * stride);
      d3 += __ldcg(src + (q + 3) * stride);
    }
    for (; q < chunks; ++q) d0 += __ldcg(src + q * stride);
    const float v = ((d0 + d1) + (d2 + d3)) / hc;
    if (c < rank)
      s[static_cast<int64_t>(t) * rank + c] = __float2half_rn(v / (1.0f + expf(-v)));
    else
      inject[static_cast<int64_t>(t) * hc + (c - rank)] = 2.0f / (1.0f + expf(-v));
  }
  if (threadIdx.x == 0) *counter = 0u;
}

/*
 * hc_up_combine_kernel (decode, 1 or 2 rows): warp w of block b takes index j = b * warps + w of the block input:
 * the up rows g * hidden + j of every stream g (packed, see dense_at; rank = 320: lanes take pairs 2 lane + 64 i),
 * with s held in registers; u = up(s) for each stream, then x[t, j] = mean over g of sigmoid(u) n[t, g * hidden + j]
 * (the work of seventy_hc_combine), FP16.
 */
__global__ void __launch_bounds__(128) hc_up_combine_kernel(half *x, const half *s, const half *up, const half *n,
                                                            int rows, int rank, int hc, int hidden) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * (blockDim.x >> 5) + warp;
  if (j >= hidden) return;
  constexpr int kPairs = 5;
  float2 sv[kHcRows][kPairs];
#pragma unroll
  for (int t = 0; t < kHcRows; ++t)
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      sv[t][i] = r < rank ? __half22float2(*reinterpret_cast<const __half2 *>(
                                s + static_cast<int64_t>(min(t, rows - 1)) * rank + r))
                          : make_float2(0.0f, 0.0f);
    }
  float out[kHcRows] = {0.0f, 0.0f};
  for (int g = 0; g < hc; ++g) {
    const int row = g * hidden + j;
    float2 w[kPairs];
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      w[i] = r < rank ? __half22float2(__ldg(reinterpret_cast<const __half2 *>(dense_at(up, rank, row, r))))
                      : make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int t = 0; t < kHcRows; ++t) {
      if (t >= rows) break;
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < kPairs; ++i) acc = fmaf(w[i].x, sv[t][i].x, fmaf(w[i].y, sv[t][i].y, acc));
      const float u = warp_sum(acc);
      const int64_t at = (static_cast<int64_t>(t) * hc + g) * hidden + j;
      out[t] += __half2float(n[at]) / (1.0f + expf(-u));
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < kHcRows; ++t) {
      if (t >= rows) break;
      x[static_cast<int64_t>(t) * hidden + j] = __float2half_rn(out[t] / hc);
    }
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

SEVENTY_API int seventy_hc_down(float *part, void *s, float *inject, unsigned *counter, const void *n,
                                const void *first, int rows, int k, int chunks, int cp, int c_used, int rank, int hc,
                                cudaStream_t stream) {
  using namespace seventy;
  if (part == nullptr || s == nullptr || counter == nullptr || n == nullptr || first == nullptr || rows < 1 ||
      rows > kHcRows || chunks != k / kHcChunk || k % kHcChunk || c_used > cp || cp % 32 || rank < 1 || hc < 1 ||
      (c_used > rank && inject == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  hc_down_kernel<<<dim3(chunks, 8), 256, 0, stream>>>(part, static_cast<half *>(s), inject, counter,
                                                      static_cast<const half *>(n), static_cast<const half *>(first),
                                                      rows, k, cp, c_used, rank, hc);
  return launch_status();
}

SEVENTY_API int seventy_hc_up_combine(void *x, const void *s, const void *up, const void *n, int rows, int rank,
                                      int hc, int hidden, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || s == nullptr || up == nullptr || n == nullptr || rows < 1 || rows > kHcRows || rank % 64 ||
      rank > 320 || hc < 1 || hidden < 1 || (hc * hidden) % 32)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  hc_up_combine_kernel<<<(hidden + 3) / 4, 128, 0, stream>>>(static_cast<half *>(x), static_cast<const half *>(s),
                                                             static_cast<const half *>(up),
                                                             static_cast<const half *>(n), rows, rank, hc, hidden);
  return launch_status();
}

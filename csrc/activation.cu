#include "common.cuh"

/*
 * silu_mul: out[r, i] = silu(gate[r, i]) * up[r, i] for FP16 gate_up [rows, 2 * inter] = [gate | up], in FP32 with
 * one rounding to FP16 (as the reference).
 */

namespace seventy {
namespace {

__global__ void silu_mul_kernel(half2 *out, const half2 *gate_up, int inter2, int64_t total) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= total) return;
  const int64_t row = e / inter2;
  const int i = static_cast<int>(e % inter2);
  const float2 g = __half22float2(gate_up[row * 2 * inter2 + i]);
  const float2 u = __half22float2(gate_up[row * 2 * inter2 + inter2 + i]);
  out[e] = __floats2half2_rn(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y);
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_silu_mul(void *out, const void *gate_up, int64_t rows, int inter, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || gate_up == nullptr || rows < 0 || inter <= 0 || inter % 2) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 4) || !aligned(gate_up, 4)) return SEVENTY_ERR_MISALIGNED;
  const int64_t total = rows * (inter / 2);
  if (total == 0) return SEVENTY_OK;
  silu_mul_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
      static_cast<half2 *>(out), static_cast<const half2 *>(gate_up), inter / 2, total);
  return launch_status();
}

/*
 * lora_add: y[t, col_p + c] += sum_j u[t, r0_p + j] b_p[j, c] for the parts p of one launch (up to kLoraParts): FP16
 * y [rows, ...] (row stride y_ld), u [rows, ...] (row stride u_ld) and b_p [r_p, n_p], rows up to kLoraRows, r_p a
 * multiple of 16 up to kLoraRank: the second products of the low-rank terms of one projection (seventy/model/loop.py),
 * in FP32 with one rounding of each sum into y. A thread takes two columns of one part for all rows, 8 rows at a time
 * (their u in shared memory) and 16 ranks at a time. Its first 16 values of b and 8 values of y load before u goes to
 * shared memory, so the three loads overlap: the launch takes about one memory latency more than its reads. Threads
 * past the part's columns load and store nothing but share the barriers. When all parts' ranks are multiples of 256
 * (or 64), KS = 16 (or 4) threads share two columns, each with r / KS ranks; their sums meet in shared memory, where
 * all threads take a share of the additions and stores: one batch of loads for each thread at rank 256 (or 64), and
 * KS times the blocks.
 */
namespace seventy {
namespace {

constexpr int kLoraRows = 64;
constexpr int kLoraRank = 256;
constexpr int kLoraParts = 8;
constexpr int kLoraThreads = 128;

struct LoraParts {
  const half2 *b[kLoraParts];
  int col2[kLoraParts];
  int n2[kLoraParts];
  int r0[kLoraParts];
  int r[kLoraParts];
  int start[kLoraParts];
};

template <int KS>
__global__ void __launch_bounds__(kLoraThreads) lora_add_kernel(half2 *y, int64_t y_ld, const half *u, int64_t u_ld,
                                                                LoraParts p, int rows) {
  constexpr int kCols = kLoraThreads / KS;
  __shared__ float us[8 * kLoraRank];
  __shared__ float2 part[KS > 1 ? 8 * kLoraThreads : 1];
  int q = 0;
#pragma unroll
  for (int i = 1; i < kLoraParts; ++i) q += static_cast<int>(blockIdx.x) >= p.start[i];
  const int lane = static_cast<int>(threadIdx.x) % kCols, slice = static_cast<int>(threadIdx.x) / kCols;
  const int c = (static_cast<int>(blockIdx.x) - p.start[q]) * kCols + lane;
  const int n2 = p.n2[q], r = p.r[q], r0 = p.r0[q];
  const int j_begin = slice * (r / KS), j_end = j_begin + r / KS;
  const bool live = c < n2;
  const bool writer = live && KS == 1;
  const half2 *b = p.b[q] + (live ? c : 0);
  half2 *yc = y + p.col2[q] + (live ? c : 0);
  const half2 zero = __float2half2_rn(0.0f);
  half2 w[16], yv[8];
#pragma unroll
  for (int j = 0; j < 16; ++j) w[j] = live ? b[static_cast<int64_t>(j_begin + j) * n2] : zero;
#pragma unroll
  for (int i = 0; i < 8; ++i) yv[i] = writer && i < rows ? yc[static_cast<int64_t>(i) * y_ld] : zero;
  for (int t0 = 0; t0 < rows; t0 += 8) {
    const int count = min(8, rows - t0);
    if (t0 > 0) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) yv[i] = writer && t0 + i < rows ? yc[static_cast<int64_t>(t0 + i) * y_ld] : zero;
    }
    for (int i = threadIdx.x; i < count * r; i += kLoraThreads)
      us[i] = __half2float(u[static_cast<int64_t>(t0 + i / r) * u_ld + r0 + i % r]);
    __syncthreads();
    float2 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float2(0.0f, 0.0f);
    for (int j0 = j_begin; j0 < j_end; j0 += 16) {
      if (t0 > 0 || j0 > j_begin) {
#pragma unroll
        for (int j = 0; j < 16; ++j) w[j] = live ? b[static_cast<int64_t>(j0 + j) * n2] : zero;
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float2 wf = __half22float2(w[j]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float uv = i < count ? us[i * r + j0 + j] : 0.0f;
          acc[i].x = fmaf(uv, wf.x, acc[i].x);
          acc[i].y = fmaf(uv, wf.y, acc[i].y);
        }
      }
    }
    if constexpr (KS > 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) part[(slice * 8 + i) * kCols + lane] = acc[i];
      __syncthreads();
      const int base = (static_cast<int>(blockIdx.x) - p.start[q]) * kCols;
      for (int o = threadIdx.x; o < 8 * kCols; o += kLoraThreads) {
        const int i = o / kCols, ln = o % kCols;
        if (i >= count || base + ln >= n2) continue;
        float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll 4
        for (int s2 = 0; s2 < KS; ++s2) {
          const float2 v = part[(s2 * 8 + i) * kCols + ln];
          sum.x += v.x;
          sum.y += v.y;
        }
        half2 *dst = y + p.col2[q] + base + ln + static_cast<int64_t>(t0 + i) * y_ld;
        const float2 v = __half22float2(*dst);
        *dst = __floats2half2_rn(v.x + sum.x, v.y + sum.y);
      }
    }
    if (writer) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= count) break;
        const float2 v = __half22float2(yv[i]);
        yc[static_cast<int64_t>(t0 + i) * y_ld] = __floats2half2_rn(v.x + acc[i].x, v.y + acc[i].y);
      }
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_lora_add(void *y, int64_t y_ld, const void *u, int64_t u_ld, const void *const *b,
                                 const int *cols, const int *ns, const int *r0s, const int *rs, int parts, int rows,
                                 cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || u == nullptr || b == nullptr || cols == nullptr || ns == nullptr || r0s == nullptr ||
      rs == nullptr || parts < 1 || parts > kLoraParts || rows < 0 || rows > kLoraRows || y_ld % 2)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, 4)) return SEVENTY_ERR_MISALIGNED;
  int fine = 16;
  for (int i = 0; i < parts; ++i) {
    if (b[i] == nullptr || ns[i] <= 0 || ns[i] % 2 || cols[i] < 0 || cols[i] % 2 || cols[i] + ns[i] > y_ld ||
        rs[i] < 16 || rs[i] > kLoraRank || rs[i] % 16 || r0s[i] < 0 || r0s[i] + rs[i] > u_ld)
      return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(b[i], 4)) return SEVENTY_ERR_MISALIGNED;
    while (fine > 1 && rs[i] % (16 * fine)) fine /= 4;
  }
  const int ks = fine;
  const int cols_per_block = kLoraThreads / ks;
  LoraParts p{};
  int blocks = 0;
  for (int i = 0; i < kLoraParts; ++i) p.start[i] = 1 << 30;
  for (int i = 0; i < parts; ++i) {
    p.b[i] = static_cast<const half2 *>(b[i]);
    p.col2[i] = cols[i] / 2;
    p.n2[i] = ns[i] / 2;
    p.r0[i] = r0s[i];
    p.r[i] = rs[i];
    p.start[i] = blocks;
    blocks += (ns[i] / 2 + cols_per_block - 1) / cols_per_block;
  }
  if (rows == 0) return SEVENTY_OK;
  if (ks == 16)
    lora_add_kernel<16><<<blocks, kLoraThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                             static_cast<const half *>(u), u_ld, p, rows);
  else if (ks == 4)
    lora_add_kernel<4><<<blocks, kLoraThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                            static_cast<const half *>(u), u_ld, p, rows);
  else
    lora_add_kernel<1><<<blocks, kLoraThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                            static_cast<const half *>(u), u_ld, p, rows);
  return launch_status();
}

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
 * lora_add: y[t, c] += sum_j u[t, j] b[j, c] for FP16 y [rows, n] (row stride y_ld), u [rows, r] (row stride u_ld) and
 * b [r, n], rows up to kLoraRows, r up to kLoraRank: the second product of a low-rank term (seventy/model/loop.py), in
 * FP32 with one rounding of each sum into y. A thread takes two columns for all rows, 8 rows at a time; u stays in
 * shared memory.
 */
namespace seventy {
namespace {

constexpr int kLoraRows = 64;
constexpr int kLoraRank = 64;

__global__ void __launch_bounds__(128) lora_add_kernel(half2 *y, int64_t y_ld, const half *u, int64_t u_ld,
                                                       const half2 *b, int r, int n2, int rows) {
  __shared__ float us[kLoraRows * kLoraRank];
  for (int i = threadIdx.x; i < rows * r; i += blockDim.x)
    us[i] = __half2float(u[static_cast<int64_t>(i / r) * u_ld + i % r]);
  __syncthreads();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n2) return;
  for (int t0 = 0; t0 < rows; t0 += 8) {
    float2 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float2(0.0f, 0.0f);
    for (int j = 0; j < r; ++j) {
      const float2 w = __half22float2(b[static_cast<int64_t>(j) * n2 + c]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float uv = t0 + i < rows ? us[(t0 + i) * r + j] : 0.0f;
        acc[i].x = fmaf(uv, w.x, acc[i].x);
        acc[i].y = fmaf(uv, w.y, acc[i].y);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (t0 + i >= rows) break;
      half2 *o = y + static_cast<int64_t>(t0 + i) * y_ld + c;
      const float2 v = __half22float2(*o);
      *o = __floats2half2_rn(v.x + acc[i].x, v.y + acc[i].y);
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_lora_add(void *y, int64_t y_ld, const void *u, int64_t u_ld, const void *b, int r, int n,
                                 int rows, cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || u == nullptr || b == nullptr || rows < 0 || rows > kLoraRows || r < 1 || r > kLoraRank ||
      n <= 0 || n % 2 || y_ld % 2 || y_ld < n || u_ld < r)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, 4) || !aligned(b, 4)) return SEVENTY_ERR_MISALIGNED;
  if (rows == 0) return SEVENTY_OK;
  lora_add_kernel<<<(n / 2 + 127) / 128, 128, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                           static_cast<const half *>(u), u_ld,
                                                           static_cast<const half2 *>(b), r, n / 2, rows);
  return launch_status();
}

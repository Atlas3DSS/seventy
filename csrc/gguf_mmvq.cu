#include "common.cuh"
#include "ggml/vecdotq.cuh"

/*
 * Products of GGUF weights (llama.cpp block formats) with up to 8 activation rows on the 4-way int8 dot product
 * (dp4a): the dense projections and routed experts of a decode or verify step.
 *
 * The method is llama.cpp's mul_mat_vec_q (ggml/src/ggml-cuda/mmvq.cu and quantize.cu, MIT License, Copyright (c)
 * 2023-2026 The ggml authors): the activations are first quantized to Q8_1 blocks (32 int8 values, their scale d and
 * d times their sum), and each format's vec_dot_*_q8_1 (csrc/ggml/vecdotq.cuh, copied unchanged) multiplies vdr
 * 32-bit words of a weight block with the matching Q8_1 words. A CUDA block of kWarps warps takes kRows weight rows;
 * thread t of the block takes the block indices t / (qi / vdr), then every vdr * 32 * kWarps / qi-th, of each row, at
 * word offset vdr * (t % (qi / vdr)); the warps' partial sums meet in shared memory and a warp sum gives each output.
 *
 * gguf_mmvq_kernel computes out[c][j] = sum over the row of W[j] times x[c] for the activation rows c of one product:
 * without a plan, x rows 0 .. cols - 1 and weight rows of wbase; with a plan (seventy_moe_plan, slots of up to 8
 * pairs), one product per slot: expert slot_expert[slot] (its rows at wptrs[e], or wbase + e * w_stride) and the
 * slot's pairs, as in seventy_gguf_moe (row_div, pair_weight and compact as there).
 */

namespace seventy {
namespace {

constexpr int kMmvqCols = 8;

template <int T>
struct Mmvq;

#define SEVENTY_MMVQ(ID, BLOCK, QK, QI, VDR, DOT)                                                        \
  template <>                                                                                          \
  struct Mmvq<ID> {                                                                                    \
    static constexpr int kQk = QK, kQi = QI, kVdr = VDR;                                               \
    static constexpr int kBytes = sizeof(BLOCK);                                                       \
    static __device__ __forceinline__ float dot(const void *row, const block_q8_1 *y, int kbx, int iqs) { \
      return DOT(row, y, kbx, iqs);                                                                    \
    }                                                                                                  \
  };

SEVENTY_MMVQ(2, block_q4_0, QK4_0, QI4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1)
SEVENTY_MMVQ(3, block_q4_1, QK4_1, QI4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1)
SEVENTY_MMVQ(6, block_q5_0, QK5_0, QI5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1)
SEVENTY_MMVQ(7, block_q5_1, QK5_1, QI5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1)
SEVENTY_MMVQ(8, block_q8_0, QK8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
SEVENTY_MMVQ(10, block_q2_K, QK_K, QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1)
SEVENTY_MMVQ(11, block_q3_K, QK_K, QI3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1)
SEVENTY_MMVQ(12, block_q4_K, QK_K, QI4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
SEVENTY_MMVQ(13, block_q5_K, QK_K, QI5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
SEVENTY_MMVQ(14, block_q6_K, QK_K, QI6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)
SEVENTY_MMVQ(16, block_iq2_xxs, QK_K, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1)
SEVENTY_MMVQ(17, block_iq2_xs, QK_K, QI2_XS, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1)
SEVENTY_MMVQ(18, block_iq3_xxs, QK_K, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1)
SEVENTY_MMVQ(19, block_iq1_s, QK_K, QI1_S, 1, vec_dot_iq1_s_q8_1)
SEVENTY_MMVQ(20, block_iq4_nl, QK4_NL, QI4_NL, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1)
SEVENTY_MMVQ(21, block_iq3_s, QK_K, QI3_S, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1)
SEVENTY_MMVQ(22, block_iq2_s, QK_K, QI2_S, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1)
SEVENTY_MMVQ(23, block_iq4_xs, QK_K, QI4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1)
SEVENTY_MMVQ(29, block_iq1_m, QK_K, QI1_M, 1, vec_dot_iq1_m_q8_1)
SEVENTY_MMVQ(39, block_mxfp4, QK_MXFP4, QI_MXFP4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1)
SEVENTY_MMVQ(42, block_q2_0, QK2_0, QI2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1)

#undef SEVENTY_MMVQ

template <class F>
int mmvq_dispatch(int type, F &&f) {
  switch (type) {
    case 2: f(Mmvq<2>{}); return SEVENTY_OK;
    case 3: f(Mmvq<3>{}); return SEVENTY_OK;
    case 6: f(Mmvq<6>{}); return SEVENTY_OK;
    case 7: f(Mmvq<7>{}); return SEVENTY_OK;
    case 8: f(Mmvq<8>{}); return SEVENTY_OK;
    case 10: f(Mmvq<10>{}); return SEVENTY_OK;
    case 11: f(Mmvq<11>{}); return SEVENTY_OK;
    case 12: f(Mmvq<12>{}); return SEVENTY_OK;
    case 13: f(Mmvq<13>{}); return SEVENTY_OK;
    case 14: f(Mmvq<14>{}); return SEVENTY_OK;
    case 16: f(Mmvq<16>{}); return SEVENTY_OK;
    case 17: f(Mmvq<17>{}); return SEVENTY_OK;
    case 18: f(Mmvq<18>{}); return SEVENTY_OK;
    case 19: f(Mmvq<19>{}); return SEVENTY_OK;
    case 20: f(Mmvq<20>{}); return SEVENTY_OK;
    case 21: f(Mmvq<21>{}); return SEVENTY_OK;
    case 22: f(Mmvq<22>{}); return SEVENTY_OK;
    case 23: f(Mmvq<23>{}); return SEVENTY_OK;
    case 29: f(Mmvq<29>{}); return SEVENTY_OK;
    case 39: f(Mmvq<39>{}); return SEVENTY_OK;
    case 42: f(Mmvq<42>{}); return SEVENTY_OK;
    default: return SEVENTY_ERR_INVALID_ARGUMENT;
  }
}

__global__ void __launch_bounds__(256) q8_1_kernel(block_q8_1 *out, const half *x, int64_t x_ld, int k) {
  const int64_t row = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= k) return;
  const float v = __half2float(x[row * x_ld + i]);
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float d = amax / 127.0f;
  const int q = amax == 0.0f ? 0 : static_cast<int>(roundf(v / d));
  int sum = q;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  block_q8_1 *b = out + row * (k / QK8_1) + i / QK8_1;
  b->qs[i % QK8_1] = static_cast<int8_t>(q);
  if (i % QK8_1 == 0) b->ds = make_half2(__float2half_rn(d), __float2half_rn(d * sum));
}

template <class M, int kWarps, int kRows>
__global__ void __launch_bounds__(kWarps * 32) gguf_mmvq_kernel(
    void *out, int out_ld, const block_q8_1 *xq, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact) {
  __shared__ int pair_of[kMmvqCols];
  __shared__ int64_t x_row[kMmvqCols];
  __shared__ float partial[kWarps > 1 ? kWarps - 1 : 1][kMmvqCols][kRows][32];
  const int slot = blockIdx.y;
  int e = 0, start = 0, m = cols;
  if (order != nullptr) {
    if (slot >= *num_slots) return;
    e = slot_expert[slot];
    start = slot_start[slot];
    m = min(slot_count[slot], kMmvqCols);
  }
  const int blocks_x = k / QK8_1;
  const int tid = threadIdx.y * 32 + threadIdx.x;
  if (tid < kMmvqCols) {
    int p = tid, xr = tid;
    if (order != nullptr) {
      p = tid < m ? order[start + tid] : 0;
      xr = (compact & 1) ? start + tid : p / row_div;
    }
    pair_of[tid] = p;
    x_row[tid] = static_cast<int64_t>(tid < m ? xr : 0) * blocks_x;
  }
  __syncthreads();
  const int64_t row_bytes = static_cast<int64_t>(k / M::kQk) * M::kBytes;
  const uint8_t *w = order == nullptr ? wbase
                     : wptrs != nullptr ? wptrs[e]
                                        : wbase + static_cast<int64_t>(e) * w_stride;
  const int row0 = blockIdx.x * kRows;
  const uint8_t *rows[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) rows[i] = w + static_cast<int64_t>(min(row0 + i, n - 1)) * row_bytes;
  constexpr int kPer = M::kQi / M::kVdr;
  constexpr int kStep = M::kVdr * kWarps * 32 / M::kQi;
  const int blocks_w = k / M::kQk;
  const int kqs = M::kVdr * (tid % kPer);
  float acc[kMmvqCols][kRows];
#pragma unroll
  for (int c = 0; c < kMmvqCols; ++c)
#pragma unroll
    for (int i = 0; i < kRows; ++i) acc[c][i] = 0.0f;
  for (int kbx = tid / kPer; kbx < blocks_w; kbx += kStep) {
    const int kby = kbx * (M::kQk / QK8_1);
#pragma unroll
    for (int c = 0; c < kMmvqCols; ++c) {
      if (c >= m) break;
      const block_q8_1 *y = xq + x_row[c] + kby;
#pragma unroll
      for (int i = 0; i < kRows; ++i) acc[c][i] += M::dot(rows[i], y, kbx, kqs);
    }
  }
  if (threadIdx.y > 0) {
#pragma unroll
    for (int c = 0; c < kMmvqCols; ++c)
#pragma unroll
      for (int i = 0; i < kRows; ++i) partial[threadIdx.y - 1][c][i][threadIdx.x] = acc[c][i];
  }
  __syncthreads();
  if (threadIdx.y > 0) return;
#pragma unroll
  for (int c = 0; c < kMmvqCols; ++c) {
    if (c >= m) break;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      float s = acc[c][i];
#pragma unroll
      for (int l = 0; l < kWarps - 1; ++l) s += partial[l][c][i][threadIdx.x];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const int j = row0 + i;
      if (threadIdx.x == i && j < n) {
        const int p = pair_of[c];
        const int64_t orow = order == nullptr ? c : (compact & 2) ? start + c : p;
        if (pair_weight != nullptr)
          static_cast<float *>(out)[orow * n + j] = s * pair_weight[p];
        else
          static_cast<half *>(out)[orow * out_ld + j] = __float2half_rn(s);
      }
    }
  }
}

template <class M, int kWarps, int kRows>
void launch_mmvq(void *out, int out_ld, const block_q8_1 *xq, int row_div, int k, int n, int cols,
                 const uint8_t *const *wptrs, const uint8_t *wbase, int64_t w_stride, const int32_t *order,
                 const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                 const int32_t *num_slots, int grid_y, const float *pair_weight, int compact, cudaStream_t stream) {
  gguf_mmvq_kernel<M, kWarps, kRows><<<dim3((n + kRows - 1) / kRows, grid_y), dim3(32, kWarps), 0, stream>>>(
      out, out_ld, xq, row_div, k, n, cols, wptrs, wbase, w_stride, order, slot_expert, slot_start, slot_count,
      num_slots, pair_weight, compact);
}


/*
 * gguf_rows_kernel: the product of gguf_mmvq_kernel with whole warps per row: a block of kRowWarps warps takes
 * kRowWarps * R weight rows, each warp R rows over all of k (lanes take the dot items in turn), so a short k (the down
 * projection of an expert, 640 values) still keeps every lane busy. With stage, the Q8_1 rows of the product are
 * copied to shared memory first (every warp reads them there).
 */
constexpr int kRowWarps = 8;

template <class M, int R>
__global__ void __launch_bounds__(kRowWarps * 32) gguf_rows_kernel(
    void *out, int out_ld, const block_q8_1 *xq, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, int stage) {
  extern __shared__ int4 staged_raw[];
  __shared__ int pair_of[kMmvqCols];
  __shared__ int64_t x_row[kMmvqCols];
  const int slot = blockIdx.y;
  int e = 0, start = 0, m = cols;
  if (order != nullptr) {
    if (slot >= *num_slots) return;
    e = slot_expert[slot];
    start = slot_start[slot];
    m = min(slot_count[slot], kMmvqCols);
  }
  const int blocks_x = k / QK8_1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < kMmvqCols) {
    int p = tid, xr = tid;
    if (order != nullptr) {
      p = tid < m ? order[start + tid] : 0;
      xr = (compact & 1) ? start + tid : p / row_div;
    }
    pair_of[tid] = p;
    x_row[tid] = static_cast<int64_t>(tid < m ? xr : 0) * blocks_x;
  }
  __syncthreads();
  const block_q8_1 *ys = xq;
  if (stage) {
    block_q8_1 *st = reinterpret_cast<block_q8_1 *>(staged_raw);
    const int words = blocks_x * static_cast<int>(sizeof(block_q8_1)) / 4;
    for (int c = 0; c < m; ++c) {
      const int *src = reinterpret_cast<const int *>(xq + x_row[c]);
      int *dst = reinterpret_cast<int *>(st + c * blocks_x);
      for (int i = tid; i < words; i += kRowWarps * 32) dst[i] = src[i];
    }
    __syncthreads();
    ys = st;
  }
  const int64_t row_bytes = static_cast<int64_t>(k / M::kQk) * M::kBytes;
  const uint8_t *w = order == nullptr      ? wbase
                     : wptrs != nullptr ? wptrs[e]
                                        : wbase + static_cast<int64_t>(e) * w_stride;
  const int row0 = (blockIdx.x * kRowWarps + warp) * R;
  if (row0 >= n) return;
  constexpr int kPer = M::kQi / M::kVdr;
  const int items = (k / M::kQk) * kPer;
  float acc[kMmvqCols][R];
#pragma unroll
  for (int c = 0; c < kMmvqCols; ++c)
#pragma unroll
    for (int i = 0; i < R; ++i) acc[c][i] = 0.0f;
  const uint8_t *rows[R];
#pragma unroll
  for (int i = 0; i < R; ++i) rows[i] = w + static_cast<int64_t>(min(row0 + i, n - 1)) * row_bytes;
  for (int it = lane; it < items; it += 32) {
    const int kbx = it / kPer, kqs = M::kVdr * (it % kPer), kby = kbx * (M::kQk / QK8_1);
#pragma unroll
    for (int c = 0; c < kMmvqCols; ++c) {
      if (c >= m) break;
      const block_q8_1 *y = ys + (stage ? c * blocks_x : x_row[c]) + kby;
#pragma unroll
      for (int i = 0; i < R; ++i) acc[c][i] += M::dot(rows[i], y, kbx, kqs);
    }
  }
#pragma unroll
  for (int c = 0; c < kMmvqCols; ++c) {
    if (c >= m) break;
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const float s = warp_sum(acc[c][i]);
      const int j = row0 + i;
      if (lane == 0 && j < n) {
        const int p = pair_of[c];
        const int64_t orow = order == nullptr ? c : (compact & 2) ? start + c : p;
        if (pair_weight != nullptr)
          static_cast<float *>(out)[orow * n + j] = s * pair_weight[p];
        else
          static_cast<half *>(out)[orow * out_ld + j] = __float2half_rn(s);
      }
    }
  }
}

/*
 * gguf_gate_up_kernel: the gate and up products of the routed experts, SwiGLU and the Q8_1 blocks of its output in
 * one launch (Strata's mode 8, src/kernels/cuda/iq_kernels.cu native_gu_fused_kernel, MIT License). Block
 * (blockIdx.x, slot) takes the 32 SwiGLU outputs r0 .. r0 + 31 (r0 = 32 * blockIdx.x) of the slot's expert: its gate
 * rows and up rows r0 .. r0 + 31, 64 weight rows, 8 per warp, for all pairs of the slot, whose Q8_1 rows are staged
 * in shared memory. Then warp c takes pair c: silu(gate) * up of its 32 rows is one Q8_1 block of hq [pairs,
 * inter / 32] (row = the pair), quantized as seventy_gguf_q8_1 does.
 */
template <class M>
__global__ void __launch_bounds__(kRowWarps * 32) gguf_gate_up_kernel(
    block_q8_1 *hq, const block_q8_1 *xq, int row_div, int k, int inter, const uint8_t *const *gptrs,
    const uint8_t *gbase, const uint8_t *const *uptrs, const uint8_t *ubase, int64_t w_stride, const int32_t *order,
    const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots) {
  extern __shared__ int4 staged_raw[];
  __shared__ float res[kMmvqCols][64];
  __shared__ int pair_of[kMmvqCols];
  const int slot = blockIdx.y;
  if (slot >= *num_slots) return;
  const int e = slot_expert[slot], start = slot_start[slot];
  const int m = min(slot_count[slot], kMmvqCols);
  const int blocks_x = k / QK8_1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  block_q8_1 *st = reinterpret_cast<block_q8_1 *>(staged_raw);
  if (tid < kMmvqCols) pair_of[tid] = tid < m ? order[start + tid] : 0;
  __syncthreads();
  const int words = blocks_x * static_cast<int>(sizeof(block_q8_1)) / 4;
  for (int c = 0; c < m; ++c) {
    const int *src = reinterpret_cast<const int *>(xq + static_cast<int64_t>(pair_of[c] / row_div) * blocks_x);
    int *dst = reinterpret_cast<int *>(st + c * blocks_x);
    for (int i = tid; i < words; i += kRowWarps * 32) dst[i] = src[i];
  }
  __syncthreads();
  const int64_t row_bytes = static_cast<int64_t>(k / M::kQk) * M::kBytes;
  const uint8_t *g = gptrs != nullptr ? gptrs[e] : gbase + static_cast<int64_t>(e) * w_stride;
  const uint8_t *u = uptrs != nullptr ? uptrs[e] : ubase + static_cast<int64_t>(e) * w_stride;
  const int r0 = blockIdx.x * 32;
  constexpr int kPer = M::kQi / M::kVdr;
  const int items = (k / M::kQk) * kPer;
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int i = pass * kRowWarps + warp;
    const uint8_t *rg = g + static_cast<int64_t>(r0 + i) * row_bytes;
    const uint8_t *ru = u + static_cast<int64_t>(r0 + i) * row_bytes;
    float ag[kMmvqCols], au[kMmvqCols];
#pragma unroll
    for (int c = 0; c < kMmvqCols; ++c) ag[c] = au[c] = 0.0f;
    for (int it = lane; it < items; it += 32) {
      const int kbx = it / kPer, kqs = M::kVdr * (it % kPer), kby = kbx * (M::kQk / QK8_1);
#pragma unroll
      for (int c = 0; c < kMmvqCols; ++c) {
        if (c >= m) break;
        const block_q8_1 *y = st + c * blocks_x + kby;
        ag[c] += M::dot(rg, y, kbx, kqs);
        au[c] += M::dot(ru, y, kbx, kqs);
      }
    }
#pragma unroll
    for (int c = 0; c < kMmvqCols; ++c) {
      if (c >= m) break;
      const float sg = warp_sum(ag[c]), su = warp_sum(au[c]);
      if (lane == 0) {
        res[c][i] = sg;
        res[c][32 + i] = su;
      }
    }
  }
  __syncthreads();
  if (warp < m) {
    const float gv = __half2float(__float2half_rn(res[warp][lane]));
    const float uv = __half2float(__float2half_rn(res[warp][32 + lane]));
    const float v = __half2float(__float2half_rn(gv / (1.0f + __expf(-gv)) * uv));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : static_cast<int>(roundf(v / d));
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    block_q8_1 *b = hq + static_cast<int64_t>(pair_of[warp]) * (inter / QK8_1) + blockIdx.x;
    b->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) b->ds = make_half2(__float2half_rn(d), __float2half_rn(d * sum));
  }
}
}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_gguf_q8_1(void *out, const void *x, int64_t rows, int64_t x_ld, int k, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || rows < 0 || k <= 0 || k % QK8_1 || x_ld < k || rows > 65535)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  q8_1_kernel<<<dim3((k + 255) / 256, static_cast<unsigned>(rows)), 256, 0, stream>>>(
      static_cast<block_q8_1 *>(out), static_cast<const half *>(x), x_ld, k);
  return launch_status();
}

SEVENTY_API int seventy_gguf_mmvq(void *out, int out_ld, const void *xq, int row_div, int k, int n, int cols, int type,
                                  const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                  const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                  const int32_t *num_slots, int max_slots, const float *pair_weight, int compact,
                                  cudaStream_t stream) {
  using namespace seventy;
  const bool planned = order != nullptr;
  if (out == nullptr || xq == nullptr || (wptrs == nullptr && wbase == nullptr) || k <= 0 || k % QK8_1 || n <= 0 ||
      row_div < 1 || (pair_weight == nullptr && out_ld < n) || (planned && max_slots < 1) ||
      (!planned && (cols < 1 || cols > kMmvqCols || wbase == nullptr || pair_weight != nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int bad = 0;
  const int code = mmvq_dispatch(type, [&](auto m) {
    using M = decltype(m);
    if (k % M::kQk) {
      bad = 1;
      return;
    }
    const auto *wp = static_cast<const uint8_t *const *>(wptrs);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *x = static_cast<const block_q8_1 *>(xq);
    const int grid_y = planned ? max_slots : 1;
    if (!planned && cols == 1)
      launch_mmvq<M, 4, 1>(out, out_ld, x, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start,
                           slot_count, num_slots, grid_y, pair_weight, compact, stream);
    else
      launch_mmvq<M, 4, 2>(out, out_ld, x, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start,
                           slot_count, num_slots, grid_y, pair_weight, compact, stream);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

SEVENTY_API int seventy_gguf_mmvq_rows(void *out, int out_ld, const void *xq, int row_div, int k, int n, int cols,
                                       int type, const void *wptrs, const void *wbase, int64_t w_stride,
                                       const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                                       const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                       const float *pair_weight, int compact, cudaStream_t stream) {
  using namespace seventy;
  const bool planned = order != nullptr;
  if (out == nullptr || xq == nullptr || (wptrs == nullptr && wbase == nullptr) || k <= 0 || k % QK8_1 || n <= 0 ||
      row_div < 1 || (pair_weight == nullptr && out_ld < n) || (planned && max_slots < 1) ||
      (!planned && (cols < 1 || cols > kMmvqCols || wbase == nullptr || pair_weight != nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int bad = 0;
  const int code = mmvq_dispatch(type, [&](auto mm) {
    using M = decltype(mm);
    if (k % M::kQk) {
      bad = 1;
      return;
    }
    const int rows = planned ? kMmvqCols : cols;
    const size_t bytes = static_cast<size_t>(rows) * (k / QK8_1) * sizeof(block_q8_1);
    const int stage = bytes <= 40960 ? 1 : 0;
    const dim3 grid((n + kRowWarps * 2 - 1) / (kRowWarps * 2), planned ? max_slots : 1);
    gguf_rows_kernel<M, 2><<<grid, kRowWarps * 32, stage ? bytes : 0, stream>>>(
        out, out_ld, static_cast<const block_q8_1 *>(xq), row_div, k, n, cols,
        static_cast<const uint8_t *const *>(wptrs), static_cast<const uint8_t *>(wbase), w_stride, order, slot_expert,
        slot_start, slot_count, num_slots, pair_weight, compact, stage);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

SEVENTY_API int seventy_gguf_gate_up(void *hq, const void *xq, int row_div, int k, int inter, int type,
                                     const void *gptrs, const void *gbase, const void *uptrs, const void *ubase,
                                     int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
                                     const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots,
                                     int max_slots, cudaStream_t stream) {
  using namespace seventy;
  if (hq == nullptr || xq == nullptr || order == nullptr || k <= 0 || k % QK8_1 || inter <= 0 || inter % 32 ||
      row_div < 1 || max_slots < 1 || ((gptrs == nullptr) != (uptrs == nullptr)) ||
      (gptrs == nullptr && (gbase == nullptr || ubase == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const size_t bytes = static_cast<size_t>(kMmvqCols) * (k / QK8_1) * sizeof(block_q8_1);
  if (bytes > 48 * 1024) return SEVENTY_ERR_INVALID_ARGUMENT;
  int bad = 0;
  const int code = mmvq_dispatch(type, [&](auto mm) {
    using M = decltype(mm);
    if (k % M::kQk) {
      bad = 1;
      return;
    }
    gguf_gate_up_kernel<M><<<dim3(inter / 32, max_slots), kRowWarps * 32, bytes, stream>>>(
        static_cast<block_q8_1 *>(hq), static_cast<const block_q8_1 *>(xq), row_div, k, inter,
        static_cast<const uint8_t *const *>(gptrs), static_cast<const uint8_t *>(gbase),
        static_cast<const uint8_t *const *>(uptrs), static_cast<const uint8_t *>(ubase), w_stride, order, slot_expert,
        slot_start, slot_count, num_slots);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

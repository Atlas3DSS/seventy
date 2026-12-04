#include "common.cuh"
#include "gguf_tables.cuh"

#include <type_traits>


/*
 * Exact products of GGUF weights with up to 32 FP16 activation rows on the tensor cores: the dense projections and
 * the routed experts of a decode or verify step. csrc/gguf_mmvq.cu has the int8 products of llama.cpp (an option,
 * with quantized activations).
 *
 * Numerics: every block format stores integers q times scales. The kernel turns the integers of each run of 32 values
 * into FP16 (exact: they have at most 11 significant bits), multiplies them with the FP16 activations on the tensor
 * cores (mma.m8n8k4, exact products, FP32 sums) and applies the scales of the run in FP32:
 * sum_run (s q - m) x = s sum_run q x - m sum_run x. That is the product of the dequantized FP32 weight with x up to
 * the order of the FP32 sums. sum_run x (formats with a min) comes from the tensor cores too (A = ones).
 *
 * Work split: a warp takes R tiles of 8 weight rows (the rows of A; lane (p, i), p = (lane >> 2) & 3,
 * i = (lane & 3) + 4 (lane >> 4), holds row i of each tile). k is cut into steps of 256 values; in each step the
 * quad-pair p takes the 64 values of unit p (two runs of 32), and the quad-pairs add their sums at the end. A block
 * of W warps (a template parameter) takes 8 R rows and splits the steps (warp w: steps w, w + W, ...); the warps add
 * their sums in shared memory. The activations are B (column i: activation row 8 t + i of n-tile t), read from global
 * memory (L1 cached); activation rows past the product's rows read row 0 and their columns are not written. Thread
 * (p, i) holds the sums of weight rows r = (i & 1) + 4 (i >> 2) and r + 2 of each tile for activation rows
 * (j & 1) + 2 ((i >> 1) & 1) + 4 (j >> 2), j = 0 .. 7; the scales of those rows come from the lanes that decoded them
 * (shuffles). The block shape (warps on the steps, groups of rows) follows the format and k only, never the number of
 * activation rows up to 8, so each row's sums come out the same in any step (staging the activations in shared
 * memory keeps the shape).
 *
 * The block formats are ggml's (ggml-common.h and ggml-quants.c of llama.cpp, MIT License, Copyright (c) 2023-2026
 * The ggml authors).
 *
 * gguf_gemv_kernel computes out[c][j] = W[j] . x[c] for the activation rows c of one product: without a plan, x rows
 * 0 .. cols - 1 and the weight rows of wbase; with a plan (seventy_moe_plan, slots of up to 8 pairs), one product per
 * slot (expert slot_expert[slot] at wptrs[e], or wbase + e * w_stride, and the slot's pairs), as seventy_gguf_mmvq.
 *
 * Routed experts and dense weights in Q4_K, Q5_K and Q6_K load as 32-row tiles (Q4_KT, Q5_KT, Q6_KT: gguf_tile_k in
 * seventy/ops/kernels.py), and their products run on gguf_kt_kernel (with a plan, or 8 activation rows per slot
 * without one): each lane holds one weight row and the 4 quad pairs of a warp share the activations. The other
 * kernels read the tiles through the traits GQ4_KT, GQ5_KT and GQ6_KT, with the values and sums of the GGUF types.
 */

namespace seventy {
namespace {

constexpr uint32_t kOnes = 0x3C003C00u;
constexpr uint32_t kMagic = 0x64006400u;

__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half(static_cast<uint16_t>(u))); }

__device__ __forceinline__ uint32_t hsub2_bits(uint32_t a, uint32_t b) {
  __half2 r = __hsub2(*reinterpret_cast<__half2 *>(&a), *reinterpret_cast<__half2 *>(&b));
  return *reinterpret_cast<uint32_t *>(&r);
}

/* An unsigned byte value as FP32 (exact, without I2F). */
__device__ __forceinline__ float ubyte_f(uint32_t v) { return __uint_as_float(0x4B000000u | v) - 8388608.0f; }

/* N 32-bit words from a 2-byte aligned address (aligned loads joined with funnel shifts). */
template <int N>
__device__ __forceinline__ void load_words(const uint8_t *p, uint32_t (&w)[N]) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t *q = reinterpret_cast<const uint32_t *>(a & ~static_cast<uintptr_t>(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  uint32_t prev = __ldg(q);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const uint32_t next = (i + 1 < N || sh) ? __ldg(q + i + 1) : 0u;
    w[i] = __funnelshift_r(prev, next, sh);
    prev = next;
  }
}

/* Four signed bytes as two FP16 pairs (exact): bytes 0, 1 and bytes 2, 3. */
__device__ __forceinline__ void i8x4_h2(uint32_t w, uint32_t &a, uint32_t &b) {
  a = hsub2_bits(__byte_perm(w, 0, 0x4140) ^ 0x64806480u, 0x64806480u);
  b = hsub2_bits(__byte_perm(w, 0, 0x4342) ^ 0x64806480u, 0x64806480u);
}

/* Four unsigned grid bytes g as two exact FP16 pairs (g0, g1), (g2, g3), negated where bits 0 .. 3 of s are set (the
   bytes as 1024 + g less 1024; s * 0x40008000 puts bits 0 and 1 at bits 15 and 31, s * 0x10002000 bits 2 and 3, the
   two products without overlap). */
__device__ __forceinline__ void grid_h2(uint32_t g, uint32_t s, uint32_t &a, uint32_t &b) {
  a = hsub2_bits(__byte_perm(g, 0x64646464u, 0x5140), 0x64006400u) ^ ((s * 0x40008000u) & 0x80008000u);
  b = hsub2_bits(__byte_perm(g, 0x64646464u, 0x5342), 0x64006400u) ^ ((s * 0x10002000u) & 0x80008000u);
}

/* The 8 sign bits of IQ3_XXS sign index v (7 bits; bit 7 makes the parity even), as ggml's ksigns table. */
__device__ __forceinline__ uint32_t ksigns(uint32_t v) { return v | ((__popc(v) & 1u) << 7); }

/* PTX prmt.b32: bytes of a (0 .. 3) and b (4 .. 7) by the 4 selectors of s[15:0]; a selector with bit 3 set copies
   the sign of its byte (unlike __byte_perm, which masks bit 3 off). */
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

/*
 * The table values of the 8 4-bit indices of q4 (bytes j .. j + 3 of an IQ4_NL body: values j .. j + 3 in the low
 * halves, j + 16 .. j + 19 in the high halves) as exact FP16 pairs: lo = (j, j + 1), (j + 2, j + 3), hi = (j + 16,
 * j + 17), (j + 18, j + 19). t: the table as unsigned bytes value + 128 (iq4_table). The lookup is llama.cpp's
 * get_int_from_table_16 (ggml/src/ggml-cuda/vecdotq.cuh, MIT License; csrc/ggml/vecdotq.cuh) with the table in
 * registers and PTX prmt; the bytes go to FP16 as 1024 + byte (high byte 0x64) less 1152, without the int8 step.
 */
__device__ __forceinline__ void table16_h2(uint32_t q4, const uint32_t (&t)[4], uint32_t (&lo)[2], uint32_t (&hi)[2]) {
  const uint32_t qm = q4 & 0x77777777u;
  const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
  uint32_t tmp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t q = qm >> (16 * i);
    tmp[i] = prmt(prmt(t[0], t[1], q), prmt(t[2], t[3], q), sel >> (16 * i));
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    lo[i] = hsub2_bits(prmt(tmp[i], 0x64646464u, 0x5240u), 0x64806480u);
    hi[i] = hsub2_bits(prmt(tmp[i], 0x64646464u, 0x5341u), 0x64806480u);
  }
}

/* The IQ4_NL table (kvalues_iq4nl) as unsigned bytes value + 128, for table16_h2. */
__device__ __forceinline__ void iq4_table(uint32_t (&t)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) t[i] = __ldg(reinterpret_cast<const uint32_t *>(gguf::kValuesIq4nl) + i) ^ 0x80808080u;
}


/*
 * Q4_K: 256 values in 144 bytes (d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit values). Unit p:
 * qs bytes 32 p .. 32 p + 31; run 0 = their low halves (sub-block 2 p), run 1 = their high halves (2 p + 1, taken as
 * 16 q and the scale divided by 16).
 */
struct GQ4_K {
  static constexpr int kValues = 256, kBytes = 144, kSubs = 1;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint4 hdr, q0, q1;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    return {__ldg(reinterpret_cast<const uint4 *>(blk)), __ldg(reinterpret_cast<const uint4 *>(blk + 16 + 32 * l.p)),
            __ldg(reinterpret_cast<const uint4 *>(blk + 32 + 32 * l.p))};
  }
  /* The scales and mins of sub-blocks 2 p and 2 p + 1 as 16-bit pairs (as llama.cpp's vec_dot_q4_K_q8_1). */
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][1], float (&mn)[2][1]) {
    const uint32_t y = raw.hdr.y, z = raw.hdr.z, w = raw.hdr.w;
    const int sh = 16 * (l.p & 1);
    const uint32_t lo_s = (y >> sh) & 0x3f3fu, lo_m = (z >> sh) & 0x3f3fu;
    const uint32_t hi_s = ((w >> sh) & 0x0f0fu) | (((y >> sh) & 0xc0c0u) >> 2);
    const uint32_t hi_m = (((w >> sh) >> 4) & 0x0f0fu) | (((z >> sh) & 0xc0c0u) >> 2);
    const uint32_t sc = l.p < 2 ? lo_s : hi_s, m = l.p < 2 ? lo_m : hi_m;
    const float d = h2f(raw.hdr.x), dm = h2f(raw.hdr.x >> 16);
    s[0][0] = d * ubyte_f(sc & 0xff);
    s[1][0] = d * 0.0625f * ubyte_f(sc >> 8);
    mn[0][0] = dm * ubyte_f(m & 0xff);
    mn[1][0] = dm * ubyte_f(m >> 8);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x4140, 0x4342>(raw, r, a);
  }
  /* decode with the byte selectors S0 (values 0, 1 of a word) and S1 (values 2, 3). */
  template <uint32_t S0, uint32_t S1>
  static __device__ __forceinline__ void decode_bytes(const Raw &raw, int r, uint32_t (&a)[16]) {
    const uint32_t q[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
    const uint32_t mask = r ? 0x00F000F0u : 0x000F000Fu;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      a[2 * w] = hsub2_bits((__byte_perm(q[w], 0, S0) & mask) | kMagic, kMagic);
      a[2 * w + 1] = hsub2_bits((__byte_perm(q[w], 0, S1) & mask) | kMagic, kMagic);
    }
  }
};

/*
 * Q6_K: 256 values in 210 bytes (128 bytes of the low 4 bits, 64 of the high 2 bits, 16 int8 scales of 16 values, d).
 * Unit p: ql bytes 32 p .. 32 p + 31 and qh bytes 32 (p >> 1) .. + 31; run 0 = values 128 (p >> 1) + 32 (p & 1) + l
 * (low halves, qh bits 2 (p & 1)), run 1 = the same + 64 (high halves, qh bits 2 (p & 1) + 4). The block is 2-byte
 * aligned. A word of ql and qh gives 4 values at once: the 4 bits and the 2 high bits of each byte (masks keep each
 * byte's own bits) as 4 six-bit bytes, then FP16 as 1024 + byte less 1056.
 */
struct GQ6_K {
  static constexpr int kValues = 256, kBytes = 210, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p, sh, base, idx;
  };
  struct Raw {
    uint32_t ql[8], qh[8];
    uint32_t d, sc0, sc1;
  };
  static __device__ __forceinline__ Lane lane(int p) {
    return {p, 2 * (p & 1), 128 * (p >> 1) + 32 * (p & 1), 8 * (p >> 1) + 2 * (p & 1)};
  }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + l.base + 64 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<8>(blk + 32 * l.p, raw.ql);
    load_words<8>(blk + 128 + 32 * (l.p >> 1), raw.qh);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk + 208));
    raw.sc0 = __ldg(reinterpret_cast<const uint16_t *>(blk + 192 + l.idx));
    raw.sc1 = __ldg(reinterpret_cast<const uint16_t *>(blk + 196 + l.idx));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t sc = r ? raw.sc1 : raw.sc0;
      s[r][0] = d * static_cast<float>(static_cast<int8_t>(sc & 0xff));
      s[r][1] = d * static_cast<float>(static_cast<int8_t>(sc >> 8));
      mn[r][0] = mn[r][1] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t bias = 0x64206420u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t lo = r == 0 ? raw.ql[w] : raw.ql[w] >> 4;
      const uint32_t hi = r == 0 ? raw.qh[w] << (4 - l.sh) : raw.qh[w] >> l.sh;
      const uint32_t v = (lo & 0x0F0F0F0Fu) | (hi & 0x30303030u);
      a[2 * w] = hsub2_bits(__byte_perm(v, 0x64646464u, 0x5140), bias);
      a[2 * w + 1] = hsub2_bits(__byte_perm(v, 0x64646464u, 0x5342), bias);
    }
  }
};

/*
 * Q6_KP: Q6_K rows repacked at load into planes (seventy_gguf_q6k_planar): the ql bytes of the row's blocks (128 each),
 * then their qh bytes (64 each), their scales (16 each) and their d (2 each), the row padded to 16 bytes. Same values;
 * unit p of a block reads its 32 ql and 32 qh bytes with 16-byte loads. Decoded as Q6_K.
 */
struct GQ6_KP {
  static constexpr int kValues = 256, kBytes = 210, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = true;
  using Lane = GQ6_K::Lane;
  using Raw = GQ6_K::Raw;
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) { return (k / 256 * 210 + 15) / 16 * 16; }
  static __device__ __forceinline__ Lane lane(int p) { return GQ6_K::lane(p); }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return GQ6_K::koff(b, r, l); }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    const int nb = k / 256;
    Raw raw;
    const uint4 *ql = reinterpret_cast<const uint4 *>(row + b * 128 + 32 * l.p);
    const uint4 *qh = reinterpret_cast<const uint4 *>(row + nb * 128 + b * 64 + 32 * (l.p >> 1));
    const uint4 a0 = __ldg(ql), a1 = __ldg(ql + 1), h0 = __ldg(qh), h1 = __ldg(qh + 1);
    const uint32_t lw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      raw.ql[w] = lw[w];
      raw.qh[w] = hw[w];
    }
    const uint8_t *sc = row + nb * 192 + b * 16;
    raw.sc0 = __ldg(reinterpret_cast<const uint16_t *>(sc + l.idx));
    raw.sc1 = __ldg(reinterpret_cast<const uint16_t *>(sc + l.idx + 4));
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(row + nb * 208 + 2 * b));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][2], float (&mn)[2][2]) {
    GQ6_K::scales(raw, l, s, mn);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    GQ6_K::decode(raw, l, r, a, grid);
  }
};

/*
 * Q5_K: 256 values in 176 bytes (d, dmin, 12 bytes of scales and mins as Q4_K, 32 bytes of the fifth bits qh, 128 of
 * 4-bit values). Unit p: qs bytes 32 p .. 32 p + 31 and all of qh; run 0 = low halves + qh bit 2 p, run 1 = high
 * halves + qh bit 2 p + 1. A word of qs and qh gives 4 five-bit values at once, then FP16 as 1024 + byte less 1024.
 */
struct GQ5_K {
  static constexpr int kValues = 256, kBytes = 176, kSubs = 1;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint4 hdr, h0, h1, q0, q1;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint4 *v = reinterpret_cast<const uint4 *>(row + b * kBytes);
    return {__ldg(v), __ldg(v + 1), __ldg(v + 2), __ldg(v + 3 + 2 * l.p), __ldg(v + 4 + 2 * l.p)};
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][1], float (&mn)[2][1]) {
    const GQ4_K::Raw r4{raw.hdr, raw.q0, raw.q1};
    GQ4_K::scales(r4, GQ4_K::Lane{l.p}, s, mn);
    s[1][0] *= 16.0f;
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x5140, 0x5342>(raw, l, r, a);
  }
  template <uint32_t S0, uint32_t S1>
  static __device__ __forceinline__ void decode_bytes(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16]) {
    const uint32_t q[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
    const uint32_t h[8] = {raw.h0.x, raw.h0.y, raw.h0.z, raw.h0.w, raw.h1.x, raw.h1.y, raw.h1.z, raw.h1.w};
    const int sh = 2 * l.p + r;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t lo = r == 0 ? q[w] : q[w] >> 4;
      const uint32_t v = (lo & 0x0F0F0F0Fu) | (((h[w] >> sh) & 0x01010101u) << 4);
      a[2 * w] = hsub2_bits(__byte_perm(v, 0x64646464u, S0), kMagic);
      a[2 * w + 1] = hsub2_bits(__byte_perm(v, 0x64646464u, S1), kMagic);
    }
  }
};

/*
 * Q4_KT and Q5_KT: Q4_K and Q5_K matrices of n rows (a multiple of 32) in tiles of 32 rows (gguf_tile_k): the 16-byte
 * chunk c of block b of row 32 t + 8 qp + 4 h + j is at ((t nb + b) C + c) 512 + 16 (16 h + 4 qp + j) (nb blocks per
 * row, C = 9 or 11 chunks per block), so the 32 rows of a tile give each chunk as 512 bytes in a row, in the order of
 * the lanes that hold them as rows of A (gguf_kt_kernel). The bytes of each 4-byte word of qh and qs are stored in the
 * order 0, 2, 1, 3. These traits read the tiles for the other kernels; the values are those of Q4_K and Q5_K.
 */
__host__ __device__ __forceinline__ int kt_lane(int r) { return 16 * ((r >> 2) & 1) + 4 * (r >> 3) + (r & 3); }

template <int C>
struct GKTiled {
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) { return static_cast<int64_t>(k / 256) * 16 * C; }
  static __device__ __forceinline__ const uint8_t *row(const uint8_t *w, int r, int k) {
    return w + static_cast<int64_t>(r >> 5) * 32 * row_bytes(k) + 16 * kt_lane(r & 31);
  }
  static __device__ __forceinline__ uint4 chunk(const uint8_t *row, int b, int c) {
    return __ldg(reinterpret_cast<const uint4 *>(row + (b * C + c) * 512));
  }
};

struct GQ4_KT : GQ4_K, GKTiled<9> {
  static constexpr bool kPlanar = true;
  using GKTiled<9>::row_bytes;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    return {chunk(row, b, 0), chunk(row, b, 1 + 2 * l.p), chunk(row, b, 2 + 2 * l.p)};
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x4240, 0x4341>(raw, r, a);
  }
};

struct GQ5_KT : GQ5_K, GKTiled<11> {
  static constexpr bool kPlanar = true;
  using GKTiled<11>::row_bytes;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    return {chunk(row, b, 0), chunk(row, b, 1), chunk(row, b, 2), chunk(row, b, 3 + 2 * l.p),
            chunk(row, b, 4 + 2 * l.p)};
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x5240, 0x5341>(raw, l, r, a);
  }
};

/* (a & b) | c in one LOP3 (b an immediate, c a register). */
template <uint32_t B>
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "n"(B), "r"(c));
  return r;
}

/* (a & b) | c | (d & e) in two LOP3s. */
template <uint32_t B, uint32_t E>
__device__ __forceinline__ uint32_t and_or_and(uint32_t a, uint32_t c, uint32_t d) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(d), "n"(E), "r"(and_or<B>(a, c)));
  return r;
}

/*
 * Q6_KT: Q6_K matrices of n rows (a multiple of 32) in tiles of 32 rows (gguf_tile_k): per tile and block of 256
 * values 6720 bytes, 13 chunks of 512 bytes (chunk c of the 32 rows in the order of the lanes, as Q4_KT) and then the d
 * of the 32 rows (2 bytes each, in the same order). Chunk 0 holds the 16 scales. Unit u = 2 n + j (runs h = 0, 1: the
 * values 128 n + 64 h + 32 j + l, l < 32): chunks 1 + 3 u and 2 + 3 u hold its ql bytes 64 n + 32 j .. + 31 (each
 * 4-byte word in the byte order 0, 2, 1, 3), chunk 3 + 3 u the high bit pairs of its 64 values: bits 16 o + 2 (2 g + h)
 * of word w hold the pair of value l = 8 w + 2 g + o of run h (g < 4, o < 2). Run 0 decodes to 1024 + q, run 1 to
 * 1024 + 16 q (its scales over 16). The row of the general kernels carries its lane: tile row + 16 lane + lane / 4
 * (the tiles start at multiples of 64 bytes).
 */
template <int Hi>
__device__ __forceinline__ void kt6_decode(const uint4 &q0, const uint4 &q1, const uint4 &qh, uint32_t magic,
                                           uint32_t (&a)[16]) {
  constexpr uint32_t kMask = Hi ? 0x00F000F0u : 0x000F000Fu, kBits = Hi ? 0x03000300u : 0x00300030u;
  constexpr uint32_t kBias = Hi ? 0x66006600u : 0x64206420u;
  const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  const uint32_t h[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
  for (int w = 0; w < 8; ++w) {
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      const int sh = 4 + 2 * Hi - 4 * (2 * (w & 1) + o);
      const uint32_t hs = sh >= 0 ? h[w >> 1] << sh : h[w >> 1] >> -sh;
      a[2 * w + o] = hsub2_bits(and_or_and<kMask, kBits>(o ? q[w] >> 8 : q[w], magic, hs), kBias);
    }
  }
}

/* A signed byte (the low 8 bits of v) as FP32 (exact, without I2F). */
__device__ __forceinline__ float sbyte_f(uint32_t v) {
  return __uint_as_float(0x4B000000u | ((v & 0xffu) ^ 0x80u)) - 8388736.0f;
}

struct GQ6_KT : GQ6_K {
  static constexpr bool kPlanar = true;
  static constexpr int kBlock = 6720;
  struct Raw {
    uint4 q0, q1, h;
    uint2 sc;
    uint32_t d;
  };
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) { return static_cast<int64_t>(k / 256) * 210; }
  static __device__ __forceinline__ const uint8_t *row(const uint8_t *w, int r, int k) {
    const int ln = kt_lane(r & 31);
    return w + static_cast<int64_t>(r >> 5) * 32 * row_bytes(k) + 16 * ln + (ln >> 2);
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(row);
    const int ln = static_cast<int>(((u >> 4) & 3) | ((u & 7) << 2));
    const uint8_t *blk = row - (u & 7) + b * kBlock;
    const uint4 *c = reinterpret_cast<const uint4 *>(blk);
    Raw raw;
    raw.q0 = __ldg(c + 32 * (1 + 3 * l.p));
    raw.q1 = __ldg(c + 32 * (2 + 3 * l.p));
    raw.h = __ldg(c + 32 * (3 + 3 * l.p));
    raw.sc = __ldg(reinterpret_cast<const uint2 *>(blk) + (l.p >> 1));
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk - 16 * ln + 13 * 512) + ln);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d);
    const int sh = 16 * (l.p & 1);
    s[0][0] = d * sbyte_f(raw.sc.x >> sh);
    s[0][1] = d * sbyte_f(raw.sc.x >> (sh + 8));
    s[1][0] = d * 0.0625f * sbyte_f(raw.sc.y >> sh);
    s[1][1] = d * 0.0625f * sbyte_f(raw.sc.y >> (sh + 8));
    mn[0][0] = mn[0][1] = mn[1][0] = mn[1][1] = 0.0f;
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    if (r == 0)
      kt6_decode<0>(raw.q0, raw.q1, raw.h, kMagic, a);
    else
      kt6_decode<1>(raw.q0, raw.q1, raw.h, kMagic, a);
  }
};

/* Q8_0: 32 values in 34 bytes (d, 32 int8). Unit p: blocks 8 b + 2 p + r (run r); 2-byte aligned. */
struct GQ8_0 {
  static constexpr int kValues = 32, kBytes = 34, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2][8];
    uint32_t d[2];
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(reinterpret_cast<const uint16_t *>(blk));
      load_words<8>(blk + 2, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int w = 0; w < 8; ++w) i8x4_h2(raw.q[r][w], a[2 * w], a[2 * w + 1]);
  }
};

/* IQ4_NL: 32 values in 18 bytes (d, 16 bytes of 4-bit indices into the 16 values of IQ4_NL: values 0 .. 15 the low
   halves, 16 .. 31 the high halves). Unit p: blocks 8 b + 2 p + r (run r); 2-byte aligned. */
struct GIQ4_NL {
  static constexpr int kValues = 32, kBytes = 18, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
    uint32_t t[4];
  };
  struct Raw {
    uint32_t q[2][4];
    uint32_t d[2];
  };
  static __device__ __forceinline__ Lane lane(int p) {
    Lane l{p, {}};
    iq4_table(l.t);
    return l;
  }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(reinterpret_cast<const uint16_t *>(blk));
      load_words<4>(blk + 2, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t lo[2], hi[2];
      table16_h2(raw.q[r][w], l.t, lo, hi);
      a[2 * w] = lo[0];
      a[2 * w + 1] = lo[1];
      a[8 + 2 * w] = hi[0];
      a[8 + 2 * w + 1] = hi[1];
    }
  }
};

/* MXFP4: 32 values in 17 bytes (an E8M0 scale e, then 4-bit E2M1 codes laid out as IQ4_NL's indices); the table is
   ggml's doubled E2M1 values, the scale 2^(e - 128). Unit p: blocks 8 b + 2 p + r (run r); 1-byte aligned. */
struct GMXFP4 : GIQ4_NL {
  static constexpr int kBytes = 17;
  static __device__ __forceinline__ Lane lane(int p) {
    Lane l{p, {}};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      l.t[i] = __ldg(reinterpret_cast<const uint32_t *>(gguf::kValuesMxfp4) + i) ^ 0x80808080u;
    return l;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(blk);
      load_words<4>(blk + 1, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t e = raw.d[r];
      s[r][0] = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
      mn[r][0] = 0.0f;
    }
  }
};

/* IQ4_XS: 256 values in 136 bytes (d, 2 bytes of the high scale bits, 4 of the low, 128 bytes of 4-bit indices as
   IQ4_NL per sub-block of 32). Unit p: sub-blocks 2 p + r (run r). 8-byte aligned. */
struct GIQ4_XS {
  static constexpr int kValues = 256, kBytes = 136, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
    uint32_t t[4];
  };
  struct Raw {
    uint2 hdr;
    uint2 q[4];
  };
  static __device__ __forceinline__ Lane lane(int p) {
    Lane l{p, {}};
    iq4_table(l.t);
    return l;
  }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint2 *blk = reinterpret_cast<const uint2 *>(row + b * kBytes);
    Raw raw;
    raw.hdr = __ldg(blk);
#pragma unroll
    for (int i = 0; i < 4; ++i) raw.q[i] = __ldg(blk + 1 + 4 * l.p + i);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.hdr.x);
    const uint32_t sh = raw.hdr.x >> 16, sl = (raw.hdr.y >> (8 * l.p)) & 0xff;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int ib = 2 * l.p + r;
      const int ls = static_cast<int>(((sl >> (4 * r)) & 15) | (((sh >> (2 * ib)) & 3) << 4));
      s[r][0] = d * static_cast<float>(ls - 32);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t q[4] = {raw.q[2 * r].x, raw.q[2 * r].y, raw.q[2 * r + 1].x, raw.q[2 * r + 1].y};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t lo[2], hi[2];
      table16_h2(q[w], l.t, lo, hi);
      a[2 * w] = lo[0];
      a[2 * w + 1] = lo[1];
      a[8 + 2 * w] = hi[0];
      a[8 + 2 * w + 1] = hi[1];
    }
  }
};

/* IQ2_S: 256 values in 82 bytes (d; 32 grid index bytes, 32 sign bytes; 8 bytes of the 2 high index bits; 8 bytes of
   4-bit scales, one per 16 values). Group l (8 values) of sub-block ib: grid kIq2sGrid[qs[4 ib + l] | high bits],
   signs qs[32 + 4 ib + l]; value = d (2 sc + 1) / 8 * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned. */
struct GIQ2_S {
  static constexpr int kValues = 256, kBytes = 82, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 2048;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq2sGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t idx[2], sg[2];
    uint32_t d, qh, sc;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<2>(blk + 2 + 8 * l.p, raw.idx);
    load_words<2>(blk + 34 + 8 * l.p, raw.sg);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    raw.qh = __ldg(reinterpret_cast<const uint16_t *>(blk + 66 + 2 * l.p));
    raw.sc = __ldg(reinterpret_cast<const uint16_t *>(blk + 74 + 2 * l.p));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d) * 0.125f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t sc = (raw.sc >> (8 * r)) & 0xff;
      s[r][0] = d * static_cast<float>(2 * (sc & 15) + 1);
      s[r][1] = d * static_cast<float>(2 * (sc >> 4) + 1);
      mn[r][0] = mn[r][1] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = (raw.qh >> (8 * r)) & 0xff;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t idx = ((raw.idx[r] >> (8 * g)) & 0xff) | (((qh >> (2 * g)) & 3) << 8);
      const uint2 gv = *reinterpret_cast<const uint2 *>(grid + 2 * idx);
      const uint32_t sg = (raw.sg[r] >> (8 * g)) & 0xff;
      grid_h2(gv.x, sg, a[4 * g], a[4 * g + 1]);
      grid_h2(gv.y, sg >> 4, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* IQ3_XXS: 256 values in 98 bytes (d; 64 grid index bytes, 4 values each; 8 words: 4 sign indices of 7 bits and a
   4-bit scale per sub-block). value = d (2 sc + 1) / 4 * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned. */
struct GIQ3_XXS {
  static constexpr int kValues = 256, kBytes = 98, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 256;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq3xxsGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4], aux[2];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<4>(blk + 2 + 16 * l.p, raw.q);
    load_words<2>(blk + 66 + 8 * l.p, raw.aux);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d) * 0.25f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * (raw.aux[r] >> 28) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t sg = ksigns((raw.aux[r] >> (7 * g)) & 127);
      const uint32_t word = raw.q[2 * r + (g >> 1)] >> (16 * (g & 1));
      const uint32_t i0 = word & 0xff, i1 = (word >> 8) & 0xff;
      grid_h2(grid[i0], sg, a[4 * g], a[4 * g + 1]);
      grid_h2(grid[i1], sg >> 4, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* IQ3_S: 256 values in 110 bytes (d; 64 grid index bytes; 8 bytes of the ninth index bits; 32 sign bytes; 4 bytes of
   4-bit scales, one per sub-block). value = d (2 sc + 1) * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned. */
struct GIQ3_S {
  static constexpr int kValues = 256, kBytes = 110, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 512;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq3sGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4], sg[2];
    uint32_t d, qh, sc;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<4>(blk + 2 + 16 * l.p, raw.q);
    load_words<2>(blk + 74 + 8 * l.p, raw.sg);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    raw.qh = __ldg(reinterpret_cast<const uint16_t *>(blk + 66 + 2 * l.p));
    raw.sc = __ldg(blk + 106 + l.p);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * ((raw.sc >> (4 * r)) & 15) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = (raw.qh >> (8 * r)) & 0xff;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t word = raw.q[2 * r + (g >> 1)] >> (16 * (g & 1));
      const uint32_t i0 = (word & 0xff) | (((qh >> (2 * g)) & 1) << 8);
      const uint32_t i1 = ((word >> 8) & 0xff) | (((qh >> (2 * g + 1)) & 1) << 8);
      const uint32_t sg = (raw.sg[r] >> (8 * g)) & 0xff;
      grid_h2(grid[i0], sg, a[4 * g], a[4 * g + 1]);
      grid_h2(grid[i1], sg >> 4, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* Q2_0: 64 values in 18 bytes (d, 16 bytes of 2-bit q; value v at byte v / 4, bits 2 (v % 4); value = d (q - 1)).
   Unit p: block 4 b + p; run r = its values 32 r .. 32 r + 31. 2-byte aligned. */
struct GQ2_0 {
  static constexpr int kValues = 64, kBytes = 18, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + (4 * b + l.p) * kBytes;
    Raw raw;
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    load_words<4>(blk + 2, raw.q);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    s[0][0] = s[1][0] = h2f(raw.d);
    mn[0][0] = mn[1][0] = 0.0f;
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t bias = 0x64016401u;
#pragma unroll
    for (int w = 0; w < 2; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t v = __byte_perm(raw.q[2 * r + w], 0, 0x4440 + i) * 0x4001u;
        a[8 * w + 2 * i] = hsub2_bits((v & 0x00030003u) | kMagic, bias);
        a[8 * w + 2 * i + 1] = hsub2_bits(((v >> 4) & 0x00030003u) | kMagic, bias);
      }
  }
};


/*
 * Q8_0P, IQ4_NLP, Q2_0P: Q8_0, IQ4_NL and Q2_0 rows repacked at load (seventy.ops.kernels.gguf_planar): the bodies of
 * the row's blocks (the bytes after d) first, then the d of each block, the row padded to 16 bytes. Same values; a
 * unit's bodies come in 16-byte loads. Decoded as the original type.
 */
template <class B, int kBody>
struct GPlanarHeadD {
  static constexpr int kValues = B::kValues, kBytes = B::kBytes, kSubs = B::kSubs;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = B::kMid;
  static constexpr bool kPlanar = true;
  using Lane = typename B::Lane;
  using Raw = typename B::Raw;
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) {
    return (static_cast<int64_t>(k / kValues) * (kBody + 2) + 15) / 16 * 16;
  }
  static __device__ __forceinline__ Lane lane(int p) { return B::lane(p); }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return B::koff(b, r, l); }
  static __device__ __forceinline__ const uint16_t *dptr(const uint8_t *row, int k, int bi) {
    return reinterpret_cast<const uint16_t *>(row + static_cast<int64_t>(k / kValues) * kBody) + bi;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][kSubs],
                                                float (&mn)[2][kSubs]) {
    B::scales(raw, l, s, mn);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    B::decode(raw, l, r, a, grid);
  }
};

struct GQ8_0P : GPlanarHeadD<GQ8_0, 32> {
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int bi = 8 * b + 2 * l.p + r;
      const uint4 *body = reinterpret_cast<const uint4 *>(row + bi * 32);
      const uint4 q0 = __ldg(body), q1 = __ldg(body + 1);
      const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) raw.q[r][i] = w[i];
      raw.d[r] = __ldg(dptr(row, k, bi));
    }
    return raw;
  }
};

struct GIQ4_NLP : GPlanarHeadD<GIQ4_NL, 16> {
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int bi = 8 * b + 2 * l.p + r;
      const uint4 q = __ldg(reinterpret_cast<const uint4 *>(row + bi * 16));
      raw.q[r][0] = q.x;
      raw.q[r][1] = q.y;
      raw.q[r][2] = q.z;
      raw.q[r][3] = q.w;
      raw.d[r] = __ldg(dptr(row, k, bi));
    }
    return raw;
  }
};

struct GQ2_0P : GPlanarHeadD<GQ2_0, 16> {
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    Raw raw;
    const int bi = 4 * b + l.p;
    const uint4 q = __ldg(reinterpret_cast<const uint4 *>(row + bi * 16));
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.q[2] = q.z;
    raw.q[3] = q.w;
    raw.d = __ldg(dptr(row, k, bi));
    return raw;
  }
};

template <class F>
__host__ __device__ __forceinline__ int64_t format_row_bytes(int k) {
  if constexpr (F::kPlanar) {
    return F::row_bytes(k);
  } else {
    return static_cast<int64_t>(k / F::kValues) * F::kBytes;
  }
}

template <class F, class = void>
struct is_tiled : std::false_type {};
template <class F>
struct is_tiled<F, std::void_t<decltype(&F::row)>> : std::true_type {};

/* Row r of a matrix of rows of k values at w. */
template <class F>
__device__ __forceinline__ const uint8_t *format_row(const uint8_t *w, int r, int k) {
  if constexpr (is_tiled<F>::value) {
    return F::row(w, r, k);
  } else {
    return w + static_cast<int64_t>(r) * format_row_bytes<F>(k);
  }
}

template <class F>
__device__ __forceinline__ typename F::Raw format_load(const uint8_t *row, int b, const typename F::Lane &l, int k) {
  if constexpr (F::kPlanar) {
    return F::load(row, b, l, k);
  } else {
    return F::load(row, b, l);
  }
}

__device__ __forceinline__ void mma_zero(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  const float z = 0.0f;
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%12,%12,%12,%12,%12,%12,%12};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}


/*
 * Copies an IQ codebook of n words (a multiple of 4, 16-byte aligned) to shared memory with all of a thread's 16-byte
 * loads issued before its stores (THREADS threads).
 */
template <int THREADS, int N>
__device__ __forceinline__ void stage_grid(uint32_t *dst, const uint32_t *src, int tid) {
  constexpr int kV = N / 4, kPer = (kV + THREADS - 1) / THREADS;
  uint4 v[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (tid + THREADS * i < kV) v[i] = __ldg(reinterpret_cast<const uint4 *>(src) + tid + THREADS * i);
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (tid + THREADS * i < kV) reinterpret_cast<uint4 *>(dst)[tid + THREADS * i] = v[i];
}

template <int Q>
__device__ __forceinline__ void mma_run(float (&c)[8], const uint32_t *a, const uint32_t *b) {
  mma_zero(c, a[0], a[1], b[0], b[1]);
#pragma unroll
  for (int q = 1; q < Q; ++q) mma_m8n8k4(c, a[2 * q], a[2 * q + 1], b[2 * q], b[2 * q + 1]);
}

/* The body of gguf_gemv_kernel and gguf_gemv_short_kernel. */
template <class F, int NT, int R, bool kStage, bool kTail, int W, bool kPre, int G = 1, bool kDual = false>
__device__ __forceinline__ void gguf_gemv_body(
    void *out, int out_ld, const half *x, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, const uint8_t *const *wptrs2, const uint8_t *wbase2) {
  constexpr int S = F::kSubs, kQ = 8 / S;
  __shared__ float part[G][W > 1 ? W - 1 : 1][8][R * NT * 8];
  const int live = order != nullptr ? *num_slots : 1;
  if (blockIdx.y >= live) return;
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) % W, gi = (threadIdx.x >> 5) / W;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  __shared__ __align__(16) uint32_t grid_s[F::kGrid > 0 ? F::kGrid : 1];
  if constexpr (F::kGrid > 0) {
    const uint32_t *src = F::grid_src();
    stage_grid<W * G * 32, (F::kGrid > 0 ? F::kGrid : 4)>(grid_s, src, threadIdx.x);
    __syncthreads();
  }
  const typename F::Lane L = F::lane(p);
  extern __shared__ uint4 staged[];
  for (int slot = blockIdx.y; slot < live; slot += gridDim.y) {
  int e = 0, start = 0, m = cols;
  if (order != nullptr) {
    e = slot_expert[slot];
    start = slot_start[slot];
    m = min(slot_count[slot], 8 * NT);
  }
  const half *xr[NT];
  if (kStage) {
    const int words = k / 8;
    for (int c = threadIdx.x >> 5; c < m; c += W * G) {
      const int xrow = order == nullptr ? c : (compact & 1) ? start + c : order[start + c] / row_div;
      const uint4 *src = reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(xrow) * k);
      for (int v = lane; v < words; v += 32) staged[c * (words + 1) + v] = __ldg(src + v);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) xr[t] = reinterpret_cast<const half *>(staged) + ((8 * t + i) % m) * (k + 8);
  } else {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int c = (8 * t + i) % m;
      const int xrow = order == nullptr ? c : (compact & 1) ? start + c : order[start + c] / row_div;
      xr[t] = x + static_cast<int64_t>(xrow) * k;
    }
  }
  const int steps = (k + 255) / 256;
  const uint8_t *w = order == nullptr      ? wbase
                     : wptrs != nullptr ? wptrs[e]
                                        : wbase + static_cast<int64_t>(e) * w_stride;
  const int row0 = (blockIdx.x * G + gi) * 8 * (kDual ? 1 : R);
  const uint8_t *rows[R];
  if constexpr (kDual) {
    const uint8_t *w2 = order == nullptr      ? wbase2
                        : wptrs2 != nullptr ? wptrs2[e]
                                            : wbase2 + static_cast<int64_t>(e) * w_stride;
    rows[0] = format_row<F>(w, min(row0 + i, n - 1), k);
    rows[R - 1] = format_row<F>(w2, min(row0 + i, n - 1), k);
  } else {
#pragma unroll
    for (int g = 0; g < R; ++g) rows[g] = format_row<F>(w, min(row0 + 8 * g + i, n - 1), k);
  }
  float tot[R][NT][8];
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[g][t][j] = 0.0f;
  typename F::Raw ahead[R];
  if (kPre && warp < steps) {
    const int b = !kTail || 256 * warp + 64 * p < k ? warp : 0;
#pragma unroll
    for (int g = 0; g < R; ++g) ahead[g] = format_load<F>(rows[g], b, L, k);
  }
  for (int bs = warp; bs < steps; bs += W) {
    const bool ok = !kTail || 256 * bs + 64 * p < k;
    const int b = ok ? bs : 0;
    const typename F::Lane LL = kTail && !ok ? F::lane(0) : L;
    typename F::Raw raw[R];
    if (kPre) {
#pragma unroll
      for (int g = 0; g < R; ++g) raw[g] = ahead[g];
      if (bs + W < steps) {
        const int bn = !kTail || 256 * (bs + W) + 64 * p < k ? bs + W : 0;
#pragma unroll
        for (int g = 0; g < R; ++g) ahead[g] = format_load<F>(rows[g], bn, L, k);
      }
    } else {
#pragma unroll
      for (int g = 0; g < R; ++g) raw[g] = format_load<F>(rows[g], b, LL, k);
    }
    float s[R][2][S], mn[R][2][S];
#pragma unroll
    for (int g = 0; g < R; ++g) {
      F::scales(raw[g], LL, s[g], mn[g]);
      if (kTail && !ok) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int h = 0; h < S; ++h) s[g][r][h] = mn[g][r][h] = 0.0f;
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint32_t bx[NT][16];
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint4 *xp = reinterpret_cast<const uint4 *>(xr[t] + F::koff(b, r, LL));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint4 q = kStage ? xp[v] : __ldg(xp + v);
          bx[t][4 * v] = q.x;
          bx[t][4 * v + 1] = q.y;
          bx[t][4 * v + 2] = q.z;
          bx[t][4 * v + 3] = q.w;
        }
      }
      float s0[R][S], s1[R][S], m0[R][S], m1[R][S];
#pragma unroll
      for (int g = 0; g < R; ++g)
#pragma unroll
        for (int h = 0; h < S; ++h) {
          s0[g][h] = __shfl_sync(0xffffffffu, s[g][r][h], src0);
          s1[g][h] = __shfl_sync(0xffffffffu, s[g][r][h], src1);
          if (F::kMin) {
            m0[g][h] = __shfl_sync(0xffffffffu, mn[g][r][h], src0);
            m1[g][h] = __shfl_sync(0xffffffffu, mn[g][r][h], src1);
          }
        }
      float sx[NT][S][8];
      if (F::kMin) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int h = 0; h < S; ++h) {
            mma_zero(sx[t][h], kOnes, kOnes, bx[t][2 * kQ * h], bx[t][2 * kQ * h + 1]);
#pragma unroll
            for (int q = 1; q < kQ; ++q)
              mma_m8n8k4(sx[t][h], kOnes, kOnes, bx[t][2 * kQ * h + 2 * q], bx[t][2 * kQ * h + 2 * q + 1]);
          }
      }
#pragma unroll
      for (int g = 0; g < R; ++g) {
        uint32_t a[16];
        F::decode(raw[g], LL, r, a, grid_s);
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int h = 0; h < S; ++h) {
            float c[8];
            mma_run<kQ>(c, a + 2 * kQ * h, bx[t] + 2 * kQ * h);
            if (F::kMin) {
#pragma unroll
              for (int j = 0; j < 8; ++j)
                tot[g][t][j] = fmaf(-((j & 2) ? m1[g][h] : m0[g][h]), sx[t][h][j],
                                    fmaf((j & 2) ? s1[g][h] : s0[g][h], c[j], tot[g][t][j]));
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) tot[g][t][j] = fmaf((j & 2) ? s1[g][h] : s0[g][h], c[j], tot[g][t][j]);
            }
          }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        tot[g][t][j] += __shfl_xor_sync(0xffffffffu, tot[g][t][j], 4);
        tot[g][t][j] += __shfl_xor_sync(0xffffffffu, tot[g][t][j], 8);
      }
  if (W > 1 && warp > 0 && p == 0) {
#pragma unroll
    for (int g = 0; g < R; ++g)
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) part[gi][warp - 1][i][(g * NT + t) * 8 + j] = tot[g][t][j];
  }
  if (W > 1) __syncthreads();
  if (kDual && warp == 0 && p == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float gv = tot[0][t][j], uv = tot[R - 1][t][j];
        for (int q = 0; q < W - 1; ++q) {
          gv += part[gi][q][i][(0 * NT + t) * 8 + j];
          uv += part[gi][q][i][((R - 1) * NT + t) * 8 + j];
        }
        const int wr = row0 + ra + 2 * ((j >> 1) & 1);
        const int c = 8 * t + (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
        if (wr >= n || c >= m) continue;
        const int pr = order == nullptr ? c : order[start + c];
        const int64_t orow = order == nullptr ? c : (compact & 2) ? start + c : pr;
        const float g16 = __half2float(__float2half_rn(gv)), u16 = __half2float(__float2half_rn(uv));
        static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(g16 / (1.0f + expf(-g16)) * u16);
      }
  }
  if (!kDual && warp == 0 && p == 0) {
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = tot[g][t][j];
#pragma unroll
        for (int q = 0; q < W - 1; ++q) v += part[gi][q][i][(g * NT + t) * 8 + j];
        const int wr = row0 + 8 * g + ra + 2 * ((j >> 1) & 1);
        const int c = 8 * t + (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
        if (wr >= n || c >= m) continue;
        const int pr = order == nullptr ? c : order[start + c];
        const int64_t orow = order == nullptr ? c : (compact & 2) ? start + c : pr;
        if (pair_weight != nullptr)
          static_cast<float *>(out)[orow * n + wr] = v * pair_weight[pr];
        else if (compact & 4)
          static_cast<float *>(out)[orow * out_ld + wr] = v;
        else
          static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(v);
      }
  }
  __syncthreads();
  }
}

template <class F, int NT, int R, bool kStage, bool kTail, int W, bool kPre, int G = 1, bool kDual = false>
__global__ void __launch_bounds__(W * G * 32) gguf_gemv_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, const uint8_t *const *wptrs2 = nullptr, const uint8_t *wbase2 = nullptr) {
  gguf_gemv_body<F, NT, R, kStage, kTail, W, kPre, G, kDual>(out, out_ld, x, row_div, k, n, cols, wptrs, wbase,
      w_stride, order, slot_expert, slot_start, slot_count, num_slots, pair_weight, compact, wptrs2, wbase2);
}

/* Short rows of 32-value blocks with a partial last step (the expert down of k 640), at most 8 activation rows:
   gguf_gemv_kernel<F, 1, 1, false, true, 1, true, 4> held to 128 registers (16 warps per SM), so the prefetch of
   the next step does not cost occupancy. */
template <class F>
__global__ void __launch_bounds__(128, 4) gguf_gemv_short_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, const uint8_t *const *wptrs2 = nullptr, const uint8_t *wbase2 = nullptr) {
  gguf_gemv_body<F, 1, 1, false, true, 1, true, 4>(out, out_ld, x, row_div, k, n, cols, wptrs, wbase, w_stride,
      order, slot_expert, slot_start, slot_count, num_slots, pair_weight, compact, wptrs2, wbase2);
}


/*
 * gguf_moe_gemm_kernel (prefill): the plan's slots of up to 64 pairs (moe_plan_large) times their expert's rows. A
 * block of 4 warps takes 128 weight rows and one slot, k in units of 64 values. Each thread decodes its own row's unit
 * to exact FP16 integers (8 rows per quad pair, as gguf_gemv_kernel), the slot's activations of the unit wait in shared
 * memory (two buffers: the next unit's loads are in flight during the products), and each run of 32 (or 16) values
 * goes through mma.m8n8k4 with FP32 sums and the FP32 scale epilogue of gguf_gemv_kernel (for min formats less the
 * min times the run's activation sum). The output tile goes out through shared memory in coalesced rows.
 */
constexpr int kGemmBlocks = 2;
constexpr int kGemmWarps = 4, kGemmRows = 32 * kGemmWarps, kGemmPairs = 64, kGemmLd = 72, kGemmCld = kGemmRows + 1;
constexpr int kGemmXBytes = 2 * kGemmPairs * kGemmLd * 2, kGemmCBytes = kGemmPairs / 2 * kGemmCld * 4;
constexpr int kGemmSmem = kGemmXBytes > kGemmCBytes ? kGemmXBytes : kGemmCBytes;

template <class F>
__global__ void __launch_bounds__(32 * kGemmWarps, kGemmBlocks) gguf_moe_gemm_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact) {
  constexpr int S = F::kSubs, kQ = 8 / S;
  __shared__ __align__(16) uint8_t smem[kGemmSmem];
  __shared__ __align__(16) uint32_t grid_s[F::kGrid > 0 ? F::kGrid : 1];
  __shared__ float sxs[2][kGemmPairs][2 * S];
  __shared__ int64_t xrow_s[kGemmPairs], orow_s[kGemmPairs];
  __shared__ float pw_s[kGemmPairs];
  half(*xs)[kGemmPairs][kGemmLd] = reinterpret_cast<half(*)[kGemmPairs][kGemmLd]>(smem);
  const int slot = blockIdx.y;
  if (slot >= *num_slots) return;
  const int e = slot_expert[slot], start = slot_start[slot];
  const int m = min(slot_count[slot], kGemmPairs);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  if constexpr (F::kGrid > 0) {
    const uint32_t *src = F::grid_src();
    stage_grid<32 * kGemmWarps, (F::kGrid > 0 ? F::kGrid : 4)>(grid_s, src, tid);
  }
  if (tid < kGemmPairs) {
    const int c = min(tid, m - 1);
    const int pr = order[start + c];
    xrow_s[tid] = static_cast<int64_t>((compact & 1) ? start + c : pr / row_div) * k;
    orow_s[tid] = (compact & 2) ? start + c : pr;
    pw_s[tid] = pair_weight != nullptr ? pair_weight[pr] : 1.0f;
  }
  __syncthreads();
  const uint8_t *w = wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride;
  const int row0 = blockIdx.x * kGemmRows;
  const uint8_t *rowp = format_row<F>(w, min(row0 + 32 * warp + 8 * p + i, n - 1), k);
  const int units = k / 64;
  const int xc = tid >> 3, xr = (tid >> 2) & 1, xo = 8 * (tid & 3);
  uint4 xn[4];
  auto xload = [&](int u) {
    const int kb = F::koff(u >> 2, xr, F::lane(u & 3)) + xo;
#pragma unroll
    for (int v = 0; v < 4; ++v) xn[v] = __ldg(reinterpret_cast<const uint4 *>(x + xrow_s[xc + 16 * v] + kb));
  };
  auto xstore = [&](int buf) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      *reinterpret_cast<uint4 *>(&xs[buf][xc + 16 * v][32 * xr + xo]) = xn[v];
      if constexpr (F::kMin) {
        const uint32_t wv[4] = {xn[v].x, xn[v].y, xn[v].z, xn[v].w};
        float sum = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&wv[q]));
          sum += f.x + f.y;
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (S == 1) sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if ((tid & (S == 1 ? 3 : 1)) == 0) sxs[buf][xc + 16 * v][S * xr + (S == 1 ? 0 : (tid >> 1) & 1)] = sum;
      }
    }
  };
  float acc[8][8];
#pragma unroll
  for (int cg = 0; cg < 8; ++cg)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[cg][j] = 0.0f;
  xload(0);
  xstore(0);
  typename F::Raw raw = format_load<F>(rowp, 0, F::lane(0), k);
  __syncthreads();
  for (int u = 0; u < units; ++u) {
    const int buf = u & 1;
    const typename F::Lane L = F::lane(u & 3);
    const bool more = u + 1 < units;
    typename F::Raw nraw = raw;
    if (more) {
      xload(u + 1);
      nraw = format_load<F>(rowp, (u + 1) >> 2, F::lane((u + 1) & 3), k);
    }
    float s[2][S], mn[2][S];
    F::scales(raw, L, s, mn);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint32_t a[16];
      F::decode(raw, L, r, a, grid_s);
      float s0[S], s1[S], m0[S], m1[S];
#pragma unroll
      for (int h = 0; h < S; ++h) {
        s0[h] = __shfl_sync(0xffffffffu, s[r][h], src0);
        s1[h] = __shfl_sync(0xffffffffu, s[r][h], src1);
        if constexpr (F::kMin) {
          m0[h] = __shfl_sync(0xffffffffu, mn[r][h], src0);
          m1[h] = __shfl_sync(0xffffffffu, mn[r][h], src1);
        }
      }
#pragma unroll
      for (int g4 = 0; g4 < 2; ++g4) {
        if (32 * g4 >= m) break;
#pragma unroll
        for (int h = 0; h < S; ++h) {
          float c[4][8];
#pragma unroll
          for (int qq = 0; qq < kQ / 2; ++qq) {
            uint4 bq[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
              bq[t] = *reinterpret_cast<const uint4 *>(&xs[buf][32 * g4 + 8 * t + i][32 * r + (32 / S) * h + 8 * qq]);
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
              const uint32_t a0 = a[2 * kQ * h + 4 * qq + 2 * q2], a1 = a[2 * kQ * h + 4 * qq + 2 * q2 + 1];
#pragma unroll
              for (int t = 0; t < 4; ++t) {
                const uint32_t b0 = q2 ? bq[t].z : bq[t].x, b1 = q2 ? bq[t].w : bq[t].y;
                if (qq == 0 && q2 == 0)
                  mma_zero(c[t], a0, a1, b0, b1);
                else
                  mma_m8n8k4(c[t], a0, a1, b0, b1);
              }
            }
          }
#pragma unroll
          for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int cg = 4 * g4 + t;
              const float sc = (j & 2) ? s1[h] : s0[h];
              if constexpr (F::kMin) {
                const float sx = sxs[buf][8 * cg + (j & 1) + (lane & 2) + (j & 4)][S * r + h];
                acc[cg][j] = fmaf(-((j & 2) ? m1[h] : m0[h]), sx, fmaf(sc, c[t][j], acc[cg][j]));
              } else {
                acc[cg][j] = fmaf(sc, c[t][j], acc[cg][j]);
              }
            }
        }
      }
    }
    if (more) {
      xstore(buf ^ 1);
      raw = nraw;
    }
    __syncthreads();
  }
  float *cs = reinterpret_cast<float *>(smem);
#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    if (32 * hp >= m) break;
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        cs[(8 * t + (j & 1) + (lane & 2) + (j & 4)) * kGemmCld + 32 * warp + 8 * p + ra + (j & 2)] =
            acc[4 * hp + t][j];
    __syncthreads();
    const int mh = min(m - 32 * hp, 32);
    for (int idx = tid; idx < kGemmRows * mh; idx += 32 * kGemmWarps) {
      const int cl = idx / kGemmRows, r = idx % kGemmRows, c = 32 * hp + cl;
      const int wr = row0 + r;
      if (wr >= n) continue;
      const float v = cs[cl * kGemmCld + r];
      const int64_t orow = orow_s[c];
      if (pair_weight != nullptr)
        static_cast<float *>(out)[orow * n + wr] = v * pw_s[c];
      else if (compact & 4)
        static_cast<float *>(out)[orow * out_ld + wr] = v;
      else
        static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(v);
    }
    __syncthreads();
  }
}


/*
 * Q8_0T (gguf_tile in seventy/ops/kernels.py): dense Q8_0 weights in tiles of 32 rows. The k values of a tile are cut
 * into steps of 64 values (two Q8_0 blocks) of 2176 bytes: first the int8 values in 4 groups of 32 lanes x 16 bytes
 * (group v: values 16 v .. 16 v + 15 of the step for the lane's row), then 4 bytes per lane (the d of the two
 * blocks). Lane l holds row 8 qp + i of the tile, qp = (l >> 2) & 3, i = (l & 3) + 4 (l >> 4): the row of A that the
 * lane holds in the m8n8k4 product of quad pair qp. A warp loads 512 contiguous bytes at a time, and its 4 quad pairs
 * use the same activations (the same k).
 *
 * gguf_q8t_kernel and gguf_q8t_staged_kernel: out[c][j] = W[j] . x[c] for up to 32 activation rows. A block of
 * kQ8tWarps warps takes kQ8tWarps / splits tiles; a warp takes one tile and the steps split, split + splits, ...
 * (splits follows n and k only, q8t_splits). For each block of 32 values the 8 products of a quad pair add in FP32
 * (mma.m8n8k4, exact products), and the block's d scales the sum in FP32 (first block of the step first). The
 * splits of a tile add in shared memory in order (split 0 first). The sums of an activation row do not depend on the
 * other rows, their number or the kernel (the staged kernel only reads x from shared memory).
 */
constexpr int kQ8tStep = 2176;
constexpr int kQ8tWarps = 8;
constexpr int kQ8tTarget = 2048;
constexpr int kQ8tStagedMax = 96 * 1024;

/* Splits of a tile's steps for n rows of k values: the least power of 2 (at most kQ8tWarps and the steps) that gives
   kQ8tTarget warps. */
int q8t_splits(int n, int k) {
  const int tiles = n / 32, steps = k / 64;
  int s = 1;
  while (s < kQ8tWarps && 2 * s <= steps && tiles * s < kQ8tTarget) s *= 2;
  return s;
}

/* The lane's values and the d of its row of step st of tile tl. */
__device__ __forceinline__ void q8t_load(const uint8_t *w, int steps, int tl, int st, int lane, uint4 (&q)[4],
                                         uint32_t &d) {
  const uint8_t *p = w + (static_cast<int64_t>(tl) * steps + st) * kQ8tStep;
#pragma unroll
  for (int v = 0; v < 4; ++v) q[v] = __ldcg(reinterpret_cast<const uint4 *>(p) + lane + 32 * v);
  d = __ldcg(reinterpret_cast<const uint32_t *>(p + 2048) + lane);
}

/* The lane's values of a step as exact FP16 pairs, A of the 8 products of each block. */
__device__ __forceinline__ void q8t_decode(const uint4 (&q)[4], uint32_t (&a)[2][16]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint32_t wv[8] = {q[2 * r].x, q[2 * r].y, q[2 * r].z, q[2 * r].w,
                            q[2 * r + 1].x, q[2 * r + 1].y, q[2 * r + 1].z, q[2 * r + 1].w};
#pragma unroll
    for (int u = 0; u < 8; ++u) i8x4_h2(wv[u], a[r][2 * u], a[r][2 * u + 1]);
  }
}

/* tot += the two blocks of a step: the 8 products of each block (two independent chains, side by side) times the d
   of rows ra (e0) and ra + 2 (e1), block 0 first. b: B of the two blocks. */
__device__ __forceinline__ void q8t_mma(float (&tot)[8], const uint32_t (&a)[2][16], const uint32_t (&b)[2][16],
                                        uint32_t e0, uint32_t e1) {
  float c[2][8];
  mma_zero(c[0], a[0][0], a[0][1], b[0][0], b[0][1]);
  mma_zero(c[1], a[1][0], a[1][1], b[1][0], b[1][1]);
#pragma unroll
  for (int u = 1; u < 8; ++u) {
    mma_m8n8k4(c[0], a[0][2 * u], a[0][2 * u + 1], b[0][2 * u], b[0][2 * u + 1]);
    mma_m8n8k4(c[1], a[1][2 * u], a[1][2 * u + 1], b[1][2 * u], b[1][2 * u + 1]);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float s0 = h2f(e0 >> (16 * r)), s1 = h2f(e1 >> (16 * r));
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j] = fmaf((j & 2) ? s1 : s0, c[r][j], tot[j]);
  }
}

/* Element j of lane ln's sums in n-tile t of tile otile: out[c][row]. */
__device__ __forceinline__ void q8t_put(void *out, int out_ld, int fp32, int tiles, int cols, int otile, int ln, int j,
                                        int t, float v) {
  const int oq = (ln >> 2) & 3, oi = (ln & 3) + 4 * (ln >> 4);
  const int row = 32 * otile + 8 * oq + (oi & 1) + 4 * (oi >> 2) + 2 * ((j >> 1) & 1);
  const int c = 8 * t + (j & 1) + 2 * ((oi >> 1) & 1) + 4 * (j >> 2);
  if (otile >= tiles || c >= cols) return;
  if (fp32)
    static_cast<float *>(out)[static_cast<int64_t>(c) * out_ld + row] = v;
  else
    static_cast<half *>(out)[static_cast<int64_t>(c) * out_ld + row] = __float2half_rn(v);
}

/* The sums of the block's tiles (first tile tile0) for n-tile t: with one split each warp writes its own, else the
   splits add in part (kQ8tWarps x 256 floats) in order. Every thread of the block calls it. */
__device__ __forceinline__ void q8t_finish(void *out, int out_ld, int fp32, int tiles, int cols, int tile0,
                                           int splits, int t, const float (&tot)[8], float *part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) q8t_put(out, out_ld, fp32, tiles, cols, tile0 + warp, lane, j, t, tot[j]);
    return;
  }
  float *mine = part + warp * 256;
#pragma unroll
  for (int j = 0; j < 8; ++j) mine[32 * j + lane] = tot[j];
  __syncthreads();
  for (int o = threadIdx.x; o < kQ8tWarps / splits * 256; o += 32 * kQ8tWarps) {
    const float *pp = part + (o >> 8) * splits * 256 + (o & 255);
    float v = pp[0];
    for (int sp = 1; sp < splits; ++sp) v += pp[256 * sp];
    q8t_put(out, out_ld, fp32, tiles, cols, tile0 + (o >> 8), o & 31, (o >> 5) & 7, t, v);
  }
  __syncthreads();
}

/* Up to 8 NT activation rows, read from global memory (L1 cached). Dynamic shared memory: kQ8tWarps x 256 floats
   when splits > 1. */
template <int NT>
__global__ void __launch_bounds__(32 * kQ8tWarps) gguf_q8t_kernel(void *out, int out_ld, const half *x, int k, int n,
                                                                    int cols, const uint8_t *w, int splits,
                                                                    int fp32) {
  extern __shared__ float q8t_part[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, per_block = kQ8tWarps / splits;
  const int split = warp % splits, tiles = n / 32, steps = k / 64;
  const int tile = blockIdx.x * per_block + warp / splits;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  float tot[NT][8];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
  if (tile < tiles) {
    const half *xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xr[t] = x + static_cast<int64_t>((8 * t + i) % cols) * k;
    const uint8_t *tw = w + static_cast<int64_t>(tile) * steps * kQ8tStep;
    const uint4 *qs = reinterpret_cast<const uint4 *>(tw) + lane;
    const uint32_t *ds = reinterpret_cast<const uint32_t *>(tw + 2048) + lane;
    uint4 q[4];
    uint32_t d;
#pragma unroll
    for (int v = 0; v < 4; ++v) q[v] = __ldcg(qs + split * (kQ8tStep / 16) + 32 * v);
    d = __ldcg(ds + split * (kQ8tStep / 4));
    for (int s = split; s < steps; s += splits) {
      uint4 nq[4];
      uint32_t nd = 0;
      if (s + splits < steps) {
#pragma unroll
        for (int v = 0; v < 4; ++v) nq[v] = __ldcg(qs + (s + splits) * (kQ8tStep / 16) + 32 * v);
        nd = __ldcg(ds + (s + splits) * (kQ8tStep / 4));
      }
      const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        uint32_t b[2][16], a[2][16];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint4 *xp = reinterpret_cast<const uint4 *>(xr[t] + 64 * s + 32 * r);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = __ldg(xp + u);
            b[r][4 * u] = v.x;
            b[r][4 * u + 1] = v.y;
            b[r][4 * u + 2] = v.z;
            b[r][4 * u + 3] = v.w;
          }
        }
        q8t_decode(q, a);
        q8t_mma(tot[t], a, b, e0, e1);
      }
#pragma unroll
      for (int v = 0; v < 4; ++v) q[v] = nq[v];
      d = nd;
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t)
    q8t_finish(out, out_ld, fp32, tiles, cols, blockIdx.x * per_block, splits, t, tot[t], q8t_part);
}

/* Bytes of shared memory of gguf_q8t_staged_kernel: x (each split's steps, kQ8tStagedRows rows of 8 chunks of 8
   values) and the sums of the splits. */
__host__ __device__ __forceinline__ size_t q8t_staged_bytes(int k, int cols, int splits) {
  return static_cast<size_t>(splits) * ((k / 64 + splits - 1) / splits) * 8 * cols * 16 + kQ8tWarps * 1024;
}

/*
 * 2 to kQ8tStagedRows activation rows (faster there than gguf_q8t_kernel; the same sums): the block puts x in shared
 * memory once (per split its steps, per step 8 chunks of 8 values with the rows of a chunk side by side, so that a
 * warp's 16-byte loads are free of bank conflicts) and then takes tile groups blockIdx.x, blockIdx.x + gridDim.x, ...
 * The next tile's first step loads during the last step of a tile.
 */
constexpr int kQ8tStagedRows = 6;

__global__ void __launch_bounds__(32 * kQ8tWarps) gguf_q8t_staged_kernel(void *out, int out_ld, const half *x, int k,
                                                                           int n, int cols, const uint8_t *w,
                                                                           int splits, int fp32) {
  extern __shared__ uint4 q8t_smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, per_block = kQ8tWarps / splits;
  const int tb = warp / splits, split = warp % splits;
  const int tiles = n / 32, steps = k / 64, groups = (tiles + per_block - 1) / per_block;
  const int J = (steps + splits - 1) / splits, kc8 = k / 8;
  float *part = reinterpret_cast<float *>(q8t_smem + splits * J * 8 * cols);
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  uint4 q[4];
  uint32_t d = 0;
  int g = blockIdx.x;
  if (g * per_block + tb < tiles) q8t_load(w, steps, g * per_block + tb, split, lane, q, d);
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x);
  for (int e = threadIdx.x; e < cols * kc8; e += 32 * kQ8tWarps) {
    const int kc = e / cols, c = e - kc * cols, st = kc >> 3;
    q8t_smem[((st % splits) * J * 8 + (st / splits) * 8 + (kc & 7)) * cols + c] =
        __ldg(x4 + static_cast<int64_t>(c) * kc8 + kc);
  }
  __syncthreads();
  const uint4 *xl = q8t_smem + split * J * 8 * cols + i % cols;
  for (; g < groups; g += gridDim.x) {
    const int tile = g * per_block + tb;
    float tot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j] = 0.0f;
    if (tile < tiles) {
      for (int s = split; s < steps; s += splits) {
        uint4 nq[4];
        uint32_t nd = 0;
        const bool more = s + splits < steps;
        const int next = more ? tile : tile + static_cast<int>(gridDim.x) * per_block;
        if (next < tiles) q8t_load(w, steps, next, more ? s + splits : split, lane, nq, nd);
        const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
        uint32_t a[2][16], b[2][16];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = xl[((s / splits) * 8 + 4 * r + u) * cols];
            b[r][4 * u] = v.x;
            b[r][4 * u + 1] = v.y;
            b[r][4 * u + 2] = v.z;
            b[r][4 * u + 3] = v.w;
          }
        q8t_decode(q, a);
        q8t_mma(tot, a, b, e0, e1);
#pragma unroll
        for (int v = 0; v < 4; ++v) q[v] = nq[v];
        d = nd;
      }
    }
    q8t_finish(out, out_ld, fp32, tiles, cols, g * per_block, splits, 0, tot, part);
  }
}

/* gguf_q8t_staged_kernel with one block group per resident block (blocks per SM from the occupancy of its shared
   memory). False when x does not fit in shared memory. */
bool q8t_staged(void *out, int out_ld, const half *x, int k, int n, int cols, const uint8_t *w, int splits, int fp32,
                cudaStream_t stream) {
  const size_t smem = q8t_staged_bytes(k, cols, splits);
  if (smem > kQ8tStagedMax) return false;
  constexpr int kDevices = 64;
  static int sms[kDevices] = {0};
  static int resident[kDevices][kQ8tStagedMax / 1024 + 1] = {{0}};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= kDevices) return false;
  if (!sms[dev]) {
    cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(gguf_q8t_staged_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kQ8tStagedMax);
  }
  const int kb = static_cast<int>((smem + 1023) / 1024);
  if (!resident[dev][kb]) {
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gguf_q8t_staged_kernel, 32 * kQ8tWarps, 1024 * kb);
    resident[dev][kb] = nb > 0 ? nb : 1;
  }
  const int groups = (n / 32 + kQ8tWarps / splits - 1) / (kQ8tWarps / splits);
  gguf_q8t_staged_kernel<<<min(groups, sms[dev] * resident[dev][kb]), 32 * kQ8tWarps, smem, stream>>>(
      out, out_ld, x, k, n, cols, w, splits, fp32);
  return true;
}


/* Warps of a gguf_kt_kernel block. */
constexpr int kKtWarps = 8;

/* d scale and dmin min of sub-blocks 2 p (lo) and 2 p + 1 (hi) of a Q4_K or Q5_K block header (llama.cpp's
   get_scale_min_k4), the hi scale over 16 (gguf_kt_kernel decodes the high halves as 16 q). */
__device__ __forceinline__ void kt_scales(const uint4 &hdr, int p, float &s0, float &m0, float &s1, float &m1) {
  const int sh = 16 * (p & 1);
  const uint32_t y = hdr.y >> sh, z = hdr.z >> sh, w = hdr.w >> sh;
  uint32_t sc, mn;
  if (p < 2) {
    sc = y & 0x3f3fu;
    mn = z & 0x3f3fu;
  } else {
    sc = (w & 0x0f0fu) | ((y >> 2) & 0x3030u);
    mn = ((w >> 4) & 0x0f0fu) | ((z >> 2) & 0x3030u);
  }
  const float d = h2f(hdr.x), dm = h2f(hdr.x >> 16);
  s0 = d * ubyte_f(sc & 0xffu);
  s1 = d * 0.0625f * ubyte_f((sc >> 8) & 0xffu);
  m0 = dm * ubyte_f(mn & 0xffu);
  m1 = dm * ubyte_f((mn >> 8) & 0xffu);
}

/* Q4_KT in gguf_kt_kernel: head chunk 0 (d, dmin, scales); qs chunks 1 .. 8, chunks 2 p + 1, 2 p + 2 holding
   sub-blocks 2 p (low halves) and 2 p + 1 (high halves, decoded as 16 q). */
struct KtQ4 {
  static constexpr int kChunks = 9, kHead = 1, kUnit = 2, kBlock = kChunks * 512;
  static constexpr bool kSix = false, kMin = true;
  template <int Hi>
  static __device__ __forceinline__ void decode(const uint4 (&qs)[2], const uint4 (&head)[kHead], int p,
                                                uint32_t magic, uint32_t (&a)[16]) {
    constexpr uint32_t kMask = Hi ? 0x00F000F0u : 0x000F000Fu;
    const uint32_t q[8] = {qs[0].x, qs[0].y, qs[0].z, qs[0].w, qs[1].x, qs[1].y, qs[1].z, qs[1].w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      a[2 * w] = hsub2_bits(and_or<kMask>(q[w], magic), kMagic);
      a[2 * w + 1] = hsub2_bits(and_or<kMask>(q[w] >> 8, magic), kMagic);
    }
  }
};

/* Q5_KT: head chunks 0 (d, dmin, scales), 1 and 2 (qh); qs chunks 3 .. 10; as KtQ4 with the fifth bits (bit 2 p + Hi
   of each qh byte) at bit 4 (low halves) or 8 (high halves). */
struct KtQ5 {
  static constexpr int kChunks = 11, kHead = 3, kUnit = 2, kBlock = kChunks * 512;
  static constexpr bool kSix = false, kMin = true;
  template <int Hi>
  static __device__ __forceinline__ void decode(const uint4 (&qs)[2], const uint4 (&head)[kHead], int p,
                                                uint32_t magic, uint32_t (&a)[16]) {
    constexpr uint32_t kMask = Hi ? 0x00F000F0u : 0x000F000Fu, kBit = Hi ? 0x01000100u : 0x00100010u;
    const uint32_t q[8] = {qs[0].x, qs[0].y, qs[0].z, qs[0].w, qs[1].x, qs[1].y, qs[1].z, qs[1].w};
    const uint32_t h[8] = {head[1].x, head[1].y, head[1].z, head[1].w, head[2].x, head[2].y, head[2].z, head[2].w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t hq = h[w] >> (2 * p);
      a[2 * w] = hsub2_bits(and_or_and<kMask, kBit>(q[w], magic, Hi ? hq << 7 : hq << 4), kMagic);
      a[2 * w + 1] = hsub2_bits(and_or_and<kMask, kBit>(q[w] >> 8, magic, Hi ? hq >> 1 : hq >> 4), kMagic);
    }
  }
};

/* Q6_KT in gguf_kt_kernel (GQ6_KT): head chunk 0 (the scales) and the d of the rows after the 13 chunks; unit u:
   chunks 1 + 3 u, 2 + 3 u (ql) and 3 + 3 u (the high bit pairs). */
struct KtQ6 {
  static constexpr int kHead = 1, kUnit = 3, kBlock = GQ6_KT::kBlock;
  static constexpr bool kSix = true, kMin = false;
};

/* tot += run Hi of unit u of the lane's Q6_KT block (qs: its three chunks) times x (xs: the run's 32 activations of
   the lane's column), the values 0 .. 15 of the run with scale sa and 16 .. 31 with scale sb of the lane's row. */
template <int Hi>
__device__ __forceinline__ void kt6_run(float (&tot)[8], const uint4 (&qs)[3], const uint4 *xs, float sa, float sb,
                                        uint32_t magic, int src0, int src1) {
  uint32_t b[16];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 q = __ldg(xs + v);
    b[4 * v] = q.x;
    b[4 * v + 1] = q.y;
    b[4 * v + 2] = q.z;
    b[4 * v + 3] = q.w;
  }
  uint32_t a[16];
  kt6_decode<Hi>(qs[0], qs[1], qs[2], magic, a);
  float c0[8], c1[8];
  mma_run<4>(c0, a, b);
  mma_run<4>(c1, a + 8, b + 8);
  const float a0 = __shfl_sync(0xffffffffu, sa, src0), a1 = __shfl_sync(0xffffffffu, sa, src1);
  const float b0 = __shfl_sync(0xffffffffu, sb, src0), b1 = __shfl_sync(0xffffffffu, sb, src1);
#pragma unroll
  for (int j = 0; j < 8; ++j) tot[j] = fmaf((j & 2) ? b1 : b0, c1[j], fmaf((j & 2) ? a1 : a0, c0[j], tot[j]));
}

/* tot += sub-block 2 p + Hi of the lane's block (qs: chunks 2 p + 1, 2 p + 2 of the qs; hd: the head chunks) times x
   (xs: the run's 32 activations of the lane's column) with scale s and min m of the lane's row. sx: sum_run x of the
   run for the lane's columns. */
template <class K, int Hi>
__device__ __forceinline__ void kt_run(float (&tot)[8], const uint4 (&qs)[2], const uint4 (&hd)[K::kHead], int p,
                                       const uint4 *xs, const float *sx, float s, float m, uint32_t magic, int src0,
                                       int src1) {
  uint32_t b[16];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 q = __ldg(xs + v);
    b[4 * v] = q.x;
    b[4 * v + 1] = q.y;
    b[4 * v + 2] = q.z;
    b[4 * v + 3] = q.w;
  }
  uint32_t a[16];
  K::template decode<Hi>(qs, hd, p, magic, a);
  float c[8];
  mma_run<8>(c, a, b);
  const float s0 = __shfl_sync(0xffffffffu, s, src0), s1 = __shfl_sync(0xffffffffu, s, src1);
  const float m0 = __shfl_sync(0xffffffffu, m, src0), m1 = __shfl_sync(0xffffffffu, m, src1);
  const float2 sa = *reinterpret_cast<const float2 *>(sx), sb = *reinterpret_cast<const float2 *>(sx + 4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float v = (j & 4) ? ((j & 1) ? sb.y : sb.x) : ((j & 1) ? sa.y : sa.x);
    tot[j] = fmaf(-((j & 2) ? m1 : m0), v, fmaf((j & 2) ? s1 : s0, c[j], tot[j]));
  }
}

/* Splits of the steps of a row of k values: half the steps (each warp takes 2 steps), at most 4 per matrix with kDual
   (2 matrices of 4 warps) or kKtWarps. */
int kt_splits(int k, bool dual) {
  const int half = max(1, k / 512), cap = dual ? kKtWarps / 2 : kKtWarps;
  int s = 1;
  while (2 * s <= half && 2 * s <= cap) s *= 2;
  return s;
}

/*
 * gguf_kt_kernel: the routed experts of a decode step (a plan of slots of up to 8 pairs) on tiled K-quants (Q4_KT,
 * Q5_KT, Q6_KT: three chunks per unit, two scales per run and no mins, so no sums of x). A warp takes the 32 rows of a
 * tile of one matrix (lane l holds row 8 qp + i of the tile as a row of A, qp = (l >> 2) & 3, i = (l & 3) + 4 (l >> 4))
 * over 256-value steps s, s + splits, ...; the 4 quad pairs take different rows at the same k, so the lanes of a column
 * share its activations, and each lane decodes the blocks of its row, two qs chunks (512 bytes per warp load, two
 * sub-blocks) at a time while the next two load. A block of kKtWarps warps takes kKtWarps / splits tiles, or with kDual
 * tile t of gate and of up (out = silu(gate) up as seventy_gguf_gemv_swiglu), and adds the sums of the splits in shared
 * memory, split 0 first. sum_run x of each activation row comes from FP32 sums in the block (as in
 * gguf_moe_gemm_kernel). splits follows k only, so each pair's sums come out the same in any step.
 */
template <class K, bool kDual>
__global__ void __launch_bounds__(32 * kKtWarps) gguf_kt_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2, int64_t w_stride,
    const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
    const int32_t *num_slots, const float *pair_weight, int compact, int splits, int cols) {
  constexpr int H = K::kHead, U = K::kUnit, B16 = K::kBlock / 16, kThreads = 32 * kKtWarps;
  extern __shared__ float kt_smem[];
  const bool dense = order == nullptr;
  const int nsl = dense ? (cols + 7) / 8 : 1;
  const int slot = dense ? static_cast<int>(blockIdx.x) % nsl : static_cast<int>(blockIdx.y);
  const int bx = dense ? static_cast<int>(blockIdx.x) / nsl : static_cast<int>(blockIdx.x);
  if (!dense && slot >= *num_slots) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = kDual ? warp / (kKtWarps / 2) : 0, wg = kDual ? warp % (kKtWarps / 2) : warp;
  const int e = dense ? 0 : slot_expert[slot], start = dense ? 8 * slot : slot_start[slot];
  const int m = dense ? min(8, cols - start) : min(slot_count[slot], 8);
  const int steps = k / 256, runs = k / 32, per = (kDual ? kKtWarps / 2 : kKtWarps) / splits;
  const int tile = bx * per + wg / splits, split = wg % splits;
  const int64_t tile_bytes = static_cast<int64_t>(steps) * K::kBlock;
  const int64_t toff = static_cast<int64_t>(min(tile, n / 32 - 1)) * tile_bytes;
  const uint8_t *wm = (kDual && g) ? (wptrs2 != nullptr ? wptrs2[e] : wbase2 + static_cast<int64_t>(e) * w_stride)
                                   : (wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride);
  const uint4 *wt = reinterpret_cast<const uint4 *>(wm + toff) + lane;
  const int units = 4 * ((steps - split + splits - 1) / splits);
  uint4 hd[H], hn[H], q[U], qn[U];
  uint32_t dd = 0, dn = 0;
  const uint16_t *wd = reinterpret_cast<const uint16_t *>(wm + toff + 13 * 512) + lane;
#pragma unroll
  for (int c = 0; c < H; ++c) hd[c] = __ldcg(wt + split * B16 + c * 32);
  if constexpr (K::kSix) dd = __ldcg(wd + split * (K::kBlock / 2));
#pragma unroll
  for (int c = 0; c < U; ++c) qn[c] = __ldcg(wt + split * B16 + (H + c) * 32);
  float *sxs = kt_smem, *part = kt_smem + runs * 8;
  for (int u = K::kMin ? threadIdx.x : runs * 8; u < runs * 8; u += kThreads) {
    const int c = (u & 7) % m;
    const int64_t xrow = (dense || (compact & 1)) ? start + c : order[start + c] / row_div;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + xrow * k + 32 * (u >> 3));
    float sum = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 qv = __ldg(src + v);
      const uint32_t wv[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&wv[h]));
        sum += f.x + f.y;
      }
    }
    sxs[u] = sum;
  }
  __syncthreads();
  const int i = (lane & 3) + 4 * (lane >> 4), ci = i % m;
  const uint4 *xi = reinterpret_cast<const uint4 *>(
      x + static_cast<int64_t>((dense || (compact & 1)) ? start + ci : order[start + ci] / row_div) * k);
  const int src0 = lane & ~2, src1 = lane | 2, c0 = lane & 2;
  uint32_t magic;
  asm("mov.b32 %0, %1;" : "=r"(magic) : "n"(kMagic));
  float tot[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) tot[j] = 0.0f;
#pragma unroll 1
  for (int u = 0; u < units; ++u) {
    const int st = split + (u >> 2) * splits, p = u & 3;
#pragma unroll
    for (int c = 0; c < U; ++c) q[c] = qn[c];
    if (u + 1 < units) {
      const int un = u + 1, sn = split + (un >> 2) * splits, pn = un & 3;
      if (pn == 0) {
#pragma unroll
        for (int c = 0; c < H; ++c) hn[c] = __ldcg(wt + sn * B16 + c * 32);
        if constexpr (K::kSix) dn = __ldcg(wd + sn * (K::kBlock / 2));
      }
#pragma unroll
      for (int c = 0; c < U; ++c) qn[c] = __ldcg(wt + sn * B16 + (H + U * pn + c) * 32);
    }
    if constexpr (K::kSix) {
      const float d = h2f(dd);
      const int sh = 16 * (p & 1);
      const uint32_t w0 = (p >> 1) ? hd[0].z : hd[0].x, w1 = (p >> 1) ? hd[0].w : hd[0].y;
      const float a0 = d * sbyte_f(w0 >> sh), b0 = d * sbyte_f(w0 >> (sh + 8));
      const float a1 = d * 0.0625f * sbyte_f(w1 >> sh), b1 = d * 0.0625f * sbyte_f(w1 >> (sh + 8));
      const uint4 *xs = xi + 32 * st + 16 * (p >> 1) + 4 * (p & 1);
      kt6_run<0>(tot, q, xs, a0, b0, magic, src0, src1);
      kt6_run<1>(tot, q, xs + 8, a1, b1, magic, src0, src1);
    } else {
      float s0, m0, s1, m1;
      kt_scales(hd[0], p, s0, m0, s1, m1);
      const uint4 *xs = xi + 32 * st + 8 * p;
      const float *sx = sxs + (8 * st + 2 * p) * 8 + c0;
      kt_run<K, 0>(tot, q, hd, p, xs, sx, s0, m0, magic, src0, src1);
      kt_run<K, 1>(tot, q, hd, p, xs + 4, sx + 8, s1, m1, magic, src0, src1);
    }
    if (p == 3) {
#pragma unroll
      for (int c = 0; c < H; ++c) hd[c] = hn[c];
      dd = dn;
    }
  }
  auto put = [&](int t, int ln, int j, float gv, float uv) {
    const int qp = (ln >> 2) & 3, ii = (ln & 3) + 4 * (ln >> 4);
    const int row = 32 * t + 8 * qp + (ii & 1) + 4 * (ii >> 2) + 2 * ((j >> 1) & 1);
    const int c = (j & 1) + (ln & 2) + 4 * (j >> 2);
    if (t >= n / 32 || c >= m) return;
    const int pr = dense ? 0 : order[start + c];
    const int64_t orow = (dense || (compact & 2)) ? start + c : pr;
    if constexpr (kDual) {
      const float g16 = __half2float(__float2half_rn(gv)), u16 = __half2float(__float2half_rn(uv));
      static_cast<half *>(out)[orow * out_ld + row] = __float2half_rn(g16 / (1.0f + expf(-g16)) * u16);
    } else if (pair_weight != nullptr) {
      static_cast<float *>(out)[orow * n + row] = gv * pair_weight[pr];
    } else if (compact & 4) {
      static_cast<float *>(out)[orow * out_ld + row] = gv;
    } else {
      static_cast<half *>(out)[orow * out_ld + row] = __float2half_rn(gv);
    }
  };
  if (!kDual && splits == 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) put(tile, lane, j, tot[j], 0.0f);
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) part[(warp * 8 + j) * 32 + lane] = tot[j];
  __syncthreads();
  for (int u = threadIdx.x; u < per * 256; u += kThreads) {
    const int tb = u >> 8, j = (u >> 5) & 7, ln = u & 31;
    float v[2] = {0.0f, 0.0f};
#pragma unroll
    for (int gg = 0; gg < (kDual ? 2 : 1); ++gg)
      for (int sp = 0; sp < splits; ++sp)
        v[gg] += part[((gg * (kKtWarps / 2) + tb * splits + sp) * 8 + j) * 32 + ln];
    put(bx * per + tb, ln, j, v[0], v[1]);
  }
}

template <class K, bool kDual>
void kt_launch(void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
               const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2, int64_t w_stride,
               const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
               const int32_t *num_slots, int max_slots, const float *pair_weight, int compact, cudaStream_t stream,
               int cols = 0) {
  const int splits = kt_splits(k, kDual), per = (kDual ? kKtWarps / 2 : kKtWarps) / splits;
  const size_t smem = (static_cast<size_t>(k / 32) * 8 + kKtWarps * 256) * 4;
  const int groups = (n / 32 + per - 1) / per;
  const dim3 grid = order != nullptr ? dim3(groups, max_slots) : dim3(groups * ((cols + 7) / 8));
  gguf_kt_kernel<K, kDual><<<grid, 32 * kKtWarps, smem, stream>>>(
      out, out_ld, x, row_div, k, n, wptrs, wbase, wptrs2, wbase2, w_stride, order, slot_expert, slot_start,
      slot_count, num_slots, pair_weight, compact, splits, cols);
}

/*
 * gguf_untile_kernel: the GGUF rows of Q4_KT or Q5_KT tiles (C chunks per block), one thread per 16-byte chunk of a
 * row: the chunks of a tile are read in the tile's order; the bytes of the qs and qh words go back to the order
 * 0, 1, 2, 3.
 */
template <int C>
__global__ void gguf_untile_kernel(uint8_t *out, const uint8_t *tiles, int64_t n, int nb) {
  const int64_t id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= n * nb * C) return;
  const int ln = static_cast<int>(id & 31);
  const int64_t chunk = id >> 5;
  const int c = static_cast<int>(chunk % C), b = static_cast<int>((chunk / C) % nb);
  const int64_t tile = chunk / C / nb;
  const int i = ln & 15, r = 8 * ((i >> 2) & 3) + 4 * (ln >> 4) + (i & 3);
  uint4 v = __ldg(reinterpret_cast<const uint4 *>(tiles) + id);
  if (c > 0) {
    v.x = __byte_perm(v.x, 0, 0x3120);
    v.y = __byte_perm(v.y, 0, 0x3120);
    v.z = __byte_perm(v.z, 0, 0x3120);
    v.w = __byte_perm(v.w, 0, 0x3120);
  }
  const int64_t row = 32 * tile + r;
  reinterpret_cast<uint4 *>(out + (row * nb + b) * 16 * C)[c] = v;
}

/*
 * gguf_untile_q6_kernel: the GGUF rows of Q6_KT tiles, one thread per row and block (kUntileQ6 consecutive blocks of
 * the output per thread block, put together in shared memory and written with 16-byte stores). Q6_KT's high bit pairs
 * go back to qh (bits 2 j + 4 h of byte 32 n + l for value l of run h of unit 2 n + j).
 */
constexpr int kUntileQ6 = 128;

__global__ void __launch_bounds__(kUntileQ6) gguf_untile_q6_kernel(uint8_t *out, const uint8_t *tiles, int64_t n,
                                                                    int nb) {
  __shared__ __align__(16) uint16_t staged[kUntileQ6 * 105];
  const int64_t id0 = static_cast<int64_t>(blockIdx.x) * kUntileQ6, id = id0 + threadIdx.x;
  const int64_t blocks = min(static_cast<int64_t>(kUntileQ6), n * nb - id0);
  if (id < n * nb) {
    const int64_t r = id / nb;
    const int b = static_cast<int>(id % nb), ln = kt_lane(static_cast<int>(r & 31));
    const uint8_t *base = tiles + (r >> 5) * 32 * static_cast<int64_t>(nb) * 210 + static_cast<int64_t>(b) * 6720;
    uint16_t *dst = staged + threadIdx.x * 105;
    auto chunk = [&](int c) { return __ldg(reinterpret_cast<const uint4 *>(base + c * 512 + 16 * ln)); };
    auto put = [&](int at, uint32_t w) {
      dst[at / 2] = static_cast<uint16_t>(w);
      dst[at / 2 + 1] = static_cast<uint16_t>(w >> 16);
    };
    const uint4 sc = chunk(0);
    put(192, sc.x);
    put(196, sc.y);
    put(200, sc.z);
    put(204, sc.w);
    uint32_t qh[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qh[i] = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int nn = u >> 1, j = u & 1;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint4 q = chunk(1 + 3 * u + c);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) put(64 * nn + 32 * j + 16 * c + 4 * k, __byte_perm(w[k], 0, 0x3120));
      }
      const uint4 h = chunk(3 + 3 * u);
      const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const int w = l >> 3, g = (l >> 2) & 1, g1 = (l >> 1) & 1, o = l & 1;
        const uint32_t byte = (hw[w] >> (8 * (2 * o + g))) & 0xffu;
        const uint32_t p0 = (byte >> (4 * g1)) & 3u, p1 = (byte >> (4 * g1 + 2)) & 3u;
        qh[(32 * nn + l) >> 2] |= ((p0 << (2 * j)) | (p1 << (2 * j + 4))) << (8 * (l & 3));
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) put(128 + 4 * i, qh[i]);
    dst[104] = __ldg(reinterpret_cast<const uint16_t *>(base + 13 * 512) + ln);
  }
  __syncthreads();
  const int64_t bytes = blocks * 210;
  uint8_t *o = out + id0 * 210;
  const uint8_t *src = reinterpret_cast<const uint8_t *>(staged);
  for (int64_t i = threadIdx.x; i < bytes / 16; i += kUntileQ6)
    reinterpret_cast<uint4 *>(o)[i] = reinterpret_cast<const uint4 *>(src)[i];
  for (int64_t i = bytes / 16 * 16 + 2 * threadIdx.x; i < bytes; i += 2 * kUntileQ6)
    *reinterpret_cast<uint16_t *>(o + i) = *reinterpret_cast<const uint16_t *>(src + i);
}

/* The tiled types of gguf_kt_kernel: Q4_KT 212, Q5_KT 213, Q6_KT 214. */
bool kt_type(int type) { return type >= 212 && type <= 214; }

template <class F>
bool fits(int k) {
  return k % F::kValues == 0 && k % 64 == 0;
}

template <class Fn>
int gemv_dispatch(int type, Fn &&f) {
  switch (type) {
    case 8: f(GQ8_0{}); return SEVENTY_OK;
    case 12: f(GQ4_K{}); return SEVENTY_OK;
    case 13: f(GQ5_K{}); return SEVENTY_OK;
    case 212: f(GQ4_KT{}); return SEVENTY_OK;
    case 213: f(GQ5_KT{}); return SEVENTY_OK;
    case 214: f(GQ6_KT{}); return SEVENTY_OK;
    case 14: f(GQ6_K{}); return SEVENTY_OK;
    case 114: f(GQ6_KP{}); return SEVENTY_OK;
    case 108: f(GQ8_0P{}); return SEVENTY_OK;
    case 120: f(GIQ4_NLP{}); return SEVENTY_OK;
    case 142: f(GQ2_0P{}); return SEVENTY_OK;
    case 18: f(GIQ3_XXS{}); return SEVENTY_OK;
    case 20: f(GIQ4_NL{}); return SEVENTY_OK;
    case 39: f(GMXFP4{}); return SEVENTY_OK;
    case 21: f(GIQ3_S{}); return SEVENTY_OK;
    case 22: f(GIQ2_S{}); return SEVENTY_OK;
    case 23: f(GIQ4_XS{}); return SEVENTY_OK;
    case 42: f(GQ2_0{}); return SEVENTY_OK;
    default: return SEVENTY_ERR_INVALID_ARGUMENT;
  }
}

}  // namespace
}  // namespace seventy

/* The GGUF rows (Q4_K, Q5_K or Q6_K) of n rows (a multiple of 32) of k values in tiles of type 212, 213 or 214
   (gguf_tile_k) into out. */
SEVENTY_API int seventy_gguf_untile_k(void *out, const void *tiles, int64_t n, int k, int type, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || tiles == nullptr || n < 0 || n % 32 || k <= 0 || k % 256 || !kt_type(type))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(tiles, 16) || !aligned(out, 16)) return SEVENTY_ERR_MISALIGNED;
  const int nb = k / 256;
  if (n == 0) return SEVENTY_OK;
  auto *o = static_cast<uint8_t *>(out);
  const auto *t = static_cast<const uint8_t *>(tiles);
  if (type == 212)
    gguf_untile_kernel<9><<<static_cast<unsigned>((n * nb * 9 + 255) / 256), 256, 0, stream>>>(o, t, n, nb);
  else if (type == 213)
    gguf_untile_kernel<11><<<static_cast<unsigned>((n * nb * 11 + 255) / 256), 256, 0, stream>>>(o, t, n, nb);
  else
    gguf_untile_q6_kernel<<<static_cast<unsigned>((n * nb + kUntileQ6 - 1) / kUntileQ6), kUntileQ6, 0, stream>>>(
        o, t, n, nb);
  return launch_status();
}

SEVENTY_API int seventy_gguf_gemv_type(int type, int k) {
  using namespace seventy;
  if (type == 208) return k > 0 && k % 64 == 0;
  int ok = 0;
  if (gemv_dispatch(type, [&](auto f) { ok = fits<decltype(f)>(k); }) != SEVENTY_OK) return 0;
  return ok;
}

SEVENTY_API int seventy_gguf_gemv(void *out, int out_ld, const void *x, int row_div, int k, int n, int cols, int type,
                                  const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                  const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                  const int32_t *num_slots, int max_slots, const float *pair_weight, int compact,
                                  cudaStream_t stream) {
  using namespace seventy;
  const bool planned = order != nullptr;
  if (out == nullptr || x == nullptr || (wptrs == nullptr && wbase == nullptr) || k <= 0 || n <= 0 || row_div < 1 ||
      (pair_weight == nullptr && out_ld < n) || (planned && max_slots < 1) ||
      (!planned && (cols < 1 || cols > 32 || wbase == nullptr || pair_weight != nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || (k % 8)) return SEVENTY_ERR_MISALIGNED;
  if (type == 208) {
    if (planned || n % 32 || k % 64) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(wbase, 16)) return SEVENTY_ERR_MISALIGNED;
    const auto *xh = static_cast<const half *>(x);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const int splits = q8t_splits(n, k), fp32 = (compact & 4) ? 1 : 0;
    if (cols >= 2 && cols <= kQ8tStagedRows && q8t_staged(out, out_ld, xh, k, n, cols, wb, splits, fp32, stream))
      return launch_status();
    const dim3 grid((n / 32 + kQ8tWarps / splits - 1) / (kQ8tWarps / splits));
    const auto kernel = cols <= 8    ? gguf_q8t_kernel<1>
                        : cols <= 16 ? gguf_q8t_kernel<2>
                        : cols <= 24 ? gguf_q8t_kernel<3>
                                     : gguf_q8t_kernel<4>;
    kernel<<<grid, 32 * kQ8tWarps, splits > 1 ? kQ8tWarps * 1024 : 0, stream>>>(out, out_ld, xh, k, n, cols, wb,
                                                                               splits, fp32);
    return launch_status();
  }
  if (kt_type(type) && !planned) {
    if (n % 32 || k % 256) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(wbase, 64)) return SEVENTY_ERR_MISALIGNED;
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    const int fp32 = compact & 4;
    if (type == 212)
      kt_launch<KtQ4, false>(out, out_ld, xh, 1, k, n, nullptr, wb, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1, nullptr, fp32, stream, cols);
    else if (type == 213)
      kt_launch<KtQ5, false>(out, out_ld, xh, 1, k, n, nullptr, wb, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1, nullptr, fp32, stream, cols);
    else
      kt_launch<KtQ6, false>(out, out_ld, xh, 1, k, n, nullptr, wb, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1, nullptr, fp32, stream, cols);

    return launch_status();
  }
  if (kt_type(type) && planned && !(compact & 8)) {
    if (n % 32 || k % 256) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (wbase != nullptr && !aligned(wbase, 64)) return SEVENTY_ERR_MISALIGNED;
    const auto *wp = static_cast<const uint8_t *const *>(wptrs);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    if (type == 212)
      kt_launch<KtQ4, false>(out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                             slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream);
    else if (type == 213)
      kt_launch<KtQ5, false>(out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                             slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream);
    else
      kt_launch<KtQ6, false>(out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                             slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream);

    return launch_status();
  }
  int bad = 0;
  const int code = gemv_dispatch(type, [&](auto f) {
    using F = decltype(f);
    if (!fits<F>(k) || (F::kBytes % 16 == 0 && wbase != nullptr && !aligned(wbase, 16)) ||
        (is_tiled<F>::value && wbase != nullptr && !aligned(wbase, 64))) {
      bad = 1;
      return;
    }
    const auto *wp = static_cast<const uint8_t *const *>(wptrs);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    const int c = planned ? ((compact & 8) ? 32 : 8) : cols;
    const size_t stage_bytes = static_cast<size_t>(cols) * (k + 8) * 2;
    const bool tail = F::kValues < 256 && k % 256;
    const bool short_rows = (k + 255) / 256 <= 4;
    const bool mid_rows = !short_rows && !tail && F::kMid;
    const bool stage = !short_rows && !mid_rows && !planned && cols >= 2 && cols <= 4 && stage_bytes <= 24 * 1024;
    const int groups = short_rows ? 4 : mid_rows ? 2 : 1;
    const dim3 grid(((n + 7) / 8 + groups - 1) / groups, planned ? max_slots : 1);
#define SEVENTY_LAUNCH(NT, ST)                                                                                 \
  do {                                                                                                              \
    if (short_rows && F::kValues < 256 && k % 256 && NT == 1)                                                       \
      gguf_gemv_short_kernel<F><<<grid, 128, 0, stream>>>(                                                          \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (short_rows && F::kValues < 256 && k % 256)                                                             \
      gguf_gemv_kernel<F, NT, 1, false, F::kValues < 256, 1, false, 4><<<grid, 128, 0, stream>>>(                     \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (short_rows)                                                                                            \
      gguf_gemv_kernel<F, NT, 1, false, false, 1, false, 4><<<grid, 128, 0, stream>>>(                                \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (mid_rows)                                                                                              \
      gguf_gemv_kernel<F, NT, 1, false, false, 2, false, 2><<<grid, 128, 0, stream>>>(                                \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (F::kValues < 256 && k % 256)                                                                           \
      gguf_gemv_kernel<F, NT, 1, ST, F::kValues < 256, 4, false><<<grid, 128, ST ? stage_bytes : 0, stream>>>(        \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else                                                                                                            \
      gguf_gemv_kernel<F, NT, 1, ST, false, 4, false><<<grid, 128, ST ? stage_bytes : 0, stream>>>(                   \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
  } while (0)
    if (c <= 8) {
      if (stage)
        SEVENTY_LAUNCH(1, true);
      else
        SEVENTY_LAUNCH(1, false);
    } else if (c <= 16) {
      SEVENTY_LAUNCH(2, false);
    } else if (c <= 24) {
      SEVENTY_LAUNCH(3, false);
    } else {
      SEVENTY_LAUNCH(4, false);
    }
#undef SEVENTY_LAUNCH
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

SEVENTY_API int seventy_gguf_gemv_swiglu(void *out, int out_ld, const void *x, int row_div, int k, int n, int cols,
                                         int type, const void *gptrs, const void *gbase, const void *uptrs,
                                         const void *ubase, int64_t w_stride, const int32_t *order,
                                         const int32_t *slot_expert, const int32_t *slot_start,
                                         const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                         int compact, cudaStream_t stream) {
  using namespace seventy;
  const bool planned = order != nullptr;
  if (out == nullptr || x == nullptr || (gptrs == nullptr && gbase == nullptr) ||
      (uptrs == nullptr && ubase == nullptr) || k <= 0 || n <= 0 || row_div < 1 || out_ld < n ||
      (planned && max_slots < 1) || (!planned && (cols < 1 || cols > 8 || gbase == nullptr || ubase == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || (k % 8)) return SEVENTY_ERR_MISALIGNED;
  if (kt_type(type) && planned) {
    if (n % 32 || k % 256) return SEVENTY_ERR_INVALID_ARGUMENT;
    if ((gbase != nullptr && !aligned(gbase, 64)) || (ubase != nullptr && !aligned(ubase, 64)))
      return SEVENTY_ERR_MISALIGNED;
    const auto *gp = static_cast<const uint8_t *const *>(gptrs);
    const auto *gb = static_cast<const uint8_t *>(gbase);
    const auto *up = static_cast<const uint8_t *const *>(uptrs);
    const auto *ub = static_cast<const uint8_t *>(ubase);
    const auto *xh = static_cast<const half *>(x);
    if (type == 212)
      kt_launch<KtQ4, true>(out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert, slot_start,
                            slot_count, num_slots, max_slots, nullptr, compact, stream);
    else if (type == 213)
      kt_launch<KtQ5, true>(out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert, slot_start,
                            slot_count, num_slots, max_slots, nullptr, compact, stream);
    else
      kt_launch<KtQ6, true>(out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert, slot_start,
                            slot_count, num_slots, max_slots, nullptr, compact, stream);

    return launch_status();
  }
  int bad = 0;
  const int code = gemv_dispatch(type, [&](auto f) {
    using F = decltype(f);
    if (!fits<F>(k) || (F::kBytes % 16 == 0 && ((gbase != nullptr && !aligned(gbase, 16)) ||
                                                (ubase != nullptr && !aligned(ubase, 16)))) ||
        (is_tiled<F>::value &&
         ((gbase != nullptr && !aligned(gbase, 64)) || (ubase != nullptr && !aligned(ubase, 64))))) {
      bad = 1;
      return;
    }
    const auto *gp = static_cast<const uint8_t *const *>(gptrs);
    const auto *gb = static_cast<const uint8_t *>(gbase);
    const auto *up = static_cast<const uint8_t *const *>(uptrs);
    const auto *ub = static_cast<const uint8_t *>(ubase);
    const auto *xh = static_cast<const half *>(x);
    const bool tail = F::kValues < 256 && k % 256;
    const bool short_rows = (k + 255) / 256 <= 4;
    const int groups = short_rows ? 4 : 2;
    const dim3 grid(((n + 7) / 8 + groups - 1) / groups, planned ? max_slots : 1);
    if (short_rows && tail)
      gguf_gemv_kernel<F, 1, 2, false, F::kValues < 256, 1, false, 4, true><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, nullptr, compact, up, ub);
    else if (short_rows)
      gguf_gemv_kernel<F, 1, 2, false, false, 1, false, 4, true><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, nullptr, compact, up, ub);
    else if (tail)
      gguf_gemv_kernel<F, 1, 2, false, F::kValues < 256, 2, false, 2, true><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, nullptr, compact, up, ub);
    else
      gguf_gemv_kernel<F, 1, 2, false, false, 2, false, 2, true><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, nullptr, compact, up, ub);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

SEVENTY_API int seventy_gguf_moe_gemm(void *out, int out_ld, const void *x, int row_div, int k, int n, int type,
                                      const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                      const int32_t *slot_expert, const int32_t *slot_start,
                                      const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                      const float *pair_weight, int compact, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || (wptrs == nullptr && wbase == nullptr) || order == nullptr || k <= 0 ||
      k % 64 || n <= 0 || row_div < 1 || max_slots < 1 || (pair_weight == nullptr && out_ld < n))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16)) return SEVENTY_ERR_MISALIGNED;
  int bad = 0;
  const int code = gemv_dispatch(type, [&](auto f) {
    using F = decltype(f);
    if (!fits<F>(k) || (is_tiled<F>::value && wbase != nullptr && !aligned(wbase, 64))) {
      bad = 1;
      return;
    }
    gguf_moe_gemm_kernel<F><<<dim3((n + kGemmRows - 1) / kGemmRows, max_slots), 128, 0, stream>>>(
        out, out_ld, static_cast<const half *>(x), row_div, k, n, static_cast<const uint8_t *const *>(wptrs),
        static_cast<const uint8_t *>(wbase), w_stride, order, slot_expert, slot_start, slot_count, num_slots,
        pair_weight, compact);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

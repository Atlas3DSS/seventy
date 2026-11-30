#pragma once

/*
 * What ggml's vecdotq.cuh (copied from llama.cpp, MIT License, Copyright (c) 2023-2026 The ggml authors; see
 * LICENSE in this folder) takes from ggml-cuda/common.cuh, for NVIDIA GPUs only: the block formats of
 * ggml-common.h with their CUDA tables, the 4-way int8 dot product and the FP8 scale conversions. seventy includes
 * the copied files unchanged but for vecdotq.cuh's include of this file.
 */

#include <cuda_fp16.h>
#include <cstdint>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
  return __dp4a(a, b, c);
}

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
  const uint32_t bits = x == 0 ? 0x00400000u : static_cast<uint32_t>(x) << 23;
  return __uint_as_float(bits);
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
  if (x == 0 || x == 0x7f || x == 0xff) {
    return 0.0f;
  }
  const int exp = (x >> 3) & 0xf;
  const int man = x & 0x7;
  const float value = exp == 0 ? ldexpf(static_cast<float>(man), -9) : ldexpf(1.0f + man / 8.0f, exp - 7);
  return value * 0.5f;
}

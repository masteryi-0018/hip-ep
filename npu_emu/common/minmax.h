/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Vector compare and max / min: fp32, 16-bit (bf16 / f16 codes) and fp8 codes.
 *
 * Special values ([measured] against the NPU, [unverified] otherwise): vmax / vmin order -0
 * below +0 and give 0x7fc00000 for a NaN operand [measured]. The 16-bit and fp8 vector max /
 * min order -0 below +0 and return a NaN operand as it is, the first one if both are NaN
 * [measured]; reduce16 folds the lanes by halves, the lower half first [measured]; the
 * compare-and-select forms cmp_max16 / cmp_min16 give the canonical NaN [measured]; equal
 * values keep the first operand; `above` and the compares follow IEEE order [unverified].
 */
#ifndef NPU_EMU_MINMAX_H_
#define NPU_EMU_MINMAX_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/float_cvt.h"

namespace npu_emu {

// fp32 max / min: -0 orders below +0; a NaN operand gives 0x7fc00000.
__host__ __device__ inline float vmax(float a, float b) {
  if (a != a || b != b) return qnan();
  if (a == b) return f32_bits(a) >> 31 ? b : a;
  return a > b ? a : b;
}
__host__ __device__ inline float vmin(float a, float b) {
  if (a != a || b != b) return qnan();
  if (a == b) return f32_bits(a) >> 31 ? a : b;
  return a < b ? a : b;
}

// Vector compares (IEEE order: -0 == +0, a NaN compares false).
__host__ __device__ inline bool veq(float a, float b) { return a == b; }
__host__ __device__ inline bool vgt(float a, float b) { return a > b; }
__host__ __device__ inline bool vge(float a, float b) { return a >= b; }

// a strictly above b in the vmax order (-0 below +0); a NaN is never above and nothing is
// above it (a compare-and-select max keeps its running value on a NaN).
__host__ __device__ inline bool above(float a, float b) {
  return a == a && b == b && f32_bits(vmax(a, b)) != f32_bits(b);
}

// vmin(vmax(v, lo), hi).
__host__ __device__ inline float vclamp(float v, float lo, float hi) {
  return vmin(vmax(v, lo), hi);
}

// 16-bit vector max / min of t codes (BF16 / F16): -0 orders below +0, equal values keep a;
// a NaN operand is returned as it is, a when both are NaN.
__host__ __device__ inline uint16_t max16(uint16_t a, uint16_t b, npu_dtype t) {
  const float fa = decode_float(a, t), fb = decode_float(b, t);
  if (fa != fa) return a;
  if (fb != fb) return b;
  return f32_bits(vmax(fa, fb)) == f32_bits(fa) ? a : b;
}
__host__ __device__ inline uint16_t min16(uint16_t a, uint16_t b, npu_dtype t) {
  const float fa = decode_float(a, t), fb = decode_float(b, t);
  if (fa != fa) return a;
  if (fb != fb) return b;
  return f32_bits(vmin(fa, fb)) == f32_bits(fa) ? a : b;
}

// Vector reduce of the n lanes v (n a power of two, v overwritten): v[l] = max16(v[l], v[l + h])
// for h = n / 2, ..., 1, so on two NaN lanes the lower one wins.
__host__ __device__ inline uint16_t reduce16(uint16_t* v, int n, bool is_max, npu_dtype t) {
  for (int h = n / 2; h > 0; h /= 2)
    for (int l = 0; l < h; ++l) v[l] = is_max ? max16(v[l], v[l + h], t) : min16(v[l], v[l + h], t);
  return v[0];
}

// Compare-and-select max / min of t codes: the order of max16, a NaN operand gives the
// canonical NaN (0x7fc0 / 0x7e00).
__host__ __device__ inline uint16_t cmp_max16(uint16_t a, uint16_t b, npu_dtype t) {
  const float fa = decode_float(a, t), fb = decode_float(b, t);
  if (fa != fa || fb != fb) return t == NPU_F16 ? 0x7e00 : 0x7fc0;
  return max16(a, b, t);
}
__host__ __device__ inline uint16_t cmp_min16(uint16_t a, uint16_t b, npu_dtype t) {
  const float fa = decode_float(a, t), fb = decode_float(b, t);
  if (fa != fa || fb != fb) return t == NPU_F16 ? 0x7e00 : 0x7fc0;
  return min16(a, b, t);
}

// fp8 vector max of two codes: the rule of max16.
__host__ __device__ inline uint8_t fp8_max(uint8_t a, uint8_t b) {
  if ((a & 0x7f) == 0x7f) return a;
  if ((b & 0x7f) == 0x7f) return b;
  return above(fp8_to_f32(b), fp8_to_f32(a)) ? b : a;
}

}  // namespace npu_emu

#endif  // NPU_EMU_MINMAX_H_

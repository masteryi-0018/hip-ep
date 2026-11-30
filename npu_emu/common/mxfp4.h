/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * mxfp4 (OCP MX): blocks of 32 values in 17 bytes, a scale byte s (E8M0) and 32 E2M1 nibbles,
 * value 2i in the low half of byte 1 + i. A nibble is a sign bit and a magnitude code 0..7 for
 * 0, 0.5, 1, 1.5, 2, 3, 4, 6; the value is that times 2^(s - 127), s = 255 is a NaN block.
 *
 * Special values ([model] = the instruction model): the encoder reads an fp32 subnormal as a
 * zero and keeps the sign of every value that rounds to zero; an infinity becomes +-6 and counts
 * as the largest finite exponent; a NaN becomes +-6 with its sign and makes the scale 255, the
 * other values of its block being divided by 2^126; an all-zero block gets scale 0 [model]. The
 * decoder gives +0 for a zero of either sign and below 2^-126, the signed infinity on overflow
 * and 0x7f800001 for a whole NaN block [model]. The MMAC follows the flags of mmac.h: a scale
 * 255 in any of its blocks is a NaN operand [model].
 */
#ifndef NPU_EMU_MXFP4_H_
#define NPU_EMU_MXFP4_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/bits.h"
#include "common/int_round.h"
#include "common/mmac.h"

namespace npu_emu {

constexpr int kMxfp4Block = 32, kMxfp4Bytes = 17;

// Twice the magnitude of code c (0..7): 0, 1, 2, 3, 4, 6, 8, 12.
__host__ __device__ inline int e2m1_halves(int c) {
  return c < 4 ? c : (4 + 2 * (c & 1)) << (c >= 6);
}

// Encodes 32 fp32 values. Each value has the exponent field of its fp32 rounded to one fraction
// bit (capped at 254, 0 for a zero); the scale is the largest of them minus 2, at least 0, and
// every value over 2^(scale - 127) is rounded to the E2M1 grid with `rnd` and saturated to 6.
__device__ inline void encode_mxfp4(const float* v, Rnd rnd, uint8_t* blk) {
  int emax = 0;
  bool nan = false;
  for (int k = 0; k < kMxfp4Block; ++k) {
    const uint32_t a = f32_bits(v[k]) & 0x7fffffffu;
    if (a < 0x800000u) continue;
    nan |= a > 0x7f800000u;
    const int e = int((a + 0x200000u) >> 23);  // a significand of 1.75 or more carries
    emax = e < 254 ? (e > emax ? e : emax) : 254;
  }
  const int s = nan ? 253 : (emax > 2 ? emax - 2 : 0);
  blk[0] = uint8_t(nan ? 255 : s);
  for (int j = 0; j < 16; ++j) blk[1 + j] = 0;
  for (int k = 0; k < kMxfp4Block; ++k) {
    const uint32_t b = f32_bits(v[k]);
    const int e = (b >> 23) & 0xff;
    int code = 7;
    if (e == 0) {
      code = 0;
    } else if (e < 255) {
      // the value over 2^(s - 127) is sig * 2^(e - s - 23); the grid step is 0.5 below 2, 1
      // below 4 and 2 above
      const int d = e - s, step = d < 1 ? -1 : d - 1;
      const uint64_t q = shift_round_mag((b & 0x7fffffu) | 0x800000u, 23 - d + step, rnd, b >> 31);
      const int c = int(q) + 2 * (step + 1);  // a carry gives the first code of the next binade
      code = c > 7 ? 7 : c;
    }
    blk[1 + k / 2] |= uint8_t((code | int(b >> 31) << 3) << (4 * (k & 1)));
  }
}

// Nibble k of a block.
__host__ __device__ inline int mxfp4_code(const uint8_t* blk, int k) {
  return (blk[1 + k / 2] >> (4 * (k & 1))) & 15;
}

// Value k of a block, as its product with 1.0 in the matrix unit gives it.
__device__ inline float decode_mxfp4(const uint8_t* blk, int k) {
  if (blk[0] == 255) return bits_f32(0x7f800001u);
  const int c = mxfp4_code(blk, k);
  const float m = ldexpf(float(e2m1_halves(c & 7)), int(blk[0]) - 128);
  if (m < 0x1p-126f) return 0.0f;
  return c & 8 ? -m : m;
}

// Fields of a block as the matrix unit loads them (E4M3): the scale, the signed 4-bit
// significands and their exponents, value = m * 2^(e - 10 + s - 127), a zero 0 and 0.
struct Mxfp4Fields {
  int s;
  int8_t m[kMxfp4Block], e[kMxfp4Block];
};

__host__ __device__ inline void mxfp4_fields(const uint8_t* blk, Mxfp4Fields* o) {
  o->s = blk[0];
  for (int k = 0; k < kMxfp4Block; ++k) {
    const int c = mxfp4_code(blk, k), a = c & 7;
    const int m = a < 2 ? 8 * a : 8 + 4 * (a & 1);
    o->m[k] = int8_t(c & 8 ? -m : m);
    o->e[k] = int8_t(a ? 6 + a / 2 : 0);
  }
}

// One MMAC: the accumulator plus the 64 products of two blocks of x and z. Each block is a half
// of the fp8 MMAC (every product rounded half to even at the half's largest product exponent)
// whose exponent also carries both scales.
__device__ inline uint32_t mmac_mxfp4(uint32_t acc, const Mxfp4Fields* x, const Mxfp4Fields* z) {
  int64_t hm[2] = {0, 0};
  int hex[2];
  MmacFlags f = acc_flags(acc);
  for (int h = 0; h < 2; ++h) {
    int pe[kMxfp4Block], top = 0;
    for (int k = 0; k < kMxfp4Block; ++k) {
      pe[k] = x[h].e[k] && z[h].e[k] ? x[h].e[k] + z[h].e[k] : 0;
      top = pe[k] > top ? pe[k] : top;
    }
    for (int k = 0; k < kMxfp4Block; ++k)
      hm[h] +=
          shift_round(int64_t(x[h].m[k] * z[h].m[k]) * (int64_t(1) << 17), top - pe[k], kHalfEven);
    hex[h] = top - 14 + x[h].s + z[h].s - 254;
    f.nan |= x[h].s == 255 || z[h].s == 255;
  }
  return apply_flags(merge_halves(acc, hm, hex), f);
}

}  // namespace npu_emu

#endif  // NPU_EMU_MXFP4_H_

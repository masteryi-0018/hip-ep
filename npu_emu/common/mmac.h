/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * The matrix unit: the accumulate / normalise stages, the bf16 / bfp16 / mx6 / fp8 MMACs, the
 * single-value MMACs and the decodes through an identity multiply.
 *
 * Special values ([measured] against the NPU, [model] = the instruction model of the reference
 * models): finite results follow the instruction model [measured]; the MMACs carry NaN and
 * infinity as flags next to the finite arithmetic: a NaN operand (block formats: a block
 * exponent 255 in the group), 0 * inf (bf16), a NaN accumulator or infinities of both signs give
 * 0x7f800001, an infinite product or accumulator its infinity [model]; overflow gives the signed
 * infinity, underflow and a zero sum +0 [model]; the fp8 identity decode spreads a NaN over its
 * group of 8 as 0x7fc00000 and turns -0 into +0 [measured]; the bfp16 identity decode underflows
 * to +0 below 2^-126 [measured on the bf16 cast]; the mx6 identity decode gives 0x7f810000 for a
 * group of 4 blocks with an exponent 255 and +0 for a block of exponent 0 or 1 [measured on the
 * bf16 cast; exponents 2 to 100 and the alignment inside a group unverified].
 */
#ifndef NPU_EMU_MMAC_H_
#define NPU_EMU_MMAC_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/block_fp.h"
#include "common/mac.h"

namespace npu_emu {

// The fp32 accumulator as a signed 24-bit significand (subnormals flushed) and
// the exponent field.
__device__ inline int64_t acc_significand(uint32_t acc, int* e) {
  *e = int((acc >> 23) & 0xff);
  const int64_t m = *e ? ((int64_t(1) << 23) | (acc & 0x7fffff)) : 0;
  return (acc >> 31) ? -m : m;
}

// The NaN / infinity flags of one MMAC, started from its accumulator.
struct MmacFlags {
  bool nan, pinf, ninf;
};
__device__ inline MmacFlags acc_flags(uint32_t acc) {
  const uint32_t m = acc & 0x7fffffff;
  return {m > 0x7f800000u, acc == 0x7f800000u, acc == 0xff800000u};
}
// The finite result r with the flags applied.
__device__ inline uint32_t apply_flags(uint32_t r, const MmacFlags& f) {
  if (f.nan || (f.pinf && f.ninf)) return 0x7f800001u;
  return f.pinf ? 0x7f800000u : f.ninf ? 0xff800000u : r;
}

// The signed sum `man` (|man| < 2^32, unit 2^(dexp - 158)) rounded half to even
// to fp32 bits; underflow (and a zero sum) flushes to +0.
__device__ inline uint32_t flp_nrm(int64_t man, int dexp) {
  const uint32_t sgn = man < 0 ? 1u : 0u;
  uint32_t m32 = uint32_t((man < 0 ? -man : man) & 0xffffffff);
  if (m32 == 0) return 0;
  const int zc = __clz(m32);
  m32 <<= zc;
  int exp = dexp - zc;
  const uint32_t stk = (m32 & 0x7f) != 0, grd = (m32 >> 7) & 1, lsb = (m32 >> 8) & 1;
  const uint32_t rup = grd & (stk | lsb);
  const uint32_t eup = ((m32 >> 7) & 0xffffff) == 0xffffff;
  const uint32_t mant = (((m32 >> 8) & 0x7fffff) + rup) & 0x7fffff;
  exp += int(eup);
  if (exp >= 255) return (sgn << 31) | 0x7f800000u;
  if (exp <= 0) return 0;
  return (sgn << 31) | (uint32_t(exp) << 23) | mant;
}

// Accumulate + normalise of the 8-block MMACs (bfp16 / mx6): the accumulator and
// the exact block sums s[b] (value s * 2^(ce - 266)) aligned to the largest
// exponent, each rounded half to even, summed. |s| < 2^50.
__device__ inline uint32_t block_acc(uint32_t acc, const int64_t* s, const int* ce) {
  int acc_e;
  const int64_t a_m = acc_significand(acc, &acc_e);
  const int a_e = acc_e + 127;
  int exp = a_e;
  for (int b = 0; b < 8; ++b) exp = ce[b] > exp ? ce[b] : exp;
  int64_t man = shift_round(a_m, exp - a_e, kHalfEven);
  for (int b = 0; b < 8; ++b) man += shift_round(s[b] * 2048, exp - ce[b], kHalfEven);
  return flp_nrm(man, exp - 0x77);
}

// bf16 signed significand with the hidden bit unless the exponent field is 0, and the
// exponent (a subnormal gets 1, a zero 0).
__device__ inline void bf16_sig(uint16_t b, int64_t* man, int* e) {
  int ex = (b >> 7) & 0xff;
  const int m = b & 0x7f;
  int64_t v = m | (ex ? 0x80 : 0);
  if (ex == 0 && m) ex = 1;
  *man = (b & 0x8000) ? -v : v;
  *e = ex;
}

// The fp32 accumulator acc plus two half sums hm[h] (product units at exponent hex[h]),
// each aligned to the largest exponent and rounded half to even, then normalised once
// (flp_nrm).
__device__ inline uint32_t merge_halves(uint32_t acc, const int64_t* hm, const int* hex) {
  int acc_e;
  const int64_t a_m = acc_significand(acc, &acc_e);
  const int a_ex = acc_e - 127;
  const int exp = (a_ex > hex[0] && a_ex > hex[1]) ? a_ex : (hex[0] > hex[1] ? hex[0] : hex[1]);
  int64_t man = shift_round(a_m, exp - a_ex, kHalfEven);
  for (int h = 0; h < 2; ++h) man += shift_round(hm[h], exp - hex[h], kHalfEven);
  return flp_nrm(man * 2, exp + 134);
}

// One bf16 MMAC: fp32 accumulator bits acc plus the 32 products x[p * sx] * z[p * sz] (lanes
// from n_valid are zero) in two halves of 16, each half aligned to its largest exponent.
__device__ inline uint32_t mmac_bf16(uint32_t acc, const uint16_t* x, int64_t sx,
                                     const uint16_t* z, int64_t sz, int n_valid) {
  int64_t pm[32], hm[2] = {0, 0};
  int pe[32], hmax[2] = {0, 0};
  MmacFlags f = acc_flags(acc);
  for (int p = 0; p < 32; ++p) {
    pm[p] = 0;
    pe[p] = 0;
    if (p < n_valid) {
      int64_t xm, zm;
      int xe, ze;
      bf16_sig(x[p * sx], &xm, &xe);
      bf16_sig(z[p * sz], &zm, &ze);
      if (xe == 0xff || ze == 0xff) {
        const uint16_t xa = x[p * sx] & 0x7fff, za = z[p * sz] & 0x7fff;
        if (xa > 0x7f80 || za > 0x7f80 || !xa || !za)
          f.nan = true;
        else if ((x[p * sx] ^ z[p * sz]) & 0x8000)
          f.ninf = true;
        else
          f.pinf = true;
      }
      pm[p] = xm * zm;
      pe[p] = (xe == 0 || ze == 0) ? 0 : xe + ze;
    }
    if (pe[p] > hmax[p >> 4]) hmax[p >> 4] = pe[p];
  }
  for (int p = 0; p < 32; ++p)
    hm[p >> 4] += shift_round(pm[p] * 512, hmax[p >> 4] - pe[p], kHalfEven);
  const int hex[2] = {hmax[0] - 254, hmax[1] - 254};
  return apply_flags(merge_halves(acc, hm, hex), f);
}

// One bfp16 block MMAC: 8 blocks of x against 8 blocks of z; block b contributes the exact
// sum of its 8 int8 products at exponent x[b].e + z[b].e.
__device__ inline uint32_t mmac_bfp16(uint32_t acc, const Bfp16Fields* x, const Bfp16Fields* z) {
  int64_t s[8];
  int ce[8];
  MmacFlags f = acc_flags(acc);
  for (int b = 0; b < 8; ++b) {
    int64_t t = 0;
    for (int j = 0; j < 8; ++j) t += int64_t(x[b].m[j]) * z[b].m[j];
    s[b] = t;
    ce[b] = x[b].e + z[b].e;
    f.nan |= x[b].e == 255 || z[b].e == 255;
  }
  return apply_flags(block_acc(acc, s, ce), f);
}

// One mx6 block MMAC: per pair p the two products are summed and shifted left by
// 2 - (x.s[p] + z.s[p]); block sums are scaled by 16.
__device__ inline uint32_t mmac_mx6(uint32_t acc, const Mx6Fields* x, const Mx6Fields* z) {
  int64_t s[8];
  int ce[8];
  MmacFlags f = acc_flags(acc);
  for (int b = 0; b < 8; ++b) {
    int64_t t = 0;
    for (int p = 0; p < 8; ++p) {
      const int64_t pair = int64_t(x[b].m[2 * p]) * z[b].m[2 * p] +
                           int64_t(x[b].m[2 * p + 1]) * z[b].m[2 * p + 1];
      t += pair * (int64_t(1) << (2 - x[b].s[p] - z[b].s[p]));
    }
    s[b] = t * 16;
    ce[b] = x[b].e + z[b].e;
    f.nan |= x[b].e == 255 || z[b].e == 255;
  }
  return apply_flags(block_acc(acc, s, ce), f);
}

// fp8 (E4M3) significand with the hidden bit unless the exponent field is 0, and the
// exponent (a subnormal gets 1, a zero 0).
__host__ __device__ inline void fp8_sig(uint8_t b, int* m, int* e) {
  int ex = (b >> 3) & 0xf;
  const int mm = b & 7;
  const int sig = mm | (ex ? 8 : 0);
  if (ex == 0 && mm) ex = 1;
  *m = (b & 0x80) ? -sig : sig;
  *e = ex;
}

// One fp8 MMAC: the accumulator plus the 64 products x[p * sx] * z[p * sz] (lanes from n_valid
// are zero) in two halves of 32, each product rounded half to even at its half's largest
// exponent.
__device__ inline uint32_t mmac_fp8(uint32_t acc, const uint8_t* x, int64_t sx, const uint8_t* z,
                                    int64_t sz, int n_valid) {
  int64_t pm[64], hm[2] = {0, 0};
  int pe[64], hmax[2] = {0, 0};
  MmacFlags f = acc_flags(acc);
  for (int p = 0; p < 64; ++p) {
    pm[p] = 0;
    pe[p] = 0;
    if (p < n_valid) {
      int xm, xe, zm, ze;
      fp8_sig(x[p * sx], &xm, &xe);
      fp8_sig(z[p * sz], &zm, &ze);
      f.nan |= (x[p * sx] & 0x7f) == 0x7f || (z[p * sz] & 0x7f) == 0x7f;
      pm[p] = int64_t(xm) * zm;
      pe[p] = (xe == 0 || ze == 0) ? 0 : xe + ze;
    }
    if (pe[p] > hmax[p >> 5]) hmax[p >> 5] = pe[p];
  }
  for (int p = 0; p < 64; ++p)
    hm[p >> 5] += shift_round(pm[p] * (int64_t(1) << 17), hmax[p >> 5] - pe[p], kHalfEven);
  const int hex[2] = {hmax[0] - 14, hmax[1] - 14};
  return apply_flags(merge_halves(acc, hm, hex), f);
}

// ---- single-value MMACs ----

// acc + x in the matrix unit: one bf16 MMAC of x against a staged 1.0. An x that is not exact in
// bf16 keeps the fp32 add.
__device__ inline float mmac_add_bf16(float acc, float x) {
  if (f32_bits(x) & 0xffff) return add_q(acc, x);
  const uint16_t xb = uint16_t(f32_bits(x) >> 16), one = 0x3f80;
  return bits_f32(mmac_bf16(f32_bits(acc), &xb, 0, &one, 0, 1));
}

// The accumulator plus value k of bfp16 block b against a staged 1.0 (64 * 2^-6), the other
// lanes zero: one block MMAC over the group of blocks [g0, min(g0 + 8, nblk)). A block outside
// its group adds nothing.
__device__ inline uint32_t bfp16_identity_acc(uint32_t acc, const uint8_t* in, int64_t g0,
                                              int64_t nblk, int64_t b, int k) {
  int64_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int ce[8];
  MmacFlags f = acc_flags(acc);
  for (int j = 0; j < 8; ++j) {
    const int e = g0 + j < nblk ? in[(g0 + j) * 9] : 0;
    ce[j] = e + 127;
    f.nan |= e == 255;
  }
  if (b >= g0 && b < g0 + 8 && b < nblk) s[b - g0] = int64_t(int8_t(in[b * 9 + 1 + k])) * 64;
  return apply_flags(block_acc(acc, s, ce), f);
}

// acc + value k of bfp16 block b (group [g0, min(g0 + 8, nblk))) as one identity block MMAC
// onto the fp32 accumulator.
__device__ inline float mmac_add_bfp16(const uint8_t* in, int64_t g0, int64_t nblk, int64_t b,
                                       int k, float acc) {
  return bits_f32(bfp16_identity_acc(f32_bits(acc), in, g0, nblk, b, k));
}

// ---- chains over a reduction length ----

// The bf16 dot product of k elements x[p * sx] * z[p * sz] onto acc, one MMAC per 32.
__device__ inline uint32_t mmac_chain_bf16(uint32_t acc, const uint16_t* x, int64_t sx,
                                           const uint16_t* z, int64_t sz, int64_t k) {
  for (int64_t p = 0; p < k; p += 32)
    acc = mmac_bf16(acc, x + p * sx, sx, z + p * sz, sz, int(k - p < 32 ? k - p : 32));
  return acc;
}

// The bfp16 dot product of nblk blocks (a multiple of 8) x[j * sx], z[j * sz] onto acc.
__device__ inline uint32_t mmac_chain_bfp16(uint32_t acc, const uint8_t* x, int64_t sx,
                                            const uint8_t* z, int64_t sz, int64_t nblk) {
  Bfp16Fields xf[8], zf[8];
  for (int64_t j0 = 0; j0 < nblk; j0 += 8) {
    for (int j = 0; j < 8; ++j) {
      bfp16_fields(x + (j0 + j) * sx * 9, &xf[j]);
      bfp16_fields(z + (j0 + j) * sz * 9, &zf[j]);
    }
    acc = mmac_bfp16(acc, xf, zf);
  }
  return acc;
}

// ---- decodes through an identity multiply ----

// bfp16 identity-multiply decode of value k of block b in the 64-element group of blocks
// [g0, min(g0 + 8, nblk)): the identity MMAC onto a zero accumulator. Under the group's
// largest exponent E the mantissa of a block with exponent e is rounded half to even to a
// multiple of 2^(E - e - 17); a zero, or a result below 2^-126, is +0; an exponent 255 makes
// the whole group 0x7f800001.
__device__ inline float decode_bfp16_identity(const uint8_t* in, int64_t g0, int64_t nblk,
                                              int64_t b, int k) {
  return bits_f32(bfp16_identity_acc(0u, in, g0, nblk, b, k));
}

// decode_bfp16_identity with groups of 8 blocks from the buffer start.
__device__ inline float decode_bfp16_group(const uint8_t* in, int64_t b, int64_t nblk, int k) {
  return decode_bfp16_identity(in, b & ~int64_t(7), nblk, b, k);
}

// mx6 identity-multiply decode of value k of block b, groups of 4 blocks from the buffer
// start. The blocks are aligned to the largest exponent E of the group: a value is rounded half
// to even to a multiple of 2^(E - 277). A zero, or a result below 2^-126, is +0; an exponent 255
// makes the whole group the NaN 0x7f810000.
__device__ inline float decode_mx6_group(const uint8_t* in, int64_t b, int64_t nblk, int k) {
  const int64_t g0 = b & ~int64_t(3);
  int top = 0;
  for (int64_t j = g0; j < g0 + 4 && j < nblk; ++j) top = in[j * 12] > top ? in[j * 12] : top;
  if (top == 255) return bits_f32(0x7f810000u);
  Mx6Fields f;
  mx6_fields(in + b * 12, &f);
  const int gap = top - f.e + f.s[k / 2];  // the unit of value k is 2^(147 - gap) grid steps
  const int64_t m = gap > 147 ? shift_round(f.m[k], gap - 147, kHalfEven) : f.m[k];
  const float v = ldexpf(float(m), gap > 147 ? top - 277 : f.e - f.s[k / 2] - 130);
  return fabsf(v) < 0x1p-126f ? 0.0f : v;
}

// decode_bfp16_group rounded half to even to bf16 (the bfp16 -> bf16 cast).
__device__ inline uint16_t decode_bfp16_bf16(const uint8_t* in, int64_t b, int64_t nblk, int k) {
  return f32_to_bf16(decode_bfp16_group(in, b, nblk, k), kHalfEven);
}

// fp8 values are decoded in rows of 8 consecutive elements: whether the row of element i
// (aligned to the buffer start, n elements) holds a NaN.
__device__ inline bool fp8_row_nan(const uint8_t* p, int64_t i, int64_t n) {
  const int64_t r = i & ~int64_t(7);
  for (int64_t k = r; k < r + 8 && k < n; ++k)
    if ((p[k] & 0x7f) == 0x7f) return true;
  return false;
}

// fp8 decode through the identity multiply: code c of a group with or without a NaN;
// a NaN group gives 0x7fc00000, -0 becomes +0. For every other code this is the fp8 MMAC of
// c against 1.0 onto a zero accumulator.
__host__ __device__ inline float fp8_decode_identity(uint8_t c, bool group_nan) {
  return group_nan ? qnan() : fp8_to_f32(c) + 0.0f;
}
__device__ inline float fp8_decode_identity(const uint8_t* p, int64_t i, int64_t n) {
  return fp8_decode_identity(p[i], fp8_row_nan(p, i, n));
}

// Element i of a buffer of n as fp32: FP8 through the identity decode, BFP16 through the
// bfp16 -> bf16 cast, F32 / F16 / BF16 as stored.
__device__ inline float load_any(const void* p, npu_dtype t, int64_t i, int64_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  if (t == NPU_FP8) return fp8_decode_identity(b, i, n);
  if (t == NPU_BFP16) return bf16_to_f32(decode_bfp16_bf16(b, i >> 3, n >> 3, int(i & 7)));
  return load_float(p, t, i);
}

}  // namespace npu_emu

#endif  // NPU_EMU_MMAC_H_

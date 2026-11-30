/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * fp32 multiply-add of the vector unit: multiply / add / subtract / fma / divide with a
 * determined NaN and their negated forms, the integer MAC, the 16-bit multiply and the vector
 * reduce-add.
 *
 * Special values ([model] = the instruction model of the NPU): mul_q / add_q / sub_q / fma_q /
 * negmul_q / msc_q / mac_exact read a subnormal operand as a zero of its sign and flush a
 * subnormal result the same way; a NaN operand, 0 * inf or inf - inf gives 0x7f800001 with the
 * sign of the aligned significand sum (vmac_nan; fma16_q for f16 operands) [model]; an exact zero
 * sum of mac_exact is +0 [default]; div_q returns the first NaN operand quieted, else 0xffc00000
 * for 0 / 0 and inf / inf [default]; mul16 flushes a subnormal result after rounding [measured]
 * and reads subnormal operands as zero, a bf16 NaN is 0x7f81 with the exclusive or of the operand
 * signs [model]; sub16 on bf16 reads subnormal operands as zero and turns a NaN operand into
 * 0x7f81 [measured]; vaddr_f32_reduce gives 0x7fffffff for a NaN operand or inf - inf, a signed
 * zero below 2^-126 and +0 for an exact zero [model].
 */
#ifndef NPU_EMU_MAC_H_
#define NPU_EMU_MAC_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/float_cvt.h"

namespace npu_emu {

// The NaN of the fp32 multiply-add x * y + a (a multiply alone with zero_acc). The unit has no
// special case for an all-ones exponent in its significand path: both terms are shifted to the
// larger exponent as unsigned magnitudes, signed and summed, and only the sign of that sum
// reaches the result.
__host__ __device__ inline float vmac_nan(float x, float y, float a, bool zero_acc) {
  const uint32_t bx = f32_bits(x), by = f32_bits(y), ba = zero_acc ? 0u : f32_bits(a);
  const int ex = (bx >> 23) & 0xff, ey = (by >> 23) & 0xff, ea = (ba >> 23) & 0xff;
  const uint64_t mx = ex ? (bx & 0x7fffff) | 0x800000 : 0, my = ey ? (by & 0x7fffff) | 0x800000 : 0;
  const uint64_t ma = ea ? (ba & 0x7fffff) | 0x800000 : 0;
  const int pe = (ex && ey) ? ex + ey - 127 : 0;
  const int em = pe > ea ? pe : ea;
  const int dm = em - pe < 58 ? em - pe : 58, da = em - ea;
  const int64_t mv = int64_t((mx * my << 2) >> dm);
  const int64_t av = da < 50 ? int64_t((ma << 25) >> da) : 0;
  const int64_t sum = (((bx ^ by) >> 31) ? -mv : mv) + ((ba >> 31) ? -av : av);
  return bits_f32(0x7f800001u | (sum < 0 ? 0x80000000u : 0u));
}

// fp32 x * y + a in one rounding (half to even), x * y alone with zero_acc (which keeps -0).
__host__ __device__ inline float vmac(float x, float y, float a, bool zero_acc = false) {
  x = ftz(x), y = ftz(y), a = ftz(a);
  const float r = zero_acc ? x * y : fmaf(x, y, a);
  return r != r ? vmac_nan(x, y, a, zero_acc) : ftz(r);
}

__host__ __device__ inline float mul_q(float a, float b) { return vmac(a, b, 0.0f, true); }
__host__ __device__ inline float fma_q(float a, float b, float c) { return vmac(a, b, c); }
__host__ __device__ inline float add_q(float a, float b) { return vmac(a, 1.0f, b); }
// a - b: b is negated by flipping its sign bit (a NaN included), then added.
__host__ __device__ inline float sub_q(float a, float b) { return add_q(a, neg_f32(b)); }

// fma_q on operands of the 16-bit type t (c may also be an fp32 accumulator). The f16 multiplier
// port keeps the 5-bit exponent, so only the sign of a NaN differs from fma_q: it is that of the
// sum with a non-finite f16 factor read as 2^16 * (1 + mantissa) and a non-finite addend, above
// every product, as 2^128.
__device__ inline float fma16_q(float a, float b, float c, npu_dtype t) {
  const float r = fma_q(a, b, c);
  if (r == r || t != NPU_F16) return r;
  auto rd = [](float v) -> double {
    const uint32_t u = f32_bits(ftz(v));
    if ((u & 0x7f800000u) != 0x7f800000u) return bits_f32(u);
    const double m = 65536.0 * (1.0 + double((u >> 13) & 0x3ff) / 1024.0);
    return (u >> 31) ? -m : m;
  };
  const double add = isfinite(c) ? double(ftz(c)) : copysign(0x1p128, double(c));
  const double s = rd(a) * rd(b) + add;
  return bits_f32(0x7f800001u | (s < 0.0 ? 0x80000000u : 0u));
}

// a / b; 0 / 0 and inf / inf are invalid operations.
__host__ __device__ inline float div_q(float a, float b) {
  if (a != a) return quiet_nan(a);
  if (b != b) return quiet_nan(b);
  const float r = a / b;
  return r != r ? default_nan() : r;
}

// -(a * b): the product, then its sign bit flipped.
__host__ __device__ inline float negmul_q(float a, float b) { return neg_f32(mul_q(a, b)); }
// c - a * b in one rounding: the sign bit of a is flipped (a NaN included).
__host__ __device__ inline float msc_q(float a, float b, float c) {
  return fma_q(neg_f32(a), b, c);
}

// x * c + a rounded once to fp32 (half to even), x an exact integer of any int64 value.
// Subnormals of c, a and the result are flushed.
__device__ inline float mac_exact(int64_t x, float c, float a) {
  c = ftz(c), a = ftz(a);
  float r;
  if (x == 0 || c == 0.0f || !isfinite(c) || !isfinite(a)) {
    r = fmaf(float(x), c, a);
    return r != r ? vmac_nan(float(x), c, a, false) : ftz(r);
  }
  auto split = [](float f, int64_t* m, int* e) {
    const uint32_t b = f32_bits(f);
    const int f_e = (b >> 23) & 0xff;
    const int64_t mag = f_e ? int64_t((b & 0x7fffff) | 0x800000) : int64_t(b & 0x7fffff);
    *m = (b >> 31) ? -mag : mag;
    *e = f_e ? f_e - 150 : -149;
  };
  int64_t mc, ma;
  int ec, ea;
  split(c, &mc, &ec);
  split(a, &ma, &ea);
  const __int128 p = __int128(x) * mc;  // < 2^87
  if (ma == 0) ea = ec;
  // Common unit 2^E with E 120 below the leading bit of the larger term: that term is exact, the
  // other is shifted left or right with a sticky bit (it can only lose bits when it is so far
  // below that no cancellation reaches it).
  auto bit_len = [](unsigned __int128 v) {
    const uint64_t h = uint64_t(v >> 64), l = uint64_t(v);
    return h ? 128 - __clzll(h) : (l ? 64 - __clzll(l) : 0);
  };
  const int top_p = ec + bit_len(p < 0 ? (unsigned __int128)(-p) : (unsigned __int128)p) - 1;
  const int top_a = ma ? ea + bit_len(ma < 0 ? uint64_t(-ma) : uint64_t(ma)) - 1 : top_p;
  const int E = (top_p > top_a ? top_p : top_a) - 120;
  auto place = [&](__int128 m, int e, bool* sticky) -> __int128 {
    const int sh = e - E;  // >= 0 for the larger term
    if (sh >= 0) return m << sh;
    if (-sh >= 127) {
      *sticky |= m != 0;
      return m < 0 ? -1 : 0;  // floor
    }
    *sticky |= (m & ((__int128(1) << -sh) - 1)) != 0;
    return m >> -sh;  // arithmetic: floor
  };
  bool sticky = false;
  const __int128 S = place(p, ec, &sticky) + place(ma, ea, &sticky);
  // value = (S + frac) * 2^E with 0 <= frac < 1 when sticky
  const bool neg = S < 0;
  unsigned __int128 mag = neg ? (unsigned __int128)(-S) : (unsigned __int128)S;
  if (neg && sticky) mag -= 1;  // |S + frac| = (|S| - 1) + (1 - frac)
  if (mag == 0) return 0.0f;
  // 63 bits and a sticky bit: a term only loses bits (sticky) far below the leading bit
  const int drop = bit_len(mag) > 63 ? bit_len(mag) - 63 : 0;
  uint64_t m64 = uint64_t(mag >> drop);
  if (drop && (sticky || (mag & (((unsigned __int128)1 << drop) - 1)) != 0)) m64 |= 1;
  uint32_t code = encode_mag(m64, E + drop, float_fmt(NPU_F32), kHalfEven, neg);
  if (code > 0x7f800000u) code = 0x7f800000u;
  return ftz(bits_f32(code | (neg ? 0x80000000u : 0u)));
}

// 16-bit vector multiply x * y of t codes (BF16 / F16): an operand subnormal in t reads as a
// zero of its sign, the product is rounded half to even, and a result below the smallest
// normal of t becomes a zero of its sign.
__device__ inline uint16_t mul16(uint16_t x, uint16_t y, npu_dtype t) {
  const FloatFmt f = float_fmt(t);
  const uint32_t emask = ((1u << f.ebits) - 1) << f.mbits, sbit = 1u << (f.ebits + f.mbits);
  auto operand = [&](uint32_t c) { return decode_float((c & emask) ? c : (c & sbit), t); };
  // the exact product is rounded once, to t: no fp32 flush before it
  const float a = operand(x), b = operand(y), r = a * b;
  if (r != r && t == NPU_BF16) return uint16_t(0x7f81 | ((x ^ y) & 0x8000));
  return uint16_t(encode_float(r != r ? vmac_nan(a, b, 0.0f, true) : r, t, kHalfEven, kFtzOut));
}

// 16-bit vector subtract a - b of t codes (BF16 / F16), rounded half to even. BF16: an operand
// subnormal in bf16 reads as a zero of its sign, and a NaN operand gives 0x7f81 with the sign it
// enters the difference with (b's flipped); F16 follows sub_q.
__host__ __device__ inline uint16_t sub16(uint16_t a, uint16_t b, npu_dtype t) {
  if (t == NPU_BF16) {
    if ((a & 0x7fff) > 0x7f80) return uint16_t(0x7f81 | (a & 0x8000));
    if ((b & 0x7fff) > 0x7f80) return uint16_t(0x7f81 | (~b & 0x8000));
    if (!(a & 0x7f80)) a &= 0x8000;
    if (!(b & 0x7f80)) b &= 0x8000;
  }
  return uint16_t(encode_float(sub_q(decode_float(a, t), decode_float(b, t)), t, kHalfEven));
}

// mul16 on fp32 values exact in t, as fp32.
__device__ inline float mul16_f32(float a, float b, npu_dtype t) {
  const uint16_t x = uint16_t(encode_float(a, t, kHalfEven));
  const uint16_t y = uint16_t(encode_float(b, t, kHalfEven));
  return decode_float(mul16(x, y, t), t);
}

// Vector reduce-add of v[0..n) (n <= 32) and, if has_s, the scalar s. Every
// operand is rounded half to even to a multiple of 2^(E - 157), E the largest
// exponent (a subnormal counts as exponent 1; operands 32 or more binades below
// E are dropped); the aligned integers are summed exactly and the sum is rounded
// once to 24 bits, half to even. A result below 2^-126 is a zero with the sign of
// the sum; an exact zero is +0; overflow gives the signed infinity. A NaN
// operand, or +inf with -inf, gives 0x7fffffff; else an infinite operand wins.
__device__ inline float vaddr_f32_reduce(const float* v, int n, bool has_s = false,
                                         float s = 0.0f) {
  const int cnt = n + (has_s ? 1 : 0);
  auto op = [&](int k) { return f32_bits(k < n ? v[k] : s); };
  int emax = 1;
  bool nan = false, pinf = false, ninf = false;
  for (int k = 0; k < cnt; ++k) {
    const uint32_t b = op(k);
    const int e = (b >> 23) & 0xff;
    if (e == 0xff) {
      if (b & 0x7fffff)
        nan = true;
      else if (b >> 31)
        ninf = true;
      else
        pinf = true;
    }
    emax = e > emax ? e : emax;
  }
  if (nan || (pinf && ninf)) return bits_f32(0x7fffffffu);
  if (pinf) return bits_f32(0x7f800000u);
  if (ninf) return neg_inf();
  int64_t total = 0;
  for (int k = 0; k < cnt; ++k) {
    const uint32_t b = op(k);
    const int e = (b >> 23) & 0xff;
    const int d = emax - (e ? e : 1);
    if (d >= 32) continue;
    const int64_t mag = int64_t((e ? 0x800000u : 0u) | (b & 0x7fffff)) << 7;
    int64_t q = mag >> d;
    if (d > 0) {
      const int64_t rem = mag & ((int64_t(1) << d) - 1), half = int64_t(1) << (d - 1);
      if (rem > half || (rem == half && (q & 1))) ++q;
    }
    total += (b >> 31) ? -q : q;
  }
  if (total == 0) return 0.0f;
  // |total| < 2^38: one 24-bit RNE; the scaling is exact in double.
  const double val = ldexp(double(__ll2float_rn(total)), emax - 157);
  if (fabs(val) < 0x1p-126) return total < 0 ? -0.0f : 0.0f;
  return __double2float_rn(val);  // exact, or +-inf on overflow
}

}  // namespace npu_emu

#endif  // NPU_EMU_MAC_H_

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy mirror of mac.h: fp32 multiply / add / subtract / fma with a determined NaN and
their negated forms, the exact-integer MAC, the flushing MAC, the 16-bit multiply and the
vector reduce-add."""

from fractions import Fraction

import numpy as np

from golden_bits import bits_f32, default_nan, f32_bits, neg_f32, quiet_nan
from golden_float_cvt import FMT, decode_float, encode_float, ftz, kFtzOut
from golden_int_round import Rnd

F32, F64 = np.float32, np.float64


def _fma64(a, b, c):
    """a * b + c rounded once to fp32; a float64 holding an fp32 or an integer below 2^29,
    b, c fp32, all finite."""
    with np.errstate(all="ignore"):
        return _fma64_body(a, b, c)


def _fma64_body(a, b, c):
    p = a * b.astype(F64)                         # exact: <= 29 + 24 bits
    c = c.astype(F64)
    s = p + c
    bb = s - p
    e = (p - (s - bb)) + (c - bb)                 # TwoSum: p + c == s + e exactly
    r = s.astype(F32)
    # s is the float64 nearest the exact sum, so rounding it to fp32 is correct
    # except when s lies exactly halfway between two fp32 values while e != 0.
    toward = np.where(s > r.astype(F64), np.inf, -np.inf).astype(F32)
    nb = np.nextafter(r, toward)
    mid = (r.astype(F64) + nb.astype(F64)) / 2 == s
    fix = mid & (e != 0) & (s != r.astype(F64))
    return np.where(fix, np.where(e > 0, np.maximum(r, nb), np.minimum(r, nb)), r).astype(F32)


def _nan(r, ops):
    """The NaN of a NaN result r: the first NaN operand, quieted; else 0xFFC00000."""
    sel = np.full(r.shape, default_nan(), F32)
    for v in reversed(ops):
        sel = np.where(np.isnan(v), quiet_nan(v), sel)
    return np.where(np.isnan(r), sel, r).astype(F32)


def vmac_nan(x, y, a, zero_acc=False):
    """The NaN of the fp32 multiply-add x * y + a: 0x7f800001 with the sign of the significand
    sum, an all-ones exponent read as an ordinary one."""
    def fields(v):
        b = f32_bits(v).astype(np.int64)
        e = (b >> 23) & 0xFF
        return b >> 31, e, np.where(e != 0, (b & 0x7FFFFF) | 0x800000, 0)
    (sx, ex, mx), (sy, ey, my), (sa, ea, ma) = fields(x), fields(y), fields(a)
    if zero_acc:
        sa, ea, ma = sa * 0, ea * 0, ma * 0
    pe = np.where((ex != 0) & (ey != 0), ex + ey - 127, 0)
    em = np.maximum(pe, ea)
    mv = ((mx * my) << 2) >> np.minimum(em - pe, 58)
    av = np.where(em - ea < 50, (ma << 25) >> np.minimum(em - ea, 58), 0)
    s = np.where((sx ^ sy) != 0, -mv, mv) + np.where(sa != 0, -av, av)
    return bits_f32(0x7F800001 | np.where(s < 0, 0x80000000, 0))


def vmac(x, y, a, zero_acc=False):
    """fp32 x * y + a in one rounding, x * y alone with zero_acc; subnormal operands and
    results become zeros of their sign."""
    with np.errstate(all="ignore"):
        x, y, a = (ftz(v) for v in np.broadcast_arrays(*(np.asarray(v, F32) for v in (x, y, a))))
        r = (x * y).astype(F32) if zero_acc else _fma(x, y, a)
        return np.where(np.isnan(r), vmac_nan(x, y, a, zero_acc), ftz(r)).astype(F32)


def fma_q(a, b, c):
    """fp32 a * b + c, one rounding."""
    return vmac(a, b, c)


def fma16_q(a, b, c, t):
    """fma_q on operands of the 16-bit type t; f16 only changes the sign of a NaN: a non-finite
    f16 factor reads as 2^16 * (1 + mantissa), a non-finite addend as 2^128."""
    r = fma_q(a, b, c)
    if t != "f16" or not np.isnan(r).any():
        return r

    def rd(v):
        v = ftz(np.asarray(v, F32))
        u = f32_bits(v)
        m = 65536.0 * (1.0 + ((u >> 13) & 0x3FF) / 1024.0)
        return np.where(np.isfinite(v), v.astype(F64), np.where(u >> 31, -m, m))
    c = ftz(np.asarray(c, F32)).astype(F64)
    s = rd(a) * rd(b) + np.where(np.isfinite(c), c, np.copysign(F64(2) ** 128, c))
    nan = bits_f32(0x7F800001 | np.where(s < 0, 0x80000000, 0))
    return np.where(np.isnan(r), nan, r).astype(F32)


def _fma(a, b, c):
    with np.errstate(all="ignore"):
        r = _fma64(a.astype(F64), b, c)
        # TwoSum is not meaningful for non-finite terms: IEEE result instead.
        bad = ~(np.isfinite(a) & np.isfinite(b) & np.isfinite(c)) | ~np.isfinite(r)
        ieee = (a.astype(F64) * b.astype(F64) + c.astype(F64)).astype(F32)
        r = np.where(bad, ieee, r)
        # An exact zero sum of non-zero terms is +0; signed zeros follow IEEE.
        p = a.astype(F64) * b.astype(F64)
        zero = (r == 0) & (p + c.astype(F64) == 0)
        both_neg = np.signbit(p) & np.signbit(c) & (p == 0) & (c == 0)
        return np.where(zero, np.where(both_neg, F32(-0.0), F32(0.0)), r).astype(F32)


def negmul_q(a, b):
    """-(a * b): the product, then its sign bit flipped."""
    return neg_f32(mul_q(a, b))


def msc_q(a, b, c):
    """c - a * b in one rounding: the sign bit of a is flipped (a NaN included)."""
    return fma_q(neg_f32(a), b, c)


def mul_q(a, b):
    return vmac(a, b, F32(0.0), True)


def add_q(a, b):
    return vmac(a, F32(1.0), b)


def div_q(a, b):
    """a / b; 0 / 0 and inf / inf give 0xFFC00000."""
    with np.errstate(all="ignore"):
        a, b = np.broadcast_arrays(np.asarray(a, F32), np.asarray(b, F32))
        return _nan((a / b).astype(F32), (a, b))


def sub_q(a, b):
    """a - b: b negated by flipping its sign bit (a NaN included), then added."""
    return add_q(a, neg_f32(b))


def _rne_f32(q):
    """Fraction -> nearest fp32 value (ties to even)."""
    if q == 0:
        return 0.0
    sgn = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    ulp = Fraction(2) ** (max(e, -126) - 23)
    n = a / ulp
    fl = n.numerator // n.denominator
    rem = n - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2):
        fl += 1
    return float(F32(sgn * fl * ulp))


def mac_exact(x, c, a):
    """x * c + a rounded once to fp32, x an exact integer of any int64 value; subnormals of c, a
    and the result are flushed. Broadcasting."""
    x, c, a = np.broadcast_arrays(np.asarray(x, np.int64), np.asarray(c, F32), np.asarray(a, F32))
    shape = x.shape
    x, c, a = x.reshape(-1), c.reshape(-1), a.reshape(-1)
    c, a = ftz(c), ftz(a)
    out = np.empty(x.shape, F32)
    plain = (x == 0) | (c == 0) | ~np.isfinite(c) | ~np.isfinite(a)
    with np.errstate(all="ignore"):
        xp, cp, ap = (v[plain].astype(F64) for v in (x, c, a))
        r = (xp * cp + ap).astype(F32)
        nan = vmac_nan(x[plain].astype(F32), c[plain], a[plain])
        out[plain] = np.where(np.isnan(r), nan, r)
        small = ~plain & (x > -(1 << 29)) & (x < (1 << 29))  # np.abs(INT64_MIN) is negative
        out[small] = _fma64(x[small].astype(F64), c[small], a[small])
        for i in np.nonzero(~plain & ~small)[0]:
            out[i] = _rne_f32(int(x[i]) * Fraction(float(c[i])) + Fraction(float(a[i])))
    return ftz(out).reshape(shape)


def mul16(x, y, t):
    """16-bit vector multiply of t ("bf16" / "f16") codes: an operand subnormal in t reads as
    a zero of its sign, the product is rounded half to even, and a result below the smallest
    normal of t becomes a zero of its sign; a bf16 NaN is 0x7f81 with the exclusive or of the
    operand signs."""
    ebits, mbits = FMT[t][:2]
    emask, sbit = ((1 << ebits) - 1) << mbits, 1 << (ebits + mbits)

    def operand(c):
        c = np.asarray(c, np.uint32)
        return decode_float(np.where(c & emask, c, c & sbit), t)

    xor = (np.asarray(x, np.uint16) ^ np.asarray(y, np.uint16)) & 0x8000
    # the exact product is rounded once, to t: no fp32 flush before it
    a, b = np.broadcast_arrays(operand(x), operand(y))
    with np.errstate(all="ignore"):
        r = (a * b).astype(F32)
    r = np.where(np.isnan(r), vmac_nan(a, b, F32(0.0), True), r).astype(F32)
    code = encode_float(r, t, Rnd.kHalfEven, kFtzOut).astype(np.uint16)
    return np.where(np.isnan(r) & (t == "bf16"), 0x7F81 | xor, code).astype(np.uint16)


def sub16(a, b, t):
    """16-bit vector subtract a - b of t codes, rounded half to even. bf16: an operand subnormal
    in bf16 reads as a zero of its sign, and a NaN operand gives 0x7f81 with the sign it enters
    the difference with (b's flipped); f16 follows sub_q."""
    a, b = np.broadcast_arrays(np.asarray(a, np.uint16), np.asarray(b, np.uint16))
    if t == "bf16":
        a_nan, b_nan = (a & 0x7FFF) > 0x7F80, (b & 0x7FFF) > 0x7F80
        a = np.where(a & 0x7F80, a, a & 0x8000)
        b = np.where(b & 0x7F80, b, b & 0x8000)
    r = encode_float(sub_q(decode_float(a, t), decode_float(b, t)), t, Rnd.kHalfEven)
    r = np.asarray(r).astype(np.uint16)
    if t == "bf16":
        r = np.where(b_nan, 0x7F81 | (~b & 0x8000), r)
        r = np.where(a_nan, 0x7F81 | (a & 0x8000), r)
    return r.astype(np.uint16)


def mul16_f32(a, b, t):
    """mul16 on fp32 values exact in t, as fp32."""
    return decode_float(mul16(encode_float(a, t), encode_float(b, t), t), t)


def _rne_shift(v, d):
    """Nonnegative int64 v >> d (0 <= d <= 62), rounded half to even."""
    d = np.asarray(d, np.int64)
    q = v >> d
    rem = v - (q << d)
    half = np.where(d > 0, np.int64(1) << np.maximum(d - 1, 0), 0)
    return q + ((d > 0) & ((rem > half) | ((rem == half) & (q & 1 == 1))))


def vaddr_f32_reduce(lanes, scalar=None):
    """Vector reduce-add over the last axis (+ an optional scalar per row)."""
    v = np.asarray(lanes, F32)
    if scalar is not None:
        v = np.concatenate([v, np.asarray(scalar, F32).reshape(v.shape[:-1] + (1,))], -1)
    b = v.view(np.uint32).astype(np.int64)
    neg, e, m = b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF
    ee = np.maximum(e, 1)
    sig = np.where(e > 0, m | (1 << 23), m) << 7
    E = ee.max(-1, keepdims=True)
    d = E - ee
    a = np.where(d >= 32, 0, _rne_shift(sig, np.minimum(d, 62)))
    S = np.where(neg == 1, -a, a).sum(-1)                  # |S| < 2^38
    mag = np.abs(S)
    nb = np.zeros(mag.shape, np.int64)                      # bit length of |S|
    for k in range(40):
        nb += (mag >> k) > 0
    sh = np.maximum(nb - 24, 0)
    q = _rne_shift(mag, sh)                                 # <= 2^24
    expo = E[..., 0] - 157 + sh                             # |S| ~ q * 2^expo
    val = np.ldexp(q.astype(np.float64), expo)
    with np.errstate(over="ignore"):
        out = np.where(S < 0, -val, val).astype(F32)
    out = np.where(val < 2.0 ** -126, np.where(S < 0, F32(-0.0), F32(0.0)), out)
    isnan = ((e == 255) & (m != 0)).any(-1)
    pinf = ((e == 255) & (m == 0) & (neg == 0)).any(-1)
    ninf = ((e == 255) & (m == 0) & (neg == 1)).any(-1)
    out = np.where(pinf, F32(np.inf), np.where(ninf, F32(-np.inf), out))
    out = np.where(isnan | (pinf & ninf), np.uint32(0x7FFFFFFF).view(F32), out)
    return np.asarray(out, F32)

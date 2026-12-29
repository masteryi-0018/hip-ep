# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Edge-value inputs of the golden tests, by data type.

A type is its short name: f32, bf16, f16, fp8, i8 .. i64, u8 .. u64, and the block formats bfp16,
mx6, mxfp4. Arrays come back as the entries take them: codes for the 8 / 16-bit floats, float32,
integers, packed bytes for the blocks. Everything is deterministic; `k` is the position of the
operand among the inputs of a call (0, 1, ...).

- special(t): the table of edge values of a type; finite(t): without infinities and NaNs;
  f32_limits(): fp32 values at the limits of the narrower types.
- edge(t, shape, k): elementwise inputs. Operands k = 0 and 1 meet in every pair of edge values,
  and each value meets itself, its opposite and its neighbours; the rest runs through all codes
  (8 / 16 bits) or through every exponent with rounding-boundary significands (f32).
- lines(t, shape, axis, k, start, group): inputs of a reduction along `axis` (sums, norms, matrix products,
  softmax). Every line along the axis holds one class of CLASSES, so that a NaN stays in its own
  line and does not hide cancellation, absorption or subnormal sums.
- mixed(t, shape, rate, k): ordinary values with a share `rate` of edge values (propagation of
  NaN / infinity through a kernel).
- blocks(t, n, k): n packed blocks with edge exponents and mantissas (elementwise and conversion
  kernels); block_lines for the reductions over blocks.
- COEFS: fp32 coefficients (scales, zero points, slopes); coefs(n, k, t): per-channel ones;
  one_special(base): a coefficient list with one special value at a time.
"""

from functools import lru_cache

import numpy as np

from golden_block_fp import encode_bfp16, encode_mx6
from golden_float_cvt import FMT, decode_float, encode_float
from golden_int_round import INT_RANGE, Rnd
from golden_mxfp4 import encode_mxfp4, pack_mxfp4

F32 = np.float32
FLOAT_STORE = {"f32": np.uint32, "bf16": np.uint16, "f16": np.uint16, "fp8": np.uint8}
INT_STORE = {f"{s}{b}": np.dtype(f"{'int' if s == 'i' else 'uint'}{b}").type
             for s in "iu" for b in (8, 16, 32, 64)}
BLOCK = {"bfp16": (8, encode_bfp16), "mx6": (16, encode_mx6), "mxfp4": (32, encode_mxfp4)}

# as Python floats, whose NaNs reach a float argument quiet; special("f32") has the signalling ones
COEFS = [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, *np.array(
    [0x7FC00000, 0xFFC12345, 0x7F800001, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF,
     0xFF7FFFFF], np.uint32).view(F32).tolist(), 0.37, 3e9]

# the classes of lines(); integer types replace the float-only ones by their range limits
CLASSES = ("normal", "ties", "cancel", "absorb", "max", "overflow", "small", "subnormal", "zero",
           "offset", "ramp", "one_nan", "one_inf", "inf_minus_inf", "nan", "mixed")


def _is_int(t):
    return t in INT_STORE


def _emit(codes, t):
    """int64 codes (integers: values, u64 modulo 2^64) in the storage type of t."""
    if _is_int(t):
        return codes.astype(INT_STORE[t])
    codes = codes.astype(FLOAT_STORE[t])
    return codes.view(F32) if t == "f32" else codes


def _codes(x, t):
    """Codes of fp32 values rounded to the float type t."""
    return encode_float(np.asarray(x, F32), t, Rnd.kHalfEven).astype(np.int64)


@lru_cache(None)
def _special_codes(t):
    if _is_int(t):
        bits, lo = int(t[1:]), (0 if t[0] == "u" else -(1 << (int(t[1:]) - 1)))
        hi = lo + (1 << bits) - 1
        v = [0, 1, -1, 2, lo, lo + 1, hi, hi - 1, lo // 2, hi // 2, hi // 2 + 1]
        if bits > 16:  # around the exact range of fp32 and the narrower integers
            v += [(1 << 24) - 1, 1 << 24, (1 << 24) + 1, -(1 << 24) - 1, 32767, 32768, 65535, 65536]
        if bits > 32:
            v += [1 << 31, (1 << 31) - 1, -(1 << 31) - 1, 1 << 32, (1 << 53) + 1]
        v = list(dict.fromkeys(x for x in v if lo <= x <= hi))
        return np.array([x - (1 << 64) if x >= 1 << 63 else x for x in v], np.int64)
    ebits, mbits, bias = FMT[t][:3]
    top, sign = ((1 << ebits) - 1) << mbits, 1 << (ebits + mbits)
    ones = (1 << mbits) - 1
    if t == "fp8":  # E4M3FN: no infinity, all ones is the NaN
        ends = [top | (ones - 1), top | ones]
    else:           # largest finite, infinity, quiet NaNs, signalling NaNs with low / high payload
        ends = [top - 1, top, top | 1 << (mbits - 1), top | ones, top | 5 | 1 << (mbits - 1),
                top | 1, top | ones >> 1]
    mag = [0, 1, ones, 1 << mbits, bias << mbits, bias << mbits | 1, (bias - 1) << mbits,
           (bias + 1) << mbits | 1 << (mbits - 1)] + ends
    return np.array([c | s for c in mag for s in (0, sign)], np.int64)


def special(t):
    """The edge values of t: zeros, ones, range ends and their neighbours; for a float of either
    sign also the subnormal and normal limits, infinities and quiet / signalling NaNs."""
    return _emit(_special_codes(t), t)


def finite(t):
    """The values of special(t) that are neither infinite nor NaN."""
    s = special(t)
    return s if _is_int(t) else s[np.isfinite(decode_float(s.view(FLOAT_STORE[t]), t))]


def f32_limits():
    """fp32 values where a conversion rounds, overflows or underflows: small half integers, the
    range ends of every integer type and of bf16 / f16 / fp8, each with its two neighbours, of
    either sign."""
    v = [0.5, 1.5, 2.5, 3.5] + [2.0**b + d for b in (7, 8, 15, 16) for d in (-1, -0.5, 0, 0.5)]
    v += [2.0**b for b in (24, 31, 32, 63, 64)]
    for t in ("bf16", "f16", "fp8"):
        ebits, mbits, bias = FMT[t][:3]
        top, half = (448.0, 16.0) if t == "fp8" else (2.0**bias * (2 - 2.0**-mbits),
                                                      2.0 ** (bias - mbits - 1))
        tiny = 2.0 ** (1 - bias)
        v += [top, top + half, tiny, tiny * 2.0**-mbits,
              tiny * 2.0 ** -(mbits + 1), tiny * (1 - 2.0 ** -(mbits + 1))]
    with np.errstate(over="ignore"):
        v = np.array(v).astype(F32)
        v = np.concatenate([v, np.nextafter(v, F32(np.inf)), np.nextafter(v, F32(0))])
    v = np.unique(v[np.isfinite(v)])
    return np.concatenate([v, -v])


def _neighbours(c, t):
    """The codes c, their opposites, one step up and one step down."""
    if _is_int(t):
        lo, hi = c.min(), c.max()
        opposite = np.where(c == lo, hi, -c) if t[0] == "i" else hi - c
        return [c, opposite, np.where(c == hi, c, c + 1), np.where(c == lo, c, c - 1)]
    sign = 1 << sum(FMT[t][:2])
    mag = c & (sign - 1)
    return [c, c ^ sign, np.where(mag == sign - 1, c, c + 1), np.where(mag == 0, c ^ sign, c - 1)]


@lru_cache(None)
def _scatter(n):
    """A fixed permutation of range(n) that jumps around."""
    step = next(s for s in range(int(n * 0.618) | 1, 2 * n + 2, 2) if np.gcd(s, n) == 1)
    return np.arange(n) * step % n


def _f32_boundaries():
    """Every sign and exponent with significands at the rounding boundaries of the 16-bit and
    8-bit floats (exact, tie, next to the tie, about to carry)."""
    m = np.array([0, 1, 0x7FFFFF, 0x8000, 0x7FFF, 0x8001, 0x18000, 0x1000, 0xFFF, 0x1001, 0x3000,
                  0x80000, 0x7FFFF, 0x80001, 0x180000, 0x7F8000, 0x7FF000, 0x780000], np.int64)
    return (np.arange(512, dtype=np.int64)[:, None] << 23 | m).reshape(-1)


@lru_cache(None)
def _filler(t):
    if _is_int(t) and int(t[1:]) > 16:
        rng = np.random.default_rng(7)
        w = int(t[1:])
        mag = rng.integers(0, 1 << 62, 1 << 14) >> rng.integers(62 - w + 1, 62, 1 << 14)
        return np.where(rng.random(mag.size) < 0.5, mag, -mag) if t[0] == "i" else mag
    if _is_int(t):
        lo, hi = INT_RANGE[t]
        return np.arange(lo, hi + 1)
    return _f32_boundaries() if t == "f32" else np.arange(1 << (sum(FMT[t][:2]) + 1))


def edge(t, shape, k=0):
    """Elementwise operand k (see the module text). A shape of at least pair_count(t) elements
    holds every pair; a shorter one a scattered part of them, all of special(t) first."""
    n = int(np.prod(shape))
    s = _special_codes(t)
    m = len(s)
    i = np.arange(m * m)
    # operand 0 repeats the table, operand 1 shifts it by one more each time (and by 7 at first, so
    # that short operands do not start equal)
    cross = s[(i + k * (i // m + 7)) % m]
    near = _neighbours(s, t)
    near = np.concatenate(near if k == 1 else [s] * 4)
    if t == "f32":
        near = np.concatenate([near, f32_limits().view(np.uint32).astype(np.int64)])
    fill = _filler(t)
    fill = np.roll(fill[_scatter(fill.size)], 7919 * k)
    seq = np.concatenate([cross, near, fill])
    if n > seq.size:
        seq = np.concatenate([seq, np.resize(np.roll(fill, 104729 * (k + 1)), n - seq.size)])
    return _emit(seq[:n], t).reshape(shape)


def pair_count(t):
    """Elements edge() needs to hold every pair of special values."""
    return len(_special_codes(t)) ** 2


def _limits(t):
    """(largest finite value, smallest normal, precision bits) of a type or block format."""
    if t in BLOCK:
        return (2.0**120, 2.0**-100, 7) if t == "bfp16" else (2.0**120, 2.0**-100, 4)
    ebits, mbits, bias = FMT[t][:3]
    top = 448.0 if t == "fp8" else float(decode_float(((1 << ebits) - 1 << mbits) - 1, t))
    return top, 2.0 ** (1 - bias), mbits


def _float_line(cls, n, t, rng):
    """n fp32 values of a class, before the rounding to t."""
    top, tiny, p = _limits(t)
    i = np.arange(n)
    alt = np.where(i % 2, -1.0, 1.0)
    x = rng.standard_normal(n)
    if cls == "ties":        # sums of odd multiples of half a unit
        return (rng.integers(-8, 9, n) * 2 + 1) * 2.0**-p
    if cls == "cancel":      # large terms that cancel, small ones that remain
        big = min(2.0**12, top / 8)
        return np.where(i % 4 < 2, alt * big, x)
    if cls == "absorb":      # one large term, the others below its last place
        return np.where(i == n // 2, min(2.0**(p + 3), top / 2), 2.0 ** -(i % 4) * 0.75)
    if cls == "max":
        return alt * top
    if cls == "overflow":
        return np.full(n, top)
    if cls == "small":
        return x * tiny * 4
    if cls == "subnormal":
        return alt * tiny * ((i % ((1 << p) - 1)) + 1) * 2.0**-p
    if cls == "zero":
        return np.where(i % 3 == 0, -0.0, 0.0)
    if cls == "offset":      # a large mean with a spread of a few units in the last place
        return min(2.0**7, top / 4) * (1 + rng.integers(-2, 3, n) * 2.0**-p)
    if cls == "ramp":
        return (i - n / 2) / max(n / 8, 1)
    if cls == "one_nan":
        return np.where(i == n // 3, np.nan, x)
    if cls == "one_inf":
        return np.where(i == n // 3, np.inf, x)
    if cls == "inf_minus_inf":
        return np.where(i == 0, np.inf, np.where(i == n - 1, -np.inf, x))
    if cls == "nan":
        return np.copysign(np.full(n, np.nan), alt)
    return x                 # normal; "mixed" is filled by the caller


def _int_line(cls, n, t, rng):
    lo, hi = (INT_RANGE[t] if t in INT_RANGE else
              (0 if t[0] == "u" else -(1 << 63), (1 << 63) - 1))
    lo, hi = int(lo), int(hi)
    i, mid = np.arange(n), (lo + hi + 1) // 2
    if cls in ("max", "overflow", "nan"):
        return np.full(n, hi, np.int64) if cls != "nan" else np.full(n, lo, np.int64)
    if cls in ("cancel", "inf_minus_inf"):
        return np.where(i % 2, lo, hi)
    if cls in ("absorb", "one_inf"):
        return np.where(i == n // 2, hi, mid)
    if cls == "one_nan":
        return np.where(i == n // 2, lo, mid)
    if cls == "zero":
        return np.zeros(n, np.int64)
    if cls in ("small", "subnormal", "ties"):
        return np.clip(mid + rng.integers(-2, 3, n), lo, hi)
    if cls == "offset":
        return np.clip(hi - 8 + rng.integers(-3, 4, n), lo, hi)
    if cls == "ramp":
        return lo + (i * ((hi - lo) // max(n - 1, 1)))
    return rng.integers(lo, hi, n, endpoint=True)


def line_class(r, k=0, start=0):
    """The class of line r of operand k: the operands agree in the first 16 lines, then operand k
    moves on by k classes every 16 lines, so that all pairs of classes meet in 256 lines."""
    n = len(CLASSES)
    return CLASSES[(r + k * (r // n) + start) % n]


def _lines(t, shape, axis, k, start, group, values):
    axes = [a % len(shape) for a in (axis if isinstance(axis, tuple) else (axis,))]
    order = [a for a in range(len(shape)) if a not in axes] + axes
    n = int(np.prod([shape[a] for a in axes]))
    rng = np.random.default_rng(100 + k)
    out = np.empty((int(np.prod(shape)) // n, n), np.int64 if _is_int(t) else F32)
    classes = [line_class(r // group, k, start) for r in range(len(out))]
    make = _int_line if _is_int(t) else _float_line
    with np.errstate(over="ignore", invalid="ignore"):
        for r, cls in enumerate(classes):
            out[r] = make(cls, n, t, rng)
    if not _is_int(t) and not values:
        out = _codes(out, t)
    table = special("f32") if values else _special_codes(t)
    m = (np.array(classes) == "mixed")[:, None] & (rng.random(out.shape) < 0.1)
    out[m] = table[rng.integers(0, len(table), int(m.sum()))]
    out = out.reshape([shape[a] for a in order]).transpose(np.argsort(order))
    return np.ascontiguousarray(out)


def lines(t, shape, axis=-1, k=0, start=0, group=1):
    """Inputs of a reduction along `axis` (an int, or a tuple of dimensions reduced together): line
    r (in the order of the other dimensions) holds the class line_class(r // group, k, start).
    With fewer than 16 lines, call it again with another start. group: neighbouring lines of one
    class, where a kernel decodes or converts them together (fp8 rows of 8, blocks), since a NaN or
    a large value there reaches its neighbours."""
    return _emit(_lines(t, shape, axis, k, start, group, False), t)


def all_lines(t, shape, axis=-1, k=0):
    """The arrays lines() needs to show every class: one with 16 lines or more, else several."""
    axes = {a % len(shape) for a in (axis if isinstance(axis, tuple) else (axis,))}
    count = int(np.prod([n for a, n in enumerate(shape) if a not in axes]))
    return [lines(t, shape, axis, k, start) for start in range(0, len(CLASSES), count)]


def mixed(t, shape, rate=0.05, k=0):
    """Ordinary values of t, a share `rate` of them replaced by special(t). About a third of these
    are infinite or NaN: keep rate well below 1 / (elements that reach one output), or every
    output is a NaN."""
    rng = np.random.default_rng(200 + k)
    n = int(np.prod(shape))
    x = _int_line("normal", n, t, rng) if _is_int(t) else _codes(rng.standard_normal(n), t)
    s = _special_codes(t)
    m = rng.random(n) < rate
    x[m] = s[rng.integers(0, len(s), int(m.sum()))]
    return _emit(x, t).reshape(shape)


# ---- block formats ----

def blocks(t, n, k=0):
    """n packed blocks with edge exponents and mantissas; not every one is what an encoder makes.
    A kernel aligns the blocks of a group of 64 values, so the groups differ in kind: wide exponent
    steps, both ends of the range, all alike with edge mantissas, random, one NaN block (255)."""
    rng = np.random.default_rng(300 + k)
    j = np.arange(n)
    per = 64 // BLOCK[t][0]
    group, b = j // per + k, j % per
    kind = group % 5
    wide = np.array([127, 101, 153, 127, 110, 144, 0, 67])[(b + group) % 8]
    ends = np.array([1, 2, 126, 127, 128, 1, 0, 3])[(b + group) % 8] + 126 * (group // 5 % 2)
    e = np.select([kind == 0, kind == 1, kind == 2, kind == 3],
                  [wide, np.minimum(ends, 254), 120 + group % 16, rng.integers(0, 255, n)],
                  np.where(b == group % per, 255, 127))
    if t == "bfp16":
        m = np.array([0, 127, -128, -127, 1, -1, 64, -64], np.int64)
        v = np.where(rng.random((n, 8)) < 0.5, m[rng.integers(0, 8, (n, 8))],
                     rng.integers(-128, 128, (n, 8)))
        v[j % 11 == 7] = 0
        return np.concatenate([e[:, None], v & 255], axis=1).astype(np.uint8).reshape(-1)
    if t == "mxfp4":
        c = rng.integers(0, 16, (n, 32))
        c[j % 11 == 7] &= 8
        c[j % 11 == 9] |= 7
        return pack_mxfp4(c.astype(np.uint8), e.astype(np.uint8))
    b = rng.integers(0, 256, (n, 12))
    b[:, 0] = e
    b[j % 11 == 7, 2:] = 0
    b[j % 11 == 9, 2:] = 255
    return b.astype(np.uint8).reshape(-1)


def block_lines(t, shape, axis=-1, k=0, start=0, group=1, rnd=Rnd.kHalfEven):
    """lines() as fp32 values encoded to blocks along the last dimension (a multiple of the block
    length). When another dimension is reduced, give group = the block length. An infinity becomes
    the largest value in bfp16 and mxfp4, a NaN block in mx6."""
    v = _lines(t, shape, axis, k, start, group, True)
    return BLOCK[t][1](np.ascontiguousarray(v).reshape(-1), rnd)


# ---- coefficients ----

def coefs(n, k=0, t="f32"):
    """The per-channel operand k: ordinary values, every other run of 16 << k channels edge values;
    64 channels hold operands 0 and 1 special alone, together and neither."""
    v = (np.random.default_rng(400 + k).standard_normal(n) * 4).astype(F32)
    v = v if t == "f32" else _emit(_codes(v, t), t)
    m = (np.arange(n) >> (4 + k)) % 2 == 1
    v[m] = np.resize(special(t), int(m.sum()))
    return v


def one_special(base, at=None):
    """The coefficients `base`, then base with one entry (of the positions `at`, default all) at a
    time replaced by each of COEFS, an int entry by each edge value of i32."""
    base = list(base)
    out = [base]
    for i in range(len(base)) if at is None else at:
        for v in special("i32").tolist() if isinstance(base[i], int) else COEFS:
            out.append([*base[:i], v, *base[i + 1:]])
    return out

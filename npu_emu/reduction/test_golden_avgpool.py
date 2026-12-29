# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""reduction/avgpool.h entry points against golden_avgpool.py, bit for bit."""

from functools import reduce

import numpy as np
import pytest

import edge as ed
import golden_avgpool as ga
from golden_float_cvt import (bf16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8, float_to_int,
                              fp8_to_f32)
from golden_mac import add_q
from npu import I64, NPU_BF16, NPU_I8, NPU_I16, NPU_U8, OUT
from npu import f32 as f
from reduction_testing import check_bad_args, coef_cases
from testing import F16T, INT, call_n, same

RNG = np.random.default_rng(2041)
F32 = np.float32

# (H, W, C, kh, kw, sh, sw)
WINDOWS = [(9, 11, 64, 3, 3, 1, 2), (8, 8, 32, 2, 2, 2, 2), (15, 15, 16, 13, 13, 1, 1),
           (7, 9, 24, 3, 1, 2, 1), (6, 6, 16, 1, 2, 1, 1), (10, 12, 20, 5, 4, 3, 2)]
# (H, W, C, sv_h, sv_w)
GLOBALS = [(8, 12, 64, 4, 3), (5, 5, 32, 5, 1), (16, 16, 24, 8, 8), (6, 4, 16, 1, 4)]


def s3(H, W, C):
    return I64(H), I64(W), I64(C)


CODE = {**F16T, **{k: v[0] for k, v in INT.items()}}
NO_TYPE = ("avgpool_bf16_c32", "globalavgpool_bf16_c32", "avgpool_fp8", "globalavgpool_fp8")


def check(entry, x, t, *args):
    """npu_<entry> on x [H][W][C] of type t against the model of that name; args: the arguments
    after the sizes. Returns the output."""
    types = () if entry in NO_TYPE else (t,)
    want = getattr(ga, entry)(x, *types, *args)
    got = call_n(f"npu_{entry}", x, *(CODE[k] for k in types), OUT, *s3(*x.shape), *args,
                 n=want.size, dt=x.dtype)
    same(got, want, f"{entry} {t} {x.shape} {args}")
    return got


def pixels(t, shape):
    """Inputs [H][W][C] whose channels hold one edge class each along H x W (for fp8 a second time
    in another order, since a NaN spreads over its group of 8 channels), then ordinary values with
    sparse special ones."""
    H, W, C = shape
    for start in (0, 3) if t == "fp8" else (0,):
        yield ed.lines(t, (H * W, C), 0, 0, start).reshape(shape)
    yield ed.mixed(t, shape, 0.01)


# the clamp of the activation: none, ordinary, an infinite or NaN bound, bounds in reverse, -0
ACTS = [(0, 0.0, 0.0), (1, f(-3.5), f(40.25)), (2, 0.0, f(6.5)), (1, float("nan"), 1.0),
        (1, 0.0, float("nan")), (2, float("inf"), float("-inf")),
        (2, float("-inf"), float("inf")), (1, 1.0, -1.0), (1, -0.0, 0.0)]


def fbits(t, x):
    """The bits of x in the 16-bit float type t."""
    return int((f32_to_f16 if t == "f16" else f32_to_bf16)(F32(x)))


def fsum(seq):
    """Sequential fp32 sum from +0."""
    return reduce(add_q, seq, F32(0))


@pytest.mark.parametrize("entry,t", [("avgpool_bf16", "bf16"), ("avgpool_bf16", "f16"),
                                     ("avgpool_bf16_c32", "bf16")])
@pytest.mark.parametrize("w", WINDOWS)
def test_avgpool_bf16(entry, t, w):
    factors = [fbits(t, 1.0 / (w[3] * w[4])), fbits(t, RNG.uniform(0.01, 3.0))]
    for i, x in enumerate(pixels(t, w[:3])):
        for factor in factors + (ed.special(t).tolist() if i == 0 and w == WINDOWS[0] else []):
            check(entry, x, t, *w[3:], factor)


def test_avgpool_bf16_order_matters():
    """Cancelling taps: the two-chain order differs from one fp32 chain."""
    H, W, C, kh, kw = 3, 3, 8, 3, 3
    v = np.zeros((H, W, C), F32)
    v[0, 0], v[0, 1], v[0, 2] = 2.0 ** 24, 1.0, -(2.0 ** 24)   # chain 0 / 1 / 0
    v[1, 0] = 2.0 ** -4
    x = f32_to_bf16(v)
    got = check("avgpool_bf16", x, "bf16", kh, kw, 1, 1, 0x3F80)
    one_chain = f32_to_bf16(fsum(ga._taps(bf16_to_f32(x), kh, kw, 1, 1)))
    assert not np.array_equal(got, one_chain.reshape(-1))


def tiny_values(t, shape):
    """Smallest 16-bit float values (bf16: around the fp32 normal limit), both signs."""
    n = int(np.prod(shape))
    bits = RNG.integers(0, 0x0800 if t == "f16" else 0x0200, n).astype(np.uint16)
    bits |= RNG.choice(np.array([0, 0x8000], np.uint16), n)
    return bits.reshape(shape)


def test_avgpool_bf16_subnormal_example():
    """Taps 0x8139, 0x80c5 with factor 0.5 give 0x80b9 (0x80c5 * 0.5 becomes -0)."""
    x = np.ascontiguousarray(np.stack([np.full(8, 0x8139), np.full(8, 0x80C5)])
                             .astype(np.uint16).reshape(1, 2, 8))
    for entry in ("avgpool_bf16", "avgpool_bf16_c32"):
        got = check(entry, x, "bf16", 1, 2, 1, 2, 0x3F00)
        assert (got == 0x80B9).all(), got


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_avgpool_bf16_subnormal(t):
    """Subnormal inputs, products, chain steps and chain sums (signed zeros)."""
    x = tiny_values(t, (6, 8, 64))
    for kh, kw, factor in ((1, 2, 0.5), (2, 2, 0.25), (3, 3, 1.0 / 9), (2, 3, 2.0 ** -20)):
        got = check("avgpool_bf16", x, t, kh, kw, 1, 1, fbits(t, factor))
        if t == "bf16":
            check("avgpool_bf16_c32", x, t, kh, kw, 1, 1, fbits(t, factor))
    assert (got == 0x8000).any() or t == "f16"


GLOBAL16 = [("globalavgpool_bf16", "bf16"), ("globalavgpool_bf16", "f16"),
            ("globalavgpool_bf16_c32", "bf16")]


@pytest.mark.parametrize("entry,t", GLOBAL16)
def test_globalavgpool_bf16_subnormal(entry, t):
    """Subnormal running sums and final products (-> signed zero)."""
    x = tiny_values(t, (4, 6, 64))
    for factor in (f(1.0 / 24), 0.5, f(2.0 ** -20)):
        check(entry, x, t, 2, 3, factor)


@pytest.mark.parametrize("entry,t", GLOBAL16)
@pytest.mark.parametrize("gl", GLOBALS)
def test_globalavgpool_bf16(entry, t, gl):
    factors = [f(1.0 / (gl[0] * gl[1])), f(RNG.uniform(0.001, 2.0))]
    if gl == GLOBALS[1]:
        factors += map(f, ed.COEFS)
    for x in pixels(t, gl[:3]):
        for factor in factors:
            check(entry, x, t, *gl[3:], factor)


def tile_sensitive(H, W, C, sv_w):
    """Input whose block-order sum loses a 1 that the row-major sum keeps."""
    v = np.zeros((H, W, C), F32)
    v[0, 0], v[1, 0], v[0, sv_w] = 2.0 ** 24, 1.0, -(2.0 ** 24)
    return v


def test_globalavgpool_tiling_matters():
    H, W, C, sv_h, sv_w = 4, 4, 8, 2, 2
    x = f32_to_bf16(tile_sensitive(H, W, C, sv_w))
    res = [check("globalavgpool_bf16", x, "bf16", a, b, 1.0) for a, b in ((sv_h, sv_w), (H, W))]
    assert (bf16_to_f32(res[0]) == 0).all() and (bf16_to_f32(res[1]) == 1).all()


def fp8_coeffs(C, channelwise):
    if channelwise:
        c2 = (RNG.uniform(0.002, 0.3, C) * RNG.choice([-1, 1], C)).astype(F32)
        c0 = RNG.uniform(-20, 20, C).astype(F32)
        c0[: C // 4] = 0
        return c0, c2
    return np.full(C, f(-1.75), F32), np.full(C, f(1.0 / 9 * 0.37), F32)


@pytest.mark.parametrize("channelwise", [False, True])
@pytest.mark.parametrize("w", WINDOWS)
def test_avgpool_fp8(w, channelwise):
    kh = w[3]
    c0, c2 = fp8_coeffs(w[2], channelwise)
    acts = ((0, 0.0, 0.0), (1, -1.5, f(3.4028235e38)), (1, 0.0, f(6 / 0.07)))
    for i, x in enumerate(pixels("fp8", w[:3])):
        for kh_sv in sorted({1, kh}):
            for act, lo, hi in acts if i == 0 else acts[:1]:
                check("avgpool_fp8", x, "fp8", *w[3:], kh_sv, c0, c2, act, lo, hi)


def test_avgpool_fp8_coeffs():
    """Special coefficients of every channel class, and special bounds of the activation."""
    H, W, C = 6, 6, 32
    x = ed.mixed("fp8", (H, W, C), 0)
    pairs = [(ed.edge("f32", C, 0), ed.edge("f32", C, 1)), fp8_coeffs(C, True)]
    for c in ed.COEFS:
        pairs += [(np.full(C, c, F32), pairs[1][1]), (pairs[1][0], np.full(C, c, F32))]
    for c0, c2 in pairs:
        for y in (x, *list(pixels("fp8", x.shape))[:2]):
            check("avgpool_fp8", y, "fp8", 3, 3, 1, 2, 3, c0, c2, 0, 0.0, 0.0)
    for c0, c2 in pairs[:2]:
        for act in ACTS:
            check("avgpool_fp8", x, "fp8", 3, 3, 1, 2, 3, c0, c2, *act)


def test_avgpool_fp8_psum_matters():
    """Two passes of 80 rows keep 2 * 2^-9 that a single row-by-row sum loses."""
    H, W, C, kh, kw = 160, 1, 8, 160, 1
    v = np.zeros((H, W, C), F32)
    v[:80], v[80], v[81] = 448.0, 2.0 ** -9, 2.0 ** -9
    x = f32_to_fp8(v)
    c0, c2 = np.full(C, -35840.0, F32), np.ones(C, F32)
    res = [check("avgpool_fp8", x, "fp8", kh, kw, 1, 1, kh_sv, c0, c2, 0, 0.0, 0.0)
           for kh_sv in (kh, 80)]
    assert (res[0] == 0).all() and (fp8_to_f32(res[1]) == 2.0 ** -8).all()


def mmac_tie_column(n_big):
    """2^-8, n_big x 448, 2^-9: the last tap is half an ulp of an odd running sum, which
    the MMAC accumulation drops and an fp32 add rounds up."""
    v = np.zeros(n_big + 2, F32)
    v[0], v[1:n_big + 1], v[-1] = 2.0 ** -8, 448.0, 2.0 ** -9
    return v


def test_fp8_mmac_sum():
    H, C, n = 82, 8, 80
    x = f32_to_fp8(np.repeat(mmac_tie_column(n)[:, None, None], C, axis=2))
    c0, c2 = np.full(C, -448.0 * n, F32), np.ones(C, F32)
    got = check("avgpool_fp8", x, "fp8", H, 1, 1, 1, H, c0, c2, 0, 0.0, 0.0)
    assert (fp8_to_f32(got) == 2.0 ** -8).all()
    got = check("globalavgpool_fp8", x, "fp8", 41, 1, f(-448.0 * n), 1.0)
    assert (fp8_to_f32(got) == 2.0 ** -8).all()


def test_avgpool_fp8_specials():
    """NaN groups of 8 channels, overflow to NaN, half-to-even ties, -0."""
    H, W, C = 2, 2, 16
    x = np.full((H, W, C), 0x38, np.uint8)       # 1.0
    x[0, 0, 3] = 0x7F                            # NaN: channels 0..7 of out[0][0]
    x[1, 1, 12] = 0xFF
    c2 = np.array([1.0, 500.0, 1.0625, 2.0 ** -12] * 4, F32)  # 500 -> NaN, 1.0625 a tie
    c0 = np.array([0.0, 0.0, 0.0, -(2.0 ** -10) - 2.0 ** -12] * 4, F32)
    for k in (1, 2):
        check("avgpool_fp8", x, "fp8", k, k, 1, 1, 1, c0, c2, 0, 0.0, 0.0)


@pytest.mark.parametrize("gl", GLOBALS)
def test_globalavgpool_fp8(gl):
    taps = gl[0] * gl[1]
    coefs = [(0.0, f(1.0 / taps)), (f(-7.5), f(5.0)), (f(3.25), f(0.37 / taps))]
    for x in pixels("fp8", gl[:3]):
        for c in coefs + (coef_cases(coefs[-1])[1:] if gl == GLOBALS[1] else []):
            check("globalavgpool_fp8", x, "fp8", *gl[3:], *c)


# (c0, c1, shift)
def qdq_coeffs(taps):
    return [(0.0, f(0.5), 0), (f(0.5), f(0.5 / taps), 1), (f(-3.7), f(1.0 / taps), -2),
            (f(12.25), f(0.0123 / taps * 300), 2), (f(100.0), f(-0.37 / taps), 0),
            (f(-17.0), f(37.0 / taps), -1), (0.0, 1.0, 64), (0.5, f(1e30), 64),
            (f(3e38), f(3e38), -64)]


def types(bits):
    return ["i8", "u8"] if bits == 8 else ["i16", "u16"]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("w", WINDOWS)
def test_qdq_avgpool(bits, w):
    acts = ACTS if bits == 8 else ((),)
    for t in types(bits):
        x = next(pixels(t, w[:3]))
        coefs = qdq_coeffs(w[3] * w[4])
        for coeffs in coefs:
            for act in acts:
                check(f"qdq_avgpool_a{bits}", x, t, *w[3:], *coeffs, *act)
        for c in coef_cases(coefs[1][:2])[1:]:
            check(f"qdq_avgpool_a{bits}", x, t, *w[3:], *c, 0, *acts[0])


def test_qdq_avgpool_a16_u16_unsigned():
    """U16 inputs are summed as unsigned: 40000 stays 40000."""
    x = np.full((2, 2, 8), 40000, np.uint16)
    got = check("qdq_avgpool_a16", x, "u16", 2, 2, 1, 1, 0.0, 0.25, 0)
    assert (got == 40000).all()


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("gl", GLOBALS)
def test_qdq_globalavgpool(bits, gl):
    for t in types(bits):
        x = next(pixels(t, gl[:3]))
        coefs = qdq_coeffs(gl[0] * gl[1])
        for coeffs in coefs + [(*c, 0) for c in coef_cases(coefs[1][:2])[1:]]:
            check(f"qdq_globalavgpool_a{bits}", x, t, *coeffs)


def test_qdq_mac_single_rounding():
    """sum * c1 + c0 is rounded once (a two-rounding evaluation gives another result)."""
    x = np.full((1, 3, 8), 100, np.int8)
    c1, c0 = f(1 + 2.0 ** -23), f(-(300 + 2.0 ** -15) + 0.5)
    got = check("qdq_globalavgpool_a8", x, "i8", c0, c1, 0)
    two = float_to_int(F32(F32(300 * np.float64(c1)) + c0), "i8")
    assert two != got[0]


@pytest.mark.parametrize("w", [w for w in WINDOWS if w[5] == w[6]])
def test_avgpool_xint8(w):
    for t in ("i8", "u8"):
        x = next(pixels(t, w[:3]))
        weight = int(round(2 ** 15 / (w[3] * w[4])))
        for wt, shift in ((weight, 15), (weight, 14), (weight, 16), (1 << 14, 15), (3, 0),
                          (65535, 20), (1, -4), (weight, -1), (65535, 23), (0, 0), (65535, 0),
                          (65535, -4), (1, 23)):
            check("avgpool_xint8", x, t, *w[3:], wt, shift)
            for act in (0, 1):
                check("avgpool_xint8_fused", x, t, *w[3:], wt, shift, act)


def test_bad_args():
    x16, x8 = np.zeros((4, 4, 64), np.uint16), np.zeros((4, 4, 64), np.uint8)
    c, size, win, tile = np.zeros(64, F32), (4, 4, 64), (2, 2, 1, 1), (2, 2)
    valid = {
        "npu_avgpool_bf16": (x16, NPU_BF16, x16, *size, *win, 0x3E80),
        "npu_avgpool_bf16_c32": (x16, x16, *size, *win, 0x3E80),
        "npu_globalavgpool_bf16": (x16, NPU_BF16, x16, *size, *tile, 0.1),
        "npu_globalavgpool_bf16_c32": (x16, x16, *size, *tile, 0.1),
        "npu_avgpool_fp8": (x8, x8, *size, *win, 2, c, c, 0, 0.0, 0.0),
        "npu_globalavgpool_fp8": (x8, x8, *size, *tile, 0.0, 0.1),
        "npu_qdq_avgpool_a8": (x8, NPU_I8, x8, *size, *win, 0.0, 1.0, 0, 0, 0.0, 0.0),
        "npu_qdq_avgpool_a16": (x16, NPU_I16, x16, *size, *win, 0.0, 1.0, 0),
        "npu_qdq_globalavgpool_a8": (x8, NPU_I8, x8, *size, 0.0, 1.0, 0),
        "npu_qdq_globalavgpool_a16": (x16, NPU_I16, x16, *size, 0.0, 1.0, 0),
        "npu_avgpool_xint8": (x8, NPU_I8, x8, *size, *win, 8192, 15),
        "npu_avgpool_xint8_fused": (x8, NPU_I8, x8, *size, *win, 8192, 15, 0),
    }
    # a window outside the image; blocks that do not divide it; a global pooling needs a pixel;
    # more elements than int64 counts
    window = [dict(kh=5), dict(kw=5), dict(H=2**32, W=2**32)]
    pixel = [dict(H=0), dict(W=0), dict(H=2**32, W=2**32)]
    blocks = pixel + [dict(sv_h=3), dict(sv_w=3)]
    shift = [dict(shift_res=65), dict(shift_res=-65)]
    xint8 = window + [dict(shift_res=-5), dict(shift_res=24), dict(sw=2), dict(in_type=NPU_I16)]
    rules = {
        "npu_avgpool_bf16": window + [dict(kh=1, kw=1), dict(in_type=NPU_I8)],
        "npu_avgpool_bf16_c32": window, "npu_globalavgpool_bf16": blocks,
        "npu_globalavgpool_bf16_c32": blocks, "npu_globalavgpool_fp8": blocks,
        "npu_avgpool_fp8": window + [dict(kh_sv=3), dict(activation=3)],
        "npu_qdq_avgpool_a8": window + shift + [dict(in_type=NPU_I16), dict(activation=3)],
        "npu_qdq_avgpool_a16": window + shift + [dict(in_type=NPU_U8)],
        "npu_qdq_globalavgpool_a8": pixel + shift + [dict(in_type=NPU_I16)],
        "npu_qdq_globalavgpool_a16": pixel + shift + [dict(in_type=NPU_U8)],
        "npu_avgpool_xint8": xint8, "npu_avgpool_xint8_fused": xint8 + [dict(activation=2)],
    }
    empty = {n: [dict(C=0)] + ([] if "global" in n else [dict(H=0), dict(W=0)]) for n in valid}
    check_bad_args("avgpool.h", valid, rules, empty)

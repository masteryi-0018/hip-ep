# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Floating-point arithmetic entry points against the numpy reference, bit for bit."""

import numpy as np
import pytest

import golden_arith_float as ga
import npu
import testing
from arith_testing import BC3D, check
from edge import COEFS, block_lines, blocks, edge, lines
from golden_block_fp import decode_bfp16, encode_bfp16
from golden_float_cvt import bf16_to_f32, fp8_to_f32, store_float
from golden_int_round import Rnd
from npu import I64, NPU_BF16, NPU_BFP16, NPU_F16, NPU_FP8, NPU_I8, NPU_I16, NPU_U16
from testing import ALL8, ALL16, HALF, shp

RNG = np.random.default_rng(2028)
BCASTS = (0, 1, 2, 4, 3, 5, 6, 7)
F32 = np.float32
COEFFS = (float(F32(0.1 / 0.6)), float(F32(0.6)), float(F32(-0.3 / 0.7)), 1.0, 0.5)
TY = ("bf16", "bfp16")  # the types of a mul_add operand


def size(s):
    return int(np.prod(s))


def halves(t, s):
    """Ordinary bf16 / f16 codes of shape s."""
    return testing.half_values(RNG, t, size(s))


def fp8s(s, nan_rate=0.01):
    return testing.fp8_values(RNG, size(s), nan_rate)


def bfp_values(n_vals, zero_rate=0.0):
    v = (RNG.standard_normal(n_vals) * np.exp2(RNG.integers(-8, 8, n_vals // 8).repeat(8))
         ).astype(F32)
    v = np.where(RNG.random(n_vals) < 0.2, (RNG.integers(-8, 9, n_vals) * F32(0.25)), v)
    v = np.where(RNG.random(n_vals) < zero_rate, F32(0.0), v).astype(F32)
    return encode_bfp16(v, Rnd.kHalfEven)


SHAPES = ((3, 5, 24), (2, 3, 64), (1, 1, 40))
# every pair of 16-bit edge values; the channel count moves the values through the rows of 8
EDGE = (5, 7, 67)
EDGE_BCASTS = (0, 1, 2, 4)


def shapes(H, W, C, *bcs):
    """The shapes of x1 (H x W x C) and of operands broadcast along bcs."""
    return ((H, W, C),) + tuple(ga._bshape(bc, H, W, C) for bc in bcs)


def bfp_ops():
    """(entry, extra arguments) of the bfp16 binary entries."""
    return [(f"{BC3D}{op}_bfp16", extra) for op, extra in
            (("add", ()), ("sub", (0,)), ("sub", (1,)), ("mul", ()), ("div", (0,)), ("div", (1,)))]


@pytest.mark.parametrize("t", list(HALF))
@pytest.mark.parametrize("bc", BCASTS)
def test_half(t, bc):
    for dims in SHAPES:
        s1, s2 = shapes(*dims, bc)
        x1, x2, x3 = halves(t, s1), halves(t, s2), halves(t, s2)
        for act in ((0, 0.0, 0.0), (1, 0.0, 0.0), (2, 0.0, 6.0), (2, -1.5, 6.0),
                    (3, 0.1015625, 0.0), (3, 0.3, 0.0)):
            for sub, neg in ((0, 0), (0, 1), (1, 0)):
                check(f"{BC3D}add_bf16", x1, t, x2, s1, s2, sub, neg, *act)
            check(f"{BC3D}mul_bf16", x1, t, x2, s1, s2, *act)
            check(f"{BC3D}mac_fused_bf16", x1, t, x2, x3, s1, s2, *act)
        for swap in (0, 1):
            check(f"{BC3D}div_bf16", x1, t, x2, s1, s2, swap)


# (activation, coefficient 0, coefficient 1) with one special coefficient at a time
SPECIAL_ACTS = [(0, 0.0, 0.0), *((act, c, 6.0) for act in (1, 2, 3) for c in COEFS),
                *((2, -1.5, c) for c in COEFS), (2, 6.0, -6.0), (2, -np.inf, np.inf)]


@pytest.mark.parametrize("t", list(HALF))
@pytest.mark.parametrize("bc", EDGE_BCASTS)
def test_half_edge(t, bc):
    s1, s2 = shapes(*EDGE, bc)
    x1, x2, x3 = (edge(t, s, k) for k, s in enumerate((s1, s2, s2)))
    for act in SPECIAL_ACTS if bc == 0 else SPECIAL_ACTS[bc::9]:
        for sub, neg in ((0, 0), (1, 0), (0, 1), (1, 1)):
            check(f"{BC3D}add_bf16", x1, t, x2, s1, s2, sub, neg, *act)
        check(f"{BC3D}mul_bf16", x1, t, x2, s1, s2, *act)
        check(f"{BC3D}mac_fused_bf16", x1, t, x2, x3, s1, s2, *act)
    for swap in (0, 1):
        check(f"{BC3D}div_bf16", x1, t, x2, s1, s2, swap)


@pytest.mark.parametrize("t", list(HALF))
def test_div_half_all_divisors(t):
    """Every 16-bit divisor."""
    for num in (1.0, 3.0, -0.0):
        x1 = np.full(65536, store_float(F32(num), t), np.uint16)
        check(f"{BC3D}div_bf16", x1, t, ALL16, *shapes(1, 256, 256, 0), 0)


def test_inv_bf16_table():
    """Reciprocal special classes: zero, subnormal, overflow, NaN."""
    y = bf16_to_f32(ALL16)
    r = ga._inv16(y, "bf16").view(np.uint32) >> 16
    for b, want in ((0x0000, 0x7F80), (0x8000, 0xFF80), (0x0001, 0x7F80), (0x8001, 0xFF80),
                    (0x7F80, 0x0000), (0xFF80, 0x8000), (0x7F7F, 0x0000), (0x7F00, 0x0000),
                    (0x7E80, 0x0080), (0x7E00, 0x0100), (0x7F81, 0x7FC1), (0xFFC0, 0xFFC0),
                    (0x3F80, 0x3F80), (0x4040, 0x3EAB)):
        assert r[b] == want, hex(b)


@pytest.mark.parametrize("bc", BCASTS)
def test_bfp16_binary(bc):
    for dims in SHAPES:
        s1, s2 = shapes(*dims, bc)
        x1 = bfp_values(size(s1), zero_rate=0.05)
        x2 = bfp_values(s2[0] * s2[1] * (8 if bc & 1 else s2[2]))
        for name, extra in bfp_ops():
            check(name, x1, x2, s1, s2, *extra)


def edge_bfp16(s, k, group):
    """bfp16 operand k of shape s: edge blocks, or one class of values per 64-element group."""
    n = size(s)
    return block_lines("bfp16", (n // 64, 64), k=k) if group else blocks("bfp16", n // 8, k)


@pytest.mark.parametrize("bc", EDGE_BCASTS)
def test_bfp16_binary_edge(bc):
    """256 groups: every pair of value classes."""
    s1, s2 = shapes(4, 8, 512, bc)
    s2 = (s2[0], s2[1], 8) if bc & 1 else s2  # one block per pixel
    for group in (0, 1):
        x1 = edge_bfp16(s1, 0, group)
        x2 = edge_bfp16((*s2[:2], max(s2[2], 64)), 1, group).reshape(-1, 9)
        x2 = x2[::8] if group and bc & 1 else x2[:size(s2) // 8]
        for name, extra in bfp_ops():
            check(name, x1, np.ascontiguousarray(x2).reshape(-1), s1,
                  (*s2[:2], 1) if bc & 1 else s2, *extra)


@pytest.mark.parametrize("bc2,bc3", [(0, 0), (2, 4), (6, 0)])
@pytest.mark.parametrize("act_type,activation", [(0, 0), (100, 100), (7, 0), (7, 7)])
def test_mul_add_bfp16_edge(bc2, bc3, act_type, activation):
    sh = shapes(2, 4, 384, bc2, bc3)
    # bf16 clip bounds: (-2, 1.5), (NaN, 1), (1, -inf), (-inf, inf)
    bounds = ((0xC000, 0x3FC0), (0x7FC0, 0x3F80), (0x3F80, 0xFF80), (0xFF80, 0x7F80))
    for lo, hi in bounds if activation == 100 else bounds[:1]:
        for group in (0, 1):
            x1 = edge_bfp16(sh[0], 0, group)
            for t2 in TY:
                for t3 in TY:
                    x2, x3 = (edge_bfp16(s, k, group) if t == "bfp16" else
                              lines("bf16", (size(s) // 64, 64), k=k) if group else
                              edge("bf16", s, k) for k, t, s in ((1, t2, sh[1]), (2, t3, sh[2])))
                    for to in TY:
                        check(f"{BC3D}mul_add_bfp16", x1, x2, t2, x3, t3, to, *sh, act_type,
                              activation, lo, hi)


@pytest.mark.parametrize("bc2,bc3", [(0, 0), (2, 0), (4, 6), (6, 2)])
@pytest.mark.parametrize("act_type,activation", [(0, 0), (100, 0), (100, 100), (7, 0), (7, 7)])
def test_mul_add_bfp16(bc2, bc3, act_type, activation):
    sh = shapes(3, 4, 64, bc2, bc3)
    x1 = bfp_values(size(sh[0]))
    lo, hi = 0xC000, 0x3FC0   # bf16 -2.0, 1.5
    for t2 in TY:
        for t3 in TY:
            x2, x3 = (bfp_values(size(s)) if t == "bfp16" else halves("bf16", s)
                      for t, s in ((t2, sh[1]), (t3, sh[2])))
            for to in TY:
                check(f"{BC3D}mul_add_bfp16", x1, x2, t2, x3, t3, to, *sh, act_type, activation,
                      lo, hi)


def wide_blocks(nblk, span, top):
    """Random bfp16 blocks with exponent top or 18 .. span below it (some all-zero)."""
    b = RNG.integers(0, 256, (nblk, 9)).astype(np.uint8)
    b[:, 0] = np.where(RNG.random(nblk) < 0.25, top, top - RNG.integers(18, span + 1, nblk))
    b[RNG.random(nblk) < 0.05] = 0
    return b.reshape(-1)


def exact_decode(blk, row=None):
    return decode_bfp16(blk)


def exact_bin(op, x1, x2, bc, H, W, C, sw):
    """Exactly decoded operands combined in fp32."""
    a = decode_bfp16(x1).reshape(H, W, C)
    s = ga._bshape(bc, H, W, C)
    b = decode_bfp16(x2).reshape(s[0], s[1], -1)[:, :, :1 if bc & 1 else None]
    b = np.broadcast_to(b, (H, W, C))
    if op == "add":
        v = ga.add_q(a, b)
    elif op == "sub":
        v = ga.add_q(b, -a) if sw else ga.add_q(a, -b)
    elif op == "mul":
        v = ga.mul_q(a, b)
    else:
        num, den = (b, a) if sw else (a, b)
        v = ga.mul_q(num, ga._inv16(den, "bf16"))
    return encode_bfp16(v.reshape(-1), Rnd.kHalfEven)


@pytest.mark.parametrize("span", [20, 30])
def test_bfp16_binary_wide_groups(span):
    """Exponents spread over more than 17 / 25 inside a 64-element group: the identity-multiply
    decode rounds the small blocks; add is one block MMAC onto x2."""
    changed = set()
    for bc in BCASTS:
        for H, W, C in ((2, 3, 128), (3, 4, 80), (1, 9, 64)):
            s1, s2 = shapes(H, W, C, bc)
            x1 = wide_blocks(H * W * C // 8, span, 140)
            x2 = wide_blocks(s2[0] * s2[1] * (1 if bc & 1 else s2[2] // 8), span, 134)
            for name, extra in bfp_ops():
                got = check(name, x1, x2, s1, s2, *extra)
                op, sw = name.split("_")[-2], *(extra or (0,))
                if (exact_bin(op, x1, x2, bc, H, W, C, sw) != got).any():
                    changed.add((op, sw, bc & 1))
            a, b = ga._bfp_values(x1, (H, W, C)), ga._bfp_operand(x2, bc, H, W, C)
            if (ga._bfp_bin("add", x1, x2, bc, H, W, C) !=
                    encode_bfp16(ga.add_q(a, b).reshape(-1), Rnd.kHalfEven)).any():
                changed.add(("mac", bc & 1))
    ops = [("add", 0), ("sub", 0), ("sub", 1), ("mul", 0), ("div", 0), ("div", 1)]
    assert changed == {(op, sw, c) for op, sw in ops for c in (0, 1)} | {("mac", 0), ("mac", 1)}


@pytest.mark.parametrize("span", [20, 30])
def test_mul_add_bfp16_wide_groups(span, monkeypatch):
    for bcs in ((0, 0), (2, 4)):
        sh = shapes(3, 4, 128, *bcs)
        x1 = wide_blocks(size(sh[0]) // 8, span, 140)
        for t2, t3 in (("bfp16", "bfp16"), ("bf16", "bfp16"), ("bfp16", "bf16")):
            x2, x3 = (wide_blocks(size(s) // 8, span, 134) if t == "bfp16" else
                      halves("bf16", s) for t, s in ((t2, sh[1]), (t3, sh[2])))
            for to in TY:
                args = (x1, x2, t2, x3, t3, to, *sh, 0, 0, 0, 0)
                got = check(f"{BC3D}mul_add_bfp16", *args)
                with monkeypatch.context() as m:
                    m.setattr(ga, "decode_bfp16_identity", exact_decode)
                    assert (ga.elementwise_broadcasting3d_mul_add_bfp16(*args) != got).any()


def test_sigtanh_all_bf16():
    """The tanh path on every bf16 value, NaNs and infinities included (through mul_add: x1 = 1,
    x2 = x, x3 = 0)."""
    x1 = encode_bfp16(np.ones(65536, F32), Rnd.kHalfEven)
    for to in ("bfp16", "bf16"):
        got = check(f"{BC3D}mul_add_bfp16", x1, ALL16, "bf16", np.zeros(65536, np.uint16), "bf16",
                    to, *shapes(1, 256, 256, 0, 0), 7, 7, 0, 0)
    # Finite inputs stay within 2^-7 of tanh.
    v = bf16_to_f32(got.view(np.uint16))
    x = bf16_to_f32(ALL16)
    ok = np.isfinite(x)
    assert np.max(np.abs(v[ok] - np.tanh(x[ok].astype(np.float64)))) < 2 ** -7


def table(c1, c2, act, alpha):
    """Coefficient table of add / sub fp8 for act (None where it is not used): [code] =
    fp32(decode(code) * c2 * A) with NaN entries zeroed, then A * c1 and B / A (A = (1 + alpha) / 2,
    B = |1 - alpha| / 2; A = 1 for CLIP)."""
    if act not in (ga.RELU6, ga.LRELU):
        return None
    with np.errstate(all="ignore"):
        d = fp8_to_f32(np.arange(256)).astype(np.float64)
        a = 1.0 if act == ga.RELU6 else (1.0 + alpha) * 0.5
        t = (d * c2 * a).astype(F32)
        t = np.where(np.isnan(t), F32(0.0), t)
        return np.concatenate([t, np.array([F32(c1 * a), F32(abs(1 - alpha) / 2 / a)], F32)])


@pytest.mark.parametrize("bc", BCASTS)
def test_fp8(bc):
    for dims in SHAPES:
        s1, s2 = shapes(*dims, bc)
        x1, x2, x3 = fp8s(s1), fp8s(s2), fp8s(s2)
        for c1, c2 in ((COEFFS[0], COEFFS[1]), (COEFFS[0], -COEFFS[1]), (-COEFFS[2], COEFFS[0]),
                       (COEFFS[2], COEFFS[0])):
            for act, a0, a1 in ((0, 0.0, 0.0), (1, 0.0, 0.0), (2, 0.0, 12.0), (2, 0.0, 24.0),
                                (3, 0.1015625, 0.0)):
                check(f"{BC3D}add_fp8", x1, x2, s1, s2, c1, c2, act, a0, a1, table(c1, c2, act, a0))
                check(f"{BC3D}mac_fused_fp8", x1, x2, x3, s1, s2, c1, c2, act, a0, a1)
        for s in COEFFS:
            check(f"{BC3D}mul_fp8", x1, x2, s1, s2, s)
            for swap in (0, 1):
                check(f"{BC3D}div_fp8", x1, x2, s1, s2, s, swap)


@pytest.mark.parametrize("bc", EDGE_BCASTS)
def test_fp8_edge(bc):
    """Edge codes with special coefficients: one at a time, then several."""
    s1, s2 = shapes(*EDGE, bc)
    x1, x2, x3 = (edge("fp8", s, k) for k, s in enumerate((s1, s2, s2)))
    for s in COEFS:
        check(f"{BC3D}mul_fp8", x1, x2, s1, s2, s)
        for swap in (0, 1):
            check(f"{BC3D}div_fp8", x1, x2, s1, s2, s, swap)
    pairs = [(c, 0.6) for c in COEFS] + [(-0.4, c) for c in COEFS] + \
            [(c, COEFS[k - 5]) for k, c in enumerate(COEFS)]
    acts = [(0, 0.0, 0.0), (1, 0.0, 0.0), (1, np.nan, 0.0), (2, -np.inf, 12.0),
            (2, 0.0, np.nan), (3, 0.1015625, 0.0), (3, np.inf, 0.0)]
    for k, (c1, c2) in enumerate(pairs):
        for act, a0, a1 in acts if bc < 2 else acts[k % 7:][:1]:
            check(f"{BC3D}add_fp8", x1, x2, s1, s2, c1, c2, act, a0, a1, table(c1, c2, act, a0))
            check(f"{BC3D}mac_fused_fp8", x1, x2, x3, s1, s2, c1, c2, act, a0, a1)


def test_div_fp8_all_pairs():
    """Every (num, den) code pair without a NaN, both swaps."""
    c = ALL8[(ALL8 & 0x7F) != 0x7F]
    k = len(c)
    for swap in (0, 1):
        check(f"{BC3D}div_fp8", np.repeat(c, k), np.tile(c, k), (1, k, k), (1, k, k), 1.0, swap)


def test_div_fp8_reciprocal():
    """The hardware reciprocal of 1.75 is one ulp below RNE(1 / 1.75): the quotient falls
    below the fp8 tie 1.0625."""
    x1, x2 = np.full(8, 0x38, np.uint8), np.full(8, 0x3E, np.uint8)   # 1.0, 1.75
    got = check(f"{BC3D}div_fp8", x1, x2, *shapes(1, 1, 8, 0), 1.859375, 0)
    assert (got == 0x38).all()


@pytest.mark.parametrize("t", list(HALF))
def test_unary_half_exhaustive(t):
    for alpha in (0.01, 0.1015625, 0.3, 0.1 / 0.6, *COEFS):
        check("elementwise_leakyrelu_bf16", ALL16, t, 65536, alpha)
    check("elementwise_square_bf16", ALL16, t, 65536)
    for C in (64, 96):
        D = (RNG.standard_normal(C) * 0.7 - 1.0).astype(F32)
        D[:4] = (F32(0.0), F32(-1.0), F32(0.25 - 1), F32(0.1 - 1))
        check("elementwise_prelu_bf16", ALL16, t, 65536, C, D)
    D = np.array(COEFS, F32)  # 17 channels: every code class with every special slope
    check("elementwise_prelu_bf16", edge(t, 1 << 14), t, 1 << 14, D.size, D)


def fp8_all(nan_rows):
    """All 256 codes, each in every row position; NaN rows optional."""
    c = np.concatenate([np.roll(ALL8, -k) for k in range(8)])
    return c if nan_rows else np.where((c & 0x7F) == 0x7F, np.uint8(0x00), c)


@pytest.mark.parametrize("nan_rows", [False, True])
def test_unary_fp8(nan_rows):
    x = fp8_all(nan_rows)
    n = x.size
    for pos, neg in ((COEFFS[0], COEFFS[0] * 0.01), (2.0, 0.02), (COEFFS[2], 0.5)):
        check("elementwise_leakyrelu_fp8", x, n, pos, neg)
    for s in COEFFS + (1e-3, 64.0):
        check("elementwise_square_fp8", x, n, s)
    for P in (COEFFS[0], 2.0):
        D = ((RNG.standard_normal(64) * 0.7 - 1.0) * P).astype(F32)
        D[:2] = 0.0, -P
        check("elementwise_prelu_fp8", x, n, 64, P, D)
    D = np.array(COEFS, F32)
    for k, c in enumerate(COEFS):
        check("elementwise_square_fp8", x, n, c)
        for pos, neg in ((c, 0.5), (2.0, c), (c, COEFS[k - 5])):
            check("elementwise_leakyrelu_fp8", x, n, pos, neg)
        check("elementwise_prelu_fp8", x, n, D.size, c, D)
    check("elementwise_prelu_fp8", x, n, D.size, 0.6, D)


@pytest.mark.parametrize("t", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("act", [0, 1, 3])
def test_batchnorm(t, act):
    C = 64
    wt = "bf16" if t == "bf16" else "f16"
    x = (np.concatenate([fp8_all(True), fp8s(4096)]) if t == "fp8" else
         ALL16)
    cw = store_float((RNG.standard_normal(C) * 0.6).astype(F32), wt)
    cb = store_float((RNG.standard_normal(C) * 3).astype(F32), wt)
    cw[:3] = store_float(np.array([0.0, -0.0, 1.0], F32), wt)
    cb[:3] = store_float(np.array([-0.0, 0.0, -0.0], F32), wt)
    for alpha in (0.1015625, 0.1 / 0.6):
        check("batchnorm2d_stream_bf16", x, t, x.size, C, cw, cb, act, alpha)
    # 61 channels: every edge value of x meets every pair of edge coefficients of a channel
    C, x = 61, x if t == "fp8" else edge(t, 1 << 14)
    for k, alpha in enumerate(COEFS if act == 3 else COEFS[:4]):
        cw, cb = edge(wt, C), np.roll(edge(wt, C, 1), 7 * k + 7)
        check("batchnorm2d_stream_bf16", x, t, x.size, C, cw, cb, act, alpha)


# One device buffer for every pointer of the invalid calls: they must fail before any launch.
P = np.zeros(4096, np.uint8)
S8, S16 = shp((1, 1, 8)), shp((1, 1, 16))
BIG = shp((2**32, 2**32, 8))

# Each entry of arith_float.h with argument sets it must reject (-1).
BAD_ARGS = [
    ("npu_elementwise_broadcasting3d_add_bf16", P, NPU_FP8, P, P, S8, S8, 0, 0, 0, 0.0, 0.0),
    ("npu_elementwise_broadcasting3d_add_bf16", None, NPU_BF16, P, P, S8, S8, 0, 0, 0, 0.0, 0.0),
    ("npu_elementwise_broadcasting3d_add_bf16", P, NPU_BF16, P, P, S8, S8, 0, 0, 4, 0.0, 0.0),
    ("npu_elementwise_broadcasting3d_mul_bf16", P, NPU_BF16, P, P, S8, shp((1, 1, 2)), 0, 0.0,
     0.0),   # not broadcastable
    ("npu_elementwise_broadcasting3d_mul_bf16", P, NPU_BF16, P, P, shp((1, -1, 8)), S8, 0, 0.0,
     0.0),
    ("npu_elementwise_broadcasting3d_div_bf16", P, NPU_I16, P, P, S8, S8, 0),
    ("npu_elementwise_broadcasting3d_div_bf16", P, NPU_F16, P, None, S8, S8, 0),
    ("npu_elementwise_broadcasting3d_mac_fused_bf16", P, NPU_BF16, P, None, P, S8, S8, 0, 0.0,
     0.0),
    ("npu_elementwise_broadcasting3d_mac_fused_bf16", P, NPU_BF16, P, P, P, S8, S8, -1, 0.0, 0.0),
    ("npu_elementwise_broadcasting3d_add_bfp16", P, P, P, shp((1, 1, 12)), shp((1, 1, 12))),
    ("npu_elementwise_broadcasting3d_add_bfp16", P, P, P, S8, None),
    ("npu_elementwise_broadcasting3d_sub_bfp16", P, P, None, S8, S8, 0),
    ("npu_elementwise_broadcasting3d_mul_bfp16", P, None, P, S8, S8),
    ("npu_elementwise_broadcasting3d_div_bfp16", P, P, P, S16, shp((1, 1, 8)), 0),
    ("npu_elementwise_broadcasting3d_mul_add_bfp16", P, P, NPU_BF16, P, NPU_BF16, P, NPU_BF16,
     S8, shp((1, 1, 1)), S8, 0, 0, 0, 0),   # C broadcast
    ("npu_elementwise_broadcasting3d_mul_add_bfp16", P, P, NPU_BF16, P, NPU_BF16, P, NPU_BF16,
     S8, S8, S8, 5, 0, 0, 0),
    ("npu_elementwise_broadcasting3d_mul_add_bfp16", P, P, NPU_BF16, P, NPU_BF16, P, NPU_BF16,
     S8, S8, S8, 7, 100, 0, 0),   # activation must be 0 or activation_type
    ("npu_elementwise_broadcasting3d_mul_add_bfp16", P, P, 1, P, NPU_BF16, P, NPU_BF16,
     S8, S8, S8, 0, 0, 0, 0),
    ("npu_elementwise_broadcasting3d_mul_add_bfp16", P, P, NPU_BF16, P, NPU_BFP16, P, NPU_F16,
     S8, S8, S8, 0, 0, 0, 0),
    ("npu_elementwise_broadcasting3d_add_fp8", P, P, P, S8, shp((1, 1, 1)), 1.0, 1.0, 3, 0.1,
     0.0, None),   # the table is required
    ("npu_elementwise_broadcasting3d_add_fp8", P, P, P, S8, S8, 1.0, 1.0, 4, 0.0, 0.0, None),
    ("npu_elementwise_broadcasting3d_mul_fp8", None, P, P, S8, S8, 1.0),
    ("npu_elementwise_broadcasting3d_div_fp8", P, P, P, S8, shp((2, 1, 8)), 1.0, 0),
    ("npu_elementwise_broadcasting3d_mac_fused_fp8", P, P, P, P, S8, S8, 1.0, 1.0, 9, 0.0, 0.0),
    ("npu_elementwise_broadcasting3d_mac_fused_fp8", P, P, None, P, S8, S8, 1.0, 1.0, 0, 0.0,
     0.0),
    ("npu_elementwise_leakyrelu_bf16", P, NPU_FP8, P, I64(8), 0.1),
    ("npu_elementwise_leakyrelu_bf16", P, NPU_BF16, P, I64(-1), 0.1),
    ("npu_elementwise_leakyrelu_fp8", P, None, I64(8), 1.0, 0.1),
    ("npu_elementwise_prelu_bf16", P, NPU_BF16, P, I64(8), I64(0), P),
    ("npu_elementwise_prelu_bf16", P, NPU_BF16, P, I64(0), I64(0), P),   # C >= 1 even if empty
    ("npu_elementwise_prelu_bf16", P, NPU_BF16, P, I64(8), I64(8), None),
    ("npu_elementwise_prelu_fp8", P, P, I64(8), I64(8), 1.0, None),
    ("npu_elementwise_prelu_fp8", P, P, I64(8), I64(-8), 1.0, P),
    ("npu_elementwise_square_bf16", P, NPU_U16, P, I64(8)),
    ("npu_elementwise_square_fp8", None, P, I64(8), 1.0),
    ("npu_batchnorm2d_stream_bf16", P, NPU_BF16, P, I64(8), I64(8), P, P, 2, 0.0),
    ("npu_batchnorm2d_stream_bf16", P, NPU_BF16, P, I64(8), I64(8), None, P, 0, 0.0),
    ("npu_batchnorm2d_stream_bf16", P, NPU_BF16, P, I64(8), I64(8), P, None, 0, 0.0),
    ("npu_batchnorm2d_stream_bf16", P, NPU_I8, P, I64(8), I64(8), P, P, 0, 0.0),
    # element counts past int64
    ("npu_elementwise_broadcasting3d_add_bf16", P, NPU_BF16, P, P, BIG, BIG, 0, 0, 0, 0.0, 0.0),
    ("npu_elementwise_broadcasting3d_add_bfp16", P, P, P, BIG, BIG),
    ("npu_elementwise_broadcasting3d_mul_add_bfp16", P, P, NPU_BF16, P, NPU_BF16, P, NPU_BF16,
     BIG, BIG, BIG, 0, 0, 0, 0),
    ("npu_elementwise_broadcasting3d_add_fp8", P, P, P, BIG, BIG, 1.0, 1.0, 0, 0.0, 0.0, None),
    ("npu_elementwise_broadcasting3d_mul_fp8", P, P, P, BIG, BIG, 1.0),
    ("npu_elementwise_broadcasting3d_div_fp8", P, P, P, BIG, BIG, 1.0, 0),
    ("npu_elementwise_broadcasting3d_mac_fused_fp8", P, P, P, P, BIG, BIG, 1.0, 1.0, 0, 0.0, 0.0),
]


def test_bad_args():
    for args in BAD_ARGS:
        assert npu.raw_rc(*args) == -1, args
    # Empty tensors are a no-op, but the pointers are still required.
    assert npu.raw_rc("npu_elementwise_square_bf16", P, NPU_BF16, P, I64(-8)) == -1
    assert npu.raw_rc("npu_elementwise_square_bf16", None, NPU_BF16, P, I64(0)) == -1
    assert npu.raw_rc("npu_elementwise_square_bf16", P, NPU_BF16, P, I64(0)) == 0
    assert npu.raw_rc("npu_elementwise_square_fp8", P, P, I64(0), 1.0) == 0
    assert npu.raw_rc("npu_elementwise_square_fp8", P, None, I64(0), 1.0) == -1
    assert npu.raw_rc("npu_elementwise_prelu_fp8", P, P, I64(0), I64(8), 1.0, P) == 0
    assert npu.raw_rc("npu_elementwise_prelu_fp8", P, P, I64(0), I64(8), 1.0, None) == -1
    assert npu.raw_rc("npu_elementwise_broadcasting3d_div_fp8", P, P, P, shp((0, 1, 8)),
                      shp((1, 1, 8)), 1.0, 0) == 0
    assert npu.raw_rc("npu_elementwise_broadcasting3d_div_fp8", P, None, P, shp((0, 1, 8)),
                      shp((1, 1, 8)), 1.0, 0) == -1
    assert npu.raw_rc("npu_elementwise_broadcasting3d_add_bf16", P, NPU_BF16, P, P,
                      shp((0, 3, 8)), shp((1, 3, 8)), 0, 0, 0, 0.0, 0.0) == 0

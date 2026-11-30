# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The bf16 matmul / convolution entry points against the numpy reference, bit for bit."""

import numpy as np
import pytest

import golden_bf16_matmul as gb
from edge import COEFS, coefs, edge, lines, mixed, special
from golden_bits import bits_f32
from golden_float_cvt import bf16_to_f32, f32_to_bf16, kFtzIn
from golden_int_round import Rnd
from golden_mmac import bf16_bits
from npu import I64, NPU_BF16, NPU_F32, NPU_I8, OUT, raw_rc
from testing import ALL16, assert_same, call_n, rejected

RNG = np.random.default_rng(2041)


def bf16(shape, spread=6):
    """bf16 bits of random values with exponents spread over +-spread octaves."""
    v = RNG.standard_normal(shape) * np.exp2(RNG.integers(-spread, spread + 1, shape))
    return bf16_bits(v.astype(np.float32))


def rows(kind, n, r, k=0, t="bf16"):
    """Operand k as n x r values of the type t to be summed along r: "plain" ordinary ones, "lines"
    one class of edge.lines() per row, "mixed" about one special value per row."""
    if kind == "lines":
        return lines(t, (n, r), -1, k)
    if kind == "mixed":
        return mixed(t, (n, r), 1 / r, k)
    return bf16((n, r))


def columns(kind, shape, k=1, t="bf16"):
    """Operand k of a shape whose last axis is the channel and whose others are summed."""
    return rows(kind, shape[-1], int(np.prod(shape[:-1])), k, t).T.reshape(shape)


GEMM = ("npu_gemm_bf16x16", "npu_gemm_bf16x16_buffer", "npu_gemm_bf16x16_ifm_reuse",
        "npu_gemm_bf16x16_transposed")
GEMM_QDQ = ("npu_gemm_quant_dequant_bf16x16", "npu_gemm_quant_dequant_bf16x16_ifm_reuse")
DEPTHWISE = ("npu_depthwise_conv_bf16x16", "npu_depthwise_conv_bf16x16_c32")


def gemm_act(name, act, alpha=0.0):
    """The activation arguments of a gemm entry."""
    return (act, float(alpha)) if name == GEMM[0] else (act,)


def dwc_wts(name, wts_type=NPU_BF16):
    """The weight type argument of a depthwise entry."""
    return (wts_type,) if name == DEPTHWISE[0] else ()


def run_gemm(a, b, bias, act, alpha=0.0):
    """Every kernel; only npu_gemm_bf16x16 has LeakyReLU (3) and GELU (6)."""
    (m, k), n = a.shape, b.shape[1]
    bt = NPU_BF16 if bias is not None and bias.dtype == np.uint16 else NPU_F32
    for name in GEMM:
        args = (name, a, b, bias, bt, OUT, I64(m), I64(k), I64(n), *gemm_act(name, act, alpha))
        if act > 2 and name != GEMM[0]:
            assert rejected(*args, nbytes=m * n * 2)
            continue
        got = call_n(*args, n=m * n, dt=np.uint16)
        assert_same(got, getattr(gb, name[4:])(a, b, bias, *gemm_act(name, act, alpha)))


def run_gemm_qdq(a, b, bias, inv, scale, zp, signed, act):
    """Both kernels, fp32 bias; a zero point outside the 16-bit type is rejected."""
    (m, k), n = a.shape, b.shape[1]
    inv, scale = float(np.float32(inv)), float(np.float32(scale))
    args = (a, b, bias, NPU_F32, OUT, I64(m), I64(k), I64(n), inv, scale, float(zp), signed, act)
    lo, hi = (-32768, 32767) if signed else (0, 65535)
    if not lo <= zp <= hi:
        assert all(rejected(name, *args, nbytes=m * n * 2) for name in GEMM_QDQ)
        return
    want = gb.gemm_quant_dequant_bf16x16(a, b, bias, inv, scale, zp, signed, act)
    for name in GEMM_QDQ:
        assert_same(call_n(name, *args, n=m * n, dt=np.uint16), want)


@pytest.mark.parametrize("kind,mkn", [
    (2, (8, 32, 16)), (12, (5, 100, 7)), (2, (16, 256, 64)), (12, (16, 256, 64)), (12, (3, 17, 9)),
    ("lines", (16, 32, 64)), ("lines", (17, 100, 64)), ("mixed", (16, 70, 64))])
@pytest.mark.parametrize("bias", [None, "f32", "bf16"])
@pytest.mark.parametrize("act", [0, 1, 2, 3, 6])
def test_gemm(kind, mkn, bias, act):
    """kind: the exponent spread of ordinary values, or as in rows()."""
    m, k, n = mkn
    if isinstance(kind, int):
        a, b = bf16((m, k), kind), bf16((k, n), kind)
    else:
        a, b = rows(kind, m, k), columns(kind, (k, n))
    run_gemm(a, b, None if bias is None else coefs(n, 0, bias), act, 0.1015625)


def test_mmac_cancellation():
    """Large terms that cancel inside one half leave the small terms."""
    x = np.full((1, 32), bf16_bits(np.float32(1.0)), np.uint16)
    w = bf16_bits(np.array([2.0**20, -2.0**20, 3.0, 2.0**-8] * 8, np.float32)).reshape(32, 1)
    run_gemm(x, w, np.array([1e-3], np.float32), 0)


INT_MIN, INT_MAX = -(1 << 31), (1 << 31) - 1
# (inv_scale, scale, zero point): ordinary ones, one special coefficient, both, extreme zero points
QDQ = [(1 / 37.3, 37.3, 0), (1 / 0.0123, 0.0123, 5), (2.0, 0.5, 30000)] + \
    [(c, 1.5, 3) for c in COEFS] + [(1.5, c, 5) for c in COEFS] + [(c, c, 0) for c in COEFS] + \
    [(1.0, 1.0, INT_MIN), (1.0, 1.0, INT_MAX), (0.5, 3.0, -32768), (0.5, 3.0, 65535),
     (0.5, 3.0, 32767)]


@pytest.mark.parametrize("signed", [0, 1])
@pytest.mark.parametrize("kind", ["plain", "lines", "mixed"])
def test_gemm_qdq(signed, kind):
    m, k, n = 16, 70, 64
    a, b, bias = rows(kind, m, k), columns(kind, (k, n)), coefs(n)
    for coef in QDQ:
        run_gemm_qdq(a, b, bias, *coef, signed, 1)


CONV = [  # kh, kw, ci, co, stride, kh_sv
    (3, 3, 32, 16, 1, 3), (3, 3, 64, 8, 2, 1), (1, 1, 96, 16, 1, 1), (3, 3, 16, 8, 1, 1),
    (5, 5, 16, 8, 1, 5), (3, 3, 4, 8, 1, 3), (2, 4, 48, 8, 2, 2), (1, 3, 8, 16, 1, 1)]
POINTWISE = (1, 1, 32, 16, 1, 1)


def conv_operands(geom, kind="plain"):
    """ifm, weights and bias. The edge kinds take 64 output channels and an image of 16 groups of
    columns, one line each, that hold a whole window; one output row."""
    kh, kw, ci, co, s, _ = geom
    if kind == "plain":
        return bf16((2 * s + kh, 3 * s + kw, ci)), bf16((kh, kw, ci, co)), bf16((co,), 2)
    g = -(-kw // s) * s
    ifm = rows(kind, 16, kh * g * ci).reshape(16, kh, g, ci).swapaxes(0, 1).reshape(kh, 16 * g, ci)
    return ifm, columns(kind, (kh, kw, ci, 64)), coefs(64, 0, "bf16")


def geometries(plain, edge_geoms):
    """(kind, geometry): the ordinary ones, the lines, and the first of these mixed."""
    return pytest.mark.parametrize("kind,geom", [("plain", g) for g in plain] +
                                   [("lines", g) for g in edge_geoms] + [("mixed", edge_geoms[0])])


def run_conv(ifm, wts, bias, s, kh_sv, alpha, act, coeff1=5.0, slope=None):
    """Both kernels (alpha the first coefficient); only the buffer kernel has stride 4, only the
    other one clamp (8) and PReLU (9)."""
    (h, w, ci), (kh, kw, _, co) = ifm.shape, wts.shape
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    geo = (OUT, I64(h), I64(w), I64(ci), I64(kh), I64(kw), I64(co), s, s, I64(kh_sv))
    size = dict(n=ho * wo * co, dt=np.uint16)
    args = ("npu_conv_bf16x16_buffer", ifm, wts, bias, *geo, float(alpha), act)
    if act > 3:
        assert rejected(*args, nbytes=ho * wo * co * 2)
    else:
        assert_same(call_n(*args, **size),
                    gb.conv_bf16x16_buffer(ifm, wts, bias, s, s, kh_sv, alpha, act))
    coef = (act, float(alpha), float(coeff1))
    args = ("npu_conv_bf16x16", ifm, wts, bias, slope, *geo, *coef)
    if s > 2:
        assert rejected(*args, nbytes=ho * wo * co * 2)
    else:
        assert_same(call_n(*args, **size),
                    gb.conv_bf16x16(ifm, wts, bias, slope, s, s, kh_sv, *coef))


@geometries(CONV + [(3, 2, 8, 8, 4, 2)], CONV[:4])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
def test_conv(kind, geom, act):
    run_conv(*conv_operands(geom, kind), geom[4], geom[5], 0.1015625, act)


def test_conv_lrelu_alpha():
    ops = conv_operands(POINTWISE, "lines")
    for alpha in COEFS:
        run_conv(*ops, *POINTWISE[4:], alpha, 3)


def slopes(n):
    """fp32 PReLU slopes, two of them the identity and ReLU."""
    v = RNG.uniform(-0.5, 1.5, n).astype(np.float32)
    v[:2] = 1.0, 0.0
    return v


@geometries(CONV, CONV[:4])
@pytest.mark.parametrize("act,lo,hi", [(8, -1.0101, 3.3333), (8, 2.0, -1.0), (9, 7.0, 7.0)])
def test_conv_clamp_prelu(kind, geom, act, lo, hi):
    ifm, wts, bias = conv_operands(geom, kind)
    slope = slopes(geom[3]) if kind == "plain" else coefs(64, 1)
    run_conv(ifm, wts, bias, geom[4], geom[5], lo, act, hi, slope)


F32_MAX = float(np.finfo(np.float32).max)
# clamp bounds: both NaN, wide open, reversed, zeros of either sign, subnormal, ties of two bf16
CLIP = [(np.nan, -np.nan), (-np.inf, np.inf), (np.inf, 0.0), (0.0, -0.0), (-0.0, 0.0),
        (1e-40, F32_MAX), (-F32_MAX, -1e-40), (1.00390625, 6.0117188)]
# (activation_type, activation, act_before_add) of the conv-add
ADD_MODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (3, 3, 0), (3, 3, 1), (8, 1, 0), (8, 2, 0), (8, 8, 0)]


@geometries(CONV[:5], [CONV[0], CONV[1], CONV[3]])
@pytest.mark.parametrize("mode", ADD_MODES)
@pytest.mark.parametrize("bias", [0, 1])
@pytest.mark.parametrize("bshape", ["full", "chan", "row"])
def test_conv_add(kind, geom, mode, bias, bshape):
    coeffs = (0.1, 9.0) if mode[0] == 3 else (-1.0101, 3.3333)
    run_conv_add(conv_operands(geom, kind), kind, geom, bshape, bias, mode, *coeffs)


def run_conv_add(operands, kind, geom, bshape, bias, mode, c0, c1):
    """The residual broadcasts only into the preseeded type (0)."""
    s, kh_sv = geom[4:]
    ifm, wts, bi = operands
    bi = bi if bias else None
    (h, w, ci), (kh, kw, _, co) = ifm.shape, wts.shape
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    shape = {"full": (ho, wo, co), "chan": (1, 1, co), "row": (1, wo, co)}[bshape]
    if kind == "plain":
        ifm2 = bf16(shape, 4)
    elif bshape == "chan":
        ifm2 = coefs(co, 1, "bf16").reshape(shape)
    else:
        ifm2 = rows(kind, shape[0] * wo, co, 2).reshape(shape)
    args = ("npu_conv_add_bf16x16", ifm, ifm2, wts, bi, OUT, I64(h), I64(w), I64(ci), I64(kh),
            I64(kw), I64(co), I64(ifm2.shape[0]), I64(ifm2.shape[1]), s, s, I64(kh_sv), *mode,
            float(c0), float(c1))
    if mode[0] != 0 and ifm2.shape != (ho, wo, co):
        assert rejected(*args, nbytes=ho * wo * co * 2)
        return
    want = gb.conv_add_bf16x16(ifm, ifm2, wts, bi, s, s, kh_sv, *mode, c0, c1)
    assert_same(call_n(*args, n=want.size, dt=np.uint16), want)


@pytest.mark.parametrize("mode", [(3, 3, 0), (3, 3, 1), (8, 8, 0)])
def test_conv_add_coeffs(mode):
    ops = conv_operands(POINTWISE, "lines")
    pairs = [(c, 1.5) for c in COEFS]
    if mode[0] == 8:
        pairs += [(-1.5, c) for c in COEFS] + CLIP
    for c in pairs:
        run_conv_add(ops, "lines", POINTWISE, "full", 1, mode, *c)


def identity_conv(x):
    """x as the channels of a 1 x 1 image and weights that pass them through."""
    w = np.zeros((1, 1, x.size, x.size), np.uint16)
    w[0, 0, np.arange(x.size), np.arange(x.size)] = 0x3F80
    return x.reshape(1, 1, -1), w


@pytest.mark.parametrize("mode", ADD_MODES[2:])
def test_conv_add_one_rounding(mode):
    """The fp32 sum is activated before its only rounding, half to even: sums halfway between two
    bf16 values, and an alpha and bounds that bf16 cannot hold."""
    v = np.tile(np.float32([1, -1, 1, -1, 3, -3, 2, -2]), 4)
    r = np.tile(np.float32([2**-8, -2**-8, 3 * 2**-8, -3 * 2**-8, 2**-7, -2**-7, -5, 1]), 4)
    ifm, wts = identity_conv(bf16_bits(v))
    res = bf16_bits(r).reshape(1, 1, -1)
    c = (0.7001, 0.0) if mode[0] == 3 else (-1.00390625, 1.00390625)
    want = gb.conv_add_bf16x16(ifm, res, wts, None, 1, 1, 1, *mode, *c)
    n, one = I64(v.size), I64(1)
    got = call_n("npu_conv_add_bf16x16", ifm, res, wts, None, OUT, one, one, n, one, one, n, one, one,
                 1, 1, one, *mode, *map(float, c), n=v.size, dt=np.uint16)
    assert_same(got, want)
    if mode[0] == 3:   # rounding the sum first gives another result
        x = bf16_to_f32(f32_to_bf16(v + r, Rnd.kHalfEven))
        two = f32_to_bf16(np.maximum(x, x * np.float32(c[0])), Rnd.kHalfEven)
        assert mode[2] or (two != want.reshape(-1)).any()


def run_depthwise(ifm, wts, bias, s, alpha, act):
    """Both kernels, one with fp32 weights; returns the output."""
    (h, w, c), (kh, kw, _) = ifm.shape, wts.shape
    want = gb.depthwise_conv_bf16x16(ifm, wts, bias, s, s, alpha, act)
    fp32 = wts.dtype == np.float32
    for name in DEPTHWISE[:1] if fp32 else DEPTHWISE:
        got = call_n(name, ifm, wts, *dwc_wts(name, NPU_F32 if fp32 else NPU_BF16), bias, OUT,
                     I64(h), I64(w), I64(c), I64(kh), I64(kw), s, s, float(alpha), act, n=want.size,
                     dt=np.uint16)
        assert_same(got, want)
    return want


def depthwise_operands(kk, s, kind="plain", t="bf16"):
    """ifm (4 x 5 outputs), weights of the type t and bias; the window is summed, so that every
    channel is a line: 256 of them hold every pair of classes."""
    kh, kw = kk
    c = 64 if kind == "plain" else 256
    ifm = columns(kind, (3 * s + kh, 4 * s + kw, c), 0)
    if kind == "plain":
        return ifm, bf16((kh, kw, c)), bf16((c,), 2)
    return ifm, columns(kind, (kh, kw, c), 1, t), coefs(c, 0, "bf16")


@geometries([((3, 3), 1), ((3, 3), 2), ((5, 5), 1), ((7, 7), 2), ((1, 2), 1)],
            [((3, 3), 1), ((3, 3), 2), ((5, 5), 1), ((2, 1), 1)])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
@pytest.mark.parametrize("bias", [0, 1])
def test_depthwise(kind, geom, act, bias):
    ifm, wts, bi = depthwise_operands(*geom, kind)
    run_depthwise(ifm, wts, bi if bias else None, geom[1], 0.1015625, act)


def test_depthwise_lrelu_alpha():
    ifm, wts, bi = depthwise_operands((3, 3), 1, "lines")
    for alpha in COEFS:
        run_depthwise(ifm, wts, bi, 1, alpha, 3)


@pytest.mark.parametrize("kk,s", [((3, 3), 1), ((3, 3), 2), ((7, 7), 1), ((1, 2), 1)])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
@pytest.mark.parametrize("bias", [0, 1])
def test_depthwise_fp32_wts(kk, s, act, bias):
    """fp32 weights are not rounded to bf16."""
    ifm, wts, bi = depthwise_operands(kk, s)
    wide = bf16_to_f32(wts) * RNG.uniform(1, 2, wts.shape).astype(np.float32)
    want = run_depthwise(ifm, wide, bi if bias else None, s, 0.1015625, act)
    rounded = gb.depthwise_conv_bf16x16(ifm, bf16_bits(wide), bi if bias else None, s, s, 0.0, 0)
    assert act or (want != rounded).any()


@geometries([], [((3, 3), 1), ((1, 2), 1)])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
@pytest.mark.parametrize("bias", [0, 1])
def test_depthwise_fp32_wts_edge(kind, geom, act, bias):
    ifm, wts, bi = depthwise_operands(*geom, kind, "f32")
    run_depthwise(ifm, wts, bi if bias else None, geom[1], 0.3, act)


def test_depthwise_bias_first():
    """The accumulator starts at the bias: 1 + 2^24 - 2^24 is 0 in fp32 (1 + 2^24 rounds to
    2^24), where adding the bias last would give 1."""
    kh = kw = 3
    c = 64
    ifm = np.full((kh, kw, c), 0x4580, np.uint16)              # 2^12
    wts = np.zeros((kh, kw, c), np.uint16)
    wts[0, 0], wts[0, 1] = 0x4580, 0xC580                      # +-2^12
    bi = np.full(c, 0x3F80, np.uint16)                         # 1
    assert (run_depthwise(ifm, wts, bi, 1, 0.0, 0) == 0).all()


# (inv_scale, zero point, bf16 bits) where v * inv + zp rounded once and twice
# quantize differently
QDQ_FMA = [(1 / 0.0234375, 5, [0xBEEA, 0xBF49, 0xBE34]), (1 / 0.0234375, -7, [0x3F61, 0x3F01, 0x3F49])]


@pytest.mark.parametrize("inv,zp,bits", QDQ_FMA)
def test_gemm_qdq_one_rounding(inv, zp, bits):
    """A K = 1 product with 1.0 feeds v into the quantize, one MAC."""
    m = len(bits)
    a = np.array(bits, np.uint16).reshape(m, 1)
    b = np.array([[0x3F80]], np.uint16)
    inv, scale = np.float32(inv), np.float32(1 / inv)
    want = gb.gemm_quant_dequant_bf16x16(a, b, None, inv, scale, zp, 1, 0)
    v = bf16_to_f32(a.reshape(-1))
    two = np.rint(((v * inv).astype(np.float32) + np.float32(zp)).astype(np.float32).astype(np.float64))
    zt = np.float64(np.float32(np.float32(-zp) * scale))
    old = f32_to_bf16((two * np.float64(scale) + zt).astype(np.float32), Rnd.kHalfEven, kFtzIn)
    assert (old != want.reshape(-1)).all()   # the data separates the two
    run_gemm_qdq(a, b, None, inv, scale, zp, 1, 0)


TIE_ALPHA = float(np.uint32(0x3DD08000).view(np.float32))   # halfway between two bf16
AWAY_ALPHA = float(np.uint32(0x3DD10000).view(np.float32))  # the tie rounded away


def test_conv_lrelu_alpha_tie():
    """The alpha is cast to bf16 half to even."""
    ifm, wts, bi = conv_operands(CONV[0])
    s, kh_sv = CONV[0][4:]
    tie, away = (gb.conv_bf16x16_buffer(ifm, wts, bi, s, s, kh_sv, alpha, 3)
                 for alpha in (TIE_ALPHA, AWAY_ALPHA))
    assert (tie != away).any()
    run_conv(ifm, wts, bi, s, kh_sv, TIE_ALPHA, 3)


def test_depthwise_lrelu_alpha_tie():
    ifm, wts, _ = depthwise_operands((3, 3), 1)
    want = run_depthwise(ifm, wts, None, 1, TIE_ALPHA, 3)
    assert (want != gb.depthwise_conv_bf16x16(ifm, wts, None, 1, 1, AWAY_ALPHA, 3)).any()


# bit patterns of alphas at the edges of the gemm's rounding on the bits: ties, the largest
# finite value (to infinity), NaNs (to infinity, to a zero), subnormals
ALPHA_BITS = [0x3DD08000, 0x3DD18000, 0xBDD08000, 0x7F7FFFFF, 0x7F800001, 0x7F808000, 0x7FFFFFFF,
              0xFFFFFFFF, 0x007FFFFF, 0x00008000, 0x7FC00000, 0xFF800000, 0, 0x80000000, 0x3F800000]


@pytest.mark.parametrize("act,bits", [(6, 0)] + [(3, b) for b in ALPHA_BITS],
                         ids=lambda v: f"{v:x}")
def test_gemm_act_all_codes(act, bits):
    """Every bf16 code through a K = 1 product with 1.0 into LeakyReLU / GELU."""
    alpha = float(bits_f32(np.uint32(bits)))
    run_gemm(ALL16.reshape(-1, 1), np.array([[0x3F80]], np.uint16), None, act, alpha)


def test_gemm_lrelu_relu():
    """A runtime ReLU on the LeakyReLU build (alpha 0) gives -0 for negative values."""
    a, one = np.array([[0xBF80], [0x3F80]], np.uint16), np.array([[0x3F80]], np.uint16)
    run_gemm(a, one, None, 3, 0.0)
    assert gb.gemm_bf16x16(a, one, None, 3, 0.0).tolist() == [[0x8000], [0x3F80]]


@pytest.mark.parametrize("lo,hi", CLIP, ids=lambda v: f"{v:g}")
def test_conv_clamp_all_codes(lo, hi):
    """Every bf16 code as a 256 x 256 image through a 1 x 1 convolution with 1.0."""
    one = np.full((1, 1, 1, 1), 0x3F80, np.uint16)
    run_conv(ALL16.reshape(256, 256, 1), one, None, 1, 1, lo, 8, hi)


def test_conv_clamp_coeffs():
    one = np.full((1, 1, 1, 1), 0x3F80, np.uint16)
    for c in COEFS:
        for lo, hi in ((c, 1.5), (-1.5, c)):
            run_conv(edge("bf16", (64, 64, 1)), one, None, 1, 1, lo, 8, hi)


def test_conv_prelu_all_codes():
    slope = np.concatenate([COEFS, [0.4321]]).astype(np.float32)
    ones = np.full((1, 1, 1, slope.size), 0x3F80, np.uint16)
    run_conv(ALL16.reshape(256, 256, 1), ones, None, 1, 1, 0.0, 9, 0.0, slope)


def run_w4(a, q, zp, scale, group):
    k, n = q.shape
    want = gb.gemm_w4_bf16_stream(a, q, zp, scale, group)
    args = ("npu_gemm_w4_bf16_stream", a, q, zp, scale, OUT, I64(k), I64(n))
    assert_same(call_n(*args, group, n=n, dt=np.uint16), want)
    return want


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("k,n", [(256, 70), (128, 3), (1024, 64)])
def test_gemm_w4_bf16_stream(group, k, n):
    q = RNG.integers(0, 16, (k, n)).astype(np.uint8)
    zp = RNG.integers(0, 16, (k // group, n)).astype(np.int8)
    a, scale = bf16(k), bf16((k // group, n), 3)
    if k == 1024:  # the halves of K cancel: only the rounding of the order is left
        for v in (a, q, zp, scale):
            v[len(v) // 2:] = v[:len(v) // 2] ^ (0x8000 if v is a else 0)
    want = run_w4(a, q, zp, scale, group)
    if group == 128:  # the kernel of group 64 with every pair repeated
        two = [np.repeat(v, 2, axis=0) for v in (zp, scale)]
        assert_same(gb.gemm_w4_bf16_stream(a, q, *two, 64), want)
    elif group == 64 and k == 1024:  # the rows of the two halves show
        two = [np.repeat(v, 2, axis=0) for v in (zp, scale)]
        assert (gb.gemm_w4_bf16_stream(a, q, *two, 32) != want).any()


@pytest.mark.parametrize("group", [32, 64, 128])
def test_gemm_w4_bf16_stream_edge(group):
    """The row a one class at a time, every int8 zero point (the difference wraps)."""
    k, n = 256, 64
    q = RNG.integers(0, 16, (k, n)).astype(np.uint8)
    zp = edge("i8", (k // group, n))
    for row in rows("lines", 16, k):
        run_w4(row, q, zp, columns("lines", (k // group, n)), group)
    for row in rows("mixed", 4, k):
        run_w4(row, q, zp, columns("mixed", (k // group, n)), group)


def test_bad_args_w4():
    p = np.zeros(1, np.uint8)
    def rc(a=p, scale=p, k=128, n=0, group=64):  # noqa: E306
        return raw_rc("npu_gemm_w4_bf16_stream", a, p, p, scale, p, I64(k), I64(n), group)
    for kw in (dict(a=None), dict(scale=None), dict(k=0), dict(k=96), dict(k=64, group=128),
               dict(n=-1), dict(group=16), dict(group=0), dict(k=1 << 32, n=1 << 32)):
        assert rc(**kw) == -1, kw
    assert rc() == rc(group=128) == rc(k=64, group=32) == 0


def test_bad_args():
    """Every entry returns -1 for arguments its kernel cannot take, before touching memory."""
    p = np.zeros(1, np.uint16)   # placeholder: these calls must return before any access
    for name in GEMM:
        for a, bt, mkn, act in ((None, NPU_F32, (2, 2, 2), 0), (p, NPU_I8, (2, 2, 2), 0),
                                (p, NPU_F32, (-1, 2, 2), 0), (p, NPU_F32, (2, 2, -1), 0),
                                (p, NPU_F32, (2, 0, 2), 0), (None, NPU_F32, (0, 2, 2), 0),
                                (p, NPU_F32, (2, 2, 2), 4), (p, NPU_F32, (2, 2, 2), -1),
                                (p, NPU_F32, (2, 2, 2), 7), (p, NPU_F32, (2, 2, 2), 103)):
            assert raw_rc(name, a, p, None, bt, p, *map(I64, mkn),
                          *gemm_act(name, act)) == -1, (name, mkn, act)
        assert raw_rc(name, p, p, p, NPU_F32, None, I64(2), I64(2), I64(0),
                      *gemm_act(name, 0)) == -1, name
        for mkn in ((0, 2, 2), (2, 2, 0)):   # empty output: nothing launched
            assert raw_rc(name, p, p, None, NPU_F32, p, *map(I64, mkn),
                          *gemm_act(name, 0)) == 0, (name, mkn)
    for act, rc in ((3, 0), (6, 0)):
        assert raw_rc(GEMM[0], p, p, None, NPU_F32, p, I64(0), I64(2), I64(2), act, 0.5) == rc
        assert raw_rc(GEMM[0], None, p, None, NPU_F32, p, I64(0), I64(2), I64(2), act, 0.5) == -1
    for name in GEMM_QDQ:
        for k, zp, sign, act in ((0, 0.0, 0, 0), (2, -1.0, 0, 0), (2, 32768.0, 1, 0),
                                 (2, float("nan"), 1, 0), (2, 0.0, 2, 0), (2, 0.0, 0, 3)):
            assert raw_rc(name, p, p, None, NPU_F32, p, I64(2), I64(k), I64(2), 1.0, 1.0, zp, sign,
                          act) == -1, (name, k, zp, sign, act)
        for a, m, rc in ((None, 0, -1), (p, -1, -1), (p, 0, 0)):
            assert raw_rc(name, a, p, None, NPU_F32, p, I64(m), I64(2), I64(2), 1.0, 1.0, 0.0, 0,
                          0) == rc, (name, m)
    def geo(h=4, kh=3, s=1, ci=2):
        return (I64(h), I64(4), I64(ci), I64(kh), I64(3), I64(2), s, s)
    for name in ("npu_conv_bf16x16", "npu_conv_bf16x16_buffer"):
        def rc(ifm, wts, g, kh_sv, act, slope=None, name=name):
            if name.endswith("buffer"):
                return raw_rc(name, ifm, wts, None, p, *g, I64(kh_sv), 0.0, act)
            return raw_rc(name, ifm, wts, None, slope, p, *g, I64(kh_sv), act, 0.0, 0.0)
        for g, kh_sv, act in ((geo(h=2), 1, 0), (geo(kh=0, h=1), 1, 0), (geo(s=3), 1, 0),
                              (geo(s=0), 1, 0), (geo(ci=0), 1, 0), (geo(), 0, 0), (geo(), 1, 4),
                              (geo(h=-1), 1, 0), (geo(h=0, ci=0), 1, 0)):
            assert rc(p, p, g, kh_sv, act) == -1, (name, g)
        assert rc(p, None, geo(h=0), 1, 0) == -1, name
        assert rc(p, p, geo(h=0), 1, 0) == 0, name
        for act in (8, 9):   # npu_conv_bf16x16 only; PReLU needs the slope
            assert rc(p, p, geo(h=0), 1, act, p) == (-1 if name.endswith("buffer") else 0), name
    conv = "npu_conv_bf16x16"
    assert raw_rc(conv, p, p, None, None, p, *geo(h=0), I64(1), 9, 0.0, 0.0) == -1
    assert raw_rc(conv, p, p, None, None, p, *geo(s=4), I64(1), 0, 0.0, 0.0) == -1
    for hw2, *mode in (((1, 1), 2, 0, 0), ((1, 1), 0, 1, 0), ((2, 2), 1, 2, 0), ((1, 2), 1, 0, 0),
                       ((2, 1), 1, 1, 0), ((3, 2), 0, 0, 0), ((2, 2), 3, 0, 0), ((2, 2), 3, 1, 0),
                       ((2, 2), 8, 0, 0), ((2, 2), 8, 3, 0), ((1, 1), 3, 3, 0), ((1, 1), 8, 8, 0),
                       ((2, 2), 8, 8, 1), ((2, 2), 1, 1, 1), ((2, 2), 0, 0, 1), ((2, 2), 3, 3, 2)):
        assert raw_rc("npu_conv_add_bf16x16", p, p, p, None, p, I64(4), I64(4), I64(2), I64(3),
                      I64(3), I64(2), *map(I64, hw2), 1, 1, I64(1), *mode, 0.0,
                      0.0) == -1, (hw2, mode)
    assert raw_rc("npu_conv_add_bf16x16", p, None, p, None, p, I64(4), I64(4), I64(2), I64(3),
                  I64(3), I64(2), I64(2), I64(2), 1, 1, I64(1), 0, 0, 0, 0.0, 0.0) == -1
    for ifm2, w, rc in ((None, 0, -1), (p, -1, -1), (p, 0, 0)):   # w 0: an empty output
        assert raw_rc("npu_conv_add_bf16x16", p, ifm2, p, None, p, I64(4), I64(w), I64(2), I64(3),
                      I64(3), I64(2), I64(1), I64(1), 1, 1, I64(1), 0, 0, 0, 0.0,
                      0.0) == rc, (ifm2, w)
    for name in DEPTHWISE:
        for kh, kw, s, act in ((1, 1, 1, 0), (3, 3, 3, 0), (3, 3, 1, 4), (5, 3, 1, 0)):
            assert raw_rc(name, p, p, *dwc_wts(name), None, p, I64(4), I64(4), I64(2), I64(kh),
                          I64(kw), s, s, 0.0, act) == -1, (name, kh, kw, s, act)
        for wts, h, rc in ((None, 0, -1), (p, -2, -1), (p, 0, 0)):
            assert raw_rc(name, p, wts, *dwc_wts(name), None, p, I64(h), I64(4), I64(2), I64(3),
                          I64(3), 1, 1, 0.0, 0) == rc, (name, h)
    for wt, rc in ((NPU_I8, -1), (NPU_F32, 0)):
        assert raw_rc(DEPTHWISE[0], p, p, wt, None, p, I64(0), I64(4), I64(2), I64(3), I64(3), 1, 1,
                      0.0, 0) == rc, wt


HUGE = 1 << 32   # HUGE * HUGE is 0 in 64 bits


@pytest.mark.parametrize("h,w,rc", [(0, 2, 0), (2, 0, 0), (0, 0, 0), (HUGE, HUGE, -1)])
def test_empty_and_huge_image(h, w, rc):
    """An image without rows or columns is an empty output whatever the other extent; an element
    count beyond int64 is rejected."""
    p = np.zeros(1, np.uint16)
    k = 3 if rc == 0 else 1
    size = (I64(h), I64(w), I64(2), I64(k), I64(3))
    assert raw_rc("npu_conv_bf16x16", p, p, None, None, p, *size, I64(2), 1, 1, I64(1), 0, 0.0,
                  0.0) == rc
    assert raw_rc("npu_conv_bf16x16_buffer", p, p, None, p, *size, I64(2), 1, 1, I64(1), 0.0,
                  0) == rc
    for h2, w2 in ((1, 1), (h, w)):
        assert raw_rc("npu_conv_add_bf16x16", p, p, p, None, p, *size, I64(2), I64(h2), I64(w2), 1,
                      1, I64(1), 0, 0, 0, 0.0, 0.0) == rc, (h2, w2)
    assert raw_rc("npu_conv_add_bf16x16", p, p, p, None, p, *size, I64(2), I64(-1), I64(1), 1, 1,
                  I64(1), 0, 0, 0, 0.0, 0.0) == -1
    for name in DEPTHWISE:
        assert raw_rc(name, p, p, *dwc_wts(name), None, p, *size, 1, 1, 0.0, 0) == rc, name


def test_huge_gemm():
    p = np.zeros(1, np.uint16)
    size = (I64(HUGE), I64(1), I64(HUGE))
    for name in GEMM:
        assert raw_rc(name, p, p, None, NPU_F32, p, *size, *gemm_act(name, 0)) == -1, name
    for name in GEMM_QDQ:
        assert raw_rc(name, p, p, None, NPU_F32, p, *size, 1.0, 1.0, 0.0, 0, 0) == -1, name

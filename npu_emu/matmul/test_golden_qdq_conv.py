# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The QDQ conv, conv + add and depthwise entry points against golden_qdq_conv.py, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_quant as gq
import golden_qdq_conv as gm
import golden_qdq_gemm as gg
from npu import I64, NPU_I8, NPU_I16, NPU_U8, OUT, raw_rc
from qdq_testing import ACTS, RNG, T, assert_same, f32, rejected, rnd, run
from test_golden_qdq_gemm import (COEF_SETS, INF, NAN, NC, WRAP_K, both, coef_cols, ty,
                                  word_sets)


def check(name, ifm, wts, ot, s, *words, ifm2=None):
    """Entry against model with stride s in both directions; words: what follows the geometry.
    The npu_depthwise_conv entries have a fixed window and stride."""
    fixed = name.startswith("npu_depthwise_conv")
    stride = () if fixed else (s, s)
    window = () if fixed else wts.shape[:2] + wts.shape[3:]
    c, py = both(words)
    want = getattr(gm, name[len("npu_"):])(ifm, wts, *(() if ifm2 is None else (ifm2,)), ot,
                                           *stride, *py)
    got = run(name, ifm, ty(ifm), wts, ty(wts), *(() if ifm2 is None else (ifm2, ty(ifm2))), OUT,
              T[ot][0], *map(I64, ifm.shape + window), *stride, *c, n=want.size, t=ot)
    assert_same(got, want)


CONV = [  # (kh, kw, stride, k_opt); k_opt only on a 3 x 3 / 7 x 7 window
    (3, 3, 1, 1), (3, 3, 2, 1), (3, 3, 1, 0), (7, 7, 2, 1), (1, 1, 1, 0), (2, 2, 1, 0),
    (4, 4, 2, 0), (5, 5, 1, 0), (3, 1, 1, 0), (7, 7, 1, 0)]


def conv_case(split16, geom):
    """Operands and QDQ words of a random convolution: ifm, wts, stride, (k_opt, c0, c1, c2)."""
    kh, kw, s, k_opt = CONV[geom]
    ho, wo, ci, co = 3, 4, 64 if split16 else 32, 48
    shape = ((ho - 1) * s + kh, (wo - 1) * s + kw, ci)
    # 16-bit inputs near the top of the range, so the window sums pass 2^24
    ifm = rnd("u16", shape, 40000, 65535) if split16 else rnd("i8", shape)
    wts = rnd("u8" if split16 else "i8", (kh, kw, ci, co))
    c2 = (RNG.uniform(1e-5, 4e-5, co) if split16 else RNG.uniform(0.002, 0.02, co)).astype(f32)
    c1 = (-c2 * RNG.integers(100, 200, co)).astype(f32)
    c0 = (RNG.uniform(-1e5, 1e5, co) if split16 else RNG.uniform(-200, 200, co)).astype(f32)
    return ifm, wts, s, (k_opt, c0, c1, c2)


@pytest.mark.parametrize("split16", [False, True], ids=["int8x8", "int16x8"])
@pytest.mark.parametrize("geom", range(len(CONV)))
@pytest.mark.parametrize("act", range(len(ACTS) + 1))
def test_conv(split16, geom, act):
    ifm, wts, s, words = conv_case(split16, geom)
    if act == len(ACTS):  # PRELU, pivot on the ofm zero point
        tail = (gq.kQdqActPrelu, 3000.0 if split16 else 100.0, 0.0,
                RNG.uniform(-0.5, 1.5, wts.shape[3]).astype(f32))
    else:
        tail = (*ACTS[act], None)
    check("npu_conv_qdq_int16x8" if split16 else "npu_conv_qdq_int8x8", ifm, wts,
          "u16" if split16 else "u8", s, *words, *tail)


def test_conv_no_actv_sum():
    ifm, wts = rnd("i8", (5, 6, 32)), rnd("i8", (3, 3, 32, 16))
    c0, c2 = RNG.uniform(-50, 50, 16).astype(f32), RNG.uniform(0.01, 0.02, 16).astype(f32)
    check("npu_conv_qdq_int8x8", ifm, wts, "i8", 1, 0, c0, None, c2, gq.kQdqActNone, 0.0, 0.0, None)


@pytest.mark.parametrize("split16", [False, True], ids=["int8x8", "int16x8"])
@pytest.mark.parametrize("dilation", [(2, 2), (1, 12), (3, 2)])
def test_conv_dilated(split16, dilation):
    """The zero-inserted weights give the sums of the dilated taps."""
    dh, dw = dilation
    kh, kw, ho, wo, ci, co = 3, 3, 3, 4, 16, 8
    it = "i16" if split16 else "i8"
    ifm = rnd(it, (ho + (kh - 1) * dh, wo + (kw - 1) * dw, ci))
    wts = rnd("i8", (kh, kw, ci, co))
    taps = sum(ifm[y * dh:y * dh + ho, x * dw:x * dw + wo].astype(np.int64)
               @ wts[y, x].astype(np.int64) for y in range(kh) for x in range(kw))
    assert np.array_equal(gm.conv_int(ifm, gm.dilate(wts, dh, dw), 1, 1), taps)
    c0 = RNG.uniform(-50, 50, co).astype(f32)
    c2 = (RNG.uniform(0.01, 0.02, co) / (256 if split16 else 1)).astype(f32)
    check("npu_conv_qdq_int16x8" if split16 else "npu_conv_qdq_int8x8", ifm,
          gm.dilate(wts, dh, dw), it, 1, 0, c0, None, c2, gq.kQdqActNone, 0.0, 0.0, None)


def test_k_opt_order_matters():
    """The two window-sum orders differ on these inputs."""
    ifm = rnd("u16", (12, 12, 64), 60000, 65535).astype(np.int64)
    a = gm.window_sum(ifm, 3, 3, 1, 1, False)
    b = gm.window_sum(ifm, 3, 3, 1, 1, True)
    assert np.any(a != b)


CHAIN_ACTS = [(gq.kQdqActNone, 0.0, 0.0), (gq.kQdqActClip, -3.5, 100.5),
              (gq.kQdqActLrelu, 0.1015625, -3.59375)]


def add_act_ok(split16, kind, before):
    """The conv + add kernels: CLIP only on the 8-bit one, an activation before the add only
    as LRELU."""
    return (not split16 or kind != gq.kQdqActClip) and (not before or kind == gq.kQdqActLrelu)


ADD_CASES = [(split16, act, before) for split16 in (False, True) for act in range(len(CHAIN_ACTS))
             for before in (0, 1) if add_act_ok(split16, CHAIN_ACTS[act][0], before)]


@pytest.mark.parametrize("split16,act,before", ADD_CASES,
                         ids=[f"{'a16w8' if c[0] else 'a8w8'}-{c[1]}-{c[2]}" for c in ADD_CASES])
@pytest.mark.parametrize("geom", [0, 1, 4, 6])
def test_conv_add(split16, geom, act, before):
    ifm, wts, s, words = conv_case(split16, geom)
    # add words with a nondyadic c1 and a .5 offset, so many outputs land on ties
    add = (1.0, 0.375 if split16 else 0.75, -12.5)
    check("npu_qdq_conv_add_a16w8" if split16 else "npu_qdq_conv_add_a8w8", ifm, wts,
          "i16" if split16 else "u8", s, *words, *add, before, *CHAIN_ACTS[act],
          ifm2=rnd("u16" if split16 else "i8", (3, 4, wts.shape[3])))


@pytest.mark.parametrize("ot", ["i8", "u8"])
@pytest.mark.parametrize("geom", [0, 1, 4])
@pytest.mark.parametrize("residual_first", [0, 1])
def test_conv_q_add(ot, geom, residual_first):
    ifm, wts, s, (_, _, _, c2) = conv_case(False, geom)
    c0 = RNG.uniform(-50, 150, c2.size).astype(f32)
    check("npu_qdq_conv_q_add_a8w8", ifm, wts, ot, s, c0, c2, 0.625, 0.375, 3.5,
          residual_first, ifm2=rnd(ot, (3, 4, c2.size)))


def test_conv_q_add_order_matters():
    """Nondyadic words where the two operand orders round to different sides of a tie."""
    q, res = (v.reshape(1, 256, 256) for v in np.meshgrid(*[np.arange(-128, 128)] * 2))
    ifm, ifm2 = q.astype(np.int8), res.astype(np.int8)
    wts = np.eye(256, dtype=np.int8).reshape(1, 1, 256, 256)
    zeros, ones = np.zeros(256, f32), np.ones(256, f32)
    differ = 0
    for add in ((0.3, 0.7, 0.1), (0.1, 0.4, 0.5), (0.7, 0.3, -1.5)):
        head = (ifm, wts, ifm2, "i8", 1, 1, zeros, ones, *map(f32, add))
        differ += np.sum(gm.qdq_conv_q_add_a8w8(*head, 0) != gm.qdq_conv_q_add_a8w8(*head, 1))
        for residual_first in (0, 1):
            check("npu_qdq_conv_q_add_a8w8", ifm, wts, "i8", 1, zeros, ones, *map(float, add),
                  residual_first, ifm2=ifm2)
    assert differ


def silu_words(s_in, zp, s_out, q_zp):
    """silu_zp, silu_q_zp, ka, c, kdsp of the fused SiLU."""
    c = s_in / s_out
    return (int(zp), *(float(f32(v)) for v in (q_zp, -0.329241553 * s_in, c,
                                               895.507801 + np.log2(c))))


SILU = [(0.05, 3, 0.03, -100), (0.0123, 0, 0.0123 / 3, 5), (1 / 3, 100, 0.25, 20)]


@pytest.mark.parametrize("ot", ["i8", "u8"])
@pytest.mark.parametrize("geom", range(len(CONV)))
@pytest.mark.parametrize("k", range(len(SILU)))
def test_conv_q(ot, geom, k):
    ifm, wts, s, (k_opt, c0, c1, c2) = conv_case(False, geom)
    check("npu_qdq_conv_q_a8w8", ifm, wts, ot, s, k_opt, c0, c1, c2, *silu_words(*SILU[k]))


@pytest.mark.parametrize("ot", ["i8", "u8"])
def test_conv_q_every_code(ot):
    """An identity convolution passes every code to the SiLU; ties of the output conversion round
    away from zero (0.5 u with u far in the linear range)."""
    codes = np.arange(256).reshape(1, 256, 1)
    ifm = (codes if ot == "u8" else codes - 128).astype(T[ot][1])
    wts, zero, one = np.ones((1, 1, 1, 1), np.int8), np.zeros(1, f32), np.ones(1, f32)
    for words in [silu_words(*v) for v in SILU] + [silu_words(8.0, 0, 16.0, 0)]:
        check("npu_qdq_conv_q_a8w8", ifm, wts, ot, 1, 0, zero, None, one, *words)
    want = gm.silu_q(np.array([5, 7, 101]), *words, ot)
    assert want.tolist() == [3, 4, 51]


DWC = [(3, 3, 1), (3, 3, 2), (5, 5, 1), (7, 7, 1), (11, 11, 2), (1, 1, 1)]  # kh, kw, stride


ZP_W = {"u8": 128, "i8": -7}


def dwc_case(it, wt, kh, kw, s):
    """ifm, wts, the weight zero point and random c0, c2 of a depthwise convolution."""
    ho, wo, c = 4, 5, 64
    split16 = it in ("i16", "u16")
    ifm = rnd(it, ((ho - 1) * s + kh, (wo - 1) * s + kw, c))
    c2 = (RNG.uniform(1e-6, 4e-6, c) if split16 else RNG.uniform(0.002, 0.02, c)).astype(f32)
    c0 = (RNG.uniform(-2e4, 2e4, c) if split16 else RNG.uniform(-100, 200, c)).astype(f32)
    return ifm, rnd(wt, (kh, kw, c)), ZP_W[wt], c0, c2


@pytest.mark.parametrize("types", [("i8", "i8", "i8"), ("u8", "u8", "u8"), ("i8", "u8", "i8"),
                                   ("i16", "i8", "i16"), ("u16", "u8", "u16")])
@pytest.mark.parametrize("geom", range(len(DWC)))
@pytest.mark.parametrize("actv_sum", [0, 1])
def test_qdq_dwc(types, geom, actv_sum):
    it, wt, ot = types
    ifm, wts, zp_w, c0, c2 = dwc_case(it, wt, *DWC[geom])
    check("npu_qdq_dwc_int16x8" if "16" in it else "npu_qdq_dwc_int8x8", ifm, wts, ot,
          DWC[geom][2], zp_w, actv_sum, c0, c2, *CHAIN_ACTS[geom % len(CHAIN_ACTS)])


@pytest.mark.parametrize("a16", [False, True], ids=["a8w8", "a16w8"])
@pytest.mark.parametrize("s", [1, 2])
@pytest.mark.parametrize("act", range(len(CHAIN_ACTS)))
def test_depthwise_conv_s(a16, s, act):
    """The 3 x 3 fixed-stride entries; each rejects the input width of the other family."""
    it, wt = ("u16", "u8") if a16 else ("i8", "i8")
    ifm, wts, zp_w, c0, c2 = dwc_case(it, wt, 3, 3, s)
    name = f"npu_depthwise_conv_a{16 if a16 else 8}w8_s{s}"
    words = (zp_w, *((1,) if a16 else ()), c0, c2, *CHAIN_ACTS[act])  # a8w8 always applies the sum
    check(name, ifm, wts, it, s, *words)
    other = ifm.astype(np.int8 if a16 else np.uint16)
    assert rejected(name, other, ty(other), wts, ty(wts), OUT, ty(ifm), *map(I64, ifm.shape),
                    *words, nbytes=ifm.nbytes)


@pytest.mark.parametrize("types", [("i8", "i8", "i8"), ("u8", "u8", "u8"), ("i8", "u8", "i8")])
@pytest.mark.parametrize("requant", [(0.4375, 1.5, -20.0, float("inf")), (1.7, -3.25, 0.0, 90.5)])
def test_depthwise_conv_q(types, requant):
    it, wt, ot = types
    ifm, wts, zp_w, c0, c2 = dwc_case(it, wt, 3, 3, 1)
    check("npu_depthwise_conv_q_a8w8_s1", ifm, wts, ot, 1, zp_w, c0, c2, *requant)
    # one rounding of the folded scales is a different kernel
    c1, c0q, lo, hi = requant
    once = gm.depthwise_conv_a8w8_s1(ifm, wts, ot, zp_w, (c0 * f32(c1) + f32(c0q)).astype(f32),
                                     (c2 * f32(c1)).astype(f32), gq.kQdqActClip, lo, hi)
    assert np.any(once != gm.depthwise_conv_q_a8w8_s1(ifm, wts, ot, zp_w, c0, c2, *requant))


@pytest.mark.parametrize("a16", [False, True], ids=["a8w8", "a16w8"])
def test_dwc_clip_after_conversion(a16):
    """CLIP clamps the converted output: a NaN accumulator converts to 0 and is clamped too, a
    fractional bound rounds half to even, and hi wins when lo > hi."""
    it = "i16" if a16 else "i8"
    ifm, wts = np.full((3, 3, 4), 1, T[it][1]), np.ones((3, 3, 4), np.int8)  # the sum is 9
    c0, c2 = np.array([np.nan, 0.0, 0.0, 50.0], f32), np.array([1.0, 1.0, -1.0, 1.0], f32)
    for lo, hi, want in ((3.0, 20.0, [3, 9, 3, 20]), (2.5, 7.5, [2, 8, 2, 8]),
                         (30.0, 20.0, [20] * 4), (-1e9, 1e9, [0, 9, -9, 59])):
        words = (0, 1, c0, c2, gq.kQdqActClip, lo, hi)
        name = "qdq_dwc_int16x8" if a16 else "qdq_dwc_int8x8"
        assert getattr(gm, name)(ifm, wts, it, 1, 1, *words).reshape(-1).tolist() == want
        check("npu_" + name, ifm, wts, it, 1, *words)


# ---- edge values: every window of the ifm and every filter holds one class of edge.CLASSES; the
# float words (c0 / c1 / c2, act0 / act1, slope, add words) take edge.COEFS. Integer outputs, so
# NaN -> 0 and +-inf saturates ([default] float -> int conversion).
CO = NC * NC
ACT_SETS = [(gq.kQdqActNone, 0.0, 0.0), (gq.kQdqActClip, NAN, 100.5), (gq.kQdqActClip, -3.5, INF),
            (gq.kQdqActClip, -INF, INF), (gq.kQdqActLrelu, NAN, 2.0),
            (gq.kQdqActLrelu, INF, -INF), (gq.kQdqActLrelu, -0.0, NAN),
            (gq.kQdqActLrelu, 0.1015625, INF)]


def line_conv(it, wt, kh, kw, ci, co):
    """An ifm of 4 x 4 disjoint windows (stride = window) and the filters, one class in each."""
    ifm = ed.lines(it, (16, kh * kw * ci), 1).reshape(4, 4, kh, kw, ci).transpose(0, 2, 1, 3, 4)
    wts = ed.lines(wt, (kh * kw * ci, co), 0, 1).reshape(kh, kw, ci, co)
    return ifm.reshape(4 * kh, 4 * kw, ci), wts


def line_dwc(it, wt, h, w, kh, kw, c, start=0):
    """ifm and wts of a depthwise convolution, one class per channel in each."""
    return (ed.lines(it, (h * w, c), 0, 0, start).reshape(h, w, c),
            ed.lines(wt, (kh * kw, c), 0, 1).reshape(kh, kw, c))


def edge_conv(split16):
    """ifm, wts and the coefficient base of a 3 x 3 convolution, stride 3, CO outputs."""
    types = ("u16", "u8") if split16 else ("i8", "i8")
    return *line_conv(*types, 3, 3, 16, CO), gg.I16_JOIN if split16 else gg.I8


@pytest.mark.parametrize("split16", [False, True], ids=["int8x8", "int16x8"])
def test_conv_edge(split16):
    ifm, wts, kind = edge_conv(split16)

    def run_check(c0, c1, c2, *act, slope=None):
        check("npu_conv_qdq_int16x8" if split16 else "npu_conv_qdq_int8x8", ifm, wts,
              "i16" if split16 else "u8", 3, int(c1 is not None), c0, c1, c2, *act, slope)

    for which in COEF_SETS:
        c0, c1, c2, _ = coef_cols(CO, which, kind)
        for act in ACT_SETS[:1] + ACT_SETS[4:5]:
            run_check(c0, c1, c2, *act)
        run_check(c0, None, c2, *ACT_SETS[0])
    cols = coef_cols(CO, "c0", kind)[:3]
    for act in ACT_SETS:
        run_check(*cols, *act)
    # PRELU: the slope per channel, the pivot act0
    slope = np.resize(ed.COEFS, CO).astype(f32)
    for a0 in ed.COEFS + [100.0]:
        run_check(*cols, gq.kQdqActPrelu, a0, 0.0, slope=slope)


@pytest.mark.parametrize("split16", [False, True], ids=["int8x8", "int16x8"])
def test_conv_accumulator_wraps(split16):
    """Product sums past 2^31 wrap in the 32-bit accumulators."""
    ifm, wts = line_conv("u16" if split16 else "u8", "i8", 1, 1, WRAP_K, 16)
    check("npu_conv_qdq_int16x8" if split16 else "npu_conv_qdq_int8x8", ifm, wts,
          "i16" if split16 else "i8", 1, 0, np.zeros(16, f32), None, np.full(16, 2.0**-24, f32),
          gq.kQdqActNone, 0.0, 0.0, None)


@pytest.mark.parametrize("split16", [False, True], ids=["a8w8", "a16w8"])
@pytest.mark.parametrize("before", [0, 1])
def test_conv_add_edge(split16, before):
    ifm, wts, kind = edge_conv(split16)
    ifm2 = ed.edge("u16" if split16 else "i8", (4, 4, CO))

    def run_check(cols, act, add=(1.0, 0.375, -12.5)):
        if add_act_ok(split16, act[0], before):
            check("npu_qdq_conv_add_a16w8" if split16 else "npu_qdq_conv_add_a8w8", ifm, wts,
                  "i16" if split16 else "u8", 3, 1, *cols[:3], *add, before, *act, ifm2=ifm2)

    base = coef_cols(CO, "c0", kind)
    for add in word_sets(1.0, 0.375, -12.5):
        run_check(base, (gq.kQdqActLrelu, 0.1015625, -3.59375) if before else ACT_SETS[0], add)
    for which in COEF_SETS:
        cols = coef_cols(CO, which, kind)
        for act in ACT_SETS[:1] + ACT_SETS[4:5]:
            run_check(cols, act)
    for act in ACT_SETS:
        run_check(base, act)


@pytest.mark.parametrize("ot", ["i8", "u8"])
def test_conv_q_edge(ot):
    """Edge values in each word of the convolution and of the SiLU."""
    ifm, wts, kind = edge_conv(False)
    zp, *base = silu_words(*SILU[0])
    for which in COEF_SETS:
        c0, c1, c2, _ = coef_cols(CO, which, kind)
        for c1_ in (c1, None):
            check("npu_qdq_conv_q_a8w8", ifm, wts, ot, 3, int(c1_ is not None), c0, c1_, c2, zp,
                  *base)
    c0, c1, c2 = coef_cols(CO, "c0", kind)[:3]
    for k in range(4):
        for i, v in enumerate(ed.COEFS):
            words = base[:k] + [v] + base[k + 1:]
            check("npu_qdq_conv_q_a8w8", ifm, wts, ot, 3, 1, c0, c1, c2,
                  (zp, 0, 127)[i % 3], *words)


@pytest.mark.parametrize("ot", ["i8", "u8"])
def test_conv_q_add_edge(ot):
    ifm, wts, kind = edge_conv(False)
    ifm2 = ed.edge(ot, (4, 4, CO))
    base = (0.625, 0.375, 3.5)
    cases = [("c0", add) for add in word_sets(*base)] + [(which, base) for which in COEF_SETS]
    for which, add in cases:
        c0, _, c2, _ = coef_cols(CO, which, kind)
        for residual_first in (0, 1):
            check("npu_qdq_conv_q_add_a8w8", ifm, wts, ot, 3, c0, c2, *add, residual_first,
                  ifm2=ifm2)


@pytest.mark.parametrize("types", [("i8", "i8", "i8"), ("u8", "u8", "u8"), ("i16", "i8", "i16"),
                                   ("u16", "u8", "u16")])
@pytest.mark.parametrize("actv_sum", [0, 1])
def test_qdq_dwc_edge(types, actv_sum):
    it, wt, ot = types
    ifm, wts = line_dwc(it, wt, 4, 4, 3, 3, CO)
    kind = gg.I16_JOIN if "16" in it else gg.I8
    cases = [(which, act) for which in COEF_SETS
             for act in (ACT_SETS[0], (gq.kQdqActLrelu, 0.1015625, -3.59375))]
    for which, act in cases + [("c0", act) for act in ACT_SETS]:
        c0, _, c2, _ = coef_cols(CO, which, kind)
        check("npu_qdq_dwc_int16x8" if "16" in it else "npu_qdq_dwc_int8x8", ifm, wts, ot, 1,
              ZP_W[wt], actv_sum, c0, c2, *act)


@pytest.mark.parametrize("a16", [False, True], ids=["a8w8", "a16w8"])
@pytest.mark.parametrize("s", [1, 2])
def test_depthwise_conv_s_edge(a16, s):
    it, wt = ("u16", "u8") if a16 else ("i8", "i8")
    ifm, wts = line_dwc(it, wt, 3 + s, 3 + s, 3, 3, CO)
    for which in COEF_SETS:
        c0, _, c2, _ = coef_cols(CO, which, gg.I16_JOIN if a16 else gg.I8)
        for act in ACT_SETS[:1] + ACT_SETS[4:7]:
            check(f"npu_depthwise_conv_a{16 if a16 else 8}w8_s{s}", ifm, wts, it, s, ZP_W[wt],
                  *((1,) if a16 else ()), c0, c2, *act)


@pytest.mark.parametrize("types", [("i8", "i8", "i8"), ("u8", "u8", "u8")])
def test_depthwise_conv_q_edge(types):
    it, wt, ot = types
    ifm, wts = line_dwc(it, wt, 4, 4, 3, 3, CO)
    base = [0.4375, 1.5, -20.0, 90.5]
    cases = [(which, base) for which in COEF_SETS]
    cases += [("c0", base[:k] + [v] + base[k + 1:]) for k in range(4) for v in ed.COEFS]
    for which, words in cases:
        c0, _, c2, _ = coef_cols(CO, which, gg.I8)
        check("npu_depthwise_conv_q_a8w8_s1", ifm, wts, ot, 1, ZP_W[wt], c0, c2, *words)


def test_bad_args():
    h = w = 5
    ci = co = 8
    c = np.ones(co, f32)
    for split16 in (False, True):
        it, ot, ot_bad = ("i16", "i16", "i8") if split16 else ("i8", "i8", "i16")
        name = "npu_conv_qdq_int16x8" if split16 else "npu_conv_qdq_int8x8"
        ifm, wts = rnd(it, (h, w, ci)), rnd("i8", (3, 3, ci, co))
        ok = dict(ot=ot, k=3, s=1, k_opt=0, c1=c, act=gq.kQdqActNone, slope=None)
        for d in (dict(ot=ot_bad), dict(s=0), dict(k=6), dict(k_opt=2), dict(k_opt=1, c1=None),
                  dict(k=2, k_opt=1), dict(act=gq.kQdqActGelu), dict(act=1),
                  dict(act=gq.kQdqActPrelu), dict(slope=c)):
            p = {**ok, **d}
            assert rejected(name, ifm, T[it][0], wts, NPU_I8, OUT, T[p["ot"]][0], I64(h), I64(w),
                            I64(ci), I64(p["k"]), I64(p["k"]), I64(co), p["s"], p["s"], p["k_opt"],
                            c, p["c1"], c, p["act"], 0.0, 0.0, p["slope"], nbytes=1024), (name, d)
        assert raw_rc(name, None, T[it][0], None, NPU_I8, None, T[ot][0], I64(h), I64(w), I64(ci),
                      I64(3), I64(3), I64(co), 1, 1, 0, None, None, None, 0, 0.0, 0.0, None) == -1
        # conv + add: ifm2 / out width, CLIP before the add, CLIP on 16 bits, act_before_add 2
        add = "npu_qdq_conv_add_a16w8" if split16 else "npu_qdq_conv_add_a8w8"
        ifm2 = rnd(it, (3, 3, co))
        ok = dict(i2t=it, ot=ot, before=0, act=gq.kQdqActNone)
        bads = [dict(i2t=ot_bad), dict(ot=ot_bad), dict(before=1, act=gq.kQdqActNone),
                dict(before=1, act=gq.kQdqActClip), dict(before=2, act=gq.kQdqActLrelu),
                dict(act=gq.kQdqActPrelu)] + ([dict(act=gq.kQdqActClip)] if split16 else [])
        for d in bads:
            p = {**ok, **d}
            assert rejected(add, ifm, T[it][0], wts, NPU_I8, ifm2, T[p["i2t"]][0], OUT,
                            T[p["ot"]][0], I64(h), I64(w), I64(ci), I64(3), I64(3), I64(co), 1, 1,
                            0, c, c, c, 1.0, 1.0, 0.0, p["before"], p["act"], 0.0, 0.0,
                            nbytes=1024), (add, d)
        # depthwise: out width, zp_w outside the weight range, actv_sum 2, GELU
        dw, dwts = rnd(it, (h, w, co)), rnd("i8", (3, 3, co))
        name = "npu_qdq_dwc_int16x8" if split16 else "npu_qdq_dwc_int8x8"
        for wt, o, zp, asum, act in ((NPU_I8, ot_bad, 0, 1, 0), (NPU_I8, ot, 128, 1, 0),
                                     (NPU_U8, ot, -1, 1, 0), (NPU_U8, ot, 256, 1, 0),
                                     (NPU_I8, ot, 0, 2, 0), (NPU_I8, ot, 0, 1, gq.kQdqActGelu)):
            assert rejected(name, dw, T[it][0], dwts, wt, OUT, T[o][0], I64(h), I64(w),
                            I64(co), I64(3), I64(3), 1, 1, zp, asum, c, c, act, 0.0, 0.0,
                            nbytes=1024)
        for s_ in (1, 2):
            name = f"npu_depthwise_conv_a{16 if split16 else 8}w8_s{s_}"
            sums = (1,) if split16 else ()
            assert rejected(name, dw, T[it][0], dwts, NPU_I8, OUT, T[ot_bad][0], I64(h),
                            I64(w), I64(co), 0, *sums, c, c, 0, 0.0, 0.0, nbytes=1024)
            assert rejected(name, dw, T[it][0], dwts, NPU_U8, OUT, T[ot][0], I64(h),
                            I64(w), I64(co), 300, *sums, c, c, 0, 0.0, 0.0, nbytes=1024)
    # requantize + add: 16-bit ifm2 / out, null ifm2, residual_first outside 0 / 1
    ifm, wts, i2 = rnd("i8", (h, w, ci)), rnd("i8", (3, 3, ci, co)), rnd("i8", (3, 3, co))
    for r, i2t, o, first in ((rnd("i16", (3, 3, co)), NPU_I16, NPU_I8, 0), (i2, NPU_I8, NPU_I16, 0),
                             (None, NPU_I8, NPU_I8, 0), (i2, NPU_I8, NPU_I8, 2),
                             (i2, NPU_I8, NPU_I8, -1)):
        assert rejected("npu_qdq_conv_q_add_a8w8", ifm, NPU_I8, wts, NPU_I8, r, i2t, OUT, o, I64(h),
                        I64(w), I64(ci), I64(3), I64(3), I64(co), 1, 1, c, c, 1.0, 1.0, 0.0, first,
                        nbytes=1024)
    # requantize + SiLU: out width, k_opt without c1, silu_zp outside the out_type range
    for o, k_opt, zp in ((NPU_I16, 0, 0), (NPU_I8, 1, 0), (NPU_I8, 2, 0), (NPU_I8, 0, 128),
                         (NPU_I8, 0, -129), (NPU_U8, 0, -1), (NPU_U8, 0, 256)):
        assert rejected("npu_qdq_conv_q_a8w8", ifm, NPU_I8, wts, NPU_I8, OUT, o, I64(h), I64(w),
                        I64(ci), I64(3), I64(3), I64(co), 1, 1, k_opt, c, None, c, zp, 0.0, 1.0,
                        1.0, 1.0, nbytes=1024), (o, k_opt, zp)
    # depthwise + second quantization: 16-bit types, zp_w outside the weight range
    dw, dwts = rnd("i8", (h, w, co)), rnd("i8", (3, 3, co))
    for i, wt, o, zp in ((NPU_I16, NPU_I8, NPU_I8, 0), (NPU_I8, NPU_I8, NPU_I16, 0),
                         (NPU_I8, NPU_I16, NPU_I8, 0), (NPU_I8, NPU_I8, NPU_I8, 128),
                         (NPU_I8, NPU_U8, NPU_I8, -1)):
        assert rejected("npu_depthwise_conv_q_a8w8_s1", dw, i, dwts, wt, OUT, o, I64(h), I64(w),
                        I64(co), zp, c, c, 1.0, 0.0, 0.0, 1.0, nbytes=1024), (i, wt, o, zp)
    _sizes()


def _sizes():
    """H or W = 0 is an empty output: 0 without a launch once every other argument is valid;
    negative sizes, 0 < H < Kh, an output size past int64 and null required pointers stay -1,
    also when empty."""
    p, c = np.zeros(64, np.uint8), np.ones(8, f32)

    def call(name, ifm=p, out=p, c0=c, h=0, w=5):
        it, ot = (NPU_I16, NPU_I16) if "16" in name else (NPU_I8, NPU_I8)
        hw = (I64(h), I64(w))
        if name.startswith("npu_conv_qdq"):
            args = (ifm, it, p, NPU_I8, out, ot, *hw, I64(8), I64(3), I64(3), I64(8), 1, 1, 0, c0,
                    None, c, 0, 0.0, 0.0, None)
        elif name == "npu_qdq_conv_q_a8w8":
            args = (ifm, it, p, NPU_I8, out, ot, *hw, I64(8), I64(3), I64(3), I64(8), 1, 1, 0, c0,
                    None, c, 0, 0.0, 1.0, 1.0, 1.0)
        elif name == "npu_depthwise_conv_q_a8w8_s1":
            args = (ifm, it, p, NPU_I8, out, ot, *hw, I64(8), 0, c0, c, 1.0, 0.0, 0.0, 1.0)
        elif name == "npu_qdq_conv_q_add_a8w8":
            args = (ifm, it, p, NPU_I8, p, it, out, ot, *hw, I64(8), I64(3), I64(3), I64(8), 1, 1,
                    c0, c, 1.0, 1.0, 0.0, 0)
        elif "conv_add" in name:
            args = (ifm, it, p, NPU_I8, p, it, out, ot, *hw, I64(8), I64(3), I64(3), I64(8), 1, 1,
                    0, c0, None, c, 1.0, 1.0, 0.0, 0, 0, 0.0, 0.0)
        elif "dwc" in name:
            args = (ifm, it, p, NPU_I8, out, ot, *hw, I64(8), I64(3), I64(3), 1, 1, 0, 1, c0, c, 0,
                    0.0, 0.0)
        else:
            sums = (1,) if "a16" in name else ()
            args = (ifm, it, p, NPU_I8, out, ot, *hw, I64(8), 0, *sums, c0, c, 0, 0.0, 0.0)
        return raw_rc(name, *args)

    for name in ("npu_conv_qdq_int8x8", "npu_conv_qdq_int16x8", "npu_qdq_conv_add_a8w8",
                 "npu_qdq_conv_add_a16w8", "npu_qdq_conv_q_add_a8w8", "npu_qdq_dwc_int8x8",
                 "npu_qdq_dwc_int16x8", "npu_depthwise_conv_a8w8_s1", "npu_depthwise_conv_a8w8_s2",
                 "npu_depthwise_conv_a16w8_s1", "npu_depthwise_conv_a16w8_s2",
                 "npu_qdq_conv_q_a8w8", "npu_depthwise_conv_q_a8w8_s1"):
        assert call(name) == 0, name
        assert call(name, h=5, w=0) == 0, name
        assert call(name, h=-1, w=5) == -1, name
        assert call(name, h=5, w=-1) == -1, name
        assert call(name, h=2, w=5) == -1, name
        assert call(name, h=2, w=0) == 0, name
        assert call(name, h=2**32 + 2, w=2**32 + 2) == -1, name
        assert call(name, ifm=None) == -1, name
        assert call(name, out=None) == -1, name
        assert call(name, c0=None) == -1, name

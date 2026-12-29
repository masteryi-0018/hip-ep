# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The xint8 convolution entry points against golden_xint8_conv.py, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_xint8_conv as gx
from golden_conv import conv_int
from golden_int_round import Rnd, int_range, shift_round
from golden_mac import fma_q
from golden_qdq_conv import dilate
from golden_act import hw_gelu_f32
from npu import I64, NPU_F32, NPU_I8, NPU_I16, NPU_I32, NPU_U8, NPU_U16, OUT, raw_rc
from test_golden_qdq_conv import SILU, line_conv, line_dwc, silu_words
from test_golden_qdq_gemm import WRAP_K
from testing import assert_same, rand_ints
from testing import call_n as run

RNG = np.random.default_rng(2031)
T = {np.int8: NPU_I8, np.uint8: NPU_U8, np.int16: NPU_I16, np.int32: NPU_I32}


def bias_type(bias):
    """The type argument of an optional bias."""
    return NPU_I16 if bias is None else T[bias.dtype.type]


def ties(a, shift):
    """Fraction of accumulators exactly halfway between two outputs."""
    return float(np.mean((np.asarray(a, np.int64) & ((1 << shift) - 1)) == (1 << (shift - 1))))


GEOM = [(3, 3, 1), (3, 3, 2), (1, 1, 1), (5, 5, 1), (7, 7, 2), (2, 4, 1)]  # kh, kw, stride
ACT = [  # out dtype, max_value, activation
    (np.int8, 0, 0), (np.uint8, 127, 2), (np.uint8, 37, 1), (np.int8, 0, 3)]
NO_GELU = (0.0, 0.0, 0.0) + (0,) * 8
# xgelu words: up_path, rnd_id, a_shift, b_shift, q4_shift, r_shift, K, P
XGELU = [(1, 1, 1, 1, 3, 0, 20, 5), (0, 2, 0, 2, 4, 1, 37, 9), (1, 0, 2, 0, 5, 0, 12, 3)]


PINNED = ("npu_xint8_conv_pin_buffer", "npu_xint8_conv_pin_stream")


def same_at(got, want, what):
    try:
        assert_same(got, want)
    except AssertionError as e:
        raise AssertionError(f"{what}: {e}") from None


def check(name, ifm, wts, bias, out_dt, s, *words, gelu=()):
    """A conv, pinned, depthwise or qxint8 entry against its model, stride s in both directions;
    words: what follows the strides (gelu: the 11 GeLU words of the entries that chain it)."""
    want = getattr(gx, name[len("npu_"):])(ifm, wts, bias, out_dt, s, s, *words,
                                           *((gelu,) if gelu else ()))
    qx = name.startswith("npu_qxint8_conv")
    ifm_type, b_type = ((T[ifm.dtype.type],), (bias_type(bias),)) if qx else ((), ())
    if name == "npu_qxint8_conv_pool2x2":  # int16 biases only
        b_type = ()
    got = run(name, ifm, *ifm_type, wts, bias, *b_type, OUT, T[out_dt],
              *map(I64, ifm.shape + wts.shape[:2] + wts.shape[3:]), s, s, *words, *gelu,
              n=want.size, dt=out_dt)
    same_at(got, want, (name, out_dt.__name__, bias is None, *words))
    return want


def check_dwc7x7(ifm, wts, bias, out_dt, *words):
    want = gx.xint8_dwc7x7_s1(ifm, wts, bias, out_dt, *words)
    got = run("npu_xint8_dwc7x7_s1", ifm, wts, bias, OUT, T[out_dt], *map(I64, ifm.shape), *words,
              n=want.size, dt=out_dt)
    same_at(got, want, words)


def check_dwc_pw(ifm, dw, db, pw, pb, s, *words):
    want = gx.xint8_dwc3x3_conv1x1_fused(ifm, dw, db, pw, pb, s, s, *words)
    got = run("npu_xint8_dwc3x3_conv1x1_fused", ifm, dw, db, pw, pb, bias_type(pb), OUT,
              *map(I64, (*ifm.shape, 3, 3, pw.shape[1])), s, s, *words, n=want.size, dt=np.int8)
    same_at(got, want, words)


def check_add(ifm, ifm2, wts, bias, s, *words, x0=None):
    """npu_xint8_conv_add, or with x0 npu_xint8_conv_add_mac."""
    name = "xint8_conv_add" if x0 is None else "xint8_conv_add_mac"
    third = () if x0 is None else (x0,)
    b_type = (bias_type(bias),) if x0 is None else ()
    want = getattr(gx, name)(ifm, ifm2, wts, bias, *third, s, s, *words)
    got = run("npu_" + name, ifm, ifm2, wts, bias, *b_type, *third, OUT,
              *map(I64, (*ifm.shape, *wts.shape[:2], wts.shape[3])), s, s, *words, n=want.size,
              dt=np.int8)
    same_at(got, want, (name, *words))


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("act", range(len(ACT)))
def test_conv(geom, act):
    kh, kw, s = geom
    h, w, ci, co = 9 + kh, 8 + kw, 24, 16
    ifm = rand_ints(RNG, np.int8, (h, w, ci), -40, 40)
    wts = rand_ints(RNG, np.int8, (kh, kw, ci, co), -6, 6)
    bias = rand_ints(RNG, np.int16, (co,), -3000, 3000)
    out_dt, mx, a = ACT[act]
    for shift_bias, shift_out, alpha, slp in ((2, 5, 6553, 5), (0, 3, 26214, 2), (1, 0, 32767, -1)):
        check("npu_xint8_conv", ifm, wts, bias, out_dt, s, alpha, mx, shift_bias, slp, shift_out, a,
              gelu=NO_GELU)
        if a != 3:  # the pinned kernels have no LeakyReLU
            for name in PINNED:
                check(name, ifm, wts, bias, out_dt, s, mx, shift_bias, shift_out, a, gelu=NO_GELU)
    if a == 0:
        assert ties(conv_int(ifm, wts, s, s) + bias.astype(np.int64) * 4, 5) > 0.01


def test_conv_dilated():
    """The zero-inserted weights of a dilated convolution, wider than the kernels' 15 taps."""
    ifm = rand_ints(RNG, np.int8, (5, 80, 16), -40, 40)
    wts = rand_ints(RNG, np.int8, (3, 3, 16, 8), -6, 6)
    bias = rand_ints(RNG, np.int16, (8,), -300, 300)
    check("npu_xint8_conv", ifm, dilate(wts, 2, 36), bias, np.int8, 1, 0, 0, 2, 0, 5, 0,
          gelu=NO_GELU)


def test_relu_clamps_the_srs_result():
    """ReLU / ReLU6 clamp after the SRS: a left shift past max_value gives max_value, and an int8
    output below a clamp word read as negative (200 -> -56) still clamps."""
    wts = np.ones((1, 1, 1, 1), np.int8)
    for a, shift_out, mx, out_dt, want in (
            (19, -1, 37, np.int8, 37), (19, -1, 37, np.uint8, 37), (18, -1, 37, np.uint8, 36),
            (19, 64, 200, np.int8, -56), (-128, 0, 200, np.int8, -128), (19, 127, 0, np.uint8, 0)):
        ifm = np.full((1, 1, 1), a, np.int8)
        for act in (1, 2):
            res = [check("npu_xint8_conv", ifm, wts, None, out_dt, 1, 0, mx, 0, 0, shift_out, act,
                         gelu=NO_GELU),
                   check("npu_xint8_depthwise_conv", ifm, wts[..., 0], None, out_dt, 1, 0, shift_out,
                         mx, act)]
            res += [check(name, ifm, wts, None, out_dt, 1, mx, 0, shift_out, act, gelu=NO_GELU)
                    for name in PINNED]
            assert [int(x.item()) for x in res] == [want] * 4


@pytest.mark.parametrize("act", [6, 10])
@pytest.mark.parametrize("k", range(3))
def test_conv_gelu(act, k):
    """The GeLU chains: the int8 conv result through the GeLU kernel."""
    import golden_gelu as gg
    kh, kw, s = 3, 3, 1
    h, w, ci, co = 10, 9, 16, 32
    ifm = rand_ints(RNG, np.int8, (h, w, ci), -40, 40)
    wts = rand_ints(RNG, np.int8, (kh, kw, ci, co), -6, 6)
    bias = rand_ints(RNG, np.int16, (co,), -3000, 3000)
    sc = (0.05, 0.0123, 1 / 3)[k]
    ka, c, kdsp = (float(v) for v in gg.qdq_gelu_coeffs(sc, 0, sc / 2, 0)[2:])
    gelu = (ka, c, kdsp) + XGELU[k]
    want = check("npu_xint8_conv", ifm, wts, bias, np.int8, s, 0, 0, 1, 0, 6, act, gelu=gelu)
    for name in PINNED:
        check(name, ifm, wts, bias, np.int8, s, 0, 1, 6, act, gelu=gelu)
    plain = gx.xint8_conv(ifm, wts, bias, np.int8, s, s, 0, 0, 1, 0, 6, 0)
    assert np.any(plain != want)


@pytest.mark.parametrize("act", [0, 10])
def test_conv1x1(act):
    h, w = 7, 9
    for ci, name in ((64, "npu_xint8_conv1x1ci64co64"), (96, "npu_spec_xint8_conv")):
        if act and ci == 64:
            continue
        ifm = rand_ints(RNG, np.int8, (h, w, ci), -40, 40)
        wts = rand_ints(RNG, np.int8, (ci, 64), -6, 6)
        bias = rand_ints(RNG, np.int16, (64,), -3000, 3000)
        for shift_bias, shift_out in ((2, 5), (0, 3), (1, 0)):
            head = (ifm, wts, bias, OUT, I64(h), I64(w), I64(ci), I64(64), shift_bias, shift_out)
            if ci == 64:
                got = run(name, *head, n=h * w * 64, dt=np.int8)
                want = gx.xint8_conv1x1ci64co64(ifm, wts, bias, shift_bias, shift_out)
            else:
                got = run(name, *head, act, *XGELU[0], n=h * w * 64, dt=np.int8)
                want = gx.spec_xint8_conv(ifm, wts, bias, shift_bias, shift_out, act, XGELU[0])
            assert_same(got, want)


DWC_OUT = [np.int8, np.uint8]


@pytest.mark.parametrize("out_dt", DWC_OUT)
@pytest.mark.parametrize("geom", GEOM + [(7, 7, 1)])
@pytest.mark.parametrize("mx,act", [(0, 0), (37, 2), (127, 1)])
def test_depthwise(out_dt, geom, mx, act):
    """The 7 x 7 stride 1 geometry also runs the kernel of that size, which rounds half away."""
    kh, kw, s = geom
    h, w, c = 9 + kh, 10 + kw, 64
    ifm = rand_ints(RNG, np.int8, (h, w, c), -40, 40)
    wts = rand_ints(RNG, np.int8, (kh, kw, c), -6, 6)
    bias = rand_ints(RNG, np.int16, (c,), -2000, 2000)
    for shift_bias, shift_out in ((1, 3), (0, 1), (3, 6)):
        check("npu_xint8_depthwise_conv", ifm, wts, bias, out_dt, s, shift_bias, shift_out, mx, act)
        if geom == (7, 7, 1):
            check_dwc7x7(ifm, wts, bias, out_dt, shift_bias, shift_out, mx, act)


@pytest.mark.parametrize("ci,co,s", [(64, 64, 1), (128, 64, 1), (64, 32, 2)])
def test_dwc_pw(ci, co, s):
    h, w = 10, 18
    ifm = rand_ints(RNG, np.int8, (h, w, ci), -16, 15)
    dw, pw = rand_ints(RNG, np.int8, (3, 3, ci), -4, 3), rand_ints(RNG, np.int8, (ci, co), -4, 3)
    for dt in (np.int16, np.int32):  # int32 biases are not shifted
        db, pb = rand_ints(RNG, dt, (ci,), -64, 63), rand_ints(RNG, dt, (co,), -64, 63)
        db[0], pb[-1] = np.iinfo(dt).max, np.iinfo(dt).min
        for a, b, c, d in ((0, 2, 0, 4), (1, 0, 0, 1), (0, 3, 2, 6)):
            check_dwc_pw(ifm, dw, db, pw, pb, s, a, b, c, 0, d, 0.0, 0)
            for alpha in (0.3, -0.859, 0.0, 1.0):  # LReLU: its own output shift
                check_dwc_pw(ifm, dw, db, pw, pb, s, a, b, c, d, 9, alpha, 3)


ADD = [  # has_conv_output_q, shift_in, shift_in1, shift_out, max_value, activation,
    # shift_lrelu_neg, shift_lrelu_pos, shift_res
    (1, 3, 3, 4, 0, 0, 0, 0, 0),
    (2, 0, 0, 2, 0, 0, 0, 0, 0),
    (0, 0, 2, 4, 0, 0, 0, 0, 0),  # conv_add: no intermediate Q
    (0, 0, 3, 3, 23, 2, 0, 0, 0),
    (1, 2, 4, 4, 127, 1, 0, 0, 0),
    (1, 3, 3, 3, 23, 2, 0, 0, 0),
    (0, 0, 1, 14, 0, 3, 4, 2, 1),  # lrelu
    (0, 1, 0, 12, 0, 3, 2, -2, 1),
]


@pytest.mark.parametrize("cfg", range(len(ADD)))
@pytest.mark.parametrize("geom", [(3, 3, 1), (1, 1, 1), (3, 3, 2)])
def test_conv_add(cfg, geom):
    """Configurations without activation and with an intermediate Q also run the mac kernel."""
    q, sin, sin1, so, mx, act, sln, slp, sres = ADD[cfg]
    kh, kw, s = geom
    h, w, ci, co = 8 + kh, 8 + kw, 32, 16
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    ifm = rand_ints(RNG, np.int8, (h, w, ci), -25, 25)
    wts = rand_ints(RNG, np.int8, (kh, kw, ci, co), -5, 5)
    bias = rand_ints(RNG, np.int16, (co,), -400, 400)
    ifm2 = rand_ints(RNG, np.int8, (ho, wo, co), -32, 32)
    check_add(ifm, ifm2, wts, bias, s, 6553, mx, 1, slp, sln, so, sin, sin1, sres, q, act)
    if not act and q:
        check_add(ifm, ifm2, wts, bias, s, 1, so, sin, sin1, 3, 2, 2,
                  x0=rand_ints(RNG, np.int8, (ho, wo, co)))


@pytest.mark.parametrize("q,act", [(1, 0), (2, 0), (1, 2), (2, 2)])
def test_conv_add_bias32(q, act):
    """An int32 bias is in accumulator units: shift_bias does not apply, and the low bits and the
    range beyond int16 << shift_bias reach the accumulator."""
    ifm = rand_ints(RNG, np.int8, (6, 7, 32), -25, 25)
    wts = rand_ints(RNG, np.int8, (3, 3, 32, 16), -5, 5)
    ifm2 = rand_ints(RNG, np.int8, (4, 5, 16), -32, 32)
    bias = rand_ints(RNG, np.int32, (16,), -1500, 1500)
    bias[:4] = [2**20 + 12345, -2**20 - 12345, 2**31 - 1, -2**31]
    for shift_bias in (0, 3):
        check_add(ifm, ifm2, wts, bias, 1, 0, 100, shift_bias, 0, 0, 5, 4, 3, 0, q, act)


def qx_args(lrelu_alpha, max_value, shift_bias, shift, zp, act, scale=0.0, inv=0.0):
    """npu_qxint8_conv words for one output shift: shift_lrelu_pos = shift_out = shift and
    output_zero_point_acc = zp * 2^shift."""
    with np.errstate(over="ignore"):
        ozpa = float(np.float32(np.ldexp(np.float64(zp), shift)))
    return (float(np.float32(lrelu_alpha)), max_value & 0xFF, shift_bias, shift, shift,
            float(scale), float(inv), zp, ozpa, act)


@pytest.mark.parametrize("ifm_dt", [np.int8, np.uint8])
@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
@pytest.mark.parametrize("geom", [(3, 3, 1), (1, 1, 1), (3, 3, 2)])
def test_qxint8(ifm_dt, out_dt, act, geom):
    kh, kw, s = geom
    h, w, ci, co = 8 + kh, 9 + kw, 32, 16
    ifm, wts = rand_ints(RNG, ifm_dt, (h, w, ci)), rand_ints(RNG, np.int8, (kh, kw, ci, co), -20, 20)
    bias = rand_ints(RNG, np.int16, (co,), -2000, 2000)
    lo, hi = int_range(gx._t(out_dt))
    zp = (lo + hi) // 2 + 3
    mx = hi if act != 2 else zp + 40
    bias32 = rand_ints(RNG, np.int32, (co,), -20000, 20000)
    bias32[:2] = 2**20 + 12345, -2**20 - 12345
    for b in (bias, bias32):
        for bias_shift, shift in ((3, 7), (0, 4), (5, 9)):
            # 0.3 is no multiple of 2^-16; the slope may be negative
            for alpha in (0.1, 0.3, -0.859, -1.0) if act == 3 else (0.0,):
                check("npu_qxint8_conv", ifm, wts, b, out_dt, s,
                      *qx_args(alpha, mx, bias_shift, shift, zp, act))


@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
@pytest.mark.parametrize("scale", [0.05, 0.0123, 1 / 3])
def test_qxint8_gelu(out_dt, scale):
    """activation 6: GeLU on the dequantized conv output, then mul and add (two roundings)."""
    kh, kw, s = 3, 3, 1
    h, w, ci, co = 8 + kh, 9 + kw, 32, 16
    ifm, wts = rand_ints(RNG, np.int8, (h, w, ci)), rand_ints(RNG, np.int8, (kh, kw, ci, co), -20, 20)
    bias = rand_ints(RNG, np.int16, (co,), -2000, 2000)
    lo, hi = int_range(gx._t(out_dt))
    zp = (lo + hi) // 2 + 3
    check("npu_qxint8_conv", ifm, wts, bias, out_dt, s,
          *qx_args(0, hi, 3, 7, zp, 6, np.float32(scale), np.float32(1.0 / scale)))


# (s_out, zp_out, conv output) where gelu * fp32(1 / s) + zp rounded twice and
# rounded once (one fma) quantize differently
GELU_Q_TIES = [(0.0018063593000510066, -84, 96), (0.0018000708444210996, -108, 84),
               (0.0034921921812486236, -71, 123), (0.004277373667325061, -66, 10)]


@pytest.mark.parametrize("scale,zp,r", GELU_Q_TIES)
def test_qxint8_gelu_two_roundings(scale, zp, r):
    """A 1x1 conv with weight 1 feeds r into the GeLU; mul then add, two roundings."""
    ifm = np.full((1, 1, 1), r, np.int8)
    wts = np.ones((1, 1, 1, 1), np.int8)
    args = qx_args(0, 127, 0, 0, zp, 6, np.float32(scale), np.float32(1.0 / scale))
    want = check("npu_qxint8_conv", ifm, wts, None, np.int8, 1, *args)
    real = np.float32((np.float32(r) - np.float32(zp)) * np.float32(scale))
    fused = fma_q(hw_gelu_f32(np.array([real], np.float32)), np.float32(1.0 / scale), np.float32(zp))
    assert int(np.rint(np.float64(fused[0]))) != int(want.reshape(-1)[0])   # the data separates the two


@pytest.mark.parametrize("ifm_dt", [np.int8, np.uint8])
@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
@pytest.mark.parametrize("geom", [(3, 3, 1), (1, 1, 1), (3, 3, 2)])
def test_qxint8_conv_q_and_pool(ifm_dt, out_dt, geom):
    """The conv output through the fused SiLU, and through ReLU + 2 x 2 max pool."""
    kh, kw, s = geom
    h, w, ci, co = 7 * s + kh, 9 * s + kw, 32, 16   # 8 x 10 outputs
    ifm = rand_ints(RNG, ifm_dt, (h, w, ci))
    wts = rand_ints(RNG, np.int8, (kh, kw, ci, co), -20, 20)
    bias = rand_ints(RNG, np.int16, (co,), -2000, 2000)
    lo, hi = int_range(gx._t(out_dt))
    for bias_shift, shift in ((3, 9), (0, 7), (5, 11)):
        for b in (bias, bias.astype(np.int32) * 5 + 1, None):
            for v in SILU:
                check("npu_qxint8_conv_q", ifm, wts, b, out_dt, s, bias_shift, shift,
                      *silu_words(*v))
        for zp in (lo, (lo + hi) // 2 + 3, hi):
            for b in (bias, None):
                check("npu_qxint8_conv_pool2x2", ifm, wts, b, out_dt, s, bias_shift, shift, zp)


def check_subpixel(dense, case, mid_dt, out_dt, *shifts, biases=True):
    ifm, wts, bias, pw_wts, pw_bias = case
    if not biases:
        bias = pw_bias = None
    name = "qxint8_conv_subpixel_dense_pm" if dense else "qxint8_conv_subpixel_pm"
    want = getattr(gx, name)(ifm, wts, bias, mid_dt, pw_wts, pw_bias, out_dt, *shifts)
    got = run("npu_" + name, ifm, T[ifm.dtype.type], wts, bias, T[mid_dt], pw_wts, pw_bias, OUT,
              T[out_dt], *map(I64, ifm.shape[:2]), *shifts, n=want.size, dt=out_dt)
    same_at(got, want, (name, mid_dt.__name__, out_dt.__name__, *shifts))
    return want


@pytest.mark.parametrize("dense", [False, True], ids=["pm", "dense_pm"])
@pytest.mark.parametrize("types", [(a, b, c) for a in DWC_OUT for b in DWC_OUT for c in DWC_OUT])
def test_subpixel(dense, types):
    ifm_dt, mid_dt, out_dt = types

    def small(dt, shape):
        lim = 20 if dt == np.int8 else 2000
        return rand_ints(RNG, dt, shape, *(() if dt == np.uint8 else (-lim, lim)))
    case = (small(ifm_dt, (7 + dense, 8 + dense, 32)), small(np.int8, (2, 2, 32, 128)),
            small(np.int16, (128,)), small(np.int8, (128, 16) if dense else (2, 64, 8)),
            small(np.int16, (16,)))
    for shifts in ((0, 5, 0, 4), (2, 6, 1, 4), (1, 10, 1, 3)):
        for biases in (True, False):
            want = check_subpixel(dense, case, mid_dt, out_dt, *shifts, biases=biases)
            assert np.unique(want).size > 20


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("q", [1, 2])
def test_add_distill(bias, q):
    for shifts in (((0, 7), (1, 6), (2, 7)), ((3, 5), (0, 8), (1, 7))):
        for tail in ((1, 7, 7, 6), (0, 8, 9, 1), (2, 3, 6, 5)):
            check_distill(*distill_case(), shifts, *tail, q, biases=bias)


def distill_case():
    """x0, r1, r2, c4, the weights and biases of the three stages, wts, bias."""
    def wts(shape):
        return rand_ints(RNG, np.int8, shape, -16, 16)

    def bias(n):
        return rand_ints(RNG, np.int16, (n,), -256, 256)
    return ([rand_ints(RNG, np.int8, (5, 6, c)) for c in (64, 64, 64, 32)],
            [wts((64, 32)) for _ in range(3)], [bias(32) for _ in range(3)], wts((128, 64)),
            bias(64))


def check_distill(x, d_wts, d_bias, wts, bias, d_shifts, *words, biases=True):
    if not biases:
        d_bias, bias = [None] * 3, None
    want = gx.xint8_conv_add_distill(*x, d_wts, d_bias, wts, bias, d_shifts, *words)
    got = run("npu_xint8_conv_add_distill", *x, *(v for p in zip(d_wts, d_bias) for v in p), wts,
              bias, OUT, *map(I64, x[0].shape[:2]), *(v for p in d_shifts for v in p), *words,
              n=want.size, dt=np.int8)
    same_at(got, want, (d_shifts, *words))


def test_srs_ties():
    """SRS rounds half to even (or half away) on both signs."""
    v = np.array([5, 6, 7, -5, -6, -7, 12, -12], np.int64)  # / 4: 1.25 1.5 1.75 ... 3 -3
    assert shift_round(v, 2, Rnd.kHalfEven).tolist() == [1, 2, 2, -1, -2, -2, 3, -3]
    assert shift_round(np.array([2, 6, -2, -6]), 2, Rnd.kHalfAway).tolist() == [1, 2, -1, -2]
    assert shift_round(np.array([2, 6, -2, -6]), 2, Rnd.kHalfEven).tolist() == [0, 2, 0, -2]
    ifm, wts = np.zeros((7, 10, 1), np.int8), np.zeros((7, 7, 1), np.int8)
    ifm[3, 3:7, 0], wts[3, 3, 0] = [2, 6, -2, -6], 1  # the centre tap passes the four values
    head = (ifm, wts, None, OUT, NPU_I8, I64(7), I64(10), I64(1))
    got = run("npu_xint8_depthwise_conv", *head, I64(7), I64(7), 1, 1, 0, 2, 0, 0, n=4, dt=np.int8)
    assert got.tolist() == [0, 2, 0, -2]
    got = run("npu_xint8_dwc7x7_s1", *head, 0, 2, 0, 0, n=4, dt=np.int8)
    assert got.tolist() == [1, 2, -1, -2]


# accumulators where max(A, alpha * A + (1 - alpha) * O) and the centred
# max(A - O, alpha * (A - O)) + O quantize differently (alpha 21845 / 2^16, zp 100, shift 20)
LRELU_SPLIT = [-41420987, -242750679, -365435891]


def test_qxint8_lrelu_expression():
    """1x1 conv over [127, 127, 127, 1] with per-channel weights and bias << 16 builds A."""
    alpha, zp, shift = 21845 / 65536, 100, 20
    co = len(LRELU_SPLIT)
    ifm = np.array([127, 127, 127, 1], np.int8).reshape(1, 1, 4)
    wts = np.zeros((1, 1, 4, co), np.int8)
    bias = np.zeros(co, np.int16)
    for j, a in enumerate(LRELU_SPLIT):
        bias[j] = round(a / 65536)
        rem = a - int(bias[j]) * 65536
        q = round(rem / 127)
        wts[0, 0, :3, j] = [q // 3, q // 3, q - 2 * (q // 3)]
        wts[0, 0, 3, j] = rem - 127 * q
    acc = conv_int(ifm, wts, 1, 1) + bias.astype(np.int64) * 65536
    assert acc.reshape(-1).tolist() == LRELU_SPLIT
    args = qx_args(alpha, 127, 16, shift, zp, 3)
    want = check("npu_qxint8_conv", ifm, wts, bias, np.int8, 1, *args)
    off = np.float32(np.ldexp(zp, shift))
    c = acc.astype(np.float32) - off
    centred = np.maximum(c, c * np.float32(alpha)) + off
    centred = np.rint((centred * np.float32(2.0**-shift)).astype(np.float64))
    assert (centred.reshape(-1) != want.reshape(-1)).all()   # the data separates the two


def test_lrelu_scale_is_exact():
    """The output scale 2^-127 belongs to the float -> int conversion: it is not an fp32 factor,
    which would be subnormal. -1 * -max = max, times 2^-127 = 2 - 2^-23 -> 2; -2 * -max saturates."""
    top = -float(np.finfo(np.float32).max)
    dw = np.zeros((3, 3, 1), np.int8)
    dw[1, 1] = 1
    for a, want in ((-1, 2), (-2, 127), (1, 0)):
        ifm, one = np.full((3, 3, 1), a, np.int8), np.ones((1, 1, 1, 1), np.int8)
        assert (check("npu_qxint8_conv", ifm, one, None, np.int8, 1,
                      *qx_args(top, 0, 0, 127, 0, 3)) == want).all()
        check_dwc_pw(ifm, dw, None, one[0, 0], None, 1, 0, 0, 0, 127, 0, top, 3)


# ---- edge values: every window and every filter holds one class of edge.CLASSES, the biases and
# residuals run through the integer limits, the shift words through the ends of their int8 / uint8
# fields (far outside the accumulator width), the fp32 words through edge.COEFS.
SHIFTS = [-128, -70, -65, -64, -63, -33, -32, -31, -8, -1, 0, 1, 8, 15, 16, 31, 32, 33, 62, 63,
          64, 65, 70, 127]
USHIFTS = [0, 1, 8, 15, 16, 31, 32, 33, 62, 63, 64, 65, 70, 127, 200, 255]
MAXV = [0, 1, 37, 127, 128, 200, 255]
ALPHAS = [0, 1, -1, 6553, 21845, 32767, -32768]
COEF8 = [0, 1, -1, 3, 127, -128]
NSH = len(SHIFTS)


def pick(rng, table, n):
    return [table[i] for i in rng.integers(0, len(table), n)]


@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
def test_conv_edge(out_dt):
    ifm, wts = line_conv("i8", "i8", 2, 2, 8, 16)
    bias = ed.edge("i16", (16,))
    seen = set()
    for t in range(3 * NSH):
        sb, so, sl = SHIFTS[t % NSH], SHIFTS[(7 * t + 3) % NSH], SHIFTS[(5 * t + 1) % NSH]
        mx, alpha = MAXV[t % len(MAXV)], ALPHAS[t % len(ALPHAS)]
        for act in (0, 1, 2, 3):
            want = check("npu_xint8_conv", ifm, wts, bias, out_dt, 2, alpha, mx, sb, sl, so, act,
                         gelu=NO_GELU)
            seen.update(np.unique(want).tolist())
            for name in PINNED if act != 3 else ():
                check(name, ifm, wts, bias, out_dt, 2, mx, sb, so, act, gelu=NO_GELU)
    assert len(seen) > 8


def test_accumulator_wraps():
    """Product sums past 2^31 wrap in the 32-bit accumulator."""
    ifm, wts = line_conv("i8", "i8", 1, 1, WRAP_K, 16)
    assert conv_int(ifm, wts, 1, 1).max() >= 2**31
    check("npu_xint8_conv", ifm, wts, None, np.int8, 1, 0, 0, 0, 0, 24, 0, gelu=NO_GELU)
    check("npu_qxint8_conv", ifm, wts, None, np.int8, 1, *qx_args(0, 0, 0, 24, 0, 0))


def test_conv1x1_edge():
    for ci, name in ((64, "npu_xint8_conv1x1ci64co64"), (96, "npu_spec_xint8_conv")):
        ifm, wts = ed.lines("i8", (4, 4, ci), 2), ed.lines("i8", (ci, 64), 0, 1)
        bias = ed.edge("i16", (64,))
        for t in range(NSH):
            sb, so = SHIFTS[t], SHIFTS[(7 * t + 3) % NSH]
            head = (ifm, wts, bias, OUT, I64(4), I64(4), I64(ci), I64(64), sb, so)
            extra = (0,) + (0,) * 8 if ci == 96 else ()
            got = run(name, *head, *extra, n=16 * 64, dt=np.int8)
            same_at(got, gx.xint8_conv1x1ci64co64(ifm, wts, bias, sb, so), (name, sb, so))


@pytest.mark.parametrize("out_dt", DWC_OUT)
def test_depthwise_edge(out_dt):
    ifm, wts = line_dwc("i8", "i8", 8, 9, 7, 7, 256)
    bias = ed.edge("i16", (256,))
    for t in range(3 * NSH):
        sb, so, mx = SHIFTS[t % NSH], SHIFTS[(7 * t + 3) % NSH], MAXV[t % len(MAXV)]
        for act in (0, 2):
            check("npu_xint8_depthwise_conv", ifm, wts, bias, out_dt, 1, sb, so, mx, act)
            check_dwc7x7(ifm, wts, bias, out_dt, sb, so, mx, act)


def test_dwc_pw_edge():
    pw = ed.lines("i8", (16, 16), 0, 1)
    biases = [(ed.edge(t, (16,)), ed.edge(t, (16,), 1)) for t in ("i16", "i32")]
    for t in range(3 * NSH):
        words = [SHIFTS[(k * t + 3 * k) % NSH] for k in (1, 3, 5, 7, 11)]
        ifm, dw = line_dwc("i8", "i8", 6, 6, 3, 3, 16, start=t)
        for db, pb in biases:
            check_dwc_pw(ifm, dw, db, pw, pb, 1, *words, 0.0, 0)
            check_dwc_pw(ifm, dw, db, pw, pb, 1, *words, ed.COEFS[t % len(ed.COEFS)], 3)


def test_conv_add_edge():
    """Every shift word from the table: the shifted terms saturate at int64 and are added."""
    rng = np.random.default_rng(2063)
    ifm, wts = line_conv("i8", "i8", 2, 2, 8, 16)
    bias = ed.edge("i16", (16,))
    ifm2, x0 = (ed.edge("i8", (4, 4, 16), k) for k in range(2))
    for t in range(6 * NSH):
        sb, sin, sin1, so = pick(rng, SHIFTS, 4)
        sln, slp, sres = pick(rng, SHIFTS, 3)
        mx, alpha = pick(rng, MAXV, 1)[0], pick(rng, ALPHAS, 1)[0]
        for act in (0, 1, 2, 3):
            q = 0 if act == 3 else int(rng.integers(0, 3))
            s_in = int(rng.integers(0, 16)) if act == 3 else sin
            check_add(ifm, ifm2, wts, bias, 2, alpha, mx, sb, slp, sln, so, s_in, sin1, sres, q,
                      act)
        # the mac kernel: m = min(shift_in, shift_in1, shift_out) >= 0, shift_in - m <= 7
        msin1, mso = pick(rng, USHIFTS[:14], 2)
        msin = min(min(msin1, mso) + int(rng.integers(0, 8)), 127)
        check_add(ifm, ifm2, wts, bias, 2, sb, mso, msin, msin1, pick(rng, COEF8, 1)[0],
                  *pick(rng, USHIFTS, 2), x0=x0)


@pytest.mark.parametrize("ifm_t", ["i8", "u8"])
@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
def test_qxint8_edge(ifm_t, out_dt, act):
    """shift_bias / shift over the table (a negative shift_bias shifts right, floor), zero point
    and max_value at the limits of their fields (ReLU with ofm_zero_point > max_value
    included)."""
    ifm, wts = line_conv(ifm_t, "i8", 2, 2, 8, 16)
    lo, hi = int_range(gx._t(out_dt))
    zps = [lo, hi, lo + 1, hi - 1, (lo + hi) // 2, 0, 1] if lo else [0, 1, 127, 128, 254, 255]
    biases = ed.edge("i16", (16,)), ed.edge("i32", (16,)), None
    for t in range(4 * NSH):
        bs, sh = SHIFTS[t % NSH], SHIFTS[(7 * t + 3) % NSH]
        zp, mx = zps[t % len(zps)], MAXV[(3 * t + 1) % len(MAXV)]
        alpha = ed.COEFS[t % len(ed.COEFS)]
        args = qx_args(alpha, mx, bs, sh, zp, act)
        for b in biases:
            check("npu_qxint8_conv", ifm, wts, b, out_dt, 2, *args)


@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
def test_qxint8_conv_q_and_pool_edge(out_dt):
    """Shifts over the table, the zero points at the limits, edge values in the SiLU words."""
    ifm, wts = line_conv("u8" if out_dt == np.int8 else "i8", "i8", 2, 2, 8, 16)
    biases = ed.edge("i16", (16,)), ed.edge("i32", (16,))
    lo, hi = int_range(gx._t(out_dt))
    base = list(silu_words(*SILU[0]))[1:]
    for t in range(4 * len(ed.COEFS)):
        sb, so, zp = SHIFTS[t % NSH], SHIFTS[(7 * t + 3) % NSH], (lo, hi, 0, 100)[t % 4]
        check("npu_qxint8_conv_pool2x2", ifm, wts, biases[0], out_dt, 2, sb, so, zp)
        k = t % 4
        words = base[:k] + [ed.COEFS[t // 4]] + base[k + 1:]
        for b in biases:
            check("npu_qxint8_conv_q", ifm, wts, b, out_dt, 2, sb, so, zp, *base)
            check("npu_qxint8_conv_q", ifm, wts, b, out_dt, 2, 3, 9, zp, *words)


@pytest.mark.parametrize("dense", [False, True], ids=["pm", "dense_pm"])
def test_subpixel_edge(dense):
    wts = ed.lines("i8", (128, 128), 0, 1).reshape(2, 2, 32, 128)
    pw_wts = ed.lines("i8", (128, 16) if dense else (2, 64, 8), 0 if dense else 1, 1)
    biases = ed.edge("i16", (128,)), ed.edge("i16", (16,), 1)
    for t in range(2 * NSH):
        types = [DWC_OUT[t >> k & 1] for k in range(3)]
        ifm = ed.lines(gx._t(types[0]), (5 + dense, 5 + dense, 32), 2)
        case = ifm, wts, biases[0], pw_wts, biases[1]
        shifts = [SHIFTS[(k * t + 3 * k) % NSH] for k in (1, 5, 7, 11)]
        check_subpixel(dense, case, *types[1:], *shifts)
        check_subpixel(dense, case, *types[1:], 0, 9, 0, shifts[3])


def test_add_distill_edge():
    rng = np.random.default_rng(2069)
    case = ([ed.lines("i8", (4, 4, c), 2, j) for j, c in enumerate((64, 64, 64, 32))],
            [ed.lines("i8", (64, 32), 0, j) for j in range(3)],
            [ed.edge("i16", (32,), j) for j in range(3)],
            ed.lines("i8", (128, 64), 0, 1), ed.edge("i16", (64,), 3))
    for t in range(3 * NSH):
        d = [tuple(pick(rng, SHIFTS, 2)) for _ in range(3)]
        check_distill(*case, d, *pick(rng, SHIFTS, 4), 1 + t % 2)
        check_distill(*case, ((0, 9), (3, 10), (8, 11)), *pick(rng, SHIFTS, 4), 1 + t % 2)


@pytest.mark.parametrize("out_dt", [np.int8, np.uint8])
def test_qxint8_gelu_edge(out_dt):
    """GeLU with NaN / inf / zero / subnormal scales and the zero point at the field limits;
    LReLU with the zero-point offset and 2^-shift under / overflowing fp32."""
    f32 = np.float32
    ifm, wts = line_conv("i8", "i8", 2, 2, 8, 16)
    bias = ed.edge("i16", (16,))
    lo, hi = int_range(gx._t(out_dt))
    for i, sc in enumerate(ed.COEFS):
        with np.errstate(all="ignore"):
            invs = (ed.COEFS[(5 * i + 2) % len(ed.COEFS)], f32(1) / f32(sc) if sc else f32(0),
                    f32(1.0))
        for j, inv in enumerate(invs):
            for k, sh in enumerate((7, 0, -3)):
                check("npu_qxint8_conv", ifm, wts, bias, out_dt, 2,
                      *qx_args(0, 127, 3, sh, (0, lo, hi)[(i + j + k) % 3], 6, sc, inv))
    for sh in (127, -128, 100, -100):
        for zp in (0, 1, lo, hi):
            for alpha in (0.0, 0.3, 1.0, -0.5):
                check("npu_qxint8_conv", ifm, wts, bias, out_dt, 2,
                      *qx_args(alpha, 127, 0, sh, zp, 3))


def test_bad_args():
    """Every entry returns -1 for arguments its kernel cannot take, before touching memory."""
    p = np.zeros(1, np.int8)   # placeholder: these calls must return before any access
    I = I64  # noqa: E741  (a short alias keeps the argument tables compact)
    def conv(**k):
        return ("npu_xint8_conv", p, p, None, p, k.get("ot", NPU_I8), I(4), I(4), I(2),
                I(k.get("kh", 3)), I(3), I(2), k.get("s", 1), 1, k.get("al", 0),
                k.get("mx", 0), k.get("sb", 0), 0, 0, k.get("act", 0), 0.0, 0.0, 0.0,
                *k.get("xg", (0,) * 8))
    for k in (dict(ot=NPU_I16), dict(ot=NPU_F32), dict(s=0), dict(s=3), dict(kh=5),
              dict(kh=0), dict(al=32768), dict(mx=256), dict(mx=-1), dict(sb=128), dict(act=4),
              dict(act=11), dict(act=6, ot=NPU_U8), dict(act=10, xg=(2, 0, 0, 0, 0, 0, 0, 0)),
              dict(act=10, xg=(1, 0, 24, 0, 0, 0, 0, 0)),
              dict(act=10, xg=(1, 0, 0, 0, 0, 0, 128, 0))):
        assert raw_rc(*conv(**k)) == -1, k
    assert raw_rc("npu_xint8_conv", None, p, None, p, NPU_I8, I(4), I(4), I(2), I(3), I(3), I(2),
                  1, 1, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, *(0,) * 8) == -1
    for name in ("npu_xint8_conv_pin_buffer", "npu_xint8_conv_pin_stream"):
        assert raw_rc(name, p, p, None, p, NPU_I8, I(4), I(4), I(2), I(3), I(3), I(2), 1, 1, 0,
                      0, 0, 3, 0.0, 0.0, 0.0, *(0,) * 8) == -1   # no LReLU
        assert raw_rc(name, p, p, None, p, NPU_I8, I(1), I(4), I(2), I(3), I(3), I(2), 1, 1, 0,
                      0, 0, 0, 0.0, 0.0, 0.0, *(0,) * 8) == -1   # h < kh
    assert raw_rc("npu_xint8_conv1x1ci64co64", p, p, None, p, I(2), I(2), I(32), I(64), 0,
                  0) == -1
    assert raw_rc("npu_spec_xint8_conv", p, p, None, p, I(2), I(2), I(96), I(64), 0, 0, 6,
                  *(0,) * 8) == -1
    assert raw_rc("npu_spec_xint8_conv", p, p, None, p, I(2), I(2), I(64), I(64), 0, 0, 0,
                  *(0,) * 8) == -1
    def dw(name, **k):
        return ((name, p, p, None, p, k.get("ot", NPU_I8), I(k.get("h", 8)), I(8), I(4))
                + ((I(3), I(3), k.get("s", 1), 1) if "depthwise" in name else ())
                + (k.get("sb", 0), 0, k.get("mx", 0), k.get("act", 0)))
    for name in ("npu_xint8_depthwise_conv", "npu_xint8_dwc7x7_s1"):
        for k in (dict(ot=NPU_I32), dict(h=2), dict(sb=-129), dict(mx=300), dict(act=3)):
            assert raw_rc(*dw(name, **k)) == -1, (name, k)
    assert raw_rc(*dw("npu_xint8_depthwise_conv", s=0)) == -1
    def dwpw(**k):
        return ("npu_xint8_dwc3x3_conv1x1_fused", p, p, None, k.get("pw", p), None,
                k.get("bt", NPU_I16), p, I(4), I(4), I(2), I(3), I(3), I(2), k.get("s", 1), 1, 0, 0,
                k.get("sb", 0), k.get("sl", 0), 0, 0.0, k.get("act", 0))
    for k in (dict(pw=None), dict(s=0), dict(bt=NPU_I8), dict(bt=NPU_F32), dict(sb=128),
              dict(sl=-129), dict(act=1), dict(act=-1)):
        assert raw_rc(*dwpw(**k)) == -1, k
    def add(**k):
        return ("npu_xint8_conv_add", p, k.get("i2", p), p, None, k.get("bt", NPU_I16), p, I(4),
                I(4), I(2),
                I(3), I(3), I(2), 1, 1, 0, 0, 0, 0, 0, 0, k.get("sin", 0), 0, 0,
                k.get("q", 0), k.get("act", 0))
    for k in (dict(i2=None), dict(q=3), dict(q=-1), dict(act=4), dict(act=3, q=1),
              dict(act=3, sin=16), dict(act=3, sin=-1), dict(sin=200), dict(bt=NPU_U8, q=1),
              dict(bt=NPU_I32), dict(bt=NPU_I32, act=3)):  # I32 needs the intermediate Q
        assert raw_rc(*add(**k)) == -1, k
    def mac(x0=p, sin=0, sin1=0, so=0, mc=0, sx=0):
        return ("npu_xint8_conv_add_mac", p, p, p, None, x0, p, I(4), I(4), I(2), I(3), I(3), I(2),
                1, 1, 0, so, sin, sin1, mc, sx, 0)
    for k in (dict(x0=None), dict(sin=8), dict(sin=-1), dict(mc=128), dict(sx=-1), dict(sx=256)):
        assert raw_rc(*mac(**k)) == -1, k
    def qx(**k):
        return ("npu_qxint8_conv", p, k.get("it", NPU_I8), p, None, k.get("bt", NPU_I16), p,
                k.get("ot", NPU_I8), I(4), I(4), I(2), I(3), I(3), I(2), k.get("s", 1), 1, 0.0, 0,
                0, 0, 0, 0.0, 0.0, k.get("zp", 0), 0.0, k.get("act", 0))
    for k in (dict(it=NPU_I16), dict(ot=NPU_F32), dict(s=0), dict(act=4), dict(act=10),
              dict(zp=128), dict(ot=NPU_U8, zp=-1), dict(bt=NPU_I8), dict(bt=NPU_U16)):
        assert raw_rc(*qx(**k)) == -1, k
    def cq(**k):
        return ("npu_qxint8_conv_q", p, k.get("it", NPU_I8), p, None, k.get("bt", NPU_I16), p,
                k.get("ot", NPU_I8), I(4), I(4), I(2), I(3), I(3), I(2), k.get("s", 1), 1,
                k.get("sb", 0), k.get("so", 0), k.get("zp", 0), 0.0, 1.0, 1.0, 1.0)
    for k in (dict(it=NPU_I16), dict(ot=NPU_F32), dict(s=0), dict(bt=NPU_I8), dict(sb=128),
              dict(so=-129), dict(zp=128), dict(ot=NPU_U8, zp=-1)):
        assert raw_rc(*cq(**k)) == -1, k
    def pool(**k):
        return ("npu_qxint8_conv_pool2x2", p, k.get("it", NPU_I8), p, None, p, k.get("ot", NPU_I8),
                I(k.get("h", 4)), I(k.get("w", 4)), I(2), I(3), I(3), I(2), k.get("s", 1), 1,
                k.get("sb", 0), k.get("so", 0), k.get("zp", 0))
    for k in (dict(it=NPU_I16), dict(ot=NPU_F32), dict(s=3), dict(h=5), dict(w=5), dict(sb=128),
              dict(so=-129), dict(zp=128), dict(ot=NPU_U8, zp=-1)):  # Ho, Wo even
        assert raw_rc(*pool(**k)) == -1, k
    for dense in (False, True):
        def sub(**k):
            return ("npu_qxint8_conv_subpixel" + ("_dense_pm" if dense else "_pm"), p,
                    k.get("it", NPU_I8), k.get("wts", p), None, k.get("mt", NPU_I8),
                    k.get("pw", p), None, p, k.get("ot", NPU_I8), I(k.get("h", 4)), I(4),
                    k.get("sb", 0), k.get("so", 0), k.get("psb", 0), k.get("pso", 0))
        for k in (dict(it=NPU_I16), dict(mt=NPU_I16), dict(ot=NPU_I32), dict(wts=None),
                  dict(pw=None), dict(h=1 + dense), dict(sb=128), dict(so=128), dict(psb=-129),
                  dict(pso=-129)):
            assert raw_rc(*sub(**k)) == -1, (dense, k)
    def distill(null=None, q=1, bad=None):
        x = [None if j == null else p for j in range(4)]
        w = [v for j in range(3) for v in (None if j + 4 == null else p, None)]
        return ("npu_xint8_conv_add_distill", *x, *w, None if null == 7 else p, None, p, I(2), I(2),
                *(128 if j == bad else 0 for j in range(10)), q)
    for k in [dict(null=j) for j in range(8)] + [dict(q=0), dict(q=3)] + [
            dict(bad=j) for j in range(10)]:
        assert raw_rc(*distill(**k)) == -1, k
    _sizes(p)


def _sizes(p):
    """H or W = 0 is an empty output: 0 without a launch once every other argument is valid;
    negative sizes, an output size past int64 and null required pointers stay -1, also when
    empty."""
    I, g8 = I64, (0,) * 8  # noqa: E741

    def calls(ifm=p, out=p, h=0, w=4):
        hw = (I(h), I(w))
        return [
            ("npu_xint8_conv", ifm, p, None, out, NPU_I8, *hw, I(2), I(3), I(3), I(2), 1, 1, 0, 0,
             0, 0, 0, 0, 0.0, 0.0, 0.0, *g8),
            ("npu_xint8_conv", ifm, p, None, out, NPU_I8, *hw, I(2), I(3), I(3), I(2), 1, 1, 0, 0,
             0, 0, 0, 6, 0.0, 0.0, 0.0, *g8),
            ("npu_xint8_conv_pin_buffer", ifm, p, None, out, NPU_I8, *hw, I(2), I(3), I(3), I(2),
             1, 1, 0, 0, 0, 0, 0.0, 0.0, 0.0, *g8),
            ("npu_xint8_conv_pin_stream", ifm, p, None, out, NPU_I8, *hw, I(2), I(3), I(3), I(2),
             1, 1, 0, 0, 0, 0, 0.0, 0.0, 0.0, *g8),
            ("npu_xint8_conv1x1ci64co64", ifm, p, None, out, *hw, I(64), I(64), 0, 0),
            ("npu_spec_xint8_conv", ifm, p, None, out, *hw, I(96), I(64), 0, 0, 0, *g8),
            ("npu_xint8_depthwise_conv", ifm, p, None, out, NPU_I8, *hw, I(4), I(3), I(3), 1, 1,
             0, 0, 0, 0),
            ("npu_xint8_dwc7x7_s1", ifm, p, None, out, NPU_I8, *hw, I(4), 0, 0, 0, 0),
            ("npu_xint8_dwc3x3_conv1x1_fused", ifm, p, None, p, None, NPU_I32, out, *hw, I(2), I(3),
             I(3), I(2), 1, 1, 0, 0, 0, 0, 0, 0.0, 3),
            ("npu_xint8_conv_add", ifm, p, p, None, NPU_I16, out, *hw, I(2), I(3), I(3), I(2), 1, 1,
             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            ("npu_xint8_conv_add_mac", ifm, p, p, None, p, out, *hw, I(2), I(3), I(3), I(2), 1, 1,
             0, 0, 0, 0, 0, 0, 0),
            ("npu_qxint8_conv", ifm, NPU_I8, p, None, NPU_I32, out, NPU_I8, *hw, I(2), I(3), I(3),
             I(2), 1, 1, 0.0, 0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0),
            ("npu_qxint8_conv_q", ifm, NPU_I8, p, None, NPU_I32, out, NPU_I8, *hw, I(2), I(3), I(3),
             I(2), 1, 1, 0, 0, 0, 0.0, 1.0, 1.0, 1.0),
            ("npu_qxint8_conv_pool2x2", ifm, NPU_I8, p, None, out, NPU_I8, *hw, I(2), I(3), I(3),
             I(2), 1, 1, 0, 0, 0),
            ("npu_qxint8_conv_subpixel_pm", ifm, NPU_I8, p, None, NPU_I8, p, None, out, NPU_I8, *hw,
             0, 0, 0, 0),
            ("npu_qxint8_conv_subpixel_dense_pm", ifm, NPU_I8, p, None, NPU_I8, p, None, out,
             NPU_I8, *hw, 0, 0, 0, 0),
            ("npu_xint8_conv_add_distill", ifm, p, p, p, p, None, p, None, p, None, p, None, out,
             *hw, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
        ]

    for args in calls():
        assert raw_rc(*args) == 0, args[0]
    for args in calls(h=8, w=0) + calls(h=1, w=0):
        assert raw_rc(*args) == 0, args[0]
    for bad in (dict(h=-1), dict(h=8, w=-1), dict(h=2**32 + 8, w=2**32 + 8), dict(ifm=None), dict(out=None)):
        for args in calls(**bad):
            assert raw_rc(*args) == -1, (args[0], bad)

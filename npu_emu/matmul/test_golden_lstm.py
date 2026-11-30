# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The LSTM and grpb entry points against the numpy reference, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_lstm as gl
from golden_act import sigmoid_tanh
from golden_float_cvt import round_float
from golden_int_round import Rnd
from npu import I64, NPU_BF16, NPU_F16, NPU_F32, NPU_I8, NPU_I16, NPU_U8, NPU_U16, OUT, OUT2, raw_rc
from testing import F16T, INT, call_n, rand_ints, same

RNG = np.random.default_rng(1503)


def lstm_case(a16, lx, lh, small, wide=False):
    r = RNG.integers
    if a16:
        hi = 16 if small else 65536
        x, h, c = (r(0, hi, n).astype(np.uint16) for n in (lx, lh, lh))
        w, rr = (r(0, 16 if small else 256, s).astype(np.uint8) for s in ((4, lh, lx), (4, lh, lh)))
        b = r(0, 1 << 20, (4, lh)).astype(np.uint32)
        zp = dict(c_zp=int(r(-32768, 32768)), oh_zp=int(r(0, 65536)), oc_zp=int(r(0, 65536)))
    else:
        lim = 8 if small else 128
        x, h, c = (r(-lim, lim, n).astype(np.int8) for n in (lx, lh, lh))
        w, rr = (r(-lim, lim, s).astype(np.int8) for s in ((4, lh, lx), (4, lh, lh)))
        b = r(-(1 << 12), 1 << 12, (4, lh)).astype(np.int32)
        zp = dict(c_zp=int(r(-128, 128)), oh_zp=int(r(-128, 128)), oc_zp=int(r(-128, 128)))
    # Gate inputs of a few units; output scales that sometimes saturate.
    big = 0 if small else 6
    p = dict(qx=int(r(1, 4)), qh=int(r(1, 4)), xw=int(r(0, 4)) + big, xs=int(r(0, 8)), hr=int(r(0, 4)) + big,
             hs=int(r(0, 8)), xwq=int(r(-4, 3)), hrq=int(r(-4, 3)), lin=int(r(4, 10)), c0s=int(r(0, 4)),
             c1s=int(r(0, 8)), c2s=int(r(4, 12)), c_scale=int(r(-300, 300)), nl=int(r(6, 12)),
             oh_scale=int(r(-4000, 4000)), oc_scale=int(r(-4000, 4000)), oh_s=int(r(4, 14)), oc_s=int(r(4, 14)), **zp)
    if wide:
        # Gate sums above 2^24, so the fp32 conversion rounds.
        b = (r(-(1 << 30), 1 << 30, (4, lh)) if not a16 else r(0, 1 << 31, (4, lh))).astype(b.dtype)
        p["lin"] = int(r(26, 30))
    return x, h, c, w, rr, b, gl._header(a16, p)


def check_lstm(a16, case):
    x, h = case[:2]
    want_h, want_c = (gl.lstm_a16w8 if a16 else gl.lstm_a8w8)(*case)
    got_h, got_c = call_n("npu_lstm_a16w8" if a16 else "npu_lstm_a8w8", *case, OUT, OUT2,
                          I64(x.size), I64(h.size), n=h.size, n2=h.size, dt=h.dtype)
    same(got_h, want_h, "h")
    same(got_c, want_c, "c")


def check_gates(a16, case):
    """The gate inputs; returns them."""
    x, h, _, w, r, b, q = case
    want = gl._lstm_gates(x, h, w, r, b, q, a16)
    same(call_n("npu_test_lstm_gates", int(a16), x, h, w, r, b, q, OUT, I64(x.size), I64(h.size),
                n=want.size, dt=np.float32), want, "gates")
    return want


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("dims", [(64, 16), (320, 64), (128, 48)])
@pytest.mark.parametrize("small", [True, False])
@pytest.mark.parametrize("rep", range(4))
def test_qdq_lstm(a16, dims, small, rep):
    check_lstm(a16, lstm_case(a16, *dims, small))


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("rep", range(3))
def test_qdq_lstm_wide(a16, rep):
    check_lstm(a16, lstm_case(a16, 128, 64, True, wide=True))


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_lstm_gates(a16, wide):
    case = lstm_case(a16, 128, 64, True, wide=wide)
    y = check_gates(a16, case)
    if wide:
        assert (np.abs(y) * 2.0 ** gl._parse(case[-1], a16)["lin"] > 2 ** 24).mean() > 0.5


def test_lstm_sigmoid_tie():
    """A bf16 tie rounds half to even."""
    t = np.float32(-0.98828125)
    assert sigmoid_tanh(np.float32(0), "bf16", Rnd.kHalfEven)[()] == np.float32(0.5)
    d = np.float32(0.5) - t * np.float32(0.5)
    assert d == np.float32(0.994140625)
    assert round_float(d, "bf16") == np.float32(0.9921875)


def run_grpb(it, wt, ifm, wts, c0, c1, c2, ofm, scalars):
    m, k = ifm.shape
    scalars = [float(v) for v in scalars]   # as they reach the entry: a signalling NaN is quieted
    name = "grpb_a16w8" if it.endswith("16") else "grpb_a8w8"
    got = call_n("npu_" + name, ifm, INT[it][0], wts, INT[wt][0], c0, c1, c2, OUT, F16T[ofm], I64(m),
                 I64(k), *scalars, n=m, dt=np.uint16)
    same(got, getattr(gl, name)(ifm, wts, c0, c1, c2, ofm, *scalars))
    return got


def check_stages(it, wt, ifm, wts, c0, c1, c2):
    """The pre-activations and sigmoids of both gates."""
    m, k = ifm.shape
    got = call_n("npu_test_grpb_stages", ifm, INT[it][0], wts, INT[wt][0], c0, c1, c2, OUT, I64(m),
                 I64(k), n=(m, 4), dt=np.float32)
    x = gl._grpb_preact(ifm, it.endswith("16"), wts, c0, c1, c2)
    same(got[:, :2], x, "pre-activation")
    same(got[:, 2:], gl._grpb_sigmoid(x), "sigmoid")


def check_grpb_sigmoid(x):
    same(call_n("npu_test_grpb_sigmoid", x, OUT, I64(x.size), n=x.size, dt=np.float32),
         gl._grpb_sigmoid(x), x=x)


@pytest.mark.parametrize("it", list(INT))
@pytest.mark.parametrize("wt", ["i8", "u8"])
@pytest.mark.parametrize("mk", [(16, 64), (64, 96), (7, 200)])
@pytest.mark.parametrize("ofm", ["f16", "bf16"])
@pytest.mark.parametrize("actv_sum", [True, False])
def test_grpb(it, wt, mk, ofm, actv_sum):
    m, k = mk
    ifm, wts = rand_ints(RNG, INT[it][1], (m, k)), rand_ints(RNG, INT[wt][1], (k, 8))
    ifm[0] = 0                                     # x = c0 exactly
    gsum = np.abs(ifm.astype(np.float64) @ wts.astype(np.float64)).max() * 4 + 1
    c2 = (RNG.standard_normal(m) * np.exp2(RNG.integers(1, 6, m)) / gsum).astype(np.float32)
    c0 = (RNG.standard_normal(m) * 2).astype(np.float32)
    c0[0] = -0.0 if ofm == "f16" else 0.0
    c1 = None
    if actv_sum:
        c1 = (RNG.standard_normal(m) / (k * float(np.iinfo(ifm.dtype).max))).astype(np.float32)
        c1[0] = -1.0
    run_grpb(it, wt, ifm, wts, c0, c1, c2, ofm, (RNG.standard_normal(3) * 3).astype(np.float32))


def test_grpb_sigmoid_sweep():
    check_grpb_sigmoid(np.concatenate([np.linspace(-40, 40, 200001, dtype=np.float32),
                                       RNG.standard_normal(100000).astype(np.float32) * 4,
                                       ed.edge("f32", 12000)]))


@pytest.mark.parametrize("it", ["i16", "u16"])
def test_grpb_preact_large_lo(it):
    """Low-byte sums near 2^27: fp32(gemm_lo) rounds before the join."""
    m, k = 1024, 1000
    hi = RNG.integers(-128 if it == "i16" else 0, 128 if it == "i16" else 256, (m, k))
    ifm = ((hi << 8) | RNG.integers(200, 256, (m, k))).astype(INT[it][1])
    wts = RNG.integers(200, 256, (k, 8)).astype(np.uint8)
    c0, c1, c2 = (RNG.standard_normal(m).astype(np.float32) for _ in range(3))
    check_stages(it, "u8", ifm, wts, c0, c1, c2)


@pytest.mark.parametrize("it", list(INT))
@pytest.mark.parametrize("k", [64, 200, 1000])
def test_grpb_preact(it, k):
    m = 64
    ifm, wts = rand_ints(RNG, INT[it][1], (m, k)), rand_ints(RNG, np.int8, (k, 8))
    c0, c1, c2 = (RNG.standard_normal(m).astype(np.float32) for _ in range(3))
    check_stages(it, "i8", ifm, wts, c0, c1, c2)


@pytest.mark.parametrize("ofm,tie,want", [("f16", 1 + 2.0 ** -11, 0x3C00), ("f16", 1 + 3 * 2.0 ** -11, 0x3C02),
                                          ("bf16", 1 + 2.0 ** -8, 0x3F80), ("bf16", 1 + 3 * 2.0 ** -8, 0x3F82)])
def test_grpb_output_tie(ofm, tie, want):
    """head = lyr0 = 0 makes out = lyr1: an f16 / bf16 tie rounds to even."""
    m, k = 16, 64
    ifm, wts = rand_ints(RNG, np.int8, (m, k)), rand_ints(RNG, np.int8, (k, 8))
    c = np.ones(m, np.float32)
    got = run_grpb("i8", "i8", ifm, wts, c, c, c, ofm, np.array([0, 0, tie], np.float32))
    assert (got == want).all(), hex(int(got[0]))


def test_grpb_sigmoid_sign():
    x = np.array([0.0, -0.0, 1.5, -1.5, 30.0, -30.0], np.float32)
    s = gl._grpb_sigmoid(x)
    assert s[0] == np.float32(1) - s[1] and s[1] > 0
    assert 0.8 < s[2] < 0.85 and 0.15 < s[3] < 0.2 and s[4] == 1 and 0 < s[5] < 1e-30


# ---- edge values: every vector, weight row and gate column holds one class of edge.CLASSES; extreme
# shifts / scales / zero points of the integer LSTM (NaN and inf arise from int_to_float overflow),
# edge coefficients of grpb ----

SHIFTS = [-128, -127, -64, -9, -1, 0, 1, 9, 31, 32, 63, 64, 65, 126, 127]
SCALES = [-32768, -32767, -1, 0, 1, 32767]
QWORDS = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]


def edge_case(a16, lx, lh, rep):
    """x and h of the classes rep and 3 rep, extreme QDQ words."""
    def pick(xs):
        return int(xs[RNG.integers(0, len(xs))])
    act, wt, bt = ("u16", "u8", "u32") if a16 else ("i8", "i8", "i32")
    x, h = (ed.lines(act, (1, n), 1, k, s)[0] for k, (n, s) in enumerate(((lx, rep), (lh, 3 * rep))))
    c, b = ed.edge(act, (lh,)), ed.edge(bt, (4, lh))
    w, rr = (ed.lines(wt, (4, lh, n), 2, k) for k, n in enumerate((lx, lh)))
    if a16:
        zp = dict(c_zp=pick([-32768, -1, 0, 32767]), oh_zp=pick([0, 1, 32768, 65535]), oc_zp=pick([0, 65535]))
    else:
        zp = dict(c_zp=pick([-128, -1, 0, 127]), oh_zp=pick([-128, 0, 127]), oc_zp=pick([-128, 127]))
    p = dict(qx=pick(QWORDS), qh=pick(QWORDS), xw=pick(SHIFTS), xs=pick(SHIFTS), hr=pick(SHIFTS), hs=pick(SHIFTS),
             xwq=pick(SHIFTS), hrq=pick(SHIFTS), lin=pick(SHIFTS), c0s=pick(SHIFTS), c1s=pick(SHIFTS),
             c2s=pick(SHIFTS), c_scale=pick(SCALES), nl=pick(SHIFTS), oh_scale=pick(SCALES),
             oc_scale=pick(SCALES), oh_s=pick(SHIFTS), oc_s=pick(SHIFTS), **zp)
    return x, h, c, w, rr, b, gl._header(a16, p)


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("rep", range(40))
def test_qdq_lstm_edge(a16, rep):
    case = edge_case(a16, 24, 32, rep)
    check_lstm(a16, case)
    check_gates(a16, case)


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("rep", range(16))
def test_qdq_lstm_lines(a16, rep):
    """The operand classes with ordinary QDQ words."""
    *_, qdq = lstm_case(a16, 24, 32, False)
    case = (*edge_case(a16, 24, 32, rep)[:5], np.zeros((4, 32), np.uint32 if a16 else np.int32), qdq)
    check_lstm(a16, case)
    check_gates(a16, case)


@pytest.mark.parametrize("it", list(INT))
@pytest.mark.parametrize("wt", ["i8", "u8"])
@pytest.mark.parametrize("actv_sum", [True, False])
@pytest.mark.parametrize("rep", range(8))
def test_grpb_edge(it, wt, actv_sum, rep):
    """Every pair of edge values in c0 / c2 (and c1); the 4 columns of a gate form one line."""
    m, k = ed.pair_count("f32"), 48
    ifm = ed.lines(it, (m, k), 1)
    wts = ed.lines(wt, (2, 4 * k), 1, 1, 2 * rep).reshape(2, k, 4).transpose(1, 0, 2).reshape(k, 8)
    c0, c2, c1 = (ed.edge("f32", m, j) for j in range(3))
    c1 = c1 if actv_sum else None
    run_grpb(it, wt, ifm, wts, c0, c1, c2, ("f16", "bf16")[rep % 2], (0.7, -1.3, 2.1))
    check_stages(it, wt, ifm, wts, c0, c1, c2)


@pytest.mark.parametrize("ofm", ["f16", "bf16"])
def test_grpb_scalars(ofm):
    """One edge value at a time in the three scalars, then all of them from the table."""
    ifm, wts = ed.lines("i8", (16, 48), 1), ed.lines("i8", (48, 8), 0, 1)
    c0, c2, n = ed.mixed("f32", 16, 0.3), np.full(16, 1e-4, np.float32), len(ed.COEFS)
    sets = [[v if j == k else u for j, u in enumerate((0.7, -1.3, 2.1))]
            for k in range(3) for v in ed.COEFS]
    sets += [[ed.COEFS[((2 * k + 1) * i + k) % n] for k in range(3)] for i in range(n)]
    for scalars in sets:
        run_grpb("i8", "i8", ifm, wts, c0, None, c2, ofm, scalars)


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("c0s,oh_s,scale", [(127, 127, 32767), (100, 100, -32768), (-127, 64, 1), (64, -127, -1)])
def test_qdq_lstm_int64_wrap(a16, c0s, oh_s, scale):
    """c and the output zero point shifted left out of the int64 range saturate, and the products
    and sums they enter wrap."""
    *operands, _ = lstm_case(a16, 16, 16, True)
    operands[2][:] = 3   # c
    zp = dict(c_zp=1, oh_zp=65535 if a16 else 127, oc_zp=65535 if a16 else -128)
    p = dict(qx=1, qh=1, xw=2, xs=1, hr=2, hs=1, xwq=0, hrq=0, lin=8, c0s=c0s, c1s=3, c2s=8, c_scale=scale,
             nl=9, oh_scale=scale, oc_scale=-scale if scale != -32768 else 32767, oh_s=oh_s, oc_s=oh_s, **zp)
    check_lstm(a16, (*operands, gl._header(a16, p)))


def test_bad_args():
    """Every entry returns -1 for arguments it cannot take, before touching memory."""
    p = np.zeros(64, np.uint8)   # placeholder: these calls must return before any access
    for name in ("npu_lstm_a8w8", "npu_lstm_a16w8"):
        for lx, lh, x in ((0, 4, p), (4, 0, p), (4, 4, None)):
            assert raw_rc(name, x, p, p, p, p, p, p, p, p, I64(lx), I64(lh)) == -1, (name, lx, lh)
        assert raw_rc(name, p, p, p, p, p, p, None, p, p, I64(4), I64(4)) == -1
    for name, it in (("npu_grpb_a8w8", NPU_I8), ("npu_grpb_a16w8", NPU_I16)):
        other = NPU_I16 if it == NPU_I8 else NPU_I8
        for ifm_t, w_t, ot, m, c0 in ((other, NPU_I8, NPU_F16, 2, p), (NPU_F32, NPU_I8, NPU_F16, 2, p),
                                      (it, NPU_I16, NPU_F16, 2, p), (it, NPU_I8, NPU_F32, 2, p),
                                      (it, NPU_I8, NPU_F16, -1, p), (it, NPU_I8, NPU_F16, 2, None),
                                      (it, NPU_I8, NPU_F16, 0, None)):
            assert raw_rc(name, p, ifm_t, p, w_t, c0, None, p, p, ot, I64(m), I64(4), 0.0, 0.0,
                          0.0) == -1, (name, ifm_t, w_t, ot, m)
        assert raw_rc(name, p, it, p, NPU_I8, p, None, p, p, NPU_F16, I64(2), I64(0), 0.0, 0.0,
                      0.0) == -1, name   # k is the reduction length
        # zero rows: an empty output, nothing launched
        assert raw_rc(name, p, it, p, NPU_I8, p, None, p, p, NPU_F16, I64(0), I64(4), 0.0, 0.0,
                      0.0) == 0, name
    for ifm_t, w_t in ((NPU_F32, NPU_I8), (NPU_I8, NPU_U16), (NPU_BF16, NPU_U8)):
        assert raw_rc("npu_test_grpb_stages", p, ifm_t, p, w_t, p, None, p, p, I64(2),
                      I64(4)) == -1, (ifm_t, w_t)
    assert raw_rc("npu_test_lstm_gates", 0, p, p, p, p, p, None, p, I64(4), I64(4)) == -1
    assert raw_rc("npu_test_grpb_stages", p, NPU_I8, p, NPU_I8, p, None, p, p, I64(-1),
                  I64(4)) == -1
    assert raw_rc("npu_test_grpb_stages", p, NPU_I8, p, NPU_I8, p, None, p, p, I64(0),
                  I64(4)) == 0
    assert raw_rc("npu_test_grpb_sigmoid", None, p, I64(4)) == -1
    assert raw_rc("npu_test_grpb_sigmoid", p, None, I64(0)) == -1
    assert raw_rc("npu_test_grpb_sigmoid", p, p, I64(-1)) == -1
    assert raw_rc("npu_test_grpb_sigmoid", p, p, I64(0)) == 0

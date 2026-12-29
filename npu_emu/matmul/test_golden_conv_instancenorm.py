# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""matmul/conv_instancenorm.h entry points against golden_conv_instancenorm.py."""

import numpy as np
import pytest

import edge as ed
import golden_conv_instancenorm as gc
from golden_float_cvt import store_float
from golden_int_round import INT_RANGE
from golden_mmac import load_any
from npu import I64, NPU_I8, NPU_I16, OUT, raw_rc
from testing import rejected
from test_golden_groupnorm import IT, RNG, assert_same, code, f, f32, run, weights

CONV_CASES = [  # (split, ho, wo, sv_h, sv_w, h_loop, w_loop, kh, stride)
    (1, 8, 6, 2, 3, 1, 2, 3, 1),
    (0, 4, 24, 2, 2, 2, 1, 3, 1),
    (1, 8, 4, 1, 4, 2, 1, 1, 1),
]


def conv_setup(case, it):
    split, ho, wo, sv_h, sv_w, h_loop, w_loop, kh, s = case
    ci, co = 8, 32
    h, w = (ho - 1) * s + kh, (wo - 1) * s + kh
    lo, hi = INT_RANGE[it]
    ifm = RNG.integers(max(lo, -3000), min(hi, 3000), (h, w, ci)).astype(IT[it][1])
    wts = RNG.integers(-64, 64, (kh, kh, ci, co)).astype(np.int8)
    c2 = (RNG.uniform(0.5, 2, co) * f(0.00737)).astype(f32)
    c0 = RNG.uniform(-50, 50, co).astype(f32)
    return ifm, wts, c0, c2


def entry_args(amad, ifm, wts, alpha, beta, extra, geo, coeffs, dq2, slope, it="i16", wt=NPU_I8,
               ot="i16", out=OUT):
    """Entry name and arguments. extra: add1_act, add2, add1_const; geo: h, w, kh, kw, sh, sw,
    split, sv_h, sv_w, h_loop, w_loop, pad; coeffs: c0, c2, dq_zp, dq_sc, q_zp, q_sc."""
    h, w, kh, kw, sh, sw, split, *blocks = geo
    ci, co = wts.shape[2:]
    return ("npu_qdq_ConvInstanceNormAddMulAdd" if amad else "npu_qdq_ConvInFusion_A16", ifm,
            code(it), wts, wt, alpha, beta, *(extra if amad else ()), out, code(ot), I64(h), I64(w),
            I64(ci), I64(kh), I64(kw), I64(co), sh, sw, split, *(I64(v) for v in blocks), *coeffs,
            *(dq2 if amad else ()), slope)


def geometry(case):
    split, ho, wo, sv_h, sv_w, h_loop, w_loop, kh, s = case
    return ((ho - 1) * s + kh, (wo - 1) * s + kh, kh, kh, s, s, split, sv_h, sv_w, h_loop, w_loop,
            0)


def check(amad, it, ifm, wts, alpha, beta, extra, case, coeffs, dq2, slope):
    """The entry (alpha / beta / the add constant as float16 bits) against its model."""
    geo = geometry(case)
    al, be = load_any(alpha, "f16"), load_any(beta, "f16")
    if amad:
        want = gc.qdq_ConvInstanceNormAddMulAdd(ifm, wts, al, be, *extra[:2],
                                                load_any(extra[2], "f16"), it, *geo[4:], *coeffs,
                                                *dq2, slope)
    else:
        want = gc.qdq_ConvInFusion_A16(ifm, wts, al, be, it, *geo[4:], *coeffs, slope)
    got = run(*entry_args(amad, ifm, wts, alpha, beta, extra, geo, coeffs, dq2, slope, it, ot=it),
              n=want.size, t=it)
    assert_same(got, want.astype(IT[it][1]))


@pytest.mark.parametrize("case", range(len(CONV_CASES)))
@pytest.mark.parametrize("it", ["i16", "u16"])
@pytest.mark.parametrize("amad", [False, True])
def test_conv_in(case, it, amad):
    ifm, wts, c0, c2 = conv_setup(CONV_CASES[case], it)
    co = wts.shape[3]
    alpha, beta = weights(co, "f16", -2, 2), weights(co, "f16", -10, 10)
    zp = 0.0 if it == "i16" else 32768.0
    c0 = (c0 + zp).astype(f32)  # conv outputs around the zero point
    extra = None
    lo = 0 if it == "u16" else -10
    if amad:
        a1 = RNG.integers(lo, lo + 20, co).astype(IT[it][1])
        a2 = RNG.integers(lo, lo + 20, co).astype(IT[it][1])
        extra = (a1, a2, weights(co, "f16", -10, 10))
    check(amad, it, ifm, wts, alpha, beta, extra, CONV_CASES[case],
          (c0, c2, zp, f(1.6784559), zp, f(1 / 0.12429667)), (float(lo), f(0.3)), f(0.02))


# ---- edge values: the conv words (c0 / c2) and the norm words (alpha, beta, the constant, the
# scales and zero points, the slope) take edge.COEFS; a constant input gives a zero variance.
@pytest.mark.parametrize("amad", [False, True])
def test_conv_in_edge(amad):
    case = CONV_CASES[0]
    it, nc = "i16", len(ed.COEFS)
    ifm, wts, c0, c2 = conv_setup(case, it)
    co = wts.shape[3]
    ifm, wts = ed.lines(it, ifm.shape, 2), ed.lines("i8", wts.shape, 2, 1)
    a1 = ed.edge(it, co)

    def coefs(k, m=1):
        return np.array(ed.COEFS, f32)[(m * np.arange(co) + k) % nc]

    def enc(v):
        return store_float(v, "f16")

    base = dict(c0=c0, c2=c2, alpha=weights(co, "f16", -2, 2), beta=weights(co, "f16", -10, 10),
                cst=weights(co, "f16", -10, 10), dsc=f(1.6784559), dzp=0.0, qs=f(1 / 0.12429667),
                qz=0.0, slope=f(0.02), ifm=ifm)

    def vary(**kw):
        p = {**base, **kw}
        coeffs = [p[k] for k in ("c0", "c2", "dzp", "dsc", "qz", "qs")]
        check(amad, it, p["ifm"], wts, p["alpha"], p["beta"], (a1, a1[::-1], p["cst"]), case,
              coeffs, (0.0, f(0.3)), p["slope"])

    vary()
    vary(c0=coefs(0), c2=coefs(1, 3))
    vary(c0=coefs(0, 5), c2=coefs(4, 3))
    vary(alpha=ed.edge("f16", co), beta=ed.edge("f16", co)[::-1])
    vary(alpha=enc(coefs(1, 5)), cst=ed.edge("f16", co))
    for v in ed.COEFS:
        for key in ("dsc", "dzp", "qs", "qz", "slope"):
            vary(**{key: v})
    const = np.full_like(ifm, 100)                            # constant input: zero variance
    vary(ifm=const)
    vary(ifm=const, c2=np.zeros(co, f32))
    vary(ifm=const, c2=coefs(0, 3), c0=coefs(2, 7))


@pytest.mark.parametrize("it", ["i16", "u16"])
@pytest.mark.parametrize("amad", [False, True])
def test_conv_in_lines(it, amad):
    """An identity convolution: channel c of the norm's input is the class c of edge.CLASSES."""
    case, co = CONV_CASES[2], 32
    h, w = geometry(case)[:2]
    ifm = ed.lines(it, (h * w, co), 0).reshape(h, w, co)
    wts = np.eye(co, dtype=np.int8).reshape(1, 1, co, co)
    ops = ed.edge(it, co), ed.edge(it, co, 1), weights(co, "f16", -10, 10)
    check(amad, it, ifm, wts, weights(co, "f16", -2, 2), weights(co, "f16", -10, 10), ops, case,
          (np.zeros(co, f32), np.ones(co, f32), 0.0 if it == "i16" else 32768.0, f(0.01), 0.0,
           100.0),
          (0.0, f(0.3)), f(0.02))


@pytest.mark.parametrize("amad", [False, True])
def test_bad_args(amad):
    """Every invalid argument is rejected before any allocation or launch."""
    ifm, wts, c0, c2 = conv_setup(CONV_CASES[0], "i16")
    ab = weights(wts.shape[3], "f16", -2, 2)
    a1 = np.zeros(wts.shape[3], np.int16)
    names = ("h", "w", "kh", "kw", "sh", "sw", "split", "sv_h", "sv_w", "h_loop", "w_loop", "pad")
    ok = dict(zip(names, geometry(CONV_CASES[0])), alpha=ab, add2=a1, c0=c0)

    def args(d, **kw):
        p = {**ok, **d}
        return entry_args(amad, ifm, wts, p["alpha"], ab, (a1, p["add2"], ab),
                          [p[k] for k in names], (p["c0"], c2, 0.0, 1.0, 0.0, 1.0), (0.0, 1.0), 0.0,
                          **{k: v for k, v in p.items() if k in ("it", "wt", "ot")}, **kw)

    bad = [dict(it="i8"), dict(wt=NPU_I16), dict(ot="i8"), dict(sh=0, sw=0), dict(split=2),
           dict(split=-1), dict(sv_h=5), dict(sv_h=0), dict(pad=-1), dict(pad=10**6), dict(c0=None),
           dict(kh=ok["h"] + 1), dict(alpha=None), dict(h_loop=2**62 + 1), dict(w_loop=2**63 - 1)]
    for d in bad + ([dict(add2=None)] if amad else []):
        assert rejected(*args(d), nbytes=8 * 6 * wts.shape[3] * 2), d
    # an empty image (h or w 0) is a no-op, whatever the other size; negative sizes, null
    # pointers and invalid blocks are rejected
    for d, want in ((dict(h=0), 0), (dict(w=0), 0), (dict(h=0, w=1), 0), (dict(h=-1), -1),
                    (dict(w=-2), -1), (dict(h=0, w=-1), -1), (dict(h=0, alpha=None), -1),
                    (dict(h=0, sv_h=0), -1), (dict(w=0, split=2), -1), (dict(h=0, pad=10**6), -1)):
        assert raw_rc(*args(d, out=a1)) == want, d

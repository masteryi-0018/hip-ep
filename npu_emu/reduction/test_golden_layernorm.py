# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""reduction/layernorm.h entry points against golden_layernorm.py, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_layernorm as m
import golden_mmac
from golden_block_fp import decode_bfp16, encode_bfp16
from golden_float_cvt import f32_to_bf16, store_float
from golden_int_round import INT_RANGE, Rnd
from golden_mmac import load_any
from npu import I64, NPU_BF16, NPU_F16, NPU_F32, NPU_FP8, NPU_I8, NPU_I16, NPU_U8, OUT
from npu import f32 as f
from reduction_testing import check_bad_args, coef_cases, norm_cases, weights
from testing import call_n, same
from test_golden_groupnorm import TYPE

f32 = np.float32
RNG = np.random.default_rng(4242)
DT = {t: v[0] for t, v in TYPE.items()}
STORE = {**{t: v[1] for t, v in TYPE.items()}, "bfp16": np.uint8}
SCALES = (f32(0.0123), f32(1 / 3), f32(0.5), f32(7.25), f32(0.000731))
LN_EPS = (f32(1e-12), f32(1e-5), f32(0.1))


STATS = {"fused": 0, "batched": 1}
QLN = {"fused": 0, "batched": 1, "c8_fused": 2, "c8_batched": 3, "integer": 4, "fused_mmac": 5}


def wt(t):
    """Type of the per-channel weights of a float norm."""
    return "f16" if t == "fp8" else t


def check(entry, t, want, *args):
    """npu_<entry> against want, output type t."""
    same(call_n(f"npu_{entry}", *args, n=want.size, dt=STORE[t]), want, f"{entry} {t}")


# One call of an entry against its model; weights and tensors are stored values, pairs of
# quantization arguments (zero point, scale).

def check_ln(x, t, al, be, c_real=0, eps=1e-12):
    check("layer_norm_bf16", t, m.layer_norm_bf16(x, t, al, be, c_real, eps), x, DT[t], al, be,
          OUT, I64(len(x)), x.shape[1], c_real, eps)


def check_ln_bfp16(x, al, be, C):
    check("layer_norm_bfp16", "bfp16", m.layer_norm_bfp16(x, al, be, C), x, al, be, OUT,
          I64(x.size // 9 * 8 // C), C)


def check_ln_bf16_bfp16(x, al, be):
    check("layer_norm_bf16_bfp16", "bfp16", m.layer_norm_bf16_bfp16(x, al, be), x, al, be, OUT,
          I64(len(x)), x.shape[1])


def check_rms(x, t, gm, inv, eps):
    check("rmsnorm_bf16", t, m.rmsnorm_bf16(x, t, gm, inv, eps), x, DT[t], gm, OUT, I64(len(x)),
          x.shape[1], float(inv), float(eps))


def check_rms_bfp16(x, gm, C, inv, eps):
    check("rmsnorm_bfp16", "bfp16", m.rmsnorm_bfp16(x, gm, C, inv, eps), x, gm, OUT,
          I64(x.size // 9 * 8 // C), C, float(inv), float(eps))


def check_l2(x, t, al, be):
    check("l2_norm_bf16", t, m.l2_norm_bf16(x, t, al, be), x, DT[t], al, be, OUT, I64(len(x)),
          x.shape[1])


def check_qdq_l2(x, it, ot, al, be, *q):
    """al / be: both null or bf16; q: dq_zp, dq_sc, q_zp, q_sc."""
    entry = "qdq_l2norm_a8" if it in ("i8", "u8") else "qdq_l2norm_a16"
    want = getattr(m, entry)(x, *(None if v is None else load_any(v, "bf16") for v in (al, be)),
                             *q, ot)
    check(entry, ot, want, x, DT[it], al, be, OUT, DT[ot], I64(len(x)), x.shape[1],
          *map(float, q))


def check_add(entry, a, b, t, al, be, eps, stats):
    check(entry, t, getattr(m, entry)(a, b, t, al, be, eps, stats), a, b, DT[t], al, be, OUT,
          I64(len(a)), a.shape[1], float(eps), STATS[stats])


def check_qdq_add(a, b, it, ot, ct, al, be, da, q, db, eps, stats):
    want = m.qdq_add_layernorm(a, b, ct, load_any(al, ct), load_any(be, ct), *da, *q, *db, eps,
                               stats, ot)
    check("qdq_add_layernorm", ot, want, a, b, DT[it], al, be, DT[ct], OUT, DT[ot], I64(len(a)),
          a.shape[1], *map(float, (*da, *q, *db, eps)), STATS[stats])


def check_qdq_add_const(a, b, it, ot, ct, al, be, da, q, eps, stats):
    want = m.qdq_add_layernorm_const(a, load_any(b, ct), ct, load_any(al, ct), load_any(be, ct),
                                     *da, *q, eps, stats, ot)
    check("qdq_add_layernorm_const", ot, want, a, DT[it], b, DT[ct], al, be, OUT, DT[ot],
          I64(len(a)), a.shape[1], *map(float, (*da, *q, eps)), STATS[stats])


def check_qdq_add_add(a, at, b, bt, k, ot, ct, al, be, da, q, db, eps, stats):
    av = load_any(a, ct) if at == ct else a
    want = m.qdq_add_add_const_layernorm(av, at, b, load_any(k, ct), ct, load_any(al, ct),
                                         load_any(be, ct), *da, *q, *db, eps, stats, ot)
    check("qdq_add_add_const_layernorm", ot, want, a, DT[at], b, DT[bt], k, DT[ct], al, be, OUT,
          DT[ot], I64(len(a)), a.shape[1], *map(float, (*da, *q, *db, eps)), STATS[stats])


def check_qdq_ln(x, it, ot, ct, a, b, zp, sc, variant):
    want = m.qdq_layernorm(x, a, b, ot, ct, zp, sc, variant)
    check("qdq_layernorm", ot, want, x, DT[it], a, b, OUT, DT[ot], I64(len(x)), x.shape[1],
          DT[ct], float(zp), float(sc), QLN[variant])


def check_a8_bfp16(x, it, al, be, zp, sc, variant):
    want = m.layer_norm_a8_bfp16(x, load_any(al, "f16"), load_any(be, "f16"), zp, sc, variant)
    check("layer_norm_a8_bfp16", "bfp16", want, x, DT[it], al, be, OUT, I64(len(x)), x.shape[1],
          float(zp), float(sc), QLN[variant])


def rows(t, R, C, k=0):
    """(R, C) codes of the float type t: half of the rows edge lines, half ordinary values of many
    scales, around zero, around a mean far above the spread, or constant."""
    x = ed.lines(t, (R, C), 1, k)
    n = R // 2
    sc = np.exp2(RNG.integers(-6, 7, (n, 1)))
    v = (RNG.choice([-64, 0, 64], (n, 1)) + RNG.standard_normal((n, C))) * sc
    v[::8] = v[::8, :1]
    lim = 448 if t == "fp8" else np.inf
    x[R - n:] = store_float(np.clip(v, -lim, lim).astype(f32), t)
    return x


def bfp(x):
    """bf16 codes as bfp16 blocks."""
    return encode_bfp16(load_any(x, "bf16").reshape(-1), Rnd.kHalfEven)


@pytest.mark.parametrize("t", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("C", [64, 96, 128, 256, 512, 768])
def test_layer_norm_bf16(t, C):
    if t == "fp8" and C % 64:
        pytest.skip("fp8 C % 64")
    check_ln(rows(t, 256, C), t, weights(C, wt(t)), weights(C, wt(t)))
    for x, (al, be) in norm_cases(t, (32, C), 1, [wt(t)] * 2, C):
        check_ln(x, t, al, be)


@pytest.mark.parametrize("C,c_real,eps", [(256, 96, 1e-5), (384, 257, 1e-3), (256, 20, 1e-5),
                                          (256, 256, 1e-5), (64, 1, 0.1), (512, 333, 1e-12),
                                          (128, 64, 1e-6), (64, 40, None)])
def test_layer_norm_bf16_real(C, c_real, eps):
    """Statistics over the first c_real channels; the padding holds special values that must stay
    out of them. eps None: every special epsilon."""
    R = 128
    x = np.concatenate([rows("bf16", R, c_real), ed.mixed("bf16", (R, C - c_real), 0.2)], axis=1)
    al, be = weights(C, "bf16"), weights(C, "bf16")
    if C > 128:  # zero weight padding, as the caller supplies it
        al[c_real:] = 0
        be[c_real:] = 0
    for e in map(f, ed.COEFS) if eps is None else (eps,):
        check_ln(x, "bf16", al, be, c_real, e)


@pytest.mark.parametrize("C", [64, 256, 512])
def test_layer_norm_bfp16(C):
    x, al, be = rows("bf16", 256, C), weights(C, "bf16"), weights(C, "bf16")
    check_ln_bfp16(bfp(x), al, be, C)
    check_ln_bf16_bfp16(x, al, be)
    for x, (al, be) in norm_cases("bf16", (32, C), 1, ["bf16"] * 2, C):
        check_ln_bfp16(bfp(x), al, be, C)
        check_ln_bf16_bfp16(x, al, be)
    check_ln_bfp16(ed.block_lines("bfp16", (32, C)), weights(C, "bf16"), weights(C, "bf16"), C)


def wide_rows(rows, C, span):
    """bfp16 rows: in every 64-element group blocks 0 / 1 hold opposite large values (exponent
    140), the other blocks exponents 18 .. span below."""
    b = RNG.integers(-127, 128, (rows, C // 64, 8, 9))
    b[:, :, 1, 1:] = -b[:, :, 0, 1:]
    b[:, :, :2, 0] = 140
    b[:, :, 2:, 0] = 140 - RNG.integers(18, span + 1, (rows, C // 64, 6))
    return b.astype(np.int8).view(np.uint8).reshape(-1)


def exact_cast(blk):
    return f32_to_bf16(decode_bfp16(blk), Rnd.kHalfEven)


@pytest.mark.parametrize("span", [20, 30])
def test_bfp16_wide_groups(span, monkeypatch):
    """Exponents spread over more than 17 / 25 inside a 64-element group: the identity-multiply
    decode rounds the small blocks."""
    rows, C = 64, 128
    x = wide_rows(rows, C, span)
    al, be = weights(C, "bf16"), np.zeros(C, np.uint16)
    gm = weights(C, "bf16")
    inv, eps = f32(1.0 / C), f32(1e-5)

    def refs():
        return m.layer_norm_bfp16(x, al, be, C), m.rmsnorm_bfp16(x, gm, C, inv, eps)
    ln, rms = refs()
    check_ln_bfp16(x, al, be, C)
    check_rms_bfp16(x, gm, C, inv, eps)
    with monkeypatch.context() as mp:
        mp.setattr(golden_mmac, "decode_bfp16_bf16", exact_cast)
        old_ln, old_rms = refs()
    assert (old_ln != ln).any() and (old_rms != rms).any()


@pytest.mark.parametrize("t", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("C", [64, 96, 384, 512])
def test_rmsnorm(t, C):
    inv = f32(1.0 / C)
    cases = [(rows(t, 256, C), weights(C, wt(t)), inv, eps) for eps in (1e-5, 1e-6, 0.37, 0.0)]
    cases += [(x, gm, inv, 1e-5) for x, (gm,) in norm_cases(t, (32, C), 1, [wt(t)], C)]
    if C == 64:
        x, gm = ed.lines(t, (32, C)), weights(C, wt(t))
        cases += [(x, gm, *c) for c in coef_cases((inv, 1e-5))]
    for x, gm, inv, eps in cases:
        check_rms(x, t, gm, f32(inv), f32(eps))
        if t == "bf16":
            check_rms_bfp16(bfp(x), gm, C, f32(inv), f32(eps))


@pytest.mark.parametrize("t", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("C", [64, 256, 512])
def test_l2_norm_bf16(t, C):
    check_l2(rows(t, 256, C), t, weights(C, wt(t)), weights(C, wt(t)))
    for x, (al, be) in norm_cases(t, (32, C), 1, [wt(t)] * 2, C):
        check_l2(x, t, al, be)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("C", [64, 256])
def test_qdq_l2norm(bits, affine, C):
    types = ["i8", "u8"] if bits == 8 else ["i16", "u16"]
    pairs = [(a, b) for a in types for b in types]
    for k, (it, ot) in enumerate(pairs):
        s, zp = SCALES[k % len(SCALES)], f32(RNG.integers(-20, 140))
        qs, qz = f32(1 / SCALES[(k + 2) % len(SCALES)]), f32(RNG.integers(-10, 100))
        for x, w in norm_cases(it, (128, C), 1, ["bf16"] * 2, C):
            check_qdq_l2(x, it, ot, *(w if affine else (None, None)), zp, s, qz, qs)
    if C == 64:
        al, be = (weights(C, "bf16"), weights(C, "bf16")) if affine else (None, None)
        for k, c in enumerate(coef_cases((3.0, 0.0123, 2.0, 1 / 0.0371))):
            it, ot = pairs[k % 4]
            check_qdq_l2(ed.lines(it, (16, C)), it, ot, al, be, *c)


@pytest.mark.parametrize("t", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("C", [48, 64, 96, 268, 512])
@pytest.mark.parametrize("stats", ["fused", "batched"])
@pytest.mark.parametrize("entry", ["add_layernorm_bf16", "add_layernorm_const_bf16"])
def test_add_layernorm(t, C, stats, entry):
    if stats == "batched" and C not in (64, 96):
        pytest.skip("the three-pass form exists for C = 64 / 96 only")
    if t == "fp8" and C % 8:
        pytest.skip("fp8 C % 8")
    a, b = rows(t, 192, C), rows(t, 192, C, 1)
    check_add(entry, a, b, t, weights(C, wt(t)), weights(C, wt(t)), LN_EPS[C % 3], stats)
    for x, (al, be) in norm_cases(t, (32, C), 1, [wt(t)] * 2, C):
        check_add(entry, x, ed.mixed(t, x.shape, 0, 1), t, al, be, LN_EPS[C % 3], stats)
    if C == 64:
        a, b = ed.lines(t, (32, C)), ed.lines(t, (32, C), 1, 1)
        for eps in ed.COEFS:
            check_add(entry, a, b, t, weights(C, wt(t)), weights(C, wt(t)), f32(eps), stats)


QT = ["i8", "u8", "i16", "u16"]
# dq_zp, dq_sc, q_zp, q_sc, dq2_zp, dq2_sc, epsilon
QDQ_ADD = (3.0, 0.0123, 2.0, 1 / 0.0371, -7.0, 0.05, 1e-5)


@pytest.mark.parametrize("compute", ["bf16", "f16"])
@pytest.mark.parametrize("C", [64, 96, 300, 512])
@pytest.mark.parametrize("stats", ["fused", "batched"])
def test_qdq_add_layernorm(compute, C, stats):
    if stats == "batched" and C not in (64, 96):
        pytest.skip("the three-pass form exists for C = 64 / 96 only")
    for k, it in enumerate(QT):
        ot = QT[(k + 1) % 4]
        da = (f32(RNG.integers(-30, 30)), SCALES[k])          # (zp, scale)
        db = (f32(RNG.integers(-30, 30)), SCALES[(k + 1) % 5])
        q = (f32(RNG.integers(0, 50)), f32(1 / SCALES[(k + 3) % 5]))
        eps = LN_EPS[k % 3]
        for a, (al, be) in norm_cases(it, (96, C), 1, [compute] * 2, C):
            check_qdq_add(a, ed.lines(it, a.shape, 1, 1), it, ot, compute, al, be, da, q, db, eps,
                          stats)
            # the const form: b is a compute-dtype tensor
            check_qdq_add_const(a, rows(compute, *a.shape, 1), it, ot, compute, al, be, da, q, eps,
                                stats)
    if C == 64:
        al, be = weights(C, compute), weights(C, compute)
        for k, c in enumerate(coef_cases(QDQ_ADD, STATS[stats], 2)):
            it, ot = QT[k % 4], QT[(k + 1) % 4]
            a, b, bc = (ed.lines(t, (32, C), 1, i) for t, i in ((it, 0), (it, 1), (compute, 1)))
            check_qdq_add(a, b, it, ot, compute, al, be, c[:2], c[2:4], c[4:6], f32(c[6]), stats)
            check_qdq_add_const(a, bc, it, ot, compute, al, be, c[:2], c[2:4], f32(c[6]), stats)


@pytest.mark.parametrize("compute", ["bf16", "f16", "f32"])
@pytest.mark.parametrize("C", [64, 96, 384])
@pytest.mark.parametrize("stats", ["fused", "batched"])
@pytest.mark.parametrize("float_a", [False, True])
def test_qdq_add_add_const_layernorm(compute, C, stats, float_a):
    if stats == "batched" and C not in (64, 96):
        pytest.skip("the three-pass form exists for C = 64 / 96 only")
    for k, bt in enumerate(QT):
        ot = QT[(k + 2) % 4]
        at = compute if float_a else bt
        da = (f32(RNG.integers(-30, 30)), SCALES[(k + 2) % 5])  # (zp, scale)
        db = (f32(RNG.integers(-30, 30)), SCALES[k])
        q = (f32(RNG.integers(0, 50)), f32(1 / SCALES[(k + 1) % 5]))
        for a, (al, be, kc) in norm_cases(at, (96, C), 1, [compute] * 3, C):
            check_qdq_add_add(a, at, ed.lines(bt, a.shape, 1, 1), bt, kc, ot, compute, al, be, da,
                              q, db, LN_EPS[(k + 1) % 3], stats)
    if C == 64:
        al, be, kc = (weights(C, compute) for _ in range(3))
        for k, c in enumerate(coef_cases(QDQ_ADD, STATS[stats] + 2 * float_a, 4)):
            bt, ot = QT[k % 4], QT[(k + 2) % 4]
            at = compute if float_a else bt
            check_qdq_add_add(ed.lines(at, (32, C)), at, ed.lines(bt, (32, C), 1, 1), bt, kc, ot,
                              compute, al, be, c[:2], c[2:4], c[4:6], f32(c[6]), stats)


def folded(C, ofm_scale, ofm_zp):
    """Folded fp32 weights: alpha / s, beta / s + zp (double, then fp32)."""
    alpha = RNG.uniform(-3, 3, C).astype(f32)
    beta = RNG.uniform(-2, 2, C).astype(f32)
    qs = np.float64(f32(1 / ofm_scale))
    a = (alpha.astype(np.float64) * qs).astype(f32)
    b = (beta.astype(np.float64) * qs + np.float64(f32(ofm_zp))).astype(f32)
    return a, b


@pytest.mark.parametrize("variant,C", [("fused", 48), ("fused", 64), ("fused", 300),
                                       ("fused", 768), ("batched", 64), ("batched", 96),
                                       ("c8_fused", 8), ("c8_fused", 16), ("c8_fused", 24),
                                       ("c8_batched", 8),
                                       ("c8_batched", 16)])
@pytest.mark.parametrize("compute", ["bf16", "f16", "f32"])
def test_qdq_layernorm(variant, C, compute):
    for k, it in enumerate(QT):
        ot = QT[(k + 3) % 4]
        x = ed.lines(it, (128, C))
        s, zp = SCALES[k], f32(RNG.integers(-30, 30))
        lo, hi = INT_RANGE[ot]
        osc, ozp = [0.02, 0.37, 0.004, 1.3][k], float((lo + hi) // 2 + RNG.integers(-5, 5))
        a, b = folded(C, osc, ozp)
        check_qdq_ln(x, it, ot, compute, a, b, zp, s, variant)
        check_qdq_ln(x[:32], it, ot, compute, ed.edge("f32", C, 0), ed.edge("f32", C, 1), zp, s,
                     variant)
        if C <= 64:
            for zp, s in coef_cases((3.0, 0.0123), k, 4):
                check_qdq_ln(x[:16], it, ot, compute, a, b, zp, s, variant)


@pytest.mark.parametrize("C", [1024, 1056, 4096])
def test_qdq_layernorm_mmac_sums(C):
    """The lane sums of x in either unit; a small output scale shows the difference."""
    for k, it in enumerate(QT):
        x = ed.lines(it, (32, C))
        ot, s, zp = QT[(k + 3) % 4], SCALES[k], f32(RNG.integers(-30, 30))
        lo, hi = INT_RANGE[ot]
        a, b = folded(C, [0.02, 0.37, 0.004, 1.3][k], float((lo + hi) // 2))
        for w in ((a, b), (ed.edge("f32", C, 0), ed.edge("f32", C, 1))):
            for variant in ("fused", "fused_mmac"):
                check_qdq_ln(x, it, ot, "bf16", *w, zp, s, variant)
        for zp, s in coef_cases((3.0, 0.0123), k, 4) if C == 1024 else ():
            check_qdq_ln(x[:16], it, ot, "bf16", a, b, zp, s, "fused_mmac")
    # large lane sums that round the small values and cancel; a large gain shows the mean of these
    a, b = np.full(C, 1e8, f32), np.zeros(C, f32)
    q, n = RNG.integers(-7, 8, (32, C)), C // 32 // 4 * 32
    q[:, :n], q[:, C - n:] = 32767, -32767
    q = q.astype(np.int16)
    out = [m.qdq_layernorm(q, a, b, "i16", "bf16", 0.0, f32(1 / 3), v)
           for v in ("fused", "fused_mmac")]
    assert (out[0] != out[1]).any()
    for variant in ("fused", "fused_mmac"):
        check_qdq_ln(q, "i16", "i16", "bf16", a, b, 0.0, f32(1 / 3), variant)


@pytest.mark.parametrize("C", [64, 96, 192, 256, 384, 768])
def test_qdq_layernorm_integer(C):
    for k, (it, ot) in enumerate((a, b) for a in ("i8", "u8") for b in ("i8", "u8")):
        q = ed.lines(it, (256, C))
        s = SCALES[k]
        lo, hi = INT_RANGE[ot]
        a, b = folded(C, [0.05, 0.11, 0.013, 0.9][k], float((lo + hi) // 2))
        check_qdq_ln(q, it, ot, "f16", a, b, 0.0, s, "integer")
        check_qdq_ln(q[:32], it, ot, "f16", ed.edge("f32", C, 0), ed.edge("f32", C, 1), 0.0, s,
                     "integer")
        for c in ed.COEFS if C == 64 else ():
            check_qdq_ln(q[:16], it, ot, "f16", a, b, 0.0, f(c), "integer")


@pytest.mark.parametrize("C", [64, 96, 192, 256, 384, 768])
def test_qdq_layernorm_integer_small_variance(C):
    """Rows of one value but for a few channels: Q / C - (S / C)^2 in fp32 would lose the
    variance, the centred sums keep it."""
    a, b = folded(C, 0.02, 0.0)
    for it in ("i8", "u8"):
        lo, hi = INT_RANGE[it]
        q = np.array([lo, hi, hi - 1, lo + 1, 77], np.int64)[RNG.integers(0, 5, 64)][:, None]
        q = np.repeat(q, C, axis=1)
        for r in range(1, 64):
            k = RNG.integers(0, C, 1 + r % 3)
            q[r, k] = np.clip(q[r, k] + RNG.choice([-1, 1]), lo, hi)
        check_qdq_ln(q.astype(TYPE[it][1]), it, it, "f16", a, b, 0.0, f32(0.5), "integer")


def test_qdq_layernorm_integer_known():
    """383 x 255 and one 254 with alpha = 1 (scales 0.5 / 1): the 254 lies 19 deviations below the
    mean; statistics that are not centred lose the variance and saturate to 0."""
    q = np.full((1, 384), 255, np.uint8)
    q[0, 7] = 254
    one, zero = np.ones(384, f32), np.full(384, f32(128))
    y = m.qdq_layernorm(q, one, zero, "u8", "f16", 0.0, f32(0.5), "integer")
    assert y[0, 7] == 109 and set(np.delete(y[0], 7).tolist()) == {128}
    check_qdq_ln(q, "u8", "u8", "f16", one, zero, 0.0, f32(0.5), "integer")


@pytest.mark.parametrize("variant,C", [("fused", 32), ("fused", 64), ("fused", 192),
                                       ("fused", 768), ("batched", 64), ("batched", 96)])
def test_layer_norm_a8_bfp16(variant, C):
    for k, it in enumerate(("i8", "u8")):
        s, zp = SCALES[2 * k + 1], f32(RNG.integers(-30, 30) + (128 if it == "u8" else 0))
        for x, (al, be) in norm_cases(it, (128, C), 1, ["f16"] * 2, C):
            check_a8_bfp16(x, it, al, be, zp, s, variant)
        if C == 64:
            for c in coef_cases((3.0, 0.0123)):
                check_a8_bfp16(x[:32], it, weights(C, "f16"), weights(C, "f16"), *c, variant)


def test_bad_args():
    """The entries take real tensors, so that each case isolates one check."""
    R, C = 2, 64
    h, b8, i16 = (np.zeros((R, C), d) for d in (np.uint16, np.uint8, np.int16))
    w, wf = np.zeros(C, np.uint16), np.zeros(C, np.float32)
    bfp_ = np.zeros(R * C // 8 * 9, np.uint8)
    q, q2 = (0.0, 1.0, 0.0, 1.0), (0.0, 1.0)
    BF, F16, I8, I16 = NPU_BF16, NPU_F16, NPU_I8, NPU_I16
    valid = {
        "npu_layer_norm_bf16": (h, BF, w, w, h, R, C, 0, 1e-12),
        "npu_layer_norm_bfp16": (bfp_, w, w, bfp_, R, C),
        "npu_layer_norm_bf16_bfp16": (h, w, w, bfp_, R, C),
        "npu_rmsnorm_bf16": (h, BF, w, h, R, C, 0.1, 0.1),
        "npu_rmsnorm_bfp16": (bfp_, w, bfp_, R, C, 0.1, 0.1),
        "npu_l2_norm_bf16": (h, BF, w, w, h, R, C),
        "npu_qdq_l2norm_a8": (b8, I8, w, w, b8, I8, R, C, *q),
        "npu_qdq_l2norm_a16": (i16, I16, w, w, i16, I16, R, C, *q),
        "npu_add_layernorm_bf16": (h, h, BF, w, w, h, R, C, 0.1, 0),
        "npu_add_layernorm_const_bf16": (h, h, BF, w, w, h, R, C, 0.1, 0),
        "npu_qdq_add_layernorm": (b8, b8, I8, w, w, BF, b8, I8, R, C, *q, *q2, 0.1, 0),
        "npu_qdq_add_layernorm_const": (b8, I8, h, BF, w, w, b8, I8, R, C, *q, 0.1, 0),
        "npu_qdq_add_add_const_layernorm": (b8, I8, b8, I8, w, BF, w, w, b8, I8, R, C, *q, *q2,
                                            0.1, 0),
        "npu_qdq_layernorm": (b8, I8, wf, wf, b8, I8, R, C, F16, 0.0, 1.0, 0),
        "npu_layer_norm_a8_bfp16": (b8, I8, w, w, bfp_, R, C, 0.0, 1.0, 0),
    }
    c32 = [dict(C=48), dict(C=40)]
    batched = [dict(C=128, stats=1)]
    compute = [dict(compute_type=NPU_F32), dict(compute_type=NPU_FP8)]
    rules = {
        "npu_layer_norm_bf16": c32 + [
            dict(in_type=I8), dict(C_real=65), dict(C_real=-1), dict(in_type=F16, C_real=32),
            dict(epsilon=1e-5), dict(in_type=NPU_FP8, C=32), dict(C=0, rows=0)],
        "npu_layer_norm_bfp16": c32, "npu_layer_norm_bf16_bfp16": c32,
        "npu_rmsnorm_bf16": c32 + [dict(in_type=NPU_F32)], "npu_rmsnorm_bfp16": c32,
        "npu_l2_norm_bf16": c32 + [dict(in_type=NPU_FP8, C=96)],
        "npu_qdq_l2norm_a8": c32 + [dict(in_type=I16), dict(out_type=I16)],
        "npu_qdq_l2norm_a16": c32 + [dict(in_type=I8), dict(out_type=I8)],
        "npu_add_layernorm_bf16": batched + [dict(in_type=NPU_FP8, C=60)],
        "npu_add_layernorm_const_bf16": batched + [dict(in_type=NPU_F32)],
        "npu_qdq_add_layernorm": batched + compute + [dict(in_type=NPU_FP8)],
        "npu_qdq_add_layernorm_const": batched + compute + [dict(out_type=BF)],
        # an integer a has the type of b, a float a the compute type
        "npu_qdq_add_add_const_layernorm": batched + compute[1:] + [
            dict(a_type=I16), dict(a_type=NPU_U8), dict(a_type=F16)],
        "npu_qdq_layernorm": compute[1:] + [
            dict(in_type=I16, variant=4), dict(C=160, variant=4), dict(compute_type=BF, variant=4),
            dict(C=832, variant=4), dict(C=128, variant=1), dict(C=40, variant=2),
            dict(C=12, variant=2), dict(C=24, variant=3), dict(compute_type=BF, variant=5),
            dict(C=1024, variant=5), dict(C=1032, compute_type=BF, variant=5),
            dict(rows=0, in_type=I16, variant=4)],
        "npu_layer_norm_a8_bfp16": c32 + [dict(in_type=I16), dict(C=128, variant=1),
                                          dict(variant=2)],
    }
    check_bad_args("layernorm.h", valid, rules, dict.fromkeys(valid, [dict(rows=0)]))

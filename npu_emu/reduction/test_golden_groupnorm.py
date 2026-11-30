# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""reduction/groupnorm.h entry points against golden_groupnorm.py, byte for byte."""

import numpy as np
import pytest

import edge as ed
import golden_groupnorm as gg
from golden_float_cvt import store_float
from golden_mmac import load_any
from npu import I64, NPU_BF16, NPU_F16, NPU_F32, NPU_FP8, NPU_I8, NPU_I16, OUT, OUT2
from npu import f32 as f
from reduction_testing import RNG  # noqa: F401 (for matmul/)
from reduction_testing import check_bad_args, coef_cases, norm_cases, weights
from testing import INT as IT
from testing import call_n
from testing import same_bytes as assert_same

f32 = np.float32
TYPE = {"bf16": (NPU_BF16, np.uint16), "f16": (NPU_F16, np.uint16),
        "fp8": (NPU_FP8, np.uint8), "f32": (NPU_F32, np.float32), **IT}


def code(t):
    return TYPE[t][0]


def run(name, *args, n, t, n2=0):
    return call_n(name, *args, n=n, dt=TYPE[t][1], n2=n2)


def check(name, t, want, *args):
    """Entry `name` against want, output type t."""
    assert_same(run(name, *args, n=want.size, t=t), want.astype(TYPE[t][1]))


# One case of an entry (and of the entries computing the same) against its model; weights and
# tensors are stored values.

def check_in(x, io, alpha, beta, sv_hw, split, N, act, slope, amad=()):
    """Float instance norm; amad: the stored add1_act, add2, add1_const."""
    ab = ab_of(io)
    base = "instance_norm_add_mul_add_sd" if amad else "instance_norm_sd"
    want = getattr(gg, base + "_bf16")(
        x, io, load_any(alpha, ab), load_any(beta, ab),
        *(load_any(v, t) for v, t in zip(amad, (io, io, ab))), sv_hw, split, N, act, slope)
    for name in (f"npu_{base}_bf16", f"npu_{base}_opt_stage2_ifm_bf16"):
        check(name, io, want, x, code(io), alpha, beta, *amad, OUT, *sizes(x), I64(sv_hw), split,
              I64(N), act, slope)


def check_in_qdq(x, io, ct, alpha, beta, sv_hw, split, N, q, act, slope, amad=()):
    """Quantized instance norm; q: dq_zp, dq_sc, q_zp, q_sc (dq2_zp, dq2_sc with amad)."""
    base = "qdq_instance_norm_add_mul_add_sd" if amad else "qdq_instance_norm_sd"
    ops = (*amad[:2], load_any(amad[2], ct)) if amad else ()
    want = getattr(gg, base)(x, io, load_any(alpha, ct), load_any(beta, ct), ct, *ops, sv_hw,
                             split, N, *q, act, slope)
    for name in [f"npu_{base}"] + [f"npu_{base}_opt_stage2_ifm"] * (split in BF16_SPLITS):
        check(name, io, want, x, code(io), alpha, beta, code(ct), *amad, OUT, *sizes(x),
              I64(sv_hw), split, I64(N), *q, act, slope)


def check_double(x, io, ct, alpha, beta, sv_hw, split, N, q, act, slope):
    """The two-output entry; q: dq_zp, dq_sc, q_zp, q_sc, q2_zp, q2_sc."""
    want = gg.qdq_instance_norm_sd_opt_stage2_ifm_double_out(
        x, io, load_any(alpha, ct), load_any(beta, ct), ct, sv_hw, split, N, *q, act,
        slope)
    got = run("npu_qdq_instance_norm_sd_opt_stage2_ifm_double_out", x, code(io), alpha, beta,
              code(ct), OUT, OUT2, *sizes(x), I64(sv_hw), split, I64(N), *q, act, slope,
              n=x.size, n2=x.size, t=io)
    for a, b in zip(got, want):
        assert_same(a, b.astype(IT[io][1]))


def check_stream(x, ab, alpha, beta):
    check("npu_instance_norm_stream_bf16", "bf16",
          gg.instance_norm_stream_bf16(x, load_any(alpha, ab), load_any(beta, ab)),
          x, alpha, beta, code(ab), OUT, *sizes(x))


def check_qdq_stream(x, io, ab, alpha, beta, *q):
    """q: dq_sc, q_sc, dq_offset, q_zp, relu_alpha."""
    want = gg.qdq_instance_norm_stream(x, io, load_any(alpha, ab), load_any(beta, ab), *q)
    check("npu_qdq_instance_norm_stream", io, want, x, code(io), alpha, beta, code(ab), OUT,
          *sizes(x), *q)


def check_gn(x, io, alpha, beta, cg, sv, N, split, eps, act):
    ab = ab_of(io)
    want = gg.groupnorm_sd_bf16(x, io, load_any(alpha, ab), load_any(beta, ab), cg, sv, N, split,
                                eps, act)
    check("npu_groupnorm_sd_bf16", io, want, x, code(io), alpha, beta, OUT, *sizes(x), I64(cg),
          I64(sv), I64(N), split, eps, act)


def check_qdq_gn_sd(x, io, ct, alpha, beta, cg, sv, N, split, eps, q, act):
    want = gg.qdq_groupnorm_sd(x, io, load_any(alpha, ct), load_any(beta, ct), ct, cg, sv, N,
                               split, eps, *q, act)
    check("npu_qdq_groupnorm_sd", io, want, x, code(io), alpha, beta, code(ct), OUT, *sizes(x),
          I64(cg), I64(sv), I64(N), split, eps, *q, act)


def check_qdq_gn(x, io, alpha, beta, cg, sv, eps, q):
    want = gg.qdq_groupnorm(x, io, load_any(alpha, "bf16"), load_any(beta, "bf16"), cg, sv, eps, *q)
    check("npu_qdq_groupnorm", io, want, x, code(io), alpha, beta, OUT, *sizes(x), I64(cg),
          I64(sv), eps, *q)


def check_stage2(x, io, ct, S, S2, alpha, beta, a1, a2, cst, N, q, act, slope):
    """q: dq_zp, dq_sc, q_zp, q_sc, dq2_zp, dq2_sc."""
    want = gg.qdq_ConvInstanceNormAddMulAdd_Stage2(
        x, io, S, S2, load_any(alpha, ct), load_any(beta, ct), ct, a1, a2, load_any(cst, ct), N,
        *q, act, slope)
    check("npu_qdq_ConvInstanceNormAddMulAdd_Stage2", io, want, x, code(io), S, S2, alpha, beta,
          code(ct), a1, a2, cst, OUT, *sizes(x), I64(N), *q, act, slope)


def sizes(x):
    return I64(x.shape[0]), I64(x.shape[1])


def sv_rows(split_mode, T):
    return {0: 12, 1: 4, 2: 2, 3: 3, -1: 1}[split_mode] * T


IN_SPLITS = [0, 1, 2, 3, -1]
BF16_SPLITS = [0, 1, 2]


def ab_of(io):
    """alpha / beta type of the float entries: io, f16 for fp8."""
    return "f16" if io in ("f16", "fp8") else "bf16"


ACTS = [(0, 0.0), (1, 0.0), (3, f(0.0123)), (3, 1.0)]


@pytest.mark.parametrize("io", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("split", BF16_SPLITS)
@pytest.mark.parametrize("amad", [False, True])
def test_in_bf16(io, split, amad):
    """The special slopes run on the edge lines."""
    ab = ab_of(io)
    C, sv_hw, pad = 64, 6, 5
    hw = sv_rows(split, 2) * sv_hw
    types = [ab, ab] + [io, io, ab] * amad
    for i, (x, (alpha, beta, *ops)) in enumerate(norm_cases(io, (hw, C), 0, types, C)):
        x[hw - pad:] = 0
        acts = ACTS + [(3, f(c)) for c in ed.COEFS if i == 0 and split == 2]
        for act, slope in acts:
            check_in(x, io, alpha, beta, sv_hw, split, hw - pad, act, slope, ops)


@pytest.mark.parametrize("io", ["i8", "u16"])
def test_in_qdq_saturate(io):
    """Saturating and vanishing output scales, rounding ties."""
    C, sv_hw, hw = 32, 4, 48
    x = ed.lines(io, (hw, C), 0)
    alpha, beta = weights(C, "bf16", -2, 2), weights(C, "bf16", -10, 10)
    for qs, qz in ((f(1000.3), 3.0), (f(1e-3), 0.5), (f(0.5), 0.5)):
        check_in_qdq(x, io, "bf16", alpha, beta, sv_hw, 0, hw, (1.0, f(0.0123), qz, qs), 0, 0.0)


QDQ = [  # (dq_zp, dq_sc, q_zp, q_sc)
    (3.0, f(0.0123), 2.0, f(1 / 0.0371)),
    (2.0, f(0.2), 1.0, f(1 / 0.3)),
    (30502.0, f(0.000258591725), 968.0, f(1 / 0.00290053268)),
]


def qdq_for(io, k):
    zp, sc, qz, qs = QDQ[k]
    if io in ("i8", "u8"):
        zp, qz = (min(zp, 100.0), min(qz, 100.0))
        sc = f(sc * 64) if k == 2 else sc
    if io in ("i8", "i16"):
        zp, qz = zp - 2 * zp // 3, qz - 2 * qz // 3
    return zp, sc, qz, qs


@pytest.mark.parametrize("io", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("ct", ["f32", "bf16", "f16"])
@pytest.mark.parametrize("split", IN_SPLITS)
def test_in_qdq(io, ct, split):
    C, sv_hw, pad = 64, 4, 3
    hw = sv_rows(split, 2) * sv_hw
    N = hw - pad
    for x, (alpha, beta) in norm_cases(io, (hw, C), 0, [ct, ct], C):
        for act, slope in ACTS[:3]:
            q = qdq_for(io, (IN_SPLITS.index(split) + len(ct) + act) % len(QDQ))
            x[N:] = int(q[0])
            check_in_qdq(x, io, ct, alpha, beta, sv_hw, split, N, q, act, slope)
            if split in BF16_SPLITS:  # double out: plain, then activated with another quantizer
                q2 = (7.0 if io in ("u8", "u16") else -7.0, f(1 / 0.0517))
                check_double(x, io, ct, alpha, beta, sv_hw, split, N, (*q, *q2), act, slope)


# dq_zp, dq_sc, q_zp, q_sc, then the second dequantizer (or quantizer) zp, sc and the slope
QDQ_COEFS = (3.0, 0.0123, 2.0, 1 / 0.0371, -7.0, 0.05, 0.0123)
INTS = ["i8", "u8", "i16", "u16"]


@pytest.mark.parametrize("io", INTS)
@pytest.mark.parametrize("ct", ["f32", "bf16", "f16"])
def test_in_qdq_coeffs(io, ct):
    """One coefficient in turn special; the integer types share the cases."""
    C, sv_hw, hw = 32, 4, 16
    x = ed.lines(io, (hw, C), 0)
    alpha, beta, a1, a2, cst = (weights(C, t) for t in (ct, ct, io, io, ct))
    for *q, slope in coef_cases(QDQ_COEFS, INTS.index(io), 4):
        check_double(x, io, ct, alpha, beta, sv_hw, 1, hw, q, 3, slope)
        check_in_qdq(x, io, ct, alpha, beta, sv_hw, 1, hw, q, 3, slope, (a1, a2, cst))
        if q[4:] == [-7.0, f(0.05)]:
            check_in_qdq(x, io, ct, alpha, beta, sv_hw, 1, hw, q[:4], 3, slope)


@pytest.mark.parametrize("io", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("ct", ["f32", "bf16", "f16"])
@pytest.mark.parametrize("split", [0, 1, 2])
def test_in_qdq_amad(io, ct, split):
    C, sv_hw, pad = 64, 4, 2
    hw = sv_rows(split, 1) * sv_hw
    q = (*qdq_for(io, 1), 3.0, f(0.4))
    for x, (alpha, beta, *ops) in norm_cases(io, (hw, C), 0, [ct, ct, io, io, ct], C):
        for act, slope in ((0, 0.0), (3, f(0.01))):
            check_in_qdq(x, io, ct, alpha, beta, sv_hw, split, hw - pad, q, act, slope, ops)


@pytest.mark.parametrize("ab", ["bf16", "f32"])
@pytest.mark.parametrize("hw", [64, 250])
def test_in_stream_bf16(ab, hw):
    for x, (alpha, beta) in norm_cases("bf16", (hw, 64), 0, [ab, ab], 64):
        check_stream(x, ab, alpha, beta)


@pytest.mark.parametrize("io", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("ab", ["bf16", "f32"])
def test_in_stream_qdq(io, ab):
    zp, sc, qz, qs = qdq_for(io, 0)
    q = (sc, qs, f(-zp * float(sc)), qz)
    for x, (alpha, beta) in norm_cases(io, (128, 64), 0, [ab, ab], 64):
        for relu_alpha in (1.0, 0.0, f(0.1)):
            check_qdq_stream(x, io, ab, alpha, beta, *q, relu_alpha)
    x, alpha, beta = ed.lines(io, (64, 32), 0), weights(32, ab), weights(32, ab)
    for c in coef_cases((*q, 0.1), INTS.index(io), 4):
        check_qdq_stream(x, io, ab, alpha, beta, *c)


@pytest.mark.parametrize("io", ["bf16", "f16", "fp8"])
@pytest.mark.parametrize("split", [0, 1, 2])
@pytest.mark.parametrize("act", [0, 5])
def test_gn_bf16_sd(io, split, act):
    G, cg, sv, pad = 16, 4, 64, 16
    l = sv_rows(split, 1) * sv
    for x, (alpha, beta) in norm_cases(io, (G, l), 1, [ab_of(io)] * 2, G * cg):
        x[:, l - pad:] = 0
        check_gn(x, io, alpha, beta, cg, sv, l - pad, split, f(1e-5), act)
    if split == 1:
        x = ed.lines(io, (G, l))
        for eps in ed.COEFS:
            check_gn(x, io, alpha, beta, cg, sv, l, split, f(eps), act)


@pytest.mark.parametrize("io", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("ct", ["f32", "bf16", "f16"])
@pytest.mark.parametrize("split", [-1, 0, 1, 2, 3])
def test_gn_qdq_sd(io, ct, split):
    G, cg, sv = 16, 4, 64
    l = sv_rows(split, 1 if split in (0, 1) else 2) * sv
    q = qdq_for(io, 1 if split % 2 else 2)
    pad = 64 if split == 1 else 0
    for x, (alpha, beta) in norm_cases(io, (G, l), 1, [ct, ct], G * cg):
        x[:, l - pad:] = int(q[0])
        for act in (0, 5):
            check_qdq_gn_sd(x, io, ct, alpha, beta, cg, sv, l - pad, split, f(1e-5), q, act)


@pytest.mark.parametrize("io", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("ct", ["f32", "bf16", "f16"])
def test_gn_qdq_coeffs(io, ct):
    """The epsilon or one quantization coefficient in turn special; the integer types share the
    cases."""
    G, cg, sv, l = 16, 4, 64, 128
    x = ed.lines(io, (G, l))
    alpha, beta = weights(G * cg, ct), weights(G * cg, ct)
    cases = coef_cases((1e-5, 3.0, 0.0123, 2.0, 1 / 0.0371), INTS.index(io), 4)
    for i, (eps, *q) in enumerate(cases):
        check_qdq_gn_sd(x, io, ct, alpha, beta, cg, sv, l, 2, eps, q, 5 if i % 2 else 0)
        if ct == "bf16":
            check_qdq_gn(x, io, alpha, beta, cg, sv, eps, q)


@pytest.mark.parametrize("io", ["i8", "u8", "i16", "u16"])
def test_gn_qdq(io):
    G, cg, sv, l = 16, 6, 192, 768
    for x, (alpha, beta) in norm_cases(io, (G, l), 1, ["bf16"] * 2, G * cg):
        check_qdq_gn(x, io, alpha, beta, cg, sv, f(1e-5), qdq_for(io, 1))


@pytest.mark.parametrize("io", ["bf16", "f16", "fp8"])
def test_gn_silu_sweep(io):
    """SiLU over a dense symmetric sweep (mean 0, alpha 1, beta 0)."""
    ab = ab_of(io)
    l = 1024
    base = np.linspace(-12, 12, l // 2).astype(f32)
    x = store_float(np.concatenate([base, -base]).reshape(1, l), io)
    one, zero = store_float(np.ones(1, f32), ab), store_float(np.zeros(1, f32), ab)
    check_gn(x, io, one, zero, 1, 64, l, 1, f(1e-5), 5)


@pytest.mark.parametrize("io", ["i16", "u16"])
@pytest.mark.parametrize("ct", ["f16", "bf16"])
def test_conv_in_stage2(io, ct):
    """The statistics of the image, then edge values for them."""
    hw, C = 96, 64
    q = (*qdq_for(io, 1), 1.0, f(0.3))
    types = [ct, ct, io, io, ct]
    for x, w in norm_cases(io, (hw, C), 0, types, C):
        S, S2 = gg.in_sd_stats(gg.dq(x, q[1], q[0], ct), 1, 8)
        check_stage2(x, io, ct, S, S2, *w, hw - 3, q, 3, f(0.02))
    x, w = ed.edge(io, (hw, C)), [weights(C, t) for t in types]
    for *c, slope in coef_cases(QDQ_COEFS, io == "u16", 2):
        check_stage2(x, io, ct, S, S2, *w, hw, c, 3, slope)
    for N in (hw, 1):
        check_stage2(x, io, ct, ed.edge("f32", C, 0), ed.edge("f32", C, 1), *w, N, q, 3, f(0.02))


def cancel_chains(rng, nblk, sv, C, nbig, big, small):
    """(nblk * sv, C): each accumulator chain of a block holds nbig x +big, then values of
    `small()`, then nbig x -big, so that the low bits of the small values meet the
    rounding of a large running sum and the large terms cancel afterwards."""
    k = np.arange(sv // 2)
    sign = np.repeat(np.where(k < nbig, 1, np.where(k >= sv // 2 - nbig, -1, 0)), 2)
    v = np.where(sign[None, :, None] != 0, sign[None, :, None] * big, small((nblk, sv, C)))
    return v.reshape(nblk * sv, C)


def mmac_sums_differ(X, split, sv_hw, add):
    """The x sums accumulated in the matrix unit differ from fp32 adds on X."""
    return (gg.in_sd_stats(X, split, sv_hw, add)[0] != gg.in_sd_stats(X, split, sv_hw)[0]).any()


@pytest.mark.parametrize("split", [1, 2])
def test_in_bf16_fp8_mmac_sums(split):
    """fp8 x sums ride the identity MMAC: running sums of 2^15 drop a 2^-9 tie."""
    rng = np.random.default_rng(91)
    C, sv_hw = 32, 400
    nblk = sv_rows(split, 1)
    v = cancel_chains(rng, nblk, sv_hw, C, 76, 448.0, lambda s: (
        rng.integers(1, 16, s) * rng.choice([-1, 1], s) * 2.0 ** -9).astype(f32))
    x = store_float(v.astype(f32), "fp8")
    hw = x.shape[0]
    assert mmac_sums_differ(load_any(x, "fp8"), split, sv_hw, gg.mmac_add_bf16)
    alpha = store_float(np.full(C, 4096.0, f32), "f16")
    beta = store_float(np.zeros(C, f32), "f16")
    check_in(x, "fp8", alpha, beta, sv_hw, split, hw, 0, 0.0)


@pytest.mark.parametrize("split", [-1, 0, 1, 2, 3])
def test_in_qdq_bf16_mmac_sums(split):
    """bf16-compute x sums ride the identity MMAC; f16 compute keeps fp32 adds."""
    rng = np.random.default_rng(92)
    C, sv_hw, pad, io = 32, 64, 3, "i16"
    nblk = sv_rows(split, 2 if split in (-1, 2) else 1)
    x = cancel_chains(rng, nblk, sv_hw, C, 8, 32767,
                      lambda s: rng.integers(-7, 8, s)).astype(IT[io][1])
    hw = x.shape[0]
    zp, sc, qz, qs = 0.0, f(float.fromhex("0x1.fep-12")), 0.0, f(1e7)
    for ct in ("bf16", "f16"):
        alpha = weights(C, ct, -2, 2)
        beta = store_float(np.zeros(C, f32), ct)
        check_in_qdq(x, io, ct, alpha, beta, sv_hw, split, hw - pad, (zp, sc, qz, qs), 0, 0.0)
        if ct == "bf16":
            assert mmac_sums_differ(gg.dq(x, sc, zp, ct), split, sv_hw, gg.mmac_add_channels)


def test_in_qdq_mmac_overflow():
    """An x past the bf16 range reaches the 32 channels its MMAC reads, not the next block."""
    C, sv_hw, hw = 96, 4, 16
    x = np.random.default_rng(93).integers(-3, 4, (hw, C)).astype(np.int16)
    x[5, 40] = 30000
    zp, sc = 0.0, f(1e35)
    S = gg.in_sd_stats(gg.dq(x, sc, zp, "bf16"), 1, sv_hw, gg.mmac_add_channels)[0]
    assert np.isnan(np.delete(S[32:64], 8)).all() and np.isinf(S[40])
    assert np.isfinite(np.delete(S, slice(32, 64))).all()
    alpha, beta = weights(C, "bf16"), weights(C, "bf16", 10, 90)
    for q in ((zp, sc, 0.0, 1.0), (zp, f(1e34), 0.0, 1.0), (zp, f(-1e35), 5.0, 100.0)):
        check_in_qdq(x, "i16", "bf16", alpha, beta, sv_hw, 1, hw, q, 0, 0.0)


def test_bad_args():
    hw, C, sv = 48, 32, 4          # split_mode 0 / 1 / 2 / 3 / -1 all fit 12 chunks
    xb, xi = np.zeros((hw, C), np.uint16), np.zeros((hw, C), np.int16)
    w, wf, ai = (np.zeros(C, d) for d in (np.uint16, np.float32, np.int16))
    BF, F16, I16 = NPU_BF16, NPU_F16, NPU_I16
    q, q2, act = (0.0, 1.0, 0.0, 1.0), (0.0, 1.0), (0, 0.0)
    size, group = (hw, C, sv, 0, hw), (2, 512, 4, 128)
    bf, qdq = (xb, BF, w, w), (xi, I16, w, w, BF)
    ins, qin = "npu_instance_norm_", "npu_qdq_instance_norm_"
    opt = "_opt_stage2_ifm"
    st2 = "npu_qdq_ConvInstanceNormAddMulAdd_Stage2"
    valid = {
        ins + "sd_bf16": (*bf, xb, *size, *act), ins + "sd" + opt + "_bf16": (*bf, xb, *size, *act),
        **{ins + "add_mul_add_sd" + v + "_bf16": (*bf, w, w, w, xb, *size, *act)
           for v in ("", opt)},
        **{qin + "sd" + v: (*qdq, xi, *size, *q, *act) for v in ("", opt)},
        qin + "sd" + opt + "_double_out": (*qdq, xi, xi, *size, *q, *q2, *act),
        **{qin + "add_mul_add_sd" + v: (*qdq, ai, ai, w, xi, *size, *q, *q2, *act)
           for v in ("", opt)},
        ins + "stream_bf16": (xb, w, w, BF, xb, hw, C),
        qin + "stream": (*qdq, xi, hw, C, 1.0, 1.0, 0.0, 0.0, 0.0),
        "npu_groupnorm_sd_bf16": (*bf, xb, *group, 512, 1, 1e-5, 0),
        "npu_qdq_groupnorm_sd": (*qdq, xi, *group, 512, 1, 1e-5, *q, 0),
        "npu_qdq_groupnorm": (xi, I16, w, w, xi, *group, 1e-5, *q),
        st2: (xi, I16, wf, wf, w, w, BF, ai, ai, w, xi, hw, C, hw, *q, *q2, *act),
    }
    # activation, element count, split plan; split_mode 3 and -1 only where the header has them
    plan = [dict(activation=5), dict(spatial_size=hw + 1), dict(spatial_size=0),
            dict(spatial_size=-1), dict(sv_hw=0),
            dict(hw=0), dict(hw=40, spatial_size=40), dict(split_mode=4)]
    fewer = [dict(split_mode=3), dict(split_mode=-1)]
    gn = [dict(sv=96), dict(sv=0), dict(cg=0), dict(cg=3), dict(l=0), dict(l=448),
          dict(l=2**32, g=2**32)]
    gn_sd = gn + [dict(activation=2), dict(div_factor=513), dict(div_factor=0), dict(split_mode=4)]
    stream = [dict(hw=7), dict(hw=0), dict(alpha_type=F16), dict(hw=2**32, c=2**32)]
    rules = {n: plan + fewer for n in valid if "instance_norm" in n and "stream" not in n}
    rules = {n: r + ([dict(ifm_type=BF), dict(compute_type=NPU_FP8)] if "qdq" in n else
                     [dict(ifm_type=NPU_I8), dict(hw=3 * 2**32, c=2**32)])
             for n, r in rules.items()}
    rules[qin + "sd"] = [r for r in rules[qin + "sd"] if r not in fewer]
    rules.update({
        ins + "stream_bf16": stream, qin + "stream": stream + [dict(ifm_type=BF)],
        "npu_groupnorm_sd_bf16": gn_sd + fewer + [dict(ifm_type=NPU_I8)],
        "npu_qdq_groupnorm_sd": gn_sd + [dict(ifm_type=BF), dict(compute_type=NPU_I8)],
        "npu_qdq_groupnorm": gn + [dict(ifm_type=BF)],
        st2: [dict(ifm_type=NPU_I8), dict(compute_type=NPU_F32), dict(activation=5),
              dict(spatial_size=0), dict(spatial_size=-1)]})
    # with given statistics hw only counts output pixels, and spatial_size is any positive count
    empty = {n: [dict(g=0) if "groupnorm" in n else dict(c=0)] for n in valid}
    empty[st2].append(dict(hw=0))
    free = ("spatial_size",)
    check_bad_args("groupnorm.h", valid, rules, empty, free)

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""exp / elu / hardsigmoid / sqrt entry points against golden_expsqrt.py, bit for bit."""

import numpy as np
import pytest

import golden_expsqrt as ge
from golden_float_cvt import f32_to_fp8
from golden_int_round import INT_RANGE, Rnd
from golden_mmac import fp8_decode_identity
from npu import I64, NPU_BF16, NPU_FP8, NPU_I8, NPU_I16, NPU_U8, NPU_U16
from testing import ALL8, ALL16, INT, int_codes, same
from unary_testing import P, check_contract, qdq_types, run8, run16, runq

f32 = np.float32
RNG = np.random.default_rng(20261115)


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_exp16_exhaustive(t):
    same(*run16("npu_elementwise_exp_bf16", ALL16, t))


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("alpha", [1.0, 0.37, 1.6732632, 0.0, 600.0, -0.5, 3e-39])
def test_elu16_exhaustive(t, alpha):
    same(*run16("npu_elementwise_elu_bf16", ALL16, t, alpha))


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("alpha,beta", [(0.2, 0.5), (1 / 6, 0.5), (0.37, 0.29), (0.0, 0.5),
                                        (-0.25, 0.5), (1.0, 0.0), (3.0, -1.0), (1e-30, 0.0)])
def test_hardsigmoid16_exhaustive(t, alpha, beta):
    same(*run16("npu_elementwise_hardsigmoid_bf16", ALL16, t, alpha, beta))


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_sqrt16_exhaustive(t):
    same(*run16("npu_sqrt_bf16", ALL16, t))


def fp8_inputs():
    """Every code alone in a group of 8, random groups with NaN codes, a ragged tail of 5."""
    alone = np.repeat(ALL8, 8)
    mixed = RNG.integers(0, 256, 8 * 64).astype(np.uint8)
    mixed[RNG.integers(0, mixed.size, 12)] = 0x7F
    mixed[RNG.integers(0, mixed.size, 12)] = 0xFF
    tail = np.array([0x38, 0x80, 0x00, 0xB8, 0x7F], np.uint8)
    return np.concatenate([alone, mixed, tail])


FP8_X = fp8_inputs()
# (ifm_scale, ofm_scale)
FP8_SCALES = [(1.0, 1.0), (1.0625, 1.0), (0.37, 0.29), (0.37, 0.0029), (1.0, 0.01),
              (2.375, 1.0), (0.0166015625, 0.015625), (3.625, 1.7), (1.0, 300.0)]


@pytest.mark.parametrize("si,so", FP8_SCALES)
def test_exp_fp8(si, so):
    same(*run8("npu_elementwise_exp_fp8", FP8_X, *ge.coeff_exp_fp8(si, so)))


@pytest.mark.parametrize("si,so", FP8_SCALES)
@pytest.mark.parametrize("alpha", [1.0, 0.83, 600.0, -0.5])
def test_elu_fp8(si, so, alpha):
    same(*run8("npu_elementwise_elu_fp8", FP8_X, *ge.coeff_elu_fp8(si, so, alpha)))


@pytest.mark.parametrize("si,so", FP8_SCALES)
@pytest.mark.parametrize("alpha,beta", [(0.2, 0.5), (1.0, 0.0), (1.5, 0.25), (-0.3, 0.5)])
def test_hardsigmoid_fp8(si, so, alpha, beta):
    same(*run8("npu_elementwise_hardsigmoid_fp8", FP8_X,
               *ge.coeff_hardsigmoid_fp8(si, so, alpha, beta)))


@pytest.mark.parametrize("si,so", FP8_SCALES + [(1.0, 0.9411764705882353),
                                                (1.0, 0.017543859649122806), (0.37, 0.0291)])
def test_sqrt_fp8(si, so):
    same(*run8("npu_elementwise_sqrt_fp8", FP8_X, ge.coeff_sqrt_fp8(si, so)))


def test_fp8_ties():
    """Output ties: away from zero for hardsigmoid, to even for sqrt."""
    x = np.repeat(np.arange(0, 0x78, dtype=np.uint8), 8)
    v = fp8_decode_identity(x) * f32(1.5)
    assert np.any(f32_to_fp8(v, Rnd.kHalfAway) != f32_to_fp8(v, Rnd.kHalfEven))
    same(*run8("npu_elementwise_hardsigmoid_fp8", x, 1.5, 0.0, 448.0))
    same(*run8("npu_elementwise_sqrt_fp8", x, 1.5))


# (s_in, zp_in, s_out, zp_out) per width
QP = {8: [(0.024, 0, 0.1, -128), (0.0371, 17, 0.00731, 3), (0.004008684190921485, 24,
                                                              0.004007086390629411, 22),
          (0.0234375, 1, 0.008470021, 0), (0.25, -3, 0.75, 100)],
      16: [(0.0001, 32768, 0.9961089494163424, 257), (0.00013, -77, 0.001, 259),
           (0.00040086841909214854, 24, 0.0004007086390629411, 22),
           (0.0009765625, 0, 0.00123, 0), (0.0137, -123, 0.0123, -5),
           (0.00015258789, -32768, 0.00015258789, -32768)]}


def check_qdq(name, bits, coeff, params):
    """Every input code of every type pair, with the coefficients coeff(*p, out_type)."""
    for it, ot in qdq_types(bits):
        for p in params:
            same(*runq(f"{name}_a{bits}", int_codes(it), it, ot, *coeff(*p, ot)), f"{it} {ot} {p}")


@pytest.mark.parametrize("bits", [8, 16])
def test_exp_qdq(bits):
    check_qdq("npu_elementwise_exp", bits, lambda *p: ge.coeff_exp_qdq(*p[:4]), QP[bits])


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("alpha", [1.0, 0.37, 2.5])
def test_elu_qdq(bits, alpha):
    check_qdq("npu_elementwise_elu", bits, lambda *p: ge.coeff_elu_qdq(*p[:4], alpha), QP[bits])


@pytest.mark.parametrize("alpha", [1.0, 0.37, 2.5, 0.0, -1.0])
def test_elu_precise(alpha):
    check_qdq("npu_elementwise_elu_precise", 16, lambda *p: ge.coeff_elu_precise(*p[:4], alpha),
              QP[16])


def test_elu_precise_against_exact():
    """Within one code of the exact elu; the table exp of the a16 elu is several codes off."""
    p, x = (0.0003, 0, 0.0001, 0), int_codes("i16")
    v = x * p[0]
    ref = np.clip(np.rint(np.where(v > 0, v, np.expm1(v)) / p[2]), -32768, 32767)
    err = [np.abs(runq(f"npu_elementwise_{n}_a16", x, "i16", "i16", *c(*p, 1.0))[0] - ref).max()
           for n, c in (("elu_precise", ge.coeff_elu_precise), ("elu", ge.coeff_elu_qdq))]
    assert err[0] <= 1 < err[1]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("alpha,beta", [(0.2, 0.5), (0.166666667, 0.5), (1.0, 0.25)])
def test_hardsigmoid_qdq(bits, alpha, beta):
    check_qdq("npu_hardsigmoid", bits,
              lambda *p: ge.coeff_hardsigmoid_qdq(*p[:4], alpha, beta, p[4]), QP[bits])


@pytest.mark.parametrize("bits", [8, 16])
def test_sqrt_qdq(bits):
    extra = [(f32(2.0 ** -20), 0, 0.001, 0), (8.0, 0, 0.5, 3)]  # fp16 subnormal / overflow
    check_qdq("npu_qdq_sqrt", bits, lambda *p: ge.coeff_sqrt_qdq(*p[:4]), QP[bits] + extra)


def test_exp_qdq_exp2_cases():
    """x = 0 and c0 = p make the exponent p; c1_out = 2^(14 - floor(log2 e)) moves e to
    [2^14, 2^15), so the int16 output shows every bit of e."""
    p = np.concatenate([np.linspace(-100, 127, 6000, dtype=f32),
                        RNG.uniform(-100, 127, 2000).astype(f32), [f32(127.0), f32(200.0)]])
    e = ge.exp2_bf16(np.minimum(p, f32(127.0)))
    assert np.all(np.isfinite(e)) and np.all(e > 0)
    k = 14 - np.floor(np.log2(e.astype(np.float64))).astype(np.int64)
    x = np.zeros(32, np.int16)
    for pv, kv in zip(p, k):
        got, want = runq("npu_elementwise_exp_a16", x, "i16", "i16", 1.0, pv, 2.0 ** int(kv), 0.0)
        assert 1 << 14 <= int(want[0]) < 1 << 15
        same(got, want)


def test_bad_args():
    n = I64(0)
    for name, co in (("npu_elementwise_exp_bf16", ()), ("npu_elementwise_elu_bf16", (1.0,)),
                     ("npu_elementwise_hardsigmoid_bf16", (0.2, 0.5)), ("npu_sqrt_bf16", ())):
        check_contract(name, P, NPU_BF16, P, n, *co, bad=[(1, NPU_FP8)])
    for name, co in (("npu_elementwise_exp_fp8", (1.0, 1.0)),
                     ("npu_elementwise_elu_fp8", (1.0, 1.0, 1.0)),
                     ("npu_elementwise_hardsigmoid_fp8", (1.0, 0.0, 1.0)),
                     ("npu_elementwise_sqrt_fp8", (1.0,))):
        check_contract(name, P, P, n, *co)
    for bits, good, bad in ((8, NPU_I8, NPU_I16), (16, NPU_U16, NPU_U8)):
        for name, co in (("npu_elementwise_exp", (1.0, 0.0, 1.0, 0.0)),
                         ("npu_elementwise_elu", (1.0, 0.0, 1.0, 0.0, 1.0, 0.0)),
                         ("npu_hardsigmoid", (1.0, 0.0, 0, 1)),
                         ("npu_qdq_sqrt", (0.0, 1.0, 0.0, 1.0))):
            check_contract(f"{name}_a{bits}", P, good, P, good, n, *co, bad=[(1, bad), (3, bad)])
    check_contract("npu_elementwise_elu_precise_a16", P, NPU_I16, P, NPU_U16, n, *[1.0] * 9,
                   bad=[(1, NPU_I8), (3, NPU_U8)])
    # hardsigmoid bounds outside the output range
    for bits, it in ((8, NPU_I8), (16, NPU_I16)):
        for ot in (f"i{bits}", f"u{bits}"):
            lo, hi = INT_RANGE[ot]
            check_contract(f"npu_hardsigmoid_a{bits}", P, it, P, INT[ot][0], n, 1.0, 0.0, lo, hi,
                           bad=[(7, lo - 1), (8, hi + 1)])

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""sigmoid / tanh entry points against golden_sigmoid.py, bit for bit."""

import numpy as np
import pytest

from golden_float_cvt import fp8_to_f32, round_float
from golden_int_round import Rnd
from golden_nlf import lut_image
import golden_sigmoid as gs
import golden_unary
from npu import I64, NPU_BF16, NPU_F16, NPU_FP8, NPU_I8, NPU_I16, NPU_U8, NPU_U16
from npu import f32 as f
from testing import ALL8, ALL16, int_codes, same
from unary_testing import P, check_contract, random_lut, run8, run16, runq

F32 = np.float32
RNG = np.random.default_rng(4242)


# (dq zero point, dq scale, q zero point, q scale): non power-of-two scales, bf16 / f16
# ties in the dq, integer ties in the q, saturation, dq overflow to inf, subnormals.
QDQ8 = [(3.0, f(0.09543454647064209), 0.0, f(1 / 0.003921241965144873)),
        (-7.0, f(0.0313), 5.0, 256.0),
        (0.0, 1.00390625, -3.0, 0.5),
        (0.0, 1.00048828125, 0.0, 2.0 ** -7),
        (128.0, f(0.051), 128.0, f(1 / 0.0039)),
        (2.5, f(0.37), 0.0, 1e5),
        (0.0, 2.0 ** -140, 0.0, 2.0 ** 130),
        (0.0, 2.0 ** -20, 1.0, 3.0),
        # dq ties that reach the output
        (0.0, 2.0 ** -12 * (1 + 2.0 ** -8), -100.0, 1.5 * 2.0 ** 19),
        (0.0, 2.0 ** -9 * (1 + 2.0 ** -8), -120.0, 2.0 ** 15)]
QDQ16 = QDQ8 + [(0.0, 2.0 ** -12 * (1 + 2.0 ** -11), 0.0, 2.0 ** 14),
                (0.0, 2.0 ** -10 * (1 + 2.0 ** -8), 0.0, 2.0 ** 12),
                (0.0, 2.0 ** -13 * (1 + 2.0 ** -11), -30000.0, 2.0 ** 18),
                (0.0, 3.0e36, 0.0, 1000.0), (0.0, 4.0, 0.0, 1000.0),
                (-1234.0, f(0.000305), 17.0, f(1 / 3.0518e-05)),
                (0.0, 2.0 ** -12, 0.0, 32768.0)]


def qdq_params(bits):
    sets = QDQ16 if bits == 16 else QDQ8
    io = (("i16", "i16"), ("u16", "u16"), ("i16", "u16")) if bits == 16 else \
        (("i8", "i8"), ("u8", "u8"), ("u8", "i8"))
    return [(it, ot, c) for it, ot in io for c in sets]


@pytest.mark.parametrize("op", ["sigmoid", "tanh"])
@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("t", [gs.BF16, gs.F16])
def test_qdq(op, bits, t):
    for it, ot, co in qdq_params(bits):
        same(*runq(f"npu_{op}_a{bits}", int_codes(it), it, ot, t, *co), f"{it} {ot} {co}")


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("t", [gs.BF16, gs.F16])
def test_qdq_tanh_sweep(bits, t):
    """Power-of-two dq scales: every compute-type code within reach of the integer inputs."""
    it = f"i{bits}"
    for k in range(-140, 120, 3) if t == gs.BF16 else range(-31, 16):
        same(*runq(f"npu_tanh_a{bits}", int_codes(it), it, it, t, 0.0, 2.0 ** k, 0.0,
                   2.0 ** 15 if bits == 16 else 127.0), f"dq scale 2^{k}")


@pytest.mark.parametrize("op", ["sigmoid", "tanh"])
@pytest.mark.parametrize("bits", [8, 16])
def test_qdq_lut(op, bits):
    extra = [(0.0, f(8.0 / 127), 0.0, 127.0), (0.0, f(4.0 / 127), 0.0, 127.0),
             (0.0, 2.0 ** -5, 0.0, 2.0 ** 9), (0.0, 2.0 ** -4, 0.0, 2.0 ** 13)]
    lut = random_lut(RNG, op == "sigmoid")
    for it, ot, co in qdq_params(bits) + [(f"i{bits}", f"i{bits}", c) for c in extra]:
        same(*runq(f"npu_qdq_{op}_lut_a{bits}", int_codes(it), it, ot, lut, *co), f"{it} {ot} {co}")


@pytest.mark.parametrize("op", ["sigmoid", "tanh"])
@pytest.mark.parametrize("t", [gs.BF16, gs.F16])
def test_lut16_exhaustive(op, t):
    same(*run16(f"npu_elementwise_{op}_lut_bf16", ALL16, t, random_lut(RNG, op == "sigmoid")))


def fp8_inputs():
    """All 256 codes in order, shuffled, and the finite codes only."""
    fin = ALL8[(ALL8 & 0x7F) != 0x7F]
    return [ALL8, RNG.permutation(ALL8), np.concatenate([fin, fin[::-1]])]


# (ifm_scale, ofm_scale_recip): powers of two, non powers of two, bf16 / f16 ties in the
# cast of the reciprocal, fp8 overflow, f16 overflow of the reciprocal, tiny scales.
FP8_SCALES = [(1.0, 8.0), (0.5, 4.0), (0.25, 2.0), (f(0.3), f(1 / 0.07)),
              (1.00390625, f(1 / 0.9961089494163424)), (1.00048828125, f(1 / 0.9995119570522206)),
              (f(0.0137), 1.00390625), (2.0 ** -6, 1.00048828125), (f(3.1), f(3.0 + 2.0 ** -9)),
              (1.0, 500.0), (2.0 ** 7, 1000.0), (1.0, 7e4), (1.0, 2.0 ** -10), (f(1e-3), f(0.013)),
              (1.0, 2.0 ** -16 * 3.0)]


@pytest.mark.parametrize("op,ct", [("sigmoid", []), ("tanh", [gs.BF16]), ("tanh", [gs.F16])])
def test_fp8(op, ct):
    lut = random_lut(RNG, op == "sigmoid")
    for x in fp8_inputs():
        for sc in FP8_SCALES:
            same(*run8(f"npu_elementwise_{op}_lut_fp8", x, lut, *ct, *sc), f"{sc}")


def below_ties(t):
    """128 compute-type values one ulp below an fp8 tie in [0.25, 1), both signs."""
    v = fp8_to_f32(np.arange(0x28, 0x38))  # fp8 values in [0.25, 1)
    ties = (v[:-1] + v[1:]) / 2
    ulp = np.where(ties >= 0.5, 2.0 ** -8, 2.0 ** -9) if t == gs.BF16 else \
        np.where(ties >= 0.5, 2.0 ** -11, 2.0 ** -12)
    y = (ties - ulp).astype(F32)
    y = np.resize(np.concatenate([y, -y]), 128)
    assert np.array_equal(round_float(y, t), y)
    return y


def test_scalar_cast(monkeypatch):
    """The cast of the reciprocal: f16 rounds ties away from zero, bf16 to even."""
    for t, r in ((gs.F16, 1.0 + 2.0 ** -11), (gs.BF16, 1.0 + 2.0 ** -8)):
        lut = lut_image(below_ties(t), np.zeros(128))
        got, want = run8("npu_elementwise_tanh_lut_fp8", ALL8, lut, t, 2.0 ** -3, r)
        same(got, want)
        with monkeypatch.context() as m:  # the other rounding would be visible
            m.setattr(golden_unary, "scalar_cast", lambda v, t, rnd: round_float(
                F32(v), t, Rnd.kHalfEven if t == gs.F16 else Rnd.kHalfAway))
            assert np.any(gs.elementwise_tanh_lut_fp8(ALL8, lut, t, 2.0 ** -3, f(r)) != want)


@pytest.mark.parametrize("entries", [1, 2, 33, 1806, 32767, 32768])
def test_lut_a16(entries):
    t = RNG.integers(-32767, 32768, entries).astype(np.int16)
    t[0] = 0
    got, want = runq("npu_elementwise_lut_a16", int_codes("i16"), "i16", "i16", t, entries)
    same(got, want)
    assert got[0] == -t[-1] and got[-1] == t[-1]  # x = -32768 reads the last entry, as 32767


def test_bad_args():
    n = I64(0)
    co = (0.0, 1.0, 0.0, 1.0)
    for op in ("sigmoid", "tanh"):
        for bits, good, bad in ((8, NPU_I8, NPU_I16), (16, NPU_I16, NPU_U8)):
            check_contract(f"npu_{op}_a{bits}", P, good, P, good, n, NPU_BF16, *co,
                           bad=[(1, bad), (3, bad), (5, NPU_FP8)])
            check_contract(f"npu_qdq_{op}_lut_a{bits}", P, good, P, P, good, n, *co,
                           bad=[(1, bad), (4, bad)])
        check_contract(f"npu_elementwise_{op}_lut_bf16", P, NPU_BF16, P, P, n, bad=[(1, NPU_FP8)])
    check_contract("npu_elementwise_lut_a16", P, NPU_I16, P, P, NPU_I16, n, 32768,
                   bad=[(1, NPU_U16), (4, NPU_U16), (1, NPU_I8), (6, 0), (6, 32769)])
    check_contract("npu_elementwise_sigmoid_lut_fp8", P, P, P, n, 1.0, 1.0)
    check_contract("npu_elementwise_tanh_lut_fp8", P, P, P, n, NPU_F16, 1.0, 1.0,
                   bad=[(4, NPU_I8)])

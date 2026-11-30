# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""SigTanh / SiLU entry points against golden_silu.py, bit for bit."""

import numpy as np
import pytest

from golden_block_fp import encode_bfp16
from golden_float_cvt import bf16_to_f32, scalar_cast
from golden_int_round import Rnd
from golden_mmac import decode_bfp16_identity
import golden_silu as gs
from npu import I64, NPU_BF16, NPU_F16, NPU_FP8, NPU_I8, NPU_I16, NPU_U8, NPU_U16
from testing import ALL8, ALL16, int_codes, same
from unary_testing import P, SIGTANH_K, bfp16_inputs, check_contract, run8, run16, runb, runq

RNG = np.random.default_rng(4242)
F32 = np.float32


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("act", [gs.SIGMOID, gs.TANH])
def test_sigtanh_bf16_all(t, act):
    same(*run16("npu_sigtanh_bf16", ALL16, t, act))


def test_sigtanh_bf16_zero():
    """sigmoid(+-0) = e(0) = 0.5 + 2^-12 for both zeros."""
    z = np.array([0x0000, 0x8000], np.uint16)
    assert run16("npu_sigtanh_bf16", z, "f16", gs.SIGMOID)[0].tolist() == [0x3801, 0x3801]


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_silu_bf16_all(t):
    same(*run16("npu_silu_bf16", ALL16, t, 0))


def test_silu_bf16_accuracy_mode():
    """Every bf16 code; the result is within a relative 2% of x * sigmoid(x) on [-8, 8]."""
    got, want = run16("npu_silu_bf16", ALL16, "bf16", 1)
    same(got, want)
    x, y = bf16_to_f32(ALL16).astype(np.float64), bf16_to_f32(got)
    m = (np.abs(x) <= 8) & (np.abs(x) > 1e-3)
    ref = x[m] / (1 + np.exp(-x[m]))
    assert np.max(np.abs(y[m] / ref - 1)) < 0.02


def test_silu_nan_codes():
    """SiLU(+-inf) and NaN inputs give the NaN of the last multiply-add: positive for an infinity,
    negative for a NaN of either sign."""
    x = np.array([0x7C00, 0xFC00, 0x7E00, 0xFE01], np.uint16)
    assert run16("npu_silu_bf16", x, "f16", 0)[0].tolist() == [0x7C01, 0x7C01, 0xFC01, 0xFC01]
    x = np.array([0x7F80, 0xFF80, 0x7FC0, 0xFF81], np.uint16)
    for mode in (0, 1):
        assert run16("npu_silu_bf16", x, "bf16", mode)[0].tolist() == [0x7F81, 0x7F81, 0xFF81,
                                                                      0xFF81]


def all_bf16_as_bfp16():
    """Every finite bf16 value as the first value of an otherwise zero block."""
    codes = ALL16[((ALL16 >> 7) & 0xFF) < 0xFF]
    v = bf16_to_f32(codes)
    blk = encode_bfp16(np.repeat(v, 8) * np.tile(np.array([1, 0, 0, 0, 0, 0, 0, 0], F32),
                                                 v.size), Rnd.kHalfEven)
    return blk


@pytest.mark.parametrize("op", ["sigmoid", "tanh", "silu"])
@pytest.mark.parametrize("kind", ["random", "allbf16"])
def test_bfp16(op, kind):
    blk = bfp16_inputs(RNG, 2048) if kind == "random" else all_bf16_as_bfp16()
    if op == "silu":
        same(*runb("npu_silu_bfp16", blk))
    else:
        same(*runb("npu_sigtanh_bfp16", blk, gs.TANH if op == "tanh" else gs.SIGMOID))


def test_bfp16_alignment():
    """A block 18+ exponents below its vector maximum loses mantissa bits; 17 below does
    not."""
    blk = np.zeros((16, 9), np.uint8)
    blk[:, 0] = 120
    blk[0, 0] = 140                                      # vector 0 max: 140
    blk[1, 0] = 122                                      # 18 below: 1 bit lost
    blk[2, 0] = 123                                      # 17 below: exact
    blk[1, 1:] = np.array([1, 3, 5, -1, -3, 127, -128, 2], np.int8).view(np.uint8)
    blk[2, 1:] = blk[1, 1:]
    x = decode_bfp16_identity(blk.reshape(-1)).reshape(16, 8)
    assert (x[1] * F32(2.0 ** 11)).tolist() == [0, 4, 4, 0, -4, 128, -128, 2]
    assert (x[2] * F32(2.0 ** 10)).tolist() == [1, 3, 5, -1, -3, 127, -128, 2]


FP8_CODES = np.concatenate([ALL8[(ALL8 & 0x7F) != 0x7F]] * 16)          # 4064, no NaN
FP8_NAN = np.concatenate([ALL8, RNG.permutation(ALL8)])                  # NaN groups


@pytest.mark.parametrize("act", [gs.SIGMOID, gs.TANH])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.5, 0.5), (0.3, 0.47058823529411764),
                                    (0.7, 0.002127659574468085), (0.011, 3.3),
                                    (2.7, 0.0037)])
@pytest.mark.parametrize("codes", ["all", "nan"])
def test_sigtanh_fp8(act, scales, codes):
    c = FP8_CODES if codes == "all" else FP8_NAN
    (lit1, lit2), (si, so) = SIGTANH_K[act], scales
    same(*run8("npu_elementwise_sigtanh_fp8", c, act, lit1 * si, lit2 * si * si, 1.0 / so))


@pytest.mark.parametrize("ct", ["bf16", "f16"])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.5, 0.5), (1.00390625, 0.30117647058823527),
                                    (1.00048828125, 0.6664497233973316),
                                    (0.3, 0.2997658079625293), (3.7, 0.0017),
                                    (150.0, 0.001), (0.011, 3.3)])
@pytest.mark.parametrize("codes", ["all", "nan"])
def test_silu_fp8(ct, scales, codes):
    c = FP8_CODES if codes == "all" else FP8_NAN
    same(*run8("npu_elementwise_silu_fp8", c, ct, scales[0], 1.0 / scales[1]))


def test_silu_fp8_recip_cast():
    """ofm_recip is cast half to even for bf16, half away for f16."""
    one = np.array([0x38], np.uint8)  # fp8 1.0
    for ct, rc, want_r in (("bf16", 1 + 2 ** -8 + 2 ** -9, 1 + 2 ** -7),
                           ("f16", 1.5 + 2 ** -11, 1.5 + 2 ** -10)):
        assert scalar_cast(rc, ct, Rnd.kHalfAway)[()] == F32(want_r)
        same(*run8("npu_elementwise_silu_fp8", one, ct, 1.0, rc), f"recip {ct}")


# (dq_zp, dq_scale, q_zp, ofm_scale) per input width
QP8 = [(1, 0.0434375, 0, 0.008470021), (128, 0.1034375, 128, 0.008470021),
       (-128, 0.00608058413490653, -128, 0.008470021188259125), (3, 0.3, 7, 1 / 61.0),
       (0, 0.0625, 0, 1 / 256.0), (-17, 0.75, 100, 0.002)]
QP16 = [(1, 0.000183, 0, 0.008470021), (32768, 0.000183, 32768, 0.008470021),
        (22401, 3.76372663595248e-05, 32768, 3.0517578125e-05),
        (-30, 0.00608058413490653, 30, 0.008470021188259125),
        (0, 0.00146484375, 0, 0.0009765625), (30658, 0.0005181971937417984, 994,
                                              0.00028002934413962066),
        (0, 0.01, 0, 1e-5), (-1000, 0.003, 12, 3e-6)]


def qdq_cases():
    """(input codes, type, coefficients (dq_zp, dq_sc, q_zp, q_sc)) of every width."""
    for t in ("i8", "u8", "i16", "u16"):
        for zp, s, qzp, os_ in QP8 if t.endswith("8") else QP16:
            yield int_codes(t), t, (zp * 1.0, s, qzp * 1.0, 1.0 / os_)


@pytest.mark.parametrize("ct", ["bf16", "f16"])
@pytest.mark.parametrize("act", [gs.SIGMOID, gs.TANH])
def test_qdq_sigtanh(ct, act):
    # arbitrary fp32 coefficients near the fixed ones
    k1, k2 = SIGTANH_K[act]
    k = (894.00097656, k1 * 1.1, k2 * 1.3) if act == 0 else (894.00097656, k1 * 0.9, k2 * 1.05)
    for x, t, co in qdq_cases():
        same(*runq(f"npu_qdq_sigtanh_a{t[1:]}", x, t, t, act, ct, *co, *k), f"{t} {co}")


@pytest.mark.parametrize("ct", ["bf16", "f16"])
def test_qdq_silu(ct):
    for x, t, co in qdq_cases():
        same(*runq(f"npu_qdq_silu_exp2_a{t[1:]}", x, t, t, ct, *co), f"{t} {co}")


def test_qdq_mixed_sign():
    """Input and output signedness are independent."""
    same(*runq("npu_qdq_silu_exp2_a8", int_codes("i8"), "i8", "u8", "bf16", -3.0, 0.05, 128.0,
               1 / 0.01))


def test_q_round_half_away():
    """q rounds half away from zero: y = 0.5 / -0.5 / 1.5 / 2.5 with q_scale 1."""
    x = np.array([1, -1, 3, 5, -5], np.int8)
    same(*runq("npu_qdq_silu_exp2_a8", x, "i8", "i8", "bf16", 0.0, 64.0, 0.0, 1.0 / 64))


# QP16 plus the fine output scales the fp32 kernel targets
QP_F32 = QP16 + [(52831, 6.3107771e-05, 21936, 1.26942959e-05),
                 (33504, 0.00156915537, 361, 0.00077118905),
                 (51038, 0.000553291291, 2199, 0.000126606683), (-7, 0.05, -20000, 0.0001)]


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("ti", ["i16", "u16"])
@pytest.mark.parametrize("to", ["i16", "u16"])
def test_qdq_silu_fp32(mode, ti, to):
    for zp, s, qzp, os_ in QP_F32:
        same(*runq("npu_qdq_silu_fp32_a16", int_codes(ti), ti, to, mode, zp * 1.0, s, qzp * 1.0,
                   1.0 / os_), f"dq scale {s}")


def test_qdq_silu_fp32_scalar_sqrt():
    """Codes that move by one with the correctly rounded sqrt in the constants of mode 1."""
    x = np.array([28958, 29321, 33200, 43499], np.uint16)
    got, want = runq("npu_qdq_silu_fp32_a16", x, "u16", "u16", 1, 24389.0, 4.429261025507003e-05,
                     329.0, 32947.41015625)
    same(got, want)
    assert got.tolist() == [4002, 4322, 7998, 19846]


def test_bad_args():
    n = I64(0)
    check_contract("npu_sigtanh_bf16", P, NPU_BF16, P, n, 0, bad=[(1, NPU_I8), (4, 2)])
    check_contract("npu_silu_bf16", P, NPU_BF16, P, n, 0, bad=[(1, NPU_I8), (4, 2), (4, -1)])
    check_contract("npu_silu_bf16", P, NPU_BF16, P, n, 1, bad=[(1, NPU_F16)])  # bf16 only
    # whole sub-volumes of 512 elements only
    partial = [(2, I64(v)) for v in (12, 8, 64, 448)]
    check_contract("npu_sigtanh_bfp16", P, P, n, 0, bad=partial + [(3, 2)])
    check_contract("npu_silu_bfp16", P, P, n, bad=partial)
    check_contract("npu_elementwise_sigtanh_fp8", P, P, n, 1, 1.0, 1.0, 1.0, bad=[(3, 3)])
    check_contract("npu_elementwise_silu_fp8", P, P, n, NPU_F16, 1.0, 1.0, bad=[(3, NPU_I8)])
    co = (0.0, 1.0, 0.0, 1.0)
    for bits, good, bad in ((8, NPU_I8, NPU_I16), (16, NPU_U16, NPU_U8)):
        check_contract(f"npu_qdq_sigtanh_a{bits}", P, good, P, good, n, 0, NPU_BF16, *co, 1.0, 1.0,
                       1.0, bad=[(1, bad), (3, bad), (5, 2), (6, NPU_FP8)])
        check_contract(f"npu_qdq_silu_exp2_a{bits}", P, good, P, good, n, NPU_F16, *co,
                       bad=[(1, bad), (3, bad), (5, NPU_I8)])
    check_contract("npu_qdq_silu_fp32_a16", P, NPU_I16, P, NPU_U16, n, 1, *co,
                   bad=[(1, NPU_I8), (3, NPU_U8), (5, 2)])

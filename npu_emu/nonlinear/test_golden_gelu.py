# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""GeLU / Erf entry points against golden_gelu.py, bit for bit."""

import numpy as np
import pytest

import golden_gelu as gg
from npu import I64, NPU_BF16, NPU_FP8, NPU_I8, NPU_I16, NPU_U8
from testing import ALL8, ALL16, int_codes, same
from unary_testing import P, bfp16_inputs, check_contract, qdq_types, run8, run16, runb, runq

RNG = np.random.default_rng(20261115)


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("name", ["npu_gelu_bf16", "npu_elementwise_erf_bf16"])
def test_bf16_all(name, t):
    same(*run16(name, ALL16, t))


def test_gelu_erf_spot():
    """NaN codes and the sign of zero."""
    x = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0001, 0x8001], np.uint16)
    same(run16("npu_gelu_bf16", x, "bf16")[0],
         [0x0000, 0x8000, 0x7F81, 0x7F81, 0xFF81, 0xFF81, 0x0000, 0x8000])
    # -0 and subnormals give +0; +-inf and NaN give the NaN of the MACs
    same(run16("npu_elementwise_erf_bf16", x, "bf16")[0],
         [0x0000, 0x0000, 0x7F81, 0xFF81, 0x7F81, 0xFF81, 0x0000, 0x0000])


def test_gelu_bfp16():
    same(*runb("npu_gelu_bfp16", bfp16_inputs(RNG, 2048)))


def test_gelu_bfp16_window_ties():
    """E - e = 17 + s with mantissas on the rounding ties of the window."""
    rows = []
    for s in range(0, 10):
        for m in (-128, -96, -65, -64, -3, -1, 1, 3, 64, 65, 96, 127):
            e = 110
            grp = np.zeros((8, 9), np.int64)
            grp[:, 0] = e
            grp[0, 0] = e + 17 + s
            grp[0, 1:] = 64
            grp[1:, 1:] = m
            rows.append(grp)
    blk = (np.concatenate(rows) & 0xFF).astype(np.uint8).reshape(-1)
    same(*runb("npu_gelu_bfp16", blk))


FP8_SCALES = [(1.0, 1.0), (0.37, 0.013), (3.7, 0.0017), (0.011, 3.3), (1.1, 0.9),
              (1.00390625, 1 / 1.00390625), (1.01171875, 1 / 1.01171875), (2.0, 1 / 300.0),
              (200.0, 0.37), (0.013, 0.0071), (1 + 2 ** -11, 1 / (1 + 2 ** -11)),
              (1 + 3 * 2 ** -11, 1 / (1 + 3 * 2 ** -11)), (2.0 ** -20, 2.0 ** -10),
              (1e4, 1.0), (0.5, 4.0)]


def fp8_input(with_nan):
    """Every code 16 times, shuffled; with_nan keeps the NaN codes."""
    c = np.tile(ALL8, 16)
    if not with_nan:
        c = c[(c & 0x7F) != 0x7F]
    RNG.shuffle(c)
    return np.ascontiguousarray(c)


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("sc", FP8_SCALES)
@pytest.mark.parametrize("with_nan", [False, True])
def test_gelu_fp8(t, sc, with_nan):
    same(*run8("npu_elementwise_gelu_fp8", fp8_input(with_nan), t, sc[0], 1.0 / sc[1]))


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_gelu_fp8_recip_ties(t):
    """1 / ofm_scale on a tie of the compute type."""
    x = fp8_input(False)
    ulp = 2.0 ** -7 if t == "bf16" else 2.0 ** -10
    for k in (1, 3, 5):
        same(*run8("npu_elementwise_gelu_fp8", x, t, 1.0, 1 + k * ulp / 2))


@pytest.mark.parametrize("sc", FP8_SCALES)
@pytest.mark.parametrize("with_nan", [False, True])
def test_erf_fp8(sc, with_nan):
    same(*run8("npu_elementwise_erf_fp8", fp8_input(with_nan), *gg.erf_fp8_coeffs(*sc)))


def test_fp8_tail_group():
    """n not a multiple of 8: the last NaN group is cut at n."""
    x = np.array([0x38, 0x7F, 0x40, 0x10, 0x00, 0x80, 0x48, 0x30, 0x38, 0x7F, 0x20], np.uint8)
    same(*run8("npu_elementwise_gelu_fp8", x, "bf16", 1.0, 1.0))
    same(*run8("npu_elementwise_erf_fp8", x, *gg.erf_fp8_coeffs(1.0, 0.5)))


QGELU = [  # (ifm_scale, ifm_zp, ofm_scale, ofm_zp)
    (0.00608058413490653, -30, 0.008470021188259125, 30), (0.00037, 1234, 0.00091, -321),
    (0.047, 77, 0.019, 3), (0.1, 0, 0.1, 0), (0.031, -128, 1 / 257.0, -128),
    (0.0003, 100, 6e-5, 25024), (2.0 ** -7, 0, 2.0 ** -8, 0), (1.7, 5, 0.013, 0)]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("p", QGELU)
def test_qdq_gelu(bits, p):
    for it, ot in qdq_types(bits):
        same(*runq(f"npu_qdq_gelu_exp2_a{bits}", int_codes(it), it, ot, *gg.qdq_gelu_coeffs(*p)),
             f"{it} {ot}")


QERF = [  # (ifm_scale, ifm_zp, ofm_scale, ofm_zp); 257 / 259 / 16448 put c1_out on bf16 ties
    (0.024, 0, 0.008, 0), (0.031, 3, 1 / 257.0, -5), (0.027, 120, 1 / 259.0, 100),
    (0.0003, 100, 1 / 16448.0, 25024), (0.0002, 30000, 1 / 16576.0, 25152),
    (0.0001, 0, 4e-5, 0), (0.37, -7, 0.011, 1), (1e-3, 0, 2.0 ** -7, 0)]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("p", QERF)
def test_qdq_erf(bits, p):
    for it, ot in qdq_types(bits):
        same(*runq(f"npu_elementwise_erf_a{bits}", int_codes(it), it, ot, *gg.erf_qdq_coeffs(*p)),
             f"{it} {ot}")


def test_qdq_erf_large_x():
    """Huge dequantized values: x^5 / x^3 overflow (clamps), and inf - inf (NaN -> 0)."""
    for c1 in (1e4, 1e9):
        same(*runq("npu_elementwise_erf_a16", int_codes("i16"), "i16", "i16", c1, 0.0, 100.0, 3.0))


# Parameter tables, indexed (ei - 1) * 5 + (eo - 1).
PW_RND = [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
          2, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0]
PW_S = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 0, 0, 0, 3, 2, 0, 0, 0, 3, 3, 0, 0, 0, 5,
        4, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1]
PW_K = [0, 3, 4, 5, 6, 4, 6, 8, 5, 9, 4, 11, 15, 5, 9, 7, 21, 29, 5, 9, 13, 41, 57, 8, 9, 25,
        81, 113, 5, 9, 50, 65, 65, 67, 69, 99, 65, 65, 66, 69]
PW_P = [0, 1, 1, 2, 5, 1, 1, 1, 3, 5, 1, 1, 1, 3, 5, 1, 1, 1, 3, 5, 1, 1, 1, 2, 5, 1, 1, 1, 3,
        4, 1, 1, 1, 3, 5, 1, 1, 1, 2, 5]


def xint8_params(ei, eo):
    cell = (ei - 1) * 5 + (eo - 1)
    k = eo - ei
    a = max(k, 0)
    return [int(k >= 1), PW_RND[cell], a, a + 1 - k, a + PW_S[cell], max(-k, 0), PW_K[cell],
            PW_P[cell]]


@pytest.mark.parametrize("ei", range(1, 9))
@pytest.mark.parametrize("eo", range(1, 6))
@pytest.mark.parametrize("pe", [0, 1])
def test_xint8_gelu_cells(ei, eo, pe):
    x = np.tile(ALL8.view(np.int8), 2)
    same(*run8("npu_xint8_gelu", x, *xint8_params(ei, eo), pe))


def test_xint8_gelu_precision_enhanced_differs():
    """precision_enhanced changes the result (ifm 2^-4, ofm 2^-5)."""
    x = ALL8.view(np.int8)
    p = xint8_params(4, 5)
    assert np.any(gg.xint8_gelu(x, *p, 1) != gg.xint8_gelu(x, *p, 0))


def test_xint8_gelu_random_params():
    x = ALL8.view(np.int8).copy()
    for _ in range(300):
        p = [int(RNG.integers(0, 2)), int(RNG.integers(0, 3))] + \
            [int(v) for v in RNG.integers(0, 8, 4)] + [int(RNG.integers(0, 128)),
                                                       int(RNG.integers(0, 64)),
                                                       int(RNG.integers(0, 2))]
        same(*run8("npu_xint8_gelu", x, *p))


def test_bad_args():
    n = I64(0)
    for name in ("npu_gelu_bf16", "npu_elementwise_erf_bf16"):
        check_contract(name, P, NPU_BF16, P, n, bad=[(1, NPU_I8)])
    # whole sub-volumes of 512 elements only
    check_contract("npu_gelu_bfp16", P, P, n, bad=[(2, I64(v)) for v in (65, 64, 448)])
    check_contract("npu_elementwise_gelu_fp8", P, P, n, NPU_BF16, 1.0, 1.0, bad=[(3, NPU_FP8)])
    check_contract("npu_elementwise_erf_fp8", P, P, n, 1.0, 0.0, 0.0, 1.0)
    for bits, good, bad in ((8, NPU_I8, NPU_I16), (16, NPU_I16, NPU_U8)):
        for name, co in ((f"npu_qdq_gelu_exp2_a{bits}", (0, 0.0, 0.0, 0.0, 0.0)),
                         (f"npu_elementwise_erf_a{bits}", (0.0, 0.0, 0.0, 0.0))):
            check_contract(name, P, good, P, good, n, *co, bad=[(1, bad), (3, bad)])
    # up_path, rnd_id, 4 shifts, K, P, precision_enhanced
    check_contract("npu_xint8_gelu", P, P, n, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                   bad=[(4, 3), (5, 24), (6, 24), (7, 24), (8, 24), (11, 2), (11, -1)])

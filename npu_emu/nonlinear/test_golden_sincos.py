# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""sin / cos entry points against golden_sincos.py, bit for bit."""

import numpy as np
import pytest

from edge import COEFS
from golden_float_cvt import scalar_cast
from golden_int_round import Rnd
import golden_sincos as gs
from npu import I64, NPU_BF16, NPU_F16, NPU_FP8, NPU_I8, NPU_I16, NPU_U8
from testing import ALL8, ALL16, int_codes, same
from unary_testing import P, check_contract, qdq_types, run8, run16, runq

F32 = np.float32
TABLES = {}


def table(is_cos):
    if is_cos not in TABLES:
        TABLES[is_cos] = gs.fit_lut(is_cos)
    return TABLES[is_cos]


def fp8_inputs():
    """Every fp8 code twice: in groups of 8 without a NaN code, and in natural order."""
    clean = ALL8[(ALL8 & 0x7F) != 0x7F]
    clean = np.concatenate([clean, clean[:(-len(clean)) % 8]])
    return np.concatenate([clean, ALL8])


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("fn", ["sin", "cos"])
def test_direct_all_codes(fn, t):
    same(*run16(f"npu_{fn}_bf16", ALL16, t))


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("fn", ["sin", "cos"])
def test_lut_all_codes(fn, t):
    same(*run16(f"npu_elementwise_{fn}_lut_bf16", ALL16, t, table(fn == "cos")))


def test_lut_random_table():
    """A table of arbitrary floats (signs, NaN, inf, subnormals)."""
    rng = np.random.default_rng(7)
    w = rng.standard_normal(gs.LUT_FLOATS).astype(F32) * F32(3)
    w[::7] = np.resize(np.array(COEFS, F32), w[::7].size)
    for t in ("bf16", "f16"):
        same(*run16("npu_elementwise_sin_lut_bf16", ALL16, t, w))


# (ifm_scale, ofm_scale_recip): plain, non power-of-two, bf16 / fp16 ties after the scale
# and in the recip cast, large scales.
FP8_SCALES = [(1.0, 1.0), (0.3, float(F32(1 / 0.0123))), (1.00390625, 1.00390625),
              (1.0, 1.00048828125), (0.75, 600.0), (5000.0, 0.01), (2.0 ** -9, 3.0)]


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("fn", ["sin", "cos"])
@pytest.mark.parametrize("sc", FP8_SCALES, ids=lambda s: f"{s[0]:g}_{s[1]:g}")
def test_fp8(fn, t, sc):
    same(*run8(f"npu_elementwise_{fn}_fp8", fp8_inputs(), t, *sc))


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("fn", ["sin", "cos"])
@pytest.mark.parametrize("sc", FP8_SCALES, ids=lambda s: f"{s[0]:g}_{s[1]:g}")
def test_lut_fp8(fn, t, sc):
    same(*run8(f"npu_elementwise_{fn}_lut_fp8", fp8_inputs(), table(fn == "cos"), t, *sc))


def test_scalar_cast():
    """Scalar cast: bf16 half to even under both modes, fp16 by the mode."""
    tie_b, tie_h = 1.00390625, 1.00048828125
    assert scalar_cast(tie_b, "bf16", Rnd.kHalfAway) == 1.0
    assert scalar_cast(tie_h, "f16", Rnd.kHalfEven) == 1.0
    assert scalar_cast(tie_h, "f16", Rnd.kHalfAway) == 1.0009765625


def qdq_params(bits):
    """(dq_zp, dq_sc, q_zp, q_sc)."""
    if bits == 8:
        return [(0.0, 0.0371, 0.0, float(F32(1 / 0.0078125))),
                (-3.0, 0.4137, 5.0, float(F32(1 / 0.0091))),     # |x| ~ 50: range reduction
                (128.0, 0.01, 128.0, 300.0)]                      # saturation
    return [(0.0, 0.00040086842, 22.0, float(F32(1 / 0.0004007))),
            (24.0, 0.0371, -7.0, float(F32(1 / 3.05e-5))),        # |x| ~ 1200, saturation
            (32768.0, 1.7, 32768.0, 1000.0)]                      # beyond the int16 reduction


@pytest.mark.parametrize("ct", ["bf16", "f16"])
@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("fn", ["sin", "cos"])
def test_qdq(fn, bits, ct):
    for it, ot in qdq_types(bits):
        for co in qdq_params(bits):
            same(*runq(f"npu_elementwise_{fn}_a{bits}", int_codes(it), it, ot, ct, *co),
                 f"{it} {ot} {co}")


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("fn", ["sin", "cos"])
def test_qdq_lut(fn, bits):
    for it, ot in qdq_types(bits):
        for co in qdq_params(bits):
            same(*runq(f"npu_elementwise_{fn}_lut_a{bits}", int_codes(it), it, ot,
                       table(fn == "cos"), *co), f"{it} {ot} {co}")


def test_golden_nan_rules():
    """An fp8 NaN group comes out as the NaN code with the sign of the polynomial's last
    multiply-add."""
    nan8 = np.array([0x7F, 1, 2, 3, 4, 5, 6, 7], np.uint8)
    assert set(gs.elementwise_sin_fp8(nan8, "bf16", 1.0, 1.0).tolist()) == {0x7F}
    assert set(gs.elementwise_sin_fp8(nan8, "f16", 1.0, 1.0).tolist()) == {0xFF}


def test_bad_args():
    n = I64(0)
    co = (0.0, 1.0, 0.0, 1.0)
    for fn in ("sin", "cos"):
        name = f"npu_elementwise_{fn}"
        check_contract(f"npu_{fn}_bf16", P, NPU_BF16, P, n, bad=[(1, NPU_FP8)])
        check_contract(f"{name}_fp8", P, P, n, NPU_F16, 1.0, 1.0, bad=[(3, NPU_FP8)])
        check_contract(f"{name}_lut_bf16", P, NPU_BF16, P, P, n, bad=[(1, NPU_I16)])
        check_contract(f"{name}_lut_fp8", P, P, P, n, NPU_BF16, 1.0, 1.0, bad=[(4, NPU_I8)])
        for bits, good, bad in ((8, NPU_I8, NPU_I16), (16, NPU_I16, NPU_U8)):
            check_contract(f"{name}_a{bits}", P, good, P, good, n, NPU_F16, *co,
                           bad=[(1, bad), (3, bad), (5, NPU_FP8)])
            check_contract(f"{name}_lut_a{bits}", P, good, P, P, good, n, *co,
                           bad=[(1, bad), (4, bad)])

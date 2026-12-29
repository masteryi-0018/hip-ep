# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""sin / cos entry points and golden_sincos.py against NPU reference outputs."""

import numpy as np
import pytest

from fixture import cases, data
from golden_sincos import LUT_FLOATS
from unary_testing import check_fixture, compute_type, floats

QP = range(0, 256, 64)  # words of dq_zp, dq_sc, q_zp, q_sc


def lut(case):
    return [data(case, "wts32.txt", np.float32)[:LUT_FLOATS].copy()]


def after_lut(case, idx):
    return floats(case, [LUT_FLOATS + i for i in idx], "wts32.txt")


# directory -> (entry, parameters of a case)
ENTRIES = {}
for _fn in ("sin", "cos"):
    ENTRIES.update({
        f"{_fn}_bf16_wrapper": (f"npu_{_fn}_bf16", lambda case: []),
        f"{_fn}_fp8_wrapper": (f"npu_elementwise_{_fn}_fp8",
                               lambda case: [compute_type(case)] + floats(case, (0, 1))),
        f"{_fn}_lut_bf16_wrapper": (f"npu_elementwise_{_fn}_lut_bf16", lut),
        f"{_fn}_lut_fp8_wrapper": (
            f"npu_elementwise_{_fn}_lut_fp8",
            lambda case: lut(case) + [compute_type(case)] + after_lut(case, (0, 1)))})
    for _w in ("a8", "a16"):
        ENTRIES[f"qdq_elementwise_{_fn}_{_w}_wrapper"] = (
            f"npu_elementwise_{_fn}_{_w}",
            lambda case: [compute_type(case)] + floats(case, QP))
        ENTRIES[f"qdq_elementwise_{_fn}_lut_{_w}_wrapper"] = (
            f"npu_elementwise_{_fn}_lut_{_w}", lambda case: lut(case) + after_lut(case, QP))


@pytest.mark.parametrize("d,case", cases(sorted(ENTRIES)))
def test_fixture(d, case):
    name, params = ENTRIES[d]
    check_fixture(case, name, *params(case))

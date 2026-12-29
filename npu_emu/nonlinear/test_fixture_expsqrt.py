# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""exp, elu, hardsigmoid, sqrt entry points and golden_expsqrt.py against NPU reference outputs."""

import numpy as np
import pytest

from fixture import cases, words
from unary_testing import check_fixture, floats


def coeffs(k, name="coeff32.txt"):
    """The first k words of a coefficient file."""
    return lambda case: floats(case, range(k), name)


def hardsigmoid_qdq(case):
    return floats(case, (0, 1)) + [int(v) for v in words(case)[2:4].view(np.int32)]


def sqrt_qdq(case):
    """64 copies each of dq_zp, dq_sc, q_zp, q_sc."""
    return floats(case, (0, 64, 128, 192))


# directory -> (entry, parameters of a case)
ENTRIES = {
    "exp_bf16_wrapper": ("npu_elementwise_exp_bf16", lambda case: []),
    "elu_bf16_wrapper": ("npu_elementwise_elu_bf16", coeffs(1, "wts32.txt")),
    "hardsigmoid_bf16_wrapper": ("npu_elementwise_hardsigmoid_bf16", coeffs(2, "wts32.txt")),
    "sqrt_bf16_wrapper": ("npu_sqrt_bf16", lambda case: []),
    "exp_fp8_wrapper": ("npu_elementwise_exp_fp8", coeffs(2)),
    "elu_fp8_wrapper": ("npu_elementwise_elu_fp8", coeffs(3, "wts32.txt")),
    "hardsigmoid_fp8_wrapper": ("npu_elementwise_hardsigmoid_fp8", coeffs(3, "wts32.txt")),
    "sqrt_fp8_wrapper": ("npu_elementwise_sqrt_fp8", coeffs(1)),
}
ENTRIES["qdq_elementwise_elu_precise_a16_wrapper"] = ("npu_elementwise_elu_precise_a16", coeffs(9))
for _w in ("a8", "a16"):
    ENTRIES.update({
        f"qdq_elementwise_exp_{_w}_wrapper": (f"npu_elementwise_exp_{_w}", coeffs(4)),
        f"qdq_elementwise_elu_{_w}_wrapper": (f"npu_elementwise_elu_{_w}", coeffs(6)),
        f"qdq_hardsigmoid_{_w}_wrapper": (f"npu_hardsigmoid_{_w}", hardsigmoid_qdq),
        f"qdq_sqrt_{_w}_wrapper": (f"npu_qdq_sqrt_{_w}", sqrt_qdq)})


@pytest.mark.parametrize("d,case", cases(sorted(ENTRIES)))
def test_fixture(d, case):
    name, params = ENTRIES[d]
    check_fixture(case, name, *params(case))

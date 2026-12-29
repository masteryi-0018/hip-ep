# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""GeLU / Erf entry points and golden_gelu.py against NPU reference outputs."""

import numpy as np
import pytest

from fixture import cases, words
from fixture import testcase as tc
from unary_testing import check_fixture, compute_type, floats


def erf_coeffs(case):
    return floats(case, range(4))


def qdq_gelu(case):
    return [int(words(case)[:1].view(np.int32)[0])] + floats(case, range(1, 5))


def xint8_gelu(case):
    j = tc(case)
    p = {k.split(".")[-1]: int(v) for k, v in j.items() if k.startswith("KernelGeLUParam.")}
    keys = ("up_path", "rnd_id", "a_shift", "b_shift", "q4_shift", "r_shift", "K", "P")
    return [p[k] for k in keys] + [int(j.get("precision_enhanced", 0))]


# directory -> (entry, parameters of a case)
ENTRIES = {
    "gelu_bf16_wrapper": ("npu_gelu_bf16", lambda case: []),
    "gelu_bfp16_wrapper": ("npu_gelu_bfp16", lambda case: []),
    "gelu_fp8_wrapper": ("npu_elementwise_gelu_fp8",
                         lambda case: [compute_type(case)] + floats(case, (0, 1))),
    "qdq_gelu_a8_wrapper": ("npu_qdq_gelu_exp2_a8", qdq_gelu),
    "qdq_gelu_a16_wrapper": ("npu_qdq_gelu_exp2_a16", qdq_gelu),
    "xint8_gelu_wrapper": ("npu_xint8_gelu", xint8_gelu),
    "erf_bf16_wrapper": ("npu_elementwise_erf_bf16", lambda case: []),
    "erf_fp8_wrapper": ("npu_elementwise_erf_fp8", erf_coeffs),
    "qdq_elementwise_erf_a8_wrapper": ("npu_elementwise_erf_a8", erf_coeffs),
    "qdq_elementwise_erf_a16_wrapper": ("npu_elementwise_erf_a16", erf_coeffs),
}


@pytest.mark.parametrize("d,c", cases(list(ENTRIES)))
def test_fixture_gelu(d, c):
    name, params = ENTRIES[d]
    check_fixture(c, name, *params(c))

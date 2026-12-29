# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""SigTanh / SiLU entry points and golden_silu.py against NPU reference outputs."""

import numpy as np
import pytest

from fixture import cases, tensor_descr
from fixture import testcase as tc
from unary_testing import check_fixture, compute_type, floats

QP = (0, 64, 128, 192)  # words of dq_zp, dq_sc, q_zp, q_sc


def act(case):
    return [tc(case)["act_func"]]


def qdq_sigtanh(case):
    return act(case) + [compute_type(case)] + floats(case, QP + (256, 257, 258))


def qdq_silu(case):
    return [compute_type(case)] + floats(case, QP)


# directory -> (entry, parameters of a case)
ENTRIES = {
    "sigtanh_bf16_wrapper": ("npu_sigtanh_bf16", act),
    "silu_bf16_wrapper": ("npu_silu_bf16", lambda case: [int(tc(case).get("accuracy_mode", 0))]),
    "sigtanh_bfp16_wrapper": ("npu_sigtanh_bfp16", act),
    "silu_bfp16_wrapper": ("npu_silu_bfp16", lambda case: []),
    "sigtanh_fp8_wrapper": ("npu_elementwise_sigtanh_fp8",
                            lambda case: act(case) + floats(case, (0, 1, 2))),
    "silu_fp8_wrapper": ("npu_elementwise_silu_fp8",
                         lambda case: [compute_type(case)] + floats(case, (0, 1))),
    "qdq_sigtanh_a8_wrapper": ("npu_qdq_sigtanh_a8", qdq_sigtanh),
    "qdq_sigtanh_a16_wrapper": ("npu_qdq_sigtanh_a16", qdq_sigtanh),
    "qdq_silu_a8_wrapper": ("npu_qdq_silu_exp2_a8", qdq_silu),
    "qdq_silu_a16_wrapper": ("npu_qdq_silu_exp2_a16", qdq_silu),
    "qdq_silu_fp32_a16_wrapper": ("npu_qdq_silu_fp32_a16",
                                  lambda case: [int(tc(case)["fp32_mode"])] + floats(case, QP)),
}


@pytest.mark.parametrize("d,case", cases(sorted(ENTRIES)))
def test_fixture_silu(d, case):
    t, td = tc(case), tensor_descr(case)
    if td is not None and ("bfp16" in d or "fp8" in d):
        n = t["ifm_sv_size"] * t["ifm_sv_iteration"]
        assert int(np.prod(td[0])) == n, f"valid shape {td[0]} != {n} elements"
    name, params = ENTRIES[d]
    check_fixture(case, name, *params(case))

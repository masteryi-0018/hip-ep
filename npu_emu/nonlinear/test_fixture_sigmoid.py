# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""sigmoid / tanh entry points and golden_sigmoid.py against NPU reference outputs."""

import numpy as np
import pytest

from fixture import cases, data, tensor_descr
from fixture import testcase as tc
from unary_testing import check_fixture, compute_type, floats

QP = (0, 64, 128, 192)  # words of dq_zp, dq_sc, q_zp, q_sc


def lut(case, start):
    return data(case, "wts32.txt", np.float32)[start:start + 512].copy()


def qdq(case):
    return [compute_type(case)] + floats(case, QP)


def qdq_lut(case):
    return [lut(case, 256)] + floats(case, QP, "wts32.txt")


def int16_table(case):
    """The table of a case and its length; the duplicated layouts store every 32 entries twice."""
    t = tc(case)
    w, n = data(case, "wts32.txt", np.int16), int(t["lut_entries"])
    if t["lut_layout"] != "single":
        w = w.reshape(-1, 2, 32)[:, 0].reshape(-1)
    return [w[:n].copy(), n]


# directory -> (entry, parameters of a case)
ENTRIES = {
    "sigmoid_lut_fp8_wrapper": (
        "npu_elementwise_sigmoid_lut_fp8",
        lambda case: [lut(case, 0)] + floats(case, (512, 513), "wts32.txt")),
    "tanh_lut_fp8_wrapper": (
        "npu_elementwise_tanh_lut_fp8",
        lambda case: [lut(case, 0), compute_type(case)] + floats(case, (512, 513), "wts32.txt")),
}
ENTRIES["qdq_elementwise_lut_a16_wrapper"] = ("npu_elementwise_lut_a16", int16_table)
for _op in ("sigmoid", "tanh"):
    ENTRIES[f"{_op}_lut_bf16_wrapper"] = (f"npu_elementwise_{_op}_lut_bf16",
                                          lambda case: [lut(case, 0)])
    for _w in ("a8", "a16"):
        ENTRIES[f"qdq_{_op}_{_w}_wrapper"] = (f"npu_{_op}_{_w}", qdq)
        ENTRIES[f"qdq_{_op}_lut_{_w}_wrapper"] = (f"npu_qdq_{_op}_lut_{_w}", qdq_lut)


@pytest.mark.parametrize("d,case", cases(list(ENTRIES)))
def test_fixture_sigmoid(d, case):
    descr = tensor_descr(case)
    assert descr is None or descr[0] == descr[1], f"partial valid region not modelled: {descr}"
    name, params = ENTRIES[d]
    check_fixture(case, name, *params(case))

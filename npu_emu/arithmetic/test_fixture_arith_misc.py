# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Quantized div, leaky relu, prelu, square and batchnorm against NPU reference outputs."""

import numpy as np
import pytest

from arith_testing import batchnorm_layout, run_both, volume
from fixture import SHORT, TYPES, cases, check, data, ofm, rtp_words, words
from fixture import testcase as tc


# Every runner returns (entry output, model output, NPU output).

def fl(w):
    return [float(v) for v in np.asarray(w, np.uint32).view(np.float32)]


def run_div(case, t, name):
    it, ot = t["ifm_dtype"], t["ofm_dtype"]
    a, b = (data(case, f, TYPES[it][1]) for f in ("ifm32.txt", "wts32.txt"))
    r = rtp_words(case)
    sig = int(r[6])
    assert (sig & 1, (sig >> 8) & 1) == tuple(int(v[0] == "i") for v in (it, ot))
    c = fl(r[2:6])   # after the two loop-count words
    return (*run_both(name, a, SHORT[it], b, SHORT[ot], a.size, *c),
            data(case, ofm(case), TYPES[ot][1])[:a.size])


def run_bdiv(case, t, name):
    dt = TYPES[t["dtype"]][1]
    a, b, want = (volume(case, t, k, f, dt)
                  for k, f in ((1, "ifm32.txt"), (2, "wts32.txt"), (1, ofm(case))))
    w = words(case)
    assert np.all(w[16:32] == w[16]) and np.all(w[32:64] == w[32]) and np.all(w[96:128] == w[96])
    zps = (int(v) for v in w[[32, 96]].view(np.int32))
    return (*run_both(name, a, SHORT[t["dtype"]], b, a.shape, b.shape, *fl(w[[0, 16]]), *zps,
                      int(t["output_sft"])), want)


def run_unary(case, t, name):
    it, ot = t["ifm_dtype"], t["ofm_dtype"]
    x, w = data(case, "ifm32.txt", TYPES[it][1]), words(case)
    if "prelu" in name:
        C = t["ifm_sv_channel"]
        pos, out_zp = fl(w[[0, 2]])
        # the slopes start at byte 128
        params = (x.size // C, C, pos, int(w[1:2].view(np.int32)[0]), out_zp,
                  np.ascontiguousarray(w[32:32 + C].view(np.float32)))
    else:
        params = (x.size, *fl(w[:4 if "leakyrelu" in name else 3]))
    return (*run_both(name, x, SHORT[it], SHORT[ot], *params),
            data(case, ofm(case), TYPES[ot][1])[:x.size])


def run_batchnorm(case, t, name):
    dt = TYPES[t["dtype"]][1]
    C, K = t["ifm_sv_depth"], t["wts_cb_offset"]
    assert K == C * 32 // t["c_stride"]
    to_logical, one_copy, n = batchnorm_layout(t, C, t["c_stride"])
    x, want = (to_logical(data(case, f, dt)) for f in ("ifm32.txt", ofm(case)))
    w = words(case, "wts32.txt").view(np.float32)
    zp, alpha = (float(v) for v in w[2 * K:2 * K + 2])
    return (*run_both(name, x, SHORT[t["dtype"]], n // C, C, one_copy(w[:K]), one_copy(w[K:2 * K]),
                      zp, int(t["activation_type"]), alpha), want)


# dump dir (without _wrapper and the bits) -> (entry, runner)
RUNNERS = {"qdq_elementwise_div": ("elementwise_div", run_div),
           "qdq_elementwise_broadcasting3d_div": ("qdq_elementwise_broadcasting3d_div", run_bdiv),
           "qdq_batchnorm2d_stream": ("qdq_batchnorm2d_stream", run_batchnorm),
           **{f"qdq_elementwise_{op}": (f"elementwise_{op}", run_unary)
              for op in ("leakyrelu", "prelu", "square")}}
CASES = cases([f"{d}_a{b}_wrapper" for d in RUNNERS for b in (8, 16)])


@pytest.mark.skipif(not CASES, reason="no fixture cases")
@pytest.mark.parametrize("wrapper,case", CASES)
def test_fixture_arith_misc(wrapper, case):
    d, bits = wrapper.removesuffix("_wrapper").rsplit("_", 1)
    name, runner = RUNNERS[d]
    got, ref, want = runner(case, tc(case), f"{name}_{bits}")
    check(got, want, ref)

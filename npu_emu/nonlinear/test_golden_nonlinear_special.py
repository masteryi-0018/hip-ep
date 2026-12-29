# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Special fp32 values as coefficients and table words of every nonlinear entry, on edge inputs,
GPU against the golden functions, by bits.

Each case sweeps one float parameter at a time over COEFS, keeping the others at a sane default,
then sets all of them to each special at once. The bf16 / f16 entries without parameters are
compared on every code in the test_golden_*.py of their kernel."""

from functools import partial

import numpy as np
import pytest

import golden_expsqrt as ge
import golden_gelu as gg
import golden_sincos as gsc
from edge import COEFS, edge
from golden_int_round import INT_RANGE
from testing import ALL8, int_codes, same
from unary_testing import (SIGTANH_K, bfp16_inputs, qdq_types, random_lut, run8, run16, runb,
                           runq)

RNG = np.random.default_rng(20261119)
X16 = {t: edge(t, 4096) for t in ("bf16", "f16")}
X8 = np.concatenate([ALL8, edge("fp8", 1027)])  # the last group is cut
XI = {t: edge(t, 2560) for t in ("i8", "u8", "i16", "u16")}
BFP = bfp16_inputs(RNG, 128)


def mismatch(run, params):
    """The difference between the entry and its reference for run(*params), or None."""
    try:
        same(*run(*params))
    except AssertionError as e:
        return str(e)
    return None


def sweep(run, defaults):
    trials = [("default", defaults)]
    for k in range(len(defaults)):
        trials += [(f"param {k} = {v}", [*defaults[:k], v, *defaults[k + 1:]]) for v in COEFS]
    if len(defaults) > 1:
        trials += [(f"all params = {v}", [v] * len(defaults)) for v in COEFS]
    fails = [f"{what}: {err}" for what, p in trials if (err := mismatch(run, p))]
    assert not fails, "\n".join(fails[:12]) + f"\n({len(fails)} failing)"


CASES = {}  # id -> (run, default float parameters)


def add(run, name, *fixed, sweep=()):
    """run(name, x, *fixed, *sweep) with x the special inputs of the entry; the float parameters
    `sweep` are swept."""
    x = {run16: X16, runq: XI}.get(run)
    x = x[fixed[0]] if x else BFP if run is runb else X8
    label = "_".join([name[4:]] + [str(v) for v in fixed if not isinstance(v, np.ndarray)])
    CASES[label] = (partial(run, name, x, *fixed), list(sweep))


def add_qdq(name, *fixed, sweep):
    """add for the a8 and a16 entries, input and output of different sign."""
    for bits in (8, 16):
        for it, ot in ((f"i{bits}", f"u{bits}"), (f"u{bits}", f"i{bits}")):
            add(runq, f"{name}_a{bits}", it, ot, *fixed, sweep=sweep)


# expsqrt
for t in ("bf16", "f16"):
    add(run16, "npu_elementwise_elu_bf16", t, sweep=[1.0])
    add(run16, "npu_elementwise_hardsigmoid_bf16", t, sweep=[0.2, 0.5])
add(run8, "npu_elementwise_exp_fp8", sweep=ge.coeff_exp_fp8(1.0, 1.0))
add(run8, "npu_elementwise_elu_fp8", sweep=ge.coeff_elu_fp8(1.0, 1.0, 1.0))
add(run8, "npu_elementwise_hardsigmoid_fp8", sweep=ge.coeff_hardsigmoid_fp8(1.0, 1.0, 0.2, 0.5))
add(run8, "npu_elementwise_sqrt_fp8", sweep=[ge.coeff_sqrt_fp8(1.0, 1.0)])
add_qdq("npu_elementwise_exp", sweep=ge.coeff_exp_qdq(0.024, 3, 0.1, 5))
add_qdq("npu_elementwise_elu", sweep=ge.coeff_elu_qdq(0.024, 3, 0.1, 5, 0.8))
for it, ot in qdq_types(16):
    add(runq, "npu_elementwise_elu_precise_a16", it, ot,
        sweep=ge.coeff_elu_precise(0.0003, 3, 0.0001, 5, 0.8))
add_qdq("npu_qdq_sqrt", sweep=[17.0, 0.0371, 3.0, 1 / 0.00731])


def run_hardsigmoid(name, x, it, ot, alpha, beta):
    return runq(name, x, it, ot, alpha, beta, 0, 100)


for it, ot in (("i8", "u8"), ("u8", "i8"), ("i16", "u16"), ("u16", "i16")):
    name = f"npu_hardsigmoid_a{it[1:]}"
    CASES[f"{name[4:]}_{it}_{ot}"] = (partial(run_hardsigmoid, name, XI[it], it, ot), [0.05, 3.0])

# gelu / erf
add(runb, "npu_gelu_bfp16")
for t in ("bf16", "f16"):
    add(run8, "npu_elementwise_gelu_fp8", t, sweep=[1.0, 1.0])
add(run8, "npu_elementwise_erf_fp8", sweep=gg.erf_fp8_coeffs(1.0, 1.0))
add_qdq("npu_elementwise_erf", sweep=gg.erf_qdq_coeffs(0.024, 0, 0.008, 3))
GELU = gg.qdq_gelu_coeffs(0.047, 7, 0.019, 3)[1:]
add_qdq("npu_qdq_gelu_exp2", 7, sweep=GELU)
for zi in (-2**31, 2**31 - 1):
    add_qdq("npu_qdq_gelu_exp2", zi, *GELU, sweep=())

# sigmoid / tanh
LUT = {"sigmoid": random_lut(RNG, True), "tanh": random_lut(RNG, False)}
QP = [3.0, 0.0954, 0.0, 255.0]
for op in ("sigmoid", "tanh"):
    add_qdq(f"npu_qdq_{op}_lut", LUT[op], sweep=QP)
    for ct in ("bf16", "f16"):
        add_qdq(f"npu_{op}", ct, sweep=QP)
add(run8, "npu_elementwise_sigmoid_lut_fp8", LUT["sigmoid"], sweep=[1.0, 8.0])
for t in ("bf16", "f16"):
    add(run8, "npu_elementwise_tanh_lut_fp8", LUT["tanh"], t, sweep=[1.0, 8.0])

# silu / sigtanh
add(runb, "npu_silu_bfp16")
for t in ("bf16", "f16"):
    add(run8, "npu_elementwise_silu_fp8", t, sweep=[1.0, 1.0])
    add_qdq("npu_qdq_silu_exp2", t, sweep=QP)
for act, k in SIGTANH_K.items():
    add(runb, "npu_sigtanh_bfp16", act)
    add(run8, "npu_elementwise_sigtanh_fp8", act, sweep=[*k, 1.0])
    for ct in ("bf16", "f16"):
        add_qdq("npu_qdq_sigtanh", act, ct, sweep=[*QP, 894.00097656, *k])
for mode in (0, 1):
    for it, ot in qdq_types(16):
        add(runq, "npu_qdq_silu_fp32_a16", it, ot, mode,
            sweep=[3.0, 0.00156915537, 361.0, 1 / 0.00077118905])

# sin / cos
W = {"sin": gsc.fit_lut(False), "cos": gsc.fit_lut(True)}
for fn in ("sin", "cos"):
    add_qdq(f"npu_elementwise_{fn}_lut", W[fn], sweep=[3.0, 0.0371, 5.0, 127.0])
    for t in ("bf16", "f16"):
        add(run8, f"npu_elementwise_{fn}_fp8", t, sweep=[1.0, 1.0])
        add(run8, f"npu_elementwise_{fn}_lut_fp8", W[fn], t, sweep=[1.0, 1.0])
        add_qdq(f"npu_elementwise_{fn}", t, sweep=[3.0, 0.0371, 5.0, 127.0])


@pytest.mark.parametrize("case", CASES)
def test_special_values(case):
    sweep(*CASES[case])


# ---------------------------------------------------------------- table words


def poke(lut, field, sv, every):
    """lut with the offset (field 0) or slope (field 1) of every `every`-th entry set to sv."""
    w = lut.copy()
    for i in range(0, lut.size // 4, every):
        k = (i // 8) * 32 + (i % 8) * 2 + field
        w[k] = sv
        w[k + 16] = sv  # second copy; never read
    return w


# (run up to the table, table, parameters after it)
LUT_CASES = [(partial(run8, "npu_elementwise_sigmoid_lut_fp8", X8), LUT["sigmoid"], (1.0, 8.0))]
for t in ("bf16", "f16"):
    LUT_CASES.append((partial(run8, "npu_elementwise_tanh_lut_fp8", X8), LUT["tanh"],
                      (t, 1.0, 8.0)))
    for op in ("sigmoid", "tanh"):
        LUT_CASES.append((partial(run16, f"npu_elementwise_{op}_lut_bf16", X16[t], t), LUT[op],
                          ()))
for op in ("sigmoid", "tanh"):
    LUT_CASES.append((partial(runq, f"npu_qdq_{op}_lut_a8", XI["i8"], "i8", "i8"), LUT[op],
                      (3.0, 0.0954, 0.0, 127.0)))
for fn in ("sin", "cos"):
    LUT_CASES.append((partial(run16, f"npu_elementwise_{fn}_lut_bf16", X16["bf16"], "bf16"), W[fn],
                      ()))
    LUT_CASES.append((partial(runq, f"npu_elementwise_{fn}_lut_a8", XI["i8"], "i8", "i8"), W[fn],
                      (3.0, 0.0371, 5.0, 127.0)))


@pytest.mark.parametrize("field", [0, 1])
@pytest.mark.parametrize("every", [1, 3])
def test_lut_words_special(field, every):
    """NaN / inf / subnormal words in the sigmoid / tanh / sincos tables."""
    fails = [f"{run.args[0]} {v}: {err}" for run, lut, p in LUT_CASES for v in COEFS
             if (err := mismatch(run, (poke(lut, field, v, every), *p)))]
    assert not fails, "\n".join(fails[:12]) + f"\n({len(fails)} failing)"


# ---------------------------------------------------------------- integer parameters


@pytest.mark.parametrize("a_shift,b_shift,q4,r", [(0, 0, 0, 0), (23, 23, 23, 23), (0, 23, 0, 23),
                                                 (23, 0, 23, 0), (1, 23, 5, 0)])
@pytest.mark.parametrize("K,P_", [(127, 127), (-128, -128), (-128, 127), (127, -128), (0, 0)])
@pytest.mark.parametrize("up,pe", [(0, 0), (1, 1)])
def test_xint8_gelu_extreme(a_shift, b_shift, q4, r, K, P_, up, pe):
    for rnd in (0, 1, 2):
        same(*run8("npu_xint8_gelu", int_codes("i8"), up, rnd, a_shift, b_shift, q4, r, K, P_, pe))


@pytest.mark.parametrize("bits", [8, 16])
def test_hardsigmoid_bounds_extreme(bits):
    """Bounds at the ends of the output range, also reversed."""
    for it, ot in ((f"i{bits}", f"u{bits}"), (f"u{bits}", f"i{bits}")):
        lo_r, hi_r = INT_RANGE[ot]
        for lo, hi in ((lo_r, hi_r), (hi_r, lo_r), (0, 0), (lo_r, lo_r), (hi_r, hi_r),
                       (max(lo_r, -1), 1)):
            same(*runq(f"npu_hardsigmoid_a{bits}", XI[it], it, ot, 0.05, 3.0, lo, hi),
                 f"{it} {ot} [{lo}, {hi}]")

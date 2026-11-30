# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Helpers shared by the reduction tests: edge inputs laid out for a reduction over several
dimensions, per-channel weights, coefficients one at a time, and the argument checks."""

import os
import re

import numpy as np

import edge as ed
from golden_float_cvt import store_float
from golden_int_round import INT_RANGE
from npu import I64, NPU_MXFP4, raw_rc
from npu import f32 as f

RNG = np.random.default_rng(5150)
NCLS = len(ed.CLASSES)


def coef_cases(base, part=0, parts=1):
    """base, then base with one value at a time replaced by each of ed.COEFS; or part `part` of
    `parts` of these cases, for tests that share them among types that take the same path."""
    base = tuple(f(v) for v in base)
    return [base, *(base[:i] + (f(c),) + base[i + 1:] for i in range(len(base))
                    for c in ed.COEFS)][part::parts]


def reduced_lines(t, shape, axis_flags, k=0, start=0):
    """ed.lines for a reduction of H x W x C over axis_flags (1 = C, 2 = W, 4 = H)."""
    return ed.lines(t, shape, tuple(d for d in range(3) if axis_flags >> (2 - d) & 1), k, start)


def reduced_inputs(t, shapes, axis_flags, k=0):
    """Inputs of a reduction: shapes[0] with every class of ed.CLASSES and with sparse special
    values, the other shapes with some of the classes. fp8 repeats the classes in another order,
    since a NaN spreads over its group of 8 channels."""
    outs = np.prod([1 if axis_flags >> (2 - d) & 1 else n for d, n in enumerate(shapes[0])])
    for start in sorted({*range(0, NCLS, int(outs)), *([3] if t == "fp8" else [])}):
        yield reduced_lines(t, shapes[0], axis_flags, k, start)
    yield ed.mixed(t, shapes[0], 0.01, k)
    for i, shape in enumerate(shapes[1:]):
        yield reduced_lines(t, shape, axis_flags, k, i)


def weights(n, t, lo=-4.0, hi=4.0):
    """n ordinary per-channel values: floats in [lo, hi], integers in [0, 10]."""
    if t in INT_RANGE:
        return RNG.integers(0, 11, n).astype(ed.INT_STORE[t])
    return store_float(RNG.uniform(lo, hi, n).astype(np.float32), t)


def norm_cases(t, shape, axis, types, n):
    """(x, per-channel operands of the given types, n values each) of a normalization along
    `axis`: edge lines (fp8 along H: in two orders, as in reduced_inputs) and sparse special
    values under ordinary weights, then ordinary values under edge weights."""
    for start in (0, 3) if t == "fp8" and axis == 0 else (0,):
        yield ed.lines(t, shape, axis, 0, start), [weights(n, w) for w in types]
    if t not in INT_RANGE:
        yield ed.mixed(t, shape, 0.01), [weights(n, w) for w in types]
    yield ed.mixed(t, shape, 0), [ed.edge(w, n, k) for k, w in enumerate(types)]


# ---- argument checks ----

# wrong values by C type, and by name for the integer arguments that select or size something
WRONG = {"int64_t": (-1, 1 << 62), "npu_dtype": (-1, 99, NPU_MXFP4), "npu_ln_stats": (-1, 99),
         "npu_qln_variant": (-1, 99),
         **dict.fromkeys(("axis_flags", "axis", "activation", "split_mode", "path"), (-9, 99)),
         **dict.fromkeys(("kh", "kw", "sh", "sw", "sv_h", "sv_w", "kh_sv", "C"), (-1, 0)),
         "shift_res": (-100, 100)}


def entry_params(header):
    """{entry: [(C type, name), ...]} of a header of this directory, without the stream."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), header)) as h:
        found = re.findall(r"^int (npu_\w+)\(([^)]*)\)", h.read(), re.M)
    return {name: [tuple(p.strip().rsplit(None, 1)) for p in args.split(",")][1:]
            for name, args in found}


def check_bad_args(header, valid, rules, empty, free=()):
    """Argument checks of every entry of `header`. valid[entry]: arguments that are accepted. -1
    must come back for each null pointer, negative or overflowing size, wrong type and wrong mode
    (WRONG) with the others valid, except the arguments of `free`, and for each {name: value}
    change of rules[entry]. A change of empty[entry] leaves no output element: 0, but a null
    pointer is still -1."""
    params = entry_params(header)
    assert set(valid) == set(params) and set(rules) | set(empty) <= set(params)
    for entry, args in valid.items():
        names = [p for _, p in params[entry]]
        assert len(args) == len(names), entry

        def rc(change):
            assert set(change) <= set(names), (entry, change)
            return raw_rc(entry, *(I64(change.get(p, a)) if t == "int64_t" else change.get(p, a)
                                   for (t, p), a in zip(params[entry], args)))
        nulls = [{p: None} for t, p in params[entry] if t.endswith("*") and p not in free]
        wrong = [{p: v} for t, p in params[entry] if p not in free
                 for v in WRONG.get(t, WRONG.get(p, ()))]
        cases = [({}, 0)] + [(c, -1) for c in nulls + wrong + rules.get(entry, [])]
        for c in empty.get(entry, []):
            cases += [(c, 0)] + [({**c, **null}, -1) for null in nulls]
        for change, want in cases:
            got = rc(change)
            assert got == want, (entry, change, got)

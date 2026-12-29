# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Helpers shared by the nonlinear tests. The run* functions call an entry and its reference model
on the same arguments and return (output, reference output); the parameters `p` follow the order of
the entry: a table (array) first, a compute type as "bf16" / "f16", integers, float coefficients."""

import numpy as np

import golden_expsqrt as ge
import golden_gelu as gg
import golden_sigmoid as gsg
import golden_silu as gsi
import golden_sincos as gsc
from edge import block_lines, blocks
from fixture import HALF, INT as FINT, check, data, ofm, testcase, words
from golden_nlf import lut_image
from npu import I64, OUT, Host, raw_rc
from testing import F16T, INT, call_n

F32 = np.float32


def model(name):
    """The reference model of the entry `name`."""
    if name.startswith("npu_qdq_gelu"):
        return lambda x, ot, *p: gg.qdq_gelu_exp2_a8(x, *p, ot)
    return next(getattr(m, name[4:]) for m in (ge, gg, gsg, gsi, gsc) if hasattr(m, name[4:]))


def _run(name, x, in_t, out_t, p, n, size, dt):
    p = [v if isinstance(v, (str, np.ndarray)) else int(v) if isinstance(v, (int, np.integer))
         else F32(v) for v in p]
    a = [F16T[v] if isinstance(v, str) else float(v) if isinstance(v, F32) else v for v in p]
    lut = a[:1] if a and isinstance(a[0], np.ndarray) else []
    got = call_n(name, x, *in_t, *lut, OUT, *out_t, I64(n), *a[len(lut):], n=size, dt=dt)
    return got, p


def run16(name, x, t, *p):
    """An entry on bf16 / f16 (t) codes."""
    got, p = _run(name, x, [F16T[t]], [], p, x.size, x.size, np.uint16)
    return got, model(name)(x, t, *p)


def run8(name, x, *p):
    """An entry on fp8 codes, or int8 values without type arguments."""
    got, p = _run(name, x, [], [], p, x.size, x.size, x.dtype)
    return got, model(name)(x, *p)


def runb(name, x, *p):
    """An entry on bfp16 blocks."""
    got, p = _run(name, x, [], [], p, x.size // 9 * 8, x.size, np.uint8)
    return got, model(name)(x, *p)


def runq(name, x, it, ot, *p):
    """An entry on integers of the type it, with output type ot."""
    got, p = _run(name, x, [INT[it][0]], [INT[ot][0]], p, x.size, x.size, INT[ot][1])
    return got, model(name)(x, ot, *p)


# ---- inputs ----

def qdq_types(bits):
    """Every (input, output) type pair of a width."""
    return [(a, b) for a in (f"i{bits}", f"u{bits}") for b in (f"i{bits}", f"u{bits}")]


def random_lut(rng, sigmoid):
    """A table of 128 entries with full fp32 mantissas, offsets in [0, 1] for sigmoid, else
    [-1, 1]."""
    off = rng.uniform(-1.0, 1.0, 128).astype(F32)
    return lut_image((off + 1) / 2 if sigmoid else off, rng.uniform(1e-3, 0.6, 128))


def bfp16_inputs(rng, nvec):
    """bfp16 blocks in vectors of 8: edge blocks, one class of values per vector, then nvec vectors
    of random mantissas with an exponent spread of 0..40 (the decode aligns a vector to its largest
    exponent)."""
    e = rng.integers(100, 140, (nvec, 1)) + (rng.random((nvec, 8)) *
                                            rng.integers(0, 41, (nvec, 1))).astype(np.int64)
    m = rng.integers(0, 256, (nvec * 8, 8))
    return np.concatenate([blocks("bfp16", 512), block_lines("bfp16", (64, 64)), np.concatenate(
        [e.reshape(-1, 1), m], axis=1).astype(np.uint8).reshape(-1)])


# the fixed polynomial coefficients (k1, k2) by activation
SIGTANH_K = {gsi.SIGMOID: (0.76842356, -0.12469438), gsi.TANH: (1.53878212, -0.49819374)}


# ---- argument checks ----

P = Host(np.zeros(64, np.uint8))  # a non-null buffer; nothing is launched on it


def check_contract(name, *args, bad=()):
    """args: valid arguments with P for every buffer and I64(0) for the count. No elements return
    0; a negative or oversized count, a null buffer (with and without elements) and each
    replacement (index, value) of `bad` return -1."""
    def rc(*changes):
        a = list(args)
        for i, v in changes:
            a[i] = v
        return raw_rc(name, *a)

    k = next(i for i, v in enumerate(args) if isinstance(v, I64))
    assert rc() == 0, name
    for n in (-1, -512, 2**63 - 512):
        assert rc((k, I64(n))) == -1, f"{name} n = {n}"
    for i in (i for i, v in enumerate(args) if v is P):
        for n in (0, 512):
            assert rc((i, None), (k, I64(n))) == -1, f"{name} null argument {i}, n = {n}"
    for change in bad:
        assert rc(change) == -1, f"{name} {change}"


# ---- fixtures ----

def floats(case, idx, name="coeff32.txt"):
    """The fp32 words idx of a coefficient file."""
    w = words(case, name).view(F32)
    return [w[i] for i in idx]


def compute_type(case):
    return HALF[testcase(case)["compute_dtype"]][1]


def check_fixture(case, name, *p):
    """The entry `name` and its reference model on the input of a case against its output."""
    t = {"ifm_dtype": "int16", "ofm_dtype": "int16", **testcase(case)}  # a table case names no type
    n = int(t["ifm_sv_size"]) * int(t.get("ifm_sv_iteration", 1))
    if name.endswith(("_a8", "_a16")):
        _, idt, it = FINT[t["ifm_dtype"]]
        ot = FINT[t["ofm_dtype"]][2]
        got, ref = runq(name, data(case, "ifm32.txt", idt)[:n], it, ot, *p)
    elif name.endswith("_bf16"):
        got, ref = run16(name, data(case, "ifm32.txt", np.uint16)[:n], HALF[t["ifm_dtype"]][1], *p)
    elif name.endswith("_bfp16"):
        got, ref = runb(name, data(case, "ifm32.txt")[:n // 8 * 9], *p)
    else:
        dt = np.int8 if "xint8" in name else np.uint8
        got, ref = run8(name, data(case, "ifm32.txt", dt)[:n], *p)
    check(got, data(case, ofm(case))[:got.nbytes], ref)

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""What edge.py promises about the inputs it makes (numpy only)."""

import numpy as np
import pytest

import edge as ed
from golden_float_cvt import decode_float

FLOATS, INTS = list(ed.FLOAT_STORE), list(ed.INT_STORE)
ALL = FLOATS + INTS


def codes(x, t):
    return x.view(np.uint32) if t == "f32" else x


@pytest.mark.parametrize("t", ALL)
def test_special(t):
    s = codes(ed.special(t), t)
    assert len(np.unique(s)) == len(s)
    if t in INTS:
        i = np.iinfo(s.dtype)
        assert {i.min, i.max, 0, 1} <= set(s.tolist())
        return
    v = decode_float(s, t)
    assert np.isnan(v).any() and (np.signbit(v) & (v == 0)).any() and (~np.signbit(v)).any()
    assert np.isinf(v).any() == (t != "fp8") and np.isfinite(codes(ed.finite(t), t)).all()
    assert v[np.isfinite(v)].max() == ed._limits(t)[0]


@pytest.mark.parametrize("t", ALL)
def test_edge_holds_every_pair(t):
    s, n = codes(ed.special(t), t), ed.pair_count(t)
    a, b, c = (codes(ed.edge(t, n, k), t) for k in range(3))
    assert set(zip(a.tolist(), b.tolist())) == {(x, y) for x in s.tolist() for y in s.tolist()}
    for x in (a, b, c):  # a short input starts with the whole table
        assert set(x[:len(s)].tolist()) == set(s.tolist())
    assert ed.edge(t, (4, n), 1).tobytes() == ed.edge(t, 4 * n, 1).tobytes()


@pytest.mark.parametrize("t", ["bf16", "f16", "fp8", "i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("k", [0, 1])
def test_edge_sweeps_every_code(t, k):
    bits = 8 if "8" in t else 16
    n = ed.pair_count(t) + 4 * len(ed.special(t)) + (1 << bits)
    assert len(np.unique(ed.edge(t, n, k))) == 1 << bits


@pytest.mark.parametrize("t", ALL)
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_lines(t, axis):
    """One class per line: a NaN or infinity stays in the lines meant to have it."""
    shape = [32, 32, 32]
    shape[axis] = 64
    x = ed.lines(t, shape, axis)
    assert x.shape == tuple(shape)
    x = np.moveaxis(codes(x, t), axis, -1).reshape(-1, 64)
    if t in INTS:
        assert x.min() == np.iinfo(x.dtype).min and x.max() == np.iinfo(x.dtype).max
        return
    v = decode_float(x, t)
    for r in range(64):
        cls = ed.line_class(r)
        nan, inf = np.isnan(v[r]).sum(), np.isinf(v[r]).sum()
        if cls == "mixed":
            continue
        assert nan == {"nan": 64, "one_nan": 1}.get(
            cls, {"one_inf": 1, "inf_minus_inf": 2}.get(cls, 0) if t == "fp8" else 0), cls
        assert inf == (0 if t == "fp8" else {"one_inf": 1, "inf_minus_inf": 2}.get(cls, 0)), cls
    sub = v[ed.CLASSES.index("subnormal")]
    assert (sub != 0).all() and (np.abs(sub) < ed._limits(t)[1]).all()


def test_f32_limits():
    v = ed.f32_limits()
    assert {127.5, 128.0, 255.5, 32767.5, 65535.5, 2.0**31, 2.0**63, 448.0, 464.0, 65504.0,
            65520.0} <= set(v.tolist()) and (np.sort(v) == np.sort(-v)).all()
    assert set(v.tolist()) <= set(ed.edge("f32", 4000, 1).tolist())


def test_line_classes_meet():
    n = len(ed.CLASSES)
    pairs = {(ed.line_class(r, 0), ed.line_class(r, 1)) for r in range(n * n)}
    assert len(pairs) == n * n
    assert [ed.line_class(r, 1) for r in range(n)] == list(ed.CLASSES)


@pytest.mark.parametrize("t,size", [("bfp16", 9), ("mx6", 12), ("mxfp4", 17)])
def test_blocks(t, size):
    b = ed.blocks(t, 96).reshape(96, size)
    assert {0, 1, 254, 255} <= set(b[:, 0].tolist()) and ed.blocks(t, 96, 1).tobytes() != b.tobytes()
    per = ed.BLOCK[t][0]
    assert ed.block_lines(t, (32, 2 * per)).size == 64 * size
    assert ed.block_lines(t, (2 * per, 32 * per), axis=0).size == 2 * per * 32 * size


@pytest.mark.parametrize("t", ALL)
def test_deterministic(t):
    for f in (lambda k: ed.edge(t, 999, k), lambda k: ed.lines(t, (20, 33), 1, k),
              lambda k: ed.mixed(t, 999, 0.1, k)):
        assert f(1).tobytes() == f(1).tobytes() and f(0).tobytes() != f(1).tobytes()


@pytest.mark.parametrize("t", ["f32", "fp8", "i8"])
def test_lines_over_several_axes(t):
    """Everything one output depends on is one line; a group of lines shares its class."""
    x = codes(ed.lines(t, (6, 32, 5), (0, 2)), t).transpose(1, 0, 2).reshape(32, 30)
    assert (x == codes(ed.lines(t, (32, 30)), t)).all()
    g = codes(ed.lines(t, (64, 128), 0, group=8), t)
    if t != "i8":
        nan = np.isnan(decode_float(g, t)).all(axis=0).reshape(16, 8)
        assert (nan == nan[:, :1]).all() and nan.any() and not nan.all()
    assert len(ed.all_lines(t, (3, 6, 8), (0, 1))) == 2 and len(ed.all_lines(t, (3, 6, 8), 2)) == 1


@pytest.mark.parametrize("t,size", [("bfp16", 9), ("mx6", 12), ("mxfp4", 17)])
def test_blocks_keep_nan_groups_apart(t, size):
    """At most a fifth of the 64-value groups holds a NaN block, whatever the row length."""
    per = 64 // ed.BLOCK[t][0]
    nan = (ed.blocks(t, 100 * per).reshape(100, per, size)[..., 0] == 255).any(axis=1)
    assert nan.sum() == 20
    for row in (2, 4, 8):
        assert 0 < nan[:96].reshape(-1, row).any(axis=1).sum()


def test_coefficients():
    a, b = (np.isfinite(ed.coefs(64, k)) for k in (0, 1))
    assert (a[:16] & b[:16]).all() and not a.all() and not b.all()
    cases = ed.one_special([0.5, 3])
    n = len(ed.COEFS) + len(ed.special("i32"))
    assert cases[0] == [0.5, 3] and len(cases) == 1 + n and len(ed.one_special([0.5, 3], [0])) == 1 + len(ed.COEFS)
    assert all((c[0] != 0.5) != (c[1] != 3) or c == [0.5, 3] for c in cases[1:])

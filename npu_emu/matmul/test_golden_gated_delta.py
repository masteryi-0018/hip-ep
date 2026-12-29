# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The gated delta-rule step entries against the numpy reference, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_gated_delta as gd
from golden_float_cvt import bf16_to_f32, f32_to_bf16
from npu import I64, OUT, OUT2, callx, raw_rc
from testing import same

RNG = np.random.default_rng(1811)
D = gd.D
SIZES = [(1, 1), (2, 2), (2, 6), (4, 16)]   # key heads, value heads
MODES = [(0.0078125, 0.08838834764831845, 0, 0.0), (0.08838834764831845, 1.0, 1, 0.0),
         (-3.0, 0.5, 1, 1e-3)]              # q / k multiplier, L2 norm, its epsilon

NONFINITE = ("one_nan", "one_inf", "inf_minus_inf", "nan", "mixed", "max", "overflow")


def operands(hk, hv, wide=False, terms=0):
    """(qk, v, ba) or, with terms, (rows, taps, terms, z, w), then A, dt_bias, state; wide: gate
    inputs far into both saturations."""
    s = 40.0 if wide else 1.5

    def bf(scale, shape):
        return f32_to_bf16((scale * RNG.standard_normal(shape)).astype(np.float32))

    def f(v):
        return v.astype(np.float32)
    tail = (f(-np.exp(RNG.uniform(-9, 1.5, hv))), f(s * RNG.standard_normal(hv)),
            f(0.3 * RNG.standard_normal((hv, D, D))))
    if not terms:
        return bf(1, (2 * hk, D)), bf(1, (hv, D)), bf(s, 2 * hv), *tail
    c = (4, 2 * hk + hv, D)
    return (bf(0.8, c), bf(0.35, c), bf(s, (terms, 2 * hv)), bf(0.6, (hv, D)), bf(1, D), *tail)


def check(ops, mode, hk, norm_eps=None, in_place=False):
    """Compares both outputs; returns the golden ones."""
    fused = len(ops) == 8
    state, hv = ops[-1], ops[-1].shape[0]
    q, k, l2, eps = mode
    with np.errstate(all="ignore"):
        if fused:
            s, o = gd.gated_delta_rule_step_fused(*ops, *mode, norm_eps)
        else:
            s, o = gd.gated_delta_rule_step(*ops, *mode)
    args = [*ops[:-1], OUT if in_place else state, OUT, OUT2, I64(hk), I64(hv)]
    args += [I64(ops[2].shape[0])] if fused else []
    args += [q, k, l2, eps] + ([norm_eps] if fused else [])
    gs, go = callx("npu_gated_delta_rule_step" + ("_fused" if fused else ""), *args,
                   outs=[state if in_place else state.nbytes, 2 * hv * D])
    same(gs.view(np.float32), s, "state")
    same(go.view(np.uint16), o, "out")
    return s, o


@pytest.mark.parametrize("hk,hv", SIZES)
@pytest.mark.parametrize("mode", range(len(MODES)))
@pytest.mark.parametrize("wide", [False, True])
def test_step(hk, hv, mode, wide):
    s, _ = check(operands(hk, hv, wide), MODES[mode], hk)
    assert np.isfinite(s).all()


@pytest.mark.parametrize("hk,hv", SIZES)
@pytest.mark.parametrize("mode", range(len(MODES)))
def test_step_fused(hk, hv, mode):
    terms = (1, 3, 8)[(hv + mode) % 3]
    s, _ = check(operands(hk, hv, terms == 3, terms), MODES[mode], hk,
                 0.0 if terms == 1 else 1e-5)
    assert np.isfinite(s).all()


@pytest.mark.parametrize("terms", [0, 2])
def test_in_place(terms):
    """The new state may overwrite the old one."""
    check(operands(2, 4, False, terms), MODES[1], 2, 1e-6, in_place=True)


def test_gates():
    """decay and beta over their whole range: with q = k = 0 the new state is decay * S, and with
    S = 0 and a one-hot k the new state row is beta * v."""
    hv = 256
    ba = np.zeros(2 * hv, np.uint16)
    x = np.concatenate([np.linspace(-130, 130, hv - 8),
                        [0.0, -0.0, 87.3, 88.0, -87.3, 1e4, -1e4, 1e-3]])
    ba[:hv] = ba[hv:] = f32_to_bf16(x.astype(np.float32))
    qk, v = np.zeros((2, D), np.uint16), np.full((hv, D), 0x3F80, np.uint16)
    a = -np.exp(RNG.uniform(-9, 2, hv)).astype(np.float32)
    dt = RNG.standard_normal(hv).astype(np.float32)
    one = np.zeros((hv, D, D), np.float32)
    one[:, 0] = 1
    s, _ = check((qk, v, ba, a, dt, one), (1.0, 1.0, 0, 0.0), 1)
    assert s.max() == 1 and s[:, 0].min() < 1e-30
    qk[1, 5] = 0x3F80
    s, _ = check((qk, v, ba, a, dt, 0 * one), (1.0, 1.0, 0, 0.0), 1)
    # the Newton reciprocal of 1 is an ulp low
    assert s[:, 5].max() == np.float32(1 - 2.0 ** -24) and s[:, 5].min() < 1e-30


def test_reduce_add_alignment():
    """k . q adds its 32 lanes in one aligned sum: 2^24 + 31 lanes of 0.75 is not the sum of a tree
    of rounded adds."""
    qk = np.zeros((2, D), np.uint16)
    qk[0], qk[1, :32] = 0x3F80, f32_to_bf16(np.float32(0.75))
    qk[1, 0] = f32_to_bf16(np.float32(2.0 ** 24))
    zero = np.zeros(1, np.float32)
    ops = (qk, np.full((1, D), 0x3F80, np.uint16), np.zeros(2, np.uint16), zero, zero,
           np.zeros((1, D, D), np.float32))
    check(ops, (1.0, 1.0, 0, 0.0), 1)


# ---- edge values ----

@pytest.mark.parametrize("mode", range(len(MODES)))
def test_step_lines(mode):
    """One class per sum: the state columns (S^T k, S^T q), then the q and k rows (k . q, the
    norms), a row per head."""
    hv = 8
    qk, v, ba, *tail = operands(hv, hv)
    s, o = check((qk, v, ba, *tail[:2], ed.lines("f32", (hv, D, D), 1)), MODES[mode], hv)
    bad = ~np.isfinite(bf16_to_f32(o)).all(0)
    assert set(np.nonzero(bad)[0] % 16) <= {ed.CLASSES.index(c) for c in NONFINITE}
    for start in (0, 5):
        check((ed.lines("bf16", (2 * hv, D), 1, 0, start), v, ba, *tail), MODES[mode], hv)


@pytest.mark.parametrize("mode", range(len(MODES)))
def test_step_fused_lines(mode):
    """One class per sum: the four taps of a channel (v rows), the gate terms of a head, the
    outputs of a head under the RMSNorm (v rows of one class, from the last tap alone)."""
    hv = 16
    rows, taps, terms, *rest = operands(1, hv, False, 8)
    edge_rows, edge_taps = rows.copy(), taps.copy()
    for k, x in enumerate((edge_rows, edge_taps)):
        x[:, 2:] = ed.lines("bf16", (4, hv, D), 0, k)
    check((edge_rows, edge_taps, terms, *rest), MODES[mode], 1, 1e-5)
    check((rows, taps, ed.lines("bf16", (8, 2 * hv), 0), *rest), MODES[mode], 1, 1e-5)
    one_tap, v_rows = taps.copy(), rows.copy()
    one_tap[:3, 2:], one_tap[3, 2:] = 0, 0x3F80
    v_rows[3, 2:] = ed.lines("bf16", (hv, D), 1)
    check((v_rows, one_tap, terms, *rest), MODES[mode], 1, 1e-5)


@pytest.mark.parametrize("terms", [0, 2])
def test_edge_elementwise(terms):
    """v (or z and w), the gate inputs, A and dt_bias, one operand at a time; each value reaches one
    output column or one head."""
    hv, mode = 18, MODES[1]
    ops = operands(1, hv, False, terms)
    n = len(ops)
    coefs = np.resize(ed.COEFS, hv).astype(np.float32)
    cases = {n - 3: coefs, n - 2: coefs}
    if terms:
        cases |= {2: ed.edge("bf16", (terms, 2 * hv)), 3: ed.edge("bf16", (hv, D)),
                  4: ed.edge("bf16", D)}
    else:
        cases |= {1: ed.edge("bf16", (hv, D)), 2: ed.edge("bf16", 2 * hv)}
    for i, x in cases.items():
        check((*ops[:i], x, *ops[i + 1:]), mode, 1, 1e-6)
    check((*ops[:-3], coefs, np.roll(coefs, 5), ops[-1]), mode, 1, 1e-6)


@pytest.mark.parametrize("rate", [1e-4, 0.02])
@pytest.mark.parametrize("hk,hv", [(1, 2), (3, 6)])
@pytest.mark.parametrize("mode", range(len(MODES)))
@pytest.mark.parametrize("terms", [0, 1, 4])
def test_mixed(rate, hk, hv, mode, terms):
    ops = [ed.mixed("f32" if x.dtype == np.float32 else "bf16", x.shape, rate, k)
           for k, x in enumerate(operands(hk, hv, False, terms))]
    check(ops, MODES[mode], hk, 1e-6)


@pytest.mark.parametrize("terms", [0, 2])
def test_edge_scalars(terms):
    """One edge value at a time in the multipliers and the epsilons; the fused entry shares the
    step and adds norm_eps."""
    ops = operands(1, 1, False, terms)
    for v in ed.COEFS:
        if terms:
            check(ops, (v, 1.0, 1, v), 1, 1e-5)
            check(ops, (1.0, 1.0, 1, 0.0), 1, v)
        else:
            for mode in ((v, 1.0, 0, 0.0), (1.0, v, 1, 0.0), (1.0, 1.0, 1, v)):
                check(ops, mode, 1)


def test_bad_args():
    """Every entry returns -1 for arguments it cannot take, before touching memory."""
    p = np.zeros(8, np.uint16)
    for name, ptrs, fused in (("npu_gated_delta_rule_step", 8, False),
                              ("npu_gated_delta_rule_step_fused", 10, True)):
        def rc(hk=1, hv=1, terms=1, l2=0, null=None):
            args = [None if k == null else p for k in range(ptrs)] + [I64(hk), I64(hv)]
            args += [I64(terms)] if fused else []
            return raw_rc(name, *args, 1.0, 1.0, l2, 0.0, *([0.0] if fused else []))
        for k in range(ptrs):
            assert rc(null=k) == -1 and rc(null=k, hv=0) == -1, (name, k)
        for bad in (dict(hk=0), dict(hk=-1), dict(hv=-1), dict(hk=2, hv=3), dict(hk=2, hv=1),
                    dict(l2=2), dict(l2=-1), dict(hv=1 << 50), dict(hk=1 << 62, hv=1 << 62)):
            assert rc(**bad) == -1, (name, bad)
        assert rc(hv=0) == 0, name   # no value heads: nothing is launched
        if fused:
            for bad in (dict(terms=0), dict(terms=-1), dict(terms=1 << 62)):
                assert rc(**bad) == -1, bad

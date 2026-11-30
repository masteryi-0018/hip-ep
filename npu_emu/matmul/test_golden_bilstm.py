# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""npu_bidirectional_lstm_bf16 against the numpy reference, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_bilstm as gl
from golden_float_cvt import bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16
from npu import I64, OUT, OUT2, raw_rc
from testing import ALL16, call_n, same

RNG = np.random.default_rng(1607)


def bf16(v):
    return f32_to_bf16(np.asarray(v, np.float32))


def random_lut():
    """The default table with perturbed offsets and slopes."""
    words = gl._default_lut().reshape(-1, 2)
    off = words[:, 0] + np.float32(2.0 ** -6) * RNG.uniform(-1, 1, words.shape[0]).astype(np.float32)
    sl = words[:, 1] * RNG.uniform(0.9, 1.1, words.shape[0]).astype(np.float32)
    return np.stack([off, sl], 1).reshape(-1).astype(np.float32)


LUTS = {"default": gl._default_lut(), "random": random_lut()}


def check_gate_lut(lut, is_tanh):
    """The gate sigmoid / tanh on every f16 code, NaN and infinity included."""
    want = f32_to_f16((gl._tanh_lut if is_tanh else gl._sigmoid_lut)(f16_to_f32(ALL16), lut))
    got = call_n("npu_test_bilstm_gate_lut", ALL16, lut, is_tanh, OUT, I64(ALL16.size),
                 n=ALL16.size, dt=np.uint16)
    same(got, want, x=ALL16)


def check_bilstm(ops, lut, rev, model_ops=None):
    """The entry on ops (x, h0, c0, w, r, b) against the model on model_ops (default: the
    same); returns y and c as fp32."""
    x, h0 = ops[:2]
    (seq, n_in), hid = x.shape, h0.size
    y, c = gl.bidirectional_lstm_bf16(*map(bf16_to_f32, model_ops or ops), lut, bool(rev))
    gy, gc = call_n("npu_bidirectional_lstm_bf16", *ops, lut, OUT, OUT2, I64(seq), I64(n_in),
                    I64(hid), rev, n=seq * hid, n2=hid, dt=np.uint16)
    same(gy, y, "y")
    same(gc, c, "c")
    return bf16_to_f32(y), bf16_to_f32(c)


@pytest.mark.parametrize("lut", list(LUTS))
@pytest.mark.parametrize("is_tanh", [0, 1])
def test_gate_lut_exhaustive(lut, is_tanh):
    check_gate_lut(LUTS[lut], is_tanh)


CASES = [
    # seq, input, hidden, reverse, weight scale, lut
    (1, 4, 16, 0, 1.0, "default"),
    (3, 8, 16, 1, 1.0, "default"),
    (5, 64, 32, 0, 0.5, "default"),
    (5, 64, 32, 1, 0.5, "random"),
    (9, 20, 48, 0, 2.0, "default"),
    (9, 20, 48, 1, 2.0, "random"),
    (4, 256, 16, 0, 0.25, "default"),
    (12, 36, 32, 1, 3.0, "default"),
    (7, 128, 48, 0, 1.0, "random"),
    (2, 12, 16, 1, 8.0, "default"),
]


def operands(seq, n_in, hid, scale):
    x = bf16(RNG.standard_normal((seq, n_in)))
    h0 = bf16(0.5 * RNG.standard_normal(hid))
    c0 = bf16(RNG.standard_normal(hid) * np.exp2(RNG.integers(-3, 4, hid)))
    w = bf16(scale / np.sqrt(n_in) * RNG.standard_normal((4 * hid, n_in)))
    r = bf16(scale / np.sqrt(hid) * RNG.standard_normal((4 * hid, hid)))
    b = bf16(RNG.standard_normal(8 * hid))
    return x, h0, c0, w, r, b


@pytest.mark.parametrize("seq,n_in,hid,rev,scale,lut", CASES)
def test_bilstm_random(seq, n_in, hid, rev, scale, lut):
    y, c = check_bilstm(operands(seq, n_in, hid, scale), LUTS[lut], rev)
    assert np.all(np.isfinite(y)) and np.all(np.isfinite(c))


# Seeds whose outputs depend on rounding f * c before the add.
@pytest.mark.parametrize("seed", [7448, 7896, 8134])
def test_bilstm_cell_rounding(seed):
    rng = np.random.default_rng(seed)
    seq, n_in, hid = 3, 4, 16
    x = bf16(rng.standard_normal((seq, n_in)))
    h0 = bf16(rng.standard_normal(hid))
    c0 = bf16(4 * rng.standard_normal(hid))
    w = bf16(rng.standard_normal((4 * hid, n_in)))
    r = bf16(rng.standard_normal((4 * hid, hid)) / 4)
    b = bf16(rng.standard_normal(8 * hid))
    check_bilstm((x, h0, c0, w, r, b), LUTS["default"], 0)


@pytest.mark.parametrize("rev", [0, 1])
def test_bilstm_wx_matrix_mac(rev):
    """W.x is one matrix MAC per 32 inputs, not fp32 chains: inputs 0 and 4 give products
    +-2^40 that cancel, and the 32-input tile aligns the bias and the other products to
    that exponent, so W.x + b is 0 - as if x and the W bias were zero. Chains over k mod 4
    would keep the small products and the bias."""
    rng = np.random.default_rng(5)
    seq, n_in, hid = 3, 64, 16
    x = rng.standard_normal((seq, n_in))
    w = rng.standard_normal((4 * hid, n_in))
    x[:, [0, 4, 32, 36]] = 2.0 ** 20
    w[:, [0, 32]], w[:, [4, 36]] = 2.0 ** 20, -(2.0 ** 20)
    x, w = bf16(x), bf16(w)
    h0, c0 = bf16(0.5 * rng.standard_normal(hid)), bf16(rng.standard_normal(hid))
    r = bf16(rng.standard_normal((4 * hid, hid)) / 4)
    b = bf16(rng.standard_normal(8 * hid))
    b_r = b.copy()
    b_r[:4 * hid] = 0
    check_bilstm((x, h0, c0, w, r, b), LUTS["default"], rev, (np.zeros_like(x), h0, c0, w, r, b_r))


def test_bad_args():
    p = np.zeros(64, np.uint16)
    lut = LUTS["default"]
    for n_in, hid, seq, rev in ((6, 16, 1, 0), (8, 24, 1, 0), (0, 16, 1, 0), (8, 16, -1, 0),
                                (8, 16, 1, 2), (8, 16, 1, -1), (8, 16, 1 << 60, 0),
                                (4, 1 << 62, 1, 0)):
        assert raw_rc("npu_bidirectional_lstm_bf16", p, p, p, p, p, p, lut, p, p, I64(seq),
                      I64(n_in), I64(hid), rev) == -1, (n_in, hid, seq, rev)
    for k in range(9):   # each required pointer
        args = [p] * 6 + [lut] + [p] * 2
        args[k] = None
        assert raw_rc("npu_bidirectional_lstm_bf16", *args, I64(1), I64(8), I64(16), 0) == -1, k
    assert raw_rc("npu_test_bilstm_gate_lut", None, lut, 0, p, I64(4)) == -1
    assert raw_rc("npu_test_bilstm_gate_lut", p, lut, 0, None, I64(0)) == -1   # also when empty
    assert raw_rc("npu_test_bilstm_gate_lut", p, lut, 0, p, I64(-1)) == -1
    assert raw_rc("npu_test_bilstm_gate_lut", p, lut, 0, p, I64(0)) == 0
    # seq 0: y is empty; a null y is still rejected
    assert raw_rc("npu_bidirectional_lstm_bf16", p, p, p, p, p, p, lut, None, p, I64(0), I64(8),
                  I64(16), 0) == -1


# ---- edge values ----

@pytest.mark.parametrize("is_tanh", [0, 1])
@pytest.mark.parametrize("entry", ed.COEFS)
def test_gate_lut_edge_entries(is_tanh, entry):
    lut = LUTS["default"].copy()
    lut[RNG.choice(lut.size, 24, replace=False)] = entry
    check_gate_lut(lut, is_tanh)


@pytest.mark.parametrize("start", range(len(ed.CLASSES)))
@pytest.mark.parametrize("side", ["w", "r"])
def test_bilstm_lines(start, side):
    """One time step: x (side w) or h0 (side r) of the class `start` against weight rows of every
    class; the other product stays ordinary."""
    x, h0, c0, w, r, b = operands(1, 36, 32, 1.0)
    if side == "w":
        x, w = ed.lines("bf16", (1, 36), 1, 0, start), ed.lines("bf16", (128, 36), 1, 1)
    else:
        h0, r = ed.lines("bf16", (1, 32), 1, 0, start)[0], ed.lines("bf16", (128, 32), 1, 1)
    check_bilstm((x, h0, c0, w, r, b), LUTS["default"], start % 2)


@pytest.mark.parametrize("lut", list(LUTS))
def test_bilstm_edge_state(lut):
    """The elementwise operands: every edge value in c0, in the W biases and in the R biases."""
    x, h0, c0, w, r, b = operands(1, 12, 48, 1.0)
    c = ed.edge("bf16", 48)
    check_bilstm((x, h0, c, w, r, b), LUTS[lut], 0)
    check_bilstm((x, h0, c0, w, r, ed.edge("bf16", (2, 4 * 48), 1).reshape(-1)), LUTS[lut], 0)


@pytest.mark.parametrize("rate", [0.002, 0.02, 0.2])
@pytest.mark.parametrize("rev", [0, 1])
@pytest.mark.parametrize("lut", list(LUTS))
def test_bilstm_mixed(rate, rev, lut):
    """NaN and infinity through four time steps."""
    ops = [ed.mixed("bf16", v.shape, rate, k) for k, v in enumerate(operands(4, 12, 16, 1.0))]
    check_bilstm(ops, LUTS[lut], rev)

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for sigmoid / tanh: quantized on the hardware tanh table, quantized on an
interpolation table, and the direct bf16 / f16 / fp8 table variants."""

import numpy as np

from golden_act import sigmoid_tanh
from golden_float_cvt import kFtzIn, round_float
from golden_int_round import Rnd
from golden_mac import mul_q
from golden_minmax import vclamp
from golden_mmac import fp8_decode_identity
from golden_nlf import lut_index, lut_interp, tanh_acc
from golden_quant import fp8_out
from golden_unary import fp8_scaled, half, qdq

F32 = np.float32
BF16, F16 = "bf16", "f16"
LUT_ELEMENTS = 128


def _interp(x, lut, k, t, rnd):
    """fma(x, slope, offset) of the entry of x; f16 rounds the slope to f16 first."""
    lut = np.asarray(lut, F32)
    return lut_interp(x, lut, lut_index(x, k, LUT_ELEMENTS, rnd), "f16" if t == F16 else "f32", rnd)


def _sigmoid_lut_core(x, t, rnd, lut):
    """Sigmoid table on t values x (fp32), result as t values."""
    o = round_float(_interp(x, lut, 8.0, t, rnd), t, rnd)
    o = np.where(x < F32(-8), F32(0), o)
    o = np.where(x >= F32(8), F32(1), o)
    return o.astype(F32)


def _tanh_lut_core(x, t, rnd, lut):
    """Tanh table: bf16 selects -1 / 1 outside [-4, 4), f16 clamps the interpolant to
    [-1, 1]; result as t values."""
    o = round_float(_interp(x, lut, 16.0, t, rnd), t, rnd)
    if t == F16:
        o = vclamp(o, F32(-1), F32(1))
    else:
        o = np.where(x < F32(-4), F32(-1), o)
        o = np.where(x >= F32(4), F32(1), o)
    return o.astype(F32)


def sigmoid_a8(x, out_t, t, dq_zp, dq_sc, q_zp, q_sc):
    """0.5 - tanh(-v / 2) / 2, half away from zero."""
    return qdq(x, out_t, t, (dq_zp, dq_sc, q_zp, q_sc), Rnd.kHalfAway, kFtzIn,
               lambda v: sigmoid_tanh(v, t, Rnd.kHalfAway))


def tanh_a8(x, out_t, t, dq_zp, dq_sc, q_zp, q_sc):
    return qdq(x, out_t, t, (dq_zp, dq_sc, q_zp, q_sc), Rnd.kHalfAway, kFtzIn,
               lambda v: tanh_acc(v, t))


def qdq_sigmoid_lut_a8(x, out_t, lut, dq_zp, dq_sc, q_zp, q_sc):
    """bf16 core, half away from zero."""
    return qdq(x, out_t, BF16, (dq_zp, dq_sc, q_zp, q_sc), Rnd.kHalfAway, kFtzIn,
               lambda v: _sigmoid_lut_core(v, BF16, Rnd.kHalfAway, lut))


def qdq_tanh_lut_a8(x, out_t, lut, dq_zp, dq_sc, q_zp, q_sc):
    """f16 core, half to even."""
    return qdq(x, out_t, F16, (dq_zp, dq_sc, q_zp, q_sc), Rnd.kHalfEven, kFtzIn,
               lambda v: _tanh_lut_core(v, F16, Rnd.kHalfEven, lut))


def elementwise_sigmoid_lut_bf16(bits, t, lut):
    """bf16 / f16 bits in and out, half to even."""
    return half(bits, t, Rnd.kHalfEven, lambda x: _sigmoid_lut_core(x, t, Rnd.kHalfEven, lut))


def elementwise_tanh_lut_bf16(bits, t, lut):
    """bf16 / f16 bits in and out, half to even."""
    return half(bits, t, Rnd.kHalfEven, lambda x: _tanh_lut_core(x, t, Rnd.kHalfEven, lut))


def elementwise_sigmoid_lut_fp8(codes, lut, s_in, recip):
    """fp32 interpolation clamped to [0, 1], times recip, to fp8 without a +-448 clamp."""
    xr = mul_q(fp8_decode_identity(codes), F32(s_in))
    o = vclamp(_interp(xr, lut, 8.0, "f32", Rnd.kHalfAway), F32(0), F32(1))
    return fp8_out(o, F32(recip), Rnd.kHalfAway, 0)


def elementwise_tanh_lut_fp8(codes, lut, t, s_in, recip):
    """Scale into t, tanh table core in t, times recip (exact), +-448 clamp."""
    return fp8_scaled(codes, t, s_in, recip, Rnd.kHalfAway,
                      lambda x: _tanh_lut_core(x, t, Rnd.kHalfAway, lut))


def elementwise_lut_a16(x, out_t, lut, lut_entries):
    """The odd int16 function with the values lut on x >= 0, constant from lut_entries - 1 on."""
    x = np.asarray(x, np.int64)
    y = np.asarray(lut, np.int64)[np.minimum(np.abs(x), lut_entries - 1)]
    return np.where(x < 0, -y, y)


# the 16-bit variants share the models
sigmoid_a16 = sigmoid_a8
tanh_a16 = tanh_a8
qdq_sigmoid_lut_a16 = qdq_sigmoid_lut_a8
qdq_tanh_lut_a16 = qdq_tanh_lut_a8

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for matmul/xint8_conv.h. Logical HWC / HWIO tensors, int64 arithmetic."""

import numpy as np

from golden_act import hw_gelu_f32
from golden_conv import conv_int, dwc_int
from golden_float_cvt import float_to_int, int_f32, int_to_float
from golden_int_round import Rnd, clamp64, saturate, shift_round, srs, wrap32
from golden_mac import add_q, mac_exact, mul_q, sub_q
from golden_minmax import vmax
from golden_qdq_conv import silu_q
from golden_quant import requant_tail

f32 = np.float32


def _ups32(v, shift):
    """v << shift saturated to int32 (a negative shift floors)."""
    return saturate(shift_round(np.asarray(v, np.int64), -shift, Rnd.kFloor), "i32")


def _acc(conv, bias, shift_bias):
    """The int64 convolution sums plus the bias in a 32-bit accumulator: none, int16 (shifted) or
    int32 (accumulator units, not shifted)."""
    if bias is None:
        return wrap32(conv)
    bias = np.asarray(bias)
    return wrap32(conv + (bias.astype(np.int64) if bias.dtype == np.int32
                          else _ups32(bias, shift_bias)))


def _t(dt):
    """The type name of an int8 / uint8 output dtype."""
    return "i8" if np.dtype(dt) == np.int8 else "u8"


def _clamp_word(max_value, out_dt):
    """The uint8 clamp word in the output's signedness."""
    return int(np.int8(np.uint8(max_value))) if out_dt == np.int8 else int(max_value)


def _lrelu(a, alpha, shift, out_dt):
    """max(A, alpha * A) with the fp32 slope alpha, scaled exactly by 2^-shift."""
    m = vmax(int_f32(a), mac_exact(a, f32(alpha), f32(0)))
    return float_to_int(m, _t(out_dt), -shift).astype(out_dt)


def _gelu_chain(r, activation, gelu):
    """The GeLU kernel of activations 6 / 10 on the int8 result; gelu = (ka, c, kdsp, up_path,
    rnd_id, a_shift, b_shift, q4_shift, r_shift, K, P)."""
    import golden_gelu as gg
    if activation == 6:
        return gg.qdq_gelu_exp2_a8(r, 0, 0.0, gelu[0], gelu[1], gelu[2], "i8").astype(np.int8)
    return gg.xint8_gelu(r, *gelu[3:], pe=1)


def xint8_conv(ifm, wts, bias, out_dt, sh, sw, lrelu_alpha, max_value, shift_bias,
               shift_lrelu_pos, shift_out, activation, gelu=(0.0,) * 3 + (0,) * 8):
    a = _acc(conv_int(ifm, wts, sh, sw), bias, shift_bias)
    if activation == 3:
        return _lrelu(a, int_to_float(lrelu_alpha, -16, Rnd.kHalfEven), shift_lrelu_pos, out_dt)
    r = srs(a, shift_out, _t(out_dt))
    if activation in (1, 2):
        r = np.minimum(r, _clamp_word(max_value, out_dt))
    r = r.astype(out_dt)
    return _gelu_chain(r, activation, gelu) if activation in (6, 10) else r


def xint8_conv_pin_buffer(ifm, wts, bias, out_dt, sh, sw, max_value, shift_bias, shift_out,
                          activation, gelu=(0.0,) * 3 + (0,) * 8):
    return xint8_conv(ifm, wts, bias, out_dt, sh, sw, 0, max_value, shift_bias, 0, shift_out,
                      activation, gelu)


xint8_conv_pin_stream = xint8_conv_pin_buffer


def xint8_conv1x1ci64co64(ifm, wts, bias, shift_bias, shift_out):
    """wts Ci x Co."""
    return xint8_conv(ifm, wts.reshape(1, 1, *wts.shape), bias, np.int8, 1, 1, 0, 0,
                      shift_bias, 0, shift_out, 0)


def spec_xint8_conv(ifm, wts, bias, shift_bias, shift_out, activation, xgelu=(0,) * 8):
    return xint8_conv(ifm, wts.reshape(1, 1, *wts.shape), bias, np.int8, 1, 1, 0, 0,
                      shift_bias, 0, shift_out, activation, (0.0,) * 3 + tuple(xgelu))


def _depthwise(ifm, wts, bias, out_dt, sh, sw, shift_bias, shift_out, max_value, activation,
               away):
    a = _acc(dwc_int(ifm, wts, sh, sw), bias, shift_bias)
    rnd = Rnd.kHalfAway if away else Rnd.kHalfEven
    r = srs(a, shift_out, _t(out_dt), rnd)
    if activation:
        r = np.minimum(r, _clamp_word(max_value, out_dt))
    return r.astype(out_dt)


def xint8_depthwise_conv(ifm, wts, bias, out_dt, sh, sw, shift_bias, shift_out, max_value,
                         activation):
    return _depthwise(ifm, wts, bias, out_dt, sh, sw, shift_bias, shift_out, max_value,
                      activation, False)


def xint8_dwc7x7_s1(ifm, wts, bias, out_dt, shift_bias, shift_out, max_value, activation):
    return _depthwise(ifm, wts, bias, out_dt, 1, 1, shift_bias, shift_out, max_value, activation,
                      True)


def xint8_dwc3x3_conv1x1_fused(ifm, dwc_wts, dwc_bias, pw_wts, pw_bias, sh, sw, dwc_shift_bias,
                               dwc_shift_out, pw_shift_bias, pw_shift_lrelu_pos, pw_shift_out,
                               pw_lrelu_alpha, pw_activation):
    d = xint8_depthwise_conv(ifm, dwc_wts, dwc_bias, np.int8, sh, sw, dwc_shift_bias,
                             dwc_shift_out, 0, 0)
    if pw_activation == 0:
        return xint8_conv1x1ci64co64(d, pw_wts, pw_bias, pw_shift_bias, pw_shift_out)
    a = _acc(d.astype(np.int64) @ pw_wts.astype(np.int64), pw_bias, pw_shift_bias)
    return _lrelu(a, pw_lrelu_alpha, pw_shift_lrelu_pos, np.int8)


def _conv_add(ifm, ifm2, wts, bias, x0, sh, sw, lrelu_alpha, max_value, shift_bias,
              shift_lrelu_pos, shift_lrelu_neg, shift_out, shift_in, shift_in1, shift_res,
              has_conv_output_q, activation, mac_coeff=0, mac_shift_x0=0, mac_shift_out=0):
    a = _acc(conv_int(ifm, wts, sh, sw), bias, shift_bias)
    if activation == 3:
        neg = np.minimum(srs(a, shift_lrelu_neg, "i16"), 0)
        pos = srs(a, shift_lrelu_pos, "u16")
        m = srs(pos, -shift_out, "i32", Rnd.kFloor) + lrelu_alpha * neg
        y = srs(m, shift_out, "i8")
        s = wrap32(_ups32(y, shift_in) + _ups32(ifm2, shift_in1))
        r = srs(s, shift_res, "i8")
    else:
        q8 = srs(a, shift_in, "i8")
        # has_conv_output_q 2 drops the power of two common to the three scales before the add
        m = min(shift_in, shift_in1, shift_out)
        if has_conv_output_q != 2 or m < 0 or shift_in - m > 7:
            m = 0
        q = _ups32(q8, shift_in - m) if has_conv_output_q else a
        s = wrap32(q + _ups32(ifm2, shift_in1 - m))
        if activation:
            s = np.minimum(s, shift_round(max_value, m - shift_out, Rnd.kFloor))
        r = clamp64(shift_round(s, shift_out - m, Rnd.kHalfEven), 0 if activation else -128, 127)
    if x0 is not None:
        m = wrap32(mac_coeff * r + _ups32(x0, mac_shift_x0))
        r = srs(m, mac_shift_out, "i8")
    return r.astype(np.int8)


def xint8_conv_add(ifm, ifm2, wts, bias, sh, sw, lrelu_alpha, max_value, shift_bias,
                   shift_lrelu_pos, shift_lrelu_neg, shift_out, shift_in, shift_in1, shift_res,
                   has_conv_output_q, activation):
    return _conv_add(ifm, ifm2, wts, bias, None, sh, sw, lrelu_alpha, max_value, shift_bias,
                     shift_lrelu_pos, shift_lrelu_neg, shift_out, shift_in, shift_in1, shift_res,
                     has_conv_output_q, activation)


def xint8_conv_add_distill(x0, r1, r2, c4, d_wts, d_bias, wts, bias, d_shifts, shift_bias,
                           shift_out, shift_in, shift_in1, has_conv_output_q):
    """d_wts, d_bias, d_shifts (shift_bias, shift_out): of the three 1x1 convolutions."""
    d = [xint8_conv(x, w[None, None], b, np.int8, 1, 1, 0, 0, sb, 0, so, 0)
         for x, w, b, (sb, so) in zip((x0, r1, r2), d_wts, d_bias, d_shifts)]
    return xint8_conv_add(np.concatenate(d + [c4], 2), x0, wts[None, None], bias, 1, 1, 0, 0,
                          shift_bias, 0, 0, shift_out, shift_in, shift_in1, 0, has_conv_output_q, 0)


def xint8_conv_add_mac(ifm, ifm2, wts, bias, x0, sh, sw, shift_bias, shift_out, shift_in,
                       shift_in1, mac_coeff, mac_shift_x0, mac_shift_out):
    return _conv_add(ifm, ifm2, wts, bias, x0, sh, sw, 0, 0, shift_bias, 0, 0, shift_out,
                     shift_in, shift_in1, 0, 2, 0, mac_coeff, mac_shift_x0, mac_shift_out)


def qxint8_conv(ifm, wts, bias, out_dt, sh, sw, lrelu_alpha, max_value, shift_bias,
                shift_lrelu_pos, shift_out, ofm_scale, inv_ofm_scale, ofm_zero_point,
                output_zero_point_acc, activation):
    a = _acc(conv_int(ifm, wts, sh, sw), bias, shift_bias)
    t, zp = _t(out_dt), ofm_zero_point
    if activation == 3:
        # max(A, alpha * A + (1 - alpha) * O), O = output_zero_point_acc
        with np.errstate(all="ignore"):
            alpha = f32(lrelu_alpha)
            offset = mul_q(sub_q(f32(1), alpha), f32(output_zero_point_acc))
            v = vmax(int_f32(a), add_q(mac_exact(a, alpha, f32(0)), offset))
        return float_to_int(v, t, -shift_lrelu_pos).astype(out_dt)
    r = srs(a, shift_out, t)
    if activation in (1, 2):
        r = np.minimum(np.maximum(r, zp), _clamp_word(max_value, out_dt))
    if activation == 6:     # GeLU
        with np.errstate(all="ignore"):
            real = mul_q(sub_q(int_f32(r), int_f32(zp)), f32(ofm_scale))
            q = add_q(mul_q(hw_gelu_f32(real), f32(inv_ofm_scale)), int_f32(zp))
        r = requant_tail(q, t)
    return r.astype(out_dt)


def qxint8_conv_q(ifm, wts, bias, out_dt, sh, sw, shift_bias, shift_out, *silu):
    q = qxint8_conv(ifm, wts, bias, out_dt, sh, sw, 0.0, 0, shift_bias, 0, shift_out, 0.0, 0.0, 0,
                    0.0, 0)
    return silu_q(q, *silu, _t(out_dt)).astype(out_dt)


def qxint8_conv_pool2x2(ifm, wts, bias, out_dt, sh, sw, shift_bias, shift_out, ofm_zero_point):
    q = qxint8_conv(ifm, wts, bias, out_dt, sh, sw, 0.0, np.iinfo(out_dt).max, shift_bias, 0,
                    shift_out, 0.0, 0.0, ofm_zero_point, 0.0, 1)
    ho, wo, co = q.shape
    return q.reshape(ho // 2, 2, wo // 2, 2, co).max((1, 3))


def _subpixel(ifm, wts, bias, mid_dt, pw_wts, pw_bias, out_dt, shift_bias, shift_out, pw_shift_bias,
              pw_shift_out, dense):
    def conv(x, w, b, dt, sb, so):
        return srs(_acc(conv_int(x, w, 1, 1), b, sb), so, _t(dt)).astype(dt)

    def part(b, s):
        return None if b is None else b[s]

    h, w = ifm.shape[0] - 1 - dense, ifm.shape[1] - 1 - dense
    if dense:   # four windows of 32 channels each, then all channels to all outputs
        phases = [slice(32 * k, 32 * k + 32) for k in range(4)]
        mid = np.concatenate([conv(ifm[k // 2:k // 2 + h + 1, k % 2:k % 2 + w + 1], wts[..., s],
                                   part(bias, s), mid_dt, shift_bias, shift_out)
                              for k, s in enumerate(phases)], 2)
        p = conv(mid, pw_wts[None, None], pw_bias, out_dt, pw_shift_bias, pw_shift_out)
    else:       # one window, each half of the channels to its half of the outputs
        mid = conv(ifm, wts, bias, mid_dt, shift_bias, shift_out)
        p = np.concatenate([conv(mid[..., 64 * g:64 * g + 64], pw_wts[g][None, None],
                                 part(pw_bias, slice(8 * g, 8 * g + 8)), out_dt, pw_shift_bias,
                                 pw_shift_out) for g in range(2)], 2)
    return p.reshape(h, w, 2, 2, 4).transpose(0, 2, 1, 3, 4).reshape(2 * h, 2 * w, 4)


def qxint8_conv_subpixel_pm(*args):
    return _subpixel(*args, False)


def qxint8_conv_subpixel_dense_pm(*args):
    return _subpixel(*args, True)

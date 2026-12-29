# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for matmul/qdq_conv.h."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from golden_act import SILU_K, f32
from golden_conv import conv_int, dwc_int
from golden_bits import neg_f32
from golden_float_cvt import int_f32
from golden_int_round import Rnd, wrap32
from golden_mac import add_q, fma_q, mac_exact, msc_q
from golden_nlf import hw_exp2_bf20
from golden_quant import (activate_f32, activate_out, dequant, kQdqActClip, kQdqActNone, requant,
                          requant_tail)


def dilate(wts, dh, dw):
    """The zero-inserted weights Kh x Kw x ... of a convolution with dilation dh, dw."""
    wts = np.asarray(wts)
    out = np.zeros(((wts.shape[0] - 1) * dh + 1, (wts.shape[1] - 1) * dw + 1) + wts.shape[2:],
                   wts.dtype)
    out[::dh, ::dw] = wts
    return out


def window_sum(ifm, kh, kw, sh, sw, k_opt=False, split16=False):
    """fp32 channel sums added over the window one tap at a time: row-major, or (k_opt)
    column 0 + the other columns alternating between two accumulators.
    split16: each channel sum is fma(sum(hi), 256, fp32(sum(lo)))."""
    x = np.asarray(ifm, np.int64)
    ch = (fma_q(int_f32((x >> 8).sum(2)), 256.0, int_f32((x & 255).sum(2))) if split16
          else int_f32(x.sum(2)))
    taps = sliding_window_view(ch, (kh, kw))[::sh, ::sw]
    s = [np.zeros(taps.shape[:2], f32) for _ in range(3)]
    for y in range(kh):
        for x in range(kw):
            k = 1 + (x - 1) % 2 if k_opt and x else 0
            s[k] = add_q(s[k], taps[..., y, x])
    return add_q(add_q(s[0], s[1]), s[2])


def conv_qdq_acc(ifm, wts, sh, sw, c0, c1, c2, split16, k_opt=False):
    """The fp32 QDQ accumulator before the activation."""
    ifm = np.asarray(ifm, np.int64)
    if split16:
        lo = wrap32(conv_int(ifm & 255, wts, sh, sw))
        hi = wrap32(conv_int(ifm >> 8, wts, sh, sw))
        v = fma_q(mac_exact(hi, f32(256), int_f32(lo)), c2, c0)
    else:
        v = mac_exact(wrap32(conv_int(ifm, wts, sh, sw)), c2, c0)
    if c1 is not None:
        s = window_sum(ifm, wts.shape[0], wts.shape[1], sh, sw, k_opt, split16)
        v = fma_q(s[..., None], c1, v)
    return v


def _conv_qdq(ifm, wts, out_t, sh, sw, k_opt, c0, c1, c2, split16, act, act0, act1, slope):
    v = conv_qdq_acc(ifm, wts, sh, sw, c0, c1, c2, split16, bool(k_opt))
    return activate_out(v, act, act0, act1, slope, out_t)


def conv_qdq_int8x8(ifm, wts, out_t, sh, sw, k_opt, c0, c1, c2, act=kQdqActNone, act0=0.0, act1=0.0,
                    slope=None):
    return _conv_qdq(ifm, wts, out_t, sh, sw, k_opt, c0, c1, c2, False, act, act0, act1, slope)


def conv_qdq_int16x8(ifm, wts, out_t, sh, sw, k_opt, c0, c1, c2, act=kQdqActNone, act0=0.0,
                     act1=0.0, slope=None):
    return _conv_qdq(ifm, wts, out_t, sh, sw, k_opt, c0, c1, c2, True, act, act0, act1, slope)


def silu_q(q, zp, q_zp, ka, c, kdsp, out_t):
    """The fused dequantize + SiLU + quantize of the integers q (silu_device.h)."""
    u = np.asarray(q, np.int64) - int(zp)
    a = np.abs(u)
    v = mac_exact(a, f32(ka), SILU_K[1])
    e = hw_exp2_bf20(msc_q(v, v, f32(kdsp)))
    return requant(np.maximum(u, 0), f32(c), mac_exact(a, neg_f32(e), f32(q_zp)), out_t, 0,
                   Rnd.kHalfAway)


def qdq_conv_q_a8w8(ifm, wts, out_t, sh, sw, k_opt, c0, c1, c2, *silu):
    v = conv_qdq_acc(ifm, wts, sh, sw, c0, c1, c2, False, bool(k_opt))
    return silu_q(requant_tail(v, out_t), *silu, out_t)


def _conv_qdq_add(ifm, wts, ifm2, out_t, sh, sw, k_opt, c0, c1, c2, add_c0, add_c1, add_c2,
                  act_before_add, act, act0, act1, split16):
    """conv_qdq accumulator, then the residual add."""
    v = conv_qdq_acc(ifm, wts, sh, sw, c0, c1, c2, split16, bool(k_opt))
    if act_before_add:
        v = activate_f32(v, act, act0, act1)
    v = mac_exact(np.asarray(ifm2, np.int64), add_c1, fma_q(v, add_c0, add_c2))
    return activate_out(v, kQdqActNone if act_before_add else act, act0, act1, 0.0, out_t)


def qdq_conv_add_a8w8(ifm, wts, ifm2, out_t, sh, sw, k_opt, c0, c1, c2, add_c0, add_c1, add_c2,
                      act_before_add=0, act=kQdqActNone, act0=0.0, act1=0.0):
    return _conv_qdq_add(ifm, wts, ifm2, out_t, sh, sw, k_opt, c0, c1, c2, add_c0, add_c1, add_c2,
                         act_before_add, act, act0, act1, False)


def qdq_conv_add_a16w8(ifm, wts, ifm2, out_t, sh, sw, k_opt, c0, c1, c2, add_c0, add_c1, add_c2,
                       act_before_add=0, act=kQdqActNone, act0=0.0, act1=0.0):
    return _conv_qdq_add(ifm, wts, ifm2, out_t, sh, sw, k_opt, c0, c1, c2, add_c0, add_c1, add_c2,
                         act_before_add, act, act0, act1, True)


def qdq_conv_q_add_a8w8(ifm, wts, ifm2, out_t, sh, sw, c0, c2, add_c0, add_c1, add_c2,
                        residual_first=0):
    terms = [(requant_tail(conv_qdq_acc(ifm, wts, sh, sw, c0, None, c2, False), out_t), add_c0),
             (np.asarray(ifm2, np.int64), add_c1)]
    (x, cx), (y, cy) = terms[::-1] if residual_first else terms
    return requant(y, cy, dequant(x, cx, add_c2), out_t)


def _dwc_out(v, act, act0, act1, out_t):
    """The output stage of the depthwise kernels: CLIP is an integer clamp behind the conversion."""
    if act != kQdqActClip:
        return activate_out(v, act, act0, act1, 0.0, out_t)
    lo, hi = (requant_tail(f32(a), out_t) for a in (act0, act1))
    return np.minimum(np.maximum(requant_tail(v, out_t), lo), hi)


def qdq_dwc_int8x8(ifm, wts, out_t, sh, sw, zp_w, actv_sum, c0, c2, act=kQdqActNone, act0=0.0,
                   act1=0.0):
    ifm = np.asarray(ifm, np.int64)
    ones = np.ones(np.asarray(wts).shape, np.int64)
    acc = int_f32(wrap32(dwc_int(ifm, wts, sh, sw)))
    if actv_sum:
        acc = mac_exact(-wrap32(zp_w * dwc_int(ifm, ones, sh, sw)), f32(1), acc)
    return _dwc_out(fma_q(acc, c2, c0), act, act0, act1, out_t)


def qdq_dwc_int16x8(ifm, wts, out_t, sh, sw, zp_w, actv_sum, c0, c2, act=kQdqActNone, act0=0.0,
                    act1=0.0):
    ifm = np.asarray(ifm, np.int64)
    ones = np.ones(np.asarray(wts).shape, np.int64)
    lo, hi = ifm & 255, ifm >> 8
    acc = mac_exact(wrap32(dwc_int(hi, wts, sh, sw)), f32(256),
                    int_f32(wrap32(dwc_int(lo, wts, sh, sw))))
    if actv_sum:
        acc = mac_exact(-wrap32(zp_w * dwc_int(hi, ones, sh, sw)), f32(256), acc)
        acc = mac_exact(-wrap32(zp_w * dwc_int(lo, ones, sh, sw)), f32(1), acc)
    return _dwc_out(fma_q(acc, c2, c0), act, act0, act1, out_t)


def depthwise_conv_a8w8_s1(ifm, wts, out_t, zp_w, c0, c2, act=kQdqActNone, act0=0.0, act1=0.0):
    return qdq_dwc_int8x8(ifm, wts, out_t, 1, 1, zp_w, 1, c0, c2, act, act0, act1)


def depthwise_conv_q_a8w8_s1(ifm, wts, out_t, zp_w, c0, c2, q_c1, q_c0, q_min, q_max):
    q = depthwise_conv_a8w8_s1(ifm, wts, out_t, zp_w, c0, c2)
    return activate_out(mac_exact(np.asarray(q, np.int64), f32(q_c1), f32(q_c0)), kQdqActClip,
                        q_min, q_max, 0.0, out_t)


def depthwise_conv_a8w8_s2(ifm, wts, out_t, zp_w, c0, c2, act=kQdqActNone, act0=0.0, act1=0.0):
    return qdq_dwc_int8x8(ifm, wts, out_t, 2, 2, zp_w, 1, c0, c2, act, act0, act1)


def depthwise_conv_a16w8_s1(ifm, wts, out_t, zp_w, actv_sum, c0, c2, act=kQdqActNone, act0=0.0,
                            act1=0.0):
    return qdq_dwc_int16x8(ifm, wts, out_t, 1, 1, zp_w, actv_sum, c0, c2, act, act0, act1)


def depthwise_conv_a16w8_s2(ifm, wts, out_t, zp_w, actv_sum, c0, c2, act=kQdqActNone, act0=0.0,
                            act1=0.0):
    return qdq_dwc_int16x8(ifm, wts, out_t, 2, 2, zp_w, actv_sum, c0, c2, act, act0, act1)

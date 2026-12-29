# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for the bf16 matmul / convolution entry points."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from golden_act import activate_bf16, hw_gelu_f32
from golden_bits import bits_f32, f32_bits
from golden_float_cvt import acc_to_bf16, bf16_to_f32, f32_to_bf16, kFtzIn, scalar_cast
from golden_int_round import Rnd
from golden_mac import add_q, fma_q, mac_exact, mul_q
from golden_minmax import vclamp, vmax, vmin
from golden_mmac import mmac_chain_bf16
from golden_quant import dequant, dq_offset, quant

F32 = np.float32


def _windows(x, kh, kw, sh, sw):
    """The Ho x Wo x C x Kh x Kw windows of an H x W x C image."""
    return sliding_window_view(x, (kh, kw), axis=(0, 1))[::sh, ::sw]


def _conv_acc(ifm, wts, acc, sh, sw, kh_sv):
    """fp32 accumulators (Ho x Wo x Co bits) of a bf16 convolution, ifm H x W x Ci, wts
    Kh x Kw x Ci x Co, started from acc (None: zeros). MMAC order: groups of kh_sv kernel rows
    outermost, then blocks of 32 input channels, the rows and the columns; with ci < 32 the
    columns of a row are packed into the 32 lanes."""
    kh, kw, ci, co = wts.shape
    win = _windows(ifm, kh, kw, sh, sw)
    ho, wo = win.shape[:2]
    win = win.transpose(0, 1, 3, 4, 2).reshape(ho * wo, kh, kw, ci)
    if acc is not None:
        acc = np.broadcast_to(acc, (ho, wo, co)).reshape(ho * wo, co)
    for k0 in range(0, kh, kh_sv):
        rows = range(k0, min(k0 + kh_sv, kh))
        if ci < 32:
            for y in rows:
                acc = mmac_chain_bf16(acc, win[:, y].reshape(ho * wo, kw * ci),
                                      wts[y].reshape(kw * ci, co))
        else:
            for c0 in range(0, ci, 32):
                for y in rows:
                    for x in range(kw):
                        acc = mmac_chain_bf16(acc, win[:, y, x, c0:c0 + 32],
                                              wts[y, x, c0:c0 + 32])
    return acc.reshape(ho, wo, co)


def _bias_f32(bias):
    """fp32 values of a bias (or depthwise weights) given as bf16 bits (uint16) or fp32."""
    bias = np.asarray(bias)
    return bf16_to_f32(bias) if bias.dtype == np.uint16 else bias.astype(F32)


def _bias_bits(bias):
    return None if bias is None else f32_bits(_bias_f32(bias))


def _out(acc, act, alpha=0.0):
    """The activated fp32 accumulators as bf16 bits."""
    v = activate_bf16(acc_to_bf16(acc), act, scalar_cast(F32(alpha), "bf16"))
    return f32_to_bf16(v, Rnd.kHalfAway, kFtzIn)


def gemm_bf16x16(a, b, bias, activation, lrelu_alpha=0.0):
    """a M x K, b K x N bf16 bits, bias bf16 bits / fp32 / None -> bf16 bits (M x N). LeakyReLU
    and GELU run in fp32 on the bf16 output and round it again, ties away."""
    acc = bits_f32(mmac_chain_bf16(_bias_bits(bias), a, b))
    if activation not in (3, 6):
        return _out(acc, activation)
    v = acc_to_bf16(acc)
    if activation == 6:
        r = hw_gelu_f32(v)
    else:
        # half away on the bit pattern of the alpha
        up = (int(f32_bits(F32(lrelu_alpha))) + 0x8000) & 0xFFFF0000
        r = vmax(v, mul_q(v, scalar_cast(bits_f32(np.uint32(up)), "bf16")))
    return f32_to_bf16(r, Rnd.kHalfAway, kFtzIn)


def gemm_bf16x16_buffer(a, b, bias, activation):
    return gemm_bf16x16(a, b, bias, activation)


gemm_bf16x16_ifm_reuse = gemm_bf16x16_buffer


def gemm_bf16x16_transposed(a, b, bias, activation):
    return gemm_bf16x16(a, b, bias, activation).T


def gemm_quant_dequant_bf16x16(a, b, bias, quant_mult, dequant_mult, zero_point, qdq_sign,
                               activation):
    v = bf16_to_f32(gemm_bf16x16(a, b, bias, activation))
    q = quant(v, F32(quant_mult), F32(zero_point), "i16" if qdq_sign else "u16")
    d = dequant(q, F32(dequant_mult), dq_offset(zero_point, F32(dequant_mult)))
    return f32_to_bf16(d, Rnd.kHalfEven, kFtzIn)


gemm_quant_dequant_bf16x16_ifm_reuse = gemm_quant_dequant_bf16x16


def gemm_w4_bf16_stream(a, q, zp, scale, group_size):
    """a: K bf16 bits, q K x N codes, zp (int8) and scale (bf16 bits) K / group_size x N."""
    k, n = np.shape(q)
    x, s = bf16_to_f32(a), bf16_to_f32(scale)
    d = (q.astype(np.int64) - np.repeat(zp, group_size, axis=0)).astype(np.int8).astype(np.int64)
    total = [np.zeros(n, F32), np.zeros(n, F32)]
    for k0 in range(0, k, 64):
        for h in range(2):
            rows = k0 + (np.arange(32) + 32 * h if group_size == 32 else 2 * np.arange(32) + h)
            acc = np.zeros(n, F32)
            for r in rows:
                acc = mac_exact(d[r], x[r], acc)
            total[h] = fma_q(acc, s[rows[0] // group_size], total[h])
    return f32_to_bf16(add_q(*total), Rnd.kHalfEven, kFtzIn)


def conv_bf16x16_buffer(ifm, wts, bias, sh, sw, kh_sv, lrelu_alpha, activation):
    acc = _conv_acc(ifm, wts, _bias_bits(bias), sh, sw, kh_sv)
    return _out(bits_f32(acc), activation, lrelu_alpha)


def conv_bf16x16(ifm, wts, bias, slope, sh, sw, kh_sv, activation, coeff0=0.0, coeff1=0.0):
    if activation not in (8, 9):
        return conv_bf16x16_buffer(ifm, wts, bias, sh, sw, kh_sv, coeff0, activation)
    v = bf16_to_f32(conv_bf16x16_buffer(ifm, wts, bias, sh, sw, kh_sv, 0.0, 0))
    if activation == 8:  # the bounds are bf16, ties away, so the result is exact
        return f32_to_bf16(vclamp(v, *acc_to_bf16(np.array([coeff0, coeff1], F32))))
    delta = add_q(np.asarray(slope, F32), F32(-1))
    return f32_to_bf16(fma_q(vmin(v, F32(0)), delta, v), Rnd.kHalfEven, kFtzIn)


CLAMP_BOUNDS = {1: (0.0, np.finfo(F32).max), 2: (0.0, 6.0)}


def conv_add_bf16x16(ifm, ifm2, wts, bias, sh, sw, kh_sv, activation_type, activation,
                     act_before_add=0, coeff0=0.0, coeff1=0.0):
    """activation_type 0: the residual starts the accumulator; 1: ReLU, then the add; 3 / 8: the
    add and an fp32 LeakyReLU / clamp on the bf16 convolution output, rounded once."""
    res = bf16_to_f32(ifm2)
    if activation_type == 0:
        seed = res if bias is None else add_q(res, _bias_f32(bias))
        return _out(bits_f32(_conv_acc(ifm, wts, f32_bits(seed), sh, sw, kh_sv)), 0)
    inner = activation if activation_type == 1 else 0
    v = bf16_to_f32(conv_bf16x16(ifm, wts, bias, None, sh, sw, kh_sv, inner))

    def leaky(x):
        return vmax(x, fma_q(x, F32(coeff0), F32(0)))
    if act_before_add:
        r = add_q(res, leaky(v))
    else:
        r = add_q(v, res)
        if activation_type == 3:
            r = leaky(r)
        elif activation_type == 8:
            r = vclamp(r, *(F32(c) for c in CLAMP_BOUNDS.get(activation, (coeff0, coeff1))))
    return f32_to_bf16(r, Rnd.kHalfEven, kFtzIn)


def depthwise_conv_bf16x16(ifm, wts, bias, sh, sw, alpha, activation):
    """wts Kh x Kw x C: bf16 bits (uint16) or fp32."""
    kh, kw = wts.shape[:2]
    x, w = _windows(bf16_to_f32(ifm), kh, kw, sh, sw), _bias_f32(wts)
    acc = F32(0) if bias is None else _bias_f32(bias)
    for y in range(kh):
        for z in range(kw):
            acc = fma_q(x[..., y, z], w[y, z], acc)
    return _out(acc, activation, alpha)


depthwise_conv_bf16x16_c32 = depthwise_conv_bf16x16

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for the bfp16 / mx6 / mxfp4 / fp8 matmul and convolution entry points."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import golden_act as ga
from golden_block_fp import bfp16_fields, encode_bfp16, encode_mx6, mx6_fields
from golden_bits import bits_f32, f32_bits, neg_f32
from golden_float_cvt import (acc_to_bf16, bf16_to_f32, f16_to_f32, f32_to_fp8, float_to_int,
                              fp8_to_f32, ftz, kFtzIn, max_finite, scalar_cast, store_float)
from golden_int_round import Rnd
from golden_mac import add_q, fma_q, mac_exact, msc_q, mul16, mul_q
from golden_minmax import max16, min16, vclamp, vmax, vmin
from golden_mmac import (mmac_add_bfp16, mmac_bfp16, mmac_chain_bfp16, mmac_fp8,
                         mmac_mx6)
from golden_mxfp4 import encode_mxfp4, mmac_mxfp4, mxfp4_fields
from golden_nlf import hw_exp2_bf20, tanh_acc
from golden_quant import fp8_out, quant

F32 = np.float32


def _bias_bits(bias, n):
    """fp32 bits of the n bias values, 0 without a bias."""
    return np.zeros(n, np.uint32) if bias is None else f32_bits(bias)


def _activate_block(v, narrow, act, alpha):
    if not narrow:
        return v
    v = acc_to_bf16(v)
    if act <= 3:
        return ga.activate_bf16(v, act, scalar_cast(F32(alpha), "bf16"))
    return _core_act(v, act)


def _activate_mxfp4(v, build, act, alpha, accuracy_mode=1):
    """The activation of the mxfp4 kernels: the runtime code act in the build of type `build`."""
    if build == 0:
        return v
    v, top = acc_to_bf16(v), F32(max_finite("bf16"))
    if build in (1, 2):
        v = vmax(v, F32(0) if act else -top)
        return v if build == 1 else vmin(v, F32(6) if act == 2 else top)
    if build == 3:
        return ga.activate_bf16(v, 3, scalar_cast(F32({0: 1.0, 1: 0.0, 3: alpha}[act]), "bf16"))
    if act == 0:
        return v
    if accuracy_mode:
        return ga.hw_gelu_f32(v)
    return mul_q(v, acc_to_bf16(fma_q(tanh_acc(v, "bf16"), F32(0.5), F32(0.5))))


def _core_act(v, act):
    """Sigmoid (4) / SiLU (5) / GELU (6) / Tanh (7) of bf16 values, stored as bf16 half away."""
    if act == 4:
        t = ga.hw_sigtanh_f32(v, False, ga.SIGTANH_K0, ga.SIGMOID_K1, ga.SIGMOID_K2)
        return acc_to_bf16(t)
    if act == 5:
        return acc_to_bf16(ga.hw_silu_f32(v))
    if act == 6:
        return acc_to_bf16(ga.hw_gelu_f32(v))
    if act == 7:
        return ga.sigtanh_tanh_bf16(v)
    return v


def _gelu_direct(v, sv_k, transpose):
    """The fp32 GELU of the bf16 values v (M x N) in the GELU-only build. The first rows of every
    64 x 64 output tile that has a successor are computed next to the MMACs of that successor, 8
    rows per K block of 64 (4 blocks of a sub-volume with 6 or more, 2 with 4 or 5), as
    max(x * e, x - x * e); e the exponential of the GELU."""
    m, n = v.shape
    out = ga.hw_gelu_f32(v)
    blocks = 0 if transpose or sv_k < 4 * 64 else 2 if sv_k < 6 * 64 else 4
    tile = np.add.outer(np.arange(m) // 64, np.arange(n) // 64 * (m // 64 + 1))
    overlap = (np.arange(m)[:, None] % 64 < 8 * blocks) & (tile != tile[-1, -1])
    ka, kb, kd = ga.GELU_K
    lin = fma_q(neg_f32(np.abs(v)), ka, kb)
    e = ftz(hw_exp2_bf20(msc_q(lin, lin, kd)))
    return np.where(overlap, vmax(mul_q(v, e), msc_q(v, e, v)), out)


def _store(v, ofm, rnd, q=None):
    """fp32 values (rows x cols) -> the output encoding: "bfp16" / "mx6" / "mxfp4" blocks, "u8" the
    uint8 cast sat(rne(fp32(v * q[0] + q[1]))), else bf16 / f16 / fp8 elements."""
    v = np.ascontiguousarray(v, F32).reshape(-1)
    if ofm == "bfp16":
        return encode_bfp16(v, rnd)
    if ofm == "mx6":
        return encode_mx6(v, rnd)
    if ofm == "mxfp4":
        return encode_mxfp4(v, rnd)
    if ofm == "u8":
        return quant(v, F32(q[0]), F32(q[1]), "u8").astype(np.uint8)
    if ofm == "fp8":
        return f32_to_fp8(v, rnd)
    return store_float(v, ofm, rnd, kFtzIn)


def _narrow_f16_fp8(x, r):
    """The f16 -> E4M3 narrowing of f16 activation codes x: the 16-bit f16 product with the
    f16 reciprocal scale (bits r), clamped to +-448 in f16, then E4M3 half away (subnormals
    kept)."""
    rc = np.uint16(r)
    p = min16(max16(np.uint16(0xDF00), mul16(x, rc, "f16"), "f16"), np.uint16(0x5F00), "f16")
    return f32_to_fp8(f16_to_f32(p), Rnd.kHalfAway)


def _block_columns(packed, lead, kb, n, nbytes):
    """Weights as a lead x kb x n grid of blocks (kb blocks along the reduction axis) -> the
    same blocks as lead x n x kb: per output column its blocks in reduction order."""
    g = np.asarray(packed, np.uint8).reshape(lead, kb, n, nbytes)
    return np.ascontiguousarray(g.transpose(0, 2, 1, 3)).reshape(-1)


def _gemm_bfp16_acc(a, b, acc, m, k, n, k0=0, k1=None):
    """acc plus the products of packed A (M x K) and B (K x N) over K in [k0, k1): fp32 bits
    (M x N)."""
    bm, be = bfp16_fields(_block_columns(b, 1, k // 8, n, 9), n)
    return mmac_chain_bfp16(acc, *bfp16_fields(a, m), bm, be, k0, k1)


def gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, quant_multiplier, zero_point, narrow,
               activation, lrelu_alpha, gelu_sv_k=0):
    acc = _bias_bits(bias, n)
    late = (np.arange(n) % 64 < 32) & bool(transpose)
    v = bits_f32(_gemm_bfp16_acc(a, b, np.where(late, 0, acc), m, k, n))
    v = np.where(late, add_q(v, bits_f32(acc)), v)
    if gelu_sv_k:
        v = _gelu_direct(acc_to_bf16(v), gelu_sv_k, transpose)
    else:
        v = _activate_block(v, narrow, activation, lrelu_alpha)
    return _store(v.T if transpose else v, ofm, Rnd.kHalfAway, (quant_multiplier, zero_point))


def gemm_gelu_mul_bfp16(a, b_gate, b_up, bias_gate, bias_up, m, k, n, activation):
    gate, up = (acc_to_bf16(bits_f32(_gemm_bfp16_acc(a, b, _bias_bits(bias, n), m, k, n)))
                for b, bias in ((b_gate, bias_gate), (b_up, bias_up)))
    return _store(mul_q(_core_act(gate, activation), up), "bfp16", Rnd.kHalfAway)


def _gemm_eltwise_bfp16(a, b, bias, ifm2, ifm2_bfp, m2, m, k, n, sv_k, is_mul, ofm, sv_mn=64):
    """sv_mn: the first output tile, where a bfp16 ifm2 enters before the first 64 K."""
    b0 = np.broadcast_to(_bias_bits(bias, n), (m, n))
    if not ifm2_bfp:
        x2 = bf16_to_f32(np.asarray(ifm2, np.uint16).reshape(m2, n))
        if is_mul:
            v = mul_q(acc_to_bf16(bits_f32(_gemm_bfp16_acc(a, b, b0, m, k, n))), x2)
        else:
            seed = x2 if bias is None else add_q(x2, bias)
            v = bits_f32(_gemm_bfp16_acc(a, b, f32_bits(seed), m, k, n))
        return _store(v, ofm, Rnd.kHalfAway)
    x2 = np.broadcast_to(np.asarray(ifm2, np.uint8).reshape(m2, -1), (m, n // 8 * 9))

    def ident(acc):
        return f32_bits(mmac_add_bfp16(x2, bits_f32(acc), n)).reshape(m, n)
    early = np.zeros((m, n), bool)
    early[:sv_mn, :sv_mn] = True
    early |= sv_k == 64
    v_early = _gemm_bfp16_acc(a, b, ident(b0), m, k, n)
    v_late = _gemm_bfp16_acc(a, b, ident(_gemm_bfp16_acc(a, b, b0, m, k, n, 0, 64)), m, k, n, 64)
    return _store(bits_f32(np.where(early, v_early, v_late)), ofm, Rnd.kHalfAway)


def gemm_add_bfp16(a, ifm2, ifm2_type, b, bias, ofm, m, k, n, m2, sv_k):
    return _gemm_eltwise_bfp16(a, b, bias, ifm2, ifm2_type == "bfp16", m2, m, k, n, sv_k, 0, ofm)


def gemm_mul_bfp16(a, ifm2, b, bias, ofm, m, k, n, m2):
    return _gemm_eltwise_bfp16(a, b, bias, ifm2, False, m2, m, k, n, 64, 1, ofm)


def gemm_mx6(a, b, bias, ofm, m, k, n, narrow, activation, lrelu_alpha):
    am, ae, asx = mx6_fields(a, m)
    bm, be, bsx = mx6_fields(_block_columns(b, 1, k // 16, n, 12), n)
    acc = _bias_bits(bias, n)
    for c in range(0, k, 128):
        p, e = slice(c // 2, c // 2 + 64), slice(c // 16, c // 16 + 8)
        acc = mmac_mx6(acc, am[:, None, c:c + 128], asx[:, None, p], ae[:, None, e],
                       bm[None, :, c:c + 128], bsx[None, :, p], be[None, :, e])
    v = _activate_block(bits_f32(acc), narrow, activation, lrelu_alpha)
    return _store(v, ofm, Rnd.kHalfAway)


def _gemm_mxfp4_acc(a, b, bias, m, k, n):
    am, ae, asc = mxfp4_fields(a, m)
    bm, be, bsc = mxfp4_fields(_block_columns(b, 1, k // 32, n, 17), n)
    acc = np.broadcast_to(_bias_bits(bias, n), (m, n))
    for c in range(0, k, 64):
        v, s = slice(c, c + 64), slice(c // 32, c // 32 + 2)
        acc = mmac_mxfp4(acc, am[:, None, v], ae[:, None, v], asc[:, None, s], bm[None, :, v],
                         be[None, :, v], bsc[None, :, s])
    return bits_f32(acc)


def gemm_mxfp4(a, b, bias, ofm, m, k, n, activation_type, activation, lrelu_alpha,
               activation_accuracy_mode=1):
    v = _gemm_mxfp4_acc(a, b, bias, m, k, n)
    v = _activate_mxfp4(v, activation_type, activation, lrelu_alpha, activation_accuracy_mode)
    return _store(v, ofm, Rnd.kHalfAway)


def gemm_add_mxfp4(a, ifm2, b, bias, ofm, m, k, n, acc_quant_mul, residual_coeff, add_constant,
                   has_gemm_output_q=0, gemm_output_type="i8", gemm_zero=0.0, code_coeff=0.0):
    """ifm2 M x N integers; ofm / gemm_output_type "i8" / "i16". Integer codes, flat."""
    acc, x2 = _gemm_mxfp4_acc(a, b, bias, m, k, n), np.asarray(ifm2, np.int64).reshape(m, n)
    mul, rc, off = F32(acc_quant_mul), F32(residual_coeff), F32(add_constant)
    if has_gemm_output_q:
        g = quant(acc, mul, F32(gemm_zero), gemm_output_type)
        v = mac_exact(x2, rc, mac_exact(g, F32(code_coeff), off))
    else:
        v = fma_q(acc, mul, mac_exact(x2, rc, off))
    return float_to_int(v, ofm).astype(np.int8 if ofm == "i8" else np.int16).reshape(-1)


def _quantize_f16_fp8(x, ifm_quant_mult):
    """The gemm's and the depthwise convolution's narrowing of f16 activation codes x: the exact
    fp32 product with f16(ifm_quant_mult), clamped to +-448, E4M3 half to even."""
    with np.errstate(all="ignore"):
        r = scalar_cast(F32(ifm_quant_mult), "f16")
        return fp8_out(f16_to_f32(x), r, Rnd.kHalfEven)


def gemm_fp8(a, a_type, b, c0, c2, ofm, m, k, n, ifm_quant_mult=0.0):
    if a_type == "f16":
        a = _quantize_f16_fp8(np.asarray(a, np.uint16), ifm_quant_mult)
    pad = -k % 64
    a = np.pad(np.asarray(a, np.uint8).reshape(m, k), ((0, 0), (0, pad)))
    b = np.pad(np.asarray(b, np.uint8).reshape(k, n), ((0, pad), (0, 0)))
    acc = np.zeros((m, n), np.uint32)
    for k0 in range(0, k, 64):
        acc = mmac_fp8(acc, a[:, None, k0:k0 + 64], b[k0:k0 + 64].T[None])
    return _store(fma_q(bits_f32(acc), c2, c0), ofm, Rnd.kHalfAway)


def _fold_tiles(w, sw, co_sv, ktile, fill):
    """Logical weights (kh_sv x kw x ci_sv x co_sv) -> folded weights
    [nb, kh_sv, ng, 64 lanes, ktile K], the padding entries set to `fill`."""
    kh_sv, kw, ci_sv, _ = w.shape
    fwo, per = max(64 // co_sv, 1), max(ktile // ci_sv, 1)
    fkw = -(-(kw + (fwo - 1) * sw) // per) * per
    wo = np.full((kh_sv, fkw, ci_sv, 64), fill, w.dtype)
    for c in range(fwo):
        wo[:, c * sw:c * sw + kw, :, co_sv * c:co_sv * (c + 1)] = w
    if ci_sv >= ktile:
        return wo.reshape(kh_sv, fkw, ci_sv // ktile, ktile, 64).transpose(2, 0, 1, 4, 3)
    return wo.reshape(1, kh_sv, fkw // per, ktile, 64).transpose(0, 1, 2, 4, 3)


def _conv_acc(xf, zf, fills, mmac, acc, sh, sw, kh_sv, ci_sv, co_sv, ktile):
    """The folded MMAC chain. xf / zf: the fields of the ifm (each H x W x Ci) and of the
    weights (each Kh x Kw x Ci x Co) per value, fills: the weight fields of a padding entry;
    mmac(acc, x, z) runs one MMAC per (pixel, lane) on fields x (P x ktile) and z
    (64 x ktile). acc: fp32 bits that broadcast to Ho x Wo x Co."""
    (h, w, ci), (kh, kw, _, co) = xf[0].shape, zf[0].shape
    ho, wo = (h - kh) // sh + 1, (w - kw) // sw + 1
    fwo, per = max(64 // co_sv, 1), max(ktile // ci_sv, 1)
    nw = -(-wo // fwo)
    xf = [np.pad(f, ((0, 0), (0, 2 * ktile + 64), (0, 0))) for f in xf]
    out = np.zeros((ho, nw * fwo, co), np.uint32)
    out[:, :wo] = acc
    for kh0 in range(0, kh, kh_sv):
        for c0 in range(0, ci, ci_sv):
            for o0 in range(0, co, co_sv):
                tiles = [_fold_tiles(f[kh0:kh0 + kh_sv, :, c0:c0 + ci_sv, o0:o0 + co_sv], sw, co_sv,
                                     ktile, v) for f, v in zip(zf, fills)]
                nb, _, ng = tiles[0].shape[:3]
                cols = np.zeros((ho * nw, 64), np.uint32)
                cols[:, :fwo * co_sv] = out[:, :, o0:o0 + co_sv].reshape(ho * nw, fwo * co_sv)
                for cb in range(nb):
                    ch = slice(c0 + cb * ktile, c0 + min((cb + 1) * ktile, ci_sv))
                    for ky in range(kh_sv):
                        y = np.arange(ho)[:, None, None] * sh + kh0 + ky
                        for gg in range(ng):
                            x = np.arange(nw)[None, :, None] * fwo * sw + gg * per + np.arange(per)
                            cols = mmac(cols, [f[y, x, ch].reshape(-1, ktile) for f in xf],
                                        [t[cb, ky, gg] for t in tiles])
                out[:, :, o0:o0 + co_sv] = cols[:, :fwo * co_sv].reshape(ho, nw * fwo, co_sv)
    return out[:, :wo]


# Block formats: values and bytes per block, values per MMAC, the fields, the values each field
# covers, a padding block's fields and one MMAC on the fields of x and z.
FMT = {"bfp16": (8, 9, 64, bfp16_fields, (1, 8), (0, 1),
                 lambda acc, x, z: mmac_bfp16(acc, *x, *z)),
       "mx6": (16, 12, 128, mx6_fields, (1, 16, 2), (0, 1, 0),  # (mantissas, exponents, shifts)
               lambda acc, x, z: mmac_mx6(acc, x[0], x[2], x[1], z[0], z[2], z[1])),
       "mxfp4": (32, 17, 64, mxfp4_fields, (1, 1, 32), (0, 0, 0),
                 lambda acc, x, z: mmac_mxfp4(acc, *x, *z))}


def _conv_block(fmt, ifm, wts, bias, ifm2, h2, w2, c2, h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv,
                activate, ofm):
    """Convolution on packed ifm (H x W x Ci) and weights (Kh x Kw x Ci x Co) of the format fmt."""
    blk, nbytes, ktile, fields, sub, fills, run = FMT[fmt]

    def expand(packed, rows):
        return [np.repeat(f, s, axis=1) for f, s in zip(fields(packed, rows), sub)]

    def mmac(cols, x, z):
        x, z = ([f[..., ::s] for f, s in zip(v, sub)] for v in (x, z))
        return run(cols, [f[:, None] for f in x], [f[None] for f in z])

    xf = [f.reshape(h, w, ci) for f in expand(ifm, h * w)]
    wts = _block_columns(wts, kh * kw, ci // blk, co, nbytes)
    zf = [f.reshape(kh, kw, co, ci).swapaxes(2, 3) for f in expand(wts, kh * kw * co)]
    acc = _bias_bits(bias, co)
    if ifm2 is not None:
        r = bf16_to_f32(np.asarray(ifm2, np.uint16).reshape(h2, w2, c2))
        acc = f32_bits(r if bias is None else add_q(r, bias))
    v = bits_f32(_conv_acc(xf, zf, fills, mmac, acc, sh, sw, kh_sv, ci_sv, 64, ktile))
    return _store(activate(v), ofm, Rnd.kHalfAway if ifm2 is None else Rnd.kHalfEven)


def conv_bfp16(ifm, wts, bias, ofm, h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv, narrow,
               activation, lrelu_alpha):
    return _conv_block("bfp16", ifm, wts, bias, None, 1, 1, 1, h, w, ci, kh, kw, co, sh, sw, kh_sv,
                       ci_sv, lambda v: _activate_block(v, narrow, activation, lrelu_alpha), ofm)


def conv_mx6(ifm, wts, bias, ofm, h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv, narrow, activation,
             lrelu_alpha):
    return _conv_block("mx6", ifm, wts, bias, None, 1, 1, 1, h, w, ci, kh, kw, co, sh, sw, kh_sv,
                       ci_sv, lambda v: _activate_block(v, narrow, activation, lrelu_alpha), ofm)


def conv_mxfp4(ifm, wts, bias, ofm, h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv, activation_type,
               activation, lrelu_alpha):
    return _conv_block("mxfp4", ifm, wts, bias, None, 1, 1, 1, h, w, ci, kh, kw, co, sh, sw, kh_sv,
                       ci_sv,
                       lambda v: _activate_mxfp4(v, activation_type, activation, lrelu_alpha), ofm)


def conv_add_bfp16(ifm, ifm2, wts, bias, ofm, h, w, ci, kh, kw, co, h2, w2, c2, sh, sw, kh_sv,
                   ci_sv):
    return _conv_block("bfp16", ifm, wts, bias, ifm2, h2, w2, c2, h, w, ci, kh, kw, co, sh, sw,
                       kh_sv, ci_sv, lambda v: v, ofm)


def _conv_fp8(ifm, wts, c0, c2, ifm2, ifm2_t, h2, w2, c2d, coeff, h, w, ci, kh, kw, co, sh, sw,
              kh_sv, ci_sv, co_sv, act, a0, a1, relu6_max, slope, ofm):
    """fp8 convolution: ifm H x W x Ci, weights Kh x Kw x Ci x Co e4m3 bytes; a0 / a1 the
    activation coefficients 0 / 1."""
    def mmac(cols, x, z):
        return mmac_fp8(cols, x[0][:, None], z[0][None])

    x = np.asarray(ifm, np.uint8).reshape(h, w, ci)
    z = np.asarray(wts, np.uint8).reshape(kh, kw, ci, co)
    acc = bits_f32(_conv_acc([x], [z], (0,), mmac, np.uint32(0), sh, sw, kh_sv, ci_sv, co_sv, 64))
    if ifm2 is not None:
        dec = {"fp8": fp8_to_f32, "bf16": bf16_to_f32, "f16": f16_to_f32}[ifm2_t]
        r = dec(np.asarray(ifm2).reshape(h2, w2, c2d))
        v = fma_q(acc, c2, fma_q(r, F32(coeff), c0))
    else:
        v = fma_q(acc, c2, c0)
        if act == 1:
            v = vmax(v, F32(0))
        elif act == 2:
            v = vclamp(v, F32(0), F32(relu6_max))
        elif act == 3:
            v = fma_q(vmin(v, F32(0)), F32(a0), vmax(v, F32(0)))
        elif act == 8:
            v = vclamp(v, F32(a0), F32(a1))
        elif act == 9:
            with np.errstate(all="ignore"):
                v = np.where(v < 0, mul_q(v, slope), v)
    return _store(v, ofm, Rnd.kHalfAway)


def conv_fp8(ifm, ifm_type, wts, c0, c2, slope, ofm, h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv,
             co_sv, ifm_scale_recip_f16, activation, activation_coeff0, activation_coeff1,
             relu6_max):
    if ifm_type == "f16":
        ifm = _narrow_f16_fp8(np.asarray(ifm, np.uint16), ifm_scale_recip_f16)
    return _conv_fp8(ifm, wts, c0, c2, None, None, 1, 1, 1, 0.0, h, w, ci, kh, kw, co, sh, sw,
                     kh_sv, ci_sv, co_sv, activation, activation_coeff0, activation_coeff1,
                     relu6_max, slope, ofm)


def conv_add_fp8(ifm, ifm2, ifm2_type, wts, c0, c2, ofm, h, w, ci, kh, kw, co, h2, w2, c2_dim, sh,
                 sw, kh_sv, ci_sv, co_sv, ifm2_coeff):
    return _conv_fp8(ifm, wts, c0, c2, ifm2, ifm2_type, h2, w2, c2_dim, ifm2_coeff, h, w, ci, kh,
                     kw, co, sh, sw, kh_sv, ci_sv, co_sv, 0, 0.0, 0.0, 0.0, None, ofm)


def depthwise_conv_fp8(ifm, ifm_type, wts, c0, c2, ofm, h, w, c, kh, kw, sh, sw,
                       ifm_scale_recip_f16, activation, alpha, relu6_max):
    if ifm_type == "f16":
        r = f16_to_f32(np.uint16(ifm_scale_recip_f16))
        ifm = _quantize_f16_fp8(np.asarray(ifm, np.uint16), r)
    x = fp8_to_f32(np.asarray(ifm, np.uint8)).reshape(h, w, c)
    x = sliding_window_view(x, (kh, kw), axis=(0, 1))[::sh, ::sw]
    wt = fp8_to_f32(np.asarray(wts, np.uint8)).reshape(kh, kw, c)
    acc = F32(0)
    for y in range(kh):
        for xx in range(kw):
            acc = add_q(acc, mul_q(x[..., y, xx], wt[y, xx]))
    v = fma_q(acc, c2, c0)
    if activation == 1:
        v = vmax(v, F32(0))
    elif activation == 2:
        v = vclamp(v, F32(0), F32(relu6_max))
    elif activation == 3:
        v = vmax(v, mul_q(v, F32(alpha)))
    return _store(v, ofm, Rnd.kHalfAway)

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for matmul/conv_instancenorm.h (conv + instance norm)."""

import golden_qdq_conv as gm
from golden_groupnorm import block_stats, coeffs, dq, dq_amad, in_qdq_tail, split_grid


def conv_stats(X, sv_h, sv_w, h_loop, w_loop, split_mode):
    """Block sums of X (ho, wo, C) -> (S, S2)."""
    ho, wo, C = X.shape
    nbw = wo // sv_w
    blocks = X.reshape(ho // sv_h, sv_h, nbw, sv_w, C).swapaxes(1, 2).reshape(-1, sv_h * sv_w, C)
    # block steps from column to column and from row to row
    dc, dk = (0, ho // 4 // sv_h * nbw) if split_mode == 1 else (wo // 3 // sv_w, wo // 12 // sv_w)
    return block_stats(blocks, *split_grid(split_mode), lambda c, k: [
        c * dc + k * dk + ih * nbw + iw for ih in range(h_loop) for iw in range(w_loop)])


def _conv_in(ifm, wts, out_t, sh, sw, split_mode, sv_h, sv_w, h_loop, w_loop, pad, c0, c2, dq_zp,
             dq_sc, q_zp, q_sc, slope, alpha, beta, amad_ops=None, dq2=None):
    """Output codes (ho * wo, co); alpha / beta (and the add constant) as float values,
    the norm computes in float16 with the leaky ReLU."""
    ct = "f16"
    mid = gm.conv_qdq_int16x8(ifm, wts, out_t, sh, sw, 0, c0, None, c2)
    X = dq(mid, dq_sc, dq_zp, ct)
    N = (12 if split_mode == 0 else 4) * sv_h * sv_w * h_loop * w_loop - pad
    A, B = coeffs(*conv_stats(X, sv_h, sv_w, h_loop, w_loop, split_mode), N, alpha, beta,
                  dq_amad(amad_ops, dq2, ct))
    return in_qdq_tail(X.reshape(-1, X.shape[2]), A, B, ct, out_t, 3, slope, q_sc, q_zp)


def qdq_ConvInFusion_A16(ifm, wts, alpha, beta, out_t, sh, sw, split_mode, sv_h, sv_w, h_loop,
                         w_loop, pad, c0, c2, dq_zp, dq_sc, q_zp, q_sc, slope):
    """Output codes (ho * wo, co); alpha / beta float values."""
    return _conv_in(ifm, wts, out_t, sh, sw, split_mode, sv_h, sv_w, h_loop, w_loop, pad, c0, c2,
                    dq_zp, dq_sc, q_zp, q_sc, slope, alpha, beta)


def qdq_ConvInstanceNormAddMulAdd(ifm, wts, alpha, beta, add1_act, add2, add1_const, out_t, sh,
                                  sw, split_mode, sv_h, sv_w, h_loop, w_loop, pad, c0, c2, dq_zp,
                                  dq_sc, q_zp, q_sc, dq_ifm2_zp, dq_ifm2_sc, slope):
    """Output codes (ho * wo, co); alpha / beta / add1_const float values."""
    return _conv_in(ifm, wts, out_t, sh, sw, split_mode, sv_h, sv_w, h_loop, w_loop, pad, c0, c2,
                    dq_zp, dq_sc, q_zp, q_sc, slope, alpha, beta, (add1_act, add1_const, add2),
                    (dq_ifm2_sc, dq_ifm2_zp))

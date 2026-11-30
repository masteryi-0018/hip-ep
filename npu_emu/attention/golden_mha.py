# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for npu_mha_bf16_3strms."""

import numpy as np

from golden_bits import bits_f32, neg_f32, neg_inf
from golden_float_cvt import bf16_to_f32, f32_to_bf16, kFtzIn, scalar_cast
from golden_int_round import Rnd
from golden_mac import add_q, fma_q, mul16, mul_q
from golden_minmax import max16
from golden_mmac import mmac_chain_bf16
from golden_nlf import exp2_bf16, hw_inv_f32, kLog2eF16

FLOOR = Rnd.kFloor  # the bf16 results of the vector unit round toward -inf


def _mha_head(q, k, v, sv_n, scale_bits, causal, mask_M_start):
    """One (batch, head): q (M, D), k (N, D), v (N, D) bf16 bits -> (M, D)."""
    M, D = q.shape
    N = k.shape[0]
    assert M % 64 == 0 and D % 64 == 0 and sv_n % 64 == 0 and N % sv_n == 0
    scale = scalar_cast(mul_q(bits_f32(np.uint32(scale_bits)), kLog2eF16), "bf16")
    # causal: row and column ids compared as uint16
    r_id = ((mask_M_start + np.arange(M)) & 0xFFFF)[:, None]
    # 1-D mask: the columns from inf_idx of block mix_col and all later blocks
    inf_idx, mix_col = (mask_M_start & 0xFFFF) % sv_n, mask_M_start // sv_n
    cols = np.arange(sv_n)
    ones = np.full((sv_n, 1), 0x3F80, np.uint16)
    o = np.zeros((M, D), np.uint16)
    mx = np.full(M, 0xFF80, np.uint16)
    l = np.zeros(M, np.uint16)
    for ci in range(N // sv_n):
        block = slice(ci * sv_n, (ci + 1) * sv_n)
        s = f32_to_bf16(bits_f32(mmac_chain_bf16(None, q, k[block].T)), FLOOR, kFtzIn)
        if causal:
            masked = r_id < ((ci * sv_n + cols) & 0xFFFF)
        else:
            masked = (ci > mix_col) | ((ci == mix_col) & (cols >= inf_idx))
        mask = np.where(masked, neg_inf(), np.float32(0.0))
        ms = f32_to_bf16(fma_q(bf16_to_f32(s), scale, mask), FLOOR, kFtzIn)
        mx_new = mx
        for j in range(sv_n):
            mx_new = max16(mx_new, ms[:, j], "bf16")
        neg_mx = neg_f32(bf16_to_f32(mx_new))
        p = f32_to_bf16(exp2_bf16(add_q(bf16_to_f32(ms), neg_mx[:, None])))
        rowsum = f32_to_bf16(bits_f32(mmac_chain_bf16(None, p, ones)[:, 0]), FLOOR, kFtzIn)
        mx_diff = f32_to_bf16(add_q(bf16_to_f32(mx), neg_mx), FLOOR, kFtzIn)
        mx_exp = f32_to_bf16(exp2_bf16(bf16_to_f32(mx_diff)))
        mx = mx_new
        lf = fma_q(bf16_to_f32(mx_exp), bf16_to_f32(l), bf16_to_f32(rowsum))
        l = f32_to_bf16(lf, FLOOR, kFtzIn)
        acc = mul16(o, mx_exp[:, None], "bf16").astype(np.uint32) << 16
        o = f32_to_bf16(bits_f32(mmac_chain_bf16(acc, p, v[block])), FLOOR, kFtzIn)
    l_inv = f32_to_bf16(hw_inv_f32(bf16_to_f32(l)), FLOOR, kFtzIn)
    return mul16(o, l_inv[:, None], "bf16")


def mha_bf16_3strms(q, k, v, sv_n, scale_bits, causal, mask_M_start):
    """q (B, H, M, D), k / v (B, Hkv, N, D) bf16 bits -> (B, M, H, D); GQA by head groups."""
    B, H, M, D = q.shape
    Hkv = k.shape[1]
    group = max(H // Hkv, 1)
    out = np.zeros((B, M, H, D), np.uint16)
    for b in range(B):
        for h in range(H):
            out[b, :, h] = _mha_head(q[b, h], k[b, h // group], v[b, h // group], sv_n,
                                     scale_bits, causal, mask_M_start)
    return out

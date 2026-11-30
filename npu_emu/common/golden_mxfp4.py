# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy mirror of mxfp4.h: the 17-byte blocks of 32 E2M1 values and their MMAC."""

import numpy as np

from golden_int_round import Rnd, shift_round, shift_round_mag
from golden_mmac import apply_flags, merge_halves

F32, I64 = np.float32, np.int64
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])  # the magnitude codes


def pack_mxfp4(codes, scale):
    """Nibbles (blocks x 32) and scale bytes -> packed blocks, flat."""
    c, s = np.asarray(codes, np.uint8).reshape(-1, 32), np.asarray(scale, np.uint8).reshape(-1, 1)
    return np.concatenate([s, c[:, 0::2] | c[:, 1::2] << 4], axis=1).reshape(-1)


def unpack_mxfp4(packed):
    """Packed blocks -> nibbles (blocks x 32), scale bytes."""
    p = np.asarray(packed, np.uint8).reshape(-1, 17)
    return np.stack([p[:, 1:] & 15, p[:, 1:] >> 4], axis=2).reshape(-1, 32), p[:, 0]


def encode_mxfp4(x, rnd):
    """fp32 values (a multiple of 32) -> packed blocks, flat (see mxfp4.h)."""
    b = np.asarray(x, F32).view(np.uint32).astype(I64).reshape(-1, 32)
    a, neg = b & 0x7FFFFFFF, b >> 31
    e = a >> 23
    nan = (a > 0x7F800000).any(axis=1)
    top = np.where(e == 0, 0, np.minimum((a + 0x200000) >> 23, 254)).max(axis=1)
    s = np.where(nan, 253, np.maximum(top - 2, 0))
    d = e - s[:, None]
    step = np.maximum(d - 1, -1)  # log2 of the grid step
    sig = ((a & 0x7FFFFF) | 0x800000).astype(np.uint64)
    q = shift_round_mag(sig, np.where(e == 0, 24, 23 - d + step), rnd, neg == 1).astype(I64)
    code = np.minimum(q + 2 * (step + 1), 7)
    code = np.where(e == 0, 0, np.where(e == 255, 7, code)) | neg << 3
    return pack_mxfp4(code, np.where(nan, 255, s))


def decode_mxfp4(packed):
    """Values of packed blocks: +0 for a zero and below 2^-126, 0x7f800001 for a NaN block."""
    c, s = unpack_mxfp4(packed)
    m = E2M1[c & 7] * np.exp2(s.astype(np.float64) - 127)[:, None]
    with np.errstate(over="ignore"):
        v = np.where(m < 2.0**-126, 0.0, np.where(c & 8, -m, m)).astype(F32)
    v[s == 255] = np.array([0x7F800001], np.uint32).view(F32)
    return v.reshape(-1)


def mxfp4_fields(packed, rows):
    """Packed blocks -> E4M3 significands and exponents (each rows x L), scales (rows x L/32)."""
    c, s = unpack_mxfp4(packed)
    a = (c & 7).astype(I64)
    m = np.where(a < 2, 8 * a, 8 + 4 * (a & 1))
    e = np.where(a > 0, 6 + a // 2, 0)
    return tuple(f.reshape(rows, -1) for f in (np.where(c & 8, -m, m), e, s.astype(I64)))


def mmac_mxfp4(acc_bits, xm, xe, xs, zm, ze, zs):
    """One MMAC per element (broadcasting): significands and exponents (..., 64), scales (..., 2).
    Each block is a half of the fp8 MMAC whose exponent also carries both scales."""
    pe = np.where((xe == 0) | (ze == 0), 0, xe + ze)
    halves = []
    for h in range(2):
        k = slice(32 * h, 32 * h + 32)
        top = pe[..., k].max(axis=-1)
        r = shift_round((xm[..., k] * zm[..., k]) << 17, top[..., None] - pe[..., k], Rnd.kHalfEven)
        halves.append((r.sum(-1), top - 14 + xs[..., h] + zs[..., h] - 254))
    nan = (xs == 255).any(-1) | (zs == 255).any(-1)
    return apply_flags(merge_halves(acc_bits, halves), acc_bits, nan)

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for movement.h."""

import numpy as np

from golden_block_fp import bfp16_fields, encode_bfp16
from golden_mmac import decode_bfp16_bf16, mmac_bfp16
from golden_float_cvt import bf16_to_f32
from golden_int_round import Rnd


def _gather_elements(data, idx, axis, out_init):
    x = np.asarray(idx).astype(np.int64).astype(np.uint32).astype(np.int64)  # sign-extended
    ok = x < data.shape[axis]
    got = np.take_along_axis(data, np.where(ok, x, 0), axis=axis)
    return np.where(ok, got, out_init)


# ---- one model per entry (2-D [rows][c] row tensors, HWC images)

def generic_concat_16b_multi(ins):
    return np.concatenate(ins, axis=1)


generic_concat_multi_c_fusion = generic_concat_16b_multi


def generic_concat(in1, in2, s1, n1, s2, n2):
    return generic_concat_16b_multi([in1[:, s1:s1 + n1], in2[:, s2:s2 + n2]])


def generic_concat_16b_inner(in1, in2):
    return generic_concat_16b_multi([in1, in2])


def generic_concat_16b_c6463(in1, in2):
    return generic_concat_16b_multi([in1[:, :63], in2[:, :1]])


def generic_slice_innermost(x, start, end, stride=1):
    return x[:, start:end:stride]


def generic_slice_16b_inner_range(x, start, end):
    return x[:, start:end]


def generic_slice_16b_inner(x, split):
    return x[:, :split], x[:, split:]


def generic_slice_16b_c6463(x):
    return x[:, :63], x[:, 63:64]


def generic_mem_copy(x):
    return np.array(x, copy=True)


generic_reshape_innermost = generic_pad_innermost = generic_unpad_innermost = generic_mem_copy


def generic_expand_innermost(x, cout):
    return np.tile(x, (1, cout // x.shape[1]))


def generic_inplace_pad3d(x, pads, mode, pad_value):
    """x [H][W][C] as unsigned ints of the element width; pad_value's low bits are the element."""
    pw = ((pads[0], pads[1]), (pads[2], pads[3]), (pads[4], pads[5]))
    if mode == 0:
        fill = x.dtype.type(int(pad_value) & ((1 << (8 * x.dtype.itemsize)) - 1))
        return np.pad(x, pw, mode="constant", constant_values=fill)
    return np.pad(x, pw, mode="reflect" if mode == 1 else "edge")


def generic_inplace_pad2d_c64(x, hs, he, ws, we, pad_value):
    return generic_inplace_pad3d(x, (hs, he, ws, we, 0, 0), 0, pad_value)


def generic_transpose_unaligned(x, perm):
    return np.transpose(x, perm)


generic_transpose4d_aligned = transpose3d_mmac = generic_transpose_unaligned


def generic_transpose4d_0132_RCR32(x):
    return np.swapaxes(x, -1, -2)


def generic_transpose_k8n8(x):
    return x.T


transpose_mmac_a8_n64k64 = transpose_mmac_a16_n32k64 = generic_transpose_k8n8


def generic_transpose_bfp16(x, M, N):
    """x [B][M][N/8 * 9] bfp16 blocks -> [B][N][M/8 * 9]: every staged row of 64 values times
    the one-hot 1.0 (block exponent 127), re-encoded along M."""
    m, e = bfp16_fields(x, x.shape[0] * M)
    paired = N % 64 != 0
    if paired:  # rows r and r + 64 of each 128 rows, 32 columns of either
        def stage(a, w):  # [rows][w per 32 columns] -> [128-row tile][64][tiles along N][2 * w]
            a = a.reshape(-1, 2, 64, a.shape[1] // w, w)
            return np.concatenate([a[:, 0], a[:, 1]], axis=-1)
    else:
        def stage(a, w):
            return a.reshape(-1, 64, a.shape[1] // (2 * w), 2 * w)
    m, e = stage(m, 32), stage(e, 4)
    hot_m = 64 * np.eye(64, dtype=np.int64)
    hot_e = 127 * np.eye(8, dtype=np.int64).repeat(8, axis=0)
    v = mmac_bfp16(np.uint32(0), m[..., None, :], e[..., None, :], hot_m, hot_e).view(np.float32)
    if paired:  # the lanes from 32 on are the rows r + 64
        v = np.concatenate([v[..., :32], v[..., 32:]], axis=1)
    v = v.reshape(-1, M, N).swapaxes(1, 2)
    v = np.ascontiguousarray(v).reshape(-1)
    return encode_bfp16(v, Rnd.kHalfEven).reshape(-1, N, M // 8 * 9)


def transpose_planar3_c8(x, pad):
    """x [batch][3][P] u8 -> [batch][P][8]."""
    B, _, P = x.shape
    out = np.full((B, P, 8), pad, np.uint8)
    out[:, :, :3] = x.transpose(0, 2, 1)
    return out


def generic_depth_to_space(x, b, mode):
    N, C, H, W = x.shape
    Cp = C // (b * b)
    if mode == 0:
        t = x.reshape(N, b, b, Cp, H, W).transpose(0, 3, 4, 1, 5, 2)
    else:
        t = x.reshape(N, Cp, b, b, H, W).transpose(0, 1, 4, 2, 5, 3)
    return t.reshape(N, Cp, H * b, W * b)


def generic_depth_to_space_wc64(x, b, mode):
    return generic_depth_to_space(x.transpose(0, 3, 1, 2), b, mode).transpose(0, 2, 3, 1)


def generic_space_to_depth(x, b):
    H, W, C = x.shape
    return (x.reshape(H // b, b, W // b, b, C).transpose(0, 2, 4, 1, 3)
            .reshape(H // b, W // b, C * b * b))


generic_space_to_depth_c4bs4 = generic_space_to_depth


def generic_gather_3din_1dindices(data, idx, axis, out_init):
    """A negative index counts from the end of the axis; out-of-range indices keep out_init."""
    x = np.asarray(idx).astype(np.int64)
    x = np.where(x < 0, x + data.shape[axis], x)
    ok = (x >= 0) & (x < data.shape[axis])
    got = np.take(data, np.where(ok, x, 0), axis=axis)
    shape = [1] * data.ndim
    shape[axis] = len(x)
    return np.where(ok.reshape(shape), got, out_init)


def generic_gather_element_2din_2dindices_axis0(data, idx, out_init):
    return _gather_elements(data, idx, 0, out_init)


def generic_gather_element_2din_2dindices_innermost(data, idx, out_init):
    return _gather_elements(data, idx, 1, out_init)


def resize_nearest_bf16(x, idx_h, idx_w, out_init=0):
    """x [Hi][Wi][C]; source indices at or past the input keep out_init."""
    ih, iw = np.asarray(idx_h, np.int64), np.asarray(idx_w, np.int64)
    ok = (ih < x.shape[0])[:, None] & (iw < x.shape[1])[None, :]
    got = x[np.minimum(ih, x.shape[0] - 1)][:, np.minimum(iw, x.shape[1] - 1)]
    return np.where(ok[..., None], got, out_init)


resize_nearest_bfp16 = resize_nearest_bf16  # x [Hi][Wi][C/8 * 9] bfp16 blocks


def elementwise_not(x):
    return (np.asarray(x) == 0).astype(np.uint8)


def onnx_nearest_index(out_len, in_len, coord_mode, nearest_mode):
    """Source index table of ONNX Resize nearest, in fp32 as the NPU's table generator (each step
    rounds; align_corners divides in double)."""
    f32 = np.float32
    out = np.arange(out_len)
    if coord_mode == "align_corners":
        x = (out * (in_len - 1) / max(out_len - 1, 1)).astype(f32)
    else:
        go = f32(0.5 if coord_mode in ("half_pixel", "pytorch_half_pixel") else 0)
        x = (out.astype(f32) + go) / (f32(out_len) / f32(in_len)) - go
    x = np.minimum(np.maximum(x, f32(0)), f32(in_len - 1)).astype(np.float64)
    r = {"ceil": np.ceil, "floor": np.floor, "round_prefer_ceil": lambda v: np.floor(v + 0.5),
         "round_prefer_floor": lambda v: np.ceil(v - 0.5)}[nearest_mode](x)
    return r.astype(np.uint16)


def concat_unaligned_bfp16(in1, in2, rows, n1, n2):
    """Leading blocks of in1 copied as is, the rest re-encoded from bf16 values; rows are
    decoded per 64-value group."""
    b1, b2, bo = -(-n1 // 8), -(-n2 // 8), -(-(n1 + n2) // 8)
    in1 = np.asarray(in1, np.uint8).reshape(rows, b1 * 9)
    in2 = np.asarray(in2, np.uint8).reshape(rows, b2 * 9)
    loads = (n1 - 1) // 128
    R = n1 - 128 * loads
    raw = (128 * loads + (64 if R >= 64 else 0)) // 8
    out = np.empty((rows, bo * 9), np.uint8)
    for r in range(rows):
        v1 = bf16_to_f32(decode_bfp16_bf16(in1[r]))[:n1]
        v2 = bf16_to_f32(decode_bfp16_bf16(in2[r]))[:n2]
        v = np.zeros(bo * 8, np.float32)
        v[:n1 + n2] = np.concatenate([v1, v2])
        enc = encode_bfp16(v, Rnd.kHalfEven)
        enc[:raw * 9] = in1[r, :raw * 9]
        out[r] = enc
    return out.reshape(-1)

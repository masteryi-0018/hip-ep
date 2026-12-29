# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""movement.h entry points against the numpy reference, bit for bit."""

import numpy as np
import pytest

import golden_movement as gm
from edge import block_lines, blocks, edge, mixed
from golden_block_fp import decode_bfp16, encode_bfp16
from golden_int_round import Rnd
from movement_testing import call2, fill_of, mv
from npu import FILL, DevList, Host, I64, Out, raw_rc
from npu import (NPU_BF16, NPU_BFP16, NPU_F16, NPU_F32, NPU_FP8, NPU_I8, NPU_I16, NPU_I32,
                 NPU_I64, NPU_U8, NPU_U16, NPU_U32)
from testing import same

RNG = np.random.default_rng(7)
# npu_dtype -> unsigned storage of the same width (movement only copies bits)
WIDTH = {NPU_I8: np.uint8, NPU_U8: np.uint8, NPU_FP8: np.uint8, NPU_I16: np.uint16,
         NPU_U16: np.uint16, NPU_F16: np.uint16, NPU_BF16: np.uint16, NPU_I32: np.uint32,
         NPU_U32: np.uint32, NPU_F32: np.uint32}
NAME = {NPU_I8: "i8", NPU_U8: "u8", NPU_FP8: "fp8", NPU_I16: "i16", NPU_U16: "u16", NPU_F16: "f16",
        NPU_BF16: "bf16", NPU_I32: "i32", NPU_U32: "u32", NPU_F32: "f32"}
TYPES = [NPU_I8, NPU_FP8, NPU_BF16, NPU_U16]


def rand(shape, t, k=0):
    """Operand k: random values with the edge values of the type among them, as bits."""
    return mixed(NAME[t], shape, 0.2, k).view(WIDTH[t])


@pytest.mark.parametrize("t", TYPES)
@pytest.mark.parametrize("c1,s1,n1,c2,s2,n2", [(24, 0, 23, 48, 2, 40), (64, 0, 63, 4, 0, 1),
                                                (256, 1, 255, 748, 2, 745), (5, 5, 0, 3, 0, 3)])
def test_generic_concat(t, c1, s1, n1, c2, s2, n2):
    rows = 37
    a, b = rand((rows, c1), t), rand((rows, c2), t, 1)
    want = gm.generic_concat(a, b, s1, n1, s2, n2)
    mv("npu_generic_concat", a, t, b, Out(), I64(rows), I64(c1), I64(s1), I64(n1), I64(c2),
       I64(s2), I64(n2), want=want)


@pytest.mark.parametrize("c1,n1,c2,n2", [(64, 64, 16, 8), (24, 16, 40, 40), (8, 0, 8, 8)])
def test_generic_concat_bfp16(c1, n1, c2, n2):
    """Values counted in 8-value blocks of 9 bytes."""
    rows = 9
    a = RNG.integers(0, 256, (rows, c1 // 8 * 9), dtype=np.uint8)
    b = RNG.integers(0, 256, (rows, c2 // 8 * 9), dtype=np.uint8)
    want = gm.generic_concat(a, b, 0, n1 // 8 * 9, 0, n2 // 8 * 9)
    mv("npu_generic_concat", a, NPU_BFP16, b, Out(), I64(rows), I64(c1), I64(0), I64(n1),
       I64(c2), I64(0), I64(n2), want=want)


@pytest.mark.parametrize("t", TYPES)
def test_generic_concat_16b_inner(t):
    a, b = rand((50, 13), t), rand((50, 70), t, 1)
    want = gm.generic_concat_16b_inner(a, b)
    mv("npu_generic_concat_16b_inner", a, t, b, Out(), I64(50), I64(13), I64(70), want=want)


@pytest.mark.parametrize("t", TYPES)
def test_generic_concat_16b_c6463(t):
    a, b = rand((40, 63), t), rand((40, 1), t, 1)
    want = gm.generic_concat_16b_c6463(a, b)
    mv("npu_generic_concat_16b_c6463", a, t, b, Out(), I64(40), want=want)


@pytest.mark.parametrize("name", ["generic_concat_16b_multi", "generic_concat_multi_c_fusion"])
@pytest.mark.parametrize("t", TYPES)
@pytest.mark.parametrize("widths", [[3, 5], [64, 1, 17], [1, 2, 3, 4, 5, 6], [0, 7, 9]])
def test_generic_concat_multi(name, t, widths):
    rows = 29
    parts = [rand((rows, w), t, k) for k, w in enumerate(widths)]
    want = getattr(gm, name)(parts)
    mv(f"npu_{name}", DevList(parts), t, Out(), I64(rows), len(widths),
       Host(np.array(widths, np.int64)), want=want)


def bfp16_rows(rows, n, normalized):
    """rows of ceil(n/8) bfp16 blocks: random bytes or encoded random floats."""
    nb = -(-n // 8)
    if not normalized:
        return RNG.integers(0, 256, rows * nb * 9, dtype=np.uint8)
    x = (RNG.standard_normal(rows * nb * 8) * np.exp2(RNG.integers(-20, 20, rows * nb * 8)))
    return encode_bfp16(x.astype(np.float32), Rnd.kHalfEven)


@pytest.mark.parametrize("n1,n2", [(1, 1), (7, 9), (63, 1), (64, 64), (65, 3), (100, 200),
                                   (127, 1), (128, 128), (129, 255), (192, 64), (255, 745),
                                   (300, 7), (8, 8), (512, 512)])
@pytest.mark.parametrize("normalized", [False, True])
def test_concat_unaligned_bfp16(n1, n2, normalized):
    rows = 5
    a, b = bfp16_rows(rows, n1, normalized), bfp16_rows(rows, n2, normalized)
    want = gm.concat_unaligned_bfp16(a, b, rows, n1, n2)
    mv("npu_concat_unaligned_bfp16", a, b, Out(), I64(rows), I64(n1), I64(n2), want=want)


@pytest.mark.parametrize("n1,n2", [(100, 200), (255, 745)])
def test_concat_unaligned_bfp16_edge(n1, n2):
    """One class of values per 64-value group, then edge blocks."""
    rows, b1, b2 = 16, -(-n1 // 8), -(-n2 // 8)
    for a, b in [(block_lines("bfp16", (rows * (n // 64 + 1), 64), k=k).reshape(rows, -1)
                  for k, n in enumerate((n1, n2))),
                 (blocks("bfp16", rows * n, k).reshape(rows, -1) for k, n in enumerate((b1, b2)))]:
        a, b = a[:, :b1 * 9].copy(), b[:, :b2 * 9].copy()
        want = gm.concat_unaligned_bfp16(a, b, rows, n1, n2)
        mv("npu_concat_unaligned_bfp16", a, b, Out(), I64(rows), I64(n1), I64(n2), want=want)


@pytest.mark.parametrize("n1,n2", [(20, 981), (63, 1), (100, 200), (129, 255), (255, 745)])
def test_concat_unaligned_bfp16_group_spans(n1, n2):
    """Block exponents up to 30 below the largest of their 64-value group, a tiny group and
    an exponent-255 block in the decoded part."""
    rows = 3

    def blocks(n):
        nb = -(-n // 8)
        e = (140 - RNG.integers(0, 31, (rows, nb))).astype(np.uint8)
        e[:, -1] = RNG.choice(np.array([0, 3, 141, 255], np.uint8), rows)
        m = RNG.integers(-128, 128, (rows, nb, 8)).astype(np.int8)
        return np.concatenate([e[..., None], m.view(np.uint8)], axis=2).reshape(-1)

    a, b = blocks(n1), blocks(n2)
    want = gm.concat_unaligned_bfp16(a, b, rows, n1, n2)
    mv("npu_concat_unaligned_bfp16", a, b, Out(), I64(rows), I64(n1), I64(n2), want=want)


def bfp16_blocks(e, lo=-128):
    """Blocks of the exponents e with random mantissas -> [..., 9 * blocks] bytes."""
    m = RNG.integers(lo, 128, e.shape + (8,)).astype(np.int8).view(np.uint8)
    return np.concatenate([e.astype(np.uint8)[..., None], m], axis=-1).reshape(*e.shape[:-1], -1)


def transpose_bfp16(x, M, N):
    B = x.shape[0]
    want = gm.generic_transpose_bfp16(x, M, N)
    mv("npu_generic_transpose_bfp16", x, Out(), I64(B), I64(M), I64(N), want=want)
    return want


@pytest.mark.parametrize("B,M,N", [(1, 64, 64), (2, 192, 128), (1, 128, 32), (2, 256, 96),
                                   (3, 128, 160), (1, 64, 256)])
@pytest.mark.parametrize("kind", ["any", "close", "gaps", "ends", "lines"])
def test_generic_transpose_bfp16(B, M, N, kind):
    """Random exponents; close ones; one large block per group at the gaps where the readout
    rounds (145..151) and vanishes; the exponents 0, 1, 254 and 255 with zero blocks; one class of
    values per row."""
    s = (B, M, N // 8)
    if kind == "any":
        x = bfp16_blocks(RNG.integers(0, 256, s))
    elif kind == "close":
        x = bfp16_blocks(RNG.integers(110, 140, s))
    elif kind == "gaps":
        e = RNG.integers(60, 64, s)
        big = RNG.random(s) < 0.1
        x = bfp16_blocks(np.where(big, e + RNG.integers(142, 155, s), e))
    elif kind == "lines":
        x = block_lines("bfp16", (B * M, N)).reshape(B, M, -1)
    else:
        e = RNG.choice([0, 1, 2, 100, 253, 254], s)
        e = np.where(RNG.random(s) < 0.005, 255, e)
        x = bfp16_blocks(e)
        x.reshape(-1, 9)[RNG.random(x.size // 9) < 0.2, 1:] = 0
        x.reshape(-1, 9)[RNG.random(x.size // 9) < 0.2, 1:] = 0x80
    transpose_bfp16(x, M, N)


@pytest.mark.parametrize("M,N", [(64, 64), (128, 32)])
def test_generic_transpose_bfp16_readout(M, N):
    """One block of exponent 60, one E - 60 above it in the same staged row: exact up to a gap of
    144, half to even at 145, 0 from 152 on, NaN for E = 255 (the mate row is r ^ 64)."""
    for gap in (144, 145, 151, 152, 195):
        x = bfp16_blocks(np.zeros((1, M, N // 8), np.int64))
        x[...] = 0
        blk = x.reshape(M, N // 8, 9)
        m = np.array([127, -127, 125, -125, 64, -128, 63, 1], np.int8)
        blk[:8, 0, 0], blk[:8, 0, 1:] = 60, m.view(np.uint8)
        mate = (slice(64, 72), 1) if N % 64 else (slice(0, 8), 7)
        blk[mate + (0,)] = 60 + gap
        out = transpose_bfp16(x, M, N).reshape(N, M // 8, 9)[:8, 0]
        if gap == 144:
            assert (decode_bfp16(out).reshape(8, 8) == np.ldexp(np.float32(m), -73)[:, None]).all()
        elif gap == 152:
            assert (out == 0).all()
        elif gap == 195:
            assert (out[:, 0] == 255).all() and (out[:, 1:] == 127).all()


@pytest.mark.parametrize("t", TYPES)
@pytest.mark.parametrize("c,start,end,stride", [(1000, 456, 1000, 1), (729, 2, 621, 2),
                                                (64, 10, 10, 1), (33, 0, 33, 2), (17, 1, 16, 2)])
def test_generic_slice_innermost(t, c, start, end, stride):
    x = rand((23, c), t)
    want = gm.generic_slice_innermost(x, start, end, stride)
    mv("npu_generic_slice_innermost", x, t, Out(), I64(23), I64(c), I64(start), I64(end),
       I64(stride), want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_I16])
def test_generic_slice_16b_inner_range(t):
    x = rand((31, 512), t)
    want = gm.generic_slice_16b_inner_range(x, 16, 193)
    mv("npu_generic_slice_16b_inner_range", x, t, Out(), I64(31), I64(512), I64(16),
       I64(193), want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_U8, NPU_I16, NPU_U16])
@pytest.mark.parametrize("c,split", [(64, 16), (100, 63), (64, 64), (5, 0)])
def test_generic_slice_16b_inner(t, c, split):
    x = rand((19, c), t)
    w0, w1 = gm.generic_slice_16b_inner(x, split)
    o0, o1 = call2("npu_generic_slice_16b_inner", x, t, Out(0), Out(1), I64(19), I64(c),
                   I64(split), outs=((w0.size, x.dtype), (w1.size, x.dtype)))
    same(o0, w0)
    same(o1, w1)


@pytest.mark.parametrize("t", [NPU_I16, NPU_U16, NPU_BF16, NPU_F16])
def test_generic_slice_16b_c6463(t):
    x = rand((21, 64), t)
    w0, w1 = gm.generic_slice_16b_c6463(x)
    o0, o1 = call2("npu_generic_slice_16b_c6463", x, t, Out(0), Out(1), I64(21),
                   outs=((w0.size, x.dtype), (w1.size, x.dtype)))
    same(o0, w0)
    same(o1, w1)


@pytest.mark.parametrize("name", ["generic_mem_copy", "generic_reshape_innermost",
                                  "generic_pad_innermost", "generic_unpad_innermost"])
@pytest.mark.parametrize("t", TYPES)
def test_copy(name, t):
    x = rand(1001, t)
    want = getattr(gm, name)(x)
    mv(f"npu_{name}", x, t, Out(), I64(x.size), want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_BF16, NPU_F16])
@pytest.mark.parametrize("cin,cout", [(1, 256), (127, 635), (3, 3), (2, 8)])
def test_generic_expand_innermost(t, cin, cout):
    x = rand((11, cin), t)
    want = gm.generic_expand_innermost(x, cout)
    mv("npu_generic_expand_innermost", x, t, Out(), I64(11), I64(cin), I64(cout), want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_BF16, NPU_U16])
def test_generic_inplace_pad2d_c64(t):
    x = rand((7, 9, 64), t)
    pv = int(RNG.integers(-(1 << 31), 1 << 31))
    want = gm.generic_inplace_pad2d_c64(x, 1, 3, 2, 1, pv)
    mv("npu_generic_inplace_pad2d_c64", x, t, Out(), I64(7), I64(9), I64(64), I64(1),
       I64(3), I64(2), I64(1), pv, want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_BF16, NPU_U16])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("pads", [(0, 1, 3, 0, 4, 5), (2, 2, 1, 1, 1, 0), (3, 3, 0, 2, 0, 0),
                                  (5, 6, 0, 0, 9, 4)])
def test_generic_inplace_pad3d(t, mode, pads):
    x = rand((4, 5, 6), t)
    pv = int(RNG.integers(-(1 << 31), 1 << 31))
    want = gm.generic_inplace_pad3d(x, pads, mode, pv)
    mv("npu_generic_inplace_pad3d", x, t, Out(), I64(4), I64(5), I64(6),
       Host(np.array(pads, np.int64)), mode, pv, want=want)


PERMS4 = ["0123", "0132", "0213", "0231", "0312", "0321", "1023", "1302", "2013", "3210"]


@pytest.mark.parametrize("name", ["generic_transpose_unaligned", "generic_transpose4d_aligned"])
@pytest.mark.parametrize("t", TYPES)
@pytest.mark.parametrize("perm", PERMS4)
def test_transpose4d(name, t, perm):
    shape = (3, 5, 7, 4)
    p = [int(c) for c in perm]
    x = rand(shape, t)
    want = getattr(gm, name)(x, p)
    mv(f"npu_{name}", x, t, Out(), Host(np.array(shape, np.int64)),
       Host(np.array(p, np.int32)), want=want)


@pytest.mark.parametrize("t", [NPU_I32, NPU_U32, NPU_F32])
@pytest.mark.parametrize("perm", PERMS4)
def test_transpose4d_32bit(t, perm):
    test_transpose4d("generic_transpose_unaligned", t, perm)


@pytest.mark.parametrize("t", [NPU_BF16, NPU_U16])
def test_generic_transpose4d_0132_RCR32(t):
    x = rand((3, 16, 24), t)
    want = gm.generic_transpose4d_0132_RCR32(x)
    mv("npu_generic_transpose4d_0132_RCR32", x, t, Out(), I64(3), I64(16), I64(24), want=want)


@pytest.mark.parametrize("t", TYPES)
def test_generic_transpose_k8n8(t):
    x = rand((40, 24), t)
    want = gm.generic_transpose_k8n8(x)
    mv("npu_generic_transpose_k8n8", x, t, Out(), I64(40), I64(24), want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_U8, NPU_I16, NPU_U16])
@pytest.mark.parametrize("perm", [(0, 2, 1), (2, 0, 1), (1, 2, 0), (2, 1, 0)])
def test_transpose3d_mmac(t, perm):
    x = rand((4, 6, 10), t)
    want = gm.transpose3d_mmac(x, perm)
    mv("npu_transpose3d_mmac", x, t, Out(), Host(np.array(x.shape, np.int64)),
       Host(np.array(perm, np.int32)), want=want)


@pytest.mark.parametrize("name,t", [("transpose_mmac_a8_n64k64", NPU_I8),
                                    ("transpose_mmac_a16_n32k64", NPU_I16)])
def test_transpose_mmac(name, t):
    x = rand((128, 96), t)
    want = getattr(gm, name)(x)
    mv(f"npu_{name}", x, Out(), I64(128), I64(96), want=want)


@pytest.mark.parametrize("pad", [0, 128, 255])
def test_transpose_planar3_c8(pad):
    x = rand((3, 3, 192), NPU_U8)
    want = gm.transpose_planar3_c8(x, pad)
    mv("npu_transpose_planar3_c8", x, Out(), I64(3), I64(192), pad, want=want)


@pytest.mark.parametrize("t", TYPES)
@pytest.mark.parametrize("b", [2, 4])
@pytest.mark.parametrize("mode", [0, 1])
def test_generic_depth_to_space(t, b, mode):
    x = rand((2, 3 * b * b, 5, 3), t)
    want = gm.generic_depth_to_space(x, b, mode)
    mv("npu_generic_depth_to_space", x, t, Out(), *[I64(d) for d in x.shape], I64(b), mode,
       want=want)


@pytest.mark.parametrize("t", TYPES)
@pytest.mark.parametrize("b", [2, 4])
@pytest.mark.parametrize("mode", [0, 1])
def test_generic_depth_to_space_wc64(t, b, mode):
    x = rand((2, 5, 3, 3 * b * b), t)
    want = gm.generic_depth_to_space_wc64(x, b, mode)
    mv("npu_generic_depth_to_space_wc64", x, t, Out(), *[I64(d) for d in x.shape], I64(b),
       mode, want=want)


@pytest.mark.parametrize("name,b", [("generic_space_to_depth", 2), ("generic_space_to_depth", 4),
                                    ("generic_space_to_depth_c4bs4", 4)])
@pytest.mark.parametrize("t", TYPES)
def test_space_to_depth(name, t, b):
    x = rand((3 * b, 5 * b, 7), t)
    want = getattr(gm, name)(x, b)
    mv(f"npu_{name}", x, t, Out(), *[I64(d) for d in x.shape], I64(b), want=want)


IDX_T = {NPU_U16: np.uint16, NPU_I16: np.int16, NPU_U32: np.uint32, NPU_I32: np.int32}


def indices(shape, hi, it):
    """In-range indices plus out-of-range and negative ones (for signed types)."""
    x = RNG.integers(0, hi, size=shape).astype(np.int64)
    flat = x.reshape(-1)
    info = np.iinfo(IDX_T[it])
    flat[8:12] = [info.max, info.min, info.max // 2 + 1, info.max - 1]
    flat[::7] = hi + RNG.integers(0, 5, size=flat[::7].shape)
    if it in (NPU_I16, NPU_I32):
        flat[5::11] = -RNG.integers(1, 4, size=flat[5::11].shape)
    return x.astype(IDX_T[it])


@pytest.mark.parametrize("t", [NPU_U8, NPU_F16, NPU_FP8, NPU_F32, NPU_I32])
@pytest.mark.parametrize("it", list(IDX_T))
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_generic_gather_3din_1dindices(t, it, axis):
    x = rand((5, 6, 7), t)
    L = x.shape[axis]
    idx = indices(20, L, it)
    if it in (NPU_I16, NPU_I32):  # the ends of the negative range, and past them
        idx[:5] = [-1, -L, -L - 1, np.iinfo(idx.dtype).min, L - 1]
        np.testing.assert_array_equal(
            gm.generic_gather_3din_1dindices(x, idx[:2], axis, 0), np.take(x, [L - 1, 0], axis))
    want = gm.generic_gather_3din_1dindices(x, idx, axis, fill_of(x.dtype))
    mv("npu_generic_gather_3din_1dindices", x, t, idx, it, Out(), I64(5), I64(6), I64(7),
       I64(idx.size), axis, want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_BF16, NPU_U16])
@pytest.mark.parametrize("it", [NPU_I16, NPU_I32, NPU_U16])
def test_generic_gather_element_axis0(t, it):
    x = rand((13, 17), t)
    idx = indices((21, 17), 13, it)
    want = gm.generic_gather_element_2din_2dindices_axis0(x, idx, fill_of(x.dtype))
    mv("npu_generic_gather_element_2din_2dindices_axis0", x, t, idx, it, Out(), I64(13),
       I64(17), I64(21), want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_BF16, NPU_U16])
@pytest.mark.parametrize("it", [NPU_I16, NPU_I32, NPU_U16])
def test_generic_gather_element_innermost(t, it):
    x = rand((13, 17), t)
    idx = indices((13, 30), 17, it)
    want = gm.generic_gather_element_2din_2dindices_innermost(x, idx, fill_of(x.dtype))
    mv("npu_generic_gather_element_2din_2dindices_innermost", x, t, idx, it, Out(), I64(13),
       I64(17), I64(30), want=want)


@pytest.mark.parametrize("t", [NPU_BF16, NPU_F16, NPU_FP8])
@pytest.mark.parametrize("coord", ["half_pixel", "asymmetric", "align_corners"])
@pytest.mark.parametrize("nearest", ["floor", "round_prefer_ceil"])
def test_resize_nearest(t, coord, nearest):
    Hi, Wi, C, Ho, Wo = 7, 9, 16, 15, 4
    x = rand((Hi, Wi, C), t)
    ih = gm.onnx_nearest_index(Ho, Hi, coord, nearest)
    iw = gm.onnx_nearest_index(Wo, Wi, coord, nearest)
    want = gm.resize_nearest_bf16(x, ih, iw)
    mv("npu_resize_nearest_bf16", x, t, Out(), I64(Hi), I64(Wi), I64(C), I64(Ho), I64(Wo),
       ih, iw, want=want)


def test_resize_nearest_out_of_range():
    """Source indices past the input leave their output unwritten."""
    ih = np.array([0, 3, 65535, 6, 7, 1 << 14, 32768, 2], np.uint16)
    iw = np.array([8, 0, 9, 65535, 4], np.uint16)
    dims = [I64(v) for v in (7, 9, 16, len(ih), len(iw))]
    for t in (NPU_BF16, NPU_F16, NPU_FP8):
        x = rand((7, 9, 16), t)
        mv("npu_resize_nearest_bf16", x, t, Out(), *dims, ih, iw,
           want=gm.resize_nearest_bf16(x, ih, iw, fill_of(x.dtype)))
    x = blocks("bfp16", 7 * 9 * 2).reshape(7, 9, 18)
    mv("npu_resize_nearest_bfp16", x, Out(), *dims, ih, iw,
       want=gm.resize_nearest_bfp16(x, ih, iw, np.uint8(FILL)))


def test_resize_nearest_bfp16():
    Hi, Wi, C, Ho, Wo = 5, 6, 128, 10, 12
    x = RNG.integers(0, 256, (Hi, Wi, C // 8 * 9), dtype=np.uint8)
    ih = gm.onnx_nearest_index(Ho, Hi, "asymmetric", "floor")
    iw = gm.onnx_nearest_index(Wo, Wi, "half_pixel", "round_prefer_floor")
    want = gm.resize_nearest_bfp16(x, ih, iw)
    mv("npu_resize_nearest_bfp16", x, Out(), I64(Hi), I64(Wi), I64(C), I64(Ho), I64(Wo),
       ih, iw, want=want)


@pytest.mark.parametrize("t", [NPU_I8, NPU_U8])
def test_elementwise_not(t):
    x = np.concatenate([edge(NAME[t], 1024), np.zeros(100, np.int8)]).astype(WIDTH[t])
    want = gm.elementwise_not(x)
    mv("npu_elementwise_not", x, t, Out(), I64(x.size), want=want)


def test_bad_args():
    """Every entry rejects (-1) an argument set its kernel cannot run."""
    n = None
    one = np.zeros(64, np.uint8)
    sh4 = Host(np.array([2, 2, 2, 2], np.int64))
    p4 = Host(np.array([0, 1, 3, 2], np.int32))
    sh3 = Host(np.array([2, 2, 2], np.int64))
    w2 = Host(np.array([1, 1], np.int64))
    # null pointers
    assert raw_rc("npu_generic_mem_copy", n, NPU_I8, n, I64(1)) == -1
    assert raw_rc("npu_generic_transpose_unaligned", one, NPU_I8, one, n, p4) == -1
    assert raw_rc("npu_generic_transpose4d_aligned", one, NPU_I8, one, sh4, n) == -1
    assert raw_rc("npu_generic_concat_16b_multi", n, NPU_I8, one, I64(1), 2, w2) == -1
    assert raw_rc("npu_generic_concat_multi_c_fusion", DevList([one, one]), NPU_I8, one, I64(1),
                  2, n) == -1
    assert raw_rc("npu_generic_inplace_pad3d", one, NPU_I8, one, I64(1), I64(1), I64(1), n, 0,
                  0) == -1
    # types no wrapper has
    for name in ("generic_mem_copy", "generic_reshape_innermost", "generic_pad_innermost",
                 "generic_unpad_innermost"):
        for t in (NPU_F32, NPU_I32, NPU_I64, NPU_BFP16):
            assert raw_rc(f"npu_{name}", one, t, one, I64(4)) == -1
    assert raw_rc("npu_generic_concat", one, NPU_F32, one, one, I64(1), I64(2), I64(0),
                    I64(2), I64(2), I64(0), I64(2)) == -1
    assert raw_rc("npu_generic_concat", one, NPU_BFP16, one, one, I64(1), I64(16), I64(0),
                    I64(12), I64(8), I64(0), I64(8)) == -1  # not whole blocks
    assert raw_rc("npu_generic_concat", one, NPU_BFP16, one, one, I64(1), I64(16), I64(8),
                    I64(8), I64(8), I64(0), I64(8)) == -1  # start != 0
    assert raw_rc("npu_generic_concat", one, NPU_I8, one, one, I64(1), I64(4), I64(2),
                    I64(3), I64(4), I64(0), I64(1)) == -1  # past the row
    assert raw_rc("npu_generic_concat_16b_inner", one, NPU_I32, one, one, I64(1), I64(1),
                    I64(1)) == -1
    assert raw_rc("npu_generic_concat_16b_c6463", one, NPU_F32, one, one, I64(1)) == -1
    w7 = Host(np.array([1] * 7, np.int64))
    assert raw_rc("npu_generic_concat_16b_multi", DevList([one] * 7), NPU_I8, one, I64(1), 7,
                    w7) == -1
    assert raw_rc("npu_generic_concat_multi_c_fusion", DevList([one]), NPU_I8, one, I64(1), 1,
                    w7) == -1
    assert raw_rc("npu_concat_unaligned_bfp16", one, one, one, I64(1), I64(0), I64(8)) == -1
    assert raw_rc("npu_generic_slice_innermost", one, NPU_I8, one, I64(1), I64(9), I64(0),
                    I64(9), I64(3)) == -1  # stride 3
    assert raw_rc("npu_generic_slice_16b_inner_range", one, NPU_U8, one, I64(1), I64(9),
                    I64(0), I64(4)) == -1
    assert raw_rc("npu_generic_slice_16b_inner", one, NPU_BF16, one, one, I64(1), I64(8),
                  I64(4)) == -1
    assert raw_rc("npu_generic_slice_16b_inner", one, NPU_I8, one, one, I64(1), I64(8),
                  I64(9)) == -1
    assert raw_rc("npu_generic_slice_16b_c6463", one, NPU_I8, one, one, I64(1)) == -1
    assert raw_rc("npu_generic_expand_innermost", one, NPU_U8, one, I64(1), I64(2), I64(4)) == -1
    assert raw_rc("npu_generic_expand_innermost", one, NPU_I8, one, I64(1), I64(3), I64(4)) == -1
    assert raw_rc("npu_generic_inplace_pad2d_c64", one, NPU_FP8, one, I64(1), I64(1), I64(1),
                    I64(0), I64(0), I64(0), I64(0), 0) == -1
    pads = Host(np.array([0, 0, 0, 0, 3, 0], np.int64))                 # C: 1 + 3 <= 2 * 3
    assert raw_rc("npu_generic_inplace_pad3d", one, NPU_I8, one, I64(1), I64(1), I64(1),
                    pads, 1, 0) == -1
    assert raw_rc("npu_generic_inplace_pad3d", one, NPU_I8, one, I64(1), I64(1), I64(1),
                    Host(np.zeros(6, np.int64)), 3, 0) == -1
    assert raw_rc("npu_generic_transpose_unaligned", one, NPU_I8, one, sh4,
                    Host(np.array([0, 1, 1, 3], np.int32))) == -1
    assert raw_rc("npu_generic_transpose4d_aligned", one, NPU_U32, one, sh4, p4) == -1
    assert raw_rc("npu_generic_transpose4d_0132_RCR32", one, NPU_I16, one, I64(1), I64(2),
                    I64(2)) == -1
    assert raw_rc("npu_generic_transpose_k8n8", one, NPU_F32, one, I64(2), I64(2)) == -1
    assert raw_rc("npu_transpose3d_mmac", one, NPU_I8, one, sh3,
                    Host(np.array([1, 0, 2], np.int32))) == -1  # keeps the inner axis
    assert raw_rc("npu_transpose3d_mmac", one, NPU_FP8, one, sh3,
                    Host(np.array([0, 2, 1], np.int32))) == -1
    assert raw_rc("npu_transpose_mmac_a8_n64k64", one, one, I64(-1), I64(2)) == -1
    assert raw_rc("npu_transpose_mmac_a16_n32k64", one, one, I64(2), I64(-2)) == -1
    assert raw_rc("npu_transpose_planar3_c8", one, one, I64(-1), I64(2), 0) == -1
    assert raw_rc("npu_generic_depth_to_space", one, NPU_I8, one, I64(1), I64(3), I64(1),
                    I64(1), I64(2), 0) == -1
    assert raw_rc("npu_generic_depth_to_space_wc64", one, NPU_I8, one, I64(1), I64(1),
                    I64(1), I64(9), I64(3), 0) == -1  # b 3
    assert raw_rc("npu_generic_space_to_depth", one, NPU_I8, one, I64(3), I64(2), I64(1),
                    I64(2)) == -1
    assert raw_rc("npu_generic_space_to_depth_c4bs4", one, NPU_I8, one, I64(2), I64(2),
                    I64(4), I64(2)) == -1  # b 2
    # two negative dims would give positive work with negative index math
    gather = ("npu_generic_gather_3din_1dindices", one)
    assert raw_rc(*gather, NPU_I8, one, NPU_U32, one, I64(-2), I64(2), I64(-3), I64(2), 1) == -1
    assert raw_rc(*gather, NPU_I8, one, NPU_U32, one, I64(2), I64(2), I64(2), I64(2), 3) == -1
    for data_t, idx_t in ((NPU_I8, NPU_I8), (NPU_I8, NPU_F32), (NPU_BFP16, NPU_U32)):
        assert raw_rc(*gather, data_t, one, idx_t, one, I64(2), I64(2), I64(2), I64(2), 1) == -1
    assert raw_rc("npu_generic_transpose_unaligned", one, NPU_BFP16, one, sh4, p4) == -1
    for name in ("axis0", "innermost"):
        e = f"npu_generic_gather_element_2din_2dindices_{name}"
        assert raw_rc(e, one, NPU_I8, one, NPU_U32, one, I64(2), I64(2), I64(2)) == -1
        assert raw_rc(e, one, NPU_FP8, one, NPU_I32, one, I64(2), I64(2), I64(2)) == -1
    tab = np.zeros(4, np.uint16)
    assert raw_rc("npu_resize_nearest_bf16", one, NPU_I8, one, I64(1), I64(1), I64(1), I64(1),
                    I64(1), tab, tab) == -1
    assert raw_rc("npu_resize_nearest_bf16", one, NPU_BF16, one, I64(1), I64(1), I64(1),
                    I64(-1), I64(-1), tab, tab) == -1
    assert raw_rc("npu_resize_nearest_bf16", one, NPU_BF16, one, I64(1), I64(1), I64(1), I64(1),
                  I64(1), n, tab) == -1
    assert raw_rc("npu_resize_nearest_bfp16", one, one, I64(1), I64(1), I64(12), I64(1),
                    I64(1), tab, tab) == -1
    assert raw_rc("npu_elementwise_not", one, NPU_I16, one, I64(4)) == -1
    assert raw_rc("npu_elementwise_not", one, NPU_I8, one, I64(-1)) == -1
    tb = lambda B, M, N, x=one, o=one: raw_rc("npu_generic_transpose_bfp16", x, o,  # noqa: E731
                                              I64(B), I64(M), I64(N))
    for bad in [(1, 32, 64), (1, 64, 32), (1, 192, 96), (1, 64, 72), (1, 100, 64), (-1, 64, 64),
                (1, -64, 64), (1, 64, -64), (1 << 32, 1 << 20, 1 << 12), (0, 64, 32),
                (1, 64, 64, None), (0, 64, 64, one, None)]:
        assert tb(*bad) == -1, bad
    assert tb(0, 64, 64) == tb(1, 0, 32) == tb(1, 64, 0) == 0
    # negative sizes
    assert raw_rc("npu_generic_mem_copy", one, NPU_I8, one, I64(-1)) == -1
    assert raw_rc("npu_generic_concat_16b_inner", one, NPU_I8, one, one, I64(-1), I64(1),
                  I64(1)) == -1
    assert raw_rc("npu_generic_slice_innermost", one, NPU_I8, one, I64(1), I64(-2), I64(0),
                  I64(-3), I64(1)) == -1  # c < 0
    assert raw_rc("npu_generic_inplace_pad3d", one, NPU_I8, one, I64(-1), I64(1), I64(1),
                  Host(np.zeros(6, np.int64)), 0, 0) == -1
    # a required pointer is rejected even when the work is empty
    z = I64(0)
    assert raw_rc("npu_generic_mem_copy", n, NPU_I8, one, z) == -1
    assert raw_rc("npu_generic_mem_copy", one, NPU_I8, n, z) == -1
    assert raw_rc("npu_generic_concat_16b_inner", one, NPU_I8, n, one, z, I64(1), I64(1)) == -1
    assert raw_rc("npu_resize_nearest_bf16", one, NPU_BF16, one, I64(1), I64(1), I64(1), z, z,
                  tab, n) == -1
    assert raw_rc("npu_elementwise_not", n, NPU_I8, one, z) == -1
    # an empty axis cannot be padded
    assert raw_rc("npu_generic_inplace_pad2d_c64", one, NPU_I8, one, z, I64(1), I64(1), I64(1),
                  z, z, z, 0) == -1
    # element counts past int64, also where the wrapped product is 0
    big, i2 = I64(1 << 32), I64(2)
    top = I64((1 << 63) - 1)
    bigs = Host(np.array([1 << 32, 1 << 32, 1, 1], np.int64))
    for args in [
            ("npu_generic_depth_to_space", one, NPU_I8, one, I64(1), I64(4), i2, i2, big, 0),
            ("npu_generic_depth_to_space", one, NPU_I8, one, I64(1), I64(4), i2, i2, z, 0),
            ("npu_generic_space_to_depth", one, NPU_I8, one, i2, i2, i2, z),
            ("npu_generic_concat", one, NPU_I8, one, one, I64(1), I64(4), top, I64(1), I64(4), z,
             I64(1)),
            ("npu_generic_concat_16b_inner", one, NPU_I8, one, one, I64(1), top, top),
            ("npu_generic_concat_16b_inner", one, NPU_I8, one, one, big, big, z),
            ("npu_concat_unaligned_bfp16", one, one, one, I64(1), top, I64(8)),
            ("npu_generic_slice_16b_inner", one, NPU_I8, one, one, big, big, I64(1)),
            ("npu_generic_inplace_pad2d_c64", one, NPU_I8, one, i2, i2, i2, top, z, z, z, 0),
            ("npu_generic_transpose_k8n8", one, NPU_I8, one, big, big),
            ("npu_generic_transpose_unaligned", one, NPU_I8, one, bigs, p4),
            ("npu_generic_gather_3din_1dindices", one, NPU_I8, one, NPU_U32, one, big, i2, i2, big,
             1),
            ("npu_generic_gather_element_2din_2dindices_axis0", one, NPU_I8, one, NPU_I32, one,
             i2, big, big),
            ("npu_resize_nearest_bf16", one, NPU_BF16, one, i2, i2, I64(1), big, big, tab, tab)]:
        assert raw_rc(*args) == -1, args[0]


def test_bad_buffers_and_sizes():
    """Entries that share a kernel with others: a null buffer, a negative size, an element count
    past int64 and a wrong type."""
    d, tab = np.zeros(64, np.uint8), np.zeros(4, np.uint16)
    neg, big, i2, i4 = I64(-1), I64(1 << 62), I64(2), I64(4)
    b16, i8 = NPU_BF16, NPU_I8

    def host(*v, dt=np.int64):
        return Host(np.array(v, dt))
    perm = host(0, 2, 1, dt=np.int32)
    # entry: its valid arguments, then (index, bad value)
    table = {
        "generic_concat_16b_c6463": ((d, b16, d, d, i2), (4, neg), (4, big), (1, NPU_I32)),
        "generic_slice_16b_inner_range": ((d, NPU_I16, d, i2, i4, I64(1), i2), (3, neg), (3, big),
                                          (4, neg), (5, neg), (6, I64(5)), (1, NPU_U16)),
        "generic_pad_innermost": ((d, i8, d, i4), (3, neg), (1, NPU_F32)),
        "generic_unpad_innermost": ((d, i8, d, i4), (3, neg), (1, NPU_F32)),
        "generic_expand_innermost": ((d, i8, d, i2, i2, i4), (3, neg), (3, big), (4, I64(0)),
                                     (4, neg), (5, neg), (5, I64(3)), (1, NPU_U16)),
        "generic_transpose4d_0132_RCR32": ((d, b16, d, i2, i2, i2), (3, neg), (4, big), (5, neg),
                                           (1, NPU_F16)),
        "transpose3d_mmac": ((d, i8, d, host(2, 2, 2), perm), (3, None), (4, None),
                             (3, host(2, -2, 2)), (3, host(1 << 62, 2, 2)), (1, b16),
                             (4, host(0, 1, 2, dt=np.int32)), (4, host(0, 2, 3, dt=np.int32))),
        "transpose_mmac_a8_n64k64": ((d, d, i2, i2), (2, neg), (3, neg), (3, big)),
        "transpose_mmac_a16_n32k64": ((d, d, i2, i2), (2, neg), (3, neg), (3, big)),
        "transpose_planar3_c8": ((d, d, i2, i2, 0), (2, neg), (3, neg), (3, big)),
        "generic_depth_to_space_wc64": ((d, i8, d, i2, i2, i2, i4, i2, 0), (3, neg), (4, big),
                                        (6, I64(6)), (7, I64(3)), (7, I64(0)), (8, 2), (8, -1),
                                        (1, NPU_I32)),
        "generic_space_to_depth_c4bs4": ((d, i8, d, i4, i4, i2, i4), (3, neg), (3, I64(6)),
                                         (5, neg), (5, big), (6, i2), (6, I64(0)), (1, NPU_I32)),
        "generic_gather_element_2din_2dindices_innermost": (
            (d, i8, d, NPU_I16, d, i2, i2, i2), (5, neg), (6, neg), (7, neg), (7, big),
            (1, NPU_FP8), (3, NPU_U32)),
        "resize_nearest_bfp16": ((d, d, i2, i2, I64(8), i2, i2, tab, tab), (2, neg), (3, neg),
                                 (4, I64(12)), (4, I64(-8)), (5, neg), (6, neg), (5, big),
                                 (7, None), (8, None)),
    }
    for name, (args, *bad) in table.items():
        nulls = [(k, None) for k, a in enumerate(args) if a is d]
        for k, v in nulls + bad:
            assert raw_rc(f"npu_{name}", *args[:k], v, *args[k + 1:]) == -1, (name, k, v)


def test_empty_work():
    """A call with an empty output returns 0 without touching memory."""
    one = np.zeros(64, np.uint8)
    z, i1 = I64(0), I64(1)
    tab = np.zeros(4, np.uint16)
    zero6 = Host(np.zeros(6, np.int64))
    sh4 = Host(np.array([2, 0, 2, 2], np.int64))
    p4 = Host(np.array([0, 1, 3, 2], np.int32))
    calls = [
        ("npu_generic_concat", one, NPU_I8, one, one, z, I64(4), z, I64(4), I64(4), z, I64(4)),
        ("npu_generic_concat", one, NPU_BFP16, one, one, z, I64(8), z, I64(8), I64(8), z, I64(8)),
        ("npu_generic_concat_16b_inner", one, NPU_I16, one, one, z, I64(2), I64(3)),
        ("npu_generic_concat_16b_c6463", one, NPU_I16, one, one, z),
        ("npu_generic_concat_16b_multi", DevList([one, one]), NPU_I8, one, z, 2,
         Host(np.array([1, 2], np.int64))),
        ("npu_generic_concat_multi_c_fusion", DevList([one, one]), NPU_I8, one, z, 2,
         Host(np.array([1, 2], np.int64))),
        ("npu_concat_unaligned_bfp16", one, one, one, z, I64(5), I64(7)),
        ("npu_generic_slice_innermost", one, NPU_I8, one, z, I64(9), z, I64(9), I64(2)),
        ("npu_generic_slice_16b_inner_range", one, NPU_I16, one, z, I64(9), z, I64(4)),
        ("npu_generic_slice_16b_inner", one, NPU_I8, one, one, z, I64(8), I64(3)),
        ("npu_generic_slice_16b_c6463", one, NPU_BF16, one, one, z),
        ("npu_generic_mem_copy", one, NPU_I8, one, z),
        ("npu_generic_reshape_innermost", one, NPU_BF16, one, z),
        ("npu_generic_pad_innermost", one, NPU_FP8, one, z),
        ("npu_generic_unpad_innermost", one, NPU_U16, one, z),
        ("npu_generic_expand_innermost", one, NPU_I8, one, z, I64(2), I64(4)),
        ("npu_generic_inplace_pad2d_c64", one, NPU_I8, one, i1, z, I64(64), i1, i1, z, z, 0),
        ("npu_generic_inplace_pad3d", one, NPU_I8, one, i1, i1, z, zero6, 1, 0),
        ("npu_generic_transpose_unaligned", one, NPU_I8, one, sh4, p4),
        ("npu_generic_transpose4d_aligned", one, NPU_BF16, one, sh4, p4),
        ("npu_generic_transpose4d_0132_RCR32", one, NPU_BF16, one, z, I64(2), I64(2)),
        ("npu_generic_transpose_k8n8", one, NPU_I8, one, I64(8), z),
        ("npu_generic_transpose_bfp16", one, one, z, I64(64), I64(64)),
        ("npu_transpose3d_mmac", one, NPU_I8, one, Host(np.array([0, 2, 2], np.int64)),
         Host(np.array([0, 2, 1], np.int32))),
        ("npu_transpose_mmac_a8_n64k64", one, one, z, I64(64)),
        ("npu_transpose_mmac_a16_n32k64", one, one, I64(64), z),
        ("npu_transpose_planar3_c8", one, one, z, I64(4), 0),
        ("npu_generic_depth_to_space", one, NPU_I8, one, z, I64(4), i1, i1, I64(2), 0),
        ("npu_generic_depth_to_space_wc64", one, NPU_I8, one, z, i1, i1, I64(4), I64(2), 1),
        ("npu_generic_space_to_depth", one, NPU_I8, one, z, I64(2), i1, I64(2)),
        ("npu_generic_space_to_depth_c4bs4", one, NPU_I8, one, I64(4), z, i1, I64(4)),
        ("npu_generic_gather_3din_1dindices", one, NPU_I8, one, NPU_I16, one, I64(2), I64(2),
         I64(2), z, 1),
        ("npu_generic_gather_element_2din_2dindices_axis0", one, NPU_I8, one, NPU_I16, one,
         I64(2), I64(2), z),
        ("npu_generic_gather_element_2din_2dindices_innermost", one, NPU_I8, one, NPU_U16, one,
         z, I64(2), I64(2)),
        ("npu_resize_nearest_bf16", one, NPU_BF16, one, I64(2), I64(2), I64(4), z, I64(3), tab,
         tab),
        ("npu_resize_nearest_bf16", one, NPU_F16, one, z, z, I64(4), z, z, tab, tab),
        ("npu_resize_nearest_bf16", one, NPU_BF16, one, z, i1, i1, i1, i1, tab, tab),
        ("npu_resize_nearest_bfp16", one, one, i1, z, I64(8), i1, i1, tab, tab),
        ("npu_resize_nearest_bfp16", one, one, I64(2), I64(2), I64(8), I64(3), z, tab, tab),
        ("npu_elementwise_not", one, NPU_U8, one, z),
    ]
    for args in calls:
        assert raw_rc(*args) == 0, args[0]

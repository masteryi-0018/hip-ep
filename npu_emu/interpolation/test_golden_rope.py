# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""rope.h entry points against the numpy reference model, bit for bit."""

import functools

import numpy as np
import pytest

import golden_rope as r
from edge import COEFS, block_lines, blocks, edge, finite, mixed, special
from golden_block_fp import decode_bfp16, encode_bfp16
from golden_mmac import decode_bfp16_group
from golden_float_cvt import bf16_to_f32, f32_to_bf16, load_float, store_float
from golden_int_round import Rnd
from npu import I64, NPU_BF16, NPU_F16, NPU_F32, NPU_FP8, OUT, raw_rc
from testing import F16T as T16
from testing import assert_same, call_n

RNG = np.random.default_rng(6061)
f32 = np.float32


def call16(bits, t, c, s, rot=0):
    return call_n("npu_rope_bf16_stream", bits, T16[t], c, s, OUT, *map(I64, bits.shape), rot,
                  n=bits.size, dt=np.uint16)


def run_16(bits, t, c, s, rot=0):
    assert_same(call16(bits, t, c, s, rot),
                r.rope_bf16_stream(bits, t, c, s, rot or bits.shape[-1]))


def run_fp8(codes, t, c, s, rot, ifm_scale, ofm_scale):
    """Returns the reference output."""
    got = call_n("npu_rope_fp8_stream", codes, c, s, OUT, *map(I64, codes.shape), T16[t], rot,
                 float(ifm_scale), float(ofm_scale), n=codes.size, dt=np.uint8)
    want = r.rope_fp8_stream(codes, t, c, s, rot or codes.shape[-1], ifm_scale, ofm_scale)
    assert_same(got, want)
    return want


def call_bfp16(blk, R, M, K, c, s, wtype, interleave):
    return call_n("npu_rope_bfp16_stream", blk, c, s, wtype, OUT, I64(R), I64(M), I64(K),
                  interleave, 0, n=blk.size, dt=np.uint8)


def run_bfp16(blk, R, M, K, c, s, wt, interleave):
    """c, s: fp32 tables, rounded to wt for the call."""
    if wt == "bf16":
        cw, sw, wtype = f32_to_bf16(c), f32_to_bf16(s), NPU_BF16
        c, s = bf16_to_f32(cw), bf16_to_f32(sw)
    else:
        cw, sw, wtype = c, s, NPU_F32
    assert_same(call_bfp16(blk, R, M, K, cw, sw, wtype, interleave),
                r.rope_bfp16_stream(blk, R, M, K, c, s, interleave))


def tables(M, h, special=True):
    """fp32 cos / sin [M][h] of random angles, with special values mixed in."""
    a = RNG.uniform(-np.pi, np.pi, (M, h))
    c, s = np.cos(a).astype(f32), np.sin(a).astype(f32)
    if special:
        for t in (c, s):
            idx = RNG.integers(0, t.size, max(1, t.size // 64))
            t.reshape(-1)[idx] = RNG.choice(COEFS, idx.size)
    return c, s


def x16(shape, t, special=True):
    """Random t bits in [-10, 10] (some huge), or ordinary values with edge values among them."""
    if special:
        return mixed(t, shape, 0.02)
    v = RNG.uniform(-10, 10, shape).astype(f32)
    v[RNG.random(shape) < 0.02] *= f32(6000.0)  # f16 overflow after the add
    return store_float(v, t)


SHAPES16 = [(3, 5, 64, 0), (2, 4, 96, 0), (1, 3, 128, 0), (2, 2, 256, 0), (1, 2, 4, 0),
            (2, 3, 128, 32), (1, 4, 256, 64), (2, 2, 256, 192), (1, 2, 128, 128)]


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("R,M,K,rot", SHAPES16)
def test_rope_bf16_stream(t, R, M, K, rot):
    rk = rot or K
    bits = x16((R, M, K), t)
    c, s = tables(M, rk // 2)
    run_16(bits, t, c, s, rot)


@functools.lru_cache
def crafted(level, n=64):
    """Pairs (xn, xr, c, s) whose fused and unfused out_n differ after rounding to
    bf16 ("bf16") or, alone in its block, to bfp16 ("bfp16")."""
    rng = np.random.default_rng(11)
    N = 1 << 20
    xn, xr = (rng.integers(-127, 128, N).astype(f32) * f32(2.0 ** -6) for _ in range(2))
    a = rng.uniform(-np.pi, np.pi, N)
    c, s = np.cos(a).astype(f32), np.sin(a).astype(f32)
    fu = f32_to_bf16(r.rot_pair(xn, xr, c, s, True)[0])
    un = f32_to_bf16(r.rot_pair(xn, xr, c, s, False)[0])
    hit = fu != un
    if level == "bfp16":
        def code(b):
            v = np.zeros((N, 8), f32)
            v[:, 0] = bf16_to_f32(b)
            return encode_bfp16(v.reshape(-1), Rnd.kHalfEven).reshape(N, 9)
        hit &= (code(fu) != code(un)).any(axis=1)
    k = np.nonzero(hit)[0][:n]
    assert k.size >= 8, k.size
    return xn[k], xr[k], c[k], s[k]


def test_rope_bf16_fused_matters():
    xn, xr, cn, sn = crafted("bf16")
    M, K = len(xn), 128
    bits = x16((1, M, K), "bf16", special=False)
    bits[0, :, 0], bits[0, :, 64] = f32_to_bf16(xn), f32_to_bf16(xr)
    c, s = tables(M, 64, special=False)
    c[:, 0], s[:, 0] = cn, sn
    x = load_float(bits, "bf16")
    fu = store_float(r.rope_fp32(x, c, s, K, True), "bf16")
    un = store_float(r.rope_fp32(x, c, s, K, False), "bf16")
    assert (fu != un)[0, :, 0].all()
    assert_same(call16(bits, "bf16", c, s), fu)


SCALES = [(0.125, 0.0625), (0.1, 0.6), (0.6, 0.1), (3.0, 0.01), (0.0123, 7.0), (1.0, 1.0)]


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("si", range(len(SCALES)))
@pytest.mark.parametrize("R,M,K,rot", [(2, 3, 64, 0), (1, 4, 128, 0), (2, 2, 256, 0),
                                       (2, 3, 128, 64), (1, 2, 256, 96)])
def test_rope_fp8_stream(t, si, R, M, K, rot):
    ifm_scale, ofm_scale = (float(f32(v)) for v in SCALES[si])
    rk = rot or K
    codes = mixed("fp8", (R, M, K), 0.05)
    c, s = tables(M, rk // 2)
    run_fp8(codes, t, c, s, rot, ifm_scale, ofm_scale)


def test_rope_fp8_zero_sign():
    codes = np.full((1, 1, 64), 0x80, np.uint8)
    c = np.ones((1, 32), f32)
    s = np.full((1, 32), -0.0, f32)
    assert (run_fp8(codes, "bf16", c, s, 0, 1.0, 1.0) == 0).all()


def pack(e, m):
    """bfp16 blocks from exponents [n] and mantissas [n][8]."""
    return np.concatenate([e[:, None], m.view(np.uint8)], axis=1).reshape(-1)


def bfp16_blocks(n_blocks):
    """Random bfp16 blocks."""
    e = RNG.integers(122, 140, n_blocks).astype(np.uint8)
    m = RNG.integers(-128, 128, (n_blocks, 8)).astype(np.int8)
    return pack(e, m)


@pytest.mark.parametrize("wt", ["bf16", "f32"])
@pytest.mark.parametrize("interleave", [0, 1])
@pytest.mark.parametrize("R,M,K", [(2, 3, 128), (1, 4, 256), (2, 2, 384)])
def test_rope_bfp16_stream(wt, interleave, R, M, K):
    blk = bfp16_blocks(R * M * K // 8)
    run_bfp16(blk, R, M, K, *tables(M, K // 2), wt, interleave)


@pytest.mark.parametrize("wt", ["bf16", "f32"])
@pytest.mark.parametrize("interleave", [0, 1])
def test_rope_bfp16_group_spans(wt, interleave):
    """Block exponents 0..30 below the largest of their 64-value group, and tiny groups."""
    R, M, K = 1, 4, 256
    nb = R * M * K // 8
    e = (140 - RNG.integers(0, 31, nb)).astype(np.uint8)
    e[RNG.integers(0, nb, nb // 4)] = 141
    e[-8:] = RNG.integers(0, 12, 8)
    m = RNG.integers(-128, 128, (nb, 8)).astype(np.int8)
    blk = pack(e, m)
    run_bfp16(blk, R, M, K, *tables(M, K // 2), wt, interleave)
    assert (decode_bfp16_group(blk) != decode_bfp16(blk)).any()


@pytest.mark.parametrize("K", [128, 256])
def test_rope_bfp16_path_matters(K):
    xn, xr, cn, sn = crafted("bfp16")
    M = len(xn)
    x = np.zeros((M, K), f32)
    x[:, 0], x[:, K // 2] = xn, xr
    blk = encode_bfp16(x.reshape(-1), Rnd.kHalfEven)
    assert (decode_bfp16(blk) == x.reshape(-1)).all()
    c, s = tables(M, K // 2, special=False)
    c[:, 0], s[:, 0] = cn, sn
    fu = r.rope_bfp16_stream(blk, 1, M, K, c, s, 0, fused=True)
    un = r.rope_bfp16_stream(blk, 1, M, K, c, s, 0, fused=False)
    assert (fu.reshape(M, -1)[:, :9] != un.reshape(M, -1)[:, :9]).any(axis=1).all()
    assert_same(call_bfp16(blk, 1, M, K, c, s, NPU_F32, 0), fu if K > 128 else un)


def test_bad_args():
    z = np.zeros(256, np.uint16)
    def bf(t, K, rot, *, x=z, rows=1):
        return raw_rc("npu_rope_bf16_stream", x, t, z, z, z, I64(rows),
                  I64(1), I64(K), rot)
    assert bf(NPU_BF16, 64, 0) == 0
    assert bf(NPU_F32, 64, 0) == -1
    assert bf(NPU_BF16, 66, 0) == -1
    # partial RoPE: multiple of 32 below a 128-multiple head_dim only
    assert bf(NPU_BF16, 128, 48) == -1
    assert bf(NPU_BF16, 96, 32) == -1
    assert bf(NPU_BF16, 128, 160) == -1
    assert bf(NPU_BF16, 128, 0, rows=0) == 0
    assert bf(NPU_BF16, 128, 0, rows=-1) == -1
    assert bf(NPU_BF16, 64, 0, x=None) == -1
    assert bf(NPU_BF16, 64, 0, x=None, rows=0) == -1  # pointers are required for empty work too
    assert bf(NPU_F32, 64, 0, rows=0) == -1
    assert raw_rc("npu_rope_bf16_stream", z, NPU_BF16, z, z, z, I64(1), I64(0), I64(64), 0) == 0
    assert raw_rc("npu_rope_bf16_stream", z, NPU_BF16, z, z, z, I64(1), I64(-1), I64(64), 0) == -1
    assert raw_rc("npu_rope_bf16_stream", z, NPU_BF16, z, z, z, I64(1), I64(1), I64(0), 0) == -1
    # an element count past int64
    assert raw_rc("npu_rope_bf16_stream", z, NPU_BF16, z, z, z, I64(2**31), I64(2**31), I64(4),
                  0) == -1
    def f8(t, K, *, x=z, rot=0):
        return raw_rc("npu_rope_fp8_stream", x, z, z, z, I64(1), I64(1), I64(K),
                  t, rot, 1.0, 1.0)
    assert f8(NPU_F16, 64) == 0
    assert f8(NPU_BF16, 96) == -1
    assert f8(NPU_FP8, 64) == -1
    assert f8(NPU_BF16, 128, rot=48) == -1
    assert f8(NPU_BF16, 64, x=None) == -1
    f8e = lambda *, x=z, rows=0, seq=0: raw_rc(  # noqa: E731
        "npu_rope_fp8_stream", x, z, z, z, I64(rows), I64(seq), I64(64), NPU_BF16, 0, 1.0, 1.0)
    assert f8e() == 0
    assert f8e(x=None) == -1
    assert f8e(rows=-1) == -1
    assert f8e(rows=2**30, seq=2**28) == -1
    def b16(t, K, il, *, rot=0, c=z):
        return raw_rc("npu_rope_bfp16_stream", z, c, z, t, z, I64(1),
                  I64(1), I64(K), il, rot)
    assert b16(NPU_BF16, 128, 1) == 0
    assert b16(NPU_F16, 128, 0) == -1
    assert b16(NPU_BF16, 64, 0) == -1
    assert b16(NPU_BF16, 128, 2) == -1
    assert b16(NPU_BF16, 128, 0, rot=64) == -1
    assert b16(NPU_BF16, 128, 0, c=None) == -1
    b16e = lambda *, c=z, rows=1, seq=0: raw_rc(  # noqa: E731
        "npu_rope_bfp16_stream", z, c, z, NPU_BF16, z, I64(rows), I64(seq), I64(128), 0, 0)
    assert b16e() == 0
    assert b16e(rows=0, seq=1) == 0
    assert b16e(c=None) == -1
    assert b16e(seq=-1) == -1
    assert b16e(rows=2**30, seq=2**30) == -1


# ---- edge values, bit for bit (no NaN canonicalisation) -------------------------------


def cross(*lists):
    """Flat arrays of the full cross product of the lists."""
    g = np.meshgrid(*[np.arange(len(v)) for v in lists], indexing="ij")
    return [np.asarray(v)[i.reshape(-1)] for v, i in zip(lists, g)]


C32 = np.array(COEFS, f32)


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_rope_bf16_edge_cross(t):
    """Every combination of edge xn, xr and special cos, sin (head_dim 4: two pairs per row)."""
    xn, xr, c, s = cross(special(t), special(t), C32, C32)
    M = len(xn)
    bits = np.zeros((1, M, 4), np.uint16)
    bits[0, :, 0], bits[0, :, 2] = xn, xr
    bits[0, :, 1], bits[0, :, 3] = edge(t, M, 0), edge(t, M, 1)
    ct, st = np.zeros((M, 2), f32), np.zeros((M, 2), f32)
    ct[:, 0], st[:, 0] = c, s
    ct[:, 1], st[:, 1] = edge("f32", M, 2), edge("f32", M, 3)
    run_16(bits, t, ct, st)


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_rope_fp8_edge_cross(t):
    """Edge fp8 codes x special cos / sin, a NaN code alone in its rows of 8; then special scales
    (ofm_scale 0 gives an infinite reciprocal)."""
    fin, nan = finite("fp8"), np.array([0x7F, 0xFF], np.uint8)
    parts = [cross(a, b, C32, C32) for a, b in ((fin, fin), (fin, nan), (nan, fin), (nan, nan))]
    xn, xr, c, s = (np.concatenate([np.resize(p[k], -(-len(p[k]) // 32) * 32) for p in parts])
                    .reshape(-1, 32) for k in range(4))
    codes = np.concatenate([xn, xr], axis=1)[None]
    run_fp8(codes, t, c, s, 0, 1.0, 1.0)
    codes, c, s = codes[:, ::16], c[::16], s[::16]
    for v in COEFS:
        for scales in ((v, 0.6), (0.6, v), (v, v)):
            run_fp8(codes, t, c, s, 0, *scales)


@pytest.mark.parametrize("wt", ["bf16", "f32"])
@pytest.mark.parametrize("interleave", [0, 1])
@pytest.mark.parametrize("K", [128, 256])
def test_rope_bfp16_edge(wt, interleave, K):
    """One class of values per 64-value group, then edge blocks, with special cos / sin."""
    R, M = 2, 32
    c, s = (mixed("f32", (M, K // 2), 0.1, k) for k in range(2))
    for blk in (block_lines("bfp16", (R * M * K // 64, 64)), blocks("bfp16", R * M * K // 8)):
        run_bfp16(blk, R, M, K, c, s, wt, interleave)


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("rot", [32, 64, 96])
def test_rope_partial_edge(t, rot):
    """Edge values in the rotated prefix and in the copied tail of a partial RoPE."""
    R, M, K = 2, 6, 128
    c, s = (mixed("f32", (M, rot // 2), 0.1, k) for k in range(2))
    run_16(edge(t, (R, M, K)), t, c, s, rot)
    run_fp8(edge("fp8", (R, M, K)), t, c, s, rot, 0.5, 0.25)

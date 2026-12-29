# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""npu_mha_bf16_3strms against golden_mha.py, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_mha as gm
from golden_float_cvt import bf16_to_f32, f32_to_bf16, kFtzIn
from golden_int_round import Rnd
from npu import I64, OUT, U32, Host, call, raw_rc
from testing import same

RNG = np.random.default_rng(15194)
D = 64


def bf16(x):
    """float32 -> bf16 bits, round half to even."""
    return f32_to_bf16(np.asarray(x, np.float32), Rnd.kHalfEven, kFtzIn)


def rand(shape, lo=-1.0, hi=1.0):
    return bf16(RNG.uniform(lo, hi, shape))


def spread(shape, octaves):
    v = RNG.standard_normal(shape) * np.exp2(RNG.integers(-octaves, octaves + 1, shape))
    return bf16(v)


def f32w(x):
    return int(np.array([x], np.float32).view(np.uint32)[0])


DEFAULT_SCALE = f32w(1 / np.sqrt(D))


def check(q, k, v, sv_n, causal, start, scale=DEFAULT_SCALE):
    B, H, M, _ = q.shape
    Hk, N = k.shape[1], k.shape[2]
    got = call("npu_mha_bf16_3strms", q, k, v, OUT, I64(B), I64(H), I64(Hk), I64(M), I64(D),
               I64(N), I64(sv_n), causal, U32(start), U32(scale),
               out_nbytes=B * M * H * D * 2, out_dtype=np.uint16).reshape(B, M, H, D)
    same(got, gm.mha_bf16_3strms(q, k, v, sv_n, scale, causal, start))


def qkv(B, H, Hk, M, N, gen=rand):
    return gen((B, H, M, D)), gen((B, Hk, N, D)), gen((B, Hk, N, D))


# ---- random, both mask modes -------------------------------------------------------

@pytest.mark.parametrize("sv_n,N", [(256, 256), (128, 512), (192, 384), (128, 128), (256, 1024)])
@pytest.mark.parametrize("causal", [0, 1])
def test_random(sv_n, N, causal):
    start = N if not causal else int(RNG.integers(0, N))
    check(*qkv(1, 1, 1, 64, N), sv_n, causal, start)


@pytest.mark.parametrize("start", [1, 31, 100, 127, 128, 129, 255, 256, 300, 511, 512, 1000,
                                   65536 + 300, 70000])
def test_mask_1d(start):
    """mask_M_start inside, on and past block boundaries, and past 65535."""
    check(*qkv(1, 1, 1, 64, 512), 128, 0, start)


@pytest.mark.parametrize("start", [0, 5, 63, 64, 200, 448, 1000, 32767, 65535 - 40, 65536 + 7])
def test_causal(start):
    """Causal with a row offset; the row id wraps at 65536."""
    check(*qkv(1, 1, 1, 64, 512), 128, 1, start)


@pytest.mark.parametrize("B,H,Hk,M", [(2, 1, 1, 64), (1, 4, 2, 64), (2, 2, 1, 128), (1, 3, 3, 192)])
@pytest.mark.parametrize("causal", [0, 1])
def test_batch_heads(B, H, Hk, M, causal):
    check(*qkv(B, H, Hk, M, 256), 128, causal, 200)


# ---- constructed -------------------------------------------------------------------

def test_wide_spread():
    """Scores over many octaves: most P underflow."""
    check(*qkv(1, 1, 1, 64, 512, lambda s: spread(s, 6)), 128, 0, 512)


def test_scales():
    """Ordinary scales and the bits of every special value, on edge.lines queries."""
    q, k, v = ed.lines("bf16", (1, 1, 64, D)), rand((1, 1, 128, D)), rand((1, 1, 128, D))
    for scale in [f32w(x) for x in (8.0, 1e-3, -0.125, 1e-38, 3e38)] + (
            ed.special("f32").view(np.uint32).tolist()):
        check(q, k, v, 128, 0, 100, scale)


def test_ties_and_zero():
    """All-zero score rows, exact ties of nonzero scores, V = 0 columns."""
    q, k, v = qkv(1, 1, 1, 64, 256)
    q[0, 0, :16] = 0
    q[0, 0, 16:32] = 0x8000  # -0
    k[0, 0, 128:] = k[0, 0, :128]
    v[0, 0, :, :8] = 0
    check(q, k, v, 128, 0, 256)


def test_negative_scores_and_cancel():
    """Large +- products that cancel in one MMAC half; scores of both signs."""
    q = np.tile(bf16([256.0, -256.0, 1.0, 2.0**-7] * 16), (1, 1, 64, 1)).astype(np.uint16)
    q[0, 0, :, 2] = rand((64,))
    k, v = rand((1, 1, 256, D)), rand((1, 1, 256, D), -4, 4)
    check(q, k, v, 128, 1, 100)


def test_one_hot_v():
    """V = identity blocks: O reads out P column by column."""
    q, k, _ = qkv(1, 1, 1, 64, 256)
    v = np.zeros((1, 1, 256, D), np.uint16)
    for j in range(256):
        v[0, 0, j, j % D] = 0x3F80
    check(q, k, v, 256, 0, 256)


def test_big_values():
    """|Q|, |K| near 16: scores of hundreds, P mostly 0, l close to 1."""
    check(*qkv(1, 1, 1, 64, 256, lambda s: rand(s, -16, 16)), 128, 0, 256)


def test_jump():
    """The max rises a lot in a later block: mx_exp underflows, O and l restart."""
    q, k, v = qkv(1, 1, 1, 64, 512)
    k[0, 0, 384:] = bf16(bf16_to_f32(k[0, 0, 384:]) * 8)
    q = bf16(bf16_to_f32(q) * 4)
    check(q, k, v, 128, 0, 512)


# ---- argument checks -------------------------------------------------------------------

def mha_rc(null=None, **kw):
    x = [None if i == null else Host(np.zeros(16, np.uint16)) for i in range(4)]
    p = {**dict(B=1, H=2, Hk=1, M=64, Dh=64, N=256, sv=128, mask=0), **kw}
    return raw_rc("npu_mha_bf16_3strms", *x, I64(p["B"]), I64(p["H"]),
                  I64(p["Hk"]), I64(p["M"]), I64(p["Dh"]), I64(p["N"]), I64(p["sv"]), p["mask"],
                  U32(0), U32(0))


@pytest.mark.parametrize("bad", [
    dict(M=96), dict(Dh=128), dict(sv=64), dict(sv=512), dict(N=320), dict(N=0), dict(Hk=0),
    dict(H=3, Hk=2), dict(mask=2), dict(B=-1), dict(H=-1), dict(M=-64), dict(N=-256),
    *(dict(null=i) for i in range(4)), dict(null=0, M=0), dict(B=1 << 58, H=1),
    dict(B=1 << 50, H=1), dict(N=1 << 57)], ids=str)
def test_bad_args(bad):
    assert mha_rc(**bad) == -1


@pytest.mark.parametrize("empty", [dict(B=0), dict(H=0), dict(M=0)])
def test_empty(empty):
    """No output elements: valid, nothing launched."""
    assert mha_rc(**empty) == 0


# ---- special values, bit for bit -------------------------------------------------------

@pytest.mark.parametrize("causal", [0, 1])
def test_lines(causal):
    """A class of edge.lines per row of Q (along D), per head of K and per column of V (along the
    keys), so that every triple meets; then ordinary values with a few specials."""
    H, M, N = 16, 64, 256
    check(ed.lines("bf16", (1, H, M, D)), ed.lines("bf16", (H, N * D), k=1).reshape(1, H, N, D),
          ed.lines("bf16", (1, H, N, D), axis=2, k=2), 128, causal, 140)
    H = 8  # a NaN in K reaches every row of its head: few of them
    check(ed.mixed("bf16", (1, H, M, D), 0.002, 0), ed.mixed("bf16", (1, H, N, D), 0.0001, 1),
          ed.mixed("bf16", (1, H, N, D), 0.0002, 2), 128, causal, 140)


@pytest.mark.parametrize("start", [0, 1, 128, 65535])
@pytest.mark.parametrize("causal", [0, 1])
def test_masked_rows(start, causal):
    """mask_M_start 0 masks every column (all -inf scores)."""
    check(*qkv(1, 1, 1, 64, 384), 128, causal, start)

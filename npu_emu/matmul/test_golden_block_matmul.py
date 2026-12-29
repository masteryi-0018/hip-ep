# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The bfp16 / mx6 / mxfp4 / fp8 matmul and convolution entry points against the numpy
reference, bit for bit."""

import numpy as np
import pytest

import golden_block_matmul as gb
import golden_act as ga
from edge import BLOCK, COEFS, block_lines, blocks, coefs, edge, lines, mixed, special
from golden_block_fp import decode_bfp16, encode_bfp16, encode_mx6
from golden_float_cvt import f32_to_bf16, f32_to_f16, f32_to_fp8, kFtzIn
from golden_int_round import Rnd
from golden_mxfp4 import pack_mxfp4
from npu import (I64, NPU_BF16, NPU_BFP16, NPU_F16, NPU_F32, NPU_FP8, NPU_I8, NPU_I16, NPU_MX6,
                 NPU_MXFP4, NPU_U8, OUT, raw_rc)
from testing import ALL16, call_n, rejected
from testing import same_bytes as same

RNG = np.random.default_rng(2049)
OFM = {"bf16": NPU_BF16, "bfp16": NPU_BFP16, "mx6": NPU_MX6, "u8": NPU_U8, "f16": NPU_F16,
       "fp8": NPU_FP8, "mxfp4": NPU_MXFP4, "i8": NPU_I8, "i16": NPU_I16}


def spread(shape, oct_=8, blk=8):
    """Random values whose blocks of `blk` along the last axis span 2^+-oct_."""
    v = RNG.standard_normal(shape)
    sc = np.exp2(RNG.integers(-oct_, oct_ + 1, shape[:-1] + (-(-shape[-1] // blk),)))
    return (v * np.repeat(sc, blk, axis=-1)[..., :shape[-1]]).astype(np.float32)


def bfp16(shape, oct_=8):
    return encode_bfp16(spread(shape, oct_).reshape(-1), Rnd.kHalfEven)


def mx6(shape, oct_=6):
    return encode_mx6(spread(shape, oct_, 16).reshape(-1), Rnd.kHalfAway)


def fp8(shape, oct_=4):
    b = f32_to_fp8(spread(shape, oct_), Rnd.kHalfEven).reshape(-1)
    return np.where((b & 0x7F) == 0x7F, b ^ 1, b).astype(np.uint8)  # no NaN


def mxfp4(shape, lo=122, hi=129):
    """Random nibbles (some blocks all zero, some sparse) with scales in [lo, hi)."""
    n = int(np.prod(shape)) // 32
    keep = RNG.random((n, 32)) < RNG.choice([0.0, 0.2, 1, 1, 1], (n, 1))
    c = RNG.integers(0, 16, (n, 32)) * keep
    return pack_mxfp4(c, RNG.integers(lo, hi, n))


# ordinary values of a type, (rows, values to be summed) -> elements or packed blocks
PLAIN = {"bfp16": bfp16, "mx6": mx6, "fp8": fp8, "mxfp4": mxfp4,
         "mxfp4_wide": lambda shape: mxfp4(shape, 90, 165),
         "f16": lambda shape: half(spread(shape, 5) * 6, "f16")}


def rows(t, kind, n, r, k=0):
    """Operand k as n rows of r values of the type t to be summed along r, n x (r / block) x
    (elements of a block). kind: "plain" ordinary ones, "lines" one class of edge.lines() per row,
    "mixed" edge exponents and mantissas in any block, or about one special element per row."""
    blk = BLOCK[t[:5]][0] if t[:5] in BLOCK else 1
    if kind == "plain":
        x = PLAIN[t]((n, r))
    elif blk > 1:
        x = block_lines(t, (n, r), -1, k) if kind == "lines" else blocks(t, n * r // blk, k)
    else:
        x = lines(t, (n, r), -1, k) if kind == "lines" else mixed(t, (n, r), 1 / r, k)
    return x.reshape(n, r // blk, -1)


def columns(t, kind, r, n, k=1):
    """Operand k with n channels of r values to be summed, an r x n grid of elements or blocks."""
    return rows(t, kind, n, r, k).swapaxes(0, 1).reshape(-1)


def gemm_operands(t, kind, m, k, n):
    return rows(t, kind, m, k).reshape(-1), columns(t, kind, k, n)


def edge_geom(geom):
    """The geometry for the edge kinds: 64 output channels at least and an image of 16 groups of
    columns, one line each, that hold a whole window; one output row."""
    _, _, ci, kh, kw, co, s, *sv = geom
    return kh, 16 * (-(-kw // s) * s), ci, kh, kw, max(co, 64), s, *sv


def geometries(plain, edge_geoms):
    """(kind, geometry): the ordinary ones, the lines, and the first of these mixed."""
    return pytest.mark.parametrize("kind,geom", [("plain", g) for g in plain] +
                                   [("lines", edge_geom(g)) for g in edge_geoms] +
                                   [("mixed", edge_geom(edge_geoms[0]))])


def conv_operands(t, kind, geom, wts_t=None):
    """ifm of the type t and weights."""
    h, w, ci, kh, kw, co = geom[:6]
    wts = columns(wts_t or t, kind, kh * kw * ci, co)
    if kind == "plain":
        return rows(t, kind, h * w, ci).reshape(-1), wts
    x = rows(t, kind, 16, h * (w // 16) * ci)
    return x.reshape(16, h, w // 16, -1).swapaxes(0, 1).reshape(-1), wts


def residual(t, kind, shape, k=2):
    """ifm2 of a convolution: a pixel is a line; one value per channel or pixel is a coefficient."""
    if kind == "plain":
        return fp8(shape) if t == "fp8" else half(spread(shape, 4, shape[-1]) * 10, t)
    if shape[:2] == (1, 1):
        return coefs(shape[-1], 1, t)
    if shape[-1] == 1:
        return mixed(t, shape, 0.2, k)
    return rows(t, kind, shape[0] * shape[1], shape[2], k).reshape(-1)


def pack_w(v):
    """Float weights (K, N) as a K/8 x N grid of bfp16 blocks along K."""
    k, n = v.shape
    g = np.ascontiguousarray(v.reshape(k // 8, 8, n).swapaxes(-1, -2)).reshape(-1)
    return encode_bfp16(g, Rnd.kHalfEven)


def out_bytes(ofm, n):
    return {"bf16": 2 * n, "f16": 2 * n, "fp8": n, "u8": n, "bfp16": n // 8 * 9,
            "mx6": n // 16 * 12, "mxfp4": n // 32 * 17, "i8": n, "i16": 2 * n}[ofm]


def half(v, t):
    """bf16 / f16 (t) codes of fp32 values, flat."""
    return (f32_to_f16 if t == "f16" else f32_to_bf16)(v, Rnd.kHalfEven).reshape(-1)


def bias_values(n):
    return (RNG.standard_normal(n) * 30).astype(np.float32)


CONV_MODEL = {"bfp16": gb.conv_bfp16, "mx6": gb.conv_mx6}


def check(name, *args, want, nbytes, valid=True):
    """Bytes of the entry against the model, or -1 for an argument set the kernel cannot take."""
    if not valid:
        assert rejected(name, *args, nbytes=nbytes), name
        return
    same(call_n(name, *args, n=nbytes, dt=np.uint8), want())


def gemm_bfp16_ok(ofm, transpose, narrow, act, k, sv_k):
    """The kernel rules of npu_gemm_bfp16 (activation needs narrow and a non-bf16 output;
    transpose: no ReLU / ReLU6 / LeakyReLU, no bf16 output)."""
    return ((act == 0 or (narrow and ofm != "bf16")) and
            not (transpose and (act in (1, 2, 3) or ofm == "bf16")) and
            not (ofm == "u8" and (not narrow or act)) and
            (sv_k == 0 or (act == 6 and sv_k % 64 == 0 and k % sv_k == 0)))


def run_gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, narrow, act, alpha, q=(0.0, 0.0), sv_k=0):
    check("npu_gemm_bfp16", a, b, bias, OUT, OFM[ofm], I64(m), I64(k), I64(n), transpose,
          float(q[0]), float(q[1]), narrow, act, float(alpha), I64(sv_k),
          nbytes=out_bytes(ofm, m * n), valid=gemm_bfp16_ok(ofm, transpose, narrow, act, k, sv_k),
          want=lambda: gb.gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, *q, narrow, act, alpha,
                                     sv_k))


@pytest.mark.parametrize("kind,mkn", [
    ("plain", (8, 64, 16)), ("plain", (5, 192, 24)), ("plain", (16, 128, 64)),
    ("lines", (16, 64, 64)), ("lines", (24, 192, 32)), ("mixed", (16, 64, 64))])
@pytest.mark.parametrize("narrow,act", [(0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
                                        (1, 6), (1, 7)])
@pytest.mark.parametrize("ofm", ["bf16", "bfp16"])
@pytest.mark.parametrize("transpose", [0, 1])
def test_gemm_bfp16(kind, mkn, narrow, act, ofm, transpose):
    m, k, n = mkn
    if ofm == "bfp16" and (m if transpose else n) % 8:
        pytest.skip("bfp16 output blocks of 8")
    a, b = gemm_operands("bfp16", kind, m, k, n)
    bias = bias_values(n) if kind == "plain" else coefs(n)
    run_gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, narrow, act, 0.15625)


@pytest.mark.parametrize("fmt", ["bfp16", "mx6"])
def test_lrelu_alpha(fmt):
    """Special alphas, in the gemm and in the convolution."""
    m, k, n = 16, 128, 64
    a, b = gemm_operands(fmt, "lines", m, k, n)
    bias = coefs(n)
    for alpha in COEFS:
        if fmt == "bfp16":
            run_gemm_bfp16(a, b, bias, fmt, m, k, n, 0, 1, 3, alpha)
        else:
            run_gemm_mx6(a, b, bias, fmt, m, k, n, 1, 3, alpha)
        run_conv_block(fmt, a, b, bias, fmt, (1, m, k, 1, 1, n, 1, 1, k), 1, 3, alpha)


def act_operands(m, k, n):
    """Operands whose GEMM lands in [-8, 8]."""
    a = encode_bfp16((RNG.standard_normal((m, k)) * 0.5).astype(np.float32).reshape(-1), Rnd.kHalfEven)
    return a, pack_w((RNG.standard_normal((k, n)) * 0.5 / np.sqrt(k / 16)).astype(np.float32))


@pytest.mark.parametrize("act", [4, 5, 6, 7], ids=["sigmoid", "silu", "gelu", "tanh"])
@pytest.mark.parametrize("ofm", ["bf16", "bfp16"])
@pytest.mark.parametrize("transpose", [0, 1])
def test_gemm_bfp16_core_act(act, ofm, transpose):
    m, k, n = 16, 192, 64
    a, b = act_operands(m, k, n)
    bias = RNG.uniform(-2, 2, n).astype(np.float32)
    run_gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, 1, act, 0.0)


@pytest.mark.parametrize("sv_k", [64, 192, 384])
@pytest.mark.parametrize("ofm", ["bf16", "bfp16"])
@pytest.mark.parametrize("transpose", [0, 1])
def test_gemm_bfp16_gelu_direct(sv_k, ofm, transpose):
    """The GELU-only build does not round to bf16 before the bfp16 encoding."""
    m, k, n = 72, 384, 128
    a, b = act_operands(m, k, n)
    bias = RNG.uniform(-2, 2, n).astype(np.float32)
    run_gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, 1, 6, 0.0, sv_k=sv_k)
    run_gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, 1, 5, 0.0, sv_k=sv_k)   # rejected
    if ofm == "bfp16":
        direct, shared = (gb.gemm_bfp16(a, b, bias, ofm, m, k, n, transpose, 0, 0, 1, 6, 0.0, s)
                          for s in (sv_k, 0))
        assert (direct != shared).any()


@pytest.mark.parametrize("sv_k,first", [(192, 0), (256, 16), (320, 16), (384, 32), (448, 32)])
@pytest.mark.parametrize("transpose", [0, 1])
@pytest.mark.parametrize("edges", [0, 1])
def test_gemm_bfp16_gelu_overlap(sv_k, first, transpose, edges):
    """Values where the exponential exceeds 0.5 show which rows of a tile take the max form: the
    `first` rows of every tile but the last. A = 0, so the output is GELU(bias)."""
    m, n = 136, 192
    a = np.zeros((m * sv_k // 8, 9), np.uint8)
    b = np.zeros((sv_k // 8 * n, 9), np.uint8)
    x = RNG.integers(0x3000, 0x3A00, n) | RNG.integers(0, 2, n) << 15
    bias = (x.astype(np.uint32) << 16).view(np.float32)
    if edges:
        bias[::3] = np.resize(special("f32"), n // 3)
    run_gemm_bfp16(a, b, bias, "bfp16", m, sv_k, n, transpose, 1, 6, 0.0, sv_k=sv_k)
    if edges or transpose:
        return
    want, plain = (gb.gemm_bfp16(a, b, bias, "bfp16", m, sv_k, n, 0, 0, 0, 1, 6, 0.0, s)
                   .reshape(m, n // 64, -1) for s in (sv_k, 64))
    diff = (want != plain).any(axis=2)
    r = np.arange(m)[:, None]
    last = (r >= 128) & (np.arange(3) == 2)
    assert (diff == ((r % 64 < first) & ~last)).all()


# bf16 inputs whose Sigmoid / SiLU / Tanh lands exactly half-way between two bf16 values
CORE_TIES = {4: [0x3C08, 0x3D8A, 0x3D8B, 0x3DC7, 0x3DC8, 0x3E41, 0x3E80, 0x3E90],
             5: [0xBE00], 7: [0x3CFA, 0x3CFB, 0x3CFC, 0x3CFD, 0x3CFE, 0x3D06, 0x3D07, 0x3D0E]}


@pytest.mark.parametrize("act", [4, 5, 7], ids=["sigmoid", "silu", "tanh"])
def test_gemm_bfp16_core_act_ties(act):
    """A = B = 0, bias set to inputs whose activation is a bf16 tie: half away."""
    m, k = 8, 64
    x = np.array(CORE_TIES[act] * 8, np.uint32)[:64]
    n = x.size
    bias = (x << 16).view(np.float32)
    a = encode_bfp16(np.zeros(m * k, np.float32), Rnd.kHalfEven)
    b = pack_w(np.zeros((k, n), np.float32))
    core = (ga.hw_silu_f32(bias) if act == 5 else
            ga.hw_sigtanh_f32(bias, act == 7, ga.SIGTANH_K0, *((ga.TANH_K1, ga.TANH_K2) if act == 7
                                                               else (ga.SIGMOID_K1, ga.SIGMOID_K2))))
    away, even = (f32_to_bf16(core, r, kFtzIn) for r in (Rnd.kHalfAway, Rnd.kHalfEven))
    assert np.all(away != even)                           # every value is a tie
    run_gemm_bfp16(a, b, bias, "bfp16", m, k, n, 0, 1, act, 0.0)


def run_gelu_mul(a, bg, bu, big, biu, m, k, n, act):
    check("npu_gemm_gelu_mul_bfp16", a, bg, bu, big, biu, OUT, I64(m), I64(k), I64(n), act,
          nbytes=out_bytes("bfp16", m * n),
          want=lambda: gb.gemm_gelu_mul_bfp16(a, bg, bu, big, biu, m, k, n, act))


@pytest.mark.parametrize("kind", ["plain", "lines", "mixed"])
@pytest.mark.parametrize("act", [0, 5, 6, 7], ids=["bypass", "silu", "gelu", "tanh"])
@pytest.mark.parametrize("bias", [0, 1])
def test_gemm_gelu_mul_bfp16(kind, act, bias):
    m, k, n = 16, 64 if kind == "mixed" else 128, 64
    if kind == "plain":
        (a, bg), (_, bu) = act_operands(m, k, n), act_operands(m, k, n)
    else:
        (a, bg), bu = gemm_operands("bfp16", kind, m, k, n), columns("bfp16", kind, k, n, 2)
    run_gelu_mul(a, bg, bu, *((coefs(n), coefs(n, 1)) if bias else (None, None)), m, k, n, act)


ELTWISE = [  # m, k, n, ifm2, m2, sv_k, is_mul
    (16, 192, 128, "bf16", 16, 192, 0), (16, 192, 64, "bf16", 1, 192, 0),
    (16, 192, 128, "bfp16", 16, 128, 0), (16, 128, 128, "bfp16", 16, 64, 0),
    (16, 256, 64, "bfp16", 1, 128, 0), (70, 128, 128, "bfp16", 70, 128, 0),
    (16, 192, 64, "bf16", 16, 64, 1), (16, 64, 64, "bf16", 1, 64, 1)]


def run_eltwise(a, b, bias_v, ifm2, it, ofm, m, k, n, m2, sv_k, is_mul):
    if is_mul:
        want = gb.gemm_mul_bfp16(a, ifm2, b, bias_v, ofm, m, k, n, m2)
        got = call_n("npu_gemm_mul_bfp16", a, ifm2, b, bias_v, OUT, OFM[ofm], I64(m), I64(k), I64(n),
                     I64(m2), n=out_bytes(ofm, m * n), dt=np.uint8)
    else:
        want = gb.gemm_add_bfp16(a, ifm2, it, b, bias_v, ofm, m, k, n, m2, sv_k)
        got = call_n("npu_gemm_add_bfp16", a, ifm2, OFM[it], b, bias_v, OUT, OFM[ofm], I64(m), I64(k),
                     I64(n), I64(m2), I64(sv_k), n=out_bytes(ofm, m * n), dt=np.uint8)
    same(got, want)


@pytest.mark.parametrize("kind", ["plain", "lines", "mixed"])
@pytest.mark.parametrize("case", ELTWISE)
@pytest.mark.parametrize("bias", [0, 1])
@pytest.mark.parametrize("ofm", ["bf16", "bfp16"])
def test_gemm_eltwise_bfp16(kind, case, bias, ofm):
    m, k, n, it, m2, sv_k, is_mul = case
    a, b = gemm_operands("bfp16", kind, m, k, n)
    bias_v = None if not bias else bias_values(n) if kind == "plain" else coefs(n)
    if kind == "plain":
        ifm2 = bfp16((m2, n), 12) if it == "bfp16" else half(spread((m2, n), 6) * 100, "bf16")
    elif m2 == 1:
        ifm2 = coefs(n, 1, "bf16") if it == "bf16" else blocks("bfp16", n // 8, 2)
    else:
        ifm2 = rows(it, kind, m2, n, 2).reshape(-1)
    run_eltwise(a, b, bias_v, ifm2, it, ofm, m, k, n, m2, sv_k, is_mul)


CONV = [  # h, w, ci, kh, kw, co, stride, kh_sv, ci_sv
    (4, 6, 64, 3, 3, 64, 1, 3, 64), (5, 9, 128, 3, 3, 64, 1, 1, 64),
    (4, 9, 128, 1, 3, 128, 2, 1, 128), (6, 6, 192, 2, 2, 64, 1, 1, 64),
    (5, 7, 64, 3, 3, 64, 2, 3, 64)]


def run_conv_block(fmt, ifm, wts, bias, ofm, geom, narrow, act, alpha):
    h, w, ci, kh, kw, co, s, kh_sv, ci_sv = geom
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    check(f"npu_conv_{fmt}", ifm, wts, bias, OUT, OFM[ofm], I64(h), I64(w), I64(ci), I64(kh),
          I64(kw), I64(co), s, s, I64(kh_sv), I64(ci_sv), narrow, act, float(alpha),
          nbytes=out_bytes(ofm, ho * wo * co), valid=act == 0 or (narrow and ofm != "bf16"),
          want=lambda: CONV_MODEL[fmt](ifm, wts, bias, ofm, h, w, ci, kh, kw, co, s, s, kh_sv,
                                       ci_sv, narrow, act, alpha))


@geometries(CONV, CONV)
@pytest.mark.parametrize("narrow,act", [(0, 0), (1, 1), (1, 2), (1, 3)])
@pytest.mark.parametrize("ofm", ["bf16", "bfp16"])
def test_conv_bfp16(kind, geom, narrow, act, ofm):
    bias = bias_values(geom[5]) if kind == "plain" else coefs(geom[5])
    run_conv_block("bfp16", *conv_operands("bfp16", kind, geom), bias, ofm, geom, narrow, act,
                   0.15625)


def run_conv_add_bfp16(operands, ifm2, b, ofm, geom, shp):
    ifm, wts = operands
    h, w, ci, kh, kw, co, s, kh_sv, ci_sv = geom
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    dims = (I64(h), I64(w), I64(ci), I64(kh), I64(kw), I64(co), *map(I64, shp), s, s, I64(kh_sv),
            I64(ci_sv))
    nb = out_bytes(ofm, ho * wo * co)
    want = gb.conv_add_bfp16(ifm, ifm2, wts, b, ofm, h, w, ci, kh, kw, co, *shp, s, s, kh_sv, ci_sv)
    same(call_n("npu_conv_add_bfp16", ifm, ifm2, wts, b, OUT, OFM[ofm], *dims, n=nb, dt=np.uint8),
         want)
    assert rejected("npu_conv_add_bfp16", ifm, None, wts, b, OUT, OFM[ofm], *dims, nbytes=nb)


def conv_add_shape(geom, bshape):
    h, w, ci, kh, kw, co, s = geom[:7]
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    return {"full": (ho, wo, co), "chan": (1, 1, co), "pixel": (ho, wo, 1)}[bshape]


@geometries(CONV[:3], CONV[:3])
@pytest.mark.parametrize("bshape", ["full", "chan", "pixel"])
@pytest.mark.parametrize("bias", [0, 1])
@pytest.mark.parametrize("ofm", ["bf16", "bfp16"])
def test_conv_add_bfp16(kind, geom, bshape, bias, ofm):
    co, shp = geom[5], conv_add_shape(geom, bshape)
    b = None if not bias else bias_values(co) if kind == "plain" else coefs(co)
    run_conv_add_bfp16(conv_operands("bfp16", kind, geom), residual("bf16", kind, shp), b, ofm, geom,
                       shp)


def run_gemm_mx6(a, b, bias, ofm, m, k, n, narrow, act, alpha):
    check("npu_gemm_mx6", a, b, bias, OUT, OFM[ofm], I64(m), I64(k), I64(n), narrow, act,
          float(alpha), nbytes=out_bytes(ofm, m * n), valid=act == 0 or (narrow and ofm != "bf16"),
          want=lambda: gb.gemm_mx6(a, b, bias, ofm, m, k, n, narrow, act, alpha))


@pytest.mark.parametrize("kind,mkn", [
    ("plain", (4, 128, 32)), ("plain", (3, 384, 16)), ("lines", (16, 128, 64)),
    ("lines", (16, 384, 32)), ("mixed", (16, 128, 64))])
@pytest.mark.parametrize("narrow,act", [(0, 0), (1, 0), (1, 1), (1, 2), (1, 3)])
@pytest.mark.parametrize("ofm", ["bf16", "mx6"])
def test_gemm_mx6(kind, mkn, narrow, act, ofm):
    m, k, n = mkn
    bias = bias_values(n) if kind == "plain" else coefs(n)
    run_gemm_mx6(*gemm_operands("mx6", kind, m, k, n), bias, ofm, m, k, n, narrow, act, 0.15625)


MCONV = [(4, 6, 128, 3, 3, 64, 1, 3, 128), (4, 9, 256, 1, 3, 64, 2, 1, 128),
         (4, 5, 256, 2, 2, 128, 1, 1, 256)]


@geometries(MCONV, MCONV[:2])
@pytest.mark.parametrize("narrow,act", [(0, 0), (1, 1), (1, 3)])
@pytest.mark.parametrize("ofm", ["bf16", "mx6"])
def test_conv_mx6(kind, geom, narrow, act, ofm):
    bias = bias_values(geom[5]) if kind == "plain" else coefs(geom[5])
    run_conv_block("mx6", *conv_operands("mx6", kind, geom), bias, ofm, geom, narrow, act, 0.15625)


def coeffs(n, kind="plain"):
    """c0 and c2."""
    if kind != "plain":
        return coefs(n), coefs(n, 1)
    return (RNG.standard_normal(n) * 0.3).astype(np.float32), np.exp2(RNG.uniform(-6, 2, n)).astype(np.float32)


def run_gemm_fp8(a, a_type, b, c0, c2, ofm, m, k, n, qm=0.0):
    want = gb.gemm_fp8(a, a_type, b, c0, c2, ofm, m, k, n, qm)
    got = call_n("npu_gemm_fp8", a, OFM[a_type], b, c0, c2, OUT, OFM[ofm], I64(m), I64(k), I64(n),
                 float(qm), n=out_bytes(ofm, m * n), dt=np.uint8)
    same(got, want)


@pytest.mark.parametrize("kind,mkn", [
    ("plain", (8, 64, 16)), ("plain", (5, 100, 24)), ("plain", (16, 448, 64)),
    ("lines", (16, 64, 64)), ("lines", (16, 100, 64)), ("mixed", (16, 100, 64))])
@pytest.mark.parametrize("ofm", ["fp8", "f16", "bf16"])
def test_gemm_fp8(kind, mkn, ofm):
    m, k, n = mkn
    a, b = gemm_operands("fp8", kind, m, k, n)
    run_gemm_fp8(a, "fp8", b, *coeffs(n, kind), ofm, m, k, n)


# reciprocal scales of the f16 -> E4M3 narrowing: special ones, 0 and infinity after the f16 rounding
RECIP = [*COEFS, 1e-8, 7e4, 1.0 / 0.37]


def f16_bits(x):
    with np.errstate(all="ignore"):
        return int(f32_to_f16(np.float32(x), Rnd.kHalfEven))


def test_narrow_f16():
    """The narrowing alone, a sum of one value: every f16 code for one scale, edge values for the
    others, in the gemm, the convolution and the depthwise convolution."""
    one, ones, zeros = np.uint8([0x38]), np.ones(64, np.float32), np.zeros(64, np.float32)
    for r in RECIP:
        x = ALL16 if r == RECIP[-1] else edge("f16", 4096)
        n = x.size
        run_gemm_fp8(x, "f16", one, zeros[:1], ones[:1], "f16", n, 1, 1, float(np.float32(r)))
        eye = np.where(np.eye(8), 0x38, 0).astype(np.uint8).reshape(-1)
        run_conv_fp8(x, "f16", eye, zeros[:8], ones[:8], None, "f16",
                     (32, n // 256, 8, 1, 1, 8, 1, 1, 8, 8), f16_bits(r), 0, FACT[0])
        run_depthwise_fp8(x, np.full(64, 0x38, np.uint8), zeros, ones, "f16", 1, 1, 1, 0, 0.0, 0.0,
                          f16_bits(r), (4, n // 256))


@pytest.mark.parametrize("kind,mkn", [("plain", (8, 64, 16)), ("plain", (5, 100, 24)),
                                      ("lines", (16, 100, 64)), ("mixed", (16, 100, 64))])
@pytest.mark.parametrize("ofm", ["fp8", "bf16"])
@pytest.mark.parametrize("qm", [1.0 / 0.37, 3.0, 1e3])
def test_gemm_fp8_f16_input(kind, mkn, ofm, qm):
    """f16 activations narrowed to E4M3 on load: the multiplier rounded to f16, the +-448 clamp
    and the E4M3 rounding all show."""
    m, k, n = mkn
    x16, b = rows("f16", kind, m, k).reshape(-1), columns("fp8", kind, k, n)
    assert kind == "mixed" or np.any(gb._quantize_f16_fp8(x16, qm) == 0x7E)   # the clamp
    run_gemm_fp8(x16, "f16", b, *coeffs(n, kind), ofm, m, k, n, qm)


FCONV = [  # h, w, ci, kh, kw, co, stride, kh_sv, ci_sv, co_sv
    (4, 6, 64, 3, 3, 16, 1, 3, 64, 16), (5, 9, 16, 3, 3, 32, 1, 1, 16, 32),
    (4, 9, 128, 1, 3, 64, 2, 1, 64, 64), (5, 7, 8, 3, 3, 8, 1, 3, 8, 8)]
# the words of one activation (coeff0, coeff1, relu6_max); the others are set to values that
# would show if read
FACT = {0: (5.0, 6.0, 7.0), 1: (5.0, 6.0, 7.0), 2: (5.0, 6.0, 2.5), 3: (0.3, 6.0, 7.0),
        8: (-1.5, 2.25, 7.0), 9: (5.0, 6.0, 7.0)}


def run_conv_fp8(ifm, ifm_type, wts, c0, c2, slope, ofm, geom, r16, act, words):
    h, w, ci, kh, kw, co, s, kh_sv, ci_sv, co_sv = geom
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    want = gb.conv_fp8(ifm, ifm_type, wts, c0, c2, slope, ofm, h, w, ci, kh, kw, co, s, s, kh_sv,
                       ci_sv, co_sv, r16, act, *words)
    got = call_n("npu_conv_fp8", ifm, OFM[ifm_type], wts, c0, c2, slope, OUT, OFM[ofm], I64(h),
                 I64(w), I64(ci), I64(kh), I64(kw), I64(co), s, s, I64(kh_sv), I64(ci_sv),
                 I64(co_sv), r16, act, *(float(v) for v in words),
                 n=out_bytes(ofm, ho * wo * co), dt=np.uint8)
    same(got, want)


@geometries(FCONV, FCONV)
@pytest.mark.parametrize("act", [0, 1, 2, 3, 8, 9])
@pytest.mark.parametrize("ofm", ["fp8", "f16", "bf16"])
def test_conv_fp8(kind, geom, act, ofm):
    co = geom[5]
    ifm, wts = conv_operands("fp8", kind, geom)
    c0, c2 = coeffs(co, kind)
    slope = (RNG.standard_normal(co) * 0.5).astype(np.float32)
    if act == 9 and kind != "plain":   # the slopes special alone and with c2
        c0, slope = coeffs(co)[0], coefs(co)
    run_conv_fp8(ifm, "fp8", wts, c0, c2, slope, ofm, geom, 0, act, FACT[act])


@pytest.mark.parametrize("ofm", ["fp8", "f16"])
def test_conv_fp8_act_coeffs(ofm):
    """Special coefficients; the words the activation does not read would show."""
    geom = (1, 16, 64, 1, 1, 64, 1, 1, 64, 64)
    ifm, wts = conv_operands("fp8", "lines", geom)
    c0, c2 = coeffs(64, "lines")
    for c in COEFS:
        for act, words in ((2, (5.0, 6.0, c)), (3, (c, 6.0, 7.0)), (8, (c, 2.25, 7.0)),
                           (8, (-1.5, c, 7.0)), (8, (c, c, 7.0))):
            run_conv_fp8(ifm, "fp8", wts, c0, c2, None, ofm, geom, 0, act, words)


def run_conv_add_fp8(operands, ifm2, it, c0, c2, ofm, geom, shp, coeff):
    ifm, wts = operands
    h, w, ci, kh, kw, co, s, kh_sv, ci_sv, co_sv = geom
    ho, wo = (h - kh) // s + 1, (w - kw) // s + 1
    dims = (I64(h), I64(w), I64(ci), I64(kh), I64(kw), I64(co), *map(I64, shp), s, s, I64(kh_sv),
            I64(ci_sv), I64(co_sv), float(coeff))
    want = gb.conv_add_fp8(ifm, ifm2, it, wts, c0, c2, ofm, h, w, ci, kh, kw, co, *shp, s, s,
                           kh_sv, ci_sv, co_sv, np.float32(coeff))
    nb = out_bytes(ofm, ho * wo * co)
    same(call_n("npu_conv_add_fp8", ifm, ifm2, OFM[it], wts, c0, c2, OUT, OFM[ofm], *dims, n=nb,
                dt=np.uint8), want)
    assert rejected("npu_conv_add_fp8", ifm, None, OFM[it], wts, c0, c2, OUT, OFM[ofm], *dims,
                    nbytes=nb)


@geometries(FCONV[:3], FCONV[:3])
@pytest.mark.parametrize("it", ["fp8", "bf16", "f16"])
@pytest.mark.parametrize("bshape", ["full", "chan"])
@pytest.mark.parametrize("ofm", ["fp8", "f16"])
def test_conv_add_fp8(kind, geom, it, bshape, ofm):
    shp = conv_add_shape(geom, bshape)
    run_conv_add_fp8(conv_operands("fp8", kind, geom), residual(it, kind, shp), it,
                     *coeffs(geom[5], kind), ofm, geom, shp, 0.7)


@pytest.mark.parametrize("it", ["fp8", "bf16", "f16"])
def test_conv_add_fp8_coeff(it):
    geom = (1, 16, 64, 1, 1, 64, 1, 1, 64, 64)
    ops, ifm2 = conv_operands("fp8", "lines", geom), residual(it, "lines", (1, 16, 64))
    for c in COEFS:
        run_conv_add_fp8(ops, ifm2, it, *coeffs(64, "lines"), "f16", geom, (1, 16, 64), c)


def run_depthwise_fp8(ifm, wts, c0, c2, ofm, kh, kw, s, act, alpha, relu6_max, r16=None,
                      out=(4, 5)):
    """r16: the bits of the reciprocal scale of an f16 ifm; out: Ho x Wo."""
    it, r16 = ("fp8", 0) if r16 is None else ("f16", r16)
    ho, wo = out
    h, w = (ho - 1) * s + kh, (wo - 1) * s + kw
    c = ifm.size // (h * w)
    want = gb.depthwise_conv_fp8(ifm, it, wts, c0, c2, ofm, h, w, c, kh, kw, s, s, r16, act, alpha,
                                 relu6_max)
    got = call_n("npu_depthwise_conv_fp8", ifm, OFM[it], wts, c0, c2, OUT, OFM[ofm], I64(h), I64(w),
                 I64(c), I64(kh), I64(kw), s, s, r16, act, float(alpha), float(relu6_max),
                 n=out_bytes(ofm, ho * wo * c), dt=np.uint8)
    same(got, want)


def depthwise_operands(kind, kh, kw, s, t="fp8"):
    """ifm of the type t (4 x 5 outputs), weights, c0 and c2; the window is summed, so that every
    channel is a line: 256 of them hold every pair of classes."""
    c = 64 if kind == "plain" else 256
    return (columns(t, kind, (3 * s + kh) * (4 * s + kw), c, 0), columns("fp8", kind, kh * kw, c),
            *coeffs(c, kind))


@pytest.mark.parametrize("kind,kk,s", [
    ("plain", (3, 3), 1), ("plain", (3, 3), 2), ("plain", (7, 7), 1), ("plain", (1, 1), 1),
    ("lines", (3, 3), 1), ("lines", (3, 3), 2), ("lines", (1, 1), 1), ("mixed", (3, 3), 1)])
@pytest.mark.parametrize("act", [0, 1, 2, 3])
@pytest.mark.parametrize("ofm", ["fp8", "f16", "bf16"])
def test_depthwise_fp8(kind, kk, s, act, ofm):
    alpha, relu6_max = (0.3, 7.0) if act == 3 else (5.0, 2.5)
    run_depthwise_fp8(*depthwise_operands(kind, *kk, s), ofm, *kk, s, act, alpha, relu6_max)


@pytest.mark.parametrize("ofm", ["fp8", "f16", "bf16"])
def test_depthwise_fp8_act_coeffs(ofm):
    ops = depthwise_operands("lines", 2, 2, 1)
    for c in COEFS:
        run_depthwise_fp8(*ops, ofm, 2, 2, 1, 2, 5.0, c)
        run_depthwise_fp8(*ops, ofm, 2, 2, 1, 3, c, 7.0)


@pytest.mark.parametrize("kind,s", [("plain", 1), ("plain", 2), ("lines", 1), ("mixed", 1)])
@pytest.mark.parametrize("ofm", ["fp8", "f16"])
def test_depthwise_fp8_f16_input(kind, s, ofm):
    """f16 activations are narrowed with one rounding, half to even, unlike in the convolution."""
    x16, *rest = depthwise_operands(kind, 3, 3, s, "f16")
    r16 = f16_bits(1.0 / 0.37)
    q = gb._quantize_f16_fp8(x16, np.float16(1.0 / 0.37))
    assert np.any(q == 0x7E) and np.any(q != gb._narrow_f16_fp8(x16, r16))
    run_depthwise_fp8(x16, *rest, ofm, 3, 3, s, 0, 0.0, 0.0, r16)


@pytest.mark.parametrize("sv_k", [128, 64])
def test_gemm_add_bfp16_e_block_order(sv_k):
    """ifm2 ~ -(A @ B), so the output depends on where the ifm2 MMAC enters."""
    m, k, n = 70, 256, 128
    a = bfp16((m, k), 12)
    b = pack_w(spread((n, k), 12).T)
    bv = decode_bfp16(b).reshape(k // 8, n, 8).transpose(0, 2, 1).reshape(k, n)  # the grid as K x N
    ab = decode_bfp16(a).reshape(m, k).astype(np.float64) @ bv.astype(np.float64)
    ifm2 = encode_bfp16((-ab * (1 + RNG.uniform(-1e-3, 1e-3, ab.shape))).astype(np.float32).reshape(-1), Rnd.kHalfEven)
    want = gb.gemm_add_bfp16(a, ifm2, "bfp16", b, None, "bf16", m, k, n, m, sv_k)
    for other in ("early", "late"):  # the data must tell the orders apart
        alt = gb._gemm_eltwise_bfp16(a, b, None, ifm2, True, m, m, k, n,
                                     64 if other == "early" else 10 ** 9, 0, "bf16",
                                     sv_mn=0 if other == "late" else 64)
        if not (other == "early" and sv_k == 64):
            assert np.any(alt != want), other
    got = call_n("npu_gemm_add_bfp16", a, ifm2, NPU_BFP16, b, None, OUT, NPU_BF16, I64(m), I64(k),
                 I64(n), I64(m), I64(sv_k), n=out_bytes("bf16", m * n), dt=np.uint8)
    same(got, want)


TIE_ALPHA = float(np.uint32(0x3E208000).view(np.float32))   # halfway between two bf16
AWAY_ALPHA = float(np.uint32(0x3E210000).view(np.float32))  # the tie rounded away


@pytest.mark.parametrize("fmt", ["bfp16", "mx6"])
def test_gemm_lrelu_alpha_tie(fmt):
    """The alpha is cast to bf16 half to even."""
    m, k, n = (64, 64, 64) if fmt == "bfp16" else (64, 128, 64)
    a, b = gemm_operands(fmt, "plain", m, k, n)
    bias = bias_values(n)

    def gold(alpha):
        if fmt == "bfp16":
            return gb.gemm_bfp16(a, b, bias, fmt, m, k, n, 0, 0.0, 0.0, 1, 3, alpha)
        return gb.gemm_mx6(a, b, bias, fmt, m, k, n, 1, 3, alpha)

    assert (gold(TIE_ALPHA) != gold(AWAY_ALPHA)).any()
    if fmt == "bfp16":
        run_gemm_bfp16(a, b, bias, fmt, m, k, n, 0, 1, 3, TIE_ALPHA)
    else:
        run_gemm_mx6(a, b, bias, fmt, m, k, n, 1, 3, TIE_ALPHA)


@pytest.mark.parametrize("fmt", ["bfp16", "mx6"])
def test_conv_lrelu_alpha_tie(fmt):
    geom = CONV[0] if fmt == "bfp16" else MCONV[0]
    h, w, ci, kh, kw, co, s, kh_sv, ci_sv = geom
    ifm, wts = conv_operands(fmt, "plain", geom)
    bias = bias_values(co)

    def gold(alpha):
        return CONV_MODEL[fmt](ifm, wts, bias, fmt, h, w, ci, kh, kw, co, s, s, kh_sv, ci_sv, 1, 3,
                               alpha)

    if fmt == "bfp16":  # the 4-bit mx6 mantissas hide the last bf16 bit of the alpha
        assert (gold(TIE_ALPHA) != gold(AWAY_ALPHA)).any()
    run_conv_block(fmt, ifm, wts, bias, fmt, geom, 1, 3, TIE_ALPHA)


@pytest.mark.parametrize("mkn", [(8, 64, 16), (5, 192, 24)])
@pytest.mark.parametrize("transpose", [0, 1])
def test_gemm_bfp16_u8(mkn, transpose):
    """The uint8 output cast: both saturation bounds and rounding ties are reached."""
    m, k, n = mkn
    a, b = gemm_operands("bfp16", "plain", m, k, n)
    bias = bias_values(n)
    q = (float(np.float32(1.0) / np.float32(19.2)), 117.0)
    want = gb.gemm_bfp16(a, b, bias, "u8", m, k, n, transpose, *q, 1, 0, 0.0)
    assert want.min() == 0 and want.max() == 255
    run_gemm_bfp16(a, b, bias, "u8", m, k, n, transpose, 1, 0, 0.0, q)
    run_gemm_bfp16(a, b, bias, "u8", m, k, n, transpose, 0, 0, 0.0, q)  # rejected: needs narrow


@pytest.mark.parametrize("kind", ["lines", "mixed"])
@pytest.mark.parametrize("transpose", [0, 1])
def test_gemm_bfp16_u8_edge(kind, transpose):
    m, k, n = 16, 64, 64
    a, b = gemm_operands("bfp16", kind, m, k, n)
    bias = coefs(n)
    for q in [(0.05, 117.0)] + [(c, 117.0) for c in COEFS] + [(1.0, c) for c in COEFS]:
        run_gemm_bfp16(a, b, bias, "u8", m, k, n, transpose, 1, 0, 0.0, q)


@geometries(FCONV, FCONV[:2])
@pytest.mark.parametrize("ofm", ["fp8", "bf16"])
def test_conv_fp8_f16_input(kind, geom, ofm):
    """f16 activations narrowed to E4M3 on load: the f16 product, the +-448 clamp in f16 and the
    E4M3 rounding all show."""
    x16, wts = conv_operands("f16", kind, geom, "fp8")
    run_conv_fp8(x16, "f16", wts, *coeffs(geom[5], kind), None, ofm, geom, f16_bits(1.0 / 0.37), 0,
                 FACT[0])


# ---- mxfp4 ----

# (activation_type, activation, activation_accuracy_mode) of every build and the codes it runs
MX_ACTS = [(0, 0, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1), (2, 1, 1), (2, 2, 1), (3, 0, 1), (3, 1, 1),
           (3, 3, 1), (6, 0, 1), (6, 6, 1), (6, 0, 0), (6, 6, 0)]
MX_OFM = ["mxfp4", "fp8", "f16", "bf16"]


def run_gemm_mxfp4(a, b, bias, ofm, m, k, n, act, alpha):
    want = gb.gemm_mxfp4(a, b, bias, ofm, m, k, n, *act[:2], alpha, act[2])
    same(call_n("npu_gemm_mxfp4", a, b, bias, OUT, OFM[ofm], I64(m), I64(k), I64(n), *act[:2],
                float(alpha), act[2], n=out_bytes(ofm, m * n), dt=np.uint8), want)
    return want


@pytest.mark.parametrize("t,kind,mkn,bias", [
    ("mxfp4", "plain", (8, 64, 32), 0), ("mxfp4", "plain", (3, 320, 64), 1),
    ("mxfp4_wide", "plain", (8, 64, 32), 1), ("mxfp4", "lines", (16, 64, 64), 0),
    ("mxfp4", "lines", (16, 192, 64), 1), ("mxfp4", "mixed", (16, 64, 64), 1)])
@pytest.mark.parametrize("act", MX_ACTS)
@pytest.mark.parametrize("ofm", MX_OFM)
def test_gemm_mxfp4(t, kind, mkn, bias, act, ofm):
    m, k, n = mkn
    bias = None if not bias else bias_values(n) if kind == "plain" else coefs(n)
    run_gemm_mxfp4(*gemm_operands(t, kind, m, k, n), bias, ofm, m, k, n, act, 0.3)


@pytest.mark.parametrize("ofm", MX_OFM)
def test_mxfp4_lrelu_alpha(ofm):
    """In the gemm and in the convolution."""
    m, k, n = 16, 64, 64
    a, b = gemm_operands("mxfp4", "lines", m, k, n)
    bias = coefs(n)
    for alpha in COEFS + [TIE_ALPHA]:
        run_gemm_mxfp4(a, b, bias, ofm, m, k, n, (3, 3, 1), alpha)
        run_conv_mxfp4(a, b, bias, ofm, (1, m, k, 1, 1, n, 1, 1, k), (3, 3, 1), alpha)


@pytest.mark.parametrize("act", MX_ACTS)
@pytest.mark.parametrize("ofm", MX_OFM)
def test_gemm_mxfp4_all_bf16(act, ofm):
    """A = 0 of the smallest scale: the output is the activation of the bias, every normal bf16."""
    x = np.arange(65536, dtype=np.uint32)
    x = x[((x & 0x7F80) != 0) & ((x & 0x7FFF) <= 0x7F80)] << 16
    x = np.concatenate([x, x[:(-len(x)) % 64]]).view(np.float32)
    zero = pack_mxfp4(np.zeros((2 * x.size, 32), np.uint8), np.zeros(2 * x.size, np.uint8))
    run_gemm_mxfp4(zero[:34], zero, x, ofm, 1, 64, x.size, act, 0.3)


def test_gemm_mxfp4_rules():
    """The runtime-linear ReLU builds clamp an infinity to the largest finite bf16 and any build but
    0 rounds to bf16 first; the bias enters before the first MMAC, which can shift it out."""
    zero = pack_mxfp4(np.zeros((64, 32), np.uint8), np.zeros(64, np.uint8))
    x = np.zeros(32, np.float32)
    x[:4] = [np.inf, -np.inf, 1.0 + 2.0**-8, -1.0]

    def out(*act, a=zero[:34]):
        return gb.gemm_mxfp4(a, zero, x, "bf16", 1, 64, 32, *act, 0.3)[:4].tolist()
    assert out(0, 0) == [0x7F80, 0xFF80, 0x3F81, 0xBF80]
    assert out(1, 0) == [0x7F80, 0xFF7F, 0x3F81, 0xBF80]
    assert out(2, 1) == [0x7F7F, 0, 0x3F81, 0]
    assert out(3, 1)[2:] == [0x3F81, 0x8000]
    big = pack_mxfp4(np.zeros((2, 32), np.uint8), [254, 254])   # a zero of a large scale
    assert out(0, 0, a=big)[2:] == [0x3F81, 0xBF80]
    huge = pack_mxfp4(np.zeros((64, 32), np.uint8), np.full(64, 254))
    y = np.full(32, 1.0, np.float32)
    assert not gb.gemm_mxfp4(big, huge, y, "bf16", 1, 64, 32, 0, 0, 0.0).any()


XCONV = [(3, 6, 64, 3, 3, 64, 1, 3, 64), (4, 9, 128, 1, 3, 128, 2, 1, 128),
         (4, 5, 256, 2, 2, 64, 1, 1, 64), (5, 4, 256, 4, 1, 64, 1, 2, 256)]


def run_conv_mxfp4(ifm, wts, bias, ofm, geom, act, alpha):
    h, w, ci, kh, kw, co, s, kh_sv, ci_sv = geom
    nb = out_bytes(ofm, ((h - kh) // s + 1) * ((w - kw) // s + 1) * co)
    want = gb.conv_mxfp4(ifm, wts, bias, ofm, h, w, ci, kh, kw, co, s, s, kh_sv, ci_sv, *act[:2],
                         alpha)
    same(call_n("npu_conv_mxfp4", ifm, wts, bias, OUT, OFM[ofm], I64(h), I64(w), I64(ci), I64(kh),
                I64(kw), I64(co), s, s, I64(kh_sv), I64(ci_sv), *act[:2], float(alpha), n=nb,
                dt=np.uint8), want)


@geometries(XCONV, XCONV)
@pytest.mark.parametrize("act", MX_ACTS[:9:2] + [(3, 1, 1)])
@pytest.mark.parametrize("ofm", MX_OFM)
def test_conv_mxfp4(kind, geom, act, ofm):
    bias = bias_values(geom[5]) if kind == "plain" else coefs(geom[5])
    run_conv_mxfp4(*conv_operands("mxfp4", kind, geom), bias, ofm, geom, act, 0.3)


def run_gemm_add_mxfp4(a, b, bias, it, ofm, m, k, n, co, q=0, qt="i8", zero=0.0, cc=0.0):
    x2 = edge(it, (m, n), 2)
    co, zero, cc = [float(np.float32(c)) for c in co], float(zero), float(np.float32(cc))
    want = gb.gemm_add_mxfp4(a, x2, b, bias, ofm, m, k, n, *co, q, qt, zero, cc)
    same(call_n("npu_gemm_add_mxfp4", a, x2, OFM[it], b, bias, OUT, OFM[ofm], I64(m), I64(k),
                I64(n), *co, q, OFM[qt], zero, cc, n=out_bytes(ofm, m * n), dt=np.uint8), want)
    return want


@pytest.mark.parametrize("it", ["i8", "i16"])
@pytest.mark.parametrize("ofm", ["i8", "i16"])
@pytest.mark.parametrize("q", [None, "i8", "i16"])
@pytest.mark.parametrize("bias", [0, 1])
def test_gemm_add_mxfp4(it, ofm, q, bias):
    m, k, n = 9, 192, 40
    (a, b), bias = gemm_operands("mxfp4", "plain", m, k, n), bias_values(n) if bias else None
    s2 = 0.3 if it == "i8" else 0.0013
    for so, sg in ((0.37, 0.25), (0.5, 0.5), (0.11, 0.07)):
        so, sg = so * (32 if ofm == "i8" else 1), sg * (32 if q == "i8" else 1)
        mul = 1 / (sg if q else so)
        out = run_gemm_add_mxfp4(a, b, bias, it, ofm, m, k, n, (mul, s2 / so, 3.0 - 5 * s2 / so),
                                 int(q is not None), q or "i8", -2.0 if q else 0.0, sg / so)
        assert len(np.unique(out)) > 12


@pytest.mark.parametrize("kind", ["lines", "mixed"])
@pytest.mark.parametrize("ofm", ["i8", "i16"])
def test_gemm_add_mxfp4_edge(kind, ofm):
    m, k, n = 16, 64, 64
    a, b = gemm_operands("mxfp4", kind, m, k, n)
    bias = coefs(n)
    for c in COEFS:
        for co in ((c, 0.7, 1.5), (0.7, c, 1.5), (0.7, 0.7, c), (c, c, c)):
            run_gemm_add_mxfp4(a, b, bias, "i8", ofm, m, k, n, co)
            run_gemm_add_mxfp4(a, b, bias, "i16", ofm, m, k, n, co, 1, "i16", 2.0, 0.4)
        run_gemm_add_mxfp4(a, b, bias, "i8", ofm, m, k, n, (0.7, 0.7, 1.5), 1, "i8", c, c)


def test_bad_args_mxfp4():
    p, I = np.zeros(1, np.uint8), I64  # noqa: E741

    def gemm(a=p, ofm=NPU_MXFP4, m=2, k=64, n=32, typ=0, act=0, mode=1):
        return raw_rc("npu_gemm_mxfp4", a, p, None, p, ofm, I(m), I(k), I(n), typ, act, 0.0, mode)
    for kw in (dict(a=None), dict(a=None, m=0), dict(ofm=NPU_BFP16), dict(ofm=NPU_F32), dict(k=32),
               dict(k=96), dict(k=0), dict(n=16), dict(m=-1), dict(n=-32), dict(act=1),
               dict(typ=1, act=2), dict(typ=2, act=3), dict(typ=3, act=2), dict(typ=3, act=-1),
               dict(typ=6, act=1), dict(typ=4, act=4), dict(typ=-1), dict(typ=7), dict(mode=0),
               dict(typ=6, act=6, mode=2), dict(typ=3, mode=0), dict(m=1 << 32, n=1 << 32)):
        assert gemm(**kw) == -1, kw
    assert gemm(m=0) == gemm(n=0) == gemm(m=0, typ=6, act=6, mode=0) == 0

    def conv(x=p, ofm=NPU_MXFP4, h=6, ci=128, co=64, kh=3, kw=3, s=1, kh_sv=1, ci_sv=64, typ=0,
             act=0):
        return raw_rc("npu_conv_mxfp4", x, p, None, p, ofm, I(h), I(6), I(ci), I(kh), I(kw), I(co),
                      s, s, I(kh_sv), I(ci_sv), typ, act, 0.0)
    for kw in (dict(x=None), dict(ofm=NPU_MX6), dict(h=2), dict(h=-1), dict(ci_sv=32),
               dict(ci_sv=256), dict(ci=192, ci_sv=192), dict(co=32), dict(kw=16), dict(s=3),
               dict(kh_sv=2), dict(typ=6, act=6), dict(typ=1, act=2)):
        assert conv(**kw) == -1, kw
    assert conv(h=0) == 0 and conv(x=None, h=0) == -1

    def add(x2=p, it=NPU_I8, ofm=NPU_I8, m=0, k=64, q=0, qt=NPU_I8):
        return raw_rc("npu_gemm_add_mxfp4", p, x2, it, p, None, p, ofm, I(m), I(k), I(7), 1.0, 1.0,
                      0.0, q, qt, 0.0, 1.0)
    for kw in (dict(x2=None), dict(it=NPU_U8), dict(ofm=NPU_BF16), dict(k=32), dict(m=-1),
               dict(q=2), dict(q=1, qt=NPU_U8)):
        assert add(**kw) == -1, kw
    assert add() == add(q=1, qt=NPU_I16) == add(qt=NPU_BF16) == 0   # the type is read with q only


def test_bad_args():
    """Every entry returns -1 for arguments its kernel cannot take, before touching memory."""
    p = np.zeros(1, np.uint8)   # placeholder: these calls must return before any access
    I = I64  # noqa: E741  (a short alias keeps the argument tables compact)

    def gemm(ofm=NPU_BFP16, k=64, tr=0, bias=None, narrow=1, act=0, sv_k=0):
        return ("npu_gemm_bfp16", p, p, bias, p, ofm, I(8), I(k), I(16), tr, 0.0, 0.0, narrow, act,
                0.0, I(sv_k))
    for kw in (dict(k=32), dict(k=96), dict(narrow=0, act=1), dict(act=8), dict(ofm=NPU_BF16, act=1),
               dict(ofm=NPU_F32), dict(tr=1, act=3), dict(tr=1, ofm=NPU_BF16),
               dict(ofm=NPU_U8, narrow=0), dict(ofm=NPU_U8, act=5), dict(sv_k=64),
               dict(act=6, sv_k=-64), dict(act=6, sv_k=32), dict(act=6, sv_k=128),
               dict(act=6, sv_k=64, narrow=0), dict(act=5, sv_k=64)):
        assert raw_rc(*gemm(**kw)) == -1, kw
    assert raw_rc("npu_gemm_gelu_mul_bfp16", p, p, p, None, None, p, I(8), I(64), I(16), 3) == -1
    assert raw_rc("npu_gemm_gelu_mul_bfp16", p, None, p, None, None, p, I(8), I(64), I(16), 0) == -1
    for it, k, n, m2, sv_k, ofm in ((NPU_F16, 64, 64, 8, 64, NPU_BF16), (NPU_BFP16, 64, 32, 8, 64, NPU_BF16),
                                    (NPU_BF16, 64, 64, 2, 64, NPU_BF16), (NPU_BF16, 64, 64, 8, 32, NPU_BF16),
                                    (NPU_BF16, 64, 64, 8, 4160, NPU_BF16), (NPU_BF16, 64, 64, 8, 64, NPU_MX6)):
        assert raw_rc("npu_gemm_add_bfp16", p, p, it, p, None, p, ofm, I(8), I(k), I(n), I(m2),
                      I(sv_k)) == -1, (it, n, m2, sv_k, ofm)
    assert raw_rc("npu_gemm_mul_bfp16", p, p, p, None, p, NPU_BF16, I(8), I(64), I(64), I(3)) == -1
    assert raw_rc("npu_gemm_mul_bfp16", p, None, p, None, p, NPU_BF16, I(8), I(64), I(64), I(1)) == -1

    def conv(name, ci=64, co=64, kh=3, kw=3, s=1, kh_sv=1, ci_sv=64, ofm=NPU_BFP16, act=0):
        return (name, p, p, None, p, ofm, I(6), I(6), I(ci), I(kh), I(kw), I(co), s, s, I(kh_sv),
                I(ci_sv), 1, act, 0.0)
    for kw in (dict(ci_sv=32, ci=64), dict(co=32), dict(s=3), dict(s=0), dict(kh_sv=2),
               dict(kw=16, kh=1), dict(ofm=NPU_BF16, act=1), dict(act=4), dict(ofm=NPU_MX6)):
        assert raw_rc(*conv("npu_conv_bfp16", **kw)) == -1, kw
    for kw in (dict(ci=128, ci_sv=64), dict(ci=512, ci_sv=512), dict(ci=128, ci_sv=128, co=32),
               dict(ci=128, ci_sv=128, ofm=NPU_BFP16)):
        assert raw_rc(*conv("npu_conv_mx6", **{"ofm": NPU_MX6, **kw})) == -1, kw
    def add(ifm2=p, c2=64, s=1):
        return ("npu_conv_add_bfp16", p, ifm2, p, None, p, NPU_BFP16, I(6), I(6),
                I(64), I(3), I(3), I(64), I(1), I(1), I(c2), s, s, I(1), I(64))
    for kw in (dict(ifm2=None), dict(c2=2), dict(s=4)):
        assert raw_rc(*add(**kw)) == -1, kw
    assert raw_rc("npu_gemm_mx6", p, p, None, p, NPU_MX6, I(4), I(64), I(16), 1, 0, 0.0) == -1
    assert raw_rc("npu_gemm_mx6", p, p, None, p, NPU_BF16, I(4), I(128), I(16), 1, 2, 0.0) == -1
    for at, ofm, k in ((NPU_BF16, NPU_FP8, 64), (NPU_FP8, NPU_BFP16, 64), (NPU_FP8, NPU_FP8, 0)):
        assert raw_rc("npu_gemm_fp8", p, at, p, p, p, p, ofm, I(4), I(k), I(16), 1.0) == -1, (at, ofm)
    assert raw_rc("npu_gemm_fp8", p, NPU_FP8, p, None, p, p, NPU_FP8, I(4), I(64), I(16), 1.0) == -1

    def fconv(it=NPU_FP8, ci_sv=8, co_sv=8, kh=3, kw=3, kh_sv=1, s=1, act=0, slope=None, ofm=NPU_FP8):
        return ("npu_conv_fp8", p, it, p, p, p, slope, p, ofm, I(8), I(8), I(16), I(kh), I(kw), I(16),
                s, s, I(kh_sv), I(ci_sv), I(co_sv), 0, act, 0.0, 0.0, 0.0)
    for kw in (dict(it=NPU_BF16), dict(ci_sv=12), dict(ci_sv=32), dict(co_sv=4), dict(kw=8, kh=1),
               dict(kh=8, kh_sv=8), dict(kh_sv=2), dict(s=3), dict(act=4), dict(act=9),
               dict(ofm=NPU_BFP16)):
        assert raw_rc(*fconv(**kw)) == -1, kw
    def fadd(it=NPU_FP8, c2=16, ifm2=p):
        return ("npu_conv_add_fp8", p, ifm2, it, p, p, p, p, NPU_FP8,
                I(8), I(8), I(16), I(3), I(3), I(16), I(1), I(1),
                I(c2), 1, 1, I(1), I(8), I(8), 1.0)
    for kw in (dict(ifm2=None), dict(it=NPU_I8), dict(c2=2)):
        assert raw_rc(*fadd(**kw)) == -1, kw
    def dwc(c=64, kh=3, s=1, act=0, ofm=NPU_FP8, it=NPU_FP8):
        return ("npu_depthwise_conv_fp8", p, it, p, p, p, p, ofm, I(20), I(20), I(c), I(kh), I(3), s,
                s, 0, act, 0.0, 0.0)
    for kw in (dict(c=32), dict(kh=16), dict(s=3), dict(act=4), dict(ofm=NPU_U8), dict(it=NPU_BF16)):
        assert raw_rc(*dwc(**kw)) == -1, kw

    # negative sizes, null pointers (also with an empty output) and empty outputs
    for m, n, a, rc in ((-1, 16, p, -1), (8, -16, p, -1), (0, 16, None, -1), (0, 16, p, 0),
                        (8, 0, p, 0)):
        assert raw_rc("npu_gemm_bfp16", a, p, None, p, NPU_BFP16, I(m), I(64), I(n), 0, 0.0, 0.0,
                      1, 0, 0.0, I(0)) == rc, (m, n, a)
        assert raw_rc("npu_gemm_gelu_mul_bfp16", a, p, p, None, None, p, I(m), I(64), I(n),
                      0) == rc, (m, n, a)
        assert raw_rc("npu_gemm_add_bfp16", a, p, NPU_BF16, p, None, p, NPU_BF16, I(m), I(64),
                      I(n), I(1), I(64)) == rc, (m, n, a)
        assert raw_rc("npu_gemm_mul_bfp16", a, p, p, None, p, NPU_BF16, I(m), I(64), I(n),
                      I(1)) == rc, (m, n, a)
        assert raw_rc("npu_gemm_mx6", a, p, None, p, NPU_MX6, I(m), I(128), I(n), 1, 0,
                      0.0) == rc, (m, n, a)
        assert raw_rc("npu_gemm_fp8", a, NPU_FP8, p, p, p, p, NPU_FP8, I(m), I(64), I(n),
                      1.0) == rc, (m, n, a)
    assert raw_rc("npu_gemm_fp8", p, NPU_FP8, p, p, None, p, NPU_FP8, I(0), I(64), I(16), 1.0) == -1
    for h, w, x, rc in ((-1, 6, p, -1), (6, -1, p, -1), (0, 6, None, -1), (0, 6, p, 0),
                        (6, 0, p, 0)):
        def conv_hw(name, ofm, ci_sv):
            return (name, x, p, None, p, ofm, I(h), I(w), I(ci_sv), I(3),
                    I(3), I(64), 1, 1, I(1), I(ci_sv), 1, 0, 0.0)
        assert raw_rc(*conv_hw("npu_conv_bfp16", NPU_BFP16, 64)) == rc, (h, w, x)
        assert raw_rc(*conv_hw("npu_conv_mx6", NPU_MX6, 128)) == rc, (h, w, x)
        assert raw_rc("npu_conv_add_bfp16", x, p, p, None, p, NPU_BFP16, I(h), I(w), I(64), I(3),
                      I(3), I(64), I(1), I(1), I(64), 1, 1, I(1), I(64)) == rc, (h, w, x)
        assert raw_rc("npu_conv_fp8", x, NPU_FP8, p, p, p, None, p, NPU_FP8, I(h), I(w), I(16),
                      I(3), I(3), I(16), 1, 1, I(1), I(8), I(8), 0, 0, 0.0, 0.0, 0.0) == rc, (h, w)
        assert raw_rc("npu_conv_add_fp8", x, p, NPU_FP8, p, p, p, p, NPU_FP8, I(h), I(w), I(16),
                      I(3), I(3), I(16), I(1), I(1), I(16), 1, 1, I(1), I(8), I(8),
                      1.0) == rc, (h, w)
        assert raw_rc("npu_depthwise_conv_fp8", x, NPU_F16, p, p, p, p, NPU_FP8, I(h), I(w), I(64),
                      I(3), I(3), 1, 1, 0, 0, 0.0, 0.0) == rc, (h, w)
    # channel counts stay >= 1 (a multiple of the block size), also with an empty image
    assert raw_rc(*conv("npu_conv_bfp16", ci=0)) == -1
    assert raw_rc(*conv("npu_conv_bfp16", co=0)) == -1
    assert raw_rc("npu_conv_add_bfp16", p, None, p, None, p, NPU_BFP16, I(0), I(6), I(64), I(3),
                  I(3), I(64), I(1), I(1), I(64), 1, 1, I(1), I(64)) == -1


HUGE = 1 << 32   # HUGE * HUGE is 0 in 64 bits


@pytest.mark.parametrize("h,w,rc", [(0, 2, 0), (2, 0, 0), (0, 0, 0), (HUGE, HUGE, -1)])
def test_empty_and_huge_image(h, w, rc):
    """An image without rows or columns is an empty output whatever the other extent; an element
    count beyond int64 is rejected."""
    p = np.zeros(1, np.uint8)
    k = 3 if rc == 0 else 1

    def size(ci, co=64):
        return I64(h), I64(w), I64(ci), I64(k), I64(3), I64(co)
    for name, ofm, ci in (("npu_conv_bfp16", NPU_BFP16, 64), ("npu_conv_mx6", NPU_MX6, 128)):
        assert raw_rc(name, p, p, None, p, ofm, *size(ci), 1, 1, I64(1), I64(ci), 1, 0, 0.0) == rc
    tile = (1, 1, I64(1), I64(8), I64(8))
    assert raw_rc("npu_conv_fp8", p, NPU_FP8, p, p, p, None, p, NPU_FP8, *size(16, 16), *tile, 0, 0,
                  0.0, 0.0, 0.0) == rc
    for h2, w2, want in ((1, 1, rc), (h, w, rc), (-1, 1, -1)):
        assert raw_rc("npu_conv_add_bfp16", p, p, p, None, p, NPU_BFP16, *size(64), I64(h2), I64(w2),
                      I64(1), 1, 1, I64(1), I64(64)) == want, (h2, w2)
        assert raw_rc("npu_conv_add_fp8", p, p, NPU_FP8, p, p, p, p, NPU_FP8, *size(16, 16), I64(h2),
                      I64(w2), I64(1), *tile, 1.0) == want, (h2, w2)
    assert raw_rc("npu_depthwise_conv_fp8", p, NPU_FP8, p, p, p, p, NPU_FP8, I64(h), I64(w), I64(64),
                  I64(k), I64(3), 1, 1, 0, 0, 0.0, 0.0) == rc


def test_huge_gemm():
    p = np.zeros(1, np.uint8)
    m, k, n = I64(HUGE), I64(128), I64(HUGE)
    for tr in (0, 1):
        assert raw_rc("npu_gemm_bfp16", p, p, None, p, NPU_BFP16, m, k, n, tr, 0.0, 0.0, 1, 0,
                      0.0, I64(0)) == -1
    assert raw_rc("npu_gemm_gelu_mul_bfp16", p, p, p, None, None, p, m, k, n, 0) == -1
    assert raw_rc("npu_gemm_add_bfp16", p, p, NPU_BF16, p, None, p, NPU_BF16, m, k, n, I64(1),
                  I64(64)) == -1
    assert raw_rc("npu_gemm_mul_bfp16", p, p, p, None, p, NPU_BF16, m, k, n, I64(1)) == -1
    assert raw_rc("npu_gemm_mx6", p, p, None, p, NPU_MX6, m, k, n, 1, 0, 0.0) == -1
    assert raw_rc("npu_gemm_fp8", p, NPU_FP8, p, p, p, p, NPU_FP8, m, k, n, 1.0) == -1

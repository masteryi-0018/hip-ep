# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Flash attention entry points against golden_attention.py, byte for byte."""

import ctypes

import numpy as np
import pytest

import edge as ed
import golden_attention as ga
from golden_block_fp import encode_bfp16
from golden_float_cvt import bf16_to_f32, f32_to_bf16, kFtzIn
from golden_int_round import Rnd
from npu import I64, NPU_I16, NPU_U8, NPU_U16, OUT, Host, Out, call, callx, raw_rc
from testing import same

f32 = np.float32
RNG = np.random.default_rng(20261116)


class Cfg(ctypes.Structure):
    """npu_flash_attention_cfg."""
    _fields_ = [(n, ctypes.c_int32) for n in (
        "enable_qdq", "block_row_dim", "m_granularity", "block_column_dim", "tile_k",
        "k_seq_tail_value", "mask_type", "enable_sliding_window", "mat_v_transpose",
        "alt_round")] + [
        ("sliding_window_size", ctypes.c_int64), ("q_mask_offset", ctypes.c_int64),
        ("q_shards", ctypes.c_int32), ("q_shard", ctypes.c_int32),
        ("q_mask_wrap", ctypes.c_int32), ("alpha_bf16", ctypes.c_uint16),
        ("matmul_qk_c", ctypes.c_float * 4), ("matmul_pv_c", ctypes.c_float * 4),
        ("p_c1", ctypes.c_float), ("p_c0", ctypes.c_uint16), ("ofm_c0", ctypes.c_uint16),
        ("ofm_c1", ctypes.c_float), ("mask_dequant_c0", ctypes.c_float),
        ("mask_dequant_c1", ctypes.c_float), ("q_group_size", ctypes.c_int32),
        ("kv_group_size", ctypes.c_int32), ("q_group", ctypes.c_int32),
        ("mask_band_lo", ctypes.c_int32), ("mask_band_hi", ctypes.c_int32),
        ("mask_rank", ctypes.c_int32), ("relpos_grid_width", ctypes.c_int32)]


def cstruct(cfg):
    c = Cfg()
    for name, _ in Cfg._fields_:
        val = cfg[name]
        if name in ("matmul_qk_c", "matmul_pv_c"):
            getattr(c, name)[:] = [float(f32(x)) for x in val]
        else:
            setattr(c, name, val)
    return c


def sizes(cfg, mask=True):
    """The size arguments of an entry: heads, q_len, kv_len, head_dim, v_head_dim[, mask_heads]."""
    names = ("heads", "q_len", "kv_len", "head_dim", "v_head_dim") + (("mask_heads",) * mask)
    return tuple(I64(cfg[n]) for n in names)


def entry(kind, q, k, v, mask, cfg):
    """Run the entry point of `kind` on host arrays; returns the output array."""
    c = Host(ctypes.byref(cstruct(cfg)))
    H, M, dv = cfg["heads"], cfg["q_len"], cfg["v_head_dim"]
    m = None if mask is None else np.ascontiguousarray(mask, np.uint16)
    if kind == "bf16":
        return call("npu_flash_attention_bf16", q, k, v, m, OUT, *sizes(cfg), c,
                    out_nbytes=H * M * dv * 2, out_dtype=np.uint16).reshape(H, M, dv)
    if kind == "q16":
        dt = np.int16 if cfg["signed"] else np.uint16
        return call("npu_flash_attention_q16", q, NPU_I16 if cfg["signed"] else NPU_U16, k, v, m,
                    OUT, *sizes(cfg), c,
                    out_nbytes=H * M * dv * 2, out_dtype=dt).reshape(H, M, dv)
    if kind == "u8":
        return call("npu_flash_attention_u8", q, k, v, m, OUT, *sizes(cfg), c,
                    out_nbytes=H * M * dv, out_dtype=np.uint8).reshape(H, M, dv)
    nb = H * M * dv // 8 * 9
    return call("npu_flash_attention_mx", q, k, v, m, OUT, *sizes(cfg), c,
                out_nbytes=nb, out_dtype=np.uint8).reshape(H, M, dv // 8 * 9)


def state_io_entry(q, k, v, m, l, u, cfg, final):
    """npu_flash_attention_state_io on host arrays: (m, l, out)."""
    c = Host(ctypes.byref(cstruct(cfg)))
    H, M, dv = cfg["heads"], cfg["q_len"], cfg["v_head_dim"]
    res = callx("npu_flash_attention_state_io", q, k, v,
                *(np.ascontiguousarray(x, np.uint16) for x in (m, l, u)), Out(0), Out(1), Out(2),
                *sizes(cfg, False), c, int(final),
                outs=[H * M * 2, H * M * 2, H * M * dv * 2])
    return (res[0].view(np.uint16).reshape(H, M), res[1].view(np.uint16).reshape(H, M),
            res[2].view(np.uint16).reshape(H, M, dv))


def state_cache_entry(q, k, v, st, cfg, flags):
    """npu_flash_attention_state_cache on host arrays; st = (m, l, u) host state, returned
    updated with out (None when not final)."""
    c = Host(ctypes.byref(cstruct(cfg)))
    H, M, dv = cfg["heads"], cfg["q_len"], cfg["v_head_dim"]
    m, l, u = (np.ascontiguousarray(x) for x in st)
    res = callx("npu_flash_attention_state_cache", q, k, v, Out(0), Out(1), Out(2), Out(3),
                *sizes(cfg, False), c, flags, outs=[m, l, u, H * M * dv * 2])
    out = res[3].view(np.uint16).reshape(H, M, dv) if flags & 1 else None
    return (res[0].view(np.uint16).reshape(H, M), res[1].view(np.uint16).reshape(H, M),
            res[2].view(f32).reshape(H, M, dv)), out


def check(kind, q, k, v, mask, cfg):
    got = entry(kind, q, k, v, mask, cfg)
    same(got, ga.flash_attention(kind, q, k, v, mask, cfg), kind)
    return got


def base_cfg(**kw):
    c = dict(heads=1, q_len=64, kv_len=128, head_dim=64, v_head_dim=64, mask_heads=1,
             sliding_window_size=0, q_mask_offset=0, block_row_dim=64, m_granularity=64,
             block_column_dim=128, tile_k=1, k_seq_tail_value=0, mask_type=0,
             enable_sliding_window=0, q_shards=1, q_shard=0, q_mask_wrap=1, enable_qdq=0,
             alt_round=0, mat_v_transpose=0,
             alpha_bf16=0x3E00, matmul_qk_c=[0.0] * 4, matmul_pv_c=[0.0] * 4, p_c1=0.0, p_c0=0,
             ofm_c1=0.0, ofm_c0=0, mask_dequant_c0=1.0, mask_dequant_c1=0.0, signed=0,
             q_group_size=1, kv_group_size=1, q_group=0, mask_band_lo=0, mask_band_hi=0,
             mask_rank=1, relpos_grid_width=0)
    c.update(kw)
    if "m_granularity" not in kw:
        c["m_granularity"] = c["block_row_dim"]
    return c


def bf16(x):
    return f32_to_bf16(np.asarray(x, f32), Rnd.kHalfEven, kFtzIn)


Q_ROWS = {64: 64, 8: 16, 1: 4}  # q_len of the tests over block_row_dim
LINE_ROWS = {64: 64, 32: 32, 8: 16, 2: 4, 1: 2}  # the same with the 16 heads of edge_inputs


def line_sizes(br):
    """(heads, q_len) for edge_inputs. Br 1 is slow in numpy: two rows per head, and every class
    of rows on the ordinary keys of one head."""
    return [(16, LINE_ROWS[br])] + [(1, 16)] * (br == 1)


def edge_inputs(kind, cfg):
    """Q / K / V of edge.lines: a class per row of Q (along head_dim), per head of K and per column
    of V (along the keys), so that with 16 heads and 16 rows every triple of classes meets and a
    NaN stays in its rows, heads and columns. The columns of V that the kernel joins (the identity
    transpose of bf16, the blocks of mx) hold one line."""
    H, M, N, d, dv = (cfg[n] for n in ("heads", "q_len", "kv_len", "head_dim", "v_head_dim"))
    if kind == "mx":
        q = ed.block_lines("bfp16", (H, M, d)).reshape(H, M, -1)
        k = ed.block_lines("bfp16", (H, N * d), k=1).reshape(H, N, -1)
        if cfg["mat_v_transpose"]:
            v = ed.block_lines("bfp16", (H, dv // 8, N), k=2).reshape(H, dv // 8, -1)
            return q, k, np.repeat(v, 8, axis=1)
        v = np.repeat(ed.lines("bf16", (H, N, dv // 8), axis=1, k=2), 8, axis=2)
        return q, k, mx_pack(bf16_to_f32(v))
    t = {"bf16": "bf16", "u8": "u8", "q16": "i16" if cfg["signed"] else "u16"}[kind]
    q = ed.lines(t, (H, M, d))
    k = ed.lines(t, (H, N * d), k=1).reshape(H, N, d)
    joined = 32 if (kind == "bf16" and cfg["block_row_dim"] > 1
                    and not cfg["mat_v_transpose"]) else 1
    return q, k, np.repeat(ed.lines(t, (H, N, dv // joined), axis=1, k=2), joined, axis=2)


# ---- bf16 ---------------------------------------------------------------------------

def bf16_inputs(cfg, kind="normal"):
    H, M, N, d, dv = (cfg[n] for n in ("heads", "q_len", "kv_len", "head_dim", "v_head_dim"))
    if kind == "normal":
        q, k, v = (RNG.standard_normal((H, r, w)) for r, w in ((M, d), (N, d), (N, dv)))
    elif kind == "spread":
        # scores over many binades: P underflows, subnormal exp2 outputs
        q = RNG.standard_normal((H, M, d)) * np.exp2(RNG.integers(-4, 6, (H, M, 1)))
        k = RNG.standard_normal((H, N, d)) * np.exp2(RNG.integers(-3, 5, (H, N, 1)))
        v = RNG.standard_normal((H, N, dv)) * np.exp2(RNG.integers(-30, 30, (H, N, dv)))
    else:  # "ties": few distinct values, many equal row maxima / scores
        q = RNG.integers(-2, 3, (H, M, d)) * 0.5
        k = RNG.integers(-2, 3, (H, N, d)) * 0.25
        v = RNG.integers(-4, 5, (H, N, dv)) * 0.125
    return bf16(q), bf16(k), bf16(v)


BF16_SHAPES = [  # br, bc, M, N, d, dv
    (64, 128, 64, 256, 64, 64), (64, 64, 128, 192, 17, 17), (32, 128, 64, 256, 96, 96),
    (8, 64, 16, 128, 128, 128), (8, 192, 8, 384, 32, 48), (1, 64, 4, 256, 64, 64),
    (1, 128, 3, 256, 96, 96)]


@pytest.mark.parametrize("alt_round", [0, 1])
@pytest.mark.parametrize("shape", BF16_SHAPES, ids=lambda s: "br%d_bc%d_M%d_N%d_d%d_dv%d" % s)
def test_bf16_random(shape, alt_round):
    br, bc, M, N, d, dv = shape
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, head_dim=d,
                   v_head_dim=dv, alt_round=alt_round,
                   heads=2, alpha_bf16=int(bf16([1 / np.sqrt(d)])[0]))
    check("bf16", *bf16_inputs(cfg), None, cfg)


@pytest.mark.parametrize("kind", ["spread", "ties"])
@pytest.mark.parametrize("br", [64, 8, 1])
def test_bf16_constructed(kind, br):
    cfg = base_cfg(block_row_dim=br, block_column_dim=64, q_len=Q_ROWS[br],
                   kv_len=192, head_dim=64,
                   v_head_dim=32, alpha_bf16=0x3F80)
    check("bf16", *bf16_inputs(cfg, kind), None, cfg)


@pytest.mark.parametrize("br", [64, 32, 1])
@pytest.mark.parametrize("tail", [1, 41, 88, 127])
def test_bf16_kv_tail(br, tail):
    cfg = base_cfg(block_row_dim=br, block_column_dim=128, q_len=max(br, 2), kv_len=256,
                   k_seq_tail_value=tail)
    check("bf16", *bf16_inputs(cfg), None, cfg)


CAUSAL = [  # br, bc, M, N, q_offset, q_shards, q_shard, q_wrap, sliding, window, tail
    (64, 64, 128, 256, 0, 1, 0, 2, 0, 0, 0), (64, 128, 128, 256, 64, 1, 0, 2, 0, 0, 0),
    (32, 64, 64, 256, 32, 12, 3, 2, 0, 0, 0), (64, 64, 128, 512, 100, 2, 1, 2, 0, 0, 0),
    (64, 64, 128, 256, 0, 1, 0, 2, 1, 8, 0), (64, 128, 64, 384, 191, 1, 0, 1, 1, 129, 0),
    (1, 64, 4, 512, 319, 0, 0, 1, 1, 1, 0), (1, 64, 2, 256, 255, 0, 0, 1, 1, 40, 0),
    (1, 128, 1, 256, 160, 0, 0, 1, 0, 0, 0), (32, 64, 64, 192, 41, 1, 0, 2, 1, 24, 41),
    (64, 64, 128, 256, 64, 1, 0, 2, 1, 1, 0)]


@pytest.mark.parametrize("alt_round", [0, 1])
@pytest.mark.parametrize("p", CAUSAL, ids=lambda p: "_".join(map(str, p)))
def test_bf16_causal(p, alt_round):
    br, bc, M, N, off, sh, shard, wrap, sl, w, tail = p
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, mask_type=1,
                   q_mask_offset=off, q_shards=sh,
                   q_shard=shard, q_mask_wrap=wrap, enable_sliding_window=sl, sliding_window_size=w,
                   k_seq_tail_value=tail, alt_round=alt_round)
    check("bf16", *bf16_inputs(cfg), None, cfg)


@pytest.mark.parametrize("mkind", ["pad", "values", "neg_inf_some"])
def test_bf16_mask(mkind):
    cfg = base_cfg(block_row_dim=64, block_column_dim=128, q_len=128, kv_len=256, mask_type=2,
                   heads=2, mask_heads=2)
    q, k, v = bf16_inputs(cfg)
    N = cfg["kv_len"]
    if mkind == "pad":
        m = np.where(RNG.random((2, N)) > 0.1, 0.0, -1000.0)
    elif mkind == "values":
        m = RNG.standard_normal((2, N)) * 4
    else:
        m = np.where(RNG.random((2, N)) > 0.3, 0.0, -np.inf)
        m[:, 0] = 0.0
    check("bf16", q, k, v, bf16(m), cfg)


# ---- 16-bit QDQ -----------------------------------------------------------------------

def q16_inputs(cfg, signed, zp=(30000, 31000, 32000), rng=900):
    H, M, N, d, dv = (cfg[n] for n in ("heads", "q_len", "kv_len", "head_dim", "v_head_dim"))
    dt = np.int16 if signed else np.uint16
    if signed:
        zp = tuple(z - 32768 for z in zp)
    lo, hi = (-32768, 32767) if signed else (0, 65535)
    mk = lambda z, s: np.clip(RNG.integers(z - rng, z + rng, s), lo, hi).astype(dt)
    return mk(zp[0], (H, M, d)), mk(zp[1], (H, N, d)), mk(zp[2], (H, N, dv)), zp


def qdq_coeffs(cfg, zp, s=(0.004, 0.005, 0.003), so=0.002, zo=30000, p_scale=1 / 65535.0,
               pzp=0, u8=False):
    zq, zk, zv = zp
    sq, sk, sv = s
    d = cfg["head_dim"]
    a = 1 / np.sqrt(d)
    if cfg["enable_qdq"] == 1 and not u8:
        cfg["matmul_qk_c"] = [sq * np.sqrt(a), -zq * sq * np.sqrt(a), sk * np.sqrt(a),
                       -zk * sk * np.sqrt(a)]
    else:
        g = a * sq * sk
        cfg["matmul_qk_c"] = [g * d * zq * zk, -g * zk, g, -g * zq]
    if cfg["enable_qdq"] == 1:
        cfg["matmul_pv_c"] = [-zv * sv, sv, 0.0, 0.0]
    else:
        cfg["matmul_pv_c"] = [pzp * zv * p_scale * sv * cfg["block_column_dim"], -p_scale * sv * zv,
                              p_scale * sv,
                       -pzp * p_scale * sv]
        cfg["p_c1"] = float(f32(1 / p_scale))
        cfg["p_c0"] = pzp
    cfg["ofm_c1"] = float(f32(1 / so))
    cfg["ofm_c0"] = zo
    return cfg


def u16_mask(cfg):
    """A u16 mask that dequantizes to 0 or -1000 for mask_type 2, else None."""
    if cfg["mask_type"] != 2:
        return None
    cfg["mask_dequant_c0"], cfg["mask_dequant_c1"] = 1.0, -1000.0
    return np.where(RNG.random((1, cfg["kv_len"])) > 0.1, 1000, 0).astype(np.uint16)


Q16 = [  # qdq, br, bc, M, N, d, signed, mat_v_transpose, mask_type
    (1, 64, 128, 64, 256, 64, 0, 2, 0), (1, 32, 64, 64, 192, 96, 0, 0, 0),
    (1, 1, 64, 2, 256, 64, 0, 0, 0), (1, 1, 128, 2, 256, 128, 1, 0, 0),
    (1, 64, 64, 128, 128, 64, 1, 2, 0), (1, 64, 64, 64, 256, 64, 0, 2, 1),
    (1, 1, 64, 4, 256, 64, 0, 0, 1), (2, 64, 64, 64, 256, 64, 0, 0, 0),
    (2, 64, 128, 128, 256, 128, 0, 0, 1), (1, 64, 128, 64, 256, 64, 0, 0, 2),
    (2, 64, 64, 64, 128, 64, 0, 0, 2), (1, 8, 128, 16, 256, 64, 0, 0, 0),
    (1, 32, 64, 64, 256, 64, 0, 2, 1), (1, 64, 128, 64, 256, 64, 0, 2, 2),
    (2, 1, 64, 2, 256, 64, 0, 0, 0), (2, 1, 192, 3, 384, 128, 0, 1, 1),
    (2, 8, 128, 16, 256, 64, 0, 1, 1), (2, 8, 64, 16, 192, 128, 0, 0, 0)]


@pytest.mark.parametrize("alt_round", [0, 1])
@pytest.mark.parametrize("p", Q16, ids=lambda p: "_".join(map(str, p)))
def test_q16(p, alt_round):
    qdq, br, bc, M, N, d, signed, vt, mt = p
    cfg = base_cfg(enable_qdq=qdq, block_row_dim=br, block_column_dim=bc,
                   q_len=M, kv_len=N, head_dim=d, v_head_dim=d, signed=signed,
                   mat_v_transpose=vt, mask_type=mt, alt_round=alt_round,
                   m_granularity=16 if qdq == 2 and br >= 32 else br)
    if mt == 1:
        # the sliding window is built for qdq 1 only
        cfg.update(q_mask_offset=64, q_shards=1, q_mask_wrap=1, enable_sliding_window=int(qdq == 1),
                   sliding_window_size=40)
    q, k, v, zp = q16_inputs(cfg, signed)
    qdq_coeffs(cfg, zp, zo=(0 if signed else 30000))
    check("q16", q, k, v, u16_mask(cfg), cfg)


def test_q16_saturation():
    """Wide codes and a small OFM scale: outputs hit both ends."""
    cfg = base_cfg(enable_qdq=1, block_row_dim=64, block_column_dim=64, q_len=64, kv_len=128)
    q, k, v, zp = q16_inputs(cfg, 0, rng=30000, zp=(32768, 32768, 32768))
    qdq_coeffs(cfg, zp, so=1e-5)
    got = check("q16", q, k, v, None, cfg)
    assert (got == 0).any() and (got == 65535).any()


# ---- uint8 QDQ --------------------------------------------------------------------------

def u8_inputs(cfg):
    """Codes near the zero points; sets the coefficients of cfg."""
    M, N, d, dv = (cfg[n] for n in ("q_len", "kv_len", "head_dim", "v_head_dim"))
    zp = (128, 120, 135)
    q, k, v = (RNG.integers(z - 50, z + 50, s).astype(np.uint8)
               for z, s in zip(zp, ((1, M, d), (1, N, d), (1, N, dv))))
    qdq_coeffs(cfg, zp, s=(0.01, 0.01, 0.01), so=0.002, zo=128, p_scale=1 / 255.0, u8=True)
    return q, k, v


U8 = [  # qdq, br, mgran, bc, k_tile, M, N, d, mask_type[, mat_v_transpose]
    (1, 1, 1, 64, 1, 2, 192, 128, 0, 1), (1, 64, 64, 64, 1, 64, 128, 64, 0, 1),
    (1, 64, 64, 64, 1, 64, 128, 64, 0), (1, 32, 32, 128, 2, 64, 256, 128, 0),
    (1, 64, 64, 64, 1, 64, 128, 192, 0), (1, 8, 8, 64, 1, 16, 128, 128, 0),
    (1, 1, 1, 64, 1, 2, 192, 128, 0), (1, 64, 64, 128, 2, 64, 256, 64, 2),
    (2, 64, 64, 128, 2, 64, 256, 64, 0), (2, 64, 64, 128, 1, 128, 256, 128, 0),
    (2, 64, 64, 64, 1, 64, 128, 64, 2), (2, 64, 64, 256, 4, 64, 256, 64, 0),
    (2, 1, 1, 192, 1, 2, 384, 128, 0, 1), (2, 1, 1, 64, 1, 2, 192, 64, 1),
    (2, 2, 2, 128, 1, 4, 256, 128, 0, 1), (2, 8, 8, 192, 2, 16, 384, 64, 0, 1),
    (2, 8, 8, 64, 1, 16, 128, 128, 1), (2, 32, 32, 128, 1, 64, 256, 64, 0),
    (2, 64, 64, 192, 2, 64, 384, 64, 0, 3), (2, 64, 64, 128, 2, 64, 256, 96, 0, 3)]


@pytest.mark.parametrize("alt_round", [0, 1])
@pytest.mark.parametrize("p", U8, ids=lambda p: "_".join(map(str, p)))
def test_u8(p, alt_round):
    qdq, br, mg, bc, kt, M, N, d, mt = p[:9]
    cfg = base_cfg(enable_qdq=qdq, block_row_dim=br, m_granularity=mg, block_column_dim=bc,
                   tile_k=kt, q_mask_offset=64 * (mt == 1),
                   q_len=M, kv_len=N, head_dim=d, v_head_dim=d, mask_type=mt, alt_round=alt_round,
                   mat_v_transpose=sum(p[9:]))
    q, k, v = u8_inputs(cfg)
    check("u8", q, k, v, u16_mask(cfg), cfg)


# ---- mxint8_ebs8 --------------------------------------------------------------------------

def mx_pack(x, zero_blocks=0.0):
    """fp32 [H][rows][L] -> packed bytes [H][rows][L/8*9]; zero_blocks: share of zeroed blocks."""
    x = np.array(x, f32)
    H, R, L = x.shape
    blk = x.reshape(H, R, L // 8, 8)
    blk[RNG.random((H, R, L // 8)) < zero_blocks] = 0
    return encode_bfp16(x.reshape(-1), Rnd.kHalfAway).reshape(H, R, L // 8 * 9)


MX = [  # br, bc, M, N, d, dv, mask_type, v_transposed[, window]
    (64, 64, 64, 320, 64, 64, 1, 0, 70), (1, 64, 2, 256, 64, 64, 1, 0, 1),
    (8, 128, 16, 384, 64, 64, 1, 0, 100),
    (64, 64, 64, 128, 64, 64, 0, 0), (32, 128, 64, 256, 128, 96, 1, 0),
    (8, 64, 16, 192, 64, 64, 0, 1), (2, 128, 4, 256, 192, 192, 1, 0),
    (1, 64, 2, 256, 256, 256, 1, 0), (1, 128, 2, 256, 64, 64, 0, 1),
    (64, 64, 128, 256, 64, 64, 1, 1), (64, 64, 64, 128, 64, 64, 0, 3),
    (64, 128, 128, 256, 128, 64, 0, 3)]


@pytest.mark.parametrize("zero", [0.0, 0.3])
@pytest.mark.parametrize("p", MX, ids=lambda p: "_".join(map(str, p)))
def test_mx(p, zero):
    br, bc, M, N, d, dv, mt, vt = p[:8]
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, head_dim=d,
                   v_head_dim=dv, mask_type=mt,
                   mat_v_transpose=vt, alpha_bf16=int(bf16([1 / np.sqrt(d)])[0]))
    if mt == 1:
        cfg.update(q_mask_offset=N - M if br > 1 else N - 1, q_shards=1 if br > 1 else 0,
                   enable_sliding_window=len(p) - 8, sliding_window_size=sum(p[8:]))
    q = mx_pack(RNG.standard_normal((1, M, d)) * np.exp2(RNG.integers(-6, 6, (1, M, d))),
                zero_blocks=zero)
    k = mx_pack(RNG.standard_normal((1, N, d)), zero_blocks=zero)
    vv = RNG.standard_normal((1, N, dv)) * np.exp2(RNG.integers(-20, 20, (1, N, dv)))
    v = mx_pack(np.swapaxes(vv, 1, 2) if vt else vv, zero_blocks=zero)
    check("mx", q, k, v, None, cfg)


def test_mx_extreme_exponents():
    """Block exponents near both ends (subnormal V values, huge Q blocks)."""
    cfg = base_cfg(block_row_dim=64, block_column_dim=64, q_len=64, kv_len=128, head_dim=64,
                   v_head_dim=64)
    q = RNG.integers(-128, 128, (1, 64, 8, 9)).astype(np.uint8)
    q[..., 0] = RNG.integers(120, 140, (1, 64, 8))
    k = RNG.integers(-128, 128, (1, 128, 8, 9)).astype(np.uint8)
    k[..., 0] = RNG.integers(120, 140, (1, 128, 8))
    v = RNG.integers(-128, 128, (1, 128, 8, 9)).astype(np.uint8)
    v[..., 0] = RNG.choice([0, 1, 5, 20, 133, 250], (1, 128, 8))
    check("mx", q.reshape(1, 64, 72), k.reshape(1, 128, 72), v.reshape(1, 128, 72), None, cfg)


# ---- grouped mask --------------------------------------------------------------------------

GROUPED = [  # kind, br, bc, M, N, d, q_group, kv_group, q_offset, q_shards, q_shard, q_wrap, tail
    ("mx", 8, 64, 32, 64, 128, 3, 10, 0, 1, 0, 2, 60),
    ("mx", 8, 64, 32, 64, 64, 12, 20, 0, 2, 1, 2, 60),
    ("mx", 32, 64, 64, 64, 128, 4, 8, 0, 1, 0, 1, 0),
    ("mx", 64, 128, 128, 256, 64, 6, 8, 5, 1, 0, 2, 0),
    ("u8", 32, 64, 64, 64, 64, 6, 5, 0, 1, 0, 2, 0),
    ("u8", 8, 64, 32, 64, 128, 6, 10, 2, 2, 1, 2, 60),
    ("u8", 64, 128, 128, 128, 64, 16, 12, 0, 1, 0, 2, 100)]


@pytest.mark.parametrize("p", GROUPED, ids=lambda p: "_".join(map(str, p)))
def test_grouped(p):
    kind, br, bc, M, N, d, qg, kvg, off, sh, shard, wrap, tail = p
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, head_dim=d,
                   v_head_dim=d, mask_type=7, q_group_size=qg, kv_group_size=kvg, q_mask_offset=off,
                   q_shards=sh, q_shard=shard, q_mask_wrap=wrap, k_seq_tail_value=tail,
                   alpha_bf16=int(bf16([1 / np.sqrt(d)])[0]))
    if kind == "mx":
        q = mx_pack(RNG.standard_normal((1, M, d)))
        k = mx_pack(RNG.standard_normal((1, N, d)))
        v = mx_pack(RNG.standard_normal((1, N, d)))
    else:
        cfg.update(enable_qdq=1)
        q, k, v = u8_inputs(cfg)
    check(kind, q, k, v, None, cfg)


# ---- causal with several rows per position, band, masks of rank 2 and 3 --------------------------

MERGED = [  # br, bc, M, N, q_group, q_offset, q_shards, q_shard, q_wrap, tail
    (64, 64, 128, 256, 2, 60, 1, 0, 2, 0), (32, 64, 96, 192, 7, 0, 4, 3, 3, 0),
    (8, 128, 32, 256, 5, 130, 2, 1, 4, 41), (64, 128, 128, 256, 70, 127, 12, 5, 1, 0),
    (8, 64, 16, 128, 100, 0, 1, 0, 2, 0), (32, 64, 64, 256, 1, 65535, 1, 0, 1, 0)]


@pytest.mark.parametrize("p", MERGED, ids=lambda p: "_".join(map(str, p)))
def test_bf16_merged_causal(p):
    br, bc, M, N, g, off, sh, shard, wrap, tail = p
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, mask_type=8, q_group=g,
                   q_mask_offset=off, q_shards=sh, q_shard=shard, q_mask_wrap=wrap,
                   k_seq_tail_value=tail)
    q, k, v = bf16_inputs(cfg)
    for vt in (0, 2) if br >= 32 else (0,):  # the shuffle transpose needs 32 rows
        cfg["mat_v_transpose"] = vt
        check("bf16", q, k, v, None, cfg)
        check("bf16", *edge_inputs("bf16", cfg), None, cfg)


def stream_mask(cfg, kind="values"):
    """A bf16 mask of the rank of cfg: finite values, or 0 / -inf with rows and KV blocks that are
    hidden altogether, or a class of edge.lines per row."""
    M, N, rank = cfg["q_len"], cfg["kv_len"], cfg["mask_rank"]
    g = 64 if cfg["relpos_grid_width"] == 64 else 16
    shape = (cfg["mask_heads"],) + {1: (N,), 2: (M, N), 3: (M, 2 * g)}[rank]
    if kind == "lines":
        return ed.lines("bf16", shape)
    if kind == "neg_inf":
        m = np.where(RNG.random(shape) > 0.4, 0.0, -np.inf)
        m[..., :cfg["block_column_dim"]] = -np.inf
        if rank > 1:
            m[:, ::5] = -np.inf
        return bf16(m)
    return bf16(RNG.standard_normal(shape) * np.exp2(RNG.integers(-12, 4, shape)))


BAND = [  # br, bc, M, N, lo, hi, q_offset, q_shards, q_shard, q_wrap, tail
    (64, 64, 128, 256, 16, 16, 0, 1, 0, 2, 0), (32, 128, 64, 384, 150, 20, 256, 1, 0, 2, 90),
    (64, 64, 128, 512, 32, 48, 0, 4, 2, 2, 0), (64, 128, 64, 256, 0, 300, 30, 1, 0, 1, 50),
    (32, 64, 64, 256, 3, 0, 100, 0, 0, 1, 0), (32, 64, 32, 128, 1, 1, 4000, 1, 0, 1, 0)]


@pytest.mark.parametrize("mkind", [None, "values", "neg_inf"])
@pytest.mark.parametrize("p", BAND, ids=lambda p: "_".join(map(str, p)))
def test_bf16_band(p, mkind):
    br, bc, M, N, lo, hi, off, sh, shard, wrap, tail = p
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, mask_band_lo=lo,
                   mask_band_hi=hi, enable_sliding_window=2, q_mask_offset=off, q_shards=sh,
                   q_shard=shard, q_mask_wrap=wrap, k_seq_tail_value=tail,
                   mask_type=2 if mkind else 0, heads=2, mask_heads=2)
    q, k, v = bf16_inputs(cfg)
    got = check("bf16", q, k, v, stream_mask(cfg, mkind) if mkind else None, cfg)
    if off == 4000:  # no key in reach
        assert not got.any()


@pytest.mark.parametrize("mkind", ["values", "neg_inf"])
@pytest.mark.parametrize("p", [(64, 64, 128, 256, 0, 0), (32, 128, 64, 256, 97, 100),
                               (32, 64, 64, 192, 10, 0)], ids=lambda p: "_".join(map(str, p)))
def test_bf16_causal_mask(p, mkind):
    """The causal mask on top of a mask stream."""
    br, bc, M, N, off, tail = p
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, mask_type=1,
                   q_mask_offset=off, q_mask_wrap=2, k_seq_tail_value=tail, v_head_dim=32)
    q, k, v = bf16_inputs(cfg)
    check("bf16", q, k, v, stream_mask(cfg, mkind), cfg)


RANKS = [  # kind, br, bc, M, N, rank, grid width, tail
    ("bf16", 64, 64, 128, 128, 2, 0, 0), ("bf16", 32, 128, 64, 256, 2, 0, 77),
    ("bf16", 64, 128, 64, 256, 3, 14, 68), ("bf16", 32, 64, 32, 384, 3, 16, 0),
    ("bf16", 32, 64, 32, 192, 3, 2, 0), ("bf16", 64, 256, 64, 1024, 3, 64, 0),
    ("mx", 64, 64, 64, 128, 1, 0, 0), ("mx", 32, 128, 64, 256, 1, 0, 90),
    ("mx", 64, 128, 64, 256, 2, 0, 0), ("mx", 32, 64, 64, 128, 2, 0, 30)]


@pytest.mark.parametrize("alt_round", [0, 1])
@pytest.mark.parametrize("mkind", ["values", "neg_inf", "lines"])
@pytest.mark.parametrize("p", RANKS, ids=lambda p: "_".join(map(str, p)))
def test_mask_ranks(p, mkind, alt_round):
    kind, br, bc, M, N, rank, width, tail = p
    H = 16 if mkind == "lines" and rank == 1 else 2  # 16 rows of the mask at least
    cfg = base_cfg(block_row_dim=br, block_column_dim=bc, q_len=M, kv_len=N, mask_type=2,
                   mask_rank=rank, relpos_grid_width=width, k_seq_tail_value=tail, heads=H,
                   mask_heads=H, alt_round=alt_round, v_head_dim=32, alpha_bf16=0x3E35)
    if kind == "mx":
        q, k, v = (mx_pack(RNG.standard_normal((H,) + s)) for s in ((M, 64), (N, 64), (N, 32)))
    else:
        q, k, v = bf16_inputs(cfg)
    check(kind, q, k, v, stream_mask(cfg, mkind), cfg)


@pytest.mark.parametrize("kw", [
    dict(block_row_dim=64), dict(block_row_dim=8), dict(block_row_dim=1),
    dict(block_row_dim=32, enable_sliding_window=2, mask_band_lo=70, mask_band_hi=40,
         q_mask_offset=60, k_seq_tail_value=50),
    dict(block_row_dim=32, mask_type=1, q_mask_offset=90)],
    ids=["br64", "br8", "br1", "band", "causal"])
def test_bf16_key_mask_lines(kw):
    """A class of edge.lines per head in the mask of rank 1: the softmax over such scores."""
    cfg = base_cfg(**{**dict(block_column_dim=64, q_len=LINE_ROWS[kw["block_row_dim"]], kv_len=192,
                             v_head_dim=32, mask_type=2, heads=16, mask_heads=16), **kw})
    check("bf16", *bf16_inputs(cfg), stream_mask(cfg, "lines"), cfg)


def test_bf16_fp32_sum():
    """Br 1 and 8 keep the row sum in fp32: many KV blocks below half an ulp of the sum still
    add up."""
    for br in (1, 8):
        cfg = base_cfg(block_row_dim=br, block_column_dim=64, q_len=br, kv_len=64 * 300,
                       v_head_dim=32)
        got = check("bf16", *(np.zeros((1, r, w), np.uint16) for r, w in ((br, 64), (19200, 64))),
                    np.full((1, 19200, 32), 0x3F80, np.uint16), None, cfg)
        assert (got == 0x3F80).all()


# ---- state entries ---------------------------------------------------------------------------

STATE = [  # M, N, bc, d, q_offset, q_wrap, sliding, window, calls[, br]
    (64, 64, 64, 64, 63, 1, 0, 0, 3), (128, 128, 64, 128, 255, 1, 0, 0, 2),
    (64, 256, 64, 256, 511, 1, 0, 0, 2), (64, 192, 64, 64, 192, 1, 1, 1, 1),
    (128, 256, 128, 64, 128, 2, 1, 80, 2), (64, 128, 64, 64, 100, 1, 0, 0, 3),
    (64, 128, 64, 64, -1, 1, 0, 0, 2), (64, 64, 64, 64, -100, 1, 0, 0, 2),
    (16, 128, 64, 64, 100, 2, 0, 0, 3, 8), (3, 128, 64, 64, 200, 3, 1, 90, 2, 1)]


def state_cfg(p, call):
    M, N, bc, d, off, wrap, sl, w, calls = p[:9]
    return base_cfg(block_row_dim=p[9] if len(p) > 9 else 64, block_column_dim=bc, q_len=M,
                    kv_len=N, head_dim=d, v_head_dim=d, mask_type=1,
                    q_mask_offset=off - call * N, q_shards=1, q_mask_wrap=wrap,
                    enable_sliding_window=sl, sliding_window_size=w, alpha_bf16=0x3F80)


def state_inputs(cfg, calls, prior):
    M, N, d = cfg["q_len"], cfg["kv_len"], cfg["head_dim"]
    q = bf16(RNG.standard_normal((1, M, d)) * 0.25)
    kv = [(bf16(RNG.standard_normal((1, N, d)) * 0.25 + c * 0.5),
           bf16(RNG.standard_normal((1, N, d)) * 0.5)) for c in range(calls)]
    if prior:
        m = bf16(RNG.standard_normal((1, M)))
        l = bf16(RNG.random((1, M)) * 8 + 1)
        u = bf16(RNG.standard_normal((1, M, d)) * 4)
    else:
        m, l, u = np.full((1, M), 0xFF80, np.uint16), np.zeros((1, M), np.uint16), np.zeros(
            (1, M, d), np.uint16)
    return q, kv, (m, l, u)


def check_state_io(p, q, kv, st):
    """Successive calls on the (k, v) pairs kv, the state passed on and the last one final."""
    for c, (k, v) in enumerate(kv):
        cfg, final = dict(state_cfg(p, c), heads=len(q)), c == len(kv) - 1
        got = state_io_entry(q, k, v, *st, cfg, final)
        for g, w in zip(got, ga.flash_attention_state_io(q, k, v, *st, cfg, final)):
            same(g, w)
        st = got


def check_state_cache(q, k, v, st_g, st_w, cfg, flags):
    """One call from the entry's state st_g and the model's fp32 state st_w (updated in place);
    returns the entry's new state."""
    want = ga.flash_attention_state_cache(q, k, v, st_w, cfg, flags >> 1, flags & 1)
    st_g, got = state_cache_entry(q, k, v, st_g, cfg, flags)
    for g, w in zip(st_g, (f32_to_bf16(st_w[0]), f32_to_bf16(st_w[1]), st_w[2])):
        same(g, w)
    if flags & 1:
        same(got, want)
    return st_g


@pytest.mark.parametrize("prior", [0, 1])
@pytest.mark.parametrize("p", STATE, ids=lambda p: "_".join(map(str, p)))
def test_state_io(p, prior):
    q, kv, st = state_inputs(state_cfg(p, 0), p[8], prior)
    check_state_io(p, q, kv, st)


@pytest.mark.parametrize("flags", [(3, 0, 1), (3, 3, 1), (2, 1, 2)])
@pytest.mark.parametrize("p", STATE, ids=lambda p: "_".join(map(str, p)))
def test_state_cache(p, flags):
    calls = p[8]
    q, kv, _ = state_inputs(state_cfg(p, 0), calls, 0)
    M, d = p[0], p[3]
    st_w = (np.zeros((1, M), f32), np.zeros((1, M), f32), np.zeros((1, M, d), f32))
    st_g = (np.zeros((1, M), np.uint16), np.zeros((1, M), np.uint16), np.zeros((1, M, d), f32))
    for c, (k, v) in enumerate(kv):
        st_g = check_state_cache(q, k, v, st_g, st_w, state_cfg(p, c), flags[c])


# ---- argument checks ----------------------------------------------------------------

def test_bad_args():
    z = np.zeros(128 * 64 * 2, np.uint16)  # large enough for every tensor below

    def rc(name, cfg, *, q=z, out=z, mask=None, dtype=None, final=1, flags=3, null=None):
        c = Host(ctypes.byref(cstruct(cfg)))
        if name == "bf16" or name == "u8":
            args = (q, z, z, mask, out, *sizes(cfg), c)
        elif name == "q16":
            args = (q, NPU_U16 if dtype is None else dtype, z, z, mask, out, *sizes(cfg), c)
        elif name == "mx":
            args = (q, z, z, mask, out, *sizes(cfg), c)
        elif name == "state_io":
            args = (q, z, z, z, z, z, z, z, out, *sizes(cfg, False), c, final)
        else:
            args = (q, z, z, z, z, z, out, *sizes(cfg, False), c, flags)
        if null is not None:  # the null-th pointer
            at = [i for i, a in enumerate(args) if isinstance(a, (np.ndarray, Host))][null]
            args = args[:at] + (None,) + args[at + 1:]
        return raw_rc("npu_flash_attention_" + name, *args)

    bf = base_cfg()
    assert rc("bf16", bf) == 0
    for bad in [dict(block_column_dim=100), dict(q_len=63), dict(enable_qdq=1), dict(mask_type=7),
                dict(mask_type=2), dict(block_row_dim=2, m_granularity=2, q_len=64),
                dict(m_granularity=16), dict(mat_v_transpose=4),
                dict(alt_round=-1), dict(q_shards=3), dict(q_shard=1), dict(q_mask_wrap=65536),
                dict(mask_type=1, q_mask_offset=-1), dict(q_mask_offset=1 << 24),
                dict(enable_sliding_window=1), dict(enable_sliding_window=2, mask_type=1),
                dict(enable_sliding_window=3), dict(enable_sliding_window=-1),
                dict(mat_v_transpose=2, block_row_dim=8, m_granularity=8),
                dict(mask_rank=0), dict(mask_rank=4), dict(mask_rank=2),
                dict(k_seq_tail_value=129), dict(tile_k=0), dict(tile_k=256),
                dict(sliding_window_size=-1), dict(mask_heads=0),
                dict(kv_len=0), dict(head_dim=0), dict(block_row_dim=0), dict(block_row_dim=-64),
                dict(heads=1 << 32, q_len=1 << 32)]:
        assert rc("bf16", dict(bf, **bad)) == -1, bad
    assert rc("bf16", dict(bf, mask_type=2), mask=z) == 0
    assert rc("bf16", dict(bf, mask_type=2, mask_heads=1 << 57), mask=z) == -1
    # causal with q_group rows per position
    merged = dict(bf, mask_type=8, q_group=3)
    assert rc("bf16", merged) == 0
    for bad in [dict(q_group=0), dict(q_group=65536), dict(q_shards=0), dict(mat_v_transpose=1),
                dict(enable_sliding_window=1), dict(enable_sliding_window=2),
                dict(m_granularity=32), dict(block_row_dim=1, m_granularity=1)]:
        assert rc("bf16", dict(merged, **bad)) == -1, bad
    band = dict(bf, enable_sliding_window=2, mask_band_lo=5, mask_band_hi=1 << 28)
    assert rc("bf16", band) == 0
    assert rc("bf16", dict(band, mask_type=2), mask=z) == 0
    for bad in [dict(mask_band_lo=-1), dict(mask_band_hi=-1), dict(mask_band_hi=(1 << 28) + 1),
                dict(block_row_dim=8, m_granularity=8), dict(m_granularity=32),
                dict(mat_v_transpose=3), dict(mask_type=2), dict(mask_type=2, mask_rank=2)]:
        assert rc("bf16", dict(band, **bad), mask=z if "mask_rank" in bad else None) == -1, bad
    # causal with a mask, masks of rank 2 and 3
    causal = dict(bf, mask_type=1)
    assert rc("bf16", causal, mask=z) == 0
    for bad in [dict(enable_sliding_window=1), dict(block_row_dim=8, m_granularity=8),
                dict(mat_v_transpose=1), dict(m_granularity=32), dict(mask_rank=2)]:
        assert rc("bf16", dict(causal, **bad), mask=z) == -1, bad
    assert rc("q16", base_cfg(enable_qdq=1, mask_type=1), mask=z) == -1
    assert rc("u8", base_cfg(enable_qdq=1, mask_type=1), mask=z) == -1
    assert rc("mx", causal, mask=z) == -1
    tiles = dict(bf, mask_type=2, mask_rank=2)
    relpos = dict(tiles, mask_rank=3, relpos_grid_width=14)
    for cfg in (tiles, relpos, dict(relpos, relpos_grid_width=64)):
        assert rc("bf16", cfg, mask=z) == 0
        for bad in [dict(block_row_dim=8, m_granularity=8), dict(m_granularity=32),
                    dict(mat_v_transpose=1), dict(mask_heads=1 << 52)]:
            assert rc("bf16", dict(cfg, **bad), mask=z) == -1, bad
        assert rc("bf16", cfg) == -1
        assert rc("q16", dict(cfg, enable_qdq=1), mask=z) == -1
        assert rc("u8", dict(cfg, enable_qdq=1), mask=z) == -1
    for bad in [dict(relpos_grid_width=w) for w in (0, -2, 7, 18, 63, 66)] + [
            dict(relpos_grid_width=64, block_column_dim=192, kv_len=192),
            dict(relpos_grid_width=64, kv_len=4096 + 128)]:
        assert rc("bf16", dict(relpos, **bad), mask=z) == -1, bad
    for name, cfg in [("q16", base_cfg(enable_qdq=1)), ("u8", base_cfg(enable_qdq=1)), ("mx", bf),
                      ("state_io", base_cfg(mask_type=1)), ("state_cache", base_cfg(mask_type=1))]:
        assert rc(name, dict(cfg, block_row_dim=0)) == -1, name
    for name, cfg, pointers in [("bf16", bf, 5), ("q16", base_cfg(enable_qdq=1), 5),
                                ("u8", base_cfg(enable_qdq=1), 5), ("mx", bf, 5),
                                ("state_io", causal, 10), ("state_cache", causal, 8)]:
        for i in range(pointers):  # the tensors and cfg
            assert rc(name, cfg, null=i) == -1, (name, i)
        # negative sizes, tensors past int64 bytes
        for bad in [dict(heads=-1), dict(q_len=-64), dict(kv_len=-128), dict(head_dim=-64),
                    dict(v_head_dim=-64), dict(heads=1 << 58), dict(kv_len=1 << 57),
                    dict(head_dim=1 << 57), dict(v_head_dim=1 << 62)]:
            assert rc(name, dict(cfg, **bad)) == -1, (name, bad)
    # empty work (heads or q_len 0) is a no-op once the rest is valid; pointers stay required
    for empty in [dict(heads=0), dict(q_len=0)]:
        assert rc("bf16", dict(bf, **empty)) == 0, empty
        assert rc("bf16", dict(bf, **empty), q=None) == -1, empty
        assert rc("bf16", dict(bf, **empty, mask_type=2)) == -1, empty  # mask required
        assert rc("bf16", dict(bf, **empty, tile_k=0)) == -1, empty
    assert rc("q16", base_cfg(enable_qdq=1, q_len=0)) == 0
    assert rc("q16", base_cfg(enable_qdq=1, q_len=0), dtype=NPU_U8) == -1
    assert rc("u8", base_cfg(enable_qdq=1, heads=0)) == 0
    assert rc("mx", base_cfg(q_len=0)) == 0
    assert rc("mx", base_cfg(q_len=0), out=None) == -1
    assert rc("state_io", base_cfg(mask_type=1, heads=0)) == 0
    assert rc("state_io", base_cfg(mask_type=1, heads=0), out=None) == -1
    assert rc("state_cache", base_cfg(mask_type=1, q_len=0)) == 0
    assert rc("state_cache", base_cfg(mask_type=1, q_len=0), q=None) == -1

    q16 = base_cfg(enable_qdq=1)
    assert rc("q16", q16) == 0
    assert rc("q16", q16, dtype=NPU_I16) == 0
    assert rc("q16", q16, dtype=NPU_U8) == -1
    # int16 is built for qdq 1 without a mask only
    assert rc("q16", dict(q16, enable_qdq=2, m_granularity=16), dtype=NPU_I16) == -1
    assert rc("q16", dict(q16, mask_type=2), mask=z, dtype=NPU_I16) == -1
    assert rc("q16", dict(q16, mask_type=1), dtype=NPU_I16) == -1
    qdq2 = dict(q16, enable_qdq=2, m_granularity=16)
    fine = dict(qdq2, block_row_dim=8, m_granularity=8)
    for good in [qdq2, fine, dict(fine, mask_type=1, mat_v_transpose=1),
                 dict(qdq2, block_row_dim=1, m_granularity=1, mask_type=1),
                 dict(qdq2, mask_type=1)]:
        assert rc("q16", good) == 0, good
    for bad in [dict(mask_type=2), dict(mat_v_transpose=2), dict(mat_v_transpose=3),
                dict(m_granularity=16), dict(mask_type=7),
                dict(block_row_dim=2, m_granularity=2), dict(mask_type=1, enable_sliding_window=1)]:
        assert rc("q16", dict(fine, **bad), mask=z) == -1, bad
    assert rc("q16", fine, dtype=NPU_I16) == -1
    assert rc("q16", dict(qdq2, mask_type=2), mask=z) == 0
    for bad in [dict(enable_qdq=0), dict(enable_qdq=2), dict(m_granularity=16),
                dict(block_row_dim=8), dict(block_row_dim=8, m_granularity=8, mask_type=1),
                dict(block_row_dim=8, m_granularity=8, mat_v_transpose=1),
                dict(block_row_dim=8, m_granularity=16, enable_qdq=2),
                dict(mat_v_transpose=3), dict(mask_type=8, q_group=2),
                dict(enable_sliding_window=2), dict(mat_v_transpose=2, m_granularity=8),
                dict(enable_qdq=2, m_granularity=16, mat_v_transpose=2),
                dict(enable_qdq=2, m_granularity=16, mask_type=1, enable_sliding_window=1)]:
        assert rc("q16", dict(q16, **bad)) == -1, bad
    assert rc("q16", dict(q16, block_row_dim=8, m_granularity=8)) == 0
    assert rc("q16", dict(q16, block_row_dim=8, m_granularity=8), dtype=NPU_I16) == -1

    u8 = base_cfg(enable_qdq=1)
    assert rc("u8", u8) == 0
    for bad in [dict(enable_qdq=0), dict(enable_qdq=2, mask_type=7), dict(mask_type=1),
                dict(mask_type=7, q_group_size=0), dict(mask_type=7, q_shards=0),
                dict(block_row_dim=2, m_granularity=2, mat_v_transpose=1),
                dict(enable_sliding_window=2), dict(mat_v_transpose=2), dict(mat_v_transpose=3)]:
        assert rc("u8", dict(u8, **bad)) == -1, bad
    u8 = dict(u8, enable_qdq=2)
    small = {br: dict(block_row_dim=br, m_granularity=br) for br in (1, 2, 8, 32)}
    grouped = dict(mask_type=7, block_column_dim=64, kv_len=64)
    for good in [{}, small[1], dict(small[2], mat_v_transpose=1), dict(small[8], mask_type=1),
                 small[32], dict(mat_v_transpose=3), grouped,
                 dict(small[8], **grouped), dict(grouped, mat_v_transpose=1)]:
        assert rc("u8", dict(u8, **good)) == 0, good
    assert rc("u8", dict(u8, mask_type=2), mask=z) == 0
    for bad in [small[2], dict(small[2], mat_v_transpose=1, mask_type=1),
                dict(small[32], m_granularity=64), dict(small[32], mask_type=2),
                dict(small[32], mat_v_transpose=3),
                dict(mat_v_transpose=2), dict(mat_v_transpose=3, mask_type=1),
                
                dict(grouped, mat_v_transpose=3), dict(grouped, kv_len=128),
                dict(grouped, block_column_dim=128, kv_len=128), dict(grouped, q_shards=0),
                dict(grouped, kv_group_size=0), dict(small[1], **grouped),
                dict(mask_type=1, enable_sliding_window=1)]:
        assert rc("u8", dict(u8, **bad), mask=z if bad.get("mask_type") == 2 else None) == -1, bad

    mx = base_cfg()
    assert rc("mx", mx) == 0
    assert rc("mx", dict(mx, mask_type=1, enable_sliding_window=1)) == 0
    for bad in [dict(head_dim=32), dict(v_head_dim=12), dict(mask_type=2),
                dict(mask_type=7, block_row_dim=2, m_granularity=2, q_len=64),
                dict(mat_v_transpose=2), dict(enable_sliding_window=2),
                dict(mask_type=8, q_group=1)]:
        assert rc("mx", dict(mx, **bad)) == -1, bad
    assert rc("mx", dict(mx, mask_type=2), mask=z) == 0
    assert rc("mx", dict(mx, mask_type=2, mask_rank=2), mask=z) == 0
    for bad in [dict(mask_rank=3, relpos_grid_width=14), dict(mat_v_transpose=1),
                dict(block_row_dim=8, m_granularity=8), dict(m_granularity=32)]:
        assert rc("mx", dict(mx, mask_type=2, **bad), mask=z) == -1, bad

    st = base_cfg(mask_type=1, q_mask_offset=-5)  # relative positions may be negative
    assert rc("state_io", st) == 0
    for off, want in [(1 << 62, 0), (-(1 << 62), 0), ((1 << 62) + 1, -1), ((1 << 63) - 1, -1),
                      (-(1 << 63), -1)]:
        assert rc("state_io", dict(st, q_mask_offset=off)) == want, off
        assert rc("state_cache", dict(st, q_mask_offset=off)) == want, off
    assert rc("state_io", st, final=2) == -1
    assert rc("state_io", dict(st, mask_type=0)) == -1
    assert rc("state_io", st, out=None) == -1
    assert rc("state_cache", st) == 0
    assert rc("state_cache", st, flags=4) == -1
    assert rc("state_cache", dict(st, k_seq_tail_value=5)) == -1
    assert rc("state_cache", st, flags=1, out=None) == -1
    assert rc("state_cache", st, flags=2, out=None) == 0


# ---- special values, bit for bit ------------------------------------------------------

@pytest.mark.parametrize("mt", [0, 1])
@pytest.mark.parametrize("br,vt", [(64, 0), (64, 1), (8, 0), (1, 0)])
def test_bf16_lines(br, vt, mt):
    """Q, K and V of edge.lines, then ordinary values with a few specials."""
    cfg = base_cfg(block_row_dim=br, block_column_dim=64, q_len=LINE_ROWS[br], kv_len=128,
                   v_head_dim=64 if br > 1 else 32, mask_type=mt, q_mask_offset=70, heads=16,
                   mat_v_transpose=vt, alpha_bf16=0x3F80, q_shards=int(br > 1))
    for cfg["heads"], cfg["q_len"] in line_sizes(br)[::-1]:
        check("bf16", *edge_inputs("bf16", cfg), None, cfg)
    # a NaN in K reaches every row of its head: few of them
    H, M, N, d, dv = (cfg[n] for n in ("heads", "q_len", "kv_len", "head_dim", "v_head_dim"))
    check("bf16", ed.mixed("bf16", (H, M, d), 0.002, 0), ed.mixed("bf16", (H, N, d), 0.0002, 1),
          ed.mixed("bf16", (H, N, dv), 0.0002, 2), None, cfg)


@pytest.mark.parametrize("br", [64, 1])
@pytest.mark.parametrize("kind", ["bf16", "mx"])
def test_special_scale(kind, br):
    cfg = base_cfg(block_row_dim=br, block_column_dim=64, q_len=64 if br > 1 else 2, kv_len=128)
    x = edge_inputs(kind, cfg)  # one head: ordinary keys
    for alpha in ed.special("bf16"):
        cfg["alpha_bf16"] = int(alpha)
        check(kind, *x, None, cfg)


@pytest.mark.parametrize("br", [64, 8, 1])
@pytest.mark.parametrize("case", ["all_inf_mask", "first_block_masked",
                                  "window", "pos_inf_mask"])
def test_bf16_masked_rows(br, case):
    """Rows whose scores are all -inf (in the first block, or in every block)."""
    cfg = base_cfg(block_row_dim=br, block_column_dim=64, q_len=Q_ROWS[br], kv_len=192,
                   v_head_dim=32)
    mask = None
    if case in ("all_inf_mask", "first_block_masked", "pos_inf_mask"):
        cfg.update(mask_type=2)
        mask = np.zeros((1, 192), np.uint16)
        if case == "all_inf_mask":
            mask[:] = 0xFF80
        elif case == "first_block_masked":
            mask[:, :64] = 0xFF80
        else:
            mask[:, ::5] = 0x7F80
            mask[:, :64] = 0xFF80
    else:
        cfg.update(mask_type=1, q_mask_offset=130, q_shards=1 if br > 1 else 0,
                   enable_sliding_window=1,
                   sliding_window_size=1, k_seq_tail_value=5)
    check("bf16", *bf16_inputs(cfg), mask, cfg)


def qdq_cfg(kind, qdq, **kw):
    br = kw.get("block_row_dim", 32)
    return base_cfg(**{**dict(enable_qdq=qdq, block_row_dim=br, q_len=br, block_column_dim=64,
                              m_granularity=16 if qdq == 2 and kind == "q16" and br >= 32 else br,
                              kv_len=128), **kw})


QDQ_COEFFS = [("matmul_qk_c", 4), ("matmul_pv_c", 4), ("ofm_c1", 0), ("p_c1", 0)]  # name, length


def qdq_inputs(kind, cfg):
    """Ordinary codes of kind; sets the coefficients of cfg."""
    if kind == "u8":
        return u8_inputs(cfg)
    q, k, v, zp = q16_inputs(cfg, 0)
    qdq_coeffs(cfg, zp)
    return q, k, v


@pytest.mark.parametrize("kind", ["q16", "u8"])
@pytest.mark.parametrize("qdq,field,length", [(m, *f) for m in (1, 2) for f in QDQ_COEFFS[:m + 2]])
def test_qdq_special_coeffs(kind, qdq, field, length):
    """One coefficient at a time from COEFS, on ordinary integer inputs."""
    cfg = qdq_cfg(kind, qdq, alt_round=1)
    q, k, v = qdq_inputs(kind, cfg)
    if field == "matmul_pv_c" and qdq == 1:
        length = 2  # c2 and c3 are not read
    for val in ed.COEFS:
        for i in range(max(length, 1)):
            new = [val if j == i else c for j, c in enumerate(cfg[field])] if length else val
            check(kind, q, k, v, None, {**cfg, field: new})


@pytest.mark.parametrize("p", [("q16", 1, 32, 0, 2), ("q16", 1, 32, 1, 0), ("q16", 1, 1, 0, 0),
                               ("q16", 2, 32, 0, 0), ("q16", 2, 8, 0, 1), ("q16", 2, 1, 0, 0),
                               ("u8", 1, 32, 0, 0), ("u8", 1, 1, 0, 0), ("u8", 1, 1, 0, 1),
                               ("u8", 2, 32, 0, 0), ("u8", 2, 1, 0, 0), ("u8", 2, 2, 0, 1),
                               ("u8", 2, 8, 0, 1), ("u8", 2, 64, 0, 3)],
                         ids=lambda p: "_".join(map(str, p)))
def test_qdq_lines(p):
    """Codes of edge.lines around a middle zero point; then the ends of the output offset."""
    kind, qdq, br, signed, vt = p
    cfg = qdq_cfg(kind, qdq, block_row_dim=br, q_len=LINE_ROWS[br], signed=signed, heads=16,
                  mat_v_transpose=vt, v_head_dim=32)
    hi = 255 if kind == "u8" else 65535
    mid, s = 0 if signed else hi // 2 + 1, 8 / hi  # real values in +-4
    qdq_coeffs(cfg, (mid,) * 3, s=(s, s, s), so=s, zo=mid, p_scale=1 / hi, u8=kind == "u8")
    check(kind, *edge_inputs(kind, cfg), None, cfg)
    cfg["heads"] = 1
    x = edge_inputs(kind, cfg)
    for zo in (0, 0xFFFF, 0x8000, hi + 1, 0x7FFF):
        cfg.update(ofm_c0=zo & 0xFFFF, p_c0=zo & 0xFFFF)
        check(kind, *x, None, cfg)


# the masks of the qdq 2 kernels: KV tail, causal with one position, one or several Q shards
CAUSAL2 = dict(mask_type=1, block_column_dim=128, kv_len=256)
QDQ2_MASKS = {
    "tail": dict(block_column_dim=192, kv_len=384, k_seq_tail_value=70),
    "tail_high": dict(block_column_dim=64, k_seq_tail_value=41),
    "tail_tiles": dict(block_column_dim=192, kv_len=192, k_seq_tail_value=64),
    "decode": dict(CAUSAL2, q_mask_offset=161, q_shards=0),
    "causal": dict(CAUSAL2, q_mask_offset=64, q_len=128, q_mask_wrap=2),
    "causal_shards": dict(CAUSAL2, q_mask_offset=0, q_shards=2, q_shard=1),
    "causal_tail": dict(CAUSAL2, q_mask_offset=128, k_seq_tail_value=100)}
QDQ2_KERNELS = [("q16", br, vt) for br, vt in ((1, 0), (8, 1), (32, 1), (64, 0), (64, 1))] + [
    ("u8", br, vt) for br, vt in ((1, 0), (2, 1), (8, 0), (32, 0), (64, 0), (64, 1), (64, 3))]


@pytest.mark.parametrize("mask", QDQ2_MASKS)
@pytest.mark.parametrize("p", QDQ2_KERNELS, ids=lambda p: "%s_br%d_vt%d" % p)
def test_qdq2_masks(p, mask):
    """Every mask on ordinary codes, on codes of edge.lines and edge.mixed, then with scores that
    are infinite or NaN before the mask."""
    kind, br, vt = p
    kw = QDQ2_MASKS[mask]
    if "mask_type" in kw and (br == 2 or vt == 3):
        pytest.skip("no causal mask")
    cfg = qdq_cfg(kind, 2, **{**dict(block_row_dim=br, mat_v_transpose=vt, v_head_dim=32), **kw})
    x = qdq_inputs(kind, cfg)
    check(kind, *x, None, cfg)
    qk = cfg["matmul_qk_c"]
    for i in range(4):
        for val in (np.nan, np.inf, -np.inf, 3e38, -3e38, 1e34):
            new = [val if j == i else c for j, c in enumerate(qk)]
            check(kind, *x, None, dict(cfg, matmul_qk_c=new))
    hi = 255 if kind == "u8" else 65535
    qdq_coeffs(cfg, (hi // 2 + 1,) * 3, s=(8 / hi,) * 3, so=8 / hi, zo=hi // 2, p_scale=1 / hi,
               u8=kind == "u8")
    cfg["heads"] = 4 if br > 8 else 2
    check(kind, *edge_inputs(kind, cfg), None, cfg)
    H, M, N, d, dv = (cfg[n] for n in ("heads", "q_len", "kv_len", "head_dim", "v_head_dim"))
    t = "u8" if kind == "u8" else "u16"
    shapes = (H, M, d), (H, N, d), (H, N, dv)
    check(kind, *(ed.mixed(t, s, 0.05, i) for i, s in enumerate(shapes)), None, cfg)


@pytest.mark.parametrize("p,by_offset", [
    (("q16", 0, "tail"), False), (("q16", 1, "tail"), True), (("q16", 0, "decode"), False),
    (("q16", 1, "decode"), True), (("u8", 0, "tail"), False), (("u8", 3, "tail"), True),
    (("u8", 0, "decode"), True)], ids=str)
def test_qdq2_hidden_overflow(p, by_offset):
    """A hidden key whose score is past the bf16 range: hidden by the offset of the K sums it has
    no effect, an added -inf leaves a NaN."""
    kind, vt, mask = p
    cfg = qdq_cfg(kind, 2, **{**dict(block_row_dim=64, mat_v_transpose=vt), **QDQ2_MASKS[mask],
                              "q_len": 64})
    assert ga.masks_by_offset(kind, cfg) == by_offset
    q, k, v = qdq_inputs(kind, cfg)
    q, k = np.full_like(q, 255), np.zeros_like(k)
    last = cfg["q_mask_offset"] if mask == "decode" else (
        cfg["kv_len"] - cfg["block_column_dim"] + cfg["k_seq_tail_value"] - 1)
    cfg.update(matmul_qk_c=[0.0, 0.0, 1e33, 0.0], ofm_c0=77)
    plain = check(kind, q, k, v, None, cfg)
    k[:, last + 1:] = 255
    assert (check(kind, q, k, v, None, cfg) == plain).all() == by_offset


GROUPED2 = [  # br, q_group, kv_group, q_offset, q_shards, q_shard, q_wrap, tail, mat_v_transpose
    (8, 3, 10, 0, 1, 0, 2, 0, 0), (8, 12, 20, 0, 2, 1, 2, 60, 1), (32, 3, 16, 0, 1, 0, 1, 48, 0),
    (32, 4, 5, 7, 2, 1, 2, 0, 1), (64, 7, 9, 0, 1, 0, 1, 41, 0), (64, 8, 16, 0, 1, 0, 2, 20, 1),
    (64, 1, 1, 40, 4, 3, 2, 30, 0), (64, 100, 64, 90, 1, 0, 2, 5, 1),
    (64, 5, 100, 0, 1, 0, 1, 0, 0)]


@pytest.mark.parametrize("p", GROUPED2, ids=lambda p: "_".join(map(str, p)))
def test_qdq2_grouped(p):
    """Grouped mask with rows past the last valid key; also with infinite and NaN scores."""
    br, qg, kg, off, sh, shard, wrap, tail, vt = p
    cfg = qdq_cfg("u8", 2, block_row_dim=br, q_len=2 * br, kv_len=64, mask_type=7, q_group_size=qg,
                  kv_group_size=kg, q_mask_offset=off, q_shards=sh, q_shard=shard, q_mask_wrap=wrap,
                  k_seq_tail_value=tail, mat_v_transpose=vt)
    x = u8_inputs(cfg)
    got = check("u8", *x, None, cfg)
    pos = off + (shard + sh * (np.arange(2 * br) // br % wrap)) * br + np.arange(2 * br) % br
    past = np.flatnonzero(pos // qg > ((tail or 64) - 1) // kg)
    if len(past):  # such rows depend on V: they see keys
        v = x[2].copy()
        v[:, ((tail or 64) - 1) // kg * kg:tail or 64] ^= 0x40
        assert (check("u8", x[0], x[1], v, None, cfg) != got)[0, past].any(axis=1).all()
    for i in range(4):
        for val in (np.nan, np.inf, 3e38, -3e38):
            new = [val if j == i else c for j, c in enumerate(cfg["matmul_qk_c"])]
            check("u8", *x, None, dict(cfg, matmul_qk_c=new))
    check("u8", *(ed.mixed("u8", a.shape, 0.05, i) for i, a in enumerate(x)), None, cfg)


@pytest.mark.parametrize("kind", ["q16", "u8"])
def test_qdq_mask_dequant(kind):
    """Edge codes in the mask, one dequantization coefficient at a time from COEFS."""
    cfg = qdq_cfg(kind, 1, mask_type=2)
    q, k, v = qdq_inputs(kind, cfg)
    mask = ed.edge("u16", (1, 128))
    for c in ed.COEFS:
        for c0, c1 in ((c, 0.5), (1e-4, c)):
            check(kind, q, k, v, mask, dict(cfg, mask_dequant_c0=c0, mask_dequant_c1=c1))


@pytest.mark.parametrize("p", [(64, 0, 0), (64, 0, 3), (64, 1, 1), (8, 1, 0), (1, 0, 0), (1, 1, 1)],
                         ids=lambda p: "br%d_mask%d_vt%d" % p)
def test_mx_lines(p):
    """Blocks of edge.lines in Q, K and V, then edge exponents and mantissas in one of them."""
    br, mt, vt = p
    cfg = base_cfg(block_row_dim=br, block_column_dim=64, q_len=LINE_ROWS[br], kv_len=128, heads=16,
                   mask_type=mt, mat_v_transpose=vt, q_mask_offset=70, q_shards=int(br > 1))
    for cfg["heads"], cfg["q_len"] in line_sizes(br):
        check("mx", *edge_inputs("mx", cfg), None, cfg)
    cfg["heads"] = 1
    x = [mx_pack(RNG.standard_normal(s)) for s in (
        (1, cfg["q_len"], 64), (1, 128, 64), (1, 64, 128) if vt else (1, 128, 64))]
    for i, a in enumerate(x):
        b = ed.blocks("bfp16", a.size // 9, i).reshape(a.shape)
        check("mx", *x[:i], b, *x[i + 1:], None, cfg)


# ---- special values in the state entries ------------------------------------------------------

# rows as in STATE: a plain one, a sliding window, fully masked rows (negative offsets), three
# calls, two q rows per mask row
STATE_EDGE = [(64, 64, 64, 32, 63, 1, 0, 0, 2), (64, 128, 64, 32, 128, 1, 1, 80, 2),
              (64, 64, 64, 32, -1, 1, 0, 0, 2), (64, 128, 64, 32, 100, 1, 0, 0, 3),
              (16, 128, 64, 32, 100, 2, 0, 0, 2, 8)]


def state_edge_inputs(p, qkv, u_type):
    """q, the (k, v) of the calls and a prior state for 16 heads. The state is elementwise: with
    64 rows every pair of edge values meets in m and l. qkv: "normal" or "lines"."""
    H, M, N, d, calls = 16, p[0], p[1], p[3], p[8]
    cfg = dict(state_cfg(p, 0), heads=H)
    q, k, v = edge_inputs("bf16", cfg) if qkv == "lines" else bf16_inputs(cfg)
    kv = [(np.roll(k, c, axis=0), np.roll(v, c, axis=2)) for c in range(calls)]
    return q, kv, (*(ed.edge("bf16", (H, M), i) for i in (0, 1)), ed.edge(u_type, (H, M, d), 2))


@pytest.mark.parametrize("qkv", ["normal", "lines"])
@pytest.mark.parametrize("p", STATE_EDGE, ids=lambda p: "_".join(map(str, p)))
def test_state_io_edge(p, qkv):
    check_state_io(p, *state_edge_inputs(p, qkv, "bf16"))


@pytest.mark.parametrize("qkv", ["normal", "lines"])
@pytest.mark.parametrize("p", STATE_EDGE, ids=lambda p: "_".join(map(str, p)))
def test_state_cache_edge(p, qkv):
    """Each call's model starts from the state the entry holds."""
    q, kv, st = state_edge_inputs(p, qkv, "f32")
    for c, (k, v) in enumerate(kv):
        st_w = (bf16_to_f32(st[0]), bf16_to_f32(st[1]), st[2].copy())
        cfg = dict(state_cfg(p, c), heads=len(q))
        st = check_state_cache(q, k, v, st, st_w, cfg, int(c == len(kv) - 1))

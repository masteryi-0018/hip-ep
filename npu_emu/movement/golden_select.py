# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for select.h."""

import numpy as np

from golden_block_fp import encode_bfp16
from golden_float_cvt import (bf16_to_f32, encode_float, f32_to_fp8, fp8_to_f32, load_float,
                              max_finite, min_normal, store_float)
from golden_int_round import Rnd
from golden_mac import fma_q, mul_q, sub16
from golden_minmax import (above, cmp_max16, cmp_min16, max16, min16, reduce16, vclamp, vmax,
                            vmin)
from golden_mmac import decode_bfp16_bf16, fp8_decode_identity
from golden_quant import activate_f32, kQdqActNone, quant

BF16, F16 = "bf16", "f16"


# start values of the half-float reductions, as codes
MIN_NORMAL = {t: int(encode_float(min_normal(t), t)) for t in (BF16, F16)}
MAX_FINITE = {t: int(encode_float(max_finite(t), t)) for t in (BF16, F16)}
LOWEST = {t: int(encode_float(-max_finite(t), t)) for t in (BF16, F16)}


def _fp8_unary(codes, op, scale, lo=0.0, hi=0.0):
    """op: 'abs' | 'neg' | 'clip'; rounds half away from zero."""
    c = np.asarray(codes, np.uint8)
    v = fp8_decode_identity(c & 0x7F if op == "abs" else c)
    v = mul_q(v, np.float32(scale))
    if op == "clip":
        v = vclamp(v, np.float32(lo), np.float32(hi))
    return f32_to_fp8(v, Rnd.kHalfAway)


def _compare(op, fa, fb):
    r = fa == fb if op == "equal" else fa > fb if op == "greater" else fa >= fb
    return r.astype(np.int8)


def _arg_reduce(x, axis, is_max, init, bits, sticky=False):
    """x: float64 (H, W, C). Per lane (c % 64 for axis C) the first strict improvement
    over `init`; indices modulo 2^bits; for axis C the smallest wrapped index among
    the lanes holding the overall best. `sticky`: a NaN makes the lane NaN, nothing is
    better afterwards, and a NaN lane along C gives the largest index."""
    with np.errstate(invalid="ignore"):
        x = np.asarray(x, np.float64)
    mod = 1 << bits

    def scan(v):  # v: (..., N) -> best value and first index per lane
        m = np.full(v.shape[:-1], init, np.float64)
        idx = np.zeros(v.shape[:-1], np.int64)
        with np.errstate(invalid="ignore"):
            for i in range(v.shape[-1]):
                upd = v[..., i] > m if is_max else v[..., i] < m
                m = np.where(upd | (sticky & np.isnan(v[..., i])), v[..., i], m)
                idx = np.where(upd, i, idx)
        return m, idx

    if axis != 2:
        _, idx = scan(np.moveaxis(x, axis, -1))
        return idx % mod
    H, W, C = x.shape
    nch = -(-C // 64)
    pad = nch * 64 - C
    xp = np.concatenate([x, np.full((H, W, pad), init)], axis=2) if pad else x  # never better
    lanes = xp.reshape(H, W, nch, 64).transpose(0, 1, 3, 2)      # (H, W, lane, chunk)
    m, chunk = scan(lanes)
    present = np.arange(64) < C                                  # lanes with elements
    best = np.where(present, m, -np.inf if is_max else np.inf)
    best = best.max(axis=-1, keepdims=True) if is_max else best.min(axis=-1, keepdims=True)
    hit = present & ((m >= best) if is_max else (m <= best))
    cand = ((chunk * 64) % mod + np.arange(64)) % mod
    res = np.where(hit, cand, mod).min(axis=-1)
    return np.where(np.isnan(m).any(axis=-1), 0xFFFFFFFF, res)


def _index_out(idx, out_t):
    """Indices as 'u8' / 'u16' / 'u32' / 'i64' (zero-extended) or 'f32'."""
    idx = np.asarray(idx, np.int64)
    if out_t == "f32":
        return idx.astype(np.float32)
    dt = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "i64": np.int64}[out_t]
    return dt(idx & 0xFFFF)


def _reduce_half(bits, t, axes, is_max, init):
    """axes bitmask: 1 = C, 2 = W, 4 = H; from the start value `init`, the first NaN kept; along
    C alone 64 lanes over the channels, then the vector reduce."""
    b = np.asarray(bits, np.uint16)
    op = max16 if is_max else min16
    if axes == 1:
        H, W, C = b.shape
        lanes = np.full((H, W, 64), init, np.uint16)
        for c in range(C):
            lanes[..., c % 64] = op(lanes[..., c % 64], b[..., c], t)
        return reduce16(lanes, is_max, t)
    ax = tuple(a for a, bit in ((0, 4), (1, 2), (2, 1)) if axes & bit)
    moved = np.moveaxis(b, ax, tuple(range(3 - len(ax), 3)))
    keep = moved.shape[:3 - len(ax)]
    flat = moved.reshape(keep + (-1,))
    r = np.full(keep, init, np.uint16)
    for j in range(flat.shape[-1]):
        r = op(r, flat[..., j], t)
    return r


def _windows(x, kh, kw, sh, sw):
    """(Ho, Wo, kh*kw, C) taps in row-major window order."""
    Hi, Wi, C = x.shape
    Ho, Wo = (Hi - kh) // sh + 1, (Wi - kw) // sw + 1
    taps = [x[ty:ty + (Ho - 1) * sh + 1:sh, tx:tx + (Wo - 1) * sw + 1:sw] for ty in range(kh)
            for tx in range(kw)]
    return np.stack(taps, axis=2)


def _running_max(taps, t):
    """Vector max of t codes over axis 2, from the first tap."""
    m = taps[:, :, 0]
    for k in range(1, taps.shape[2]):
        m = max16(m, taps[:, :, k], t)
    return m


def _fp8_requant(m, c0, c2, act=kQdqActNone, lo=0.0, hi=0.0):
    """Row-decode the fp8 maxima, fma, the activation, round half to even."""
    v = fp8_decode_identity(m, row=m.shape[-1])
    return f32_to_fp8(activate_f32(fma_q(v, np.float32(c2), np.float32(c0)), act, lo, hi))


def _topk(vals, raw, W, K, largest, sentinel, sentinel_raw, bits):
    """vals: float64 (rows, W); raw: the same elements as stored. Returns (values, indices)."""
    rows = vals.shape[0]
    Wp = -(-W // 64) * 64
    mod = 1 << bits
    out_v = np.empty((rows, K), raw.dtype)
    out_i = np.empty((rows, K), np.int64)
    for r in range(rows):
        v = np.full(Wp, sentinel, np.float64)
        with np.errstate(invalid="ignore"):
            v[:W] = vals[r]
        rv = np.full(Wp, sentinel_raw, raw.dtype)
        rv[:W] = raw[r]
        lanes, lraw = v.reshape(-1, 64), rv.reshape(-1, 64)
        for k in range(K):
            m = np.full(64, sentinel)
            mr = np.full(64, sentinel_raw, raw.dtype)
            idx = np.zeros(64, np.int64)
            with np.errstate(invalid="ignore"):
                for i in range(lanes.shape[0]):
                    x = lanes[i]
                    up = x > m if largest else x < m                 # index: strict IEEE
                    idx = np.where(up, (i * 64) % mod, idx)
                    # value: zero order; a NaN element replaces it (the last NaN of the lane)
                    vu = np.isnan(x) | (above(x, m) if largest else above(m, x))
                    m, mr = np.where(vu, x, m), np.where(vu, lraw[i], mr)
                fm, fr = m.copy(), mr.copy()
                while fm.size > 1:                                   # fold by halves
                    h = fm.size // 2
                    lo, hi = fm[:h], fm[h:]
                    better_hi = above(hi, lo) if largest else above(lo, hi)
                    take = ~np.isnan(lo) & (np.isnan(hi) | better_hi)
                    fm, fr = np.where(take, hi, lo), np.where(take, fr[h:], fr[:h])
                best, bestr = fm[0], fr[0]
                hit = m >= best if largest else m <= best
            res = int(np.where(hit, (idx + np.arange(64)) % mod, mod).min())
            res = mod - 1 if res == mod else res                     # a NaN best: no lane hits
            out_v[r, k], out_i[r, k] = bestr, res
            if res < Wp:
                lanes.reshape(-1)[res] = sentinel
                lraw.reshape(-1)[res] = sentinel_raw
    return out_v, out_i


# ---- one model per entry; t is 'bf16' / 'f16', codes are raw bits

def elementwise_abs_bf16(bits):
    return np.asarray(bits, np.uint16) & np.uint16(0x7FFF)


def elementwise_neg_bf16(bits, t):
    """0 - x as a 16-bit vector subtract."""
    return sub16(np.uint16(0), bits, t)


def elementwise_clip_bf16(bits, t, f_min, f_max):
    lo, hi = store_float(np.float32(f_min), t), store_float(np.float32(f_max), t)
    return min16(max16(bits, lo, t), hi, t)


def elementwise_abs_fp8(codes, ifm_coeff):
    return _fp8_unary(codes, "abs", ifm_coeff)


def elementwise_neg_fp8(codes, ifm_coeff):
    return _fp8_unary(codes, "neg", ifm_coeff)


def elementwise_clip_fp8(codes, input_coeff, output_min, output_max):
    return _fp8_unary(codes, "clip", input_coeff, output_min, output_max)


def _bcast_half(op):
    """The operands [H|1][W|1][C|1] broadcast (numpy rules)."""
    def model(a, b, t):
        if op in ("max", "min"):
            return (cmp_max16 if op == "max" else cmp_min16)(a, b, t)
        return _compare(op, load_float(a, t), load_float(b, t))
    return model


def _bcast_fp8(op):
    """Each operand is row-decoded in rows of 8 channels within its own pixels."""
    def model(a, b, ifm1_coeff, ifm2_coeff):
        fa = mul_q(fp8_decode_identity(a, row=a.shape[-1]), np.float32(ifm1_coeff))
        fb = mul_q(fp8_decode_identity(b, row=b.shape[-1]), np.float32(ifm2_coeff))
        if op in ("max", "min"):
            return f32_to_fp8((vmax if op == "max" else vmin)(fa, fb), Rnd.kHalfAway)
        return _compare(op, fa, fb)
    return model


elementwise_broadcasting3d_equal_bf16 = _bcast_half("equal")
elementwise_broadcasting3d_greater_bf16 = _bcast_half("greater")
elementwise_broadcasting3d_greater_or_equal_bf16 = _bcast_half("greater_or_equal")
elementwise_broadcasting3d_max_bf16 = _bcast_half("max")
elementwise_broadcasting3d_min_bf16 = _bcast_half("min")
elementwise_broadcasting3d_equal_fp8 = _bcast_fp8("equal")
elementwise_broadcasting3d_greater_fp8 = _bcast_fp8("greater")
elementwise_broadcasting3d_greater_or_equal_fp8 = _bcast_fp8("greater_or_equal")
elementwise_broadcasting3d_max_fp8 = _bcast_fp8("max")
elementwise_broadcasting3d_min_fp8 = _bcast_fp8("min")

AXIS_OF = {4: 0, 2: 1, 1: 2}   # axis_flags -> numpy axis of (H, W, C)


def _arg_int(x, axis_flags, out_t, is_max, bits):
    info = np.iinfo(np.asarray(x).dtype)
    init = float(info.min if is_max else info.max)
    return _index_out(_arg_reduce(np.asarray(x, np.float64), AXIS_OF[axis_flags], is_max, init,
                                  bits), out_t)


def _arg_half(bits_in, t, axis_flags, out_t, is_max):
    init = load_float(np.uint16((MIN_NORMAL if is_max else MAX_FINITE)[t]), t)
    return _index_out(_arg_reduce(load_float(bits_in, t), AXIS_OF[axis_flags], is_max, init,
                                  8 if out_t == "u8" else 16, sticky=True), out_t)


def arg_max_c64_a8(x, axis_flags, out_t):
    return _arg_int(x, axis_flags, out_t, True, 16)


def arg_max_c64_a16(x, axis_flags, out_t):
    return _arg_int(x, axis_flags, out_t, True, 8 if out_t == "u8" else 16)


def arg_max_c64_a16_int64(x, axis_flags):
    return _arg_int(x, axis_flags, "i64", True, 16)


def arg_max_c64_a32(x, axis_flags, out_t):
    return _arg_int(x, axis_flags, out_t, True, 16)


def arg_max_c64_bf16(bits, t, axis_flags, out_t):
    return _arg_half(bits, t, axis_flags, out_t, True)


def arg_max_c64_fp8(codes, axis_flags, out_t):
    vals = fp8_to_f32(codes).astype(np.float64)
    init = -float(max_finite("fp8"))
    return _index_out(_arg_reduce(vals, AXIS_OF[axis_flags], True, init, 16), out_t)


def arg_min_c64_a8(x, axis_flags, out_t):
    return _arg_int(x, axis_flags, out_t, False, 8 if out_t == "u8" else 16)


arg_min_c64_a16 = arg_min_c64_a8


def arg_min_c64_bf16(bits, t, axis_flags, out_t):
    return _arg_half(bits, t, axis_flags, out_t, False)


def reduce_max_c64_bf16(bits, t, axis_flags):
    return _reduce_half(bits, t, axis_flags, True, LOWEST[t])


def reduce_min_c64_bf16(bits, t, axis_flags):
    return _reduce_half(bits, t, axis_flags, False, MAX_FINITE[t])


def maxpool_bf16(bits, t, kh, kw, sh, sw):
    return _running_max(_windows(np.asarray(bits, np.uint16), kh, kw, sh, sw), t)


def maxpool_bf16_c32(bits, kh, kw, sh, sw):
    return maxpool_bf16(bits, BF16, kh, kw, sh, sw)


def maxpool_fp8(codes, kh, kw, sh, sw, c0, c2, activation=kQdqActNone, act_lo=0.0, act_hi=0.0):
    """activation kQdqActClip clamps to [act_lo, act_hi]; c0 / c2 scalars or per channel."""
    m = _running_max(_windows(np.asarray(codes, np.uint8), kh, kw, sh, sw), "fp8")
    return _fp8_requant(m, c0, c2, activation, act_lo, act_hi)


def maxpool_bfp16(blk, Hi, Wi, C, u8=False, quant_multiplier=1.0, zero_point=0.0):
    """2x2 stride-2 max pooling of bfp16 in HCW(WC)64; bfp16 out, or u8 if u8."""
    v = decode_bfp16_bf16(blk).reshape(Hi, C // 64, Wi, 64)
    t = [v[dy::2, :, dx::2] for dy in (0, 1) for dx in (0, 1)]
    m = bf16_to_f32(max16(max16(t[0], t[1], BF16), max16(t[2], t[3], BF16), BF16)).reshape(-1)
    if not u8:
        return encode_bfp16(m, Rnd.kHalfEven)
    return quant(m, np.float32(quant_multiplier), np.float32(zero_point), "u8").astype(np.uint8)


def globalmaxpool_bf16(bits, t):
    """Max over H x W per channel and the smallest positive normal."""
    return _reduce_half(bits, t, 6, True, MIN_NORMAL[t])


def globalmaxpool_fp8(codes, c0, c1):
    H, W, _ = codes.shape
    return maxpool_fp8(codes, H, W, 1, 1, c0, c1).reshape(-1)


def topk2d_bf16(bits, t, K, largest, index_bits):
    """(values, indices) of rows x W codes."""
    x = np.asarray(bits, np.uint16)
    f16 = t == F16
    sraw = (0xFC00 if f16 else 0xFF80) if largest else (0x7C00 if f16 else 0x7F80)
    return _topk(load_float(x, t), x, x.shape[1], K, largest, -np.inf if largest else np.inf,
                 np.uint16(sraw), index_bits)


def topk2d_a8(x, K, largest, index_bits):
    x = np.asarray(x)
    info = np.iinfo(x.dtype)
    sent = info.min if largest else info.max
    return _topk(x.astype(np.float64), x, x.shape[1], K, largest, float(sent),
                 np.array(sent).astype(x.dtype), index_bits)


def topk2d_a16(x, K, largest):
    return topk2d_a8(x, K, largest, 16)

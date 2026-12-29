# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference model for convert.h: one function per entry point (without the npu_
prefix), taking the entry's arguments without pointers, sizes and output buffers."""

import numpy as np

import golden_quant as gq
from golden_bits import neg_f32
from golden_block_fp import encode_bfp16, encode_mx6
from golden_float_cvt import (bf16_to_f32, f32_to_bf16, float_to_int, kFtzIn, kSat, load_float,
                              round_float, scalar_cast, scalar_cast_i32, store_float)
from golden_int_round import Rnd, shift_round, wrap_add64, wrap_mul64
from golden_mac import div_q, mac_exact, mul_q, negmul_q
from golden_mmac import decode_bfp16_bf16, decode_mx6_group, load_any
from golden_mxfp4 import decode_mxfp4, encode_mxfp4


def _scale(bits, in_t, out_t, scale, rnd=Rnd.kHalfEven, flags=0):
    return store_float(mul_q(load_any(bits, in_t), np.float32(scale)), out_t, rnd, flags)


def convert_fp32_fp16(x, out_t):
    return store_float(np.asarray(x, np.float32), out_t, flags=kFtzIn)


def convert_fp16_fp32(bits, in_t):
    return _scale(bits, in_t, "f32", 1.0)


def convert_fp16_bf16(bits, in_t, out_t):
    return _scale(bits, in_t, out_t, 1.0)


def cast_bf2bfp16(bits):
    return encode_bfp16(bf16_to_f32(bits), Rnd.kHalfEven)


def convert_bf16_to_bfp16(bits, in_t):
    return encode_bfp16(load_float(bits, in_t), Rnd.kHalfAway)


def cast_bfp16tobf(blk):
    return decode_bfp16_bf16(blk)


def cast_bftomx6(bits):
    return encode_mx6(bf16_to_f32(bits), Rnd.kHalfAway)


def cast_mx6tobf(blk):
    return f32_to_bf16(decode_mx6_group(blk))


def convert_fp32_mxfp4(x):
    return encode_mxfp4(x, Rnd.kHalfEven)


def convert_mxfp4_fp32(blk):
    return decode_mxfp4(blk)


def convert_pixel_fp16(p, pixel_format):
    """32-bit pixels -> f16 codes, R G B A per pixel."""
    p = np.asarray(p, np.uint32)
    one = np.full(p.shape, 0x3C00, np.uint16)
    if pixel_format == 1:  # the f16 pattern is the field shifted left
        c = [(p & 2047) << 4, (p >> 11 & 2047) << 4, (p >> 22) << 5, one]
        return np.stack(c, axis=1).astype(np.uint16).reshape(-1)
    if pixel_format == 0:
        k = np.float32(1) / np.array([1023, 1023, 1023, 3], np.float32)
        v = mul_q(np.stack([p & 1023, p >> 10 & 1023, p >> 20 & 1023, p >> 30], axis=1), k)
        return store_float(v.reshape(-1), "f16")
    s = np.exp2((p >> 27).astype(np.float32) - 24)
    v = [store_float((p >> 9 * c & 511).astype(np.float32) * s, "f16") for c in range(3)]
    return np.stack([*v, one], axis=1).astype(np.uint16).reshape(-1)


def convert_fp32_fp8(x, scale_recip):
    return _scale(x, "f32", "fp8", scale_recip, Rnd.kHalfAway)


def convert_fp16_fp8(bits, in_t, scale):
    return _scale(bits, in_t, "fp8", scalar_cast(div_q(1.0, scale), in_t), flags=kSat)


def convert_fp8_fp32(c, scale):
    return _scale(c, "fp8", "f32", scale)


def convert_fp8_fp16(c, out_t, scale):
    return _scale(c, "fp8", out_t, scale, Rnd.kHalfAway)


def requantize_fp8(c, ifm_coeff):
    return _scale(c, "fp8", "fp8", ifm_coeff, flags=kSat)


def quant(bits, in_t, out_t, zero_point, scale):
    return gq.quant(load_any(bits, in_t), scale, zero_point, out_t)


def cast_bfp16toa8(blk, quant_multiplier, zero_point):
    return quant(blk, "bfp16", "u8", zero_point, quant_multiplier)


def cast_bfp16toa16(blk, quant_multiplier, zero_point):
    return quant(blk, "bfp16", "u16", zero_point, quant_multiplier)


def dequant(x, in_t, out_t, zero_point, scale):
    return store_float(gq.dequant(x, scale, gq.dq_offset(zero_point, scale)), out_t)


def cast_a8tobfp16(x, scale, zero_point):
    d = (np.asarray(x, np.int64) - int(scalar_cast_i32(zero_point))).astype(np.float32)
    return encode_bfp16(round_float(mul_q(d, np.float32(scale)), "bf16"), Rnd.kHalfEven)


cast_a16tobfp16 = cast_a8tobfp16


def dequant_w4_bfp16(zp, scale_bits, q, N, K):
    q = np.asarray(q, np.int64).reshape(N, K)
    g = np.repeat(np.arange(K // 32), 32)
    zpk = np.asarray(zp, np.int64).reshape(N, K // 32)[:, g]
    s = bf16_to_f32(np.asarray(scale_bits).reshape(N, K // 32))[:, g]
    return encode_bfp16(mul_q((q - zpk).astype(np.float32), s).reshape(-1), Rnd.kHalfEven)


def requantize(x, in_t, out_t, c1, c0):
    x = np.asarray(x, np.int64)
    if in_t == "u32":
        raw = x.astype(np.uint32).view(np.int32).astype(np.int64)
        r = mac_exact(raw, c1, c0)
        corr = negmul_q(np.float32(c1), np.float32(4294967296.0))
        v = mac_exact(raw >> 31, corr, r)
    else:
        v = mac_exact(x, c1, c0)
    return gq.requant_tail(v, out_t)


def requantize_a8_channelwise(x, in_t, out_t, channels, M, B):
    x = np.asarray(x, np.int64)
    c = np.arange(len(x)) % channels
    return gq.requant_tail(mac_exact(x, np.asarray(M)[c], np.asarray(B)[c]), out_t)


requantize_a16_channelwise = requantize_a8_channelwise


def _a64_down(x, in_t, out_t, co):
    u = np.asarray(x).astype(np.uint64)
    lo = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32).astype(np.int64)
    hi = (u >> np.uint64(32)).astype(np.uint32).view(np.int32).astype(np.int64)
    acc = mac_exact(hi, co["mult_f_x2p32"], co["bias_f"])
    acc = mac_exact(lo, co["mult_f"], acc)
    if in_t == "i64":
        lo_msb = np.where(lo < 0, -2**31, 0)
        c = mul_q(neg_f32(np.float32(co["mult_f_x2p32"])), np.float32(2.0**-31))
        acc = mac_exact(lo_msb, c, acc)
    else:
        acc = mac_exact(np.where(lo < 0, -1, 0), neg_f32(np.float32(co["mult_f_x2p32"])), acc)
        acc = mac_exact(np.where(hi < 0, -1, 0), neg_f32(np.float32(co["mult_f_x2p64"])), acc)
    return float_to_int(acc, out_t)


def _a64_up(x, in_t, out_t, co):
    x, M = np.asarray(x, np.int64), co["M"]
    if in_t in ("u8", "u16", "u32"):  # uint32 x uint32
        x, M = x & 0xFFFFFFFF, M & 0xFFFFFFFF
    acc = wrap_add64(co["B"], wrap_mul64(x, M))
    r = shift_round(acc, max(co["s"], 0), Rnd.kHalfEven)
    return np.maximum(r, 0) if out_t == "u64" else r


def requantize_a64(x, in_t, out_t, co):
    """co: dict of the npu_a64_coeff fields."""
    if in_t in ("i64", "u64"):
        return _a64_down(x, in_t, out_t, co)
    return _a64_up(x, in_t, out_t, co)


def cast_int32_int64(x, in_t, out_t, c1, c0):
    return gq.requant(x, c1, c0, "i32")


def cast_bfp16toqdqf32(blk, quant_multiplier, zero_point, scale):
    q = cast_bfp16toa16(blk, quant_multiplier, zero_point)
    return mul_q((q - int(scalar_cast_i32(zero_point))).astype(np.float32), np.float32(scale))

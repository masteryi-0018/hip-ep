# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""convert.h entry points against NPU reference outputs, byte for byte."""

import inspect

import numpy as np
import pytest

import golden_convert as g
from fixture import SHORT, TYPES, cases, check, data, fword, ofm, testcase as tc, words
from npu import I64, OUT
from test_golden_convert import run_both
from testing import call_n

# wrapper -> its fp32 coefficients: word indices of coeff32.txt or testcase keys
COEFFS = {"convert_fp32_fp8": (0,), "convert_fp8_fp32": (0,), "requantize_fp8": (0,),
          "convert_fp16_fp8": (0,), "convert_fp8_fp16": (0,), "quant": (0, 64), "dequant": (0, 64),
          "requantize": (0, 1), "cast_int32_int64": (0, 1),
          **{f"cast_a{b}tobfp16": ("scale", "zero_point") for b in (8, 16)},
          **{f"cast_bfp16toa{b}": ("quant_multiplier", "zero_point") for b in (8, 16)},
          "convert_pixel_fp16": ("pixel_format",),
         "cast_bfp16toqdqf32": ("quant_multiplier", "zero_point", "scale")}
# input type of the wrappers without a type argument for it (default: bytes)
INPUT = {"convert_fp32_fp16": np.float32, "convert_fp32_mxfp4": np.float32,
         "convert_pixel_fp16": np.uint32, "convert_fp32_fp8": np.float32,
         "cast_bf2bfp16": np.uint16, "cast_bftomx6": np.uint16, "cast_a16tobfp16": np.uint16}


# Each runner returns (entry output, model output, NPU output).
def run(case, wrapper):
    t = tc(case)
    want = data(case, ofm(case))
    if wrapper == "dequant_w4_bfp16":
        return dequant_w4(t, data(case, "ifm32.txt"), want)
    if wrapper == "convert_bf16_to_bfp16":
        return bf16_to_bfp16(t, data(case, "ifm32.txt", np.uint16), want)
    # npu_quant, npu_dequant and npu_requantize take every width
    entry = wrapper if hasattr(g, wrapper) else wrapper.rsplit("_", 1)[0]
    takes = inspect.signature(getattr(g, entry)).parameters
    types = {a: SHORT[t[k]] for a, p, k in (("it", "in_t", "ifm_dtype"), ("ot", "out_t", "ofm_dtype"))
             if p in takes}
    x = data(case, "ifm32.txt", TYPES[t["ifm_dtype"]][1] if "it" in types
             else INPUT.get(entry, np.uint8))
    if entry.endswith("_channelwise"):
        cw = words(case, "wts32.txt").view(np.float32).reshape(-1, 64)
        C = int(t["channels"])
        # The blob holds max(1, C / 32) blocks of [32 M, 32 B]; C < 32 is tiled within a block.
        co = (I64(C), *(np.ascontiguousarray(cw[:, h:h + 32].reshape(-1)[:C]) for h in (0, 32)))
    elif entry == "requantize_a64":
        w = np.ascontiguousarray(words(case)[:8])
        names = ("mult_f", "bias_f", "mult_f_x2p32", "mult_f_x2p64")
        co = (dict(zip(names, map(float, w[:4].view(np.float32))), M=int(w.view(np.int32)[4]),
                   s=int(w.view(np.int32)[5]), B=int(w.view(np.int64)[3])),)
    else:
        co = (fword(case, k) if isinstance(k, int) else
              t[k] if k == "pixel_format" else float(t[k]) for k in COEFFS.get(entry, ()))
    return (*run_both(entry, x, *co, **types), want)


def bf16_to_bfp16(t, x, want):
    # The dump holds [N][K] in and, per (sv_n x sv_k) tile, [K/64][sv_n][64] zero-padded out
    # blocks; blocks without a valid element are not compared.
    N, K = t["ifm_n_full_valid"], t["ifm_k_full_valid"]
    sn, sk = t["ofm_sv_n_physical"], t["ofm_sv_k_physical"]
    ni, ki = t["ofm_n_iteration"], t["ofm_k_iteration"]
    pad, keep = np.zeros((ni * sn, ki * sk), np.uint16), np.zeros((ni * sn, ki * sk), bool)
    pad[:N, :K], keep[:N, :K] = x.reshape(N, K), True
    tiled = lambda a: a.reshape(ni, sn, ki, sk // 64, 64).transpose(0, 2, 3, 1, 4).reshape(-1)  # noqa: E731
    keep = np.repeat(tiled(keep).reshape(-1, 8).any(1), 9)
    out = run_both("convert_bf16_to_bfp16", tiled(pad), it=SHORT[t["ifm_dtype"]])
    return (*(v[keep] for v in out), want[keep])


def dequant_w4(t, b, want):
    # Per 64 rows of N: [bias_in_pad bytes] then per 64 of K: zp [64][2] u8, scales [2][64] bf16,
    # weights [64][64] u4 (low nibble first). Out per 64 rows: [bias_out_pad bytes] then per 64 of
    # K the [64][8] bfp16 blocks; the bias part is not the entry's.
    N, K, eb = t["N"], t["K"], t["enable_bias"]
    no, kb = N // 64, K // 64
    bin_, bout = t["bias_in_pad"] if eb and t["cp_bias"] else 0, t["bias_out_pad"] if eb else 0
    blk = b.reshape(no, -1)[:, bin_:].reshape(no, kb, 2432)
    zp = blk[..., :128].reshape(no, kb, 64, 2).transpose(0, 2, 1, 3).reshape(N, K // 32)
    s = np.ascontiguousarray(blk[..., 128:384]).view(np.uint16).reshape(no, kb, 2, 64)
    s = s.transpose(0, 3, 1, 2).reshape(N, K // 32)
    w = blk[..., 384:].reshape(no, kb, 64, 32)
    q = np.stack([w & 15, w >> 4], -1).reshape(no, kb, 64, 64).transpose(0, 2, 1, 3).reshape(N, K)
    zp, s, q = (np.ascontiguousarray(v) for v in (zp, s, q))
    got = call_n("npu_dequant_w4_bfp16", zp, s, q, OUT, I64(N), I64(K), n=N * K // 8 * 9,
                 dt=np.uint8)
    got, ref = (v.reshape(no, 64, kb, 72).transpose(0, 2, 1, 3).reshape(-1)
                for v in (got, g.dequant_w4_bfp16(zp, s, q, N, K)))
    return got, ref, want.reshape(no, -1)[:, bout:].reshape(-1)


WRAPPERS = ["convert_fp32_fp16", "convert_fp16_fp32", "convert_fp16_bf16", "convert_fp32_fp8",
            "convert_fp8_fp32", "requantize_fp8", "convert_fp16_fp8", "convert_fp8_fp16",
            "cast_bf2bfp16", "convert_fp32_mxfp4", "convert_mxfp4_fp32", "convert_pixel_fp16",
            "cast_bfp16tobf", "cast_bftomx6", "cast_mx6tobf", "cast_a8tobfp16",
            "cast_a16tobfp16", "cast_bfp16toa8", "cast_bfp16toa16", "cast_bfp16toqdqf32",
            "quant_a8", "quant_a16", "dequant_a8", "dequant_a16", "requantize_a8",
            "requantize_a16", "requantize_a32", "requantize_a64", "requantize_a8_channelwise",
            "requantize_a16_channelwise", "cast_int32_int64", "convert_bf16_to_bfp16",
            "dequant_w4_bfp16"]


CASES = cases([f"{w}_wrapper" for w in WRAPPERS])


@pytest.mark.skipif(not CASES, reason="no fixture cases")
@pytest.mark.parametrize("wrapper,case", CASES)
def test_fixture(wrapper, case):
    got, ref, want = run(case, wrapper.removesuffix("_wrapper"))
    check(got, want, ref)

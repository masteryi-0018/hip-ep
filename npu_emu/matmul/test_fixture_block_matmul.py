# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The bfp16 / mx6 / mxfp4 / fp8 gemm and conv entry points against the reference models of the
model repository."""

import copy
import sys

import numpy as np
import pytest

import fixture as fm
from npu import (I64, NPU_BF16, NPU_BFP16, NPU_F16, NPU_FP8, NPU_I8, NPU_I16, NPU_MX6, NPU_MXFP4,
                 NPU_U8, OUT, call)

DIRS = ["conv_add_bfp16_wrapper", "conv_add_fp8_wrapper", "conv_bfp16_wrapper",
        "conv_fp8_channelwise_wrapper", "conv_fp8_wrapper", "conv_mx6_wrapper",
        "depthwise_conv_fp8_channelwise_wrapper", "depthwise_conv_fp8_wrapper",
        "gemm_add_bfp16_wrapper", "gemm_bfp16_wrapper", "gemm_fp8_channelwise_wrapper",
        "gemm_fp8_wrapper", "gemm_gelu_mul_bfp16_wrapper", "gemm_mul_bfp16_wrapper",
        "gemm_mx6_wrapper", "conv_mxfp4_wrapper", "gemm_add_mxfp4_wrapper", "gemm_mxfp4_wrapper",
        "gemm_w4_bfp16_wrapper"]
HOOKS = {"*Bfp16Wrapper": ("compute_bit_exact", "_encode_ofm"),
         "*Mx6Wrapper": ("compute_bit_exact", "_encode_ofm"),
         "*Mxfp4Wrapper": ("compute_bit_exact",),
         "*Fp8*Wrapper*": ("compute_bit_exact", "_write_ofm")}
T = {"bf16": NPU_BF16, "bfp16": NPU_BFP16, "mx6": NPU_MX6, "u8": NPU_U8, "f16": NPU_F16,
     "fp8": NPU_FP8, "mxfp4": NPU_MXFP4, "i8": NPU_I8, "i16": NPU_I16}
OFM = {"float8": "fp8", "float16": "f16", "bfloat16": "bf16", "mxfp4": "mxfp4", "int8": "i8",
       "int16": "i16"}
BFP16 = dict(bits=8, ebs=8, bfloat=None, expo_bits=8, subtile_size=1, shift_bits=0, sgn_mag=False)
MX6 = dict(bits=5, ebs=16, bfloat=None, expo_bits=8, subtile_size=2, shift_bits=1, sgn_mag=True)
f32, I = np.float32, np.int64


def bfp16(conv, x, dim=-1, **kw):
    """Packed bfp16 of a float matrix: per block of 8 one exponent byte, then 8 mantissas.
    dim -1: blocks along the rows; dim -2: blocks down the columns, a rows/8 x cols grid."""
    m, e, _ = conv.f2bfp(copy.copy(np.asarray(x, f32)), dim=dim, **BFP16, **kw)
    m, e = np.asarray(m, I), np.asarray(e, I) & 255
    rows, cols = m.shape
    if dim == -2:
        m = m.reshape(rows // 8, 8, cols).transpose(0, 2, 1)
    else:
        m = m.reshape(rows, cols // 8, 8)
    out = np.zeros(m.shape[:2] + (9,), np.uint8)
    out[:, :, 0] = e
    out[:, :, 1:] = m.astype(np.int8).view(np.uint8)
    return out.reshape(-1)


def mx6(conv, x, dim=-1):
    """Packed mx6 of a float matrix: per block of 16 an exponent byte, 8 shift bits, 16 x 5
    bits. dim -1: blocks along the rows; dim -2: blocks down the columns, a rows/16 x cols
    grid."""
    m, e, sh = conv.f2bfp_mladf(copy.copy(np.asarray(x, f32))[np.newaxis, ...], dim=dim, **MX6)
    m, e, sh = np.asarray(m[0], I), np.asarray(e[0], I) & 255, np.asarray(sh[0], I)
    rows, cols = m.shape
    if dim == -2:  # sh: rows/16 x 8 x cols
        m = m.reshape(rows // 16, 16, cols).transpose(0, 2, 1)
        sh = sh.transpose(0, 2, 1)
    else:          # sh: rows x cols/16 x 8
        m = m.reshape(rows, cols // 16, 16)
    out = []
    for r in range(m.shape[0]):
        for b in range(m.shape[1]):
            w = int(e[r, b])
            for j in range(8):
                w |= int(sh[r, b, j] & 1) << (8 + j)
            for j in range(16):
                code = int(m[r, b, j]) & 31
                w |= (0 if code == 16 else code) << (16 + 5 * j)
            out.append(np.frombuffer(w.to_bytes(12, "little"), np.uint8))
    return np.concatenate(out)


def fp8(s, x):
    f = sys.modules["fp8_wrapper_common"]._fp32_to_fp8_bytes
    return f(s.c, np.asarray(x, f32).reshape(-1))[0].astype(np.uint8)


def mxfp4(codes, scales):
    """Packed mxfp4 of nibbles (... x L) and scales (... x L/32), as ... x L/32 x 17 bytes."""
    from golden_mxfp4 import pack_mxfp4
    return pack_mxfp4(np.asarray(codes), np.asarray(scales)).reshape(np.shape(scales) + (17,))


def extract_mxfp4(d, s):
    """The mxfp4 wrappers: operands from the nibbles and scales of the model, the output from the
    bytes it writes (64-column tiles outermost)."""
    data, entry = s.data, d[:-len("_wrapper")]
    fx = dict(entry=entry, ofm=OFM[s.ofm_dtype], bias=data["bias"] if s.do_bias else None)
    if entry == "conv_mxfp4":
        ho, wo, co = s.ofm_height, s.ofm_width, s.ofm_depth
        out = np.asarray(s._ofm_bytes(data["ofm_0"])).reshape(ho, co // 64, wo, -1)
        w = s.ifm_width  # without the padding column
        fx.update(ifm=mxfp4(s.ifm_codes[:, :w], s.ifm_scales[:, :w]),
                  wts=mxfp4(s.wts_codes, s.wts_scales).transpose(1, 2, 3, 0, 4),
                  out=out.transpose(0, 2, 1, 3),
                  dims=np.array([s.ifm_height, w, s.ifm_depth, s.L3_Kh, s.kernel_width, co,
                                 s.stride_height, s.stride_width, s.kernel_sv_height,
                                 s.ifm_sv_depth]),
                  act=np.array([s.activation_type, s.activation]))
    else:
        m, k, n = s._dims()
        fx.update(a=mxfp4(data["a_codes"], data["a_scales"]),
                  b=mxfp4(data["bt_codes"], data["bt_scales"]).swapaxes(0, 1),
                  out=np.asarray(s._ofm_bytes()).reshape(n // 64, m, -1).swapaxes(0, 1),
                  dims=np.array([m, k, n]))
        if entry == "gemm_mxfp4":
            fx.update(act=np.array([s.activation_type, s.activation, s.activation_accuracy_mode]))
        else:
            it = OFM[s.ifm2_dtype]
            fx.update(ifm2=np.asarray(data["ifm3"]).astype(np.int8 if it == "i8" else np.int16),
                      ifm2_t=it, q=int(s.has_gemm_output_q), q_t=OFM[s.gemm_output_dtype],
                      coeffs=np.array(s._coeffs(), f32))
    fx["alpha"] = f32(getattr(s, "leakyRelu_alpha", 0.0))
    fx["out"] = np.ascontiguousarray(fx["out"]).view(np.uint8).reshape(-1)
    return fx


def block_act(s):
    """(narrow, act, alpha) of the bfp16 / mx6 conv and the mx6 gemm."""
    at = getattr(s, "activation_type", 0)
    rt = getattr(s, "activation", at)
    act = 3 if at == 3 else (rt if (at and rt in (1, 2)) else 0)
    alpha = {3: getattr(s, "leakyRelu_alpha", 0.0), 1: 0.0}.get(rt, 1.0) if at == 3 else 0.0
    return int(at > 0), act, alpha


def extract(d, seen):
    """Operands in the entry's formats, parameters and the expected output bytes."""
    import golden_block_matmul as gb
    from golden_block_fp import encode_bfp16
    from golden_int_round import Rnd
    s = seen["compute_bit_exact"][0][0][0]
    cls, data = type(s).__name__, s.data
    if d == "gemm_w4_bfp16_wrapper":  # its first call is the dequantization's
        s = fm.last(seen)
        data, (M, K, N) = s.data, (s.full_m_dim, s.full_k_dim, s.full_n_dim)
        ofm = "bf16" if s.ofm_io_type == "bfloat16" else "bfp16"
        return dict(entry="gemm_w4_bfp16", ofm=ofm, dims=np.array([M, K, N]),
                    a=bfp16(s.converter, np.asarray(data["matA"]).reshape(M, K)),
                    q=np.ascontiguousarray(np.asarray(data["ifm_w"]).T.astype(np.uint8) & 15),
                    zp=np.ascontiguousarray(np.asarray(data["ifm_zp"]).T.astype(np.uint8)),
                    scale=fm.bf16_bits(np.asarray(data["ifm_scale"], f32).T),
                    bias=np.asarray(data["bias"], f32) if s.do_bias else None,
                    out=gb._store(data["ofm_0"], ofm, Rnd.kHalfAway).view(np.uint8))
    if "mxfp4" in d:
        return extract_mxfp4(d, s)
    bias = None
    if cls == "GemmBfp16Wrapper":
        M, K, N = s.m_iteration * s.sv_m_dim, s.k_iteration * s.sv_k_dim, s.n_iteration * s.sv_n_dim
        t = s.activation_type_templates
        narrow = int(t in (1, 2, 3, 4, 5, 6, 7, 12, 101) or s.ofm_io_type == "bfloat16")
        act = 3 if t == 3 else (s.activation if s.activation in (1, 2, 4, 5, 6, 7) else 0)
        alpha = {3: s.leakyRelu_alpha, 1: 0.0}.get(s.activation, 1.0) if t == 3 else 0.0
        bias = np.asarray(data["bias"], f32).reshape(N) if (s.do_bias and "bias" in data) else None
        ofm = "u8" if t == 12 else "bf16" if s.ofm_io_type == "bfloat16" else "bfp16"
        v = np.asarray(data["ofm_0"], f32)
        want = (v.astype(np.uint8).reshape(-1) if ofm == "u8" else fm.bf16_bits(v).reshape(-1)
                if ofm == "bf16" else encode_bfp16(v.reshape(-1), Rnd.kHalfAway))
        q = (float(f32(1.0 / s.ofm_scale)), float(f32(s.ofm_zero_point))) if ofm == "u8" else (0, 0)
        # columns [0, split) are written as they are, [split, N) transposed
        split = {0: N, 1: 0, 2: s._split_cols()}[int(s.transpose_ofm)]
        fx = dict(a=bfp16(s.converter, data["matA"].reshape(M, K)),
                  b=bfp16(s.converter, data["matB"].reshape(K, N), -2), dims=np.array([M, K, N]),
                  flags=np.array([narrow, act, split, s.sv_k_dim if t == act == 6 else 0]),
                  alpha=np.array([alpha], f32),
                  q=np.array(q, f32))
    elif cls in ("GemmAddBfp16Wrapper", "GemmMulBfp16Wrapper"):
        M, K, N = s._dims()
        bias = np.asarray(data["bias"], f32).reshape(N) if (s.do_bias and "bias" in data) else None
        m3, n3 = s._ifm2_logical_shape()
        x2 = s._ifm2_to_float_broadcast(data["ifm2"])[:m3]
        packed = s.ifm2_dtype == "bfp16"
        ofm = "bf16" if s.ofm_dtype == "bfloat16" else "bfp16"
        v = np.asarray(data["ofm_0"], f32)
        want = fm.bf16_bits(v).reshape(-1) if ofm == "bf16" else encode_bfp16(v.reshape(-1), Rnd.kHalfAway)
        fx = dict(
                  a=bfp16(s.converter, data["matA"].reshape(M, K)),
                  b=bfp16(s.converter, data["matB"].reshape(K, N), -2),
                  ifm2=bfp16(s.converter, x2) if packed else fm.bf16_bits(x2).reshape(-1),
                  ifm2_t="bfp16" if packed else "bf16",
                  dims=np.array([M, K, N, m3, s.sv_m_dim, s.sv_n_dim, s.sv_k_dim]))
    elif cls in ("ConvBfp16Wrapper", "ConvAddBfp16Wrapper", "ConvMx6Wrapper"):
        mx = cls == "ConvMx6Wrapper"
        Ho, Wo, Co = s.ofm_height, s.ofm_width, s.ofm_depth
        Kh, Kx, Ci = s.L3_Kh, s.kernel_width, s.ifm_depth
        Hi, Wi = (Ho - 1) * s.stride_height + Kh, (Wo - 1) * s.stride_width + Kx
        wl = np.asarray(s.wts_bf16, f32).reshape(Kh * Kx * Ci, Co)  # weights Kh x Kw x Ci x Co
        if mx:
            ifm = mx6(s.converter, np.asarray(s.ifm_mx6, f32).reshape(Hi * Wi, Ci))
            wts = mx6(s.converter, wl, -2)
        else:
            ifm = np.asarray(data["ifm"]).astype(np.int8).view(np.uint8).reshape(-1)
            wts = bfp16(s.converter, wl, -2, rounding="even")
        bias = np.asarray(data["bias"], f32).reshape(Co) if s.do_bias else None
        narrow, act, alpha = block_act(s)
        ofm = "bf16" if getattr(s, "ofm_dtype", "") == "bfloat16" else "mx6" if mx else "bfp16"
        ifm2, h2, w2, c2 = None, 1, 1, 1
        if cls == "ConvAddBfp16Wrapper":
            h2, w2, c2 = s._ifm2_logical_shape() if hasattr(s, "_ifm2_logical_shape") else (Ho, Wo, Co)
            ifm2 = fm.bf16_bits(np.asarray(s._ifm2_to_float_broadcast(data["ifm2"]), f32)[:h2, :w2, :c2])
            narrow, act, alpha = 0, 0, 0.0
            want = np.asarray(data["ofm_0"]).astype(np.int8).view(np.uint8).reshape(-1)
        else:
            want = gb._store(np.asarray(fm.args(seen, "_encode_ofm", 0)[1], f32), ofm, Rnd.kHalfAway)
        fx = dict(ifm=ifm, wts=wts,
                  ifm2=None if ifm2 is None else ifm2.reshape(-1),
                  dims=np.array([Hi, Wi, Ci, Kh, Kx, Co, s.stride_height, s.stride_width,
                                 s.kernel_sv_height, s.ifm_sv_depth, s.ofm_sv_depth, narrow, act, h2,
                                 w2, c2]), alpha=np.array([alpha], f32))
    elif cls == "GemmMx6Wrapper":
        M, K, N = s.full_m_dim, s.full_k_dim, s.full_n_dim
        bias = np.asarray(data["bias"], f32).reshape(N) if (s.do_bias and "bias" in data) else None
        narrow, act, alpha = block_act(s)
        ofm = "bf16" if s.ofm_dtype == "bfloat16" else "mx6"
        want = gb._store(np.asarray(data["ofm_0"], f32), ofm, Rnd.kHalfAway)
        fx = dict(a=mx6(s.converter, data["matA"].reshape(M, K)),
                  b=mx6(s.converter, data["matB"].reshape(K, N), -2),
                  dims=np.array([M, K, N, narrow, act]), alpha=np.array([alpha], f32))
    elif cls in ("GemmFp8Wrapper", "GemmFp8ChannelwiseWrapper"):
        M, K, N = s._full_dims()
        c0, c2 = (np.asarray(x, f32).reshape(N) for x in s._coeff_vectors(N))
        ofm = OFM[s.ofm_dtype]
        want = gb._store(np.asarray(data["ofm"], f32), ofm, Rnd.kHalfAway)
        fx = dict(c0=c0, c2=c2, dims=np.array([M, K, N]),
                  a=np.asarray(data["ifm_bytes"]).astype(np.int8).view(np.uint8).reshape(-1),
                  b=np.asarray(data["wts_bytes"]).astype(np.int8).view(np.uint8).reshape(-1))
    elif cls in ("ConvFp8Wrapper", "ConvFp8ChannelwiseWrapper", "ConvAddFp8Wrapper",
                 "ConvFp16xFp8Wrapper", "ConvFp16xFp8ChannelwiseWrapper"):
        ifm, wts = np.asarray(data["ifm"], f32), np.asarray(data["wts"], f32)
        Hi, Wi, Ci = ifm.shape
        Kh, Kx, _, Co = wts.shape
        c0, c2 = s._coeff_vectors(Co)
        add = cls == "ConvAddFp8Wrapper"
        act = 0 if add else int(s.activation)
        a0, a1, slope = 0.0, 0.0, None
        if act == 2:
            a0 = float(f32(s.relu6_max))
        elif act == 3:
            a0 = float(f32(s.leakyRelu_alpha))
        elif act == 8:
            a0 = float(f32(s.clip_min / float(s.ofm_scale)))
            a1 = float(f32(s.clip_max / float(s.ofm_scale)))
        elif act == 9:
            slope = np.asarray(s._prelu_slope_full(Co), f32)
        ofm = OFM[s.ofm_dtype]
        ifm2, it, h2, w2, c2d, coeff = None, "fp8", 1, 1, 1, 0.0
        if add:
            h2, w2, c2d = s._ifm2_logical_shape()
            r = np.asarray(data["ifm2"], f32).reshape(h2, w2, c2d)
            it = OFM[s.ifm2_dtype]
            ifm2 = (fp8(s, r) if it == "fp8" else fm.bf16_bits(r).reshape(-1) if it == "bf16" else
                    r.astype(np.float16).view(np.uint16).reshape(-1))
            coeff = float(s._ifm2_coeff())
        want = gb._store(np.asarray(fm.args(seen, "_write_ofm", 0)[1], f32), ofm, Rnd.kHalfAway)
        f16_in = s.ifm_dtype == "float16"
        # f16 activations stay f16 (the entry narrows them); r is the f16 reciprocal scale
        r = float(s._ifm_scale_recip_fp16()) if f16_in else 0.0
        x = ifm.astype(np.float16).view(np.uint16).reshape(-1) if f16_in else fp8(s, ifm)
        fx = dict(ifm=x, ifm_t="f16" if f16_in else "fp8", ifm_r=np.array([r], f32),
                  wts=fp8(s, wts), c0=c0, c2=c2, ifm2_t=it,
                  ifm2=ifm2, slope=slope, fl=np.array([a0, a1, coeff], f32),
                  dims=np.array([Hi, Wi, Ci, Kh, Kx, Co, s.stride_height, s.stride_width,
                                 s.kernel_sv_height, s.ifm_sv_depth, s.ofm_sv_depth, act, h2, w2,
                                 c2d]))
    elif cls in ("DepthwiseConvFp8Wrapper", "DepthwiseConvFp8ChannelwiseWrapper"):
        ifm, wts = np.asarray(data["ifm"], f32), np.asarray(data["wts"], f32)
        Hi, Wi, C = ifm.shape
        Kh, Kx, _ = wts.shape
        coeff = np.asarray(data["coeff"], f32)
        act = int(s.activation)
        a0 = float(f32(s.relu6_max)) if act == 2 else (float(f32(s.alpha)) if act == 3 else 0.0)
        ofm = OFM[s.ofm_dtype]
        want = gb._store(np.asarray(fm.args(seen, "_write_ofm", 0)[1], f32), ofm, Rnd.kHalfAway)
        f16_in = s.ifm_dtype == "float16"  # narrowed by the entry
        fx = dict(ifm=ifm.astype(np.float16).view(np.uint16).reshape(-1) if f16_in else fp8(s, ifm),
                  ifm_t="f16" if f16_in else "fp8",
                  ifm_r=np.array([s._ifm_scale_recip_fp16() if f16_in else 0.0], np.float16),
                  wts=fp8(s, wts), c0=coeff[0].copy(), c2=coeff[1].copy(), fl=np.array([a0], f32),
                  dims=np.array([Hi, Wi, C, Kh, Kx, s.stride_height, s.stride_width, act]))
    elif cls == "GemmGeluMulBfp16Wrapper":
        M, K, N = s.m_iteration * s.sv_m_dim, s.k_iteration * s.sv_k_dim, s.n_iteration * s.sv_n_dim
        gate, up = s.split_gate_up(np.asarray(data["matB"], f32).reshape(K, N))
        ofm = "bfp16"
        fx = dict(a=bfp16(s.converter, data["matA"].reshape(M, K)),
                  b_gate=bfp16(s.converter, np.ascontiguousarray(gate), -2),
                  b_up=bfp16(s.converter, np.ascontiguousarray(up), -2),
                  dims=np.array([M, K, N // 2, int(s.activation)]))
        if s.do_bias and "bias" in data:
            bg, bu = s.split_gate_up(np.asarray(data["bias"], f32).reshape(1, N))
            fx["bias_gate"], fx["bias_up"] = bg.reshape(-1).copy(), bu.reshape(-1).copy()
        want = encode_bfp16(np.asarray(data["ofm_0"], f32).reshape(-1), Rnd.kHalfAway)
    else:
        raise fm.Skip(f"no entry for {cls}")
    # the entry is named after the kernel the directory builds
    entry = d[:-len("_wrapper")].replace("_channelwise", "")
    fx.update(entry=entry, bias=bias, ofm=ofm, cls=cls,
              out=np.ascontiguousarray(want).view(np.uint8).reshape(-1))
    return fx


@pytest.mark.parametrize("d,case", fm.cases(DIRS, __file__))
def test_fixture(d, case):
    z = fm.load(case)
    entry, ofm = str(z["entry"]), str(z["ofm"])
    want = z["out"]
    bias = fm.opt(z, "bias")
    if entry == "gemm_bfp16":
        m, k, n = (int(v) for v in z["dims"])
        narrow, act, split, sv_k = (int(v) for v in z["flags"])
        b, got = z["b"].reshape(k // 8, n, 9), []
        for tr, cols in ((0, slice(0, split)), (1, slice(split, n))):
            bc = b[:, cols]
            if nc := bc.shape[1]:
                got.append(call("npu_gemm_bfp16", z["a"], bc, None if bias is None else bias[cols],
                                OUT, T[ofm], I64(m), I64(k), I64(nc), tr,
                                *(float(v) for v in z["q"]), narrow, act, float(z["alpha"][0]),
                                I64(sv_k), out_nbytes=want.size // n * nc, out_dtype=np.uint8))
        fm.assert_bytes(np.concatenate(got), want)
        return
    elif entry == "gemm_w4_bfp16":  # two entries: the dequantization, then the gemm
        m, k, n = (int(v) for v in z["dims"])
        w = call("npu_dequant_w4_bfp16", z["zp"], z["scale"], z["q"], OUT, I64(n), I64(k),
                 out_nbytes=n * k // 8 * 9, out_dtype=np.uint8)
        w = np.ascontiguousarray(w.reshape(n, k // 8, 9).swapaxes(0, 1))
        entry = "gemm_bfp16"
        args = (z["a"], w, bias, OUT, T[ofm], I64(m), I64(k), I64(n), 0, 0.0, 0.0, 0, 0, 0.0,
                I64(0))
    elif entry == "gemm_mxfp4":
        typ, act, mode = (int(v) for v in z["act"])
        args = (z["a"], z["b"], bias, OUT, T[ofm], *(I64(v) for v in z["dims"]), typ, act,
                float(z["alpha"]), mode)
    elif entry == "gemm_add_mxfp4":
        mul, rc, add, zero, cc = (float(v) for v in z["coeffs"])
        args = (z["a"], z["ifm2"], T[str(z["ifm2_t"])], z["b"], bias, OUT, T[ofm],
                *(I64(v) for v in z["dims"]), mul, rc, add, int(z["q"]), T[str(z["q_t"])], zero, cc)
    elif entry == "conv_mxfp4":
        h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv = (int(v) for v in z["dims"])
        args = (z["ifm"], z["wts"], bias, OUT, T[ofm], I64(h), I64(w), I64(ci), I64(kh), I64(kw),
                I64(co), sh, sw, I64(kh_sv), I64(ci_sv), *(int(v) for v in z["act"]),
                float(z["alpha"]))
    elif entry == "gemm_gelu_mul_bfp16":
        m, k, n, act = (int(v) for v in z["dims"])
        assert ofm == "bfp16"
        args = (z["a"], z["b_gate"], z["b_up"], fm.opt(z, "bias_gate"), fm.opt(z, "bias_up"), OUT,
                I64(m), I64(k), I64(n), act)
    elif entry in ("gemm_add_bfp16", "gemm_mul_bfp16"):
        m, k, n, m2, sv_m, sv_n, sv_k = (int(v) for v in z["dims"])
        assert (sv_m, sv_n) == (64, 64)
        it = T[str(z["ifm2_t"])]
        if entry == "gemm_add_bfp16":
            args = (z["a"], z["ifm2"], it, z["b"], bias, OUT, T[ofm], I64(m), I64(k), I64(n),
                    I64(m2), I64(sv_k))
        else:
            assert it == NPU_BF16
            args = (z["a"], z["ifm2"], z["b"], bias, OUT, T[ofm], I64(m), I64(k), I64(n), I64(m2))
    elif entry in ("conv_bfp16", "conv_add_bfp16", "conv_mx6"):
        h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv, co_sv, narrow, act, h2, w2, c2 = (int(v) for v in z["dims"])
        assert co_sv == 64
        dims = (I64(h), I64(w), I64(ci), I64(kh), I64(kw), I64(co))
        tile = (sh, sw, I64(kh_sv), I64(ci_sv))
        if entry == "conv_add_bfp16":
            assert (narrow, act) == (0, 0)
            args = (z["ifm"], z["ifm2"], z["wts"], bias, OUT, T[ofm], *dims, I64(h2), I64(w2),
                    I64(c2), *tile)
        else:
            args = (z["ifm"], z["wts"], bias, OUT, T[ofm], *dims, *tile, narrow, act,
                    float(z["alpha"][0]))
    elif entry == "gemm_mx6":
        m, k, n, narrow, act = (int(v) for v in z["dims"])
        args = (z["a"], z["b"], bias, OUT, T[ofm], I64(m), I64(k), I64(n), narrow, act,
                float(z["alpha"][0]))
    elif entry == "gemm_fp8":
        m, k, n = (int(v) for v in z["dims"])
        args = (z["a"], NPU_FP8, z["b"], z["c0"], z["c2"], OUT, T[ofm], I64(m), I64(k), I64(n), 0.0)
    elif entry in ("conv_fp8", "conv_add_fp8"):
        h, w, ci, kh, kw, co, sh, sw, kh_sv, ci_sv, co_sv, act, h2, w2, c2 = (int(v) for v in z["dims"])
        a0, a1, coeff = (float(v) for v in z["fl"])
        dims = (I64(h), I64(w), I64(ci), I64(kh), I64(kw), I64(co))
        tile = (sh, sw, I64(kh_sv), I64(ci_sv), I64(co_sv))
        if entry == "conv_add_fp8":
            assert act == 0
            args = (z["ifm"], z["ifm2"], T[str(z["ifm2_t"])], z["wts"], z["c0"], z["c2"], OUT, T[ofm],
                    *dims, I64(h2), I64(w2), I64(c2), *tile, coeff)
        else:
            # fl: relu6_max (2), alpha (3) or the clip bounds (8) in the order of the words
            words = (0.0, 0.0, a0) if act == 2 else (a0, a1, 0.0)
            r16 = int(np.float16(z["ifm_r"][0]).view(np.uint16))
            assert float(np.float16(z["ifm_r"][0])) == float(z["ifm_r"][0])
            args = (z["ifm"], T[str(z["ifm_t"])], z["wts"], z["c0"], z["c2"], fm.opt(z, "slope"), OUT,
                    T[ofm], *dims, *tile, r16, act, *words)
    elif entry == "depthwise_conv_fp8":
        h, w, c, kh, kw, sh, sw, act = (int(v) for v in z["dims"])
        a0 = float(z["fl"][0])   # relu6_max (2) or alpha (3)
        args = (z["ifm"], T[str(z["ifm_t"])], z["wts"], z["c0"], z["c2"], OUT, T[ofm], I64(h),
                I64(w), I64(c), I64(kh), I64(kw), sh, sw, int(z["ifm_r"].view(np.uint16)[0]), act,
                a0 if act == 3 else 0.0, a0 if act == 2 else 0.0)
    else:
        raise AssertionError(f"unknown entry {entry}")
    fm.assert_bytes(call("npu_" + entry, *args, out_nbytes=want.size, out_dtype=np.uint8), want)

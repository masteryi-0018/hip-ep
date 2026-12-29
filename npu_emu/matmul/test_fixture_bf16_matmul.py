# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The bf16 gemm / conv entry points against the reference models of the model repository."""

import numpy as np
import pytest

import fixture as fm
from golden_float_cvt import bf16_to_f32
from npu import I64, NPU_BF16, NPU_F32, OUT, call

DIRS = ["conv_add_bf16x16_wrapper", "conv_bf16x16_buffer_wrapper", "conv_bf16x16_wrapper",
        "depthwise_conv_bf16x16_c32_wrapper", "depthwise_conv_bf16x16_wrapper",
        "gemm_bf16x16_buffer_wrapper", "gemm_bf16x16_ifm_reuse_wrapper",
        "gemm_bf16x16_transposed_wrapper", "gemm_bf16x16_wrapper",
        "gemm_quant_dequant_bf16x16_ifm_reuse_wrapper", "gemm_quant_dequant_bf16x16_wrapper",
        "gemm_w4_bf16_stream_wrapper"]
HOOKS = {"*Bf16x16*": ("compute_bit_exact",), "GemmW4Bf16*": ("compute_bit_exact",)}
f32 = np.float32


def extract(d, seen):
    """Logical operands (bf16 bits), the fp32 bias, parameters and expected output."""
    s = fm.last(seen)
    cls, data = type(s).__name__, s.data
    act = int(getattr(s, "activation", 0))
    typ = int(getattr(s, "activation_type", 0))
    if cls.startswith("GemmW4"):
        return dict(entry=d[:-len("_wrapper")], a=fm.bf16_bits(data["ifm"]),
                    q=np.asarray(data["ifm_w"]).astype(np.uint8) & 15,
                    zp=np.asarray(data["ifm_zp"]).astype(np.int8),
                    scale=fm.bf16_bits(data["ifm_scale"]), group=int(s.group_size),
                    ofm=fm.bf16_bits(data["ofm_0"]))
    alpha = f32(getattr(s, "leakyRelu_alpha", 0.0))
    clip = [f32(getattr(s, "clip_min", 0.0)), f32(getattr(s, "clip_max", 0.0))]
    if cls.startswith("Gemm"):
        bias = np.asarray(data["bias"], f32).reshape(-1) if (s.do_bias and "bias" in data) else None
        fx = dict(a=fm.bf16_bits(data["matA"]), b=fm.bf16_bits(data["matB"]))
        if cls.startswith("GemmQuantDequant"):
            inv = f32(np.array([1.0 / s.ofm_scale], dtype=f32)[0])
            fx.update(fl=np.array([inv, f32(s.ofm_scale)], f32),
                      scal=np.array([act, int(s.qdq_dtype == "int16"), int(s.ofm_zero_point)]))
        else:
            if typ == 3:  # the LeakyReLU build runs every runtime activation with an alpha
                act, alpha = 3, f32({3: alpha, 1: 0.0}.get(act, 1.0))
            fx.update(scal=np.array([act]), fl=np.array([alpha], f32))
    elif cls.startswith("Conv"):
        sh, sw, kh_sv = int(s.stride_height), int(s.stride_width), int(s.kernel_sv_height)
        fx = dict(ifm=fm.bf16_bits(data["ifm"]), wts=fm.bf16_bits(data["wts"]))
        if cls.startswith("ConvAdd"):
            with_bias = bool(s.has_bias and getattr(s, "do_bias", 1))
            bias = np.asarray(data["bias"], f32).reshape(-1) if with_bias else None
            fx.update(ifm2=fm.bf16_bits(np.asarray(data["ifm2"], f32).reshape(s._ifm2_logical_shape())),
                      scal=np.array([sh, sw, kh_sv, typ, act, int(s.act_before_add)]),
                      fl=np.array([alpha, 0.0] if typ == 3 else clip, f32))
        else:
            bias = np.asarray(data["bias"], f32).reshape(-1) if getattr(s, "do_bias", 1) else None
            if cls == "ConvBf16x16Wrapper":  # an RTP of its own
                alpha = f32(s.lrelu_alpha)
            fx.update(scal=np.array([sh, sw, kh_sv, act]), slope=data.get("prelu_slope"),
                      fl=np.array(clip if act == 8 else [alpha, 0.0], f32))
    else:
        with_bias = s.do_bias and data.get("bias") is not None
        bias = np.asarray(data["bias"], f32).reshape(-1) if with_bias else None
        wts = np.asarray(data["wts"], f32)
        fx = dict(ifm=fm.bf16_bits(data["ifm"]),
                  wts=wts if getattr(s, "fp32_wts", False) else fm.bf16_bits(wts),
                  scal=np.array([int(s.stride_height), int(s.stride_width), act]),
                  fl=np.array([alpha], f32))
    # the entry is named after the kernel the directory builds
    fx.update(entry=d[:-len("_wrapper")], bias=bias, cls=cls,
              ofm=fm.bf16_bits(np.asarray(data.get("ofm_0", data.get("ofm")), f32)))
    return fx


@pytest.mark.parametrize("d,case", fm.cases(DIRS, __file__))
def test_fixture(d, case):
    z = fm.load(case)
    entry = str(z["entry"])
    if entry == "gemm_w4_bf16_stream":
        q = z["q"]
        got = call("npu_" + entry, z["a"], q, z["zp"], z["scale"], OUT, *map(I64, q.shape),
                   int(z["group"]), out_nbytes=q.shape[1] * 2, out_dtype=np.uint16)
        fm.assert_bytes(got, z["ofm"])
        return
    scal = [int(v) for v in z["scal"]]
    fl = [float(v) for v in z["fl"]] if "fl" in z else []
    bias = fm.opt(z, "bias")
    want = z["ofm"]
    if entry.startswith("gemm"):
        a, b = z["a"], z["b"]
        (m, k), nn = a.shape, b.shape[1]
        args = (a, b, bias, NPU_F32, OUT, I64(m), I64(k), I64(nn))
        if entry.startswith("gemm_quant_dequant"):
            act, signed, zp = scal
            args += (fl[0], fl[1], float(zp), signed)
        args += (scal[0],) + ((fl[0],) if entry == "gemm_bf16x16" else ())
    else:
        # the convolution bias is bf16: the model's fp32 values convert exactly
        if bias is not None:
            bits = fm.bf16_bits(bias)
            fm.assert_bytes(bf16_to_f32(bits), bias.astype(np.float32))
            bias = bits
        ifm, wts = z["ifm"], z["wts"]
        if entry.startswith("conv"):
            h, w, ci = ifm.shape
            kh, kw, _, co = wts.shape
            geo = (I64(h), I64(w), I64(ci), I64(kh), I64(kw), I64(co))
            if entry == "conv_add_bf16x16":
                sh, sw, kh_sv, typ, act, before = scal
                h2, w2, c2 = z["ifm2"].shape
                assert c2 == co
                args = (ifm, z["ifm2"], wts, bias, OUT, *geo, I64(h2), I64(w2), sh, sw, I64(kh_sv),
                        typ, act, before, *fl)
            else:
                sh, sw, kh_sv, act = scal
                if entry == "conv_bf16x16_buffer":
                    args = (ifm, wts, bias, OUT, *geo, sh, sw, I64(kh_sv), fl[0], act)
                else:
                    args = (ifm, wts, bias, fm.opt(z, "slope"), OUT, *geo, sh, sw, I64(kh_sv), act,
                            *fl)
        else:
            h, w, c = ifm.shape
            kh, kw, _ = wts.shape
            sh, sw, act = scal
            wt = () if entry.endswith("c32") else (NPU_F32 if wts.dtype == f32 else NPU_BF16,)
            args = (ifm, wts, *wt, bias, OUT, I64(h), I64(w), I64(c), I64(kh), I64(kw), sh, sw,
                    fl[0], act)
    got = call("npu_" + entry, *args, out_nbytes=want.size * 2, out_dtype=np.uint16)
    fm.assert_bytes(got, want)

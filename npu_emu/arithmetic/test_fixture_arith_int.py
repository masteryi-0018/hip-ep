# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Integer / QDQ arithmetic entry points against NPU reference outputs, byte for byte."""

import numpy as np
import pytest

from arith_testing import BC3D as PRE
from arith_testing import run_both, volume
from fixture import SHORT, TYPES, cases, check, data, ofm, rtp_words, tensor_descr, words
from fixture import testcase as load

FLAT = ["qdq_elementwise_add_a8_wrapper", "qdq_elementwise_add_a16_wrapper",
        "qdq_elementwise_sub_a8_wrapper", "qdq_elementwise_sub_a16_wrapper",
        "qdq_elementwise_mul_a8_wrapper", "qdq_elementwise_mul_a16_wrapper"]
FLAT_FUSED = ["qdq_elementwise_add_fused_a8_wrapper", "qdq_elementwise_add_fused_a16_wrapper",
              "qdq_elementwise_sub_fused_a8_wrapper", "qdq_elementwise_sub_fused_a16_wrapper",
              "qdq_elementwise_mul_fused_a8_wrapper", "qdq_elementwise_mul_fused_a16_wrapper"]
XINT = ["xint8_add_wrapper", "elementwise_add_fused_a8_xint_wrapper", "xint8_mac_wrapper"]
BC3D = [f"qdq_elementwise_broadcasting3d_{op}_a{b}_wrapper" for op in ("add", "sub", "mul")
        for b in (8, 16)]
BC3D_FUSED = [f"qdq_elementwise_broadcasting3d_{op}_fused_a{b}_wrapper"
              for op in ("add", "sub", "mul") for b in (8, 16)]
MAC_FUSED = [f"qdq_elementwise_broadcasting3d_mac_fused_{v}_wrapper"
             for v in ("a8w8", "a16w8", "a16w16")]

ACT_RELU6, ACT_GELU, ACT_PRELU, ACT_HARDSIGMOID = 2, 6, 9, 13


def fwords(w):
    return [float(x) for x in np.asarray(w, np.uint32).view(np.float32)]


def int_type(bits, signed):
    return f"{'' if signed else 'u'}int{bits}"


def bits_of(t):
    return 8 if t.endswith("int8") else 16


def operand(case, t, k, dtype):
    """Operand k of type dtype as a logical HWC tensor."""
    return volume(case, t, k, {1: "ifm32.txt", 2: "wts32.txt", 3: "ifm2_32.txt"}[k],
                  TYPES[dtype][1])


def check_hwc(case, out):
    """The outputs (entry, model) against the valid part of the NPU's."""
    got, ref = out
    (h, w, c), pshape, _ = tensor_descr(case)
    want = data(case, ofm(case), got.dtype)[:np.prod(pshape)].reshape(pshape)
    check(got, np.ascontiguousarray(want[:h, :w, :c]), ref)


def check_flat(case, out):
    got, ref = out
    check(got, data(case, ofm(case), got.dtype)[:got.size], ref)


def flat_operands(case, t, dtype):
    n = t["ifm_sv_size"] * t["ifm_sv_iteration"]
    return n, *(data(case, f, TYPES[dtype][1])[:n] for f in ("ifm32.txt", "wts32.txt"))


@pytest.mark.parametrize("d,case", cases(FLAT))
def test_flat(d, case):
    t = load(case)
    it, ot = t["ifm_dtype"], t["ofm_dtype"]
    n, a, b = flat_operands(case, t, it)
    op, nc = ("mul", 4) if "_mul_" in d else ("add", 3)
    c = fwords(rtp_words(case)[2:2 + nc])  # after the two loop-count words
    check_flat(case, run_both(f"elementwise_{op}_a{bits_of(it)}", a, SHORT[it], b, SHORT[ot], n,
                              *c))


def fused_op(d):
    return next(op for op in ("add", "sub", "mul") if f"_{op}_" in d)


@pytest.mark.parametrize("d,case", cases(FLAT_FUSED))
def test_flat_fused(d, case):
    t = load(case)
    it, ot = t["ifm_dtype"], t["ofm_dtype"]
    n, a, b = flat_operands(case, t, it)
    op = fused_op(d)
    nc = 4 if op == "mul" else 3  # coefficients, then the two activation words
    w = fwords(words(case)[:nc + 2])
    act = int(t["activation_type"])
    if act == ACT_HARDSIGMOID:  # built as the clip, its alpha and beta folded into the words
        act = ACT_RELU6
    check_flat(case, run_both(f"elementwise_{op}_fused_a{bits_of(it)}", a, SHORT[it], b, SHORT[ot],
                              n, *w[:nc], act, *w[nc:]))


@pytest.mark.parametrize("d,case", cases(XINT))
def test_xint(d, case):
    t = load(case)
    if d == "xint8_mac_wrapper":
        ty = [int_type(8, t[f"signed_ifm{k}"]) for k in (1, 2, 3)]
        x = [operand(case, t, k, dt) for k, dt in zip((1, 2, 3), ty)]
        fx = (int(v) for v in words(case)[:4].view(np.int32))
        check_hwc(case, run_both("elementwise_mac_a8",
                                 *(v for xk, dt in zip(x, ty) for v in (xk, SHORT[dt])),
                                 SHORT[int_type(8, t["signed_ofm"])], *(v.shape for v in x), *fx))
        return
    n, a, b = flat_operands(case, t, "int8")
    w = fwords(words(case)[:5])
    if d == "xint8_add_wrapper":
        out = run_both("elementwise_add_a8_xint", a, b, n, *w[:3])
    else:
        out = run_both("elementwise_add_fused_a8_xint", a, b, n, *w[:2], int(t["activation_type"]),
                       *w[3:])
    check_flat(case, out)


@pytest.mark.parametrize("d,case", cases(BC3D))
def test_bc3d(d, case):
    t = load(case)
    # the output takes the input type
    assert bool(t["signed_ifm"]) == bool(t["signed_ofm"])
    dt = int_type(bits_of(t["dtype"]), t["signed_ifm"])
    a, b = (operand(case, t, k, dt) for k in (1, 2))
    op, nc = ("mul", 4) if "_mul_" in d else ("add", 3)
    check_hwc(case, run_both(f"qdq_{PRE}{op}_a{bits_of(dt)}", a, SHORT[dt], b, a.shape, b.shape,
                             *fwords(words(case)[:nc])))


@pytest.mark.parametrize("d,case", cases(BC3D_FUSED))
def test_bc3d_fused(d, case):
    t = load(case)
    dt = t["dtype"]
    act = int(t["activation_type"])
    a, b = (operand(case, t, k, dt) for k in (1, 2))
    w, op = words(case), fused_op(d)
    slope = None
    if act == ACT_PRELU:
        # per channel block: a 32-word header, then the block's slopes
        sv = t["ifm1_physical_sv_channel"]
        blocks = w[:(32 + sv) * t["ifm1_channel_iteration"]].reshape(-1, 32 + sv)
        slope = np.ascontiguousarray(blocks[:, 32:].reshape(-1)[:a.shape[2]]).view(np.float32)
    k = fwords(w[:8])
    if op == "mul":  # ifm1_zero_point, and ifm2_zero_point where the activation has one
        z = [int(v) for v in w[:9].view(np.int32)]
        k = k[:6] + [z[6], k[7], *(z[8:] or [0])]
    elif act == ACT_GELU:  # the coefficients of the GeLU follow the 32 words of the add
        k += [int(w[32:33].view(np.int32)[0]), *fwords(w[33:37])]
    else:
        k += [0] * 5
    check_hwc(case, run_both(f"qdq_{PRE}{op}_fused_a{bits_of(dt)}", a, SHORT[dt], b, a.shape,
                             b.shape, k, act, slope))


@pytest.mark.parametrize("d,case", cases(MAC_FUSED))
def test_mac_fused(d, case):
    t = load(case)
    ty = [t["dtype"], t["wts_dtype"], t["addend_dtype"]]
    a, b, c = (operand(case, t, k, dt) for k, dt in zip((1, 2, 3), ty))
    assert b.shape == c.shape
    k = fwords(words(case)[:7]) + [int(words(case)[7:8].view(np.int32)[0])]
    ta, tb, tc = (SHORT[dt] for dt in ty)
    check_hwc(case, run_both(d.removesuffix("_wrapper"), a, ta, b, tb, c, tc, a.shape, b.shape, k,
                             int(t["activation_type"])))

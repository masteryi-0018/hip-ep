# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Floating-point arithmetic entry points and the numpy model against NPU reference outputs."""

import numpy as np
import pytest

import golden_arith_float as ga
from arith_testing import BC3D, batchnorm_layout, phys, run_both, valid, volume
from fixture import SHORT, cases, check, data, ofm, rtp_words
from fixture import testcase as tc
from golden_block_fp import encode_bfp16
from golden_int_round import Rnd
from golden_mmac import decode_bfp16_identity


# Every runner returns (entry output, model output, NPU output).

def floats(case, name):
    return [float(v) for v in data(case, name, np.float32)]


def bcast_bits(t, k):
    v1, vk = valid(t, 1), valid(t, k)
    return sum(bit for bit, a, b in zip((4, 2, 1), v1, vk) if b == 1 and a != 1)


def ceil8(c):
    return (c + 7) // 8 * 8


def blocks(case, fname, t, k, cv8):
    """bfp16 operand k: (h, w, blocks, 9) bytes; C-broadcast keeps one block."""
    p = phys(t, k)
    x = data(case, fname)[:p[0] * p[1] * p[2] // 8 * 9].reshape(p[0], p[1], p[2] // 8, 9)
    v1 = valid(t, 1)
    bc = 0 if k == 1 else bcast_bits(t, k)
    hk = 1 if bc & 4 else v1[0]
    wk = 1 if bc & 2 else v1[1]
    nb = 1 if bc & 1 else cv8 // 8
    return np.ascontiguousarray(x[:hk, :wk, :nb]).reshape(-1), bc


def padded_scalars(case, fname, t, k, dt):
    """fp8 scalars of the C-broadcast operand k as the NPU decodes them: a NaN in the padding
    that shares a scalar's group of 8 reaches it."""
    group = volume(case, t, k, fname, dt, C=8)
    nan = ((group & 0x7F) == 0x7F).any(axis=2, keepdims=True)
    return np.where(nan, dt(0x7F), group[..., :1])


def broadcast_blocks(case, fname, t, k):
    """The C-broadcast bfp16 operand k, one block per pixel holding the scalar the NPU decodes:
    its group is the 8 blocks from the pixel's first one on in the L1 tile, padding included."""
    p, v1 = phys(t, k), valid(t, 1)
    bpp = p[2] // 8
    x = data(case, fname)[:p[0] * p[1] * bpp * 9].reshape(p[0], p[1], bpp, 9)
    bc = bcast_bits(t, k)
    sh, sw = (int(t[f"ifm{k}_physical_sv_{a}"]) for a in ("height", "width"))
    v = np.zeros((p[0], p[1]), np.float32)
    for h0 in range(0, p[0], sh):
        for w0 in range(0, p[1], sw):
            tile = x[h0:h0 + sh, w0:w0 + sw].reshape(-1, 9)
            pad = np.concatenate([tile, np.zeros((8, 9), np.uint8)])
            for q in range(sh * sw):
                v[h0 + q // sw, w0 + q % sw] = decode_bfp16_identity(pad[q * bpp:q * bpp + 8])[0]
    v = v[:1 if bc & 4 else v1[0], :1 if bc & 2 else v1[1]]
    blk = encode_bfp16(np.repeat(v.reshape(-1), 8), Rnd.kHalfEven)
    return blk, bc


def activation(t):
    return (int(t.get("activation_type", 0)),
            *(float(t.get(k, 0.0)) for k in ("activation_coeff0", "activation_coeff1")))


def run_bin16(case, w):
    t = tc(case)
    x1, x2 = (volume(case, t, k, f, np.uint16) for k, f in ((1, "ifm32.txt"), (2, "wts32.txt")))
    if w == "add_bf16":
        params = (int(t.get("is_sub_flag", 0)), int(t.get("negate_flag", 0)), *activation(t))
    elif w == "mul_bf16":
        params = activation(t)
    else:
        params = (int(t["swap_inputs"]),)
    return (*run_both(BC3D + w, x1, SHORT[t.get("ifm_dtype", "bfloat16")], x2, x1.shape, x2.shape,
                      *params), volume(case, t, 1, ofm(case), np.uint16))


def run_mac16(case, w):
    t = tc(case)
    x1, x2, x3 = (volume(case, t, k, f, np.uint16) for k, f in
                  ((1, "ifm32.txt"), (2, "ifm2_32.txt"), (3, "wts32.txt")))
    assert x2.shape == x3.shape
    return (*run_both(BC3D + w, x1, SHORT[t.get("ifm_dtype", "bfloat16")], x2, x3, x1.shape,
                      x2.shape, *activation(t)), volume(case, t, 1, ofm(case), np.uint16))


def run_bfp(case, w):
    t = tc(case)
    H, W, C = valid(t, 1)
    nb, C8 = ceil8(C) // 8, phys(t, 1)[2]  # the padding channels share the decode groups
    x1, _ = blocks(case, "ifm32.txt", t, 1, C8)
    if bcast_bits(t, 2) & 1:
        x2, bc = broadcast_blocks(case, "wts32.txt", t, 2)
    else:
        x2, bc = blocks(case, "wts32.txt", t, 2, C8)
    extra = (int(t.get("swap_inputs", 0)),) if w[:3] in ("sub", "div") else ()
    out = run_both(BC3D + w, x1, x2, (H, W, C8), ga._bshape(bc, H, W, C8), *extra)
    want, _ = blocks(case, ofm(case), t, 1, nb * 8)
    return (*(a.reshape(H, W, -1, 9)[:, :, :nb].reshape(-1) for a in out), want)


def run_mul_add(case, w):
    t = tc(case)
    H, W, C = valid(t, 1)
    C8 = ceil8(C)
    x1, _ = blocks(case, "ifm32.txt", t, 1, C8)
    ops = []
    for k, f in ((2, "ifm2_32.txt"), (3, "wts32.txt")):
        if t[f"ifm{k}_dtype"] == "bfp16":
            x, bc = blocks(case, f, t, k, C8)
            ops.append((x, "bfp16", bc))
        else:
            x = volume(case, t, k, f, np.uint16, C=C8)
            ops.append((x, "bf16", bcast_bits(t, k)))
    (x2, t2, bc2), (x3, t3, bc3) = ops
    act_type, activation = int(t["activation_type"]), int(t["activation"])
    rw = rtp_words(case)
    # clip_min / clip_max: the bf16 halves of word 13.
    lo, hi = (int(rw[13]) >> s & 0xFFFF for s in (0, 16))
    out_bfp = t["ofm_dtype"] == "bfp16"
    got, ref = run_both(BC3D + w, x1, x2, t2, x3, t3, "bfp16" if out_bfp else "bf16", (H, W, C8),
                        ga._bshape(bc2, H, W, C8), ga._bshape(bc3, H, W, C8), act_type, activation,
                        lo, hi)
    if out_bfp:
        return got, ref, blocks(case, ofm(case), t, 1, C8)[0]
    got, ref = (np.ascontiguousarray(a.view(np.uint16).reshape(H, W, C8)[:, :, :C])
                for a in (got, ref))
    return got, ref, volume(case, t, 1, ofm(case), np.uint16)


def run_bin_fp8(case, w):
    t = tc(case)
    x1, x2 = (volume(case, t, k, f, np.uint8) for k, f in ((1, "ifm32.txt"), (2, "wts32.txt")))
    co = floats(case, "coeff32.txt")
    if w == "add_fp8":
        table = np.array(co[4:262], np.float32) if len(co) >= 262 else None
        params = (*co[:2], int(t.get("activation_type", 0)),
                  *(co[2:4] if len(co) > 3 else (0.0, 0.0)), table)
    elif w == "mul_fp8":
        params = (co[0],)
        if bcast_bits(t, 2) & 1:
            x2 = padded_scalars(case, "wts32.txt", t, 2, np.uint8)
    else:
        params = (co[0], int(t["swap_inputs"]))
    return (*run_both(BC3D + w, x1, x2, x1.shape, x2.shape, *params),
            volume(case, t, 1, ofm(case), np.uint8))


def run_mac_fp8(case, w):
    t = tc(case)
    x1, x2, x3 = (volume(case, t, k, f, np.uint8) for k, f in
                  ((1, "ifm32.txt"), (2, "wts32.txt"), (3, "ifm2_32.txt")))
    assert x2.shape == x3.shape
    co = floats(case, "coeff32.txt")
    act = int(t.get("activation_type", 0))
    a0, a1 = 0.0, 0.0
    if act in (ga.RELU, ga.RELU6):
        a0 = co[5]
        a1 = co[6] if act == ga.RELU6 else 0.0
    elif act == ga.LRELU:
        a0 = co[96]
    return (*run_both(BC3D + w, x1, x2, x3, x1.shape, x2.shape, co[0], co[4], act, a0, a1),
            volume(case, t, 1, ofm(case), np.uint8))


def run_unary(case, w):
    t = tc(case)
    n = t["ifm_sv_size"] * t.get("ifm_sv_iteration", 1)
    fp8 = w.endswith("fp8")
    dt = np.uint8 if fp8 else np.uint16
    x, want = (data(case, name, dt)[:n] for name in ("ifm32.txt", ofm(case)))
    if w == "square_fp8":
        params = floats(case, "coeff32.txt")[:1]
    elif w == "square_bf16":
        params = ()
    else:
        wt = floats(case, "wts32.txt")
        if w.startswith("leakyrelu"):
            params = wt[:2 if fp8 else 1]
        else:
            C = int(t["ifm_sv_channel"])
            D = np.array(wt[32:32 + C] if fp8 else wt[:C], np.float32)
            params = (C, wt[0], D) if fp8 else (C, D)
    types = () if fp8 else (SHORT[t["ifm_dtype"]],)
    return (*run_both(f"elementwise_{w}", x, *types, n, *params), want)


def run_batchnorm(case, w):
    t = tc(case)
    C, cs = t["ifm_sv_depth"], int(t["c_stride"])
    to_logical, one_copy, n = batchnorm_layout(t, C, cs)
    dt = np.uint8 if t["dtype"] == "float8" else np.uint16
    x, want = (to_logical(data(case, name, dt)) for name in ("ifm32.txt", ofm(case)))
    wts, k = data(case, "wts32.txt", np.uint16), C * 32 // cs
    alpha = float(wts[2 * k:2 * k + 2].view(np.float32)[0])
    return (*run_both(w, x, SHORT[t["dtype"]], n, C, one_copy(wts[:k]), one_copy(wts[k:2 * k]),
                      int(t["activation_type"]), alpha), want)


# dump dir -> (entry key, runner)
DIRS = {
    "elementwise_broadcasting3d_add_bf16_wrapper": ("add_bf16", run_bin16),
    "elementwise_broadcasting3d_sub_bf16_wrapper": ("add_bf16", run_bin16),
    "elementwise_broadcasting3d_mul_bf16_wrapper": ("mul_bf16", run_bin16),
    "elementwise_broadcasting3d_div_bf16_wrapper": ("div_bf16", run_bin16),
    "elementwise_broadcasting3d_mac_fused_bf16_wrapper": ("mac_fused_bf16", run_mac16),
    "elementwise_broadcasting3d_add_bfp16_wrapper": ("add_bfp16", run_bfp),
    "elementwise_broadcasting3d_sub_bfp16_wrapper": ("sub_bfp16", run_bfp),
    "elementwise_broadcasting3d_mul_bfp16_wrapper": ("mul_bfp16", run_bfp),
    "elementwise_broadcasting3d_div_bfp16_wrapper": ("div_bfp16", run_bfp),
    "elementwise_broadcasting3d_mul_add_bfp16_wrapper": ("mul_add_bfp16", run_mul_add),
    "elementwise_broadcasting3d_add_fp8_wrapper": ("add_fp8", run_bin_fp8),
    "elementwise_broadcasting3d_sub_fp8_wrapper": ("add_fp8", run_bin_fp8),
    "elementwise_broadcasting3d_mul_fp8_wrapper": ("mul_fp8", run_bin_fp8),
    "elementwise_broadcasting3d_div_fp8_wrapper": ("div_fp8", run_bin_fp8),
    "elementwise_broadcasting3d_mac_fused_fp8_wrapper": ("mac_fused_fp8", run_mac_fp8),
    "leakyrelu_bf16_wrapper": ("leakyrelu_bf16", run_unary),
    "leakyrelu_fp8_wrapper": ("leakyrelu_fp8", run_unary),
    "prelu_bf16_wrapper": ("prelu_bf16", run_unary),
    "prelu_fp8_wrapper": ("prelu_fp8", run_unary),
    "square_bf16_wrapper": ("square_bf16", run_unary),
    "square_fp8_wrapper": ("square_fp8", run_unary),
    "batchnorm2d_stream_bf16_wrapper": ("batchnorm2d_stream_bf16", run_batchnorm),
}

CASES = cases(sorted(DIRS))


@pytest.mark.skipif(not CASES, reason="no fixture cases")
@pytest.mark.parametrize("wdir,case", CASES)
def test_fixture_arith_float(wdir, case):
    key, runner = DIRS[wdir]
    got, ref, want = runner(case, key)
    check(got, want, ref)

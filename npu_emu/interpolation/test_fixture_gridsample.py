# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""gridsample.h entry points against NPU reference outputs, byte for byte."""

import ctypes

import numpy as np
import pytest

import golden_gridsample as gs
from fixture import HALF as FLOAT
from fixture import INT, cases, check, data, ofm, words
from fixture import testcase as tc
from npu import I64, OUT, GridQdq, call


def ifm_slices(case, t, dt, align):
    """Per channel pair an [H][W][2] slice padded to `align` elements
    -> [H][W][C]."""
    H, W, ci = t["in_h"], t["in_w"], t["c_iteration"]
    flat = data(case, "ifm32.txt", dt)
    n, step = H * W * 2, -(-H * W * 2 // align) * align
    return np.ascontiguousarray(np.concatenate(
        [flat[k * step:k * step + n].reshape(H, W, 2) for k in range(ci)], axis=-1))


def ofm_slices(case, t, dt, align):
    """Per channel pair and width iteration an [Ho][sv_out_w][2] slice padded to
    `align` elements -> [Ho][Wo][C]."""
    Ho, Wo, C = t["out_h"], t["out_w"], t["in_c"]
    sw, wi, ci = t["sv_out_w"], t["w_iteration"], t["c_iteration"]
    flat = data(case, ofm(case), dt)
    n = Ho * sw * 2
    step = -(-n // align) * align
    out = np.empty((Ho, Wo, C), dt)
    pos = 0
    for c in range(ci):
        for w in range(wi):
            out[:, w * sw:(w + 1) * sw, 2 * c:2 * c + 2] = flat[pos:pos + n].reshape(Ho, sw, 2)
            pos += step
    return out


def ofm_hwc(case, t, dt):
    Ho, Wo, C = t["out_h"], t["out_w"], t["in_c"]
    return data(case, ofm(case), dt)[:Ho * Wo * C].reshape(Ho, Wo, C)


def grid_u16(case, t):
    Ho, Wo = t["out_h"], t["out_w"]
    return np.ascontiguousarray(data(case, "wts32.txt", np.uint16)[:Ho * Wo * 2].reshape(Ho, Wo, 2))


def qdq_coeff(case):
    w = words(case)
    return tuple(int(w[k:k + 1].view(np.int32)[0]) if k % 2 == 0 else
                 float(w[k:k + 1].view(np.float32)[0]) for k in range(6))


# Each loader returns (entry point, args before OUT, args after the sizes, reference model output,
# want).

def load_bf16(case, t):
    nt, tn = FLOAT[t["ifm_dtype"]]
    x = ifm_slices(case, t, np.uint16, 32)
    grid = grid_u16(case, t)
    return ("npu_gridsample_bf16", (x, nt, grid), (), gs.gridsample_bf16(x, grid, tn),
            ofm_hwc(case, t, np.uint16))


def load_fp8(case, t):
    nt, tn = FLOAT[t["wts_dtype"]]
    x = ifm_slices(case, t, np.uint8, 64)
    grid = grid_u16(case, t)
    scales = tuple(float(v) for v in words(case)[:2].view(np.float32))  # s_in, 1 / s_out
    return ("npu_gridsample_fp8", (x, grid, nt), scales, gs.gridsample_fp8(x, grid, tn, *scales),
            ofm_slices(case, t, np.uint8, 64))


def load_qdq_a16(case, t):
    nt, dt, tn = INT[t["ifm_dtype"]]
    x = ifm_slices(case, t, dt, 32)
    grid = grid_u16(case, t)
    q, al = qdq_coeff(case), t["align_corners"]
    ct, cn = FLOAT[t.get("compute_dtype", "bfloat16")]
    return ("npu_qdq_gridsample_a16", (x, nt, grid), (al, ct, GridQdq(*q)),
            gs.qdq_gridsample_a16(x, grid, al, q, cn, tn), ofm_hwc(case, t, dt))


def load_qdq_a8(case, t):
    nt, dt, tn = INT[t["ifm_dtype"]]
    x = ifm_slices(case, t, dt, 64)
    grid = grid_u16(case, t)
    q, al = qdq_coeff(case), t["align_corners"]
    return ("npu_qdq_gridsample_a8", (x, nt, grid), (al, GridQdq(*q)),
            gs.qdq_gridsample_a8(x, grid, al, q, tn), ofm_slices(case, t, dt, 1))


LOADERS = {"gridsample_bf16_wrapper": load_bf16, "gridsample_fp8_wrapper": load_fp8,
           "qdq_gridsample_a16_wrapper": load_qdq_a16, "qdq_gridsample_a8_wrapper": load_qdq_a8}

CASES = cases(list(LOADERS))


@pytest.mark.skipif(not CASES, reason="no fixture cases")
@pytest.mark.parametrize("wrapper,case", CASES)
def test_fixture_gridsample(wrapper, case):
    t = tc(case)
    name, pre, post, ref, want = LOADERS[wrapper](case, t)
    sizes = [I64(t[k]) for k in ("in_h", "in_w", "in_c", "out_h", "out_w")]
    got = call(name, *pre, OUT, *sizes, *post, out_nbytes=want.nbytes, out_dtype=want.dtype)
    check(got, want, ref)


# ---- grid from an int8 flow, fused with its ReduceL2 ----

# coeff block words: 6 qdq words, then magic and these header fields
HEADER = ("ka", "mq_x", "msh_x", "mq_y", "msh_y", "shift", "ax", "bx", "ay", "by", "norm_mode",
          "n_mq", "n_msh", "out_shift", "grid_bytes", "f_up", "tx_off", "ty_off", "pre",
          "p_mq", "p_msh", "p_am", "p_ac", "p_ash")


class GridFlow(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in gs.FLOW_FIELDS]


FLOW_DIRS = {"qdq_Gridsample_ReduceL2_Fused_a8_wrapper": False,
             "qdq_Resize_Gridsample_ReduceL2_Fused_a8_wrapper": True}
FLOW_CASES = cases(list(FLOW_DIRS))


def flow_tables(w, h, Ho, Wo):
    """tx [Wo] and ty [Ho] of the coeff block w with header h: tx has 32 bytes per 4 columns (their
    4 codes repeated), ty each code 4 times."""
    raw = w.view(np.int8)
    tx = raw[h["tx_off"]:h["tx_off"] + 8 * Wo].reshape(-1, 32)[:, :4].reshape(-1)
    return np.ascontiguousarray(tx), np.ascontiguousarray(raw[h["ty_off"]:h["ty_off"] + 4 * Ho:4])


@pytest.mark.skipif(not FLOW_CASES, reason="no fixture cases")
@pytest.mark.parametrize("wrapper,case", FLOW_CASES)
def test_fixture_gridsample_reducel2_fused(wrapper, case):
    t = tc(case)
    H, W, Ho, Wo = t["in_h"], t["in_w"], t["out_h"], t["out_w"]
    w = words(case)
    h = dict(zip(HEADER, w[7:7 + len(HEADER)].view(np.int32).tolist()))
    tx, ty = flow_tables(w, h, Ho, Wo)
    up = h["f_up"]
    fs = (Ho // 2, Wo // 2, 4) if up else (Ho, Wo, 4)
    n = fs[0] * fs[1] * 4
    x = data(case, "ifm32.txt", np.int8)[:H * W * 4].reshape(H, W, 4)
    flows = [data(case, "wts32.txt", np.int8)[:n].reshape(fs)]
    pad, q = t["padding_mode"], qdq_coeff(case)
    p = {k: h[k] for k in gs.FLOW_FIELDS}
    if FLOW_DIRS[wrapper]:
        flows.append(data(case, "ifm2_32.txt", np.int8)[:n].reshape(fs))
        ref = gs.qdq_Resize_Gridsample_ReduceL2_Fused_a8(x, *flows, tx, ty, pad, up, q, p)
    else:
        ref = gs.qdq_Gridsample_ReduceL2_Fused_a8(x, *flows, tx, ty, pad, up, q, p)
    got = call("npu_" + wrapper.removesuffix("_wrapper"), x, *flows, tx, ty, OUT, I64(H), I64(W),
               I64(Ho), I64(Wo), pad, up, GridQdq(*q), GridFlow(**p), out_nbytes=Ho * Wo * 8,
               out_dtype=np.int8)
    check(got, data(case, ofm(case), np.int8)[:Ho * Wo * 8], ref)


# coeff block words of the float grid chain (ax, bx, ... = k_x, b_x, ...)
FLOAT_HEADER = ("ka", "ax", "ay", "bx", "by", "norm_mode", "n_mq", "n_msh", "out_shift", "tx_off",
                "ty_off")
FLOAT_CASES = cases(["qdq_Gridsample_ReduceL2_Fused_float_wrapper"])


@pytest.mark.skipif(not FLOAT_CASES, reason="no fixture cases")
@pytest.mark.parametrize("wrapper,case", FLOAT_CASES)
def test_fixture_gridsample_reducel2_fused_float(wrapper, case):
    t = tc(case)
    H, W, Ho, Wo, up = (t[k] for k in ("in_h", "in_w", "out_h", "out_w", "f_up"))
    w = words(case)
    h = dict(zip(FLOAT_HEADER, w[:len(FLOAT_HEADER)].view(np.int32).tolist()))
    tx, ty = flow_tables(w, h, Ho, Wo)
    fs = (Ho // 2, Wo // 2, 4) if up else (Ho, Wo, 4)
    x = data(case, "ifm32.txt", np.int8)[:H * W * 4].reshape(H, W, 4)
    flow = data(case, "wts32.txt", np.int8)[:int(np.prod(fs))].reshape(fs)
    p = {k: h.get(k, 0) for k in gs.FLOW_FIELDS}
    got = call("npu_qdq_Gridsample_ReduceL2_Fused_float", x, flow, tx, ty, OUT, I64(H), I64(W),
               I64(Ho), I64(Wo), up, GridFlow(**p), out_nbytes=Ho * Wo * 8, out_dtype=np.int8)
    check(got, data(case, ofm(case), np.int8)[:Ho * Wo * 8],
          gs.qdq_Gridsample_ReduceL2_Fused_float(x, flow, tx, ty, up, p))

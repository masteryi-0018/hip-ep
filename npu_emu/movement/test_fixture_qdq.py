# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""qdq.h entry points against NPU reference outputs, over the valid region."""

import ctypes

import numpy as np
import pytest

import test_fixture_movement as tm
from fixture import assert_bytes, cases, data, ofm, run_unary, testcase as tc, unblock, words
from golden_movement import onnx_nearest_index
from movement_testing import S16
from npu import I64, NPU_I8, NPU_I16, NPU_U8, NPU_U16, OUT
from npu import DevList, GridQdq, Host
from testing import call_n as go
from testing import shp

INT = {"int8": (NPU_I8, np.int8), "uint8": (NPU_U8, np.uint8),
       "int16": (NPU_I16, np.int16), "uint16": (NPU_U16, np.uint16),
       # where also selects bf16 / f16 / fp8 elements (bit copies)
       "bfloat16": (NPU_U16, np.uint16), "float16": (NPU_U16, np.uint16),
       "float8": (NPU_U8, np.uint8)}


def signed(bits, s):
    return {8: ("uint8", "int8"), 16: ("uint16", "int16")}[bits][int(bool(s))]


def coeffs(case, k, name="coeff32.txt"):
    return [float(v) for v in words(case, name)[:k].view(np.float32)]


def shift_of(case, name="coeff32.txt"):
    """The int16 shift in the low half of word 2."""
    return S16(int(words(case, name)[2:3].view(np.int16)[0]))


def hwc_operand(case, t, k, fname, dt, it):
    """The valid [H][W][C] corner of operand k's padded tensor in a data file; `it` is the operand
    with the iteration counts (a broadcast dimension of another one is stored once)."""
    dims = ("height", "width", "channel")
    valid = [t[f"{k}_valid_full_{d}"] for d in dims]
    phys = [t[f"{k}_physical_sv_{d}"] * (t[f"{it}_{d}_iteration"] if k == it or v > 1 else 1)
            for d, v in zip(dims, valid)]
    x = data(case, fname, dt)[:np.prod(phys)].reshape(phys)
    return np.ascontiguousarray(x[:valid[0], :valid[1], :valid[2]])


# Each runner returns (got, want) over the valid region.

def run_binary(case, t, op, bits):
    if op == "max":
        a_t = b_t = t["ifm_dtype"]
        ot, odt = INT[t["ofm_dtype"]]
    else:
        a_t, b_t = t["ifm1_dtype"], t["ifm2_dtype"]
        ot, odt = NPU_I8, np.int8
    at, adt = INT[a_t]
    bt, bdt = INT[b_t]
    a = data(case, "ifm32.txt", adt)
    b = data(case, "wts32.txt", bdt)
    want = data(case, ofm(case), odt)
    if op == "max":
        assert at == bt == ot, "max: one type"
        got = go(f"npu_elementwise_max_a{bits}", a, at, b, OUT, I64(len(a)), *coeffs(case, 6),
                 n=len(a), dt=odt)
    else:
        got = go(f"npu_elementwise_{op}_a{bits}", a, at, b, bt, OUT, I64(len(a)),
                 *coeffs(case, 4), n=len(a), dt=odt)
    return got, want[:len(a)]


def run_where(case, t, bits, qdq):
    dt = INT[t["dtype"] if qdq else t["ifm_dtype"]][1]
    cdt = np.int16 if qdq and bits == 16 else np.int8
    cond = hwc_operand(case, t, "condition", "ifm32.txt", cdt, "X")
    x = hwc_operand(case, t, "X", "wts32.txt", dt, "X")
    want = hwc_operand(case, t, "X", ofm(case), dt, "X")
    shapes = (shp(x.shape), shp(cond.shape))
    pos = t["scalar_position"]
    if qdq:
        c0, c1 = coeffs(case, 2)
        y = int(words(case)[2:3].view(np.int32)[0])
        got = go(f"npu_qdq_elementwise_broadcasting3d_where_a{bits}", cond, x, INT[t["dtype"]][0],
                 OUT, *shapes, pos, c0, c1, y, n=x.size, dt=dt)
    else:
        y = int(data(case, "ifm2_32.txt", np.uint8 if bits == 8 else np.uint16)[0])
        got = go(f"npu_elementwise_broadcasting3d_where_a{bits}", cond, x, OUT, *shapes, pos, y,
                 n=x.size, dt=dt)
    return got, want


def run_min(case, t, bits):
    nt, dt = INT[t["dtype"]]
    a = hwc_operand(case, t, "ifm1", "ifm32.txt", dt, "ifm1")
    b = hwc_operand(case, t, "ifm2", "wts32.txt", dt, "ifm1")
    want = hwc_operand(case, t, "ifm1", ofm(case), dt, "ifm1")
    got = go(f"npu_qdq_elementwise_broadcasting3d_min_a{bits}", a, nt, b, OUT,
             shp(a.shape), shp(b.shape), *coeffs(case, 6), n=a.size, dt=dt)
    return got, want


def run_reduce(case, t, op, bits, qdq):
    nt, dt = INT[t["dtype"]]
    H = t["ifm_sv_height"] * t["ifm_height_iteration"]
    W = t["ifm_sv_width"] * t["ifm_width_iteration"]
    Cp = t["ifm_sv_depth"] * t["ifm_depth_iteration"]
    C = t.get("ifm_sv_depth_real", t["ifm_sv_depth"]) * t["ifm_depth_iteration"]
    x = np.ascontiguousarray(unblock(data(case, "ifm32.txt", dt), H, W, Cp)[..., :C])
    ax = t["axis_flags"]
    oH, oW = (1 if ax & 4 else H), (1 if ax & 2 else W)
    want = data(case, ofm(case), dt)
    if ax & 1:   # one value per (h, w), 4-byte slots with keepdims (and always for 7)
        n = oH * oW
        if (t["keepdims"] and ax in (1, 3, 5)) or ax == 7:
            want = want[::4 // np.dtype(dt).itemsize]
        want = want[:n]
    else:
        n = oH * oW * C
        want = unblock(want[:oH * oW * Cp], oH, oW, Cp)[..., :C]
    args = (x, nt, OUT, I64(H), I64(W), I64(C), ax)
    if qdq:
        c0, c1 = coeffs(case, 2)
        got = go(f"npu_qdq_reduce_{op}_c64_a{bits}", *args, c0, c1, shift_of(case),
                 n=n, dt=dt)
    else:
        got = go(f"npu_reduce_{op}_c64_a{bits}", *args, n=n, dt=dt)
    return got, want


def run_maxpool(case, t, bits, kind):
    it, idt = INT[t["ifm_dtype"]]
    ot, odt = INT[t.get("ofm_dtype", t["ifm_dtype"])]
    gc = 64 // int(t.get("granX", 1))
    C = t["ofm_sv_depth"] * t["ifm_depth_iteration"]
    if kind == "global":
        Hi = t["ifm_sv_height"] * t["ifm_height_iteration"]
        Wi = t["ifm_sv_width"] * t["ifm_width_iteration"]
        H = W = 1
    else:
        H = t["ofm_sv_height"] * t["ofm_height_iteration"]
        W = t["ofm_sv_width"] * t["ofm_width_iteration"]
        kh, kw, sh, sw = (t["kernel_height"], t["kernel_width"], t["stride_height"],
                          t["stride_width"])
        Hi, Wi = (H - 1) * sh + kh, (W - 1) * sw + kw
    x = unblock(data(case, "ifm32.txt", idt), Hi, Wi, C, gc)
    want = unblock(data(case, ofm(case), odt)[:H * W * C], H, W, C, gc)
    if kind == "generic":
        got = go("npu_generic_maxpool_a8", x, it, OUT, I64(Hi), I64(Wi), I64(C), kh, kw, sh, sw,
                 n=want.size, dt=odt)
        return got, want
    c0, c1 = coeffs(case, 2)
    assert it == ot, "one type"
    if kind == "global":
        got = go(f"npu_qdq_globalmaxpool_a{bits}", x, it, OUT, I64(Hi), I64(Wi), I64(C), c0, c1,
                 shift_of(case), n=want.size, dt=odt)
    else:
        got = go(f"npu_qdq_maxpool_a{bits}", x, it, OUT, I64(Hi), I64(Wi), I64(C), kh, kw, sh, sw,
                 c0, c1, shift_of(case), n=want.size, dt=odt)
    return got, want


def run_concat(case, t, bits):
    flags = t["sign_flags"]
    it, idt = INT[signed(bits, flags & 1)]
    ot, odt = INT[signed(bits, flags & 2)]
    rows = (t["ifm1_physical_sv_X"] * t["ifm1_physical_sv_Y"] * t["ifm1_physical_sv_B"] *
            t["ifm_X_iteration"] * t["ifm_Y_iteration"] * t["ifm_B_iteration"])
    a = data(case, "ifm32.txt", idt).reshape(rows, t["ifm1_physical_sv_C"])
    b = data(case, "wts32.txt", idt).reshape(rows, t["ifm2_physical_sv_C"])
    a = np.ascontiguousarray(a[:, t["in1_start_idx"]:t["in1_start_idx"] + t["ifm1_valid_sv_C"]])
    b = np.ascontiguousarray(b[:, t["in2_start_idx"]:t["in2_start_idx"] + t["ifm2_valid_sv_C"]])
    ca, cb = a.shape[1], b.shape[1]
    want = data(case, ofm(case), odt).reshape(rows, t["ofm_physical_sv_C"])[:, :ca + cb]
    assert it == ot, "one type"
    got = go(f"npu_qdq_concat_a{bits}", a, it, b, OUT, I64(rows), I64(ca), I64(cb),
             *coeffs(case, 2), n=rows * (ca + cb), dt=odt)
    return got, want


def run_concat_multi(case, t, bits):
    if bits:   # _a8 / _a16: one coefficient pair, sign_flags
        flags = t["sign_flags"]
        sn, so = flags & 1, flags & 2
    else:
        bits = 8 if "8" in t["ifm_dtype_mapped"] else 16
        sn, so = t["sign_N"], t["sign_O"]
    it, idt = INT[signed(bits, sn)]
    ot, odt = INT[signed(bits, so)]
    rows = (t["ifm_physical_sv_X"] * t["ifm_physical_sv_Y"] * t["ifm_physical_sv_B"] *
            t["ifm_X_iteration"] * t["ifm_Y_iteration"] * t["ifm_B_iteration"])
    n_in = t["concat_volumes"]
    flat = data(case, "ifm32.txt", idt)
    ins, pos = [], 0
    for k in range(n_in):
        pc, vc = t[f"ifm{k}_physical_sv_C"], t[f"ifm{k}_valid_sv_C"]
        ins.append(np.ascontiguousarray(flat[pos:pos + rows * pc].reshape(rows, pc)[:, :vc]))
        pos += rows * pc
    ch = [x.shape[1] for x in ins]
    total = sum(ch)
    want = data(case, ofm(case), odt).reshape(rows, t["ofm_physical_sv_C"])[:, :total]
    chans = Host((ctypes.c_int64 * n_in)(*ch))
    assert it == ot, "one type"
    if "sign_flags" in t:
        got = go(f"npu_qdq_concat_multi_c_fusion_a{bits}", DevList(ins), it, OUT, I64(rows), n_in,
                 chans, *coeffs(case, 2), n=rows * total, dt=odt)
    else:
        c = coeffs(case, 2 * n_in)   # (c0, c1) per input
        c0 = Host((ctypes.c_float * n_in)(*c[0::2]))
        c1 = Host((ctypes.c_float * n_in)(*c[1::2]))
        got = go("npu_qdq_concat_multi_c_fusion", DevList(ins), it, OUT, I64(rows), n_in, chans,
                 c0, c1, n=rows * total, dt=odt)
    return got, want


def run_gather(case, t):
    it, idt = INT[t["ifm_dtype"]]
    ot, odt = INT[t["ofm_dtype"]]
    Np = t["ifm_physical_sv_N"] * t["ifm_N_iteration"]
    Mp = t["ifm_physical_sv_M"] * t["ifm_M_iteration"]
    Mwp = t["wts_physical_sv_M"] * t["wts_M_iteration"]
    M, N, Mo = t["ifm_valid_full_M"], t["ifm_valid_full_N"], t["wts_valid_full_M"]
    x = np.ascontiguousarray(data(case, "ifm32.txt", idt).reshape(Mp, Np)[:M, :N])
    idx = np.ascontiguousarray(data(case, "wts32.txt", np.int32).reshape(Mwp, Np)[:Mo, :N])
    want = data(case, ofm(case), odt).reshape(Mwp, Np)[:Mo, :N]
    got = go("npu_qdq_gather_element_2din_2dindices_axis0", x, it, idx, OUT, ot, I64(M), I64(N),
             I64(Mo), *coeffs(case, 2), n=Mo * N, dt=odt)
    return got, want


def run_gridsample(case, t, variant):
    nt, dt = INT[t["ifm_dtype"]]
    H, W, C, Ho, Wo = t["in_h"], t["in_w"], t["in_c"], t["out_h"], t["out_w"]
    cin, ci = t["sv_in_c"], t["c_iteration"]
    align = 32 if variant == "a16" else 64
    flat = data(case, "ifm32.txt", dt)
    chunks, pos = [], 0
    for _ in range(ci):
        chunks.append(flat[pos:pos + H * W * cin].reshape(H, W, cin))
        pos += -(-H * W * cin // align) * align
    x = np.ascontiguousarray(np.concatenate(chunks, axis=-1))
    out = data(case, ofm(case), dt)
    if variant == "a16":
        want = out[:Ho * Wo * C].reshape(Ho, Wo, C)
    else:
        sw, wi = t["sv_out_w"], t["w_iteration"]
        want = np.empty((Ho, Wo, C), dt)
        pos = 0
        for c in range(ci):
            for w in range(wi):
                n = Ho * sw * cin
                want[:, w * sw:(w + 1) * sw, c * cin:(c + 1) * cin] = \
                    out[pos:pos + n].reshape(Ho, sw, cin)
                pos += n
    w = words(case)
    i32, fp = w.view(np.int32), w.view(np.float32)  # alternating zero points and scales
    co = GridQdq(*[int(i32[k]) if k % 2 == 0 else float(fp[k]) for k in range(6)])
    if variant == "a8w8":
        gt, gdt = INT[t["wts_dtype"]]
        grid = np.ascontiguousarray(data(case, "wts32.txt", gdt)[:Ho * Wo * 4].reshape(-1, 4)[:, :2])
        gargs = (grid, gt)
    else:
        gargs = (np.ascontiguousarray(data(case, "wts32.txt", np.uint16)[:Ho * Wo * 2]),)
    got = go(f"npu_qdq_gridsample_nearest_{variant}", x, nt, *gargs, OUT, I64(H), I64(W), I64(C),
             I64(Ho), I64(Wo), t["align_corners"], t["padding_mode"], co,
             n=Ho * Wo * C, dt=dt)
    return got, want


def run_resize(case, t):
    nt, dt = INT[t["dtype"]]
    Hi, Wi = t["ifm_full_height"], t["ifm_full_width"]
    Ho, Wo = t["ofm_full_height"], t["ofm_full_width"]
    C = t["depth"] * t["depth_iteration"]
    x = unblock(data(case, "ifm32.txt", dt), Hi, Wi, C)
    want = unblock(data(case, ofm(case), dt)[:Ho * Wo * C], Ho, Wo, C)
    sy, sx = (onnx_nearest_index(o, n, "half_pixel", "round_prefer_floor")
              for o, n in ((Ho, Hi), (Wo, Wi)))
    w = words(case, "wts32.txt")
    if t["ifm_height_iteration"] == 1 and t["ifm_width_iteration"] == 1:
        table = w[2:].view(np.uint16)
        assert (table[:Ho] == sy).all() and \
            (table[t["wts_x_offset"]:t["wts_x_offset"] + Wo] == sx).all(), "index tables"
    c0, c1 = (float(v) for v in w[:2].view(np.float32))
    got = go("npu_qdq_resize_nearest", x, nt, OUT, I64(Hi), I64(Wi), I64(C), I64(Ho), I64(Wo),
             sy, sx, t["requantize"], c0, c1, n=Ho * Wo * C, dt=dt)
    return got, want


# perm code -> axis order, innermost first
PERM_CODE = [(3, 2, 1, 0), (3, 2, 0, 1), (3, 1, 2, 0), (3, 1, 0, 2), (3, 0, 2, 1), (3, 0, 1, 2),
             (2, 3, 1, 0), (2, 3, 0, 1), (2, 1, 3, 0), (2, 1, 0, 3), (2, 0, 3, 1), (2, 0, 1, 3),
             (1, 3, 2, 0), (1, 3, 0, 2), (1, 2, 3, 0), (1, 2, 0, 3), (1, 0, 3, 2), (1, 0, 2, 3),
             (0, 3, 2, 1), (0, 3, 1, 2), (0, 2, 3, 1), (0, 2, 1, 3), (0, 1, 3, 2), (0, 1, 2, 3)]


def run_fused_transpose_unaligned(case, t, name, extra):
    tt, dt = tm.dtype_of(t)
    axes = ("outer", "mid_o", "mid_i", "inner")
    start = [t[f"Di_{a}_start"] for a in axes]
    full = [t[f"Di_{a}_iter"] * t[f"Di_{a}_sv_physical"] for a in axes]
    valid = [t[f"Di_{a}_full_valid"] for a in axes]
    perm = PERM_CODE[t["perm"]][::-1]
    phys = [s + f for s, f in zip(start, full)]
    x = data(case, "ifm32.txt", dt)[:int(np.prod(phys))].reshape(phys)
    x = np.ascontiguousarray(x[tuple(slice(s, s + v) for s, v in zip(start, valid))])
    got = go(name, x, tt, OUT, Host(np.array(valid, np.int64)), Host(np.array(perm, np.int32)),
             *extra, n=tuple(valid[p] for p in perm), dt=dt)
    # output axis k comes from input axis perm[k], with that axis's start offset
    ostart = [start[p] for p in perm]
    ophys = [start[p] + full[p] for p in perm]
    want = data(case, ofm(case), dt)[:int(np.prod(ophys))].reshape(ophys)
    tm.compare(got, want[tuple(slice(s, s + valid[p]) for s, p in zip(ostart, perm))])


# Fused requantization of movement.h's <op>: op -> runner(case, testcase, entry, coefficients)
FUSED = {"reshape_innermost": tm.run_innermost_reshape, "slice_innermost": tm.run_slice_innermost,
         "slice_16b_inner_range": tm.run_slice_16b_inner_range,
         "slice_16b_inner": tm.run_slice_16b_inner, "slice_16b_c6463": tm.run_slice_16b_c6463,
         "transpose_k8n8": tm.run_transpose_k8n8,
         "transpose_unaligned": run_fused_transpose_unaligned}


def runner(d):
    """Dump dir name -> runner(case, testcase)."""
    w = d.removesuffix("_wrapper")
    bits = 16 if ("a16" in w and "a16a8" not in w) or w.endswith("_bf16") else 8
    for op in ("abs", "neg", "clip"):
        if w.startswith(f"qdq_elementwise_{op}_"):
            return lambda c, t: run_unary(c, t, op, bits, {"abs": 3, "neg": 2, "clip": 4}[op])
    for op in ("equal", "greater", "max"):
        if w.startswith(f"qdq_elementwise_{op}_"):
            return lambda c, t: run_binary(c, t, op, bits)
    if "broadcasting3d_where" in w:
        return lambda c, t: run_where(c, t, bits, w.startswith("qdq_"))
    if "broadcasting3d_min" in w:
        return lambda c, t: run_min(c, t, bits)
    if "reduce_" in w:
        op = "max" if "reduce_max" in w else "min"
        return lambda c, t: run_reduce(c, t, op, bits, w.startswith("qdq_"))
    if "globalmaxpool" in w:
        return lambda c, t: run_maxpool(c, t, bits, "global")
    if w == "generic_maxpool_a8":
        return lambda c, t: run_maxpool(c, t, 8, "generic")
    if "maxpool" in w:
        return lambda c, t: run_maxpool(c, t, bits, "qdq")
    if "concat_multi_c_fusion" in w:
        b = 0 if w == "qdq_concat_multi_c_fusion" else bits
        return lambda c, t: run_concat_multi(c, t, b)
    if "concat" in w:
        return lambda c, t: run_concat(c, t, bits)
    if "gather_element" in w:
        return run_gather
    if "gridsample_nearest" in w:
        v = w.rsplit("_", 1)[1]
        return lambda c, t: run_gridsample(c, t, v)
    if "resize_nearest" in w:
        return run_resize
    raise KeyError(d)


DIRS = [f"qdq_elementwise_{op}_a{b}_wrapper" for op in
        ("abs", "neg", "clip", "equal", "greater", "max") for b in (8, 16)] + \
       [f"{p}elementwise_broadcasting3d_where_a{b}_wrapper" for p in ("", "qdq_") for b in (8, 16)] + \
       [f"elementwise_broadcasting3d_where_{t}_wrapper" for t in ("bf16", "fp8")] + \
       [f"qdq_elementwise_broadcasting3d_min_a{b}_wrapper" for b in (8, 16)] + \
       [f"{p}reduce_{op}_c64_a{b}_wrapper" for p in ("", "qdq_") for op in ("max", "min")
        for b in (8, 16)] + \
       [f"qdq_maxpool_a{b}_wrapper" for b in (8, 16)] + ["generic_maxpool_a8_wrapper"] + \
       [f"qdq_globalmaxpool_a{b}_wrapper" for b in (8, 16)] + \
       [f"qdq_concat_a{b}_wrapper" for b in (8, 16)] + \
       [f"qdq_concat_multi_c_fusion{s}_wrapper" for s in ("_a8", "_a16", "")] + \
       [f"qdq_gather_element_2din_2dindices_axis0_{s}_wrapper" for s in
        ("a8a8", "a8a16", "a16a8", "a16a16")] + \
       [f"qdq_gridsample_nearest_{v}_wrapper" for v in ("a8", "a16", "a8w8")] + \
       [f"qdq_resize_nearest_a{b}_wrapper" for b in (8, 16)]

CASES = cases(DIRS)
FUSED_CASES = cases([f"qdq_{op}_requantize_fused_wrapper" for op in FUSED])


@pytest.mark.skipif(not CASES, reason="no sim dumps reachable")
@pytest.mark.parametrize("wrapper,case", CASES)
def test_fixture_qdq(wrapper, case):
    t = tc(case)
    got, want = runner(wrapper)(case, t)
    assert_bytes(got, np.ascontiguousarray(want, got.dtype))


@pytest.mark.skipif(not FUSED_CASES, reason="no sim dumps reachable")
@pytest.mark.parametrize("wrapper,case", FUSED_CASES)
def test_fixture_qdq_fused(wrapper, case):
    entry = wrapper.removesuffix("_wrapper")
    op = entry.removeprefix("qdq_").removesuffix("_requantize_fused")
    FUSED[op](case, tc(case), f"npu_{entry}", coeffs(case, 2))

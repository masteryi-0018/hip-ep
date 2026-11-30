# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""gridsample.h entry points against the numpy reference model, bit for bit."""

import ctypes

import numpy as np
import pytest

import golden_gridsample as gs
from edge import COEFS, edge, lines, mixed, special
from golden_float_cvt import store_float
from npu import (I64, NPU_BF16, NPU_F16, NPU_FP8, NPU_I8, NPU_I16, NPU_U8, NPU_U16, OUT, GridQdq,
                 raw_rc)
from npu import f32 as ff
from testing import F16T as FT
from testing import INT as IT
from testing import assert_same, call_n, rand_ints

RNG = np.random.default_rng(2031)
f32 = np.float32

# (H, W, C, Ho, Wo)
SHAPES = [(5, 7, 2, 6, 9), (9, 13, 4, 7, 11), (3, 257, 2, 8, 8), (128, 256, 2, 4, 8),
          (1, 1, 2, 3, 3), (2, 3, 6, 5, 4)]


def sizes(x, grid):
    """The arguments H, W, C, Ho, Wo."""
    return [I64(v) for v in (*x.shape, *grid.shape[:2])]


def run_bf16(x, grid, t):
    got = call_n("npu_gridsample_bf16", x, FT[t], grid, OUT, *sizes(x, grid),
                 n=grid.size // 2 * x.shape[2], dt=np.uint16)
    assert_same(got, gs.gridsample_bf16(x, grid, t))


def run_fp8(x, grid, t, ifm_scale, ofm_scale):
    got = call_n("npu_gridsample_fp8", x, grid, FT[t], OUT, *sizes(x, grid), float(ifm_scale),
                 float(ofm_scale), n=grid.size // 2 * x.shape[2], dt=np.uint8)
    assert_same(got, gs.gridsample_fp8(x, grid, t, ifm_scale, ofm_scale))


def run_qdq(variant, x, grid, align, q, t):
    """variant: a8, a16_bf16 or a16_f16 (the compute type)."""
    nt, dt = IT[t]
    width, _, ct = variant.partition("_")
    got = call_n(f"npu_qdq_gridsample_{width}", x, nt, grid, OUT, *sizes(x, grid), align,
                 *((FT[ct],) if ct else ()), GridQdq(*q), n=grid.size // 2 * x.shape[2], dt=dt)
    if ct:
        want = gs.qdq_gridsample_a16(x, grid, align, q, ct, t)
    else:
        want = gs.qdq_gridsample_a8(x, grid, align, q, t)
    assert_same(got, want)


def bits(x, t):
    return store_float(np.asarray(x, f32), t)


def coords(n, extent, specials):
    """n coordinates along an axis of `extent` pixels (fp32)."""
    k = n // 3
    a = RNG.uniform(-2.5, extent + 1.5, n)
    a[:k] = RNG.integers(-2, extent + 2, k) + RNG.choice([0.0, 0.5, 0.25, 0.75], k)
    e = np.array([0.0, -0.0, -1.0, -1.0 - 2.0 ** -6, -2.0 ** -9, 0.5, extent - 1.0,
                  extent - 1.0 + 2.0 ** -7, extent, extent + 0.5, extent - 0.5, -0.5,
                  40000.0, -40000.0, 1e9, np.inf, -np.inf] + ([np.nan] if specials else []))
    m = min(len(e), n)
    pos = RNG.choice(n, m, replace=False)
    a[pos] = e[:m]
    return a.astype(f32)


def float_grid(H, W, Ho, Wo, t, specials):
    """[Ho][Wo][2] grid bits of type t; the last rows target the bottom-right corner."""
    n = Ho * Wo
    gx, gy = coords(n, W, specials), coords(n, H, specials)
    r = n // 4
    gx[-r:] = RNG.uniform(W - 2, W + 1, r)
    gy[-r:] = RNG.uniform(H - 2, H + 1, r)
    return bits(np.stack([gx, gy], -1).reshape(Ho, Wo, 2), t)


def float_ifm(shape, t, nan):
    x = RNG.normal(0, 3, shape).astype(f32)
    flat = x.reshape(-1)
    big = 3e38 if t == "bf16" else 60000.0
    e = [0.0, -0.0, 1e-40 if t == "bf16" else 3e-6, -2.0 ** -20, big, -big, 1.0, -1.0]
    pos = RNG.choice(flat.size, min(len(e), flat.size), replace=False)
    flat[pos] = e[:len(pos)]
    if nan:
        flat[RNG.integers(0, flat.size)] = np.nan
        # out-of-image neighbours read pixel 0 with a zero coefficient
        flat[:shape[-1]] = np.inf
    return bits(x, t)


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("si", range(len(SHAPES)))
@pytest.mark.parametrize("specials", [False, True])
def test_gridsample_bf16(t, si, specials):
    H, W, C, Ho, Wo = SHAPES[si]
    x = float_ifm((H, W, C), t, specials)
    grid = float_grid(H, W, Ho, Wo, t, specials)
    run_bf16(x, grid, t)


# (ifm_scale, ofm_scale = 1 / s_out)
FP8_SCALES = [(0.03125, 32.0), (0.1, ff(1 / 0.6)), (0.6, ff(1 / 0.1)), (ff(3.7), 0.01),
              (40.0, 1.0), (ff(1 / 3), 3.0)]


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("si", range(len(SHAPES)))
@pytest.mark.parametrize("ci", range(len(FP8_SCALES)))
def test_gridsample_fp8(t, si, ci):
    H, W, C, Ho, Wo = SHAPES[si]
    s_in, recip = FP8_SCALES[ci]
    x = RNG.integers(0, 256, (H, W, C)).astype(np.uint8)
    nan = ci == 1
    if not nan:
        x[(x & 0x7F) == 0x7F] = 0x80  # NaN in one case only
    else:
        x.reshape(-1)[RNG.integers(0, x.size)] = 0x7F
    e = [0x80, 0x00, 0x7E, 0xFE]  # -0, +0, +-448
    x.reshape(-1)[:min(4, x.size)] = e[:x.size]
    grid = float_grid(H, W, Ho, Wo, t, nan)
    run_fp8(x, grid, t, s_in, recip)


# (grid_zp, grid_scale, ifm_zp, ifm_scale, ofm_zp, ofm_mult)
GRIDQ = [(28526, ff(0.00010520511568756774), 3, ff(0.00014300664770416915), 5,
          ff(1 / 0.0001342372)),
         (128, ff(1 / 127), 128, ff(0.0123), 128, ff(1 / 0.0151)),
         (0, ff(1 / 2000), -7, 0.5, 2, 1.0),
         (32768, ff(1 / 30000), 31633, ff(0.1), 33234, ff(1 / 0.6)),
         (-5, ff(0.6), 0, ff(0.6), -3, ff(1 / 0.1))]


def qdq_grid(q, Ho, Wo):
    grid = RNG.integers(0, 65536, (Ho, Wo, 2)).astype(np.uint16)
    span = max(int(1.3 / q[1]), 2)  # codes near the dequantized range [-1.3, 1.3]
    k = (Ho * 3) // 4
    grid[:k] = np.clip(q[0] + RNG.integers(-span, span, (k, Wo, 2)), 0, 65535)
    grid.reshape(-1)[:4] = [0, 65535, np.clip(q[0], 0, 65535), np.clip(q[0] - 1, 0, 65535)]
    return grid


def int_ifm(t, shape):
    info = np.iinfo(IT[t][1])
    x = rand_ints(RNG, IT[t][1], shape)
    x.reshape(-1)[:2] = [info.min, info.max]
    return x


@pytest.mark.parametrize("variant", ["a8", "a16_bf16", "a16_f16"])
@pytest.mark.parametrize("align", [0, 1])
@pytest.mark.parametrize("si", range(len(SHAPES)))
@pytest.mark.parametrize("qi", range(len(GRIDQ)))
def test_qdq_gridsample(variant, align, si, qi):
    H, W, C, Ho, Wo = SHAPES[si]
    q = GRIDQ[qi]
    for t in (["i8", "u8"] if variant == "a8" else ["i16", "u16"]):
        run_qdq(variant, int_ifm(t, (H, W, C)), qdq_grid(q, Ho, Wo), align, q, t)


# ---- edge values and coefficients -------------------------------------------------------

EDGE = (5, 7, 32)   # one class of values per channel, over the pixels


def special_grid(t):
    """Every pair (gx, gy) of the special codes and the coordinates 2.5, -2.5, 0.5."""
    sp = np.append(special(t), bits([2.5, -2.5, 0.5], t))
    k = np.arange(len(sp))
    return np.stack([np.tile(sp, (len(sp), 1)), sp[(k[:, None] + k) % len(sp)]], -1)


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_gridsample_bf16_edge(t):
    H, W, C = EDGE
    for x in (lines(t, (H * W, C), axis=0).reshape(EDGE), mixed(t, EDGE, 0.2)):
        run_bf16(x, special_grid(t), t)
        run_bf16(x, float_grid(H, W, 12, 16, t, False), t)


@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_gridsample_fp8_edge(t):
    """One class of values per row of 8 channels, which a NaN spreads over; special scales."""
    H, W, C = 5, 7, 128
    rows = np.arange(C).reshape(8, 16).T.reshape(-1)
    x = lines("fp8", (H * W, C), axis=0)[:, rows].reshape(H, W, C)
    grid = float_grid(H, W, 8, 8, t, False)
    run_fp8(x, special_grid(t), t, 0.6, 1.7)
    run_fp8(mixed("fp8", EDGE, 0.2), special_grid(t), t, 0.6, 1.7)
    for c in COEFS:
        run_fp8(x, grid, t, c, 1.0)
        run_fp8(x, grid, t, 1.0, c)


@pytest.mark.parametrize("variant", ["a8", "a16_bf16", "a16_f16"])
@pytest.mark.parametrize("align", [0, 1])
def test_qdq_gridsample_special_coefficients(variant, align):
    """One special scale at a time, then one zero point at an edge value of int32."""
    H, W, C, Ho, Wo = 5, 7, 8, 6, 9
    base = (100, ff(1 / 100), 5, 0.37, -3, 2.0)
    sets = [(k, v) for k in (1, 3, 5) for v in COEFS]
    sets += [(k, v) for k in (0, 2, 4) for v in special("i32").tolist()]
    for i, (k, v) in enumerate(sets):
        t = "iu"[i % 2] + variant[1:].partition("_")[0]
        grid = mixed("u16", (Ho, Wo, 2), 0.3)
        grid[::2] = RNG.integers(0, 200, (Ho // 2, Wo, 2))  # inside the image
        run_qdq(variant, edge(t, (H, W, C)), grid, align, (*base[:k], v, *base[k + 1:]), t)


# ---- grid from an int8 flow, fused with its ReduceL2 ----------------------------------

class GridFlow(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in gs.FLOW_FIELDS]


def call_flow(x, flows, tx, ty, padding, f_up, q, p):
    """The fused entry on one flow, the resize variant on two (a, c)."""
    name = "npu_qdq_Resize_" if len(flows) == 2 else "npu_qdq_"
    shape = [I64(v) for v in (*x.shape[:2], len(ty), len(tx))]
    return call_n(name + "Gridsample_ReduceL2_Fused_a8", x, *flows, tx, ty, OUT, *shape, padding,
                  f_up, GridQdq(*q), GridFlow(**p), n=(len(ty), len(tx), 8), dt=np.int8)


def flow_params(rng, H, W, kind):
    """Random npu_gridsample_flow fields; kind 0: the closed forms of a power-of-two grid
    scale (realistic coordinates), 1: arbitrary values in range."""
    if kind == 0:
        t = int(rng.integers(5, 9))
        ka = int(rng.integers(0, 3))
        ac = int(rng.integers(0, 2))
        p = dict(ka=ka, shift=t + 1, ax=W - ac, ay=H - ac,
                 bx=(1 << t) * (W - 1), by=(1 << t) * (H - 1))
        for ax in "xy":
            r = rng.uniform(0.5, 3.0) / (1 << ka)
            msh = 14 - int(np.ceil(np.log2(r)))
            p["mq_" + ax], p["msh_" + ax] = int(np.floor(r * 2.0 ** msh + 0.5)), msh
    else:
        p = dict(ka=int(rng.integers(0, 8)), shift=int(rng.integers(0, 16)),
                 ax=int(rng.integers(-32768, 32768)), ay=int(rng.integers(-32768, 32768)),
                 bx=int(rng.integers(-2**22, 2**22)), by=int(rng.integers(-2**22, 2**22)))
        for ax in "xy":
            p["mq_" + ax] = int(rng.integers(-32768, 32768))
            p["msh_" + ax] = int(rng.integers(0, 20))
    p.update(norm_mode=int(rng.integers(0, 3)), n_mq=int(rng.integers(1, 1 << 14)),
             n_msh=int(rng.integers(0, 16)), out_shift=int(rng.integers(-1, 8)),
             p_mq=int(rng.integers(1, 1 << 14)), p_msh=int(rng.integers(0, 16)),
             p_am=int(rng.integers(0, 1 << 14)), p_ac=int(rng.integers(0, 1 << 14)),
             p_ash=int(rng.integers(0, 16)))
    if p["norm_mode"] != 1 and rng.random() < 0.5:
        p.update(n_mq=1, n_msh=0)
    if rng.random() < 0.3:  # identity Mul
        p.update(p_mq=1 << min(p["p_msh"], 14), p_msh=min(p["p_msh"], 14))
    return p


# (H, W, Ho, Wo)
FLOW_SHAPES = [(32, 32, 32, 32), (5, 300, 40, 12), (300, 7, 32, 4), (1, 1, 32, 8),
               (144, 144, 48, 16)]
FLOW_Q = [(0, 0.0078125, 0, 0.0078125, 0, 32.0), (0, 0.0078125, 0, 0.0078125, 0, 64.0),
          (0, 0.5, 3, ff(0.013), -5, ff(1 / 0.021)), (0, 1.0, -128, ff(0.37), 127, ff(1 / 0.11)),
          # zero points past int16, and -32768, which its int16 negation keeps
          (0, 1.0, -32768, ff(1 / 1024), 65536 + 7, 1.0), (0, 1.0, -2**31, 1.0, 0, 1.0)]


@pytest.mark.parametrize("pre", [False, True])
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("f_up", [0, 1])
@pytest.mark.parametrize("si", range(len(FLOW_SHAPES)))
@pytest.mark.parametrize("kind", [0, 1])
def test_qdq_gridsample_reducel2_fused(pre, padding, f_up, si, kind):
    H, W, Ho, Wo = FLOW_SHAPES[si]
    rng = np.random.default_rng([si, kind, f_up, padding, pre])
    for q in FLOW_Q:
        p = flow_params(rng, H, W, kind)
        x = rng.integers(-128, 128, (H, W, 4)).astype(np.int8)
        fs = (Ho // 2, Wo // 2, 4) if f_up else (Ho, Wo, 4)
        fa = rng.integers(-128, 128, fs).astype(np.int8)
        fa.reshape(-1, 4)[:4, :2] = [[-128, -128], [127, 127], [-128, 0], [0, 0]]
        fc = rng.integers(-128, 128, fs).astype(np.int8)
        tx = rng.integers(-128, 128, Wo).astype(np.int8)
        ty = rng.integers(-128, 128, Ho).astype(np.int8)
        if kind == 0:  # a skip-zero base grid, as the models use
            tx = np.where(np.arange(Wo) < Wo // 2, np.arange(Wo) - Wo // 2,
                          np.arange(Wo) - Wo // 2 + 1).astype(np.int8)
        if pre:
            got = call_flow(x, (fa, fc), tx, ty, padding, f_up, q, p)
            want = gs.qdq_Resize_Gridsample_ReduceL2_Fused_a8(x, fa, fc, tx, ty, padding, f_up,
                                                              q, p)
        else:
            got = call_flow(x, (fa,), tx, ty, padding, f_up, q, p)
            want = gs.qdq_Gridsample_ReduceL2_Fused_a8(x, fa, tx, ty, padding, f_up, q, p)
        assert_same(got, want)


@pytest.mark.parametrize("padding", [0, 1])
def test_qdq_gridsample_reducel2_fused_special_scales(padding):
    """The bf16 requant (out_shift -1) with one special scale or edge zero point at a time."""
    H, W, Ho, Wo = 9, 11, 32, 16
    rng = np.random.default_rng(padding)
    x, flow = mixed("i8", (H, W, 4), 0.3), mixed("i8", (Ho, Wo, 4), 0.1, 1)
    tx, ty = (rng.integers(-n // 2, n // 2, n).astype(np.int8) for n in (Wo, Ho))
    base = (0, 1.0, 5, 0.37, -3, 2.0)
    p = {**flow_params(rng, H, W, 0), "out_shift": -1}
    for k, v in [(k, v) for k in (3, 5) for v in COEFS] + \
                [(k, v) for k in (2, 4) for v in special("i32").tolist()]:
        q = (*base[:k], v, *base[k + 1:])
        assert_same(call_flow(x, (flow,), tx, ty, padding, 0, q, p),
                    gs.qdq_Gridsample_ReduceL2_Fused_a8(x, flow, tx, ty, padding, 0, q, p))


def call_flow_float(x, flow, tx, ty, f_up, p):
    shape = [I64(v) for v in (*x.shape[:2], len(ty), len(tx))]
    return call_n("npu_qdq_Gridsample_ReduceL2_Fused_float", x, flow, tx, ty, OUT, *shape, f_up,
                  GridFlow(**p), n=(len(ty), len(tx), 8), dt=np.int8)


@pytest.mark.parametrize("f_up", [0, 1])
@pytest.mark.parametrize("si", range(len(FLOW_SHAPES)))
@pytest.mark.parametrize("kind", ["grid", "any", "extreme"])
def test_qdq_gridsample_reducel2_fused_float(f_up, si, kind):
    """The Q15 factors of a centred base grid, arbitrary ones, and the ends of every range (the
    32-bit sum of the offset wraps, both roundings saturate, their int16 sum wraps)."""
    H, W, Ho, Wo = FLOW_SHAPES[si]
    Ho += Ho % 16 if f_up else 0
    rng = np.random.default_rng([si, f_up, len(kind)])
    for _ in range(8):
        p = flow_params(rng, H, W, 1)
        p["out_shift"] = int(rng.integers(0, 32 if kind == "extreme" else 8))
        if kind == "grid":
            k = [(((S - 1) * 65536 // S) + 1) >> 1 for S in (W, H)]
            p.update(ka=int(rng.integers(0, 8)), ax=k[0], ay=k[1], bx=k[0] * W // 2,
                     by=k[1] * H // 2)
        elif kind == "extreme":
            ends = [-2**31, 2**31 - 1, 2**30 + 2**14, -2**30 - 2**14, 0]
            p.update(ka=int(rng.choice([0, 1, 16])), ax=int(rng.choice([-32768, 32767])),
                     ay=int(rng.choice([-32768, 32767])), bx=int(rng.choice(ends)),
                     by=int(rng.choice(ends)))
        x = rng.integers(-128, 128, (H, W, 4)).astype(np.int8)
        fs = (Ho // 2, Wo // 2, 4) if f_up else (Ho, Wo, 4)
        flow = rng.integers(-128, 128, fs).astype(np.int8)
        flow.reshape(-1, 4)[:4, :2] = [[-128, -128], [127, 127], [-128, 0], [0, 0]]
        tx = rng.integers(-128, 128, Wo).astype(np.int8)
        ty = rng.integers(-128, 128, Ho).astype(np.int8)
        assert_same(call_flow_float(x, flow, tx, ty, f_up, p),
                    gs.qdq_Gridsample_ReduceL2_Fused_float(x, flow, tx, ty, f_up, p))


def test_qdq_gridsample_float_identity():
    """A zero flow on the centred base grid copies the image."""
    S, k = 64, (((64 - 1) * 65536 // 64) + 1) >> 1
    p = dict.fromkeys(gs.FLOW_FIELDS, 0)
    p.update(ka=4, ax=k, ay=k, bx=k * S // 2, by=k * S // 2)
    # rint(linspace(-S/2, S/2, S))
    t = np.rint(np.linspace(-S / 2, S / 2, S)).astype(np.int8)
    x = RNG.integers(-128, 128, (S, S, 4)).astype(np.int8)
    got = call_flow_float(x, np.zeros((S, S, 4), np.int8), t, t, 0, p)
    assert_same(got[..., :4], x)
    assert not got[..., 4:].any()


def test_reducel2_norm_exhaustive():
    """Every (fx, fy) int8 pair, every norm mode."""
    Ho, Wo = 256, 256
    v = np.arange(-128, 128, dtype=np.int8)
    fa = np.zeros((Ho, Wo, 4), np.int8)
    fa[..., 0], fa[..., 1] = v[None, :], v[:, None]
    x = np.zeros((1, 1, 4), np.int8)
    tx, ty = np.zeros(Wo, np.int8), np.zeros(Ho, np.int8)
    for mode, n_mq, n_msh in [(0, 1, 0), (1, 11585, 14), (2, 1, 0), (2, 3, 1)]:
        p = dict.fromkeys(gs.FLOW_FIELDS, 0)
        p.update(mq_x=1, mq_y=1, ax=1, ay=1, norm_mode=mode, n_mq=n_mq, n_msh=n_msh,
                 out_shift=0)
        q = FLOW_Q[0]
        got = call_flow(x, (fa,), tx, ty, 1, 0, q, p)
        assert_same(got, gs.qdq_Gridsample_ReduceL2_Fused_a8(x, fa, tx, ty, 1, 0, q, p))
        if mode == 0:  # round(sqrt) of the exact square, clamped to 127
            n = got[..., 4:].copy().view(np.int32)[..., 0]
            ref = np.minimum(np.rint(np.sqrt(v.astype(float)[None, :] ** 2
                                             + v.astype(float)[:, None] ** 2)), 127)
            assert np.array_equal(n, ref)


# ---- argument checks -----------------------------------------------------------------

def test_bad_args():
    z = np.zeros(8192, np.uint8)
    cq = GridQdq(0, 1.0, 0, 1.0, 0, 1.0)
    shp = lambda H, W, C, Ho=1, Wo=1: (I64(H), I64(W), I64(C), I64(Ho), I64(Wo))  # noqa: E731
    bf = lambda t, H=2, W=2, C=2, x=z, Ho=1, Wo=1: raw_rc(  # noqa: E731
        "npu_gridsample_bf16", x, t, z, z, *shp(H, W, C, Ho, Wo))
    assert bf(NPU_BF16) == 0
    # empty output: valid, nothing launched; pointers, types and C still checked
    assert bf(NPU_BF16, Ho=0) == 0
    assert bf(NPU_F16, Wo=0) == 0
    assert bf(NPU_BF16, Ho=0, x=None) == -1
    assert bf(NPU_FP8, Ho=0) == -1
    assert bf(NPU_BF16, Ho=0, C=0) == -1
    assert bf(NPU_BF16, Ho=-1) == -1
    assert bf(NPU_BF16, Wo=-1) == -1
    # odd C, H * W past the int16 index range, bad types, null pointers
    assert bf(NPU_BF16, C=3) == -1
    assert bf(NPU_BF16, H=129, W=256) == -1
    assert bf(NPU_BF16, H=1, W=32768) == -1
    assert bf(NPU_BF16, H=32768, W=1) == -1
    assert bf(NPU_BF16, H=0) == -1
    # an output size past int64
    assert bf(NPU_BF16, Ho=2**32, Wo=2**31) == -1
    assert bf(NPU_BF16, Ho=2**32, Wo=2**32 + 1) == -1
    assert bf(NPU_FP8) == -1
    assert bf(NPU_BF16, x=None) == -1
    fp8 = lambda t, C=2, g=z: raw_rc("npu_gridsample_fp8", z, g, t, z,  # noqa: E731
                                     *shp(2, 2, C), 1.0, 1.0)
    assert fp8(NPU_F16) == 0
    assert fp8(NPU_I16) == -1
    assert fp8(NPU_BF16, C=3) == -1
    assert fp8(NPU_BF16, g=None) == -1
    assert raw_rc("npu_gridsample_fp8", z, z, NPU_BF16, z, *shp(2, 2, 2, 0, 0), 1.0, 1.0) == 0
    assert raw_rc("npu_gridsample_fp8", z, None, NPU_BF16, z, *shp(2, 2, 2, 0, 0), 1.0,
                  1.0) == -1
    a8 = lambda t, align=0, c=cq, o=z: raw_rc("npu_qdq_gridsample_a8", z, t, z, o,  # noqa: E731
                                              *shp(2, 2, 2), align, c)
    assert a8(NPU_U8) == 0
    assert a8(NPU_I16) == -1
    assert a8(NPU_I8, align=2) == -1
    assert a8(NPU_I8, c=None) == -1
    assert a8(NPU_I8, o=None) == -1
    assert raw_rc("npu_qdq_gridsample_a8", z, NPU_I8, z, z, *shp(2, 2, 2, 0, 4), 0, cq) == 0
    assert raw_rc("npu_qdq_gridsample_a8", z, NPU_I8, z, z, *shp(2, 2, 2, 0, 4), 0, None) == -1
    a16 = lambda t, ct, x=z: raw_rc("npu_qdq_gridsample_a16", x, t, z, z,  # noqa: E731
                                    *shp(2, 2, 2), 0, ct, cq)
    assert a16(NPU_I16, NPU_F16) == 0
    assert a16(NPU_U16, NPU_FP8) == -1
    assert a16(NPU_U8, NPU_BF16) == -1
    assert a16(NPU_U16, NPU_BF16, x=None) == -1
    assert raw_rc("npu_qdq_gridsample_a8", z, NPU_I8, z, z, *shp(2, 2, 2, 2**32, 2**31), 0,
                  cq) == -1
    assert raw_rc("npu_qdq_gridsample_a16", z, NPU_U16, z, z, *shp(2, 2, 2, 3, 0), 0, NPU_BF16,
                  cq) == 0
    assert raw_rc("npu_qdq_gridsample_a16", z, NPU_U16, z, z, *shp(2, 2, 2, 3, 0), 0, NPU_FP8,
                  cq) == -1

    good = dict.fromkeys(gs.FLOW_FIELDS, 0)

    def rc(H=32, W=32, Ho=32, Wo=32, pad=1, up=0, ty=z, q=cq, **kw):
        p = dict(good, **kw)
        return raw_rc("npu_qdq_Gridsample_ReduceL2_Fused_a8", z, z, z, ty, z, I64(H), I64(W),
                      I64(Ho), I64(Wo), pad, up, q, GridFlow(**p))
    assert rc() == 0
    # empty output: valid, nothing launched; the rest still checked
    assert rc(Ho=0) == 0
    assert rc(Wo=0) == 0
    assert rc(Ho=0, ty=None) == -1
    assert rc(Ho=0, shift=32) == -1
    for bad in [dict(Ho=24), dict(Ho=36), dict(Wo=6), dict(H=0), dict(W=32768), dict(pad=2),
                dict(Ho=2**33, Wo=2**33), dict(Ho=-8), dict(Wo=-4), dict(Ho=8), dict(Wo=0, Ho=4),
                dict(up=2), dict(mq_x=32768), dict(ax=-32769), dict(ka=-1), dict(shift=32),
                dict(out_shift=-2), dict(norm_mode=3), dict(ty=None), dict(q=None)]:
        assert rc(**bad) == -1, bad
    def rcf(H=32, W=32, Ho=32, Wo=32, up=0, ty=z, p=good, **kw):
        return raw_rc("npu_qdq_Gridsample_ReduceL2_Fused_float", z, z, z, ty, z, I64(H), I64(W),
                      I64(Ho), I64(Wo), up, p and GridFlow(**dict(p, **kw)))
    assert rcf() == rcf(ka=16) == rcf(W=8191, H=32767) == rcf(Ho=0) == rcf(Wo=0) == 0
    assert rcf(Ho=40) == rcf(Ho=48, up=1) == 0
    for bad in [dict(Ho=40, up=1), dict(ka=17), dict(ka=-1), dict(out_shift=-1),
                dict(out_shift=32), dict(W=8192),
                dict(H=32768), dict(H=0), dict(Ho=24), dict(Ho=36), dict(Wo=6), dict(up=2),
                dict(ax=32768), dict(ay=-32769), dict(n_mq=32768), dict(n_msh=32),
                dict(norm_mode=3), dict(ty=None), dict(p=None), dict(Ho=0, ty=None),
                dict(Ho=2**33, Wo=2**33), dict(Ho=-8)]:
        assert rcf(**bad) == -1, bad
    fp = GridFlow(**good)
    pre = lambda c: raw_rc("npu_qdq_Resize_Gridsample_ReduceL2_Fused_a8", z, z, c, z,  # noqa: E731
                           z, z, I64(32), I64(32), I64(32), I64(32), 1, 0, cq, fp)
    assert pre(z) == 0
    assert pre(None) == -1
    assert raw_rc("npu_qdq_Resize_Gridsample_ReduceL2_Fused_a8", z, z, z, z, z, z, I64(32),
                  I64(32), I64(0), I64(32), 1, 0, cq, fp) == 0
    assert raw_rc("npu_qdq_Resize_Gridsample_ReduceL2_Fused_a8", z, z, None, z, z, z, I64(32),
                  I64(32), I64(0), I64(32), 1, 0, cq, fp) == -1

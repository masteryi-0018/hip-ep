# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Integer / QDQ arithmetic entry points against the numpy reference, bit for bit."""

import math

import numpy as np
import pytest

import golden_arith_int as ga
from arith_testing import BC3D as PRE
from arith_testing import BITS, TYPE, check, run_both
from edge import COEFS, edge, mixed, one_special, special
from golden_gelu import qdq_gelu_coeffs
from npu import I64, NPU_I8, NPU_I16, NPU_I32, NPU_U8, NPU_U16, Host, raw_rc
from testing import shp

RNG = np.random.default_rng(2031)
f32 = np.float32


def rnd(t, shape, k=0):
    """Random values with the edge values of the type mixed in; k: the operand."""
    return mixed(t, shape, 0.1, k)


def zp(t):
    info = np.iinfo(TYPE[t][1])
    return int(RNG.integers(info.min, info.max, endpoint=True))


# (s1, s2, s_out): non power-of-two ratios, dyadic ratios with exact ties, a large range.
SCALES = [(0.1, 0.6, 0.3), (0.004, 0.004, 0.004), (0.125, 0.25, 0.5), (0.02, 0.03, 0.7),
          (1.332358e-05, 4.788564e-06, 1.4e-08)]


def add_coeffs(t, si, sub=False):
    s1, s2, so = SCALES[si]
    z1, z2, zo = zp(t), zp(t), zp(t)
    c0 = s1 / so
    c1 = -(s2 / so) if sub else s2 / so
    c2 = zo - z1 * s1 / so + (z2 * s2 / so if sub else -(z2 * s2 / so))
    return (f32(c0), f32(c1), f32(c2)), (z1, z2, zo)


def mul_coeffs(t, si):
    s1, s2, so = SCALES[si]
    z1, z2, zo = zp(t), zp(t), zp(t)
    c0 = s1 * s2 / so
    return (f32(c0), f32(-z2 * c0), f32(-z1 * c0), f32(zo + z1 * z2 * c0)), (z1, z2, zo, c0)


def act_words(act, zo, so, alpha=0.1015625):
    """act0 / act1 of the fused variants (fp32)."""
    with np.errstate(over="ignore"):
        if act == ga.ACT_RELU:
            return f32(zo), f32(3.4028235e38 / so + zo)
        if act == ga.ACT_RELU6:
            return f32(zo), f32(6.0 / so + zo)
        if act == ga.ACT_LRELU:
            return f32(alpha), f32((1 - alpha) * zo)
    return f32(0), f32(0)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("it", [0, 1])
@pytest.mark.parametrize("ot", [0, 1])
@pytest.mark.parametrize("si", range(len(SCALES)))
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
def test_flat(bits, it, ot, si, op):
    it, ot = BITS[bits][it], BITS[bits][ot]
    n = 4099
    a, b = rnd(it, n), rnd(it, n, 1)
    if op == "mul":
        c, _ = mul_coeffs(ot, si)
    else:
        c, _ = add_coeffs(ot, si, op == "sub")
    check(f"elementwise_{'mul' if op == 'mul' else 'add'}_a{bits}", a, it, b, ot, n, *c)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("t", [0, 1])
@pytest.mark.parametrize("si", [0, 2, 3])
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
@pytest.mark.parametrize("act", [ga.ACT_NONE, ga.ACT_RELU, ga.ACT_RELU6, ga.ACT_LRELU])
def test_flat_fused(bits, t, si, op, act):
    t = BITS[bits][t]
    n = 2048
    a, b = rnd(t, n), rnd(t, n, 1)
    so = SCALES[si][2]
    if op == "mul":
        c, (_, _, zo, _) = mul_coeffs(t, si)
    else:
        c, (_, _, zo) = add_coeffs(t, si, op == "sub")
    check(f"elementwise_{op}_fused_a{bits}", a, t, b, t, n, *c, act, *act_words(act, zo, so))


@pytest.mark.parametrize("si", range(len(SCALES)))
def test_xint_add(si):
    n = 3000
    a, b = rnd("i8", n), rnd("i8", n, 1)
    s1, s2, so = SCALES[si]
    check("elementwise_add_a8_xint", a, b, n, s1 / so, s2 / so, 0.0)


@pytest.mark.parametrize("e", [(0, 1), (-1, -3), (2, -4), (-7, -7), (3, 3)])
@pytest.mark.parametrize("act", [ga.ACT_NONE, ga.ACT_RELU, ga.ACT_RELU6])
def test_xint_add_fused(e, act):
    """c0 = 2^e0, c1 = 2^e1; clamp bounds with ties."""
    n = 4096
    a, b = rnd("i8", n), rnd("i8", n, 1)
    c0, c1 = f32(2.0 ** e[0]), f32(2.0 ** e[1])
    a0, a1 = (f32(-20.5), f32(90.5)) if act else (f32(0), f32(0))
    got = check("elementwise_add_fused_a8_xint", a, b, n, c0, c1, act, a0, a1)
    # the integer result equals the float model on these coefficients
    assert (got == ga._add(a, b, "i8", c0, c1, f32(0), act, a0, a1)).all()


def fixed_coeffs(s_mul, s_add, t=7):
    p = int(np.floor(min(np.log2(32767.0 / (s_mul * 2 ** t)), np.log2(32767.0 / s_add))))
    return int(np.rint(s_mul * 2 ** (p + t))), int(np.rint(s_add * 2 ** p)), p, t


N_EDGE = 1024  # elements of a call that sweeps coefficients
ACTIVATIONS = [ga.ACT_NONE, ga.ACT_RELU, ga.ACT_RELU6, ga.ACT_LRELU]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("op", ["add", "mul"])
def test_flat_special_coefficients(bits, op):
    """Edge values with one special coefficient at a time, the types in turn."""
    types = [(a, b) for a in BITS[bits] for b in BITS[bits]]
    c = [0.37, -0.29, 3.5] + [7.25] * (op == "mul")
    for act in ACTIVATIONS:
        act_coeffs = [] if act == ga.ACT_NONE else [-3.5, 4.5]
        for i, co in enumerate(one_special(c + act_coeffs)):
            it, ot = types[(i + act) % 4]
            a, b = edge(it, N_EDGE, 0), edge(it, N_EDGE, 1)
            co, acts = co[:len(c)], co[len(c):] or [0.0, 0.0]
            if act == ga.ACT_NONE:
                check(f"elementwise_{op}_a{bits}", a, it, b, ot, N_EDGE, *co)
                if (op, bits) == ("add", 8):
                    check("elementwise_add_a8_xint", edge("i8", N_EDGE, 0), edge("i8", N_EDGE, 1),
                          N_EDGE, *co)
            name = "sub" if op == "add" and i % 3 == 0 else op
            check(f"elementwise_{name}_fused_a{bits}", a, it, b, ot, N_EDGE, *co, act, *acts)


# Exponents of c0, c1 for the integer xint add, up to the limits of the kernel: |e0 - e1| <= 16,
# min(e0, e1) >= -31, max(e0, e1) - min(e0, e1, 0) <= 23.
XINT_E = [(0, 0), (1, -1), (-31, -31), (23, 23), (23, 7), (7, 23), (-31, -15), (-15, -31),
          (0, -16), (-16, 0), (7, -9), (-9, 7), (-20, -4)]


@pytest.mark.parametrize("e", XINT_E)
@pytest.mark.parametrize("act", [ga.ACT_NONE, ga.ACT_RELU, ga.ACT_RELU6])
def test_xint_add_fused_limits(e, act):
    a, b = edge("i8", N_EDGE, 0), edge("i8", N_EDGE, 1)
    for bounds in one_special([-20.5, 90.5]) if act else [(0.0, 0.0)]:
        check("elementwise_add_fused_a8_xint", a, b, N_EDGE, 2.0 ** e[0], 2.0 ** e[1], act,
              *bounds)


MAC_SHAPES = [((5, 7, 64), (5, 7, 64), (5, 7, 64)), ((5, 7, 64), (1, 1, 64), (5, 7, 64)),
              ((5, 7, 64), (5, 7, 1), (5, 7, 64)), ((5, 7, 64), (1, 1, 1), (5, 7, 64)),
              ((4, 6, 32), (1, 6, 32), (4, 1, 32))]


@pytest.mark.parametrize("shape", range(len(MAC_SHAPES)))
@pytest.mark.parametrize("types", [("i8", "i8", "i8", "i8"), ("u8", "u8", "i8", "u8")])
@pytest.mark.parametrize("scales", [(0.02, 0.03, 0.05, 0.1), (0.1, 0.6, 0.3, 0.7)])
def test_xint_mac(shape, types, scales):
    s1, s2, s3 = MAC_SHAPES[shape]
    t1, t2, t3, to = types
    x1, x2, x3 = rnd(t1, s1), rnd(t2, s2, 1), rnd(t3, s3, 2)
    A, v, p, t = fixed_coeffs(f32(scales[0] * scales[1] / scales[3]),
                              f32(scales[2] / scales[3]))
    check("elementwise_mac_a8", x1, t1, x2, t2, x3, t3, to, s1, s2, s3, A, v, p, t)


@pytest.mark.parametrize("types", [("i8", "i8", "i8", "i8"), ("u8", "u8", "i8", "u8"),
                                   ("i8", "u8", "u8", "i8")])
@pytest.mark.parametrize("shape", [((3, 7, 32),) * 3, ((3, 7, 32), (1, 1, 1), (3, 7, 32)),
                                   ((3, 7, 32), (1, 1, 32), (3, 7, 1))])
def test_xint_mac_fixed_point_limits(types, shape):
    """Extreme multipliers with the shifts 0 .. 31."""
    s1, s2, s3 = shape
    t1, t2, t3, to = types
    x1, x2, x3 = (edge(t, s, k) for k, (t, s) in enumerate(zip(types, shape)))
    if s2 == (1, 1, 1):
        x2 = np.full(s2, -128 if t2 == "i8" else 255, x2.dtype)
    m = special("i32").tolist() + [100000]
    for k in range(2 * len(m)):
        check("elementwise_mac_a8", x1, t1, x2, t2, x3, t3, to, s1, s2, s3, m[k % len(m)],
              m[(k * 7 + 3) % len(m)], (0, 1, 15, 30, 31)[k % 5], (0, 1, 7, 15, 30, 31)[k % 6])


def test_xint_mac_scalar_wraps():
    """A uint8 scalar ifm2 can push w past int16; it then wraps."""
    x1, x3 = rnd("i8", (2, 3, 32)), rnd("i8", (2, 3, 32), 2)
    x2 = np.array([[[250]]], np.uint8)
    A, v, p, t = 30000, 100, 9, 7
    got = check("elementwise_mac_a8", x1, "i8", x2, "u8", x3, "i8", "i8", x1.shape, (1, 1, 1),
                x3.shape, A, v, p, t)
    assert not np.array_equal(got, ga._mac_xint(x1, x2, x3, "i8", A, v, p, t).reshape(-1))


BC_SHAPES = [((4, 6, 96), (4, 6, 96)), ((4, 6, 96), (4, 6, 1)), ((4, 6, 96), (1, 1, 96)),
             ((4, 6, 96), (1, 1, 1)), ((4, 6, 96), (1, 6, 1)), ((3, 5, 40), (3, 1, 40))]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("t", [0, 1])
@pytest.mark.parametrize("shape", range(len(BC_SHAPES)))
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
def test_bc3d(bits, t, shape, op):
    t = BITS[bits][t]
    s1, s2 = BC_SHAPES[shape]
    a, b = rnd(t, s1), rnd(t, s2, 1)
    si = shape % len(SCALES)
    if op == "mul":
        c, _ = mul_coeffs(t, si)
    else:
        c, _ = add_coeffs(t, si, op == "sub")
    check(f"qdq_{PRE}{'mul' if op == 'mul' else 'add'}_a{bits}", a, t, b, s1, s2, *c)


def addsub_fused_words(t, si, sub, act, alpha=0.1015625):
    s1, s2, so = SCALES[si]
    z1, z2, zo = zp(t), zp(t), zp(t)
    c0 = s1 / so
    c1 = -(s2 / so) if sub else s2 / so
    c2 = zo - z1 * s1 / so + (z2 * s2 / so if sub else -(z2 * s2 / so))
    a0, a1 = act_words(act, zo, so, alpha)
    if act == ga.ACT_PRELU:
        return [f32(c0), f32(c1), f32(c2 - zo), f32(zo)] + [0] * 9
    beta = (1 - alpha) * zo
    gelu = qdq_gelu_coeffs(so, zo, 0.7 * so, zp(t)) if act == ga.ACT_GELU else (0,) * 5
    return [f32(c0), f32(c1), f32(c2), a0, a1, f32(c0 * alpha), f32(c1 * alpha),
            f32(c2 * alpha + beta), *gelu]


FUSED_SHAPES = [((3, 5, 64), (3, 5, 1)), ((3, 5, 64), (3, 5, 64)), ((3, 5, 64), (1, 1, 1)),
                ((3, 5, 64), (1, 5, 64)), ((2, 4, 96), (1, 1, 96))]
ACTS = [ga.ACT_NONE, ga.ACT_RELU, ga.ACT_RELU6, ga.ACT_LRELU, ga.ACT_PRELU]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("t", [0, 1])
@pytest.mark.parametrize("shape", range(len(FUSED_SHAPES)))
@pytest.mark.parametrize("op", ["add", "sub"])
@pytest.mark.parametrize("act", ACTS)
def test_bc3d_addsub_fused(bits, t, shape, op, act):
    t = BITS[bits][t]
    s1, s2 = FUSED_SHAPES[shape]
    a, b = rnd(t, s1), rnd(t, s2, 1)
    k = addsub_fused_words(t, (shape + act) % len(SCALES), op == "sub", act)
    slope = RNG.uniform(-0.6, 1.4, s1[2]).astype(f32) if act == ga.ACT_PRELU else None
    check(f"qdq_{PRE}{op}_fused_a{bits}", a, t, b, s1, s2, k, act, slope)


@pytest.mark.parametrize("t", [0, 1])
@pytest.mark.parametrize("shape", range(len(FUSED_SHAPES)))
@pytest.mark.parametrize("op", ["add", "sub"])
def test_bc3d_addsub_gelu(t, shape, op):
    test_bc3d_addsub_fused(8, t, shape, op, ga.ACT_GELU)


@pytest.mark.parametrize("t", ["i8", "u8"])
def test_bc3d_add_gelu_two_steps(t):
    """The fused GeLU is the quantized add followed by the quantized GeLU, and close to
    gelu(a + b)."""
    s = (4, 8, 64)
    a, b, z = rnd(t, s), rnd(t, s, 1), {"i8": 0, "u8": 128}[t]
    k = [f32(0.5), f32(0.5), f32(0), 0, 0, 0, 0, 0, *qdq_gelu_coeffs(0.04, z, 0.04, z)]
    y = check(f"qdq_{PRE}add_fused_a8", a, t, b, s, s, k, ga.ACT_GELU, None)
    q, _ = run_both(f"qdq_{PRE}add_a8", a, t, b, s, s, *k[:3])
    assert (y == ga.qdq_gelu_exp2_a8(q, *k[8:], t)).all()
    x = (q.astype(np.float64) - z) * 0.04
    ref = np.array([v * 0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])
    assert np.max(np.abs((y.astype(np.float64) - z) * 0.04 - ref)) < 0.04


@pytest.mark.parametrize("t", ["i8", "u8", "i16", "u16"])
def test_flat_add_hardsigmoid(t):
    """clip(alpha (a + b) + beta, 0, 1): alpha and beta folded into the coefficients of relu6."""
    alpha, beta, bits = 1 / 6, 0.5, t[1:]
    zo, so = 3, 0.004 if bits == "8" else 1.6e-5
    s1, s2, _ = SCALES[0]
    z1, z2, n = zp(t), zp(t), 4096
    c0, c1 = alpha * s1 / so, alpha * s2 / so
    c2 = zo - z1 * c0 - z2 * c1 + beta / so
    got = check(f"elementwise_add_fused_a{bits}", rnd(t, n), t, rnd(t, n, 1), t, n, c0, c1, c2,
                ga.ACT_RELU6, float(zo), zo + 1 / so)
    hi = min(np.iinfo(TYPE[t][1]).max, round(zo + 1 / so))
    assert got.min() == zo and got.max() == hi


# a C-broadcast ifm2 takes its own operation order
EDGE_SHAPES = [((5, 7, 40), (5, 7, 40)), ((5, 7, 40), (5, 7, 1))]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("s1,s2", EDGE_SHAPES)
@pytest.mark.parametrize("op", ["add", "mul"])
def test_bc3d_special_coefficients(bits, s1, s2, op):
    for i, co in enumerate(one_special([0.37, -0.29, 3.5] + [7.25] * (op == "mul"))):
        t = BITS[bits][i % 2]
        check(f"qdq_{PRE}{op}_a{bits}", edge(t, s1, 0), t, edge(t, s2, 1), s1, s2, *co)


# the coefficient words an activation reads, by position in the coefficient struct
ADDSUB_WORDS = {ga.ACT_NONE: 3, ga.ACT_RELU: 4, ga.ACT_RELU6: 5, ga.ACT_LRELU: 8,
                ga.ACT_PRELU: 4, ga.ACT_GELU: 13}


@pytest.mark.parametrize("bits,act", [(b, a) for b in (8, 16) for a in ADDSUB_WORDS
                                      if b == 8 or a != ga.ACT_GELU])
@pytest.mark.parametrize("s1,s2", EDGE_SHAPES)
def test_bc3d_addsub_fused_special_coefficients(bits, act, s1, s2):
    base = [0.37, -0.29, 3.5, -7.25, 90.5, 0.037, -0.029, 0.35, 3, 5.0, -0.035, 1.7, 895.0]
    at = [0, 1, 2, *range(8, 13)] if act == ga.ACT_GELU else range(ADDSUB_WORDS[act])
    slope = np.resize(np.array(COEFS, f32), s1[2]) if act == ga.ACT_PRELU else None
    for i, k in enumerate(one_special(base, at)):
        t, op = BITS[bits][i % 2], "sub" if i % 5 == 0 else "add"
        check(f"qdq_{PRE}{op}_fused_a{bits}", edge(t, s1, 0), t, edge(t, s2, 1), s1, s2, k, act,
              slope)


def mul_fused_words(t, si, act, a16, alpha=0.1015625):
    s1, s2, so = SCALES[si]
    z1, z2, zo = zp(t), zp(t), zp(t)
    c0 = s1 * s2 / so
    c = [c0, -z2 * c0, -z1 * c0, zo + z1 * z2 * c0]
    if act == ga.ACT_LRELU and not a16:
        c = [c0, alpha * c0, c0 * (1 + alpha) / 2, c0 * (1 - alpha) / 2]
    a0, a1 = act_words(act, zo, so, alpha)
    return [f32(v) for v in c] + [a0, a1, z1, f32(zo), z2], f32(c0)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("t", [0, 1])
@pytest.mark.parametrize("shape", range(len(FUSED_SHAPES)))
@pytest.mark.parametrize("act", ACTS)
def test_bc3d_mul_fused(bits, t, shape, act):
    t = BITS[bits][t]
    s1, s2 = FUSED_SHAPES[shape]
    a, b = rnd(t, s1), rnd(t, s2, 1)
    k, c0 = mul_fused_words(t, (shape + ACTS.index(act)) % len(SCALES), act, bits == 16)
    ns = None
    if act == ga.ACT_PRELU:
        ns = (RNG.uniform(-0.6, 1.4, s1[2]).astype(f32) * c0).astype(f32)
    check(f"qdq_{PRE}mul_fused_a{bits}", a, t, b, s1, s2, k, act, ns)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("s1,s2", EDGE_SHAPES)
def test_bc3d_mul_fused_special_coefficients(bits, act, s1, s2):
    """The zero points (int32 fields) take the ends of int32: the residuals and their product
    stay exact."""
    base = [0.37, -0.29, 0.043, 7.25, 0.5, 90.5, 3, 5.0, -7]
    at = [k for k in range(9) if k not in (4, 5) or act in (ga.ACT_RELU, ga.ACT_RELU6,
                                                            ga.ACT_LRELU)]
    slope = np.resize(np.array(COEFS, f32), s1[2]) if act == ga.ACT_PRELU else None
    for i, k in enumerate([*one_special(base, at), [*base[:6], -2**31, 5.0, 2**31 - 1],
                           [*base[:6], -2**31, 5.0, -2**31]]):
        t = BITS[bits][i % 2]
        check(f"qdq_{PRE}mul_fused_a{bits}", edge(t, s1, 0), t, edge(t, s2, 1), s1, s2, k, act,
              slope)


MAC_VARIANTS = {"a8w8": (8, 8), "a16w8": (16, 8), "a16w16": (16, 16)}  # bits of ifm1, ifm2
# (shape1, shape23)
MACF_SHAPES = [((3, 5, 64), (3, 5, 1)), ((3, 5, 64), (3, 5, 64)), ((3, 5, 64), (1, 1, 1)),
               ((3, 5, 64), (1, 1, 64)), ((3, 5, 64), (3, 1, 64))]


@pytest.mark.parametrize("variant", list(MAC_VARIANTS))
@pytest.mark.parametrize("signs", [(0, 0, 0), (1, 1, 1), (1, 0, 1)])
@pytest.mark.parametrize("ct", ["same", "i32"])
@pytest.mark.parametrize("shape", range(len(MACF_SHAPES)))
@pytest.mark.parametrize("act", [ga.ACT_NONE, ga.ACT_RELU, ga.ACT_RELU6, ga.ACT_LRELU])
def test_bc3d_mac_fused(variant, signs, ct, shape, act):
    abits, wbits = MAC_VARIANTS[variant]
    ta, tw = BITS[abits][signs[0]], BITS[wbits][signs[1]]
    tc = BITS[abits][signs[2]] if ct == "same" else "i32"
    s1, s23 = MACF_SHAPES[shape]
    a, b, c = rnd(ta, s1), rnd(tw, s23, 1), rnd(tc, s23, 2)
    si = (shape + act) % len(SCALES)
    sa, sb, so = SCALES[si]
    sc = 1e-6 * so if tc == "i32" else 0.07
    z1, z2, z3, zo = zp(ta), zp(tw), zp(tc) if tc != "i32" else -12345, zp(ta)
    c0 = sa * sb / so
    c4 = sc / so
    a0, a1 = act_words(act, zo, so)
    k = [f32(c0), f32(-z2 * c0), f32(-z1 * c0), f32(zo - z3 * c4), f32(c4), a0, a1, z1]
    check(f"qdq_{PRE}mac_fused_{variant}", a, ta, b, tw, c, tc, s1, s23, k, act)


@pytest.mark.parametrize("variant", list(MAC_VARIANTS))
@pytest.mark.parametrize("ct", ["same", "i32"])
@pytest.mark.parametrize("s1,s23", EDGE_SHAPES)
@pytest.mark.parametrize("act", ACTIVATIONS)
def test_bc3d_mac_fused_special_coefficients(variant, ct, s1, s23, act):
    abits, wbits = MAC_VARIANTS[variant]
    at = [0, 1, 2, 3, 4, 7] + [5, 6] * (act != ga.ACT_NONE)
    for i, k in enumerate(one_special([0.37, -0.29, 0.043, 7.25, 1e-3, -3.5, 90.5, 3], at)):
        ta, tw = BITS[abits][i % 2], BITS[wbits][i // 2 % 2]
        tc = BITS[abits][i // 4 % 2] if ct == "same" else "i32"
        check(f"qdq_{PRE}mac_fused_{variant}", edge(ta, s1, 0), ta, edge(tw, s23, 1), tw,
              edge(tc, s23, 2), tc, s1, s23, k, act)


def test_mac_fused_addend_rounding_matters():
    """With int32 addends above 2^24 the two addend conversions differ."""
    a = rnd("i16", (2, 2, 64))
    b = rnd("i8", (2, 2, 1), 1)
    c = np.full((2, 2, 1), (1 << 26) + 3, np.int32)
    # c3 cancels the addend, leaving the 3 that the fp32 conversion rounds away
    k = [f32(1e-3), f32(0.01), f32(0), f32(-2.0 ** 26), f32(1), f32(0.1), f32(5), 7]
    assert np.any(ga._mac_fused(a, b, c, "i16", k, ga.ACT_LRELU, True) !=
                  ga._mac_fused(a, b, c, "i16", k, ga.ACT_LRELU, False))


# One device buffer for every pointer of the invalid calls: they must fail before any launch.
P = np.zeros(4096, np.uint8)
S3, BAD, ONE = shp((2, 3, 4)), shp((2, 3, 2)), shp((1, 1, 1))
BIG = shp((2**32, 2**32, 1))  # more elements than int64 holds
K8, K9, K13 = (Host(np.zeros(n, np.uint32)) for n in (8, 9, 13))
FLAT = [f"npu_elementwise_{op}_a{b}" for op in ("add", "mul") for b in (8, 16)]
FLAT_FUSED = [f"npu_elementwise_{op}_fused_a{b}" for op in ("add", "sub", "mul") for b in (8, 16)]
BC3D = [f"npu_qdq_elementwise_broadcasting3d_{op}_a{b}" for op in ("add", "mul") for b in (8, 16)]
BC3D_FUSED = [f"npu_qdq_elementwise_broadcasting3d_{op}_fused_a{b}"
              for op in ("add", "sub", "mul") for b in (8, 16)]
MACF = {"a8w8": (NPU_I8, NPU_I8), "a16w8": (NPU_I16, NPU_I8), "a16w16": (NPU_I16, NPU_I16)}


def _coeffs(name):
    return (1.0,) * (4 if "_mul" in name else 3)


def _bad_args():
    """Each entry of arith_int.h with argument sets it must reject (-1)."""
    out = []
    for name in FLAT:
        t = NPU_I8 if name.endswith("8") else NPU_I16
        out += [(name, P, NPU_I32, P, P, t, I64(4), *_coeffs(name)),
                (name, P, t, None, P, t, I64(4), *_coeffs(name)),
                (name, P, t, P, P, t, I64(-1), *_coeffs(name))]
    for name in FLAT_FUSED:
        t, u = (NPU_I8, NPU_U8) if name.endswith("8") else (NPU_I16, NPU_U16)
        out += [(name, P, t, P, P, u, I64(4), *_coeffs(name), 9, 0.0, 0.0),
                (name, P, t, P, None, t, I64(4), *_coeffs(name), 0, 0.0, 0.0),
                (name, P, t, P, P, NPU_I32, I64(4), *_coeffs(name), 0, 0.0, 0.0)]
    out += [("npu_elementwise_add_a8_xint", P, P, None, I64(4), 1.0, 1.0, 0.0),
            ("npu_elementwise_add_a8_xint", P, P, P, I64(-4), 1.0, 1.0, 0.0),
            ("npu_elementwise_add_fused_a8_xint", P, P, P, I64(4), 0.3, 1.0, 0, 0.0, 0.0),
            ("npu_elementwise_add_fused_a8_xint", P, P, P, I64(4), 1.0, 1.0, 3, 0.0, 0.0),
            ("npu_elementwise_add_fused_a8_xint", P, P, P, I64(4), 1.0, 2.0**-17, 0, 0.0, 0.0),
            ("npu_elementwise_add_fused_a8_xint", P, P, P, I64(4), 2.0**-32, 2.0**-32, 0, 0.0, 0.0),
            ("npu_elementwise_add_fused_a8_xint", P, P, P, I64(4), 2.0**24, 2.0**24, 0, 0.0, 0.0),
            ("npu_elementwise_add_fused_a8_xint", None, P, P, I64(4), 1.0, 1.0, 0, 0.0, 0.0),
            ("npu_elementwise_mac_a8", P, NPU_I8, P, NPU_I16, P, NPU_I8, P, NPU_I8, S3, S3, S3,
             1, 1, 0, 0),
            ("npu_elementwise_mac_a8", P, NPU_I8, P, NPU_I8, P, NPU_I8, P, NPU_I8, S3, S3, S3,
             1, 1, 32, 0),
            ("npu_elementwise_mac_a8", P, NPU_I8, P, NPU_I8, P, NPU_I8, P, NPU_I8, BIG, BIG, ONE,
             1, 1, 0, 0),
            ("npu_elementwise_mac_a8", P, NPU_I8, P, NPU_I8, P, NPU_I8, P, NPU_I8, S3, BAD, S3,
             1, 1, 0, 0)]
    for name in BC3D:
        t = NPU_I8 if name.endswith("8") else NPU_I16
        out += [(name, P, t, P, P, S3, BAD, *_coeffs(name)),
                (name, P, t, P, P, BIG, BIG, *_coeffs(name)),
                (name, P, NPU_U16 if t == NPU_I8 else NPU_U8, P, P, S3, S3, *_coeffs(name)),
                (name, P, t, P, None, S3, S3, *_coeffs(name))]
    for name in BC3D_FUSED:
        t = NPU_I8 if name.endswith("8") else NPU_I16
        k = K9 if "_mul" in name else K13
        out += [(name, P, t, P, P, S3, ONE, k, 9, None),    # prelu needs its array
                (name, P, t, P, P, S3, ONE, k, 0, P),       # which is null otherwise
                (name, P, t, P, P, S3, ONE, k, 4, None),
                (name, P, t, P, P, S3, ONE, k, 6, P),       # gelu has no array
                (name, P, t, P, P, BIG, ONE, k, 0, None),
                (name, P, t, P, P, S3, ONE, None, 0, None),
                (name, P, t, None, P, S3, ONE, k, 0, None),
                (name, P, NPU_U8 if t == NPU_I16 else NPU_U16, P, P, S3, ONE, k, 0, None)]
        if "_mul" in name or t == NPU_I16:                  # gelu: add / sub a8 only
            out.append((name, P, t, P, P, S3, ONE, k, 6, None))
    for v, (ta, tw) in MACF.items():
        name = f"npu_qdq_elementwise_broadcasting3d_mac_fused_{v}"
        out += [(name, P, ta, P, tw, P, NPU_I32, P, S3, BAD, K8, 0),
                (name, P, ta, P, tw, P, NPU_I32, P, S3, ONE, K8, 9),
                (name, P, ta, P, tw, P, NPU_I32, P, BIG, ONE, K8, 0),
                (name, P, ta, P, tw, P, NPU_I32, P, S3, ONE, None, 0),
                (name, P, ta, P, tw, None, NPU_I32, P, S3, ONE, K8, 0),
                (name, P, ta, P, NPU_I32, P, NPU_I32, P, S3, ONE, K8, 0)]
    return out


BAD_ARGS = _bad_args()


def test_bad_args():
    for args in BAD_ARGS:
        assert raw_rc(*args) == -1, args
    # the a16 addends must be at least 16-bit
    assert raw_rc("npu_qdq_elementwise_broadcasting3d_mac_fused_a16w8", P, NPU_I16, P, NPU_I8, P,
                  NPU_I8, P, S3, ONE, K8, 0) == -1
    # empty tensors are a no-op
    assert raw_rc("npu_qdq_elementwise_broadcasting3d_add_a8", P, NPU_I8, P, P, shp((2, 0, 4)),
                  shp((1, 1, 4)), 1.0, 1.0, 0.0) == 0
    assert raw_rc("npu_elementwise_add_fused_a8", P, NPU_I8, P, P, NPU_I8, I64(0), 1.0, 1.0, 0.0,
                  1, 0.0, 0.0) == 0
    assert raw_rc("npu_qdq_elementwise_broadcasting3d_add_fused_a8", P, NPU_I8, P, P,
                  shp((2, 0, 4)), ONE, K13, 6, None) == 0
    # ... but its pointers are still required
    assert raw_rc("npu_elementwise_add_fused_a8", P, NPU_I8, None, P, NPU_I8, I64(0), 1.0, 1.0,
                  0.0, 1, 0.0, 0.0) == -1
    assert raw_rc("npu_qdq_elementwise_broadcasting3d_mul_fused_a16", P, NPU_I16, P, P,
                  shp((2, 0, 4)), ONE, None, 0, None) == -1
    mul = ("npu_elementwise_mul_a16", P, NPU_I16, P)
    assert raw_rc(*mul, P, NPU_U16, I64(-1), 1.0, 0.0, 0.0, 0.0) == -1
    assert raw_rc(*mul, None, NPU_U16, I64(0), 1.0, 0.0, 0.0, 0.0) == -1
    assert raw_rc(*mul, P, NPU_U16, I64(0), 1.0, 0.0, 0.0, 0.0) == 0

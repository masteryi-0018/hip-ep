# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""reduction/reduce.h entry points against golden_reduce.py, byte for byte."""

import numpy as np
import pytest

import edge as ed
import golden_reduce as r
from golden_float_cvt import store_float
from golden_int_round import INT_RANGE
from npu import I64, NPU_BF16, NPU_F32, NPU_I8, NPU_I16, NPU_I32, NPU_U8, OUT
from npu import f32 as f
from reduction_testing import check_bad_args, coef_cases, reduced_inputs, reduced_lines
from testing import F16T, call_n
from testing import INT_ALL as INT
from testing import same_bytes

f32 = np.float32
RNG = np.random.default_rng(15114)
AXES = range(1, 8)
SHAPES = [(3, 4, 64), (2, 5, 200), (4, 3, 7), (1, 1, 129), (5, 2, 128)]
SHAPES64 = [(3, 4, 64), (2, 5, 128), (1, 1, 192), (4, 3, 64)]


def names(bits):
    return ("i8", "u8") if bits == 8 else ("i16", "u16")


def check(entry, x, codes, args, want, dt, x2=None):
    """npu_<entry>(x, [x2,] codes[0], out, codes[1:], sizes, args) against want, as type dt."""
    ops = (x,) if x2 is None else (x, x2)
    got = call_n(f"npu_{entry}", *ops, *codes[:1], OUT, *codes[1:],
                 *(I64(v) for o in ops for v in o.shape), *args, n=want.size, dt=dt)
    same_bytes(got, want.astype(dt))
    return got


# One call of an entry against its model.

def check_sum16(x, t, axis, scale):
    return check("reduce_sum_c64_bf16", x, [F16T[t]], (axis, scale),
                 r.reduce_sum_c64_bf16(x, t, axis, scale), np.uint16)


def check_sum_fp8(x, ht, wt, axis, scale):
    check("reduce_sum_c64_fp8", x, [], (I64(ht), I64(wt), axis, scale),
          r.reduce_sum_c64_fp8(x, ht, wt, axis, scale), np.uint8)


def check_sum_int(bits, x, it, ot, axis, c0, c1, c2):
    entry = f"reduce_sum_c64_a{bits}"
    check(entry, x, [INT[it][0], INT[ot][0]], (axis, c0, c1, I64(c2)),
          getattr(r, entry)(x, axis, ot, c0, c1, c2), INT[ot][1])


def check_sum_a32(x, it, ot, axis, *c):
    check("qdq_reduce_sum_c64_a32", x, [INT[it][0], INT[ot][0]], (axis, *c),
          r.qdq_reduce_sum_c64_a32(x, it, axis, ot, *c), INT[ot][1])


def check_prod_l2(op, x, t, axis):
    entry = f"reduce_{op}_bf16"
    return check(entry, x, [F16T[t]], (axis,), getattr(r, entry)(x, t, axis), np.uint16)


def check_qdq_prod_l2(op, bits, x, it, ot, axis, rt, *q):
    """q: dq_zp, dq_sc, q_zp, q_sc; rt: the compute type (the product is bf16 only)."""
    entry = f"qdq_reduce_{op}_a{bits}"
    code, model = ((F16T[rt],), (rt,)) if op == "l2" else ((), ())
    check(entry, x, [INT[it][0], INT[ot][0]], (axis, *code, *q),
          getattr(r, entry)(x, axis, *model, *q, ot), INT[ot][1])


def check_mrs(bits, a, b, it, ot, axis, c):
    entry = f"qdq_elementwise_broadcasting3d_mul_reducesum_a{bits}"
    check(entry, a, [INT[it][0], INT[ot][0]], (axis, *c), getattr(r, entry)(a, b, axis, c, ot),
          INT[ot][1], x2=b)


def check_mrs16(a, b, t, *args):
    """args: h_tiles, w_tiles, axis, scale."""
    entry = "elementwise_broadcasting3d_mul_reducesum_bf16"
    check(entry, a, [F16T[t]], (I64(args[0]), I64(args[1]), *args[2:]),
          getattr(r, entry)(a, b, t, *args), np.uint16, x2=b)


def check_cumsum(x, it, ot, *args):
    """args: axis, exclusive, reverse, c0, c1."""
    check("qdq_cumsum", x, [INT[it][0], INT[ot][0]], args, r.qdq_cumsum(x, *args, ot), INT[ot][1])


def cases_for(i, coefs, ordinary=1):
    """Every coefficient tuple for the first input of a loop, `ordinary` of them (in turn) for the
    others."""
    return coefs if i == 0 else [coefs[(i + j) % len(coefs)] for j in range(ordinary)]


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_sum16(axis, t):
    scales = (1.0, f(1 / 21), f(0.3))
    for i, x in enumerate(reduced_inputs(t, SHAPES, axis)):
        for scale in scales + (tuple(map(f, ed.COEFS)) if i == 0 else ()):
            check_sum16(x, t, axis, scale)


def test_vaddr_distinguishes():
    """The vector reduce-add differs from both an exact sum and an fp32 adder tree."""
    v = np.zeros(64, f32)
    v[:32] = f32(3 * 2.0 ** -12)
    v[0], v[2] = 2.0 ** 20, -(2.0 ** 20)
    b = store_float(v, "bf16").reshape(1, 1, 64)
    got = check_sum16(b, "bf16", 1, 1.0)
    lanes = v[:32]
    tree = lanes
    while tree.size > 1:
        tree = (tree[0::2] + tree[1::2]).astype(f32)
    assert int(got[0]) == int(store_float(f32(30 * 2.0 ** -10), "bf16"))
    assert int(got[0]) != int(store_float(f32(90 * 2.0 ** -12), "bf16"))
    assert int(got[0]) != int(store_float(tree[0], "bf16"))


@pytest.mark.parametrize("axis", AXES)
def test_sum_fp8(axis):
    scales = (f(0.017857142857142856 / 0.019244817), f(1 / 3), 30.0)
    for i, x in enumerate(reduced_inputs("fp8", SHAPES + [(4, 6, 70)], axis)):
        H, W = x.shape[:2]
        tiles = [(1, 1)]
        if axis == 7:
            tiles += [(h, w) for h in (2, H) for w in (1, 3, W) if H % h == 0 and W % w == 0]
        for scale in scales + (tuple(map(f, ed.COEFS)) if i == 0 else ()):
            for ht, wt in tiles:
                check_sum_fp8(x, ht, wt, axis, scale)


I64_MAX = (1 << 63) - 1


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("bits", [8, 16])
def test_sum_int(axis, bits):
    """The last tuples overflow the int64 affine map, which wraps."""
    cmax = 127 if bits == 8 else 255
    coefs = [(1, 0, 0), (cmax, 13, -123456789), (77, 5, 3 << 33), (100, 20, 2**31 + 12345),
             (3, 1, -(2**40) - 7), (cmax, 0, I64_MAX), (cmax, 0, -I64_MAX - 1), (cmax, 62, I64_MAX),
             (cmax, 62, -I64_MAX - 1), (0, 0, I64_MAX), (1, 0, 1 << 62), (cmax, 1, -(1 << 62)),
             (cmax, 0, 0)]
    for it in names(bits):
        for i, x in enumerate(reduced_inputs(it, SHAPES, axis)):
            for ot in names(bits):
                for c in cases_for(i, coefs, 2):
                    check_sum_int(bits, x, it, ot, axis, *c)


@pytest.mark.parametrize("axis", AXES)
def test_sum_int_wrap(axis):
    """Sums beyond int32 wrap (not for a16 with axis_flags 7)."""
    shape = (64, 64, 128)
    for bits, t in ((8, "u8"), (16, "u16"), (16, "i16")):
        x = np.full(shape, INT_RANGE[t][1], INT[t][1])
        c0 = 127 if bits == 8 else 255
        check_sum_int(bits, x, t, t, axis, c0, 30, -5)


@pytest.mark.parametrize("axis", AXES)
def test_sum_a32(axis):
    ordinary = [(0.0, 1.0, 0), (f(17.25), f(1 / 3), 0), (f(-3.5), f(0.7), 2), (f(1e9), f(3e5), 1),
                (f(0.5), f(0.37), -1), (f(-7.5), f(2.3), -3), (f(0.25), f(0.9), 31)]
    edges = [(*c, sh) for c, sh in zip(coef_cases((17.25, 1 / 3)), (0, 31, -31) * 12)]
    for it in ("i32", "u32"):
        small = RNG.integers(-1000, 1000, SHAPES[0]).astype(INT[it][1])
        for i, x in enumerate([small, *reduced_inputs(it, SHAPES, axis)]):
            for ot in ("i32", "u32"):
                for c in ordinary + edges if i == 0 else cases_for(i, ordinary, 3):
                    check_sum_a32(x, it, ot, axis, *c)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_prod16(axis, t):
    """Factors around +-1, factors whose running product over- and underflows, edge lines."""
    for shape in SHAPES64:
        near = 1 + RNG.standard_normal(shape) * 0.2
        for v in (near * RNG.choice([-1, 1], shape), RNG.standard_normal(shape) * 300):
            check_prod_l2("prod", store_float(v.astype(f32), t), t, axis)
    for x in reduced_inputs(t, SHAPES64, axis):
        check_prod_l2("prod", x, t, axis)


def test_prod16_overflow():
    """Running products that overflow, underflow, and meet 0 * inf."""
    for t, big, inf in (("bf16", 0x7F00, 0x7F80), ("f16", 0x7800, 0x7C00)):
        for fill in ([big, 0], [big, inf], [big, 1], [big], [1], [inf, 0x8000]):
            for axis in (1, 4, 7):
                x = RNG.choice(np.array(fill, np.uint16), (2, 3, 64))
                check_prod_l2("prod", x, t, axis)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_l2_16(axis, t):
    for x in reduced_inputs(t, SHAPES64, axis):
        check_prod_l2("l2", x, t, axis)


# (dq_zp, dq_sc, q_zp, q_sc)
QDQ = [(2.0, f(0.01), 4.0, f(1 / 1.319809797)),
       (-2.0, f(0.0003051515990363106), 17.0, f(1 / 0.0074)), (0.0, 0.5, 0.0, 1.0),
       (128.0, f(0.0371), 100.0, f(1 / 0.29))]


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("op", ["prod", "l2"])
@pytest.mark.parametrize("bits", [8, 16])
def test_qdq_prod_l2(axis, op, bits):
    """The compute type and the output type take turns, the input types share the special
    coefficients (dequantize and quantize do not depend on the axes)."""
    ordinary = QDQ if op == "l2" else QDQ[:2]  # products of large values only saturate
    rts = ("bf16", "f16") if op == "l2" else ("bf16",)
    for it in names(bits):
        k, coefs = 0, coef_cases(QDQ[0], it[0] == "u", 2) if axis in (1, 6) else []
        for i, x in enumerate(reduced_inputs(it, SHAPES64[:3], axis)):
            for q in ordinary + coefs if i == 0 else cases_for(i, ordinary, 2):
                ot, rt = names(bits)[k % 2], rts[k // 2 % len(rts)]
                check_qdq_prod_l2(op, bits, x, it, ot, axis, rt, *q)
                k += 1


MRS_SHAPES = [((3, 4, 64), (3, 4, 64)), ((2, 5, 100), (1, 5, 100)), ((4, 3, 70), (4, 3, 1)),
              ((2, 3, 128), (2, 1, 128)), ((3, 2, 33), (1, 1, 1))]
MRS_C = [(f(0.0004 * 4.8e-6 / 0.0004), f(13 * 4.8e-6), f(-24 * 4.8e-6), 22.0),
         (f(0.3), f(-1.7), f(2.9), f(5.5)), (f(1 / 3), 0.0, 0.0, 0.0),
         (f(0.01), f(-0.13), f(0.07), f(1e4 / 3))]


def mrs_inputs(t, shapes, axis):
    """Pairs of operands: the edge lines of either one against ordinary values of the other, both
    with sparse special values, and the same class in both."""
    s1, s2 = shapes[0]
    a, b = ed.mixed(t, s1, 0, 0), ed.mixed(t, s2, 0, 1)
    yield a, b
    for x in reduced_inputs(t, [s1], axis):
        yield x, b
    for x in reduced_inputs(t, [s2], axis, 1):
        yield a, x
    yield ed.mixed(t, s1, 0.01, 0), ed.mixed(t, s2, 0.01, 1)
    yield reduced_lines(t, s1, axis), reduced_lines(t, s2, axis, 1)
    for i, (s1, s2) in enumerate(shapes[1:]):
        yield ed.mixed(t, s1, 0, 0), ed.mixed(t, s2, 0, 1)
        yield reduced_lines(t, s1, axis, 0, i), ed.mixed(t, s2, 0, 1)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("bits", [8, 16])
def test_mul_reducesum(axis, bits):
    for it in names(bits):
        coefs = coef_cases(MRS_C[1], it[0] == "u", 2) if axis in (1, 6, 7) else []
        for i, (a, b) in enumerate(mrs_inputs(it, MRS_SHAPES, axis)):
            for k, c in enumerate(MRS_C + coefs if i == 0 else
                                  cases_for(i, MRS_C, 2)):
                check_mrs(bits, a, b, it, names(bits)[k % 2], axis, c)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("t", ["bf16", "f16"])
def test_mul_reducesum16(axis, t):
    shapes = MRS_SHAPES + [((6, 4, 90), (6, 1, 90)), ((6, 4, 90), (1, 4, 1))]
    scales = (1.0, f(1 / 7), f(-3e5))
    for i, (a, b) in enumerate(mrs_inputs(t, shapes, axis)):
        H, W = a.shape[:2]
        tiles = [(1, 1)]
        if axis == 7:
            tiles += [(h, w) for h, w in ((H, 1), (1, W), (H, W), (2, 2)) if not (H % h or W % w)]
        for scale in scales + (tuple(map(f, ed.COEFS)) if i == 0 else ()):
            for ht, wt in tiles if i == 0 or scale == 1 else tiles[:1]:
                check_mrs16(a, b, t, ht, wt, axis, scale)


def test_mul_reducesum16_padding():
    """An infinite ifm2 broadcast along C meets the zeros past C (NaN)."""
    a, b = np.full((2, 3, 70), 0x3F80, np.uint16), np.full((2, 3, 1), 0x7F80, np.uint16)
    out = r.elementwise_broadcasting3d_mul_reducesum_bf16(a, b, "bf16", 1, 1, 1, 1.0)
    assert ((out & 0x7FFF) > 0x7F80).all()
    check_mrs16(a, b, "bf16", 1, 1, 1, 1.0)


def test_l2_scalar_sqrt():
    """Lane sums whose correctly rounded root is one f16 code off (0x42E9, 0x4299, 0x4273)."""
    x = np.zeros((1, 3, 64), np.uint16)
    x[0, :, :4] = [[0x3FC6, 0x3CE4, 0x3FBC, 0x3EDA], [0x3F6A, 0x3EC0, 0x3E6E, 0x3DB0],
                   [0x3F64, 0x3E77, 0x3F0B, 0x3C80]]
    got = check_prod_l2("l2", x, "f16", 1)
    assert got.tolist() == [0x42EA, 0x429A, 0x4272]


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("exclusive", [0, 1])
@pytest.mark.parametrize("reverse", [0, 1])
def test_cumsum(axis, bits, exclusive, reverse):
    ordinary = [(0.0, 1.0), (f(3.7), f(0.0625)), (f(-12.25), f(1 / 3)), (f(100.5), f(0.0123))]
    for it in names(bits):
        for i, shape in enumerate(((40, 64), (7, 130), (3, 1))):
            x = ed.lines(it, shape, axis)
            for ot in names(bits):
                part = names(bits).index(it) * 2 + names(bits).index(ot)
                for c in ordinary + (coef_cases(ordinary[1], part, 4) if i == 0 else []):
                    check_cumsum(x, it, ot, axis, exclusive, reverse, *c)


def test_cumsum_wrap():
    x = np.full((70000, 1), 32767, np.int16)
    check_cumsum(x, "i16", "i16", 0, 0, 0, 0.0, f(1 / 65536))


def test_bad_args():
    x8, x16, x32 = (np.zeros((2, 2, 64), d) for d in (np.int8, np.int16, np.int32))
    s, q = (2, 2, 64), (0.0, 1.0, 0.0, 1.0)
    mrs = "npu_qdq_elementwise_broadcasting3d_mul_reducesum_a"
    mrs16 = "npu_elementwise_broadcasting3d_mul_reducesum_bf16"
    valid = {
        "npu_reduce_sum_c64_bf16": (x16, NPU_BF16, x16, *s, 1, 1.0),
        "npu_reduce_sum_c64_fp8": (x8, x8, *s, 1, 1, 7, 1.0),
        "npu_reduce_sum_c64_a8": (x8, NPU_I8, x8, NPU_U8, *s, 1, 1, 0, 0),
        "npu_reduce_sum_c64_a16": (x16, NPU_I16, x16, NPU_I16, *s, 1, 1, 0, 0),
        "npu_qdq_reduce_sum_c64_a32": (x32, NPU_I32, x32, NPU_I32, *s, 1, 0.0, 1.0, 0),
        "npu_reduce_prod_bf16": (x16, NPU_BF16, x16, *s, 1),
        "npu_reduce_l2_bf16": (x16, NPU_BF16, x16, *s, 1),
        "npu_qdq_reduce_prod_a8": (x8, NPU_I8, x8, NPU_I8, *s, 1, *q),
        "npu_qdq_reduce_prod_a16": (x16, NPU_I16, x16, NPU_I16, *s, 1, *q),
        "npu_qdq_reduce_l2_a8": (x8, NPU_I8, x8, NPU_I8, *s, 1, NPU_BF16, *q),
        "npu_qdq_reduce_l2_a16": (x16, NPU_I16, x16, NPU_I16, *s, 1, NPU_BF16, *q),
        mrs16: (x16, x16, NPU_BF16, x16, *s, *s, 1, 1, 7, 1.0),
        mrs + "8": (x8, x8, NPU_I8, x8, NPU_I8, *s, *s, 1, *q),
        mrs + "16": (x16, x16, NPU_I16, x16, NPU_I16, *s, *s, 1, *q),
        "npu_qdq_cumsum": (x8, NPU_I8, x8, NPU_I8, 2, 2, 0, 0, 0, 0.0, 1.0),
    }
    # another width than the entry's; an empty reduced dimension; not whole 64-channel groups
    t8, t16 = [[dict(in_type=t), dict(out_type=t)] for t in (NPU_I16, NPU_I8)]
    lanes = [dict(C=65), dict(C=32), dict(C=0), dict(C=0, axis_flags=6)]
    bc = [dict(H2=3), dict(W2=3), dict(C2=63)]
    rules = {
        "npu_reduce_sum_c64_bf16": [dict(in_type=NPU_I8), dict(axis_flags=0), dict(axis_flags=8),
                                    dict(C=0), dict(W=0, axis_flags=2), dict(H=0, axis_flags=4),
                                    dict(H=2**32, W=2**32)],  # the product wraps to 0
        "npu_reduce_sum_c64_fp8": [dict(h_tiles=3), dict(w_tiles=3), dict(h_tiles=0),
                                   dict(W=0, axis_flags=2)],
        "npu_reduce_sum_c64_a8": t8 + [dict(c0=128), dict(c0=-1), dict(c1=63), dict(c1=-1)],
        "npu_reduce_sum_c64_a16": t16 + [dict(c0=256), dict(c0=-1), dict(c1=63), dict(c1=-1)],
        "npu_qdq_reduce_sum_c64_a32": t8 + [dict(shift_res=32), dict(shift_res=-32)],
        "npu_reduce_prod_bf16": lanes, "npu_reduce_l2_bf16": lanes + [dict(in_type=NPU_U8)],
        "npu_qdq_reduce_prod_a8": lanes + t8, "npu_qdq_reduce_prod_a16": lanes + t16,
        "npu_qdq_reduce_l2_a8": lanes + t8 + [dict(compute_type=NPU_F32)],
        "npu_qdq_reduce_l2_a16": lanes + t16 + [dict(compute_type=NPU_F32)],
        mrs16: bc + [dict(h_tiles=0), dict(w_tiles=3), dict(axis_flags=8)],
        mrs + "8": bc + t8, mrs + "16": bc + t16,
        "npu_qdq_cumsum": [dict(out_type=NPU_I16), dict(axis=2), dict(H=0),
                           dict(H=2**32, W=2**32)],
    }
    empty = {"npu_reduce_sum_c64_bf16": [dict(H=0)],
             "npu_reduce_sum_c64_a8": [dict(C=0, axis_flags=6)],
             "npu_qdq_reduce_l2_a8": [dict(W=0)], "npu_qdq_cumsum": [dict(W=0)]}
    check_bad_args("reduce.h", valid, rules, empty, ("c2",))

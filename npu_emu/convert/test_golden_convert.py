# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""convert.h entry points against the numpy reference model, bit for bit: ordinary values, then
the edge values of the types with the edge coefficients.
A signaling NaN cannot be passed as a scalar argument (the float -> double -> float round trip
quiets it), so scalar NaNs are quiet."""

import ctypes
from itertools import product

import numpy as np
import pytest

import golden_block_fp as gb
import golden_mmac as gmm
import golden_convert as g
import golden_float_cvt as gf
import golden_mxfp4 as gmx
from edge import COEFS, block_lines, blocks, edge, lines, mixed
from golden_int_round import INT_RANGE, Rnd
from npu import (I64, OUT, NPU_BF16, NPU_F16, NPU_F32, NPU_FP8, NPU_I8, NPU_I16, NPU_I32,
                 NPU_I64, NPU_U8, NPU_U32, NPU_U64, Host, f32, raw_rc)
from testing import ALL8, ALL16, INT_ALL, call_n, int_codes, same

RNG = np.random.default_rng(2026)
TYPE = {**INT_ALL, "f32": (NPU_F32, np.float32), "f16": (NPU_F16, np.uint16),
        "bf16": (NPU_BF16, np.uint16)}
SMALL = ["i8", "u8", "i16", "u16"]
INT32 = SMALL + ["i32", "u32"]
FLOAT = ["f32", "f16", "bf16"]
PAIRS = list(product(COEFS, COEFS))


class A64Coeff(ctypes.Structure):
    _fields_ = [("mult_f", ctypes.c_float), ("bias_f", ctypes.c_float),
                ("mult_f_x2p32", ctypes.c_float), ("mult_f_x2p64", ctypes.c_float),
                ("M", ctypes.c_int32), ("s", ctypes.c_int32), ("B", ctypes.c_int64)]


def run_both(name, x, *co, it=None, ot=None):
    """(output of the entry npu_<name>, output of its model as the same type) on x (bfp16 / mx6:
    the bytes of the blocks) with the coefficients co; it / ot: the type arguments the entry
    takes."""
    n = len(x)
    if name.startswith("cast_bfp16"):
        n = n // 9 * 8
    elif name == "cast_mx6tobf":
        n = n // 12 * 16
    elif name == "convert_mxfp4_fp32":
        n = n // 17 * 32
    co = [f32(c) if isinstance(c, float) else c for c in co]
    want = getattr(g, name)(x, *(t for t in (it, ot) if t), *co)
    args = [x, *(TYPE[t][0] for t in (it,) if t), OUT, *(TYPE[t][0] for t in (ot,) if t), I64(n),
            *(A64Coeff(**c) if isinstance(c, dict) else c for c in co)]
    out = ot or {"cast_bfp16toa8": "u8", "cast_bfp16toa16": "u16"}.get(name)
    want = want.astype(TYPE[out][1]) if out else want
    return call_n(f"npu_{name}", *args, n=want.size, dt=want.dtype), want


def check(name, x, *co, **types):
    """run_both, compared bit for bit; returns the output."""
    got, want = run_both(name, x, *co, **types)
    same(got, want, f"{name} {types} {co}", x=x if len(x) == want.size else None)
    return got


# ---- inputs ----

def f32_values(n=1 << 16):
    """Random fp32 values and 16-bit rounding ties, then the edge values."""
    r = (RNG.standard_normal(n) * np.exp2(RNG.integers(-30, 30, n))).astype(np.float32)
    bits = RNG.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32)
    ties = ((bits & 0xFFFF0000) | 0x8000).view(np.float32)            # bf16 ties
    ties16 = ((bits & 0xFFFFE000) | 0x1000).view(np.float32)          # f16 ties
    return np.concatenate([r, ties, ties16, edge("f32", 1 << 14)])


def f32_all_nan_patterns():
    """NaN patterns of both signs: every top 16 bits, several low payloads."""
    top = np.arange(0x7F80, 0x8000, dtype=np.uint32)
    top = np.concatenate([top, top | 0x8000])
    out = [(top << 16) | low for low in (0, 1, 0x8000, 0xFFFF, 0x2000, 0x1FFF, 0x7FFF)]
    b = np.concatenate(out)
    return b[(b & 0x7FFFFF) != 0].view(np.float32)


def ints(t, n=1 << 14):
    """Every value of an 8 / 16-bit type, a sample of a wider one."""
    return int_codes(t) if t in SMALL else edge(t, n)


def pad(a, k):
    return np.concatenate([a, a[: (-len(a)) % k]]) if len(a) % k else a


def finite16(t):
    return ALL16[np.isfinite(gf.load_float(ALL16, t))]


def half_blocks(t, per):
    """16-bit codes in groups of 64: one class of values per group, all codes with the edge values
    first, ordinary values with some and with many edge values among them."""
    return np.concatenate([lines(t, (64, 64)).reshape(-1), edge(t, 1 << 14),
                           mixed(t, per * 512, 0.02), mixed(t, per * 512, 0.3, 1)])


def fp8_rows(n=2048):
    """Every fp8 code, with and without the NaN codes, then random ones with NaN codes scattered
    (one NaN per 8-row spreads over the row)."""
    c = RNG.integers(0, 256, n).astype(np.uint8)
    c = np.where(RNG.random(n) < 0.03, RNG.choice(np.array([0x7F, 0xFF], np.uint8), n), c)
    return np.concatenate([ALL8, ALL8[(ALL8 & 0x7F) != 0x7F], c])


def bfp16_blocks(lo, hi, nblk=8192):
    """Random bfp16 blocks with exponents in [lo, hi)."""
    b = RNG.integers(0, 256, (nblk, 9), dtype=np.uint16).astype(np.uint8)
    b[:, 0] = RNG.integers(lo, hi, nblk)
    return b.reshape(-1)


def bfp16_edge_blocks():
    """64-value groups whose block exponents differ widely (spans 17, 18, 24, 25, 26, > 100),
    groups of tiny exponents, one class of values per group, edge blocks."""
    spans = [0, 16, 17, 18, 20, 24, 25, 26, 40, 120, 253]
    groups = []
    for top in (140, 200, 254):
        for s in spans:
            e = np.full(8, top, np.int64)
            e[1::2] = max(top - s, 0)
            groups.append(e)
    for e0 in (0, 1, 3, 8, 9, 10):
        groups.append(np.full(8, e0) + np.arange(8) % 2)
    groups.append(np.arange(128) * 2)
    groups.append(np.array([150, 120, 133, 150, 120, 133, 140, 141]))
    e = np.concatenate(groups).astype(np.uint8)
    m = RNG.integers(-128, 128, (len(e), 8)).astype(np.int8)
    m[: 8 * 3 * len(spans), :] = np.array([127, -128, 1, -1, 64, -65, 3, -3], np.int8)
    return np.concatenate([np.concatenate([e[:, None], m.view(np.uint8)], axis=1).reshape(-1),
                           block_lines("bfp16", (32, 64)), blocks("bfp16", 512)])


# ---- float <-> float ----

@pytest.mark.parametrize("ot", ["f16", "bf16"])
def test_convert_fp32_fp16(ot):
    check("convert_fp32_fp16", np.concatenate([f32_values(), f32_all_nan_patterns()]), ot=ot)


@pytest.mark.parametrize("it", ["f16", "bf16"])
def test_convert_fp16_fp32(it):
    check("convert_fp16_fp32", ALL16, it=it)


@pytest.mark.parametrize("it,ot", [("f16", "bf16"), ("bf16", "f16")])
def test_convert_fp16_bf16(it, ot):
    check("convert_fp16_bf16", ALL16, it=it, ot=ot)


def test_convert_float_rules():
    """A 16-bit source gives the NaN 0x7f800001 (narrowed: mantissa 1) with its sign; an fp32
    source keeps the top payload bits, and an fp32 subnormal reads as zero."""
    h = np.array([0x7FC5, 0xFF81, 0x7F80], np.uint16)
    assert g.convert_fp16_fp32(h, "bf16").view(np.uint32).tolist() == [0x7F800001, 0xFF800001,
                                                                         0x7F800000]
    assert g.convert_fp16_bf16(h, "bf16", "f16").tolist() == [0x7C01, 0xFC01, 0x7C00]
    assert g.convert_fp16_bf16(np.array([0x7E11, 0xFC01], np.uint16), "f16",
                               "bf16").tolist() == [0x7F81, 0xFF81]
    x = np.array([0x7FF92C0B, 0x7F800001, 0x007FFFFF, 0x807FFFFF], np.uint32).view(np.float32)
    assert g.convert_fp32_fp16(x, "f16").tolist() == [0x7FC9, 0x7C01, 0, 0x8000]
    assert g.convert_fp32_fp16(x, "bf16").tolist() == [0x7FF9, 0x7F81, 0, 0x8000]
    c = np.array([0x38, 0x7F, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x80], np.uint8)
    assert g.convert_fp8_fp32(c, 1.0).view(np.uint32).tolist() == [0x7F800001] * 8 + [0]
    assert g.convert_fp8_fp16(c, "bf16", -1.0).tolist() == [0xFF81] * 8 + [0x8000]


SCALES = COEFS + [0.125, 0.25, 0.5, 1.5, 3.0, 4.0, 300.0, 1e-3, 1 / 3, 2.0**-100, 2.0**100]


@pytest.mark.parametrize("scale", SCALES)
def test_fp8(scale):
    """Every fp8 conversion with one scale (convert_fp32_fp8: its reciprocal)."""
    check("convert_fp32_fp8", np.concatenate([f32_values(1 << 14), f32_all_nan_patterns()[::31]]),
          scale)
    check("convert_fp8_fp32", fp8_rows(), scale)
    check("requantize_fp8", fp8_rows(), scale)
    for t in ("f16", "bf16"):
        check("convert_fp16_fp8", ALL16, scale, it=t)
        check("convert_fp8_fp16", fp8_rows(), scale, ot=t)


# ---- block floating point ----

@pytest.mark.parametrize("it", ["bf16", "f16"])
def test_convert_bfp16(it):
    x = finite16(it)
    for x in (pad(x, 64), pad(RNG.permutation(x), 64), half_blocks(it, 8)):
        check("convert_bf16_to_bfp16", x, it=it)
        if it == "bf16":
            check("cast_bf2bfp16", x)


def test_bfp16_group_decode_values():
    blk = np.zeros((24, 9), np.uint8)
    blk[:8, 0] = [150, 132, 124, 133, 0, 0, 0, 0]
    blk[8:16, 0] = [0, 1, 0, 0, 0, 0, 0, 0]
    blk[16:, 0] = [150, 120, 0, 0, 0, 0, 0, 255]
    blk[:, 1:] = np.array([1, 3, 127, -5, 2, -128, 0, 0], np.int8).view(np.uint8)
    v = gmm.decode_bfp16_group(blk).reshape(3, 8, 8)
    assert v[0, 0, 0] == 2.0 ** 17
    assert v[0, 1, 1] == 2.0 and v[0, 1, 2] == 64.0  # window 2^-1: 1.5 -> 2, 63.5 -> 64
    assert not v[0, 2].any() and v[0, 3, 3] == -5.0  # span 26: 0; span 17: exact
    assert v[1, 0, 5] == -(2.0 ** -126) and v[1, 1, 2] == np.float32(127 * 2.0 ** -132)
    small = v[1].reshape(-1)[[2, 3, 8, 11]]  # 127, -5 * 2^-133 and 1, -5 * 2^-132
    assert (small.view(np.uint32) == 0).all()  # below 2^-126: +0
    assert (v[2].view(np.uint32) == 0x7F800001).all()
    assert (gmm.decode_bfp16_bf16(blk)[128:] == 0x7F81).all()


def test_cast_bfp16tobf():
    check("cast_bfp16tobf", bfp16_blocks(1, 255))
    blk = bfp16_edge_blocks()
    got = check("cast_bfp16tobf", blk)
    assert (got == 0x7F81).sum() >= 64 * 9 and (got != gf.f32_to_bf16(gb.decode_bfp16(blk))).any()


def test_cast_bftomx6():
    check("cast_bftomx6", pad(RNG.permutation(finite16("bf16")), 16)[: 16 * 2048])
    check("cast_bftomx6", half_blocks("bf16", 16))


def test_cast_mx6tobf():
    """Ordinary exponents, then every block exponent 0..255 (underflow / overflow of the decode)
    with any field bits."""
    blk = RNG.integers(0, 256, (2048, 12), dtype=np.uint16).astype(np.uint8)
    blk[:, 0] = RNG.integers(20, 235, 2048)
    check("cast_mx6tobf", blk.reshape(-1))
    blk = RNG.integers(0, 256, (4096, 12), dtype=np.uint16).astype(np.uint8)
    blk[:, 0] = np.arange(4096) % 256
    blk[::5, 4:] = 0xFF
    blk[1::5, 4:] = 0
    check("cast_mx6tobf", blk.reshape(-1))
    blk[:, 0] = RNG.integers(0, 40, 4096)  # blocks far below the largest exponent of their group
    blk[::4, 0] = 180 + np.arange(1024) % 75
    check("cast_mx6tobf", blk.reshape(-1))
    # the 4 blocks of a group hold one class of values
    check("cast_mx6tobf", block_lines("mx6", (64, 64), rnd=Rnd.kHalfAway))
    check("cast_mx6tobf", blocks("mx6", 1024))


def test_cast_mx6tobf_rules():
    """An exponent-255 block makes the 64 values of its group NaN and no others; a value below
    2^-126 is +0; the blocks of a group are aligned to its largest exponent."""
    one = gb.encode_mx6(np.ones(16, np.float32), Rnd.kHalfAway)  # 8 * 2^(127 - 130)
    blk = np.tile(one, 32).reshape(32, 12)
    blk[2, 0], blk[21, 0], blk[9, 0], blk[10, 0] = 255, 255, 0, 1
    want = np.full((32, 16), 0x3F80, np.uint16)
    want[[0, 1, 2, 3, 20, 21, 22, 23]] = 0x7F81
    want[9], want[10] = 0, 0x0080
    # group 6: E = 250, a grid of 2^-27: 8 * 2^(e - 130) at e = 100 is 2^-27, at e = 99 a tie
    # that goes to 0, below it nothing remains
    blk[24:28, 0] = 250, 100, 99, 98
    want[24:28] = np.array([0x7D00, 0x3200, 0, 0])[:, None]
    assert np.array_equal(check("cast_mx6tobf", blk.reshape(-1)), want.reshape(-1))


def test_convert_fp32_mxfp4():
    """Wide and narrow blocks, exact ties of the E2M1 grid at every exponent, specials."""
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 7, 1, 1.5, 6, 0.125], np.float32)
    t = ties[RNG.integers(0, len(ties), (2048, 32))] * RNG.choice([-1, 1], (2048, 32))
    t = (t * np.exp2(RNG.integers(-128, 126, 2048).astype(np.float64))[:, None]).astype(np.float32)
    near = np.nextafter(t, np.where(RNG.random(t.shape) < 0.5, -np.inf, np.inf).astype(np.float32))
    n = RNG.standard_normal((1024, 32)) * np.exp2(RNG.integers(-6, 7, (1024, 32)))
    n = n.astype(np.float32)
    top = RNG.integers(0x7D000000, 0x7F800000, (512, 32)).astype(np.uint32).view(np.float32)
    x = np.concatenate([t, near, n, top, pad(f32_values(1 << 12), 32).reshape(-1, 32)])
    check("convert_fp32_mxfp4", pad(x, 2).reshape(-1))
    check("convert_fp32_mxfp4", lines("f32", (32, 32)).reshape(-1))
    for rate in (0.05, 0.5):
        check("convert_fp32_mxfp4", mixed("f32", 1 << 14, rate))
    check("convert_fp32_mxfp4", edge("f32", 1 << 14))


def test_convert_fp32_mxfp4_rules():
    """The scale is chosen after the rounding to one fraction bit; signs of zeros are kept; inf
    saturates with scale 252, a NaN makes the scale 255 and divides the block by 2^126."""
    def enc(*v):
        x = np.zeros(32, np.float32)
        x[:len(v)] = v
        c, s = gmx.unpack_mxfp4(g.convert_fp32_mxfp4(x))
        return int(s[0]), c[0, :len(v)].tolist()
    assert enc(6.0, 5.0, 2.5, -0.25, 0.75, -0.0) == (127, [7, 6, 4, 8, 2, 8])
    assert enc(7.0, 1.0) == (128, [6, 1])
    assert enc(0.0, -0.0, -1e-40) == (0, [0, 8, 8])
    assert enc(np.inf, -(2.0**126), 1.0) == (252, [7, 12, 0])
    assert enc(np.nan, 1.75 * 2.0**127) == (255, [7, 6])
    assert enc(np.inf, 1.75 * 2.0**127) == (252, [7, 7])


def test_convert_mxfp4_fp32():
    """Every scale byte with every nibble in either half of a byte."""
    blk = RNG.integers(0, 256, (1024, 17), dtype=np.uint16).astype(np.uint8)
    blk[:, 0] = np.arange(1024) % 256
    blk[:256, 1:] = np.arange(16, dtype=np.uint8) * 16 + np.arange(16, dtype=np.uint8)[::-1]
    v = check("convert_mxfp4_fp32", blk.reshape(-1)).view(np.uint32).reshape(-1, 32)
    assert (v[255] == 0x7F800001).all() and (v[254] == 0x7F800000).any()
    assert v[0].max() == 0x81400000
    check("convert_mxfp4_fp32", blocks("mxfp4", 256))


@pytest.mark.parametrize("fmt", [0, 1, 2])
def test_convert_pixel_fp16(fmt):
    """Every code of every field, then random pixels."""
    i = np.arange(2048, dtype=np.uint32)
    x = np.concatenate([i | (2047 - i) << 11 | (i * 5 & 1023) << 22, i | i << 10 | i << 20,
                        i << 9 | i << 18, i << 21,
                        RNG.integers(0, 2**32, 1 << 14, dtype=np.uint64).astype(np.uint32)])
    v = check("convert_pixel_fp16", x.astype(np.uint32), fmt).reshape(-1, 4).view(np.float16)
    if fmt:
        assert (v[:, 3] == 1).all()
    assert v[:, 0][np.isfinite(v[:, 0])].max() == [1.0, 65024.0, 65408.0][fmt]


# ---- quantize / dequantize ----

@pytest.mark.parametrize("it", FLOAT)
@pytest.mark.parametrize("ot", SMALL)
def test_quant(it, ot):
    x = f32_values() if it == "f32" else ALL16
    for zp, scale in [(0.0, 1.0), (128.0, 127.5), (-64.0, 64.0), (32768.0, 32767.5), (3.0, 0.37)]:
        check("quant", x, zp, scale, it=it, ot=ot)
    # the ends of the integer range and the ties next to them
    ends = [v + d for v in INT_RANGE[ot] for d in (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)]
    check("quant", gf.store_float(np.array(ends, np.float32), it), 0.0, 1.0, it=it, ot=ot)
    x = edge(it, 2048)
    for zp, scale in PAIRS[SMALL.index(ot)::2]:
        check("quant", x, zp, scale, it=it, ot=ot)


@pytest.mark.parametrize("ot", ["u8", "u16"])
def test_cast_bfp16toaq(ot):
    name = f"cast_bfp16toa{ot[1:]}"
    for mul, zp in [(1.0, 0.0), (127.5, 128.0), (0.37, 3.0)]:
        check(name, bfp16_blocks(118, 140), mul, zp)
    blk = bfp16_edge_blocks()
    nan = gmm.decode_bfp16_bf16(blk) == 0x7F81
    for mul, zp in PAIRS + [(2.0**120, 128.0), (2.0**125, 32768.0)]:
        got = check(name, blk, mul, zp)
        assert (got[nan] == 0).all()  # a NaN group quantizes to 0


@pytest.mark.parametrize("it", SMALL)
@pytest.mark.parametrize("ot", FLOAT)
def test_dequant(it, ot):
    for zp, scale in [(0.0, 1.0), (128.0, 0.0078125), (3.0, 0.37), (-32768.0, 3.0517578e-05),
                      (11.0, 1.7)]:
        check("dequant", ints(it), zp, scale, it=it, ot=ot)
    x = edge(it, 512)
    for zp, scale in PAIRS[FLOAT.index(ot)::3]:
        check("dequant", x, zp, scale, it=it, ot=ot)


ZP_EDGE = COEFS + [2.0**31, -2.0**31, 2.0**31 - 128, 2.0**32, -2.0**32, 3.7, -3.7, 65535.5, 1e30]


@pytest.mark.parametrize("it", ["u8", "u16"])
def test_cast_aqtobfp16(it):
    name = f"cast_a{it[1:]}tobfp16"
    for scale, zp in [(1.0, 0.0), (0.0078125, 128.0), (0.37, 3.7)]:
        check(name, pad(RNG.permutation(ints(it)), 64), scale, zp)
    x = edge(it, 512)
    for scale, zp in product(COEFS, ZP_EDGE):
        check(name, x, scale, zp)


def test_cast_bfp16toqdqf32():
    for co in [(1.0, 0.0, 1.0), (127.5, 32768.0, 0.0078125), (0.37, 3.0, 2.7)]:
        check("cast_bfp16toqdqf32", bfp16_blocks(118, 145), *co)
    blk = bfp16_edge_blocks()
    for co in ([(m, z, 1.0) for m in (1.0, np.inf, np.nan, 0.0, 3.4e38) for z in ZP_EDGE] +
               [(1.0, z, s) for z in (0.0, 3.0) for s in COEFS] +
               [(2.0**125, 32768.0, 2.0**-125)]):
        check("cast_bfp16toqdqf32", blk, *co)


@pytest.mark.parametrize("special", [False, True])
def test_dequant_w4_bfp16(special):
    N, K = 64, 256
    top = 256 if special else 16
    q = RNG.integers(0, top, N * K).astype(np.uint8)
    zp = RNG.integers(0, top, N * K // 32).astype(np.uint8)
    s = gf.f32_to_bf16(RNG.uniform(-0.25, 0.25, N * K // 32).astype(np.float32))
    if special:
        q[: K * 8] = np.repeat(zp[: K * 8 // 32], 32)  # q == zp: a zero difference
        s = np.where(np.arange(len(s)) % 4, edge("bf16", len(s)), s)
    got = call_n("npu_dequant_w4_bfp16", zp, s, q, OUT, I64(N), I64(K), n=N * K // 8 * 9,
                 dt=np.uint8)
    same(got, g.dequant_w4_bfp16(zp, s, q, N, K))


# ---- requantize ----

@pytest.mark.parametrize("it,ot", [(a, b) for a in INT32 for b in INT32
                                   if not a[1:] == b[1:] == "32"])
def test_requantize(it, ot):
    for c1, c0 in [(0.7625, -7782.4), (1.15475, 0.3), (33333.332, 0.0), (1e-5, 5.5), (2.0, 1.0)]:
        check("requantize", ints(it), c1, c0, it=it, ot=ot)
    x = edge(it, 256)
    k = INT32.index(it) * len(INT32) + INT32.index(ot)
    for c1, c0 in PAIRS[k % 4::4] + [(2.0**100, 0.0), (-2.0**100, 1.0), (2.0**97, -2.0**97)]:
        check("requantize", x, c1, c0, it=it, ot=ot)


@pytest.mark.parametrize("it", SMALL)
@pytest.mark.parametrize("ot", ["i8", "u16", "i32", "u32"])
def test_requantize_channelwise(it, ot):
    name = f"requantize_a{it[1:]}_channelwise"
    M = RNG.uniform(-3, 3, 96).astype(np.float32)
    B = RNG.uniform(-100, 100, 96).astype(np.float32)
    check(name, pad(ints(it), 96), I64(96), M, B, it=it, ot=ot)
    M, B = np.array(PAIRS[:288], np.float32).T.copy()  # a pair of special values per channel
    check(name, np.repeat(edge(it, 128), 288), I64(288), M, B, it=it, ot=ot)


def a64_coeff(c1, c0, s):
    return dict(mult_f=f32(c1), bias_f=f32(c0), mult_f_x2p32=f32(c1 * 2.0**32),
                mult_f_x2p64=f32(c1 * 2.0**64), M=int(round(c1 * 2**s)), s=s,
                B=int(round(c0 * 2**s)))


@pytest.mark.parametrize("it", ["i64", "u64"])
@pytest.mark.parametrize("ot", INT32)
def test_requantize_a64_down(it, ot):
    for c1, c0 in [(1e-9, 3.0), (2.5e-12, -100.0), (1.0, 0.0)]:
        check("requantize_a64", ints(it), a64_coeff(c1, c0, 0), it=it, ot=ot)
    x = edge(it, 512)
    # one special word at a time, then four different ones
    co = a64_coeff(1e-9, 3.0, 0)
    words = [k for k, v in co.items() if isinstance(v, float)]
    for k, v in product(words, COEFS):
        check("requantize_a64", x, {**co, k: v}, it=it, ot=ot)
    for k in range(len(COEFS)):
        f = [COEFS[(k + j) % len(COEFS)] for j in range(4)]
        check("requantize_a64", x, dict(mult_f=f[0], bias_f=f[1], mult_f_x2p32=f[2],
                                        mult_f_x2p64=f[3], M=0, s=0, B=0), it=it, ot=ot)


I32_EDGE, I64_EDGE = [0, 1, -1, 2**31 - 1, -2**31, 3, -3], [0, 1, -1, 2**63 - 1, -2**63, 2**40]
S_EDGE = [0, 1, 7, 31, 32, 33, 63, 64, 65, 127, 1000, 2**30, 2**31 - 1, -1, -64, -2**31]


@pytest.mark.parametrize("it", INT32)
@pytest.mark.parametrize("ot", ["i64", "u64"])
def test_requantize_a64_up(it, ot):
    for c1, c0, s in [(3.0, -5.0, 0), (1.37, 2.5, 20), (1000.25, -7.0, 8)]:
        check("requantize_a64", ints(it, 4096), a64_coeff(c1, c0, s), it=it, ot=ot)
    x = edge(it, 256)
    combos = [(m, s, b) for m in I32_EDGE for s in S_EDGE[::2] for b in I64_EDGE[::2]]
    combos += [(M, s, 0) for M in (2**31 - 1, -2**31) for s in S_EDGE]
    combos += [(3, s, B) for s in S_EDGE for B in (2**63 - 1, -2**63)]
    for M, s, B in combos:
        check("requantize_a64", x, dict(mult_f=0.0, bias_f=0.0, mult_f_x2p32=0.0, mult_f_x2p64=0.0,
                                        M=M, s=s, B=B), it=it, ot=ot)


def test_requantize_a64_up_rules():
    """An unsigned input is multiplied by M read as uint32, a signed one by M; s <= 0 does not
    shift."""
    co = dict(M=-1, s=0, B=0)
    assert g.requantize_a64([1], "u8", "i64", co).tolist() == [2**32 - 1]
    assert g.requantize_a64([1], "i8", "i64", co).tolist() == [-1]
    assert g.requantize_a64([3], "i8", "i64", dict(M=1, s=-4, B=0)).tolist() == [3]


@pytest.mark.parametrize("it", SMALL)
@pytest.mark.parametrize("ot", ["i32", "i64"])
def test_cast_int32_int64(it, ot):
    check("cast_int32_int64", ints(it), 0.0056104352697730064 / 0.0003, -100.0, it=it, ot=ot)
    x = edge(it, 512)
    for c1, c0 in PAIRS + [(2.0**31, 0.0), (-2.0**31, 0.0), (2.0**31, 2.0**31)]:
        check("cast_int32_int64", x, c1, c0, it=it, ot=ot)


def test_bad_args():
    """Every entry rejects null pointers (also with no work), negative sizes, sizes off the kernel
    unit and unsupported types before touching memory, and returns 0 without launching for an
    empty output; the non-null pointers here are host addresses."""
    p = Host(np.zeros(64, np.uint8))
    co = A64Coeff(1.0, 0.0, 0.0, 0.0, 1, 0, 0)
    n = I64(256)
    bad = [
        ("npu_convert_fp32_fp16", (None, p, NPU_F16, n)),
        ("npu_convert_fp32_fp16", (p, p, NPU_F32, n)),
        ("npu_convert_fp32_fp16", (p, p, NPU_F16, I64(-1))),
        ("npu_convert_fp16_fp32", (p, NPU_FP8, p, n)),
        ("npu_convert_fp16_fp32", (p, NPU_F16, None, n)),
        ("npu_convert_fp16_bf16", (p, NPU_F16, p, NPU_F16, n)),
        ("npu_convert_fp16_bf16", (p, NPU_BF16, p, NPU_F16, I64(-1))),
        ("npu_cast_bf2bfp16", (p, p, I64(32))),
        ("npu_cast_bf2bfp16", (p, None, n)),
        ("npu_convert_bf16_to_bfp16", (p, NPU_F32, p, n)),
        ("npu_convert_bf16_to_bfp16", (p, NPU_BF16, p, I64(12))),
        ("npu_cast_bfp16tobf", (p, p, I64(8))),
        ("npu_cast_bfp16tobf", (None, p, n)),
        ("npu_cast_bftomx6", (p, p, I64(16))),
        ("npu_cast_bftomx6", (p, p, I64(-64))),
        ("npu_cast_mx6tobf", (p, p, I64(64))),
        ("npu_cast_mx6tobf", (p, None, n)),
        ("npu_convert_fp32_mxfp4", (p, p, I64(32))),
        ("npu_convert_fp32_mxfp4", (p, p, I64(-64))),
        ("npu_convert_mxfp4_fp32", (p, p, I64(64))),
        ("npu_convert_mxfp4_fp32", (p, None, n)),
        ("npu_convert_pixel_fp16", (p, p, I64(8), 0)),
        ("npu_convert_pixel_fp16", (p, p, n, 3)),
        ("npu_convert_pixel_fp16", (p, p, n, -1)),
        ("npu_convert_pixel_fp16", (p, p, I64(2**62), 0)),
        ("npu_convert_fp32_fp8", (None, p, n, 1.0)),
        ("npu_convert_fp32_fp8", (p, p, I64(-8), 1.0)),
        ("npu_convert_fp16_fp8", (p, NPU_F32, p, n, 1.0)),
        ("npu_convert_fp8_fp32", (p, None, n, 1.0)),
        ("npu_convert_fp8_fp16", (p, p, NPU_F32, n, 1.0)),
        ("npu_requantize_fp8", (None, p, n, 1.0)),
        ("npu_requantize_fp8", (p, p, I64(-1), 1.0)),
        ("npu_quant", (p, NPU_I8, p, NPU_U8, n, 0.0, 1.0)),
        ("npu_quant", (p, NPU_F32, p, NPU_I32, n, 0.0, 1.0)),
        ("npu_quant", (p, NPU_F32, None, NPU_U8, n, 0.0, 1.0)),
        ("npu_cast_bfp16toa8", (p, p, I64(8), 1.0, 0.0)),
        ("npu_cast_bfp16toa8", (None, p, n, 1.0, 0.0)),
        ("npu_cast_bfp16toa16", (p, p, I64(72), 1.0, 0.0)),
        ("npu_cast_bfp16toa16", (p, None, n, 1.0, 0.0)),
        ("npu_dequant", (p, NPU_I32, p, NPU_F32, n, 0.0, 1.0)),
        ("npu_dequant", (p, NPU_U8, p, NPU_FP8, n, 0.0, 1.0)),
        ("npu_dequant", (p, NPU_U8, p, NPU_F32, I64(-1), 0.0, 1.0)),
        ("npu_cast_a8tobfp16", (p, p, I64(8), 1.0, 0.0)),
        ("npu_cast_a8tobfp16", (None, p, n, 1.0, 0.0)),
        ("npu_cast_a16tobfp16", (p, p, I64(-64), 1.0, 0.0)),
        ("npu_cast_a16tobfp16", (p, None, n, 1.0, 0.0)),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(64), I64(32))),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(32), I64(64))),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(-64), I64(64))),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(64), I64(-64))),
        ("npu_dequant_w4_bfp16", (p, None, p, p, I64(64), I64(64))),
        ("npu_requantize", (p, NPU_I32, p, NPU_U32, n, 1.0, 0.0)),
        ("npu_requantize", (p, NPU_U32, p, NPU_I32, n, 1.0, 0.0)),
        ("npu_requantize", (p, NPU_I64, p, NPU_I8, n, 1.0, 0.0)),
        ("npu_requantize", (p, NPU_I8, p, NPU_F32, n, 1.0, 0.0)),
        ("npu_requantize", (None, NPU_I8, p, NPU_I8, n, 1.0, 0.0)),
        ("npu_requantize_a8_channelwise", (p, NPU_I16, p, NPU_I8, n, I64(32), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I64, n, I64(32), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, n, I64(0), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, n, I64(2), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, n, I64(48), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, I64(48), I64(16), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, I64(96), I64(64), p, p)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, n, I64(32), None, p)),
        ("npu_requantize_a16_channelwise", (p, NPU_U8, p, NPU_I8, n, I64(32), p, p)),
        ("npu_requantize_a16_channelwise", (p, NPU_I16, p, NPU_I8, n, I64(65536), p, p)),
        ("npu_requantize_a16_channelwise", (p, NPU_I16, p, NPU_I8, n, I64(32), p, None)),
        ("npu_requantize_a64", (p, NPU_I64, p, NPU_U64, n, co)),
        ("npu_requantize_a64", (p, NPU_I32, p, NPU_U32, n, co)),
        ("npu_requantize_a64", (p, NPU_I64, p, NPU_F32, n, co)),
        ("npu_requantize_a64", (p, NPU_I64, p, NPU_I8, n, None)),
        ("npu_requantize_a64", (p, NPU_I8, None, NPU_I64, n, co)),
        ("npu_cast_int32_int64", (p, NPU_I32, p, NPU_I64, n, 1.0, 0.0)),
        ("npu_cast_int32_int64", (p, NPU_I8, p, NPU_U32, n, 1.0, 0.0)),
        ("npu_cast_int32_int64", (p, NPU_I8, p, NPU_I64, I64(-1), 1.0, 0.0)),
        ("npu_cast_bfp16toqdqf32", (p, p, I64(64), 1.0, 0.0, 1.0)),
        ("npu_cast_bfp16toqdqf32", (None, p, n, 1.0, 0.0, 1.0)),
        # element counts past the launch grid or int64
        ("npu_convert_fp32_fp16", (p, p, NPU_F16, I64(2**63 - 1))),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(2**32), I64(2**32))),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(2**40), I64(2**40))),
    ]
    z = I64(0)
    empty = [  # 0 elements: valid, nothing launched
        ("npu_convert_fp32_fp16", (p, p, NPU_BF16, z)),
        ("npu_convert_fp16_fp32", (p, NPU_F16, p, z)),
        ("npu_convert_fp16_bf16", (p, NPU_BF16, p, NPU_F16, z)),
        ("npu_cast_bf2bfp16", (p, p, z)),
        ("npu_convert_bf16_to_bfp16", (p, NPU_BF16, p, z)),
        ("npu_cast_bfp16tobf", (p, p, z)),
        ("npu_cast_bftomx6", (p, p, z)),
        ("npu_cast_mx6tobf", (p, p, z)),
        ("npu_convert_fp32_mxfp4", (p, p, z)),
        ("npu_convert_mxfp4_fp32", (p, p, z)),
        ("npu_convert_pixel_fp16", (p, p, z, 2)),
        ("npu_convert_fp32_fp8", (p, p, z, 1.0)),
        ("npu_convert_fp16_fp8", (p, NPU_F16, p, z, 1.0)),
        ("npu_convert_fp8_fp32", (p, p, z, 1.0)),
        ("npu_convert_fp8_fp16", (p, p, NPU_BF16, z, 1.0)),
        ("npu_requantize_fp8", (p, p, z, 1.0)),
        ("npu_quant", (p, NPU_F32, p, NPU_U8, z, 0.0, 1.0)),
        ("npu_cast_bfp16toa8", (p, p, z, 1.0, 0.0)),
        ("npu_cast_bfp16toa16", (p, p, z, 1.0, 0.0)),
        ("npu_dequant", (p, NPU_U8, p, NPU_F32, z, 0.0, 1.0)),
        ("npu_cast_a8tobfp16", (p, p, z, 1.0, 0.0)),
        ("npu_cast_a16tobfp16", (p, p, z, 1.0, 0.0)),
        ("npu_dequant_w4_bfp16", (p, p, p, p, z, I64(64))),
        ("npu_dequant_w4_bfp16", (p, p, p, p, I64(64), z)),
        ("npu_requantize", (p, NPU_I8, p, NPU_I8, z, 1.0, 0.0)),
        ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, z, I64(32), p, p)),
        ("npu_requantize_a16_channelwise", (p, NPU_I16, p, NPU_I8, z, I64(32), p, p)),
        ("npu_requantize_a64", (p, NPU_I64, p, NPU_I8, z, co)),
        ("npu_cast_int32_int64", (p, NPU_I8, p, NPU_I64, z, 1.0, 0.0)),
        ("npu_cast_bfp16toqdqf32", (p, p, z, 1.0, 0.0, 1.0)),
    ]
    # a null required pointer is rejected even with no work; so are bad types / structure
    bad += [(name, tuple(None if a is p and k == 0 else a for k, a in enumerate(args)))
            for name, args in empty]
    bad += [("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, z, I64(32), p, None)),
            ("npu_requantize_a8_channelwise", (p, NPU_I8, p, NPU_I8, z, I64(2), p, p)),
            ("npu_requantize_a64", (p, NPU_I64, p, NPU_I8, z, None)),
            ("npu_quant", (p, NPU_I8, p, NPU_U8, z, 0.0, 1.0)),
            ("npu_dequant_w4_bfp16", (p, p, p, p, z, I64(32)))]
    for calls, rc in ((bad, -1), (empty, 0)):
        assert [(k, *c) for k, c in enumerate(calls) if raw_rc(c[0], *c[1]) != rc] == []
    models = {k for k, v in vars(g).items()
              if callable(v) and not k.startswith("_") and v.__module__ == g.__name__}
    assert {name[4:] for name, _ in bad} == models  # one model per entry, named like it

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""reduction/softmax.h entry points against golden_softmax.py, byte for byte."""

import numpy as np
import pytest

import edge as ed
import golden_softmax as gs
from golden_float_cvt import bf16_to_f32, f32_to_fp8, store_float
from golden_int_round import INT_RANGE
from golden_nlf import kLog2eBf16
from npu import I64, NPU_BF16, NPU_F32, NPU_I8, NPU_I16, NPU_U8, NPU_U16, OUT
from npu import f32 as f
from reduction_testing import check_bad_args, coef_cases
from testing import F16T, INT, call_n, same_bytes

f32 = np.float32
RNG = np.random.default_rng(20261113)


POSITIVE = [f(c) for c in ed.COEFS if c > 0]  # the scales an entry divides by


def rows16(t, R, C, kind):
    """[R][C] bf16 / f16 bits: edge rows ("lines", "mixed") or ordinary ones of a given flavour."""
    if kind in EDGE_KINDS:
        return edge_rows(t, R, C, kind)
    if kind == "uniform8":
        v = RNG.uniform(-8, 8, (R, C))
    elif kind == "wide":
        v = RNG.uniform(-128, 127, (R, C))
    elif kind == "dominant":
        # one large element over many much smaller ones
        v = RNG.uniform(-14, -6, (R, C))
        v[np.arange(R), RNG.integers(0, C, R)] = RNG.uniform(0, 2, R)
    else:  # "steps": exponentials spanning the subnormal range
        v = -np.abs(RNG.normal(0, 40, (R, C)))
    return store_float(v.astype(f32), t)


EDGE_KINDS = ["lines", "mixed"]
KINDS = [*EDGE_KINDS, "uniform8", "wide", "dominant", "steps"]


def edge_rows(t, R, C, kind):
    """One edge class per row, or ordinary values with one special value per row on average."""
    return ed.lines(t, (R, C)) if kind == "lines" else ed.mixed(t, (R, C), 1 / C)


def mask_of(R, C, kind):
    """[R][C/8] mask bytes or None."""
    if kind == "none":
        return None
    if kind == "random":
        m = RNG.random((R, C)) < 0.7
    elif kind == "single":
        m = np.zeros((R, C), bool)
    elif kind == "partial":
        m = np.arange(C)[None, :] < RNG.integers(1, C + 1, (R, 1))
    else:  # "empty": rows with no included element next to rows of every other one
        m = (np.arange(C) + np.arange(R)[:, None]) % 2 == 0
    m[np.arange(R), RNG.integers(0, C, R) if kind != "partial" else 0] = True
    if kind == "empty":
        m[::3] = False
    return np.packbits(m, axis=1, bitorder="little")


def unpack(mb, shape):
    if mb is None:
        return np.ones(shape, bool)
    return np.unpackbits(mb, axis=1, bitorder="little")[:, :shape[1]].astype(bool)


def check(entry, x, pre, args, want, dt, out_code=()):
    """npu_<entry>(x, pre, out, [output type,] rows, C, args) against want, as type dt."""
    got = call_n(f"npu_{entry}", x, *pre, OUT, *out_code, I64(x.shape[0]), I64(x.shape[1]), *args,
                 n=x.shape, dt=dt)
    same_bytes(got, want.astype(dt))
    return got


# One call of an entry against its model (mb: mask bytes or None).

def check_softmax(x):
    return check("softmax_bf16", x, (), (), gs.softmax_bf16(x), np.uint16)


def check_2pass(x, cc, nc):
    return check("softmax_2pass_bf16", x, (), (I64(cc), I64(nc)), gs.softmax_2pass_bf16(x, cc, nc),
                 np.uint16)


def check_fp16x16(x, t, mb):
    check("softmax_fp16x16", x, (F16T[t], mb), (), gs.softmax_fp16x16(x, unpack(mb, x.shape), t),
          np.uint16)


def check_fp8(x, mb, s, r):
    check("softmax_fp8", x, (mb,), (s, r), gs.softmax_fp8(x, unpack(mb, x.shape), s, r), np.uint8)


def check_log(x, t):
    check("logsoftmax_bf16", x, (F16T[t],), (), gs.logsoftmax_bf16(x, t), np.uint16)


def check_log_fp8(x, s, r):
    check("logsoftmax_fp8", x, (), (s, r), gs.logsoftmax_fp8(x, s, r), np.uint8)


def check_qdq(x, t, mb, *args):
    """args: path, shift_res, inv_ln2, ofm_scale, zp_acc."""
    mask = unpack(mb, x.shape)
    if t in ("i16", "u16"):
        check("qdq_softmax_a16", x, (INT[t][0], mb), args, gs.qdq_softmax_a16(x, t, mask, *args),
              INT[t][1])
        return
    outs = [(t, *INT[t])]
    if args[:2] == (2, 0):  # the path with a dequantized output
        outs.append(("f32", NPU_F32, np.float32))
    for to, code, dt in outs:
        check("qdq_softmax_a8", x, (INT[t][0], mb), args,
              gs.qdq_softmax_a8(x, t, mask, to, *args), dt, (code,))


def check_qdq_log(x, ti, to, mb, *args):
    """args: ofm_zero_point, ifm_scale, ofm_scale."""
    entry = "qdq_logsoftmax_a8" if ti in ("i8", "u8") else "qdq_logsoftmax_a16"
    check(entry, x, (INT[ti][0], mb), args,
          getattr(gs, entry)(x, ti, unpack(mb, x.shape), to, *args), INT[to][1], (INT[to][0],))


@pytest.mark.parametrize("C", [1, 5, 31, 32, 33, 64, 100, 497, 512, 1031])
@pytest.mark.parametrize("kind", KINDS)
def test_softmax_bf16(C, kind):
    check_softmax(rows16("bf16", 24, C, kind))


def test_softmax_bf16_extreme_rows():
    """Rows headed by -inf / -max (0xff80 / 0xff7f), plus +-0, subnormals, huge negatives."""
    C = 70
    rows = []
    for head in (0xFF80, 0xFF7F):
        for fill in ([0xFF7F, 0xFF40], [0xFF80], [0xFF32, 0xFF33, 0xFF7F, 0xFF80],
                     [0xFF31, 0xFF7F], [0x3F80, 0xC000, 0xFF80], [0x0000, 0x8000]):
            r = RNG.choice(np.array(fill, np.uint16), C)
            r[0] = head
            rows.append(r)
    rows.append(np.full(C, 0xFF80, np.uint16))
    rows.append(np.full(C, 0xFF7F, np.uint16))
    rows.append(RNG.choice(np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x007F], np.uint16), C))
    rows.append(RNG.choice(np.array([0xC2F0, 0xFF00, 0x7F00], np.uint16), C))
    check_softmax(np.stack(rows))


# (cols, chunk_cols, num_chunks)
LAYOUTS_2P = [(5, 128, 1), (128, 128, 1), (100, 128, 3), (1000, 512, 2), (1025, 512, 3),
              (4000, 2048, 2), (7936, 7936, 1), (2000, 128, 16)]


def rescale_rows(R, C, cc):
    """Each chunk raises the running max, a little or by a lot."""
    v = RNG.uniform(-4, 4, (R, C))
    step = np.where(np.arange(R) % 2 == 0, RNG.uniform(0.01, 0.6, R), RNG.uniform(2, 40, R))
    v += (np.arange(C) // cc)[None, :] * step[:, None]
    return store_float(v.astype(f32), "bf16")


@pytest.mark.parametrize("C,cc,nc", LAYOUTS_2P)
@pytest.mark.parametrize("kind", KINDS + ["rescale"])
def test_softmax_2pass_bf16(C, cc, nc, kind):
    R = 24
    x = rescale_rows(R, C, cc) if kind == "rescale" else rows16("bf16", R, C, kind)
    check_2pass(x, cc, nc)


def test_softmax_2pass_bf16_padding_chunks():
    """Chunks of padding only change nothing, however many there are."""
    x = rows16("bf16", 24, 100, "wide")
    got = call_n("npu_softmax_2pass_bf16", x, OUT, I64(24), I64(100), I64(128), I64(2**40),
                 n=x.shape, dt=np.uint16)
    same_bytes(got, check_2pass(x, 128, 3))


@pytest.mark.parametrize("order", ["ascending", "descending", "shuffled"])
def test_softmax_2pass_bf16_all_codes(order):
    """Every bf16 code except NaN and those whose x / ln2 overflows to +inf."""
    codes = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        s = bf16_to_f32(codes) * kLog2eBf16
    codes = codes[~np.isnan(s) & (s != np.inf)]
    codes = codes[np.argsort(bf16_to_f32(codes), kind="stable")]
    if order == "descending":
        codes = codes[::-1]
    C = 500
    codes = np.concatenate([codes, codes[:(-len(codes)) % C]]).reshape(-1, C)
    if order == "shuffled":
        codes = RNG.permuted(codes.reshape(-1)).reshape(-1, C)
    codes = np.ascontiguousarray(codes)
    check_2pass(codes, 128, 4)


def test_softmax_2pass_bf16_extreme_rows():
    """x / ln2 overflowing to -inf (x <= 0xff32) in some or all chunks."""
    cc, nc = 128, 3
    C = cc * nc - 20
    big = [0xFF80, 0xFF7F, 0xFF40, 0xFF32, 0xFF31]
    rows = []
    for _ in range(40):
        r = RNG.choice(np.array(big, np.uint16), C)
        for k in range(nc):
            if RNG.random() < 0.3:  # a finite chunk
                seg = slice(k * cc, min(C, (k + 1) * cc))
                r[seg] = store_float(RNG.uniform(-6, 6, r[seg].size).astype(f32), "bf16")
        rows.append(r)
    rows.append(np.full(C, 0xFF80, np.uint16))
    rows.append(np.full(C, 0xFF7F, np.uint16))
    x = np.stack(rows)
    check_2pass(x, cc, nc)


@pytest.mark.parametrize("C", [5, 100, 512, 1031, 4000])
@pytest.mark.parametrize("kind", ["uniform8", "wide", "dominant", "steps"])
def test_softmax_2pass_bf16_one_chunk_is_softmax_bf16(C, kind):
    """With the row in one chunk the result equals npu_softmax_bf16."""
    R = 24
    x = rows16("bf16", R, C, kind)
    cc = -(-C // 64) * 64
    cc = max(cc, 128)
    same_bytes(check_2pass(x, cc, 1), check_softmax(x))


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("C", [32, 64, 96, 288, 1024])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mk", ["none", "random", "partial", "single", "empty"])
def test_softmax_fp16x16(t, C, kind, mk):
    R = 16
    check_fp16x16(rows16(t, R, C, kind), t, mask_of(R, C, mk))


def fp8_codes(R, C, kind):
    """fp8 codes: edge rows, or ordinary ones without NaN (0x7f / 0xff)."""
    if kind in EDGE_KINDS:
        return edge_rows("fp8", R, C, kind)
    if kind == "small":
        c = f32_to_fp8(RNG.uniform(-4, 4, (R, C)).astype(f32))
    else:  # "dominant"
        c = f32_to_fp8(RNG.uniform(-12, -4, (R, C)).astype(f32))
        c[np.arange(R), RNG.integers(0, C, R)] = f32_to_fp8(RNG.uniform(0, 3, R).astype(f32))
    return np.where((c & 0x7F) == 0x7F, c ^ 1, c).astype(np.uint8)


FP8_KINDS = [*EDGE_KINDS, "small", "dominant"]


@pytest.mark.parametrize("C", [64, 128, 512])
@pytest.mark.parametrize("kind", FP8_KINDS)
@pytest.mark.parametrize("mk", ["none", "random", "empty"])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.37, 1 / 0.013), (0.5, 1000.3), (0.011, 300.7),
                                    (3.3, 1 / 3.0), (1.0, 1.00390625)])  # last: a bf16 tie
def test_softmax_fp8(C, kind, mk, scales):
    R = 16
    check_fp8(fp8_codes(R, C, kind), mask_of(R, C, mk), *(f(v) for v in scales))


@pytest.mark.parametrize("mk", ["none", "empty"])
def test_softmax_fp8_scales(mk):
    for scales in coef_cases((0.37, 1 / 0.013)):
        check_fp8(ed.lines("fp8", (16, 64)), mask_of(16, 64, mk), *scales)


LSM_COLS = [1, 31, 32, 63, 64, 65, 128, 129, 192, 256, 320, 640, 705, 706, 1089]


@pytest.mark.parametrize("t", ["bf16", "f16"])
@pytest.mark.parametrize("C", LSM_COLS)
@pytest.mark.parametrize("kind", KINDS)
def test_logsoftmax_bf16(t, C, kind):
    check_log(rows16(t, 16, C, kind), t)


@pytest.mark.parametrize("C", LSM_COLS + [7680])
@pytest.mark.parametrize("kind", FP8_KINDS)
@pytest.mark.parametrize("scales", [(1.0, 4.0), (0.37, 1 / 0.11), (2.7, 1 / 9.3),
                                    (0.013, 50.3)])
def test_logsoftmax_fp8(C, kind, scales):
    check_log_fp8(fp8_codes(16, C, kind), *(f(v) for v in scales))


def test_logsoftmax_fp8_scales():
    x = ed.lines("fp8", (16, 130))
    for c in POSITIVE:
        check_log_fp8(x, c, 4.0)
        check_log_fp8(x, f(0.37), c)


def test_logsoftmax_fp8_all_minimum():
    x = np.full((3, 960), 0xFE, np.uint8)  # -448
    for s, r in ((0.5, 4.0), (1.0, f(1 / 0.013))):
        check_log_fp8(x, s, r)


def qvals(t, R, C, kind):
    """[R][C] codes: one edge class per row, or values near one another."""
    if kind == "lines":
        return ed.lines(t, (R, C))
    lo, hi = INT_RANGE[t]
    mid = RNG.integers(lo, hi + 1, (R, 1))
    return np.clip(mid + RNG.integers(-20, 21, (R, C)), lo, hi).astype(INT[t][1])


def qdq_coeffs(ifm_scale, ofm_scale, ozp, shift_res):
    """Coefficients evaluated in double, stored as fp32."""
    return f(1.4426950216293335 * ifm_scale), f(ofm_scale), f(ozp * 2.0 ** -shift_res)


QDQ_SCALES = {  # (ifm_scale, ofm_scale, ofm_zp) per output type
    "u8": [(0.0037717584, 0.0039215689, 0), (0.0731, 0.0041, 3)],
    "i8": [(0.01, 5e-05, 0), (0.0217, 0.0079, -128)],
    "u16": [(0.0020431830, 1.5259022e-05, 0), (0.00093, 1.7e-05, 1)],
    "i16": [(0.0002, 0.0001, 0), (0.0013, 3.1e-05, -32768)],
}


@pytest.mark.parametrize("t", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("path,C", [(0, 64), (0, 320), (0, 512), (1, 32), (1, 96), (1, 224),
                                    (2, 32)])
@pytest.mark.parametrize("kind", ["lines", "narrow"])
@pytest.mark.parametrize("mk", ["none", "random", "partial", "empty"])
@pytest.mark.parametrize("si", [0, 1])
@pytest.mark.parametrize("shift_res", [0, 2])
def test_qdq_softmax(t, path, C, kind, mk, si, shift_res):
    R = 16
    check_qdq(qvals(t, R, C, kind), t, mask_of(R, C, mk), path, shift_res,
              *qdq_coeffs(*QDQ_SCALES[t][si], shift_res))


@pytest.mark.parametrize("t", ["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("path,C", [(0, 64), (1, 32), (2, 32)])
def test_qdq_softmax_coeffs(t, path, C):
    """Each coefficient in turn special; the mask and the shift take turns."""
    x, masks = ed.lines(t, (16, C)), [None, mask_of(16, C, "empty")]
    for i, c in enumerate(coef_cases(qdq_coeffs(*QDQ_SCALES[t][1], 0))):
        for shift_res in (0, (-32, 32)[i % 2]):
            check_qdq(x, t, masks[i // 2 % 2], path, shift_res, *c)


@pytest.mark.parametrize("ti,to", [("i8", "i8"), ("u8", "u8"), ("i8", "u8"), ("u8", "i8"),
                                   ("i16", "i16"), ("u16", "u16"), ("i16", "u16"),
                                   ("u16", "i16")])
@pytest.mark.parametrize("C", [128, 256, 640])
@pytest.mark.parametrize("kind", ["lines", "narrow"])
@pytest.mark.parametrize("mk", ["none", "random", "partial", "empty"])
@pytest.mark.parametrize("sc", [(0.03125, 1.0, 0), (0.0625, 0.25, 2), (0.0371, 0.0913, 77),
                                (0.000857645, 0.000635821, -1)])
def test_qdq_logsoftmax(ti, to, C, kind, mk, sc):
    R = 16
    s_in, s_out, zp = sc
    lo, hi = INT_RANGE[to]
    zp = int(np.clip(zp if zp >= 0 else hi, lo, hi))
    check_qdq_log(qvals(ti, R, C, kind), ti, to, mask_of(R, C, mk), zp, f(s_in), f(s_out))


@pytest.mark.parametrize("ti,to", [("i8", "i8"), ("u8", "u8"), ("i16", "u16"), ("u16", "i16")])
def test_qdq_logsoftmax_coeffs(ti, to):
    """Each coefficient in turn special; the mask takes turns."""
    x, masks = ed.lines(ti, (16, 128)), [None, mask_of(16, 128, "empty")]
    cases = [(77, f(c), f(0.0913)) for c in ed.COEFS] + [(77, f(0.0371), c) for c in POSITIVE]
    cases += [(zp, f(0.0371), f(0.0913)) for zp in INT_RANGE[to]]
    for i, c in enumerate(cases):
        check_qdq_log(x, ti, to, masks[i % 2], *c)


def test_bad_args():
    h, b, w = np.zeros((4, 192), np.uint16), np.zeros((4, 192), np.uint8), np.zeros((4, 192), f32)
    coef = (0, 0, 1.0, 1.0, 0.0)  # path, shift_res, inv_ln2, ofm_scale, zp_acc
    valid = {
        "npu_softmax_bf16": (h, h, 4, 64),
        "npu_softmax_2pass_bf16": (h, h, 4, 64, 128, 1),
        "npu_softmax_fp16x16": (h, NPU_BF16, None, h, 4, 32),
        "npu_softmax_fp8": (b, None, b, 4, 64, 1.0, 1.0),
        "npu_logsoftmax_bf16": (h, NPU_BF16, h, 4, 64),
        "npu_logsoftmax_fp8": (b, b, 4, 64, 1.0, 1.0),
        "npu_qdq_softmax_a8": (b, NPU_I8, None, w, NPU_I8, 4, 64, *coef),
        "npu_qdq_softmax_a16": (h, NPU_I16, None, h, 4, 64, *coef),
        "npu_qdq_logsoftmax_a8": (b, NPU_I8, None, b, NPU_I8, 4, 128, 0, 1.0, 1.0),
        "npu_qdq_logsoftmax_a16": (h, NPU_I16, None, h, NPU_I16, 4, 128, 0, 1.0, 1.0),
    }
    nan = float("nan")
    scale = [dict(ofm_scale=v) for v in (0.0, -1.0, nan)]
    path = [dict(C=96), dict(C=48, path=1), dict(path=2), dict(path=3), dict(shift_res=33),
            dict(shift_res=-33)]
    rules = {
        "npu_softmax_bf16": [dict(cols=0), dict(rows=2**32, cols=2**32)],
        "npu_softmax_2pass_bf16": [
            dict(cols=0), dict(chunk_cols=64), dict(chunk_cols=160), dict(cols=129),
            dict(num_chunks=0), dict(chunk_cols=256 * 32),
            # chunk_cols * num_chunks past int64 (it wraps to 0 and to 128)
            dict(num_chunks=2**57), dict(num_chunks=2**57 + 1)],
        "npu_softmax_fp16x16": [dict(in_type=NPU_I8), dict(C=48), dict(C=0)],
        "npu_softmax_fp8": [dict(C=96), dict(C=0)],
        "npu_logsoftmax_bf16": [dict(in_type=NPU_I16), dict(cols=0)],
        "npu_logsoftmax_fp8": [dict(cols=0), *(dict(ifm_scale=v) for v in (0.0, -1.0, nan)),
                               *(dict(ofm_scale_recip=v) for v in (0.0, -1.0, nan))],
        # fp32 output: path 2 with shift_res 0 only; an integer output has the type of the input
        "npu_qdq_softmax_a8": path + [
            dict(in_type=NPU_I16, out_type=NPU_I16), dict(out_type=NPU_U8),
            dict(out_type=NPU_F32), dict(out_type=NPU_F32, C=32, path=1),
            dict(out_type=NPU_F32, C=32, path=2, shift_res=1)],
        "npu_qdq_softmax_a16": path + [dict(in_type=NPU_I8)],
        "npu_qdq_logsoftmax_a8": scale + [
            dict(C=192), dict(in_type=NPU_I16), dict(out_type=NPU_I16), dict(ofm_zero_point=128),
            dict(ofm_zero_point=-129), dict(out_type=NPU_U8, ofm_zero_point=-1)],
        "npu_qdq_logsoftmax_a16": scale + [
            dict(C=192), dict(in_type=NPU_I8), dict(out_type=NPU_I8), dict(ofm_zero_point=32768),
            dict(out_type=NPU_U16, ofm_zero_point=-1)],
    }
    check_bad_args("softmax.h", valid, rules, dict.fromkeys(valid, [dict(rows=0)]), ("mask",))

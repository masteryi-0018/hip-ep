# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The QDQ integer GEMM entry points against golden_qdq_gemm.py, bit for bit."""

import numpy as np
import pytest

import edge as ed
import golden_quant as gq
import golden_qdq_gemm as gm
from npu import I64, NPU_I8, NPU_I16, NPU_I32, NPU_U8, NPU_U16, OUT, raw_rc
from qdq_testing import ACTS, RNG, T, assert_same, f32, rejected, rnd, run

VEC_ENTRIES = [  # (entry, kind, a types, b types, out types); per-column c0 / c1 / c2
    ("npu_gemm_a8w8", gm.I8, ("i8", "u8"), ("i8", "u8"), ("i8", "u8")),
    ("npu_gemm_a8w8_stream", gm.I8, ("u8",), ("i8",), ("u8",)),
    ("npu_gemm_a8w4", gm.I8, ("i8",), ("i4", "u4"), ("i8",)),
    ("npu_gemm_a16w8", gm.I16_JOIN, ("i16", "u16"), ("i8", "u8"), ("i16", "u16")),
    ("npu_gemm_a16w8_stream", gm.I16_EXACT, ("i16", "u16"), ("i8",), ("u16",)),
    ("npu_gemm_a16w4", gm.I16_PRODUCT, ("u16",), ("i4",), ("i16",)),
]
SCALAR_ENTRIES = [  # (entry, kind, a types, b types, out types); four scalar coefficients
    ("npu_gemm_a8a8", gm.I8, ("i8", "u8"), ("i8", "u8"), ("i8",)),
    ("npu_gemm_qdq_a8a8_transpose", gm.I8, ("u8",), ("u8",), ("u8",)),
    ("npu_gemm_a16a8", gm.I16_JOIN, ("i16",), ("i8",), ("i16",)),
]
INT16X16 = ("npu_gemm_qdq_int16x16", "npu_gemm_qdq_a16a16_transpose")  # four scalar coefficients
HYBRID = ("npu_gemm_a16w8_hybrid", "npu_gemm_a16w8_hybrid_channelwise")
GELU = ("npu_gemm_a8w8", "npu_gemm_a8w8_stream", "npu_gemm_a16w8", "npu_gemm_a16w8_stream")
STORE = {"i4": "i8", "u4": "u8"}  # int4 weights travel one per byte


def model(entry):
    return getattr(gm, entry[len("npu_"):])


def has_act(entry):
    return entry != "npu_gemm_qdq_a8a8_transpose"


def combos(ats, bts, ots):
    for at in ats:
        for bt in bts:
            yield at, bt, ots[(ats.index(at) + bts.index(bt)) % len(ots)]


def gemm_operands(at, bt, m, k, n, small=False):
    """Random operands; small: values in [-4, 4] (non-negative for unsigned types) so that
    with the ties coefficients the outputs stay in range and often land on .5."""
    if small:
        lo = 0 if at.startswith("u") else -4
        a = RNG.integers(lo, 5, (m, k)).astype(T[at][1])
        b = RNG.integers(0 if bt.startswith("u") else -4, 5, (k, n)).astype(T[STORE.get(bt, bt)][1])
        return a, b
    a = rnd(at, (m, k))
    if bt == "i4":
        b = RNG.integers(-8, 8, (k, n)).astype(np.int8)
    elif bt == "u4":
        b = RNG.integers(0, 16, (k, n)).astype(np.uint8)
    else:
        b = rnd(bt, (k, n))
    return a, b


def gemm_coeffs(kind, n, ties):
    """Per-column c0..c3. ties: power-of-two scales, so many outputs land on .5."""
    if ties:
        # with small operands every term is a multiple of 1/4: many exact .5 outputs
        c2 = np.full(n, 0.25, f32)
        c0 = RNG.integers(-20, 20, n).astype(f32)
        return c0, (-c2 * RNG.integers(-3, 4, n)).astype(f32), c2, (-c2 * RNG.integers(-3, 4, n)).astype(f32)
    else:
        c2 = (RNG.uniform(1e-4, 4e-3, n) if kind == gm.I8 else RNG.uniform(1e-7, 2e-5, n)).astype(f32)
        c0 = RNG.uniform(-300, 300, n).astype(f32)
    c1 = (-c2 * RNG.integers(-20, 20, n)).astype(f32)
    c3 = (-c2 * RNG.integers(-20, 20, n)).astype(f32)
    return c0, c1, c2, c3


TYPE = {np.dtype(dt): code for code, dt in T.values()}


def ty(x):
    """The npu_dtype of an integer array."""
    return TYPE[x.dtype]


def both(words):
    """The entry's and the model's form of the float words among `words` (C float / float32)."""
    fl = [isinstance(w, (float, f32)) for w in words]
    return ([float(w) if f else w for w, f in zip(words, fl)],
            [f32(w) if f else w for w, f in zip(words, fl)])


def check(entry, a, b, ot, *words):
    """Entry against model for a (M x K) and b (K x N); words: what follows N."""
    (m, k), n = a.shape, b.shape[1]
    c, py = both(words)
    want = model(entry)(a, b, ot, *py)
    got = run(entry, a, ty(a), b, ty(b), OUT, T[ot][0], I64(m), I64(k), I64(n), *c, n=m * n, t=ot)
    assert_same(got, want)
    return want


def check_add_a8w8(a, b, ifm3, *words):
    m, k, n = *a.shape, b.shape[1]
    c, py = both(words)
    got = run("npu_qdq_gemm_add_a8w8", a, ty(a), b, ty(b), ifm3, ty(ifm3), OUT, T["u8"][0], I64(m),
              I64(k), I64(n), *c, n=m * n, t="u8")
    assert_same(got, gm.qdq_gemm_add_a8w8(a, b, ifm3, "u8", *py))


def check_add_a16w8(a, b, residual, *words):
    m, k, n = *a.shape, b.shape[1]
    c, py = both(words)
    got = run("npu_gemm_add_a16w8", a, b, residual, OUT, I64(m), I64(k), I64(n), *c, n=m * n,
              t="u16")
    assert_same(got, gm.gemm_add_a16w8(a, b, residual, *py))


def act_words(act, ot):
    """ACTS[act] with the CLIP bound inside an 8-bit output range."""
    kind, a0, a1 = ACTS[act]
    return kind, a0, 100.5 if kind == gq.kQdqActClip and ot in ("i8", "u8") else a1


@pytest.mark.parametrize("entry,kind,ats,bts,ots", VEC_ENTRIES, ids=[e[0] for e in VEC_ENTRIES])
@pytest.mark.parametrize("ties", [False, True], ids=["rand", "ties"])
@pytest.mark.parametrize("act,asum", [*((act, True) for act in range(len(ACTS))), (0, False)])
def test_gemm_vec(entry, kind, ats, bts, ots, ties, act, asum):
    m, k, n = 16, 192, 48
    for at, bt, ot in combos(ats, bts, ots):
        a, b = gemm_operands(at, bt, m, k, n, small=ties)
        c0, c1, c2, _ = gemm_coeffs(kind, n, ties)
        check(entry, a, b, ot, c0, c1 if asum else None, c2, *act_words(act, ot))


SCALAR_CASES = [(*e, act) for e in SCALAR_ENTRIES for act in range(len(ACTS) if has_act(e[0]) else 1)]


@pytest.mark.parametrize("entry,kind,ats,bts,ots,act", SCALAR_CASES,
                         ids=[f"{e[0]}-{e[-1]}" for e in SCALAR_CASES])
@pytest.mark.parametrize("ties", [False, True], ids=["rand", "ties"])
def test_gemm_scalar(entry, kind, ats, bts, ots, act, ties):
    m, k, n = 16, 192, 48
    for at, bt, ot in combos(ats, bts, ots):
        a, b = gemm_operands(at, bt, m, k, n, small=ties)
        c = [x[0] for x in gemm_coeffs(kind, 1, ties)]
        check(entry, a, b, ot, *c, *(act_words(act, ot) if has_act(entry) else ()))


def test_gemm_int4_bytes():
    """int4 weights: only the low nibble of each byte is read (signed for I8)."""
    m, k, n = 8, 64, 32
    for entry, at, ot in (("npu_gemm_a8w4", "i8", "i8"), ("npu_gemm_a16w4", "u16", "i16")):
        kind = gm.I8 if at == "i8" else gm.I16_PRODUCT
        for bt in ("i8", "u8"):
            a, b = gemm_operands(at, bt, m, k, n)
            c0, c1, c2, _ = gemm_coeffs(kind, n, False)
            check(entry, a, b, ot, c0, c1, c2, gq.kQdqActNone, 0.0, 0.0)


GELU_ENTRIES = [e for e in VEC_ENTRIES if e[0] in GELU]


@pytest.mark.parametrize("entry,kind,ats,bts,ots", GELU_ENTRIES, ids=[e[0] for e in GELU_ENTRIES])
@pytest.mark.parametrize("scale", [0.0123, 0.5, 1 / 3])
def test_gemm_qdq_gelu(entry, kind, ats, bts, ots, scale):
    """GELU on the dequantized accumulator (real values in [-6, 6], column 0 = +-0),
    then one quantizing mac."""
    m, k, n = 16, 192, 48
    for at, bt, ot in combos(ats, bts, ots):
        a, b = gemm_operands(at, bt, m, k, n)
        c0, c1, c2, _ = gemm_coeffs(kind, n, False)
        acc = gm.gemm_qdq_acc(a, b, kind, np.zeros(n, f32), c1, c2, None)
        span = np.abs(acc).max() / 6 + 1e-30
        c1, c2 = (c1 / span).astype(f32), (c2 / span).astype(f32)
        c0 = RNG.uniform(-1, 1, n).astype(f32)
        c0[0], c1[0], c2[0] = -0.0, 0.0, 0.0             # column 0: v = +-0
        a1 = {"i8": 3.0, "u8": 128.0, "i16": -5.0, "u16": 32768.0}[ot]
        check(entry, a, b, ot, c0, c1, c2, gq.kQdqActGelu, 1.0 / scale, a1)


@pytest.mark.parametrize("at", ["i8", "u8"])
@pytest.mark.parametrize("bt", ["i8", "u8"])
@pytest.mark.parametrize("ot", ["i8", "u8"])
@pytest.mark.parametrize("scale", [0.0123, 0.5, 1 / 3, 0.8392279967665672])
def test_gemm_spec(at, bt, ot, scale):
    """GELU on the accumulator divided by the output scale: real values in [-6, 6], column 0 = +-0,
    columns 1..8 with exact .5 values above the GELU's bend."""
    m, k, n = 16, 192, 48
    a, b = gemm_operands(at, bt, m, k, n)
    acc = gm.gemm_qdq_acc(a, b, gm.I8, np.zeros(n, f32), None, np.ones(n, f32))
    c2 = np.full(n, 6 / scale / np.abs(acc).max(), f32)
    c0 = (RNG.uniform(-1, 1, n) / scale).astype(f32)
    c0[0], c2[0] = -0.0, 0.0
    c0[1:9], c2[1:9] = np.arange(8) * 16 + 6.5, 0.0
    want = check("npu_gemm_a8w8_spec", a, b, ot, c0, c2, scale)
    assert len(np.unique(want)) > 3


@pytest.mark.parametrize("entry", HYBRID)
@pytest.mark.parametrize("at", ["i16", "u16"])
@pytest.mark.parametrize("act", range(len(ACTS)))
def test_gemm_hybrid(entry, at, act):
    m, k, n, sv_n = 32, 256, 128, 64
    ties = act % 2 == 1
    a, b = gemm_operands(at, "i8", m, k, n, small=ties)
    c0_a, c1, c2, _ = gemm_coeffs(gm.I16_JOIN, n, ties)
    c0_b = (c0_a + RNG.uniform(-5, 5, n)).astype(f32)
    if entry.endswith("_hybrid"):
        c2 = np.full(n, c2[0], f32)
    for cols in (sv_n, n):
        check(entry, a, b, "i16", I64(cols), c0_a, c0_b, c1, c2, *ACTS[act])


@pytest.mark.parametrize("kpass", [0, 1])
@pytest.mark.parametrize("ties", [False, True], ids=["rand", "ties"])
def test_gemm_add_a8w8(kpass, ties):
    m, k, n = 16, 256, 64
    a, b = gemm_operands("u8", "i8", m, k, n, small=ties)
    c0, c1, c2, _ = gemm_coeffs(gm.I8, n, ties)
    scale = 0.329383 / 0.439177
    add = (1.0, 0.75, -96.0) if ties else (1.0, scale, -128 * scale)
    check_add_a8w8(a, b, rnd("u8", (m, n)), c0, c1, c2, *add, kpass)


@pytest.mark.parametrize("ties", [False, True], ids=["rand", "ties"])
def test_gemm_add_a16w8(ties):
    m, k, n = 16, 128, 64
    a, b = gemm_operands("u16", "i8", m, k, n, small=ties)
    c0, c1, c2, _ = gemm_coeffs(gm.I16_EXACT, n, ties)
    c0 = (c0 + 30000).astype(f32)
    add = (1.0, 0.5, -512.5) if ties else (1.0, 0.731, -1234.567)
    check_add_a16w8(a, b, rnd("u16", (m, n)), c0, c1, c2, *add)


def test_gemm_ties_are_hit():
    """The ties coefficients put outputs on .5."""
    a, b = gemm_operands("i8", "i8", 16, 192, 48, small=True)
    c0, c1, c2, _ = gemm_coeffs(gm.I8, 48, True)
    v = gm.gemm_qdq_acc(a, b, gm.I8, c0, c1, c2).astype(np.float64)
    assert np.sum((v - np.floor(v) == 0.5) & (np.abs(v) < 127)) > 50


@pytest.mark.parametrize("at,bt,ot", [("i16", "i16", "i16"), ("u16", "i16", "u16"),
                                      ("i16", "u16", "i16"), ("u16", "u16", "u16")])
@pytest.mark.parametrize("act", range(len(ACTS)))
def test_gemm(at, bt, ot, act):
    m, k, n = 32, 192, 64
    a, b = rnd(at, (m, k)), rnd(bt, (k, n))
    # c2 = 1/6-ish scale gives many ties; c3 / c1 / c0 as from a zero point
    c2 = f32(1.0 / 6 / 2**12)
    check("npu_gemm_qdq_int16x16", a, b, ot, -12.5, -c2 * 3, c2, -c2 * 7, *ACTS[act])


# ---- edge values: every row of A and column of B holds one class of edge.CLASSES; the float words
# (c0..c3, act0, act1, add_c*) take edge.COEFS. The output is integer, so NaN -> 0 and +-inf
# saturates ([default] float -> int conversion).

NC = len(ed.COEFS)
NAN, INF = float("nan"), float("inf")


def line_operands(at, bt, k, n):
    """A (16 x K) and B (K x N) with one class per row / column; int4 weights from the high bits."""
    a, b = ed.lines(at, (16, k), 1), ed.lines(STORE.get(bt, bt), (k, n), 0, 1)
    return a, b >> 4 if bt in STORE else b


def coef_cols(n, which, kind):
    """Per-column c0..c3: normal base words, with `which` replaced by COEFS (a cross product of the
    two words over NC^2 columns), or (mixed) half of the values of every word from the edge table."""
    c2 = np.full(n, 0.01 if kind == gm.I8 else 1e-5, f32)
    words = {"c0": np.full(n, 0.5, f32), "c1": (-3 * c2).astype(f32), "c2": c2,
             "c3": (-5 * c2).astype(f32)}
    if which == "mixed":
        return tuple(ed.mixed("f32", n, 0.5, k) for k in range(4))
    for r, name in enumerate(which.split("+")):
        words[name] = np.array(ed.COEFS, f32)[np.arange(n) // NC**r % NC]
    return tuple(words.values())


def word_sets(*base):
    """Scalar float words: one edge value at a time (the others from base), then all of them
    from the table."""
    sets = [[v if w == j else u for j, u in enumerate(base)]
            for w in range(len(base)) for v in ed.COEFS]
    return sets + [[ed.COEFS[((2 * w + 1) * i + w) % NC] for w in range(len(base))]
                   for i in range(NC)]


COEF_SETS = ["c0+c2", "c1+c3", "mixed"]


@pytest.mark.parametrize("entry,kind,ats,bts,ots", VEC_ENTRIES, ids=[e[0] for e in VEC_ENTRIES])
def test_gemm_vec_edge(entry, kind, ats, bts, ots):
    seen = set()
    for at, bt, ot in combos(ats, bts, ots):
        a, b = line_operands(at, bt, 16, NC * NC)

        def run_check(cols, *act):
            seen.update(np.unique(check(entry, a, b, ot, *cols[:3], *act)).tolist())

        for which in COEF_SETS:
            cols = coef_cols(NC * NC, which, kind)
            run_check(cols, gq.kQdqActNone, 0.0, 0.0)
            run_check(cols, gq.kQdqActLrelu, 0.1015625, -3.59375)
        base = coef_cols(NC * NC, "c0", kind)
        acts = [gq.kQdqActClip, gq.kQdqActLrelu] + ([gq.kQdqActGelu] if entry in GELU else [])
        for act in acts:
            for i, a0 in enumerate(ed.COEFS):
                run_check(base, act, a0, ed.COEFS[(5 * i + 2) % NC])
    assert len(seen) > 2        # the outputs do not collapse to 0 and the two limits


@pytest.mark.parametrize("at,bt,ot", [("i8", "u8", "i8"), ("u8", "i8", "u8")])
def test_gemm_spec_edge(at, bt, ot):
    a, b = line_operands(at, bt, 16, NC * NC)
    for which in COEF_SETS:                          # c1+c3: ordinary c0 / c2
        c0, _, c2, _ = coef_cols(NC * NC, which, gm.I8)
        for scale in (*ed.COEFS, 0.25, -0.5):
            check("npu_gemm_a8w8_spec", a, b, ot, c0, c2, scale)


SCALAR_EDGE = ([(e[0], *t) for e in SCALAR_ENTRIES for t in combos(*e[2:])]
               + [(e, t, t, t) for e in INT16X16 for t in ("i16", "u16")])


@pytest.mark.parametrize("entry,at,bt,ot", SCALAR_EDGE)
def test_gemm_scalar_edge(entry, at, bt, ot):
    a, b = line_operands(at, bt, 16, 16)
    none = (gq.kQdqActNone, 0.0, 0.0)
    acts = [act_words(1, ot), (gq.kQdqActLrelu, NAN, -3.5), (gq.kQdqActLrelu, 0.1015625, -INF)]
    for i, c in enumerate(word_sets(-12.5, -2.5e-5, 1.5e-4, -3.5e-4)):
        for act in (none, acts[i % 3]) if has_act(entry) else ((),):
            check(entry, a, b, ot, *c, *act)


@pytest.mark.parametrize("entry", HYBRID)
@pytest.mark.parametrize("at", ["i16", "u16"])
def test_gemm_hybrid_edge(entry, at):
    n = NC * NC
    a, b = line_operands(at, "i8", 16, n)
    for which in COEF_SETS:
        c0_a, c1, c2, c3 = coef_cols(n, which, gm.I16_JOIN)
        c0_b = np.roll(c0_a, 7) if which != "c1+c3" else c3
        for act in [(gq.kQdqActNone, 0.0, 0.0), (gq.kQdqActClip, NAN, 1000.5),
                    (gq.kQdqActClip, -3.5, INF), (gq.kQdqActLrelu, INF, -INF),
                    (gq.kQdqActLrelu, -0.0, NAN)]:
            for cols in (n // 3, n):
                check(entry, a, b, "i16", I64(cols), c0_a, c0_b, c1, c2, *act)


@pytest.mark.parametrize("kpass", [0, 1])
def test_gemm_add_a8w8_edge(kpass):
    a, b = line_operands("u8", "i8", 16, NC * NC)
    ifm3 = ed.edge("u8", (16, NC * NC))
    sets = word_sets(1.0, 0.75, -96.0)
    for which in ["c0", *COEF_SETS]:
        cols = coef_cols(NC * NC, which, gm.I8)[:3]
        for add in (sets if which == "c0" else sets[::5]):
            check_add_a8w8(a, b, ifm3, *cols, *add, kpass)


def test_gemm_add_a16w8_edge():
    a, b = line_operands("u16", "i8", 16, NC * NC)
    res = ed.edge("u16", (16, NC * NC))
    sets = word_sets(1.0, 0.5, -512.5)
    for which in ["c0", *COEF_SETS]:
        cols = coef_cols(NC * NC, which, gm.I16_EXACT)[:3]
        for add in (sets if which == "c0" else sets[::5]):
            check_add_a16w8(a, b, res, *cols, *add)


WRAP_K = 2**17 + 2**12  # 127 * 127 * WRAP_K exceeds 2^31


def test_gemm_accumulator_wraps():
    """Product sums past 2^31 wrap in the 32-bit accumulators (one entry per operand split)."""
    top, zero, none = ed.CLASSES.index("max"), np.zeros(16, f32), (gq.kQdqActNone, 0.0, 0.0)
    c2 = np.full(16, 2.0**-24, f32)
    for entry, at, bt, *words in (
            ("npu_gemm_a8w8", "u8", "i8", zero, None, c2),
            ("npu_gemm_a16w8", "u16", "i8", zero, None, c2),
            (HYBRID[0], "i16", "i8", I64(8), zero, zero, zero, c2),
            (INT16X16[0], "i16", "i16", 0.0, 0.0, 2.0**-32, 0.0)):
        a, b = line_operands(at, bt, WRAP_K, 16)
        assert (a[top].astype(np.int64) & 255) @ (b[:, top].astype(np.int64) & 255) >= 2**31
        check(entry, a, b, at, *words, *none)


def _bad_vec(entry, at, bt, ot, **kw):
    """Argument sets of a per-column entry, each with one invalid argument."""
    m, k, n = 4, 8, 4
    a, b = gemm_operands(at, bt, m, k, n)
    c = np.ones(n, f32)
    ok = dict(at=at, bt=STORE.get(bt, bt), ot=ot, m=m, c0=c, c2=c, act=gq.kQdqActNone)
    bad = [dict(at="i32"), dict(bt="i16"), dict(ot="i16" if ot in ("i8", "u8") else "i8"),
           dict(m=-1), dict(c0=None), dict(c2=None), dict(act=gq.kQdqActPrelu), dict(act=1),
           dict(act=2), dict(act=8), dict(act=106)]
    if entry not in GELU:
        bad.append(dict(act=gq.kQdqActGelu))
    for d in bad:
        p = {**ok, **d}
        at_ = NPU_I32 if p["at"] == "i32" else T[p["at"]][0]
        yield (entry, a, at_, b, T[p["bt"]][0], OUT, T[p["ot"]][0], I64(p["m"]), I64(k), I64(n),
               p["c0"], c, p["c2"], p["act"], 0.0, 0.0), m * n * 2


def test_bad_args():
    for entry, kind, ats, bts, ots in VEC_ENTRIES:
        for args, nb in _bad_vec(entry, ats[0], bts[0], ots[0]):
            assert rejected(*args, nbytes=nb), (entry, args[2:])
        assert raw_rc(entry, None, T[ats[0]][0], None, T[STORE.get(bts[0], bts[0])][0], None,
                      T[ots[0]][0], I64(4), I64(8), I64(4), None, None, None, 0, 0.0, 0.0) == -1
    for entry, kind, ats, bts, ots in SCALAR_ENTRIES:
        a, b = gemm_operands(ats[0], bts[0], 4, 8, 4)
        tail = (gq.kQdqActNone, 0.0, 0.0) if has_act(entry) else ()
        good = [T[ats[0]][0], T[bts[0]][0], T[ots[0]][0], I64(4)]
        bad = [[NPU_I32] + good[1:], good[:1] + [T["i16"][0]] + good[2:],
               good[:2] + [T["i16" if ots[0] in ("i8", "u8") else "i8"][0], good[3]],
               good[:3] + [I64(-1)]]
        if has_act(entry):
            for act in (gq.kQdqActGelu, gq.kQdqActPrelu, 1):
                assert rejected(entry, a, good[0], b, good[1], OUT, good[2], good[3], I64(8),
                                I64(4), 0.0, 0.0, 1.0, 0.0, act, 0.0, 0.0, nbytes=64)
        for at_, bt_, ot_, m_ in bad:
            assert rejected(entry, a, at_, b, bt_, OUT, ot_, m_, I64(8), I64(4), 0.0, 0.0, 1.0, 0.0,
                            *tail, nbytes=64), (entry, at_, bt_, ot_)
        assert raw_rc(entry, None, good[0], None, good[1], None, good[2], I64(4), I64(8), I64(4),
                      0.0, 0.0, 1.0, 0.0, *tail) == -1
    # spec: types, sizes, null pointers
    a, b, c = rnd("i8", (4, 8)), rnd("i8", (8, 4)), np.ones(4, f32)
    ok = dict(a=a, at=NPU_I8, b=b, bt=NPU_I8, out=a, ot=NPU_I8, m=I64(4), k=I64(8), n=I64(4),
              c0=c, c2=c, s=0.5)
    for d in (dict(at=NPU_I16), dict(bt=NPU_I16), dict(ot=NPU_I16), dict(m=I64(-1)),
              dict(n=I64(-1)), dict(k=I64(0)), dict(a=None), dict(b=None), dict(out=None),
              dict(c0=None), dict(c2=None), dict(m=I64(0), c0=None), dict(m=I64(BIG), n=I64(BIG))):
        assert raw_rc("npu_gemm_a8w8_spec", *{**ok, **d}.values()) == -1, d
    for d in (dict(m=I64(0)), dict(n=I64(0))):
        assert raw_rc("npu_gemm_a8w8_spec", *{**ok, **d}.values()) == 0, d
    # hybrid: mode_a_cols outside [0, N], null c0_b / c1, GELU
    a, b = gemm_operands("i16", "i8", 4, 8, 4)
    c = np.ones(4, f32)
    for entry in HYBRID:
        for cols, c0b, c1, act in ((5, c, c, 0), (-1, c, c, 0), (2, None, c, 0), (2, c, None, 0),
                                   (2, c, c, gq.kQdqActGelu)):
            assert rejected(entry, a, NPU_I16, b, NPU_I8, OUT, NPU_I16, I64(4), I64(8), I64(4),
                            I64(cols), c, c0b, c1, c, act, 0.0, 0.0, nbytes=32)
        assert rejected(entry, a, NPU_I16, b, NPU_I16, OUT, NPU_I16, I64(4), I64(8), I64(4),
                        I64(2), c, c, c, c, 0, 0.0, 0.0, nbytes=32)
    # int16 x int16: 8-bit operand, GELU
    a16, b16 = rnd("i16", (4, 8)), rnd("i16", (8, 4))
    for entry in INT16X16:
        for bt, act in ((NPU_I8, 0), (NPU_I16, gq.kQdqActGelu), (NPU_I16, gq.kQdqActPrelu)):
            assert rejected(entry, a16, NPU_I16, b16, bt, OUT, NPU_I16, I64(4), I64(8), I64(4), 0.0,
                            0.0, 1.0, 0.0, act, 0.0, 0.0, nbytes=32)
    # gemm + add: 16-bit addend, kpass 2, null c2; a16w8 add: zero size, null residual
    a8, b8, i3 = rnd("u8", (4, 8)), rnd("i8", (8, 4)), rnd("u8", (4, 4))
    for it3, kp, c2 in ((NPU_U16, 0, c), (NPU_U8, 2, c), (NPU_U8, 0, None)):
        assert rejected("npu_qdq_gemm_add_a8w8", a8, NPU_U8, b8, NPU_I8, i3, it3, OUT, NPU_U8,
                        I64(4), I64(8), I64(4), c, None, c2, 1.0, 1.0, 0.0, kp, nbytes=16)
    au, res = rnd("u16", (4, 8)), rnd("u16", (4, 4))
    assert rejected("npu_gemm_add_a16w8", au, b8, res, OUT, I64(4), I64(0), I64(4), c, None, c,
                    1.0, 1.0, 0.0, nbytes=32)
    assert raw_rc("npu_gemm_add_a16w8", None, None, None, None, I64(4), I64(8), I64(4), None, None,
                  None, 1.0, 1.0, 0.0) == -1
    _empty_work()


BIG = 2**32  # BIG * BIG wraps to 0 in int64


def _empty_work():
    """M or N = 0 is an empty output: 0 without a launch once every other argument is valid;
    null required pointers, K = 0 and an M * N past int64 are rejected."""
    p, c = np.zeros(64, np.uint8), np.ones(4, f32)
    for entry, kind, ats, bts, ots in VEC_ENTRIES:
        tys = (T[ats[0]][0], T[STORE.get(bts[0], bts[0])][0], T[ots[0]][0])
        for m, k, n in ((0, 8, 4), (4, 8, 0)):
            assert raw_rc(entry, p, tys[0], p, tys[1], p, tys[2], I64(m), I64(k), I64(n), c, None,
                          c, 0, 0.0, 0.0) == 0, entry
        assert raw_rc(entry, p, tys[0], p, tys[1], None, tys[2], I64(0), I64(8), I64(4), c, None, c,
                      0, 0.0, 0.0) == -1, entry
        assert raw_rc(entry, p, tys[0], p, tys[1], p, tys[2], I64(0), I64(8), I64(4), None, None, c,
                      0, 0.0, 0.0) == -1, entry
        assert raw_rc(entry, p, tys[0], p, tys[1], p, tys[2], I64(0), I64(0), I64(4), c, None, c,
                      0, 0.0, 0.0) == -1, entry
        assert raw_rc(entry, p, tys[0], p, tys[1], p, tys[2], I64(BIG), I64(8), I64(BIG), c,
                      None, c, 0, 0.0, 0.0) == -1, entry
    for entry, kind, ats, bts, ots in SCALAR_ENTRIES:
        tail = (gq.kQdqActNone, 0.0, 0.0) if has_act(entry) else ()
        tys = (T[ats[0]][0], T[bts[0]][0], T[ots[0]][0])
        assert raw_rc(entry, p, tys[0], p, tys[1], p, tys[2], I64(0), I64(8), I64(4), 0.0, 0.0, 1.0,
                      0.0, *tail) == 0, entry
        assert raw_rc(entry, None, tys[0], p, tys[1], p, tys[2], I64(0), I64(8), I64(4), 0.0, 0.0,
                      1.0, 0.0, *tail) == -1, entry
        assert raw_rc(entry, p, tys[0], p, tys[1], p, tys[2], I64(BIG), I64(8), I64(BIG), 0.0, 0.0,
                      1.0, 0.0, *tail) == -1, entry
    for entry in HYBRID:
        assert raw_rc(entry, p, NPU_I16, p, NPU_I8, p, NPU_I16, I64(0), I64(8), I64(4), I64(2), c,
                      c, c, c, 0, 0.0, 0.0) == 0
        assert raw_rc(entry, p, NPU_I16, p, NPU_I8, p, NPU_I16, I64(0), I64(8), I64(4), I64(2), c,
                      None, c, c, 0, 0.0, 0.0) == -1
        assert raw_rc(entry, p, NPU_I16, p, NPU_I8, p, NPU_I16, I64(BIG), I64(8), I64(BIG), I64(2),
                      c, c, c, c, 0, 0.0, 0.0) == -1
    for entry in INT16X16:
        assert raw_rc(entry, p, NPU_I16, p, NPU_I16, p, NPU_I16, I64(BIG), I64(8), I64(BIG), 0.0,
                      0.0, 1.0, 0.0, 0, 0.0, 0.0) == -1
        assert raw_rc(entry, p, NPU_I16, p, NPU_I16, p, NPU_I16, I64(4), I64(8), I64(0), 0.0, 0.0,
                      1.0, 0.0, 0, 0.0, 0.0) == 0
    assert raw_rc("npu_qdq_gemm_add_a8w8", p, NPU_U8, p, NPU_I8, p, NPU_U8, p, NPU_U8, I64(0),
                  I64(8), I64(4), c, None, c, 1.0, 1.0, 0.0, 0) == 0
    assert raw_rc("npu_qdq_gemm_add_a8w8", p, NPU_U8, p, NPU_I8, None, NPU_U8, p, NPU_U8, I64(0),
                  I64(8), I64(4), c, None, c, 1.0, 1.0, 0.0, 0) == -1
    assert raw_rc("npu_gemm_add_a16w8", p, p, p, p, I64(4), I64(8), I64(0), c, None, c, 1.0, 1.0,
                  0.0) == 0
    assert raw_rc("npu_gemm_add_a16w8", p, p, None, p, I64(4), I64(8), I64(0), c, None, c, 1.0,
                  1.0, 0.0) == -1
    assert raw_rc("npu_gemm_add_a16w8", p, p, p, p, I64(-1), I64(8), I64(4), c, None, c, 1.0, 1.0,
                  0.0) == -1
    assert raw_rc("npu_gemm_add_a16w8", p, p, p, p, I64(BIG), I64(8), I64(BIG), c, None, c, 1.0,
                  1.0, 0.0) == -1
    assert raw_rc("npu_qdq_gemm_add_a8w8", p, NPU_U8, p, NPU_I8, p, NPU_U8, p, NPU_U8, I64(BIG),
                  I64(8), I64(BIG), c, None, c, 1.0, 1.0, 0.0, 0) == -1

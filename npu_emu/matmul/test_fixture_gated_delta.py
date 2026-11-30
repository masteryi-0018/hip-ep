# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""The gated delta-rule step entries against the reference models of the model repository. Those
compute the step in float64, not the kernel's bits: the entries are held to the tolerances of the
kernel's own regression, and to the numpy reference bit for bit."""

import numpy as np
import pytest

import fixture as fm
import golden_gated_delta as gd
from npu import I64, OUT, OUT2, callx

DIRS = ["gated_delta_rule_step_wrapper", "gated_delta_rule_step_fused_wrapper"]
HOOKS = {"GatedDeltaRuleStep*": ("compute_bit_exact",)}
D, VB = gd.D, 32   # head size, value columns of a unit
STATE_REL_L2_MAX, STATE_ELEM_MAX = 2e-6, 1e-5


def extract(d, seen):
    """Operands of all heads; the units (head * 4 + column block) of the call and their float64
    state blocks and outputs."""
    s = fm.last(seen)
    data, bits = s.data, fm.bf16_bits
    out = dict(a=data["A"], dt=data["dt"], state=data["S"], units=np.asarray(data["units"]),
               st_ref=data["st_ref"], o_ref=data["o_ref"],
               ints=np.array([s.k_heads, s.v_heads, int(s.qk_l2norm)]),
               mult=np.array([s.q_multiplier, s.k_multiplier, s.qk_norm_epsilon], np.float32))
    if "rows" not in data:
        return dict(out, qk=bits(data["qk"]), v=bits(data["v"]),
                    ba=bits(np.concatenate([data["b"], data["a"]])))
    chan = (4, -1, D)
    return dict(out, rows=bits(np.stack(data["rows"])).reshape(chan),
                taps=bits(data["taps"]).reshape(chan), terms=bits(data["terms"]),
                z=bits(data["zrow"]).reshape(-1, D), w=bits(data["wnorm"]),
                norm_eps=np.float32(s.norm_epsilon))


def units_of(x, units):
    """The 32-column blocks of the units: x is heads x ... x D."""
    return np.stack([x[u // 4][..., u % 4 * VB:(u % 4 + 1) * VB] for u in units])


@pytest.mark.parametrize("d,case", fm.cases(DIRS, __file__))
def test_fixture(d, case):
    z = fm.load(case)
    hk, hv, l2 = (int(v) for v in z["ints"])
    q, k, eps = (float(v) for v in z["mult"])
    tail = (z["a"], z["dt"], z["state"])
    fused = "rows" in z
    if fused:
        ops, ne = (z["rows"], z["taps"], z["terms"], z["z"], z["w"], *tail), float(z["norm_eps"])
        want = gd.gated_delta_rule_step_fused(*ops, q, k, l2, eps, ne)
        got = callx("npu_gated_delta_rule_step_fused", *ops, OUT, OUT2, I64(hk), I64(hv),
                    I64(len(z["terms"])), q, k, l2, eps, ne, outs=[z["state"].nbytes, 2 * hv * D])
    else:
        ops = (z["qk"], z["v"], z["ba"], *tail)
        want = gd.gated_delta_rule_step(*ops, q, k, l2, eps)
        got = callx("npu_gated_delta_rule_step", *ops, OUT, OUT2, I64(hk), I64(hv), q, k, l2, eps,
                    outs=[z["state"].nbytes, 2 * hv * D])
    for g, w in zip(got, want):
        fm.assert_bytes(g, w)

    st = units_of(got[0].view(np.float32).reshape(hv, D, D), z["units"]).astype(np.float64)
    ref = z["st_ref"]
    assert np.linalg.norm(st - ref) <= STATE_REL_L2_MAX * np.linalg.norm(ref)
    assert np.abs(st - ref).max() <= STATE_ELEM_MAX * np.abs(ref).max()
    o = units_of(gd.bf16_to_f32(got[1].view(np.uint16)).reshape(hv, D), z["units"])
    gold = gd.bf16_to_f32(gd.f32_to_bf16(z["o_ref"].astype(np.float32))).astype(np.float64)
    err = np.abs(o - gold)
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(gold), 1e-38))) - 7)
    assert not ((err > ulp) & (err > 1e-6 * np.abs(gold).max())).any()

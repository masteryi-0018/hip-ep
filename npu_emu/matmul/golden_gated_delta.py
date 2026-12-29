# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for the gated delta-rule recurrence step and its fused form."""

import numpy as np

from golden_bits import bits_f32, f32_bits
from golden_float_cvt import bf16_to_f32, f32_to_bf16
from golden_mac import add_q, fma_q, msc_q, mul_q, sub_q, vaddr_f32_reduce
from golden_minmax import vmax, vmin
from golden_nlf import hw_invsqrt_f32

F32 = np.float32
D = 128
LOG2E = F32(1.44269504)
EXP2_C = [F32(v) for v in (1.0, 6.93147182e-01, 2.40226507e-01, 5.55041087e-02, 9.61812911e-03,
                           1.33335581e-03, 1.54035304e-04, 1.52527338e-05, 1.32154867e-06)]
ATANH_C = [F32(2) / F32(k) for k in (1, 3, 5, 7, 9, 11, 13)]


def _int_bits(v):
    """fp32 values from integers modulo 2^32."""
    return bits_f32((v & 0xFFFFFFFF).astype(np.uint32))


def _poly(x, c):
    p = np.full(np.shape(x), c[-1], F32)
    for ck in c[-2::-1]:
        p = fma_q(p, x, ck)
    return p


def _exp2(t):
    """2^t: t = n + r, a degree-8 polynomial in r times the fp32 of exponent n."""
    big = add_q(t, F32(12582912))
    r = sub_q(t, sub_q(big, F32(12582912)))
    n = f32_bits(big).astype(np.int64) - 0x4B400000
    return mul_q(_poly(r, EXP2_C), _int_bits((n + 127) << 23))


def _recip(d):
    """1 / d: an estimate from the bits and three Newton steps."""
    x = _int_bits(0x7EF311C3 - f32_bits(d).astype(np.int64))
    for _ in range(3):
        x = mul_q(x, msc_q(d, x, F32(2)))
    return x


def _rsqrt(t):
    """1 / sqrt(t): the hardware estimate and one Newton step."""
    y = hw_invsqrt_f32(t)
    return mul_q(y, sub_q(F32(1.5), mul_q(mul_q(mul_q(F32(0.5), t), y), y)))


def _sigmoid(x):
    t = vmax(vmin(mul_q(x, -LOG2E), F32(126)), F32(-126))
    return _recip(add_q(_exp2(t), F32(1)))


def _decay(x, a):
    """exp(a * softplus(x)), softplus(x) = max(x, 0) + 2 atanh(y / (2 + y)), y = exp(-|x|)."""
    y = _exp2(vmax(mul_q(np.abs(x), -LOG2E), F32(-126)))
    s = mul_q(y, _recip(add_q(y, F32(2))))
    sp = add_q(vmax(x, F32(0)), mul_q(_poly(mul_q(s, s), ATANH_C), s))
    return _exp2(vmax(vmin(mul_q(sp, mul_q(a, LOG2E)), F32(0)), F32(-126)))


def _dot(x, y):
    """Dot product over the last axis (128): 32 fused lanes and their vector reduce-add."""
    acc = np.zeros(x.shape[:-1] + (32,), F32)
    for c in range(0, D, 32):
        acc = fma_q(x[..., c:c + 32], y[..., c:c + 32], acc)
    return vaddr_f32_reduce(acc)[..., None]


def _eps(e):
    e = np.asarray(e, F32)
    return F32(1e-6) if f32_bits(e) == 0 else e


def _step(q, k, v, ba, decay_a, dt_bias, state, q_mult, k_mult, l2norm, qk_eps):
    """fp32 q, k: Hk x 128, v: Hv x 128; ba: T x 2 Hv bf16 codes. Returns the state and the fp32
    outputs."""
    hv = v.shape[0]
    rep = hv // q.shape[0]

    def scale(x, m):
        m = F32(m)
        return mul_q(x, mul_q(m, _rsqrt(add_q(_dot(x, x), _eps(qk_eps)))) if l2norm else m)
    q, k = scale(q, q_mult), scale(k, k_mult)
    kq = np.repeat(_dot(q, k), rep, 0)
    q, k = np.repeat(q, rep, 0), np.repeat(k, rep, 0)
    s = np.zeros(2 * hv, F32)
    for row in bf16_to_f32(ba):
        s = add_q(s, row)
    beta = _sigmoid(s[:hv])[:, None]
    decay = _decay(add_q(s[hv:], dt_bias), np.asarray(decay_a, F32))[:, None]
    sums = []
    for x in (k, q):
        acc = [np.zeros((hv, D), F32) for _ in range(2)]
        for r in range(D):
            acc[r & 1] = fma_q(state[:, r], x[:, r:r + 1], acc[r & 1])
        sums.append(add_q(*acc))
    d = mul_q(sub_q(v, mul_q(sums[0], decay)), beta)
    o = fma_q(d, kq, mul_q(sums[1], decay))
    return fma_q(d[:, None], k[:, :, None], mul_q(state, decay[:, None])), o


def gated_delta_rule_step(qk, v, ba, decay_a, dt_bias, state, q_mult, k_mult, l2norm, qk_eps):
    """qk: 2 Hk x 128, v: Hv x 128, ba: 2 Hv, all bf16 codes; state Hv x 128 x 128 fp32. Returns
    the new state and the outputs (Hv x 128 bf16 codes)."""
    hk = qk.shape[0] // 2
    x = bf16_to_f32(qk)
    s, o = _step(x[:hk], x[hk:], bf16_to_f32(v), ba.reshape(1, -1), decay_a, dt_bias, state, q_mult,
                 k_mult, l2norm, qk_eps)
    return s, f32_to_bf16(o)


def gated_delta_rule_step_fused(rows, taps, terms, z, w, decay_a, dt_bias, state, q_mult, k_mult,
                                l2norm, qk_eps, norm_eps):
    """rows, taps: 4 x (2 Hk + Hv) x 128, terms: T x 2 Hv, z: Hv x 128, w: 128, bf16 codes."""
    hv = z.shape[0]
    hk = (rows.shape[1] - hv) // 2
    x, t = bf16_to_f32(rows), bf16_to_f32(taps)
    c = mul_q(x[3], t[3])
    for i in range(3):
        c = fma_q(x[i], t[i], c)
    c = mul_q(c, _sigmoid(c))
    s, o = _step(c[:hk], c[hk:2 * hk], c[2 * hk:], terms, decay_a, dt_bias, state, q_mult, k_mult,
                 l2norm, qk_eps)
    inv = _rsqrt(add_q(mul_q(_dot(o, o), F32(1 / D)), _eps(norm_eps)))
    return s, f32_to_bf16(mul_q(mul_q(mul_q(o, inv), bf16_to_f32(w)), bf16_to_f32(z)))

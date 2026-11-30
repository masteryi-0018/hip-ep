# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for reduction/groupnorm.h (group norm and instance norm)."""

from functools import reduce

import numpy as np

from golden_act import hw_silu_f32
from golden_float_cvt import kFtzIn, round_float, scalar_cast, store_float
from golden_int_round import Rnd
from golden_mac import add_q, fma_q, msc_q, mul_q, negmul_q, vaddr_f32_reduce
from golden_minmax import vmax
from golden_mmac import load_any, mmac_add_bf16
from golden_nlf import hw_inv_f32, hw_invsqrt_f32
from golden_quant import dequant, dq_offset, quant

f32 = np.float32
EPS = f32(1e-5)


def ct_of(io):
    """Compute type of the float norms: fp8 stays in fp32 and is narrowed once."""
    return "f32" if io == "fp8" else io


def dq(q, sc, zp, ct):
    """ct(dequant(q, sc, dq_offset(zp, sc))) with q exact."""
    return round_float(dequant(np.asarray(q, np.int64), f32(sc), dq_offset(zp, f32(sc))), ct)


def add2(p, q):
    """Pairs of sums (of x, of x^2) added."""
    return add_q(p[0], q[0]), add_q(p[1], q[1])


def mmac_add_channels(acc, x):
    """mmac_add_bf16 of x (..., C): the MMAC multiplies 32 channels by a row of the identity matrix,
    and 0 * inf or NaN * 0 of another channel gives a NaN."""
    bad = ~np.isfinite(x)
    bad = np.pad(bad, [(0, 0)] * (x.ndim - 1) + [(0, -x.shape[-1] % 32)])
    n = bad.reshape(*x.shape[:-1], -1, 32).sum(-1).repeat(32, -1)
    others = (n - bad)[..., :x.shape[-1]] > 0
    return np.where(others, np.uint32(0x7F800001).view(f32), mmac_add_bf16(acc, x))


def accumulate(acc, x, add=add_q):
    """acc + (x, x^2), the x sum by add: add_q, or an MMAC."""
    return add(acc[0], x), fma_q(x, x, acc[1])


def cascade(ncol, nrow, leaf):
    """The cells leaf(c, k) of a grid of columns x rows: the rows of a column from last to
    first, then the columns in order."""
    cols = [reduce(lambda r, k: add2(leaf(c, k), r), range(nrow - 2, -1, -1), leaf(c, nrow - 1))
            for c in range(ncol)]
    return reduce(lambda tot, r: add2(r, tot), cols)


def split_grid(split_mode):
    """(columns, rows) of the statistics grid."""
    return {0: (3, 4), 1: (1, 4), 2: (1, 2), 3: (3, 1), -1: (1, 1)}[split_mode]


def block_stats(blocks, ncol, nrow, cell, add=add_q):
    """(S, S2) per channel of blocks [n][pixels][C]: two accumulators (even / odd pixels) per
    block; cell(c, k): the block indices of a grid cell, summed as (s + even) + odd."""
    zero = (np.zeros(blocks[:, 0].shape, f32),) * 2
    acc = [zero, zero]
    for i in range(blocks.shape[1]):
        acc[i & 1] = accumulate(acc[i & 1], blocks[:, i], add)

    def tile(c, k):
        return reduce(add2, [(a[q], a2[q]) for q in cell(c, k) for a, a2 in acc],
                      (f32(0), f32(0)))
    return cascade(ncol, nrow, tile)


def in_sd_stats(X, split_mode, sv_hw, add=add_q):
    """X (hw, C) -> (S, S2) in the order of split_mode: a column is a run of chunks of sv_hw,
    its rows take them in turn. add: the addition of the x sums."""
    blocks = X.reshape(-1, sv_hw, X.shape[1])
    ncol, nrow = split_grid(split_mode)
    per = len(blocks) // ncol
    return block_stats(blocks, ncol, nrow, lambda c, k: range(c * per + k, (c + 1) * per, nrow),
                       add)


def norm_coeffs(S, S2, N, eps=EPS):
    """(inv_std, -mu*inv_std)."""
    inv_s = hw_inv_f32(np.array([N], f32))[0]
    mu = mul_q(S, inv_s)
    var = msc_q(mu, mu, fma_q(S2, inv_s, eps))
    inv_std = hw_invsqrt_f32(var)
    return inv_std, negmul_q(mu, inv_std)


def fold(inv_std, m, alpha, beta):
    return mul_q(inv_std, alpha), fma_q(m, alpha, beta)


def coeffs(S, S2, N, alpha, beta, amad_ops=None):
    """Folded scale and offset per channel; amad_ops = (act, const, add2) as fp32."""
    A, B = fold(*norm_coeffs(S, S2, N), alpha, beta)
    if amad_ops is None:
        return A, B
    act, cst, add2_ = amad_ops
    add1 = add_q(act, cst)
    return mul_q(A, add1), fma_q(B, add1, add2_)


def dq_amad(amad_ops, dq2, ct):
    """The quantized add_mul_add operands (act_q, const, add2_q) as fp32, dq2 = (scale, zp)."""
    if amad_ops is None:
        return None
    act, cst, a2 = amad_ops
    return dq(act, *dq2, ct), cst, dq(a2, *dq2, ct)


def post_act(y, act, slope, t):
    """Activation on a value of type t."""
    if act == 1:
        return vmax(y, f32(0))
    if act == 3:
        return vmax(y, round_float(mul_q(y, scalar_cast(slope, t)), t))
    return y


def _in_bf16(x_bits, io, alpha, beta, split_mode, sv_hw, N, act, slope, amad_ops=None):
    """Float instance norm -> output bits; amad_ops = (act, const, add2) as fp32."""
    X, ct = load_any(x_bits, io), ct_of(io)
    add = mmac_add_bf16 if io == "fp8" else add_q
    A, B = coeffs(*in_sd_stats(X, split_mode, sv_hw, add), N, alpha, beta, amad_ops)
    return store_float(post_act(round_float(fma_q(X, A, B), ct), act, slope, ct), io)


def in_qdq_tail(X, A, B, ct, io, act, slope, q_sc, q_zp, q2=None):
    y = round_float(fma_q(X, A, B), ct)
    if q2 is not None:
        return quant(y, q_sc, q_zp, io), quant(post_act(y, act, slope, ct), q2[0], q2[1], io)
    return quant(post_act(y, act, slope, ct), q_sc, q_zp, io)


def _in_qdq(q, io, alpha, beta, ct, split_mode, sv_hw, N, dq_sc, dq_zp, q_sc,
            q_zp, act, slope, amad_ops=None, dq2=None, q2=None):
    """Quantized instance norm; amad_ops = (act_q, const, add2_q), dq2 = (scale, zp)."""
    X = dq(q, dq_sc, dq_zp, ct)
    add = mmac_add_channels if ct == "bf16" else add_q
    A, B = coeffs(*in_sd_stats(X, split_mode, sv_hw, add), N, alpha, beta,
                  dq_amad(amad_ops, dq2, ct))
    return in_qdq_tail(X, A, B, ct, io, act, slope, q_sc, q_zp, q2)


def _stream_coeffs(X):
    """Even / odd row accumulators -> (inv_std, -mu*inv_std)."""
    acc = (np.zeros((2, X.shape[1]), f32),) * 2
    for i in range(0, X.shape[0], 2):
        acc = accumulate(acc, X[i:i + 2])
    return norm_coeffs(*add2(*zip(*acc)), X.shape[0])


def _stream_norm(X, alpha, beta):
    inv_std, m = _stream_coeffs(X)
    return fma_q(fma_q(X, round_float(inv_std, "bf16"), m), alpha, beta)


def instance_norm_stream_bf16(x_bits, alpha, beta):
    """alpha / beta: fp32 values."""
    return store_float(_stream_norm(load_any(x_bits, "bf16"), alpha, beta), "bf16")


def qdq_instance_norm_stream(q, io, alpha, beta, dq_sc, q_sc, dq_offset, q_zp, relu_alpha):
    X = round_float(dequant(np.asarray(q, np.int64), f32(dq_sc), f32(dq_offset)), "bf16")
    t1 = _stream_norm(X, alpha, beta)
    return quant(vmax(t1, mul_q(t1, f32(relu_alpha))), q_sc, q_zp, io)


def _gn_chunk_sums(X, sv):
    """X (G, l) -> the sums (S, S2) of its chunks of sv elements, (G, l // sv) each."""
    Xr = X.reshape(X.shape[0], -1, 2, sv // 64, 32)
    acc = (np.zeros(Xr[..., 0, :].shape, f32),) * 2
    for i in range(sv // 64):
        acc = accumulate(acc, Xr[..., i, :])
    return tuple(vaddr_f32_reduce(add_q(a[..., 0, :], a[..., 1, :])) for a in acc)


def _gn_stats(X, sv, split_mode, per_step):
    """Group sums (S, S2) of X (G, l). Cell (c, k) takes chunk c * per + j * nrow + k at step j;
    per_step: the grid is combined at every step and added to the running sum, else each cell
    first sums its chunks."""
    S, S2 = _gn_chunk_sums(X, sv)
    ncol, nrow = split_grid(split_mode)
    per = S.shape[1] // ncol
    zero = (np.zeros(len(X), f32),) * 2

    def chunks(c, k, steps):
        return [(S[:, q], S2[:, q]) for q in (c * per + j * nrow + k for j in steps)]
    if per_step:
        return reduce(add2, [cascade(ncol, nrow, lambda c, k: chunks(c, k, [j])[0])
                             for j in range(per // nrow)], zero)
    return cascade(ncol, nrow, lambda c, k: reduce(add2, chunks(c, k, range(per // nrow)), zero))


def _per_element(v, cg, l):
    """Per-channel values (G * cg) for the l elements of each group."""
    return np.tile(v.reshape(-1, cg), (1, l // cg))


def _gn_unfolded(X, S, S2, N, eps, alpha, beta, cg, ct):
    """The normalization with inv_std rounded to ct, then alpha / beta."""
    inv_std, m = norm_coeffs(S, S2, N, f32(eps))
    t0 = fma_q(X, round_float(inv_std, ct)[:, None], m[:, None])
    return round_float(fma_q(t0, *(_per_element(v, cg, X.shape[1]) for v in (alpha, beta))), ct)


def _silu(y, act, ct, rnd):
    return round_float(hw_silu_f32(y), ct, rnd, kFtzIn) if act == 5 else y


# Models named after the entries: alpha / beta / add1_const are fp32 values; the add1_act / add2
# operands of the float entries too, those of the quantized entries are integers.

def instance_norm_sd_bf16(x_bits, io, alpha, beta, sv_hw, split_mode, spatial_size, act,
                          leakyRelu_alpha):
    return _in_bf16(x_bits, io, alpha, beta, split_mode, sv_hw, spatial_size, act,
                    leakyRelu_alpha)


instance_norm_sd_opt_stage2_ifm_bf16 = instance_norm_sd_bf16


def instance_norm_add_mul_add_sd_bf16(x_bits, io, alpha, beta, add1_act, add2, add1_const,
                                      sv_hw, split_mode, spatial_size, act, leakyRelu_alpha):
    return _in_bf16(x_bits, io, alpha, beta, split_mode, sv_hw, spatial_size, act,
                    leakyRelu_alpha, (add1_act, add1_const, add2))


instance_norm_add_mul_add_sd_opt_stage2_ifm_bf16 = instance_norm_add_mul_add_sd_bf16


def qdq_instance_norm_sd(q, io, alpha, beta, ct, sv_hw, split_mode, spatial_size, dq_zp, dq_sc,
                         q_zp, q_sc, act, leakyRelu_alpha):
    return _in_qdq(q, io, alpha, beta, ct, split_mode, sv_hw, spatial_size, dq_sc,
                   dq_zp, q_sc, q_zp, act, leakyRelu_alpha)


qdq_instance_norm_sd_opt_stage2_ifm = qdq_instance_norm_sd


def qdq_instance_norm_sd_opt_stage2_ifm_double_out(q, io, alpha, beta, ct, sv_hw, split_mode,
                                                   spatial_size, dq_zp, dq_sc,
                                                   q_zp, q_sc, q2_zp, q2_sc, act,
                                                   leakyRelu_alpha):
    """(ofm, ofm2)."""
    return _in_qdq(q, io, alpha, beta, ct, split_mode, sv_hw, spatial_size, dq_sc,
                   dq_zp, q_sc, q_zp, act, leakyRelu_alpha, q2=(q2_sc, q2_zp))


def qdq_instance_norm_add_mul_add_sd(q, io, alpha, beta, ct, add1_act, add2, add1_const, sv_hw,
                                     split_mode, spatial_size, dq_zp, dq_sc, q_zp,
                                     q_sc, dq2_zp, dq2_sc, act, leakyRelu_alpha):
    return _in_qdq(q, io, alpha, beta, ct, split_mode, sv_hw, spatial_size, dq_sc,
                   dq_zp, q_sc, q_zp, act, leakyRelu_alpha, amad_ops=(add1_act, add1_const, add2),
                   dq2=(dq2_sc, dq2_zp))


qdq_instance_norm_add_mul_add_sd_opt_stage2_ifm = qdq_instance_norm_add_mul_add_sd


def groupnorm_sd_bf16(x_bits, io, alpha, beta, cg, sv, div_factor, split_mode, epsilon, act):
    X, ct = load_any(x_bits, io), ct_of(io)
    y = _gn_unfolded(X, *_gn_stats(X, sv, split_mode, True), div_factor, epsilon, alpha, beta, cg,
                     ct)
    rnd = Rnd.kHalfAway if act == 5 else Rnd.kHalfEven
    return store_float(_silu(y, act, ct, rnd), io, rnd)


def qdq_groupnorm_sd(q, io, alpha, beta, ct, cg, sv, div_factor, split_mode, epsilon, dq_zp,
                     dq_sc, q_zp, q_sc, act):
    X = dq(q, dq_sc, dq_zp, ct)
    inv_std, m = norm_coeffs(*_gn_stats(X, sv, split_mode, False), div_factor, f32(epsilon))
    A, B = fold(np.repeat(inv_std, cg), np.repeat(m, cg), alpha, beta)
    y = round_float(fma_q(X, *(_per_element(v, cg, X.shape[1]) for v in (A, B))), ct)
    return quant(_silu(y, act, ct, Rnd.kHalfEven), q_sc, q_zp, io)


def qdq_groupnorm(q, io, alpha, beta, cg, sv, epsilon, dq_zp, dq_sc, q_zp, q_sc):
    """alpha / beta: fp32 values (bf16)."""
    X = dq(q, dq_sc, dq_zp, "bf16")
    y = _gn_unfolded(X, *_gn_stats(X, sv, -1, False), X.shape[1], epsilon, alpha, beta, cg, "bf16")
    return quant(y, q_sc, q_zp, io)


def qdq_ConvInstanceNormAddMulAdd_Stage2(q, io, S, S2, alpha, beta, ct, add1_act, add2,  # noqa: N802
                                         add1_const, spatial_size, dq_zp, dq_sc, q_zp, q_sc,
                                         dq2_zp, dq2_sc, act, leakyRelu_alpha):
    X = dq(q, dq_sc, dq_zp, ct)
    A, B = coeffs(S, S2, spatial_size, alpha, beta,
                  dq_amad((add1_act, add1_const, add2), (dq2_sc, dq2_zp), ct))
    return in_qdq_tail(X, A, B, ct, io, act, leakyRelu_alpha, q_sc, q_zp)

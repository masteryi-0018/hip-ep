/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Group norm and instance norm: partial sums, per-channel / per-group
 * coefficients, elementwise apply.
 */
#include <hip/hip_runtime.h>

#include "common/npu_emu.h"
#include "common/act.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/mmac.h"
#include "common/nlf.h"
#include "common/quant.h"
#include "reduction/groupnorm.h"
#include "reduction/groupnorm_device.h"

using namespace npu_emu;

namespace {

constexpr float kInEps = 1e-5f;  // instance-norm epsilon

// Input tensor: integers are dequantized, x = ct(dequant(q, sc, zpt)), floats read by load_any.
struct Src {
  const void* x;
  npu_dtype xt;
  npu_dtype ct;  // the type values are computed in (F32 for fp8 tensors)
  int64_t n;     // elements (fp8 row decode)
  float sc, zpt;
  int mmac;  // statistics: x sums in the matrix unit
};
constexpr int kMmacBlock = 32;  // channels one bf16 MMAC of the x sums reads together

__device__ inline float src_load(const Src& s, int64_t i) {
  if (is_small_int(s.xt))
    return round_float(dequant(load_int(s.x, s.xt, i), s.sc, s.zpt), s.ct, kHalfEven);
  return load_any(s.x, s.xt, i, s.n);
}

// Source of a float tensor, and of a quantized one.
Src float_src(const void* x, npu_dtype t, int64_t n) {
  return Src{x, t, t == NPU_FP8 ? NPU_F32 : t, n, 0.0f, 0.0f, t == NPU_FP8};
}
Src qdq_src(const void* x, npu_dtype t, npu_dtype ct, int64_t n, float sc, float zpt,
            bool mmac = false) {
  return Src{x, t, ct, n, sc, zpt, mmac};
}

// The sums of x and of x^2 of some elements, or a scale a and an offset b.
struct Pair {
  float a, b;
};
__device__ inline Pair add2(Pair p, Pair q) { return {add_q(p.a, q.a), add_q(p.b, q.b)}; }
// acc + (x, x^2), the x sum as an fp32 add or, with mmac, in the matrix unit.
__device__ inline Pair accumulate(Pair acc, float x, bool mmac = false) {
  return {mmac ? mmac_add_bf16(acc.a, x) : add_q(acc.a, x), fma_q(x, x, acc.b)};
}

// The cells leaf(c, k) of a grid of columns x rows: the rows of a column from last to first,
// then the columns in order.
template <typename F>
__device__ inline Pair cascade(int ncol, int nrow, F leaf) {
  Pair tot{};
  for (int c = 0; c < ncol; ++c) {
    Pair r = leaf(c, nrow - 1);
    for (int k = nrow - 2; k >= 0; --k) r = add2(leaf(c, k), r);
    tot = c == 0 ? r : add2(r, tot);
  }
  return tot;
}

// (inv_std, -mu * inv_std) of the sums s over N elements.
__device__ inline Pair norm_coeffs(Pair s, int64_t N, float eps, const NlfTables& t) {
  const float inv_s = hw_inv_f32(float(N), t.inv);
  const float mu = mul_q(s.a, inv_s);
  const float var = msc_q(mu, mu, fma_q(s.b, inv_s, eps));
  const float inv_std = hw_invsqrt_f32(var, t.isq);
  return {inv_std, negmul_q(mu, inv_std)};
}

// Whether some code of the integer source has no finite value (the values are monotonic).
__device__ inline bool can_overflow(const Src& s) {
  const bool sgn = s.xt == NPU_I8 || s.xt == NPU_I16;
  const int64_t top = is_i8(s.xt) ? 255 : 65535, lo = sgn ? -(top + 1) / 2 : 0;
  auto bad = [&](int64_t q) {
    return !isfinite(round_float(dequant(q, s.sc, s.zpt), s.ct, kHalfEven));
  };
  return bad(lo) || bad(lo + top);
}

// Partial sums of one block and channel: two accumulators (even / odd pixels in row-major order).
// The MMAC multiplies the 32 channels by a row of the identity matrix: 0 * inf and NaN * 0 of
// another channel give a NaN (the loads of fp8 spread it already).
__global__ void in_block_sums_kernel(int64_t n, Src s, int64_t C, Plan p, Pair* part) {
  NPU_TID;
  const int64_t blk = i / C, ch = i % C;
  const int64_t bh = blk / p.nbw, bw = blk % p.nbw;
  Pair acc[2] = {};
  const int64_t cnt = p.sv_h * p.sv_w, c0 = ch / kMmacBlock * kMmacBlock;
  const bool spread = s.mmac && is_small_int(s.xt) && can_overflow(s);
  for (int64_t k = 0; k < cnt; ++k) {
    const int64_t r = (bh * p.sv_h + k / p.sv_w) * p.W + bw * p.sv_w + k % p.sv_w;
    acc[k & 1] = accumulate(acc[k & 1], src_load(s, r * C + ch), s.mmac);
    for (int64_t j = c0; spread && j < c0 + kMmacBlock && j < C; ++j)
      if (j != ch && !isfinite(src_load(s, r * C + j))) acc[k & 1].a = bits_f32(0x7f800001u);
  }
  part[i * 2] = acc[0], part[i * 2 + 1] = acc[1];
}

// Where the per-channel statistics come from.
struct Stats {
  const Pair* part;  // block sums (Plan p), or null:
  const float* sum;  // given statistics
  const float* sumsq;
};

// Sum of cell (c, k): (s + acc_even) + acc_odd per block, over its steps.
__device__ inline Pair in_tile(const Plan& p, const Pair* part, int64_t C, int64_t ch, int c,
                               int k) {
  Pair s{};
  for (int64_t j = 0; j < p.T; ++j) {
    const int64_t bh = c * p.cbh + k * p.kbh + (j / p.w_loop) * p.jbh;
    const int64_t bw = c * p.cbw + k * p.kbw + j % p.w_loop;
    const Pair* q = part + ((bh * p.nbw + bw) * C + ch) * 2;
    s = add2(add2(s, q[0]), q[1]);
  }
  return s;
}

// The add_mul_add operands, c values each; cst null: none.
struct Amad {
  Src act, add2;
  const void* cst;
  npu_dtype cst_t;
};

// Statistics -> folded per-channel scale and offset.
__global__ void in_coeff_kernel(int64_t n, Plan p, Stats st, int64_t N, const void* alpha,
                                const void* beta, npu_dtype abt, Amad am, NlfTables t, Pair* AB) {
  NPU_TID;
  const Pair s = st.part ? cascade(p.ncol, p.nrow,
                                   [&](int c, int k) { return in_tile(p, st.part, n, i, c, k); })
                         : Pair{st.sum[i], st.sumsq[i]};
  const Pair u = norm_coeffs(s, N, kInEps, t);
  const float a = load_float(alpha, abt, i), b = load_float(beta, abt, i);
  float A = mul_q(u.a, a), B = fma_q(u.b, a, b);
  if (am.cst) {
    const float add1 = add_q(src_load(am.act, i), load_float(am.cst, am.cst_t, i));
    B = fma_q(B, add1, src_load(am.add2, i));
    A = mul_q(A, add1);
  }
  AB[i] = {A, B};
}

// Activation in type t: 1 ReLU, 3 leaky max(y, t(y * slope_t)).
__device__ inline float act_typed(float y, int act, float slope_t, npu_dtype t) {
  if (act == 1) return vmax(y, 0.0f);
  if (act == 3) return vmax(y, round_float(mul_q(y, slope_t), t, kHalfEven));
  return y;
}

struct Out {
  void* o;
  void* o2;  // double_out: the activated output
  npu_dtype ot;
  int act;
  float slope;  // rounded to the compute type
  float q_sc, q_zp, q2_sc, q2_zp;
};

// Narrowed to the compute type (fp8: fp32, so narrowed once by the store), then activated.
__global__ void in_apply_kernel(int64_t n, Src s, int64_t C, const Pair* AB, Out o) {
  NPU_TID;
  const Pair u = AB[i % C];
  const float y = round_float(fma_q(src_load(s, i), u.a, u.b), s.ct, kHalfEven);
  const float v = act_typed(y, o.act, o.slope, s.ct);
  if (!is_small_int(o.ot)) return store_float(o.o, o.ot, i, v, kHalfEven);
  store_int(o.o, o.ot, i, quant(o.o2 ? y : v, o.q_sc, o.q_zp, o.ot));
  if (o.o2) store_int(o.o2, o.ot, i, quant(v, o.q2_sc, o.q2_zp, o.ot));
}

bool is_io_float(npu_dtype t) { return t == NPU_BF16 || t == NPU_F16 || t == NPU_FP8; }
bool valid_act(int a) { return a == 0 || a == 1 || a == 3; }

// Grid of the statistics cells of a split_mode.
bool split_grid(int split_mode, int* ncol, int* nrow) {
  if (split_mode < -1 || split_mode > 3) return false;
  *ncol = split_mode == 0 || split_mode == 3 ? 3 : 1;
  *nrow = split_mode == 0 || split_mode == 1 ? 4 : split_mode == 2 ? 2 : 1;
  return true;
}

// Plan for a linear spatial axis cut into chunks of sv_hw: a column is a run of chunks, its
// rows take them in turn. N is the element count of the statistics.
bool in_sd_plan(int split_mode, int64_t sv_hw, int64_t hw, int64_t N, Plan* p) {
  *p = Plan{};
  if (!split_grid(split_mode, &p->ncol, &p->nrow) || sv_hw <= 0 || hw <= 0 || hw % sv_hw ||
      N <= 0 || N > hw)
    return false;
  const int64_t nq = hw / sv_hw, cells = p->ncol * p->nrow;
  p->T = nq / cells, p->w_loop = 1, p->cbh = nq / p->ncol, p->kbh = 1, p->jbh = p->nrow;
  p->nbw = 1, p->nbh = nq, p->sv_h = 1, p->sv_w = sv_hw, p->W = sv_hw;
  return nq % cells == 0;
}

// Instance norm: statistics (plan, or given sum / sumsq), coefficients, apply.
int in_run(void* stream, const Src& s, int64_t hw, int64_t C, const Plan* plan,
           const float* sum, const float* sumsq, int64_t N, const void* alpha,
           const void* beta, npu_dtype alpha_type, const Amad* am, const Out& o) {
  // hw is the reduction length of a plan; with given statistics it only counts output pixels.
  if (hw < (plan ? 1 : 0) || elems(hw, C, 4) < 0 || N <= 0 || any_null(s.x, o.o, alpha, beta))
    return -1;
  if (am && any_null(am->act.x, am->add2.x, am->cst)) return -1;
  if (hw == 0 || C == 0) return 0;
  NlfTables nt;
  if (int rc = nlf_tables(&nt)) return rc;
  const Plan p = plan ? *plan : Plan{};
  const int64_t nblk = p.nbh * p.nbw;
  // the coefficients, then two partial sums per block
  return with_scratch<Pair>(stream, C * (1 + 2 * nblk), [&](Pair* AB) {
    Pair* part = AB + C;
    if (plan)
      if (int rc = launch(stream, nblk * C, in_block_sums_kernel, s, C, p, part)) return rc;
    if (int rc = launch(stream, C, in_coeff_kernel, p, Stats{plan ? part : nullptr, sum, sumsq}, N,
                        alpha, beta, alpha_type, am ? *am : Amad{}, nt, AB))
      return rc;
    return launch(stream, hw * C, in_apply_kernel, s, C, AB, o);
  });
}

// The bf16 / f16 / fp8 instance norms: split_mode 0 / 1 / 2; alpha / beta (and add1_const)
// are ifm_type, F16 for FP8.
int in_bf16(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha,
            const void* beta, const void* add1_act, const void* add2, const void* add1_const,
            bool amad, void* ofm, int64_t hw, int64_t c, int64_t sv_hw, int split_mode,
            int64_t N, int act, float slope) {
  Plan p;
  if (!is_io_float(ifm_type) || !valid_act(act) || split_mode < 0 || split_mode > 2 ||
      !in_sd_plan(split_mode, sv_hw, hw, N, &p))
    return -1;
  const npu_dtype alpha_type = ifm_type == NPU_FP8 ? NPU_F16 : ifm_type;
  const Src s = float_src(ifm, ifm_type, elems(hw, c));
  const Out o{ofm, nullptr, ifm_type, act, scalar_cast(slope, s.ct, kHalfEven), 0, 0, 0, 0};
  const Amad am{float_src(add1_act, ifm_type, c), float_src(add2, ifm_type, c), add1_const,
                alpha_type};
  return in_run(stream, s, hw, c, &p, nullptr, nullptr, N, alpha, beta, alpha_type,
                amad ? &am : nullptr, o);
}

}  // namespace

namespace npu_emu {

int in_qdq(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha, const void* beta,
           const void* add1_act, const void* add2, const void* add1_const, bool amad, void* ofm,
           void* ofm2, int64_t hw, int64_t c, npu_dtype compute_type, const Plan* plan,
           const float* sum, const float* sumsq, int64_t N, float dq_sc, float dq_zp, float q_sc,
           float q_zp, float q2_sc, float q2_zp, float dq2_sc, float dq2_zp, int act, float slope,
           bool sum_on_mmac) {
  if (!is_small_int(ifm_type) || !is_plain_float(compute_type) || !valid_act(act)) return -1;
  const Src s = qdq_src(ifm, ifm_type, compute_type, elems(hw, c), dq_sc, dq_offset(dq_zp, dq_sc),
                        sum_on_mmac);
  const Out o{ofm,  ofm2, ifm_type, act,  scalar_cast(slope, compute_type, kHalfEven),
              q_sc, q_zp, q2_sc,    q2_zp};
  const float zpt2 = dq_offset(dq2_zp, dq2_sc);
  const Amad am{qdq_src(add1_act, ifm_type, compute_type, c, dq2_sc, zpt2),
                qdq_src(add2, ifm_type, compute_type, c, dq2_sc, zpt2), add1_const, compute_type};
  return in_run(stream, s, hw, c, plan, sum, sumsq, N, alpha, beta, compute_type,
                amad ? &am : nullptr, o);
}

}  // namespace npu_emu

namespace {

// The quantized instance norms; alpha / beta (and add1_const) are compute_type. split_mode
// -1 / 3 only when all_splits.
int in_qdq_sd(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha,
              const void* beta, npu_dtype compute_type, const void* add1_act, const void* add2,
              const void* add1_const, bool amad, void* ofm, void* ofm2, int64_t hw, int64_t c,
              int64_t sv_hw, int split_mode, bool all_splits, int64_t N, float dq_zp, float dq_sc,
              float q_zp, float q_sc, float q2_zp, float q2_sc, float dq2_zp, float dq2_sc, int act,
              float slope) {
  Plan p;
  if ((!all_splits && (split_mode < 0 || split_mode > 2)) ||
      !in_sd_plan(split_mode, sv_hw, hw, N, &p))
    return -1;
  return in_qdq(stream, ifm, ifm_type, alpha, beta, add1_act, add2, add1_const, amad, ofm, ofm2, hw,
                c, compute_type, &p, nullptr, nullptr, N, dq_sc, dq_zp, q_sc, q_zp, q2_sc, q2_zp,
                dq2_sc, dq2_zp, act, slope, compute_type == NPU_BF16);
}

// Per channel: even / odd row accumulators, then (inv_std, -mu*inv_std).
__global__ void stream_stats_kernel(int64_t n, Src s, int64_t hw, NlfTables t, Pair* st) {
  NPU_TID;
  Pair acc[2] = {};
  for (int64_t r = 0; r < hw; ++r) acc[r & 1] = accumulate(acc[r & 1], src_load(s, r * n + i));
  st[i] = norm_coeffs(add2(acc[0], acc[1]), hw, kInEps, t);
}

__global__ void stream_apply_kernel(int64_t n, Src s, int64_t C, const Pair* st, const void* alpha,
                                    const void* beta, npu_dtype abt, void* o, npu_dtype ot,
                                    float relu_alpha, float q_sc, float q_zp) {
  NPU_TID;
  const int64_t ch = i % C;
  const float t0 = fma_q(src_load(s, i), round_float(st[ch].a, NPU_BF16, kHalfEven), st[ch].b);
  const float t1 = fma_q(t0, load_float(alpha, abt, ch), load_float(beta, abt, ch));
  if (is_small_int(ot)) {
    const float a = vmax(t1, mul_q(t1, relu_alpha));
    store_int(o, ot, i, quant(a, q_sc, q_zp, ot));
  } else {
    store_float(o, ot, i, t1, kHalfEven);
  }
}

int in_stream(void* stream, const Src& s, const void* alpha, const void* beta,
              npu_dtype alpha_type, void* ofm, npu_dtype ofm_type, int64_t hw, int64_t c,
              float relu_alpha, float q_sc, float q_zp) {
  if (hw <= 0 || hw % 2 || elems(hw, c) < 0 || !(alpha_type == NPU_BF16 || alpha_type == NPU_F32) ||
      any_null(s.x, ofm, alpha, beta))
    return -1;
  if (c == 0) return 0;
  NlfTables nt;
  if (int rc = nlf_tables(&nt)) return rc;
  return with_scratch<Pair>(stream, c, [&](Pair* st) {
    if (int rc = launch(stream, c, stream_stats_kernel, s, hw, nt, st)) return rc;
    return launch(stream, hw * c, stream_apply_kernel, s, c, st, alpha, beta, alpha_type, ofm,
                  ofm_type, relu_alpha, q_sc, q_zp);
  });
}

// One chunk of sv elements of a group: two 32-lane accumulators (first / second
// half of the chunk), lanes joined, then one vector reduce-add each.
__global__ void gn_chunk_sums_kernel(int64_t n, Src s, int64_t l, int64_t sv, Pair* part) {
  NPU_TID;
  const int64_t nq = l / sv;
  const int64_t base = (i / nq) * l + (i % nq) * sv;
  Pair acc[2][32] = {};
  for (int64_t r = 0; r < sv / 64; ++r)
    for (int h = 0; h < 2; ++h)
      for (int k = 0; k < 32; ++k)
        acc[h][k] = accumulate(acc[h][k], src_load(s, base + h * (sv / 2) + r * 32 + k));
  float v[32], v2[32];
  for (int k = 0; k < 32; ++k) {
    const Pair p = add2(acc[0][k], acc[1][k]);
    v[k] = p.a, v2[k] = p.b;
  }
  part[i] = {vaddr_f32_reduce(v, 32), vaddr_f32_reduce(v2, 32)};
}

// Group statistics from the nq chunk sums of each group, then (inv_std, -mu*inv_std). A cell
// (c, k) of the grid takes chunk c * per + j * nrow + k at step j. per_step: the grid is combined
// at every step and added to the running sum; else each cell first sums its chunks.
__global__ void gn_coeff_kernel(int64_t n, const Pair* part, int64_t nq, bool per_step, int ncol,
                                int nrow, int64_t N, float eps, NlfTables t, Pair* st) {
  NPU_TID;
  const Pair* S = part + i * nq;
  const int64_t per = nq / ncol, T = per / nrow;
  Pair s{};
  if (per_step) {
    for (int64_t j = 0; j < T; ++j)
      s = add2(s, cascade(ncol, nrow, [&](int c, int k) { return S[c * per + j * nrow + k]; }));
  } else {
    s = cascade(ncol, nrow, [&](int c, int k) {
      Pair p{};
      for (int64_t j = 0; j < T; ++j) p = add2(p, S[c * per + j * nrow + k]);
      return p;
    });
  }
  st[i] = norm_coeffs(s, N, eps, t);
}

struct GnOut {
  void* o;
  npu_dtype ot;
  bool folded;  // alpha / beta folded into the normalization, else applied after it
  bool silu;
  float q_sc, q_zp;
};

__global__ void gn_apply_kernel(int64_t n, Src s, int64_t l, int64_t cg, const Pair* st,
                                const void* alpha, const void* beta, npu_dtype abt, GnOut o) {
  NPU_TID;
  const int64_t g = i / l, ch = g * cg + (i % l) % cg;
  const float x = src_load(s, i);
  const Pair u = st[g];
  const float a = load_float(alpha, abt, ch), b = load_float(beta, abt, ch);
  // Unfolded: inv_std in the compute type.
  const float y = o.folded ? fma_q(x, mul_q(u.a, a), fma_q(u.b, a, b))
                           : fma_q(fma_q(x, round_float(u.a, s.ct, kHalfEven), u.b), a, b);
  float v = round_float(y, s.ct, kHalfEven);
  // The float SiLU rounds half away; fp8 stays in fp32 and is narrowed once.
  const Rnd rnd = o.silu && !is_small_int(o.ot) ? kHalfAway : kHalfEven;
  if (o.silu) v = round_float(hw_silu_f32(v), s.ct, rnd, kFtzIn);
  if (is_small_int(o.ot))
    store_int(o.o, o.ot, i, quant(v, o.q_sc, o.q_zp, o.ot));
  else
    store_float(o.o, o.ot, i, v, rnd);
}

int gn_run(void* stream, const Src& s, int64_t g, int64_t l, int64_t cg, int64_t sv, int split_mode,
           int64_t N, float eps, const void* alpha, const void* beta, npu_dtype alpha_type,
           const GnOut& o) {
  int ncol, nrow;
  if (!split_grid(split_mode, &ncol, &nrow) || l <= 0 || cg <= 0 || l % cg || sv <= 0 || sv % 64 ||
      l % sv || N <= 0 || N > l || (l / sv) % (ncol * nrow) || elems(g, l) < 0 ||
      any_null(s.x, o.o, alpha, beta))
    return -1;
  if (g == 0) return 0;
  NlfTables nt;
  if (int rc = nlf_tables(&nt)) return rc;
  const int64_t nq = l / sv;
  const bool per_step = !is_small_int(o.ot);
  // the coefficients of a group, then its chunk sums
  return with_scratch<Pair>(stream, g * (1 + nq), [&](Pair* coef) {
    Pair* part = coef + g;
    if (int rc = launch(stream, g * nq, gn_chunk_sums_kernel, s, l, sv, part)) return rc;
    if (int rc =
            launch(stream, g, gn_coeff_kernel, part, nq, per_step, ncol, nrow, N, eps, nt, coef))
      return rc;
    return launch(stream, g * l, gn_apply_kernel, s, l, cg, coef, alpha, beta, alpha_type, o);
  });
}

}  // namespace

extern "C" {

int npu_instance_norm_sd_bf16(void* stream, const void* ifm, npu_dtype ifm_type,
                              const void* alpha, const void* beta, void* ofm, int64_t hw,
                              int64_t c, int64_t sv_hw, int split_mode, int64_t spatial_size,
                              int activation, float leakyRelu_alpha) {
  return in_bf16(stream, ifm, ifm_type, alpha, beta, nullptr, nullptr, nullptr, false, ofm, hw, c,
                 sv_hw, split_mode, spatial_size, activation, leakyRelu_alpha);
}

int npu_instance_norm_sd_opt_stage2_ifm_bf16(void* stream, const void* ifm, npu_dtype ifm_type,
                                             const void* alpha, const void* beta, void* ofm,
                                             int64_t hw, int64_t c, int64_t sv_hw,
                                             int split_mode, int64_t spatial_size,
                                             int activation, float leakyRelu_alpha) {
  return in_bf16(stream, ifm, ifm_type, alpha, beta, nullptr, nullptr, nullptr, false, ofm, hw, c,
                 sv_hw, split_mode, spatial_size, activation, leakyRelu_alpha);
}

int npu_instance_norm_add_mul_add_sd_bf16(void* stream, const void* ifm, npu_dtype ifm_type,
                                          const void* alpha, const void* beta,
                                          const void* add1_act, const void* add2,
                                          const void* add1_const, void* ofm, int64_t hw,
                                          int64_t c, int64_t sv_hw, int split_mode,
                                          int64_t spatial_size, int activation,
                                          float leakyRelu_alpha) {
  return in_bf16(stream, ifm, ifm_type, alpha, beta, add1_act, add2, add1_const, true, ofm, hw, c,
                 sv_hw, split_mode, spatial_size, activation, leakyRelu_alpha);
}

int npu_instance_norm_add_mul_add_sd_opt_stage2_ifm_bf16(
    void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha, const void* beta,
    const void* add1_act, const void* add2, const void* add1_const, void* ofm, int64_t hw,
    int64_t c, int64_t sv_hw, int split_mode, int64_t spatial_size, int activation,
    float leakyRelu_alpha) {
  return in_bf16(stream, ifm, ifm_type, alpha, beta, add1_act, add2, add1_const, true, ofm, hw, c,
                 sv_hw, split_mode, spatial_size, activation, leakyRelu_alpha);
}

int npu_qdq_instance_norm_sd(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha,
                             const void* beta, npu_dtype compute_type, void* ofm, int64_t hw,
                             int64_t c, int64_t sv_hw, int split_mode, int64_t spatial_size,
                             float dq_zp, float dq_sc, float q_zp, float q_sc, int activation,
                             float leakyRelu_alpha) {
  return in_qdq_sd(stream, ifm, ifm_type, alpha, beta, compute_type, nullptr, nullptr, nullptr,
                   false, ofm, nullptr, hw, c, sv_hw, split_mode, true, spatial_size, dq_zp, dq_sc,
                   q_zp, q_sc, 0.0f, 0.0f, 0.0f, 0.0f, activation, leakyRelu_alpha);
}

int npu_qdq_instance_norm_sd_opt_stage2_ifm(void* stream, const void* ifm, npu_dtype ifm_type,
                                            const void* alpha, const void* beta,
                                            npu_dtype compute_type, void* ofm, int64_t hw,
                                            int64_t c, int64_t sv_hw, int split_mode,
                                            int64_t spatial_size, float dq_zp, float dq_sc,
                                            float q_zp, float q_sc, int activation,
                                            float leakyRelu_alpha) {
  return in_qdq_sd(stream, ifm, ifm_type, alpha, beta, compute_type, nullptr, nullptr, nullptr,
                   false, ofm, nullptr, hw, c, sv_hw, split_mode, false, spatial_size, dq_zp, dq_sc,
                   q_zp, q_sc, 0.0f, 0.0f, 0.0f, 0.0f, activation, leakyRelu_alpha);
}

int npu_qdq_instance_norm_sd_opt_stage2_ifm_double_out(
    void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha, const void* beta,
    npu_dtype compute_type, void* ofm, void* ofm2, int64_t hw, int64_t c, int64_t sv_hw,
    int split_mode, int64_t spatial_size, float dq_zp, float dq_sc, float q_zp, float q_sc,
    float q2_zp, float q2_sc, int activation, float leakyRelu_alpha) {
  if (!ofm2) return -1;
  return in_qdq_sd(stream, ifm, ifm_type, alpha, beta, compute_type, nullptr, nullptr, nullptr,
                   false, ofm, ofm2, hw, c, sv_hw, split_mode, false, spatial_size, dq_zp, dq_sc,
                   q_zp, q_sc, q2_zp, q2_sc, 0.0f, 0.0f, activation, leakyRelu_alpha);
}

int npu_qdq_instance_norm_add_mul_add_sd(void* stream, const void* ifm, npu_dtype ifm_type,
                                         const void* alpha, const void* beta,
                                         npu_dtype compute_type, const void* add1_act,
                                         const void* add2, const void* add1_const, void* ofm,
                                         int64_t hw, int64_t c, int64_t sv_hw, int split_mode,
                                         int64_t spatial_size, float dq_zp, float dq_sc, float q_zp,
                                         float q_sc, float dq2_zp, float dq2_sc, int activation,
                                         float leakyRelu_alpha) {
  return in_qdq_sd(stream, ifm, ifm_type, alpha, beta, compute_type, add1_act, add2, add1_const,
                   true, ofm, nullptr, hw, c, sv_hw, split_mode, false, spatial_size, dq_zp, dq_sc,
                   q_zp, q_sc, 0.0f, 0.0f, dq2_zp, dq2_sc, activation, leakyRelu_alpha);
}

int npu_qdq_instance_norm_add_mul_add_sd_opt_stage2_ifm(
    void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha, const void* beta,
    npu_dtype compute_type, const void* add1_act, const void* add2, const void* add1_const,
    void* ofm, int64_t hw, int64_t c, int64_t sv_hw, int split_mode, int64_t spatial_size,
    float dq_zp, float dq_sc, float q_zp, float q_sc, float dq2_zp, float dq2_sc, int activation,
    float leakyRelu_alpha) {
  return in_qdq_sd(stream, ifm, ifm_type, alpha, beta, compute_type, add1_act, add2, add1_const,
                   true, ofm, nullptr, hw, c, sv_hw, split_mode, false, spatial_size, dq_zp, dq_sc,
                   q_zp, q_sc, 0.0f, 0.0f, dq2_zp, dq2_sc, activation, leakyRelu_alpha);
}

int npu_instance_norm_stream_bf16(void* stream, const void* ifm, const void* alpha,
                                  const void* beta, npu_dtype alpha_type, void* ofm, int64_t hw,
                                  int64_t c) {
  return in_stream(stream, float_src(ifm, NPU_BF16, elems(hw, c)), alpha, beta, alpha_type, ofm,
                   NPU_BF16, hw, c, 0.0f, 0.0f, 0.0f);
}

int npu_qdq_instance_norm_stream(void* stream, const void* ifm, npu_dtype ifm_type,
                                 const void* alpha, const void* beta, npu_dtype alpha_type,
                                 void* ofm, int64_t hw, int64_t c, float dq_sc, float q_sc,
                                 float dq_offset, float q_zp, float relu_alpha) {
  if (!is_small_int(ifm_type)) return -1;
  const Src s = qdq_src(ifm, ifm_type, NPU_BF16, elems(hw, c), dq_sc, dq_offset);
  return in_stream(stream, s, alpha, beta, alpha_type, ofm, ifm_type, hw, c, relu_alpha, q_sc,
                   q_zp);
}

int npu_groupnorm_sd_bf16(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha,
                          const void* beta, void* ofm, int64_t g, int64_t l, int64_t cg,
                          int64_t sv, int64_t div_factor, int split_mode, float epsilon,
                          int activation) {
  if (!is_io_float(ifm_type) || (activation != 0 && activation != 5) || split_mode < 0 ||
      split_mode > 2)
    return -1;
  return gn_run(stream, float_src(ifm, ifm_type, elems(g, l)), g, l, cg, sv, split_mode, div_factor,
                epsilon, alpha, beta, ifm_type == NPU_FP8 ? NPU_F16 : ifm_type,
                GnOut{ofm, ifm_type, false, activation == 5, 0.0f, 0.0f});
}

int npu_qdq_groupnorm_sd(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha,
                         const void* beta, npu_dtype compute_type, void* ofm, int64_t g,
                         int64_t l, int64_t cg, int64_t sv, int64_t div_factor, int split_mode,
                         float epsilon, float dq_zp, float dq_sc, float q_zp, float q_sc,
                         int activation) {
  if (!is_small_int(ifm_type) || !is_plain_float(compute_type) ||
      (activation != 0 && activation != 5))
    return -1;
  const Src s = qdq_src(ifm, ifm_type, compute_type, elems(g, l), dq_sc, dq_offset(dq_zp, dq_sc));
  return gn_run(stream, s, g, l, cg, sv, split_mode, div_factor, epsilon, alpha, beta, compute_type,
                GnOut{ofm, ifm_type, true, activation == 5, q_sc, q_zp});
}

int npu_qdq_groupnorm(void* stream, const void* ifm, npu_dtype ifm_type, const void* alpha,
                      const void* beta, void* ofm, int64_t g, int64_t l, int64_t cg, int64_t sv,
                      float epsilon, float dq_zp, float dq_sc, float q_zp, float q_sc) {
  if (!is_small_int(ifm_type)) return -1;
  const Src s = qdq_src(ifm, ifm_type, NPU_BF16, elems(g, l), dq_sc, dq_offset(dq_zp, dq_sc));
  return gn_run(stream, s, g, l, cg, sv, -1, l, epsilon, alpha, beta, NPU_BF16,
                GnOut{ofm, ifm_type, false, false, q_sc, q_zp});
}

int npu_qdq_ConvInstanceNormAddMulAdd_Stage2(
    void* stream, const void* ifm, npu_dtype ifm_type, const void* sum, const void* sumsq,
    const void* alpha, const void* beta, npu_dtype compute_type, const void* add1_act,
    const void* add2, const void* add1_const, void* ofm, int64_t hw, int64_t c,
    int64_t spatial_size, float dq_zp, float dq_sc, float q_zp, float q_sc, float dq2_zp,
    float dq2_sc, int activation, float leakyRelu_alpha) {
  if (any_null(sum, sumsq) || !is_i16(ifm_type) || !is_half_float(compute_type)) return -1;
  return in_qdq(stream, ifm, ifm_type, alpha, beta, add1_act, add2, add1_const, true, ofm, nullptr,
                hw, c, compute_type, nullptr, static_cast<const float*>(sum),
                static_cast<const float*>(sumsq), spatial_size, dq_sc, dq_zp, q_sc, q_zp, 0.0f,
                0.0f, dq2_sc, dq2_zp, activation, leakyRelu_alpha);
}

}  // extern "C"

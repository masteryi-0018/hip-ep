/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Gated delta-rule step. One thread per key head scales q and k, one per state column computes
 * the output and the new column; the fused form adds the convolution before (one thread per
 * channel) and the RMSNorm behind (one per value head).
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/nlf.h"
#include "common/npu_emu.h"
#include "matmul/gated_delta.h"

using namespace npu_emu;

namespace {

constexpr int64_t D = 128;  // head size
constexpr int kLanes = 32;

template <int N>
__device__ inline float poly(float x, const float (&c)[N]) {
  float p = c[N - 1];
  for (int k = N - 2; k >= 0; --k) p = fma_q(p, x, c[k]);
  return p;
}

// 2^t for t in [-126, 126]: t = n + r, a degree-8 polynomial in r times 2^n.
__device__ inline float exp2_poly(float t) {
  const float c[9] = {1.0f,
                      6.93147182e-01f,
                      2.40226507e-01f,
                      5.55041087e-02f,
                      9.61812911e-03f,
                      1.33335581e-03f,
                      1.54035304e-04f,
                      1.52527338e-05f,
                      1.32154867e-06f};
  const float big = add_q(t, 12582912.0f);  // n in the low mantissa bits
  const float r = sub_q(t, sub_q(big, 12582912.0f));
  return mul_q(poly(r, c), bits_f32((f32_bits(big) - 0x4b400000u + 127u) << 23));
}

// 1 / d: an estimate from the bits and three Newton steps.
__device__ inline float recip_newton(float d) {
  float x = bits_f32(0x7ef311c3u - f32_bits(d));
  for (int k = 0; k < 3; ++k) x = mul_q(x, msc_q(d, x, 2.0f));
  return x;
}

// 1 / sqrt(t): the hardware estimate and one Newton step.
__device__ inline float rsqrt_newton(float t, const uint32_t* isq) {
  const float y = hw_invsqrt_f32(t, isq);
  return mul_q(y, sub_q(1.5f, mul_q(mul_q(mul_q(0.5f, t), y), y)));
}

__device__ inline float sigmoid_poly(float x) {
  const float t = vmax(vmin(mul_q(x, -kLog2e), 126.0f), -126.0f);
  return recip_newton(add_q(exp2_poly(t), 1.0f));
}

// exp(a * softplus(x)); softplus(x) = max(x, 0) + 2 atanh(y / (2 + y)), y = exp(-|x|).
__device__ inline float decay_gate(float x, float a) {
  const float c[7] = {2.0f, 2.0f / 3, 2.0f / 5, 2.0f / 7, 2.0f / 9, 2.0f / 11, 2.0f / 13};
  const float y = exp2_poly(vmax(mul_q(fabsf(x), -kLog2e), -126.0f));
  const float s = mul_q(y, recip_newton(add_q(y, 2.0f)));
  const float sp = add_q(vmax(x, 0.0f), mul_q(poly(mul_q(s, s), c), s));
  return exp2_poly(vmax(vmin(mul_q(sp, mul_q(a, kLog2e)), 0.0f), -126.0f));
}

// x . y over a row of D.
__device__ inline float dot(const float* x, const float* y) {
  float acc[kLanes] = {};
  for (int c = 0; c < D; ++c) acc[c % kLanes] = fma_q(x[c], y[c], acc[c % kLanes]);
  return vaddr_f32_reduce(acc, kLanes);
}

struct Gdr {
  const void *qk, *v;  // of type in
  npu_dtype in;
  const uint16_t* terms;  // n_terms rows of (b, a)
  int64_t n_terms, k_heads, v_heads;
  const float *decay_a, *dt_bias, *state;
  float* state_out;
  void* out;  // of type ot
  npu_dtype ot;
  float mult[2], eps;  // q and k multipliers
  int l2norm;
  float *sq, *sk, *kq;  // scaled q and k rows, k . q per key head
  const uint32_t* isq;
};

__global__ void scale_kernel(int64_t n, Gdr p) {
  NPU_TID;
  float* rows[2] = {p.sq + i * D, p.sk + i * D};
  for (int s = 0; s < 2; ++s) {
    float* x = rows[s];
    for (int c = 0; c < D; ++c) x[c] = load_float(p.qk, p.in, (s * n + i) * D + c);
    const float r =
        p.l2norm ? mul_q(p.mult[s], rsqrt_newton(add_q(dot(x, x), p.eps), p.isq)) : p.mult[s];
    for (int c = 0; c < D; ++c) x[c] = mul_q(x[c], r);
  }
  p.kq[i] = dot(rows[0], rows[1]);
}

__global__ void step_kernel(int64_t n, Gdr p) {
  NPU_TID;
  const int64_t h = i / D, kh = h / (p.v_heads / p.k_heads);
  float b = 0.0f, a = 0.0f;
  for (int64_t t = 0; t < p.n_terms; ++t) {
    b = add_q(b, bf16_to_f32(p.terms[2 * t * p.v_heads + h]));
    a = add_q(a, bf16_to_f32(p.terms[(2 * t + 1) * p.v_heads + h]));
  }
  const float beta = sigmoid_poly(b), decay = decay_gate(add_q(a, p.dt_bias[h]), p.decay_a[h]);
  const float *q = p.sq + kh * D, *k = p.sk + kh * D;
  const int64_t col = h * D * D + i % D;
  float ak[2] = {}, aq[2] = {};
  for (int r = 0; r < D; ++r) {
    const float s = p.state[col + r * D];
    ak[r & 1] = fma_q(s, k[r], ak[r & 1]);
    aq[r & 1] = fma_q(s, q[r], aq[r & 1]);
  }
  const float skd = mul_q(add_q(ak[0], ak[1]), decay);
  const float d = mul_q(sub_q(load_float(p.v, p.in, i), skd), beta);
  store_float(p.out, p.ot, i, fma_q(d, p.kq[kh], mul_q(add_q(aq[0], aq[1]), decay)), kHalfEven);
  for (int r = 0; r < D; ++r)
    p.state_out[col + r * D] = fma_q(d, k[r], mul_q(p.state[col + r * D], decay));
}

__global__ void conv_silu_kernel(int64_t n, const uint16_t* rows, const uint16_t* taps,
                                 float* out) {
  NPU_TID;
  auto term = [&](int t, float acc, bool first) {
    return vmac(bf16_to_f32(rows[t * n + i]), bf16_to_f32(taps[t * n + i]), acc, first);
  };
  float c = term(3, 0.0f, true);
  for (int t = 0; t < 3; ++t) c = term(t, c, false);
  out[i] = mul_q(c, sigmoid_poly(c));
}

__global__ void norm_kernel(int64_t n, const float* o, const uint16_t* z, const uint16_t* w,
                            float eps, const uint32_t* isq, uint16_t* out) {
  NPU_TID;
  o += i * D;
  const float inv = rsqrt_newton(add_q(mul_q(dot(o, o), 1.0f / D), eps), isq);
  for (int c = 0; c < D; ++c)
    out[i * D + c] = f32_to_bf16(
        mul_q(mul_q(mul_q(o[c], inv), bf16_to_f32(w[c])), bf16_to_f32(z[i * D + c])), kHalfEven);
}

float eps_or_default(float e) { return f32_bits(e) ? e : 1e-6f; }

bool sizes_ok(int64_t k_heads, int64_t v_heads, int qk_l2norm) {
  return k_heads >= 1 && v_heads >= 0 && v_heads % k_heads == 0 && elems(v_heads, D, D) >= 0 &&
         (qk_l2norm == 0 || qk_l2norm == 1);
}

// The step; scratch: (2 D + 1) k_heads values.
int step(void* stream, Gdr p, float* scratch) {
  NlfTables t;
  if (int rc = nlf_tables(&t)) return rc;
  p.isq = t.isq;
  p.sq = scratch, p.sk = p.sq + p.k_heads * D, p.kq = p.sk + p.k_heads * D;
  if (int rc = launch(stream, p.k_heads, scale_kernel, p)) return rc;
  return launch(stream, p.v_heads * D, step_kernel, p);
}

}  // namespace

extern "C" {

int npu_gated_delta_rule_step(void* stream, const void* qk, const void* v, const void* ba,
                              const void* decay_a, const void* dt_bias, const void* state,
                              void* state_out, void* out, int64_t k_heads, int64_t v_heads,
                              float q_multiplier, float k_multiplier, int qk_l2norm, float qk_eps) {
  if (any_null(qk, v, ba, decay_a, dt_bias, state, state_out, out) ||
      !sizes_ok(k_heads, v_heads, qk_l2norm))
    return -1;
  if (v_heads == 0) return 0;
  return with_scratch<float>(stream, elems(k_heads, 2 * D + 1), [&](float* s) {
    const Gdr p{qk,
                v,
                NPU_BF16,
                static_cast<const uint16_t*>(ba),
                1,
                k_heads,
                v_heads,
                static_cast<const float*>(decay_a),
                static_cast<const float*>(dt_bias),
                static_cast<const float*>(state),
                static_cast<float*>(state_out),
                out,
                NPU_BF16,
                {q_multiplier, k_multiplier},
                eps_or_default(qk_eps),
                qk_l2norm};
    return step(stream, p, s);
  });
}

int npu_gated_delta_rule_step_fused(void* stream, const void* rows, const void* taps,
                                    const void* terms, const void* z, const void* w,
                                    const void* decay_a, const void* dt_bias, const void* state,
                                    void* state_out, void* out, int64_t k_heads, int64_t v_heads,
                                    int64_t n_terms, float q_multiplier, float k_multiplier,
                                    int qk_l2norm, float qk_eps, float norm_eps) {
  if (any_null(rows, taps, terms, z, w, decay_a, dt_bias, state, state_out, out) ||
      !sizes_ok(k_heads, v_heads, qk_l2norm) || n_terms < 1 || elems(n_terms, 2, v_heads) < 0)
    return -1;
  if (v_heads == 0) return 0;
  const int64_t C = (2 * k_heads + v_heads) * D, no = v_heads * D;
  // c: C, o: v_heads x D, then the scratch of the step
  return with_scratch<float>(stream, C + no + (2 * D + 1) * k_heads, [&](float* c) {
    float* o = c + C;
    const Gdr p{c,
                c + 2 * k_heads * D,
                NPU_F32,
                static_cast<const uint16_t*>(terms),
                n_terms,
                k_heads,
                v_heads,
                static_cast<const float*>(decay_a),
                static_cast<const float*>(dt_bias),
                static_cast<const float*>(state),
                static_cast<float*>(state_out),
                o,
                NPU_F32,
                {q_multiplier, k_multiplier},
                eps_or_default(qk_eps),
                qk_l2norm};
    int rc = launch(stream, C, conv_silu_kernel, rows, taps, c);
    if (!rc) rc = step(stream, p, o + no);
    NlfTables t;
    if (!rc) rc = nlf_tables(&t);
    return rc ? rc
              : launch(stream, v_heads, norm_kernel, o, z, w, eps_or_default(norm_eps), t.isq, out);
  });
}

}  // extern "C"

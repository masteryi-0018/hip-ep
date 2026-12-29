/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * One time step of the gated delta-rule recurrence with an fp32 state, alone (GatedDeltaRuleStep)
 * and with the causal convolution, the gate term sum and the gated RMSNorm around it
 * (GatedDeltaRuleStepFused). The NPU splits the value heads into units of 32 columns and a call
 * into a range of heads; the units are independent, so an entry computes all heads at once.
 */
#ifndef NPU_EMU_GATED_DELTA_H_
#define NPU_EMU_GATED_DELTA_H_

#include <stdint.h>

#include "common/npu_emu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* D = 128. qk: 2 k_heads x D bf16 (the q rows, then the k rows), v: v_heads x D bf16, ba:
 * 2 v_heads bf16 (b, then a); decay_a (negative: -exp(A_log)) and dt_bias: v_heads fp32; state and
 * state_out: v_heads x D keys x D values fp32 (may be the same buffer); out: v_heads x D bf16.
 * v_heads is a multiple of k_heads >= 1, value head h uses key head h * k_heads / v_heads.
 *   q, k = the rows * multiplier [* rsqrt(sum(row^2) + qk_eps) with qk_l2norm = 1, else 0]
 *   beta = sigmoid(b), decay = exp(decay_a * softplus(a + dt_bias))
 *   d = beta * (v - decay * S^T k), out = fma(d, k . q, decay * S^T q), S' = fma(d, k, decay * S)
 * in fp32 steps; out is rounded half to even to bf16. S^T x sums the even and the odd keys in two
 * fused chains; the sums over a row are 32 fused lanes and one vector reduce-add. exp, sigmoid
 * and rsqrt are polynomials and Newton steps in fp32. An epsilon of +0 is taken as 1e-6. */
int npu_gated_delta_rule_step(void* stream, const void* qk, const void* v, const void* ba,
                              const void* decay_a, const void* dt_bias, const void* state,
                              void* state_out, void* out, int64_t k_heads, int64_t v_heads,
                              float q_multiplier, float k_multiplier, int qk_l2norm, float qk_eps);

/* rows, taps: 4 x C bf16, C = (2 k_heads + v_heads) * D channels (q rows, k rows, v rows); rows =
 * the convolution inputs of the time steps t - 3 .. t, taps[i] belongs to rows[i]; terms: n_terms x
 * 2 v_heads bf16, each row (b, then a), n_terms >= 1; z: v_heads x D bf16, w: D bf16 (the RMSNorm
 * weight). With c = r3 t3, then fused + r0 t0 + r1 t1 + r2 t2:
 *   q | k | v = c * sigmoid(c) (fp32), b | a = the sum of the term rows, then the step above
 *   (o its fp32 outputs), out = bf16(o * rsqrt(sum(o^2) / D + norm_eps) * w * z). */
int npu_gated_delta_rule_step_fused(void* stream, const void* rows, const void* taps,
                                    const void* terms, const void* z, const void* w,
                                    const void* decay_a, const void* dt_bias, const void* state,
                                    void* state_out, void* out, int64_t k_heads, int64_t v_heads,
                                    int64_t n_terms, float q_multiplier, float k_multiplier,
                                    int qk_l2norm, float qk_eps, float norm_eps);

#ifdef __cplusplus
}
#endif

#endif  // NPU_EMU_GATED_DELTA_H_

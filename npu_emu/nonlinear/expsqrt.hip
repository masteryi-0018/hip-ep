/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * exp / elu / hardsigmoid / sqrt on bf16 / fp16, fp8 and quantized integers.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/nlf.h"
#include "common/quant.h"
#include "nonlinear/expsqrt.h"
#include "nonlinear/unary.h"

namespace {

using namespace npu_emu;

// Hardware exp2 of fp32(log2e * x + bias).
__device__ inline float exp_hw(float x) { return hw_exp2_bf20(fma_q(kLog2e, x, kExp2Bias)); }

__global__ void sqrt_bf16_kernel(int64_t n, const uint16_t* in, uint16_t* out, npu_dtype ht) {
  NPU_TID;
  out[i] = hw_sqrt16(in[i], ht);
}

// The fp8 square root up to the output scale, x exact in fp16.
__device__ inline float sqrt_fp8(float x, const uint32_t* invsqrt_exc) {
  if (!(x >= 0.0f)) return default_nan();
  if (x == 0.0f) return x;
  // 16-bit invsqrt; the product is rounded once to fp16
  const float inv = f16_to_f32(hw_invsqrt_f16(f32_to_f16(x, kHalfEven), invsqrt_exc));
  return round_float(mul_q(inv, x), NPU_F16, kHalfEven);
}

int exp_qdq(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
            int bits, int64_t n, float c1, float c0, float c1_out, float c0_out) {
  // output coefficients to bf16, half to even
  const float s = scalar_cast(c1_out, NPU_BF16, kHalfEven);
  const float z = scalar_cast(c0_out, NPU_BF16, kHalfEven);
  return launch_int(stream, in, in_type, out, out_type, bits, n, [=] __device__(int64_t x) {
    // bf16 * bf16 is exact in fp32; the MAC rounds once
    return quant(exp2_bf16(vmin(mac_exact(x, c1, c0), 127.0f)), s, z, out_type);
  });
}

int elu_qdq(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
            int bits, int64_t n, float c1, float c0, float ifm_scale, float neg_bias, float a_div,
            float neg_const) {
  return launch_int(stream, in, in_type, out, out_type, bits, n, [=] __device__(int64_t x) {
    const float d = dequant(x, ifm_scale, neg_bias);
    const float v = d > 0.0f ? mac_exact(x, c1, c0) : fma_q(exp_hw(d), a_div, neg_const);
    return requant_tail(v, out_type);
  });
}

// Elu with exp = 2^(n - 127) * polynomial (expsqrt.h).
struct EluPrecise {
  float za, zb, lin, bias, a[5];  // a: highest power first
  npu_dtype out_type;
  __device__ int64_t operator()(int64_t x) const {
    const float z = mac_exact(x, za, zb);
    const int32_t zi = int32_t(float_to_int(z, NPU_I32, 26, kFloor));
    const int n = zi < 0 ? 0 : zi >> 26;
    const int32_t m = zi & 0x03fffffc;  // exact in fp32
    float t = a[0];
    for (int k = 1; k < 5; ++k) t = mac_exact(m, t, a[k]);
    const float e = fma_q(bits_f32(uint32_t(n) << 23), t, bias);
    return float_to_int(fma_q(vmax(z, 32.0f), lin, e), out_type, 26, kFloor);
  }
};

int hardsigmoid_qdq(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
                    int bits, int64_t n, float alpha_f, float beta_f, int32_t lower,
                    int32_t upper) {
  if (!fits(lower, out_type) || !fits(upper, out_type)) return -1;
  // the bounds are within the 16-bit output range, so exact
  const float lo = float(lower), hi = float(upper);
  return launch_int(stream, in, in_type, out, out_type, bits, n, [=] __device__(int64_t x) {
    return requant_tail(vclamp(mac_exact(x, alpha_f, beta_f), lo, hi), out_type);
  });
}

int sqrt_qdq(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
             int bits, int64_t n, Qdq p) {
  // a negative input gives a NaN sqrt, which converts to 0
  return launch_qdq(
      stream, in, in_type, out, out_type, bits, n, NPU_F16, p, kHalfEven, 0,
      [] __device__(float x) { return f16_to_f32(hw_sqrt16(f32_to_f16(x, kHalfEven), NPU_F16)); });
}

}  // namespace

extern "C" {

// An fp32-subnormal result of the 16-bit exp and elu is stored as a signed zero.
int npu_elementwise_exp_bf16(void* stream, const void* in, npu_dtype in_type, void* out,
                             int64_t n) {
  return launch_half(stream, in, in_type, out, n, kHalfEven,
                     [] __device__(float x) { return ftz(exp_hw(x)); });
}

int npu_elementwise_elu_bf16(void* stream, const void* in, npu_dtype in_type, void* out,
                             int64_t n, float alpha) {
  return launch_half(stream, in, in_type, out, n, kHalfEven, [=] __device__(float x) {
    // +-0 included
    return x >= 0.0f ? ftz(x) : fma_q(exp_hw(x), alpha, neg_f32(alpha));
  });
}

int npu_elementwise_hardsigmoid_bf16(void* stream, const void* in, npu_dtype in_type, void* out,
                                     int64_t n, float alpha, float beta) {
  return launch_half(stream, in, in_type, out, n, kHalfEven,
                     [=] __device__(float x) { return vclamp(fma_q(x, alpha, beta), 0.0f, 1.0f); });
}

int npu_sqrt_bf16(void* stream, const void* in, npu_dtype in_type, void* out, int64_t n) {
  if (!is_half_float(in_type) || !buffers_ok(in, out, n)) return -1;
  return launch(stream, n, sqrt_bf16_kernel, in, out, in_type);
}

int npu_elementwise_exp_fp8(void* stream, const void* in, void* out, int64_t n,
                            float in_coeff, float bias_coeff) {
  // NaN x -> +qNaN -> 0x7f
  return launch_fp8(stream, in, out, n, kHalfAway, 0, [=] __device__(float x) {
    return hw_exp2_bf20(fma_q(x, in_coeff, bias_coeff));
  });
}

int npu_elementwise_elu_fp8(void* stream, const void* in, void* out, int64_t n,
                            float ifm_scale, float positive_coeff, float negative_coeff) {
  return launch_fp8(stream, in, out, n, kHalfAway, 0, [=] __device__(float x) {
    const float r = mul_q(x, ifm_scale);
    if (r >= 0.0f) return mul_q(x, positive_coeff);
    return fma_q(exp_hw(r), negative_coeff, neg_f32(negative_coeff));  // also NaN
  });
}

int npu_elementwise_hardsigmoid_fp8(void* stream, const void* in, void* out, int64_t n,
                                    float output_slope, float output_offset,
                                    float output_upper) {
  return launch_fp8(stream, in, out, n, kHalfAway, 0, [=] __device__(float x) {
    return vclamp(fma_q(x, output_slope, output_offset), 0.0f, output_upper);
  });
}

int npu_elementwise_sqrt_fp8(void* stream, const void* in, void* out, int64_t n,
                             float ifm_coeff) {
  if (!buffers_ok(in, out, n)) return -1;
  if (n == 0) return 0;
  const uint32_t* exc;
  if (int rc = npu_emu_nlf_table(NPU_EMU_NLF_INVSQRT_F32, &exc)) return rc;
  return launch_fp8(stream, in, out, n, kHalfEven, 0,
                    [=] __device__(float x) { return mul_q(sqrt_fp8(x, exc), ifm_coeff); });
}

int npu_elementwise_exp_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                           npu_dtype out_type, int64_t n, float c1, float c0, float c1_out,
                           float c0_out) {
  return exp_qdq(stream, in, in_type, out, out_type, 8, n, c1, c0, c1_out, c0_out);
}

int npu_elementwise_exp_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                            npu_dtype out_type, int64_t n, float c1, float c0, float c1_out,
                            float c0_out) {
  return exp_qdq(stream, in, in_type, out, out_type, 16, n, c1, c0, c1_out, c0_out);
}

int npu_elementwise_elu_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                           npu_dtype out_type, int64_t n, float c1, float c0, float ifm_scale,
                           float neg_bias, float alpha_div_ofm_scale, float neg_const) {
  return elu_qdq(stream, in, in_type, out, out_type, 8, n, c1, c0, ifm_scale, neg_bias,
                 alpha_div_ofm_scale, neg_const);
}

int npu_elementwise_elu_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                            npu_dtype out_type, int64_t n, float c1, float c0,
                            float ifm_scale, float neg_bias, float alpha_div_ofm_scale,
                            float neg_const) {
  return elu_qdq(stream, in, in_type, out, out_type, 16, n, c1, c0, ifm_scale, neg_bias,
                 alpha_div_ofm_scale, neg_const);
}

int npu_elementwise_elu_precise_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                                    npu_dtype out_type, int64_t n, float za, float zb, float lin,
                                    float bias, float a4, float a3, float a2, float a1, float a0) {
  return launch_int(stream, in, in_type, out, out_type, 16, n,
                    EluPrecise{za, zb, lin, bias, {a4, a3, a2, a1, a0}, out_type});
}

int npu_hardsigmoid_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                       npu_dtype out_type, int64_t n, float alpha_f, float beta_f,
                       int32_t lower_bound_i, int32_t upper_bound_i) {
  return hardsigmoid_qdq(stream, in, in_type, out, out_type, 8, n, alpha_f, beta_f,
                         lower_bound_i, upper_bound_i);
}

int npu_hardsigmoid_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                        npu_dtype out_type, int64_t n, float alpha_f, float beta_f,
                        int32_t lower_bound_i, int32_t upper_bound_i) {
  return hardsigmoid_qdq(stream, in, in_type, out, out_type, 16, n, alpha_f, beta_f,
                         lower_bound_i, upper_bound_i);
}

int npu_qdq_sqrt_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                    npu_dtype out_type, int64_t n, float dq_zp, float dq_sc, float q_zp,
                    float q_sc) {
  return sqrt_qdq(stream, in, in_type, out, out_type, 8, n, {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_qdq_sqrt_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                     npu_dtype out_type, int64_t n, float dq_zp, float dq_sc, float q_zp,
                     float q_sc) {
  return sqrt_qdq(stream, in, in_type, out, out_type, 16, n, {dq_zp, dq_sc, q_zp, q_sc});
}

}  // extern "C"

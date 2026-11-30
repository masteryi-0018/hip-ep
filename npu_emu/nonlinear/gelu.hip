/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * GeLU / Erf kernels.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/act.h"
#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/nlf.h"
#include "common/quant.h"
#include "nonlinear/gelu.h"
#include "nonlinear/unary.h"

namespace {

using namespace npu_emu;

// Erf coefficients (exact in bf16 and fp16).
constexpr float kQ1 = 1.125f;
constexpr float kQ3 = -0.376953125f;
constexpr float kQ5 = 0.11279296875f;

// v >> s with rounding mode rnd (0 ceil, 1 nearest ties toward zero, 2 away from zero),
// symmetric int8 saturation.
__device__ inline int srs_x8(int v, int s, int rnd) {
  const Rnd r = rnd == 0 ? kCeil : rnd == 1 ? kHalfZero : kAwayFromZero;
  return int(saturate_sym(shift_round(v, s, r), NPU_I8));
}

__global__ void xint8_gelu_kernel(int64_t n, const int8_t* in, int8_t* out, bool k1, bool pe,
                                  int rnd, int a_shift, int b_shift, int q4_shift, int r_shift,
                                  int K, int P) {
  NPU_TID;
  const int q = in[i];
  const int A = q * (1 << a_shift);
  const int q4 = srs_x8(A, q4_shift, rnd);
  int R = srs_x8(A, r_shift, rnd);
  R = R > 0 ? R : 0;
  const int B = k1 ? q : srs_x8(A, b_shift, rnd);
  const int aq4 = q4 < 0 ? -q4 : q4;
  const int md = K - aq4 > 0 ? K - aq4 : 0;
  int h = P < md ? P : md;
  if (pe && k1) {
    // min(max(min(P, m), max(K + 1 - |q4|, 0) - m), |q4| + max(P - 2, 0)) in int8
    const int k1v = int8_t(K + 1), p2 = P > 2 ? P - 2 : 0;
    const int md1 = k1v - aq4 > 0 ? k1v - aq4 : 0;
    const int up = int8_t(md1 - md), cap = int8_t(aq4 + p2);
    h = h > up ? h : up;
    h = h < cap ? h : cap;
  }
  const int8_t t = int8_t(R - h);  // wraps
  out[i] = int8_t(B > t ? B : t);
}

// The Erf polynomial in t (f16 or bf16, half to even) of an fp32 x that is already a
// t value.
__device__ inline float erf_poly(float x, npu_dtype ht) {
  auto t = [ht](float v) { return round_float(v, ht, kHalfEven); };
  const float x2 = t(mul_q(x, x));
  const float x3 = t(mul_q(x2, x));
  const float x4 = t(mul_q(x2, x2));
  const float x5 = t(mul_q(x4, x));
  const float a1 = mul_q(kQ1, x);
  const float a2 = fma_q(kQ3, x3, a1);
  const float a3 = fma_q(kQ5, x5, a2);
  return vclamp(t(a3), -1.0f, 1.0f);
}

int qdq_gelu(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
             int bits, int64_t n, int32_t dq_zp, float q_zp, float ka, float c, float kdsp) {
  return launch_int(stream, in, in_type, out, out_type, bits, n, [=] __device__(int64_t q) {
    const int64_t qi = q - dq_zp;
    const int64_t aq = qi < 0 ? -qi : qi;
    const int64_t rq = qi > 0 ? qi : 0;
    const float v = mac_exact(aq, ka, kGeluK.kb);
    const float e = hw_exp2_bf20(msc_q(v, v, kdsp));
    const float lo = mac_exact(aq, neg_f32(e), q_zp);
    return requant(rq, c, lo, out_type, 0, kHalfAway);
  });
}

int erf_qdq(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
            int bits, int64_t n, float c1, float c0, float c1_out, float c0_out) {
  const float s = scalar_cast(c1_out, NPU_BF16, kHalfEven);
  const float z = scalar_cast(c0_out, NPU_BF16, kHalfEven);
  return launch_int(stream, in, in_type, out, out_type, bits, n, [=] __device__(int64_t q) {
    const float r = erf_poly(round_float(dequant(q, c1, c0), NPU_BF16, kHalfEven), NPU_BF16);
    // a NaN converts to 0
    return float_to_int(add_q(mul_q(r, s), z), out_type, 0, kHalfEven);
  });
}

// hw_gelu_f32 has no subnormal result, so the bf16 stores give a signed zero there.
struct Gelu {
  __device__ float operator()(float x) const { return hw_gelu_f32(x); }
};

}  // namespace

extern "C" {

int npu_gelu_bf16(void* stream, const void* in, npu_dtype in_type, void* out, int64_t n) {
  return launch_half(stream, in, in_type, out, n, kHalfAway, Gelu{});
}

int npu_gelu_bfp16(void* stream, const void* in, void* out, int64_t n) {
  return launch_bfp16(stream, in, out, n, Gelu{});
}

int npu_elementwise_gelu_fp8(void* stream, const void* in, void* out, int64_t n,
                             npu_dtype compute_type, float ifm_scale, float ofm_scale_recip) {
  return launch_fp8_scaled(stream, in, out, n, compute_type, ifm_scale, ofm_scale_recip, kHalfAway,
                           Gelu{});
}

int npu_qdq_gelu_exp2_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                         npu_dtype out_type, int64_t n, int32_t dq_zp, float q_zp, float ka,
                         float c, float kdsp) {
  return qdq_gelu(stream, in, in_type, out, out_type, 8, n, dq_zp, q_zp, ka, c, kdsp);
}

int npu_qdq_gelu_exp2_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                          npu_dtype out_type, int64_t n, int32_t dq_zp, float q_zp, float ka,
                          float c, float kdsp) {
  return qdq_gelu(stream, in, in_type, out, out_type, 16, n, dq_zp, q_zp, ka, c, kdsp);
}

int npu_xint8_gelu(void* stream, const void* in, void* out, int64_t n, uint8_t up_path,
                   uint8_t rnd_id, uint8_t a_shift, uint8_t b_shift, uint8_t q4_shift,
                   uint8_t r_shift, int8_t K, int8_t P, int precision_enhanced) {
  auto sh_ok = [](uint8_t s) { return s <= 23; };
  if (!buffers_ok(in, out, n) || rnd_id > 2 || !sh_ok(a_shift) || !sh_ok(b_shift) ||
      !sh_ok(q4_shift) || !sh_ok(r_shift) || (precision_enhanced != 0 && precision_enhanced != 1))
    return -1;
  return launch(stream, n, xint8_gelu_kernel, in, out, up_path != 0 && a_shift == 1,
                precision_enhanced != 0, rnd_id, a_shift, b_shift, q4_shift, r_shift, K, P);
}

int npu_elementwise_erf_bf16(void* stream, const void* in, npu_dtype in_type, void* out,
                             int64_t n) {
  // bf16 subnormal inputs read as a signed zero
  return launch_half(stream, in, in_type, out, n, kHalfEven,
                     [=] __device__(float x) { return erf_poly(ftz(x), in_type); });
}

int npu_elementwise_erf_fp8(void* stream, const void* in, void* out, int64_t n,
                            float ifm_coeff, float q3_coeff, float q5_coeff, float clamp_coeff) {
  return launch_fp8(stream, in, out, n, kHalfAway, 0, [=] __device__(float v) {
    const float x = mul_q(v, ifm_coeff);
    const float x2 = mul_q(x, x);
    const float p35 = fma_q(x2, q5_coeff, q3_coeff);
    const float p135 = fma_q(x2, p35, kQ1);
    const float r = vclamp(mul_q(x, p135), neg_f32(clamp_coeff), clamp_coeff);  // NaN -> +NaN
    return r == 0.0f ? 0.0f : r;
  });
}

int npu_elementwise_erf_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                           npu_dtype out_type, int64_t n, float c1, float c0, float c1_out,
                           float c0_out) {
  return erf_qdq(stream, in, in_type, out, out_type, 8, n, c1, c0, c1_out, c0_out);
}

int npu_elementwise_erf_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                            npu_dtype out_type, int64_t n, float c1, float c0, float c1_out,
                            float c0_out) {
  return erf_qdq(stream, in, in_type, out, out_type, 16, n, c1, c0, c1_out, c0_out);
}

}  // extern "C"

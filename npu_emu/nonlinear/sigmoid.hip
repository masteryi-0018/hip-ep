/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Sigmoid / tanh kernels.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/act.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/nlf.h"
#include "nonlinear/sigmoid.h"
#include "nonlinear/unary.h"

namespace {

using namespace npu_emu;

constexpr int kLutEntries = 128;

// fma(x, slope, offset) of the entry of x; the f16 variants round the slope to f16 first.
__device__ inline float interp(float x, const float* lut, float k, npu_dtype slope_t, Rnd rnd) {
  return lut_interp(x, lut, lut_index(x, k, kLutEntries, rnd), slope_t, rnd);
}

// Sigmoid table on a compute-type x: 0 / 1 outside [-8, 8).
__device__ inline float sigmoid_lut(float x, const float* lut, npu_dtype ht, Rnd rnd) {
  if (x < -8.0f) return 0.0f;
  if (x >= 8.0f) return 1.0f;
  return round_float(interp(x, lut, 8.0f, ht == NPU_F16 ? NPU_F16 : NPU_F32, rnd), ht, rnd);
}

// Tanh table: bf16 selects -1 / 1 outside [-4, 4); f16 clamps the interpolant to [-1, 1].
__device__ inline float tanh_lut(float x, const float* lut, npu_dtype ht, Rnd rnd) {
  if (ht != NPU_F16) {
    if (x < -4.0f) return -1.0f;
    if (x >= 4.0f) return 1.0f;
  }
  const npu_dtype slope_t = ht == NPU_F16 ? NPU_F16 : NPU_F32;
  const float o = round_float(interp(x, lut, 16.0f, slope_t, rnd), ht, rnd);
  return ht == NPU_F16 ? vclamp(o, -1.0f, 1.0f) : o;
}

// On the tanh unit; tanh_op selects tanh over sigmoid.
int qdq_unit(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
             int bits, int64_t n, npu_dtype ct, Qdq p, bool tanh_op) {
  if (!is_half_float(ct)) return -1;
  return launch_qdq(stream, in, in_type, out, out_type, bits, n, ct, p, kHalfAway, kFtzIn,
                    [=] __device__(float x) {
                      return tanh_op ? tanh_acc(x, ct) : sigmoid_tanh(x, ct, kHalfAway);
                    });
}

// The table variants have a fixed inner type: bf16, half away from zero, for sigmoid; f16, half
// to even, for tanh.
int qdq_sigmoid_lut(void* stream, const void* in, npu_dtype in_type, const void* lut, void* out,
                    npu_dtype out_type, int bits, int64_t n, Qdq p) {
  if (!lut) return -1;
  const float* w = static_cast<const float*>(lut);
  return launch_qdq(stream, in, in_type, out, out_type, bits, n, NPU_BF16, p, kHalfAway, kFtzIn,
                    [=] __device__(float x) { return sigmoid_lut(x, w, NPU_BF16, kHalfAway); });
}

int qdq_tanh_lut(void* stream, const void* in, npu_dtype in_type, const void* lut, void* out,
                 npu_dtype out_type, int bits, int64_t n, Qdq p) {
  if (!lut) return -1;
  const float* w = static_cast<const float*>(lut);
  return launch_qdq(stream, in, in_type, out, out_type, bits, n, NPU_F16, p, kHalfEven, kFtzIn,
                    [=] __device__(float x) { return tanh_lut(x, w, NPU_F16, kHalfEven); });
}

}  // namespace

extern "C" {

int npu_sigmoid_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                   npu_dtype out_type, int64_t n, npu_dtype compute_type, float dq_zp,
                   float dq_sc, float q_zp, float q_sc) {
  return qdq_unit(stream, in, in_type, out, out_type, 8, n, compute_type,
                  {dq_zp, dq_sc, q_zp, q_sc}, false);
}

int npu_sigmoid_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                    npu_dtype out_type, int64_t n, npu_dtype compute_type, float dq_zp,
                    float dq_sc, float q_zp, float q_sc) {
  return qdq_unit(stream, in, in_type, out, out_type, 16, n, compute_type,
                  {dq_zp, dq_sc, q_zp, q_sc}, false);
}

int npu_tanh_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                npu_dtype out_type, int64_t n, npu_dtype compute_type, float dq_zp,
                float dq_sc, float q_zp, float q_sc) {
  return qdq_unit(stream, in, in_type, out, out_type, 8, n, compute_type,
                  {dq_zp, dq_sc, q_zp, q_sc}, true);
}

int npu_tanh_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                 npu_dtype out_type, int64_t n, npu_dtype compute_type, float dq_zp,
                 float dq_sc, float q_zp, float q_sc) {
  return qdq_unit(stream, in, in_type, out, out_type, 16, n, compute_type,
                  {dq_zp, dq_sc, q_zp, q_sc}, true);
}

int npu_qdq_sigmoid_lut_a8(void* stream, const void* in, npu_dtype in_type, const void* lut,
                           void* out, npu_dtype out_type, int64_t n, float dq_zp,
                           float dq_sc, float q_zp, float q_sc) {
  return qdq_sigmoid_lut(stream, in, in_type, lut, out, out_type, 8, n, {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_qdq_sigmoid_lut_a16(void* stream, const void* in, npu_dtype in_type, const void* lut,
                            void* out, npu_dtype out_type, int64_t n, float dq_zp,
                            float dq_sc, float q_zp, float q_sc) {
  return qdq_sigmoid_lut(stream, in, in_type, lut, out, out_type, 16, n,
                         {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_qdq_tanh_lut_a8(void* stream, const void* in, npu_dtype in_type, const void* lut,
                        void* out, npu_dtype out_type, int64_t n, float dq_zp, float dq_sc,
                        float q_zp, float q_sc) {
  return qdq_tanh_lut(stream, in, in_type, lut, out, out_type, 8, n, {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_qdq_tanh_lut_a16(void* stream, const void* in, npu_dtype in_type, const void* lut,
                         void* out, npu_dtype out_type, int64_t n, float dq_zp, float dq_sc,
                         float q_zp, float q_sc) {
  return qdq_tanh_lut(stream, in, in_type, lut, out, out_type, 16, n, {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_elementwise_sigmoid_lut_bf16(void* stream, const void* in, npu_dtype in_type,
                                     const void* lut, void* out, int64_t n) {
  if (!lut) return -1;
  const float* w = static_cast<const float*>(lut);
  return launch_half(stream, in, in_type, out, n, kHalfEven,
                     [=] __device__(float x) { return sigmoid_lut(x, w, in_type, kHalfEven); });
}

int npu_elementwise_tanh_lut_bf16(void* stream, const void* in, npu_dtype in_type,
                                  const void* lut, void* out, int64_t n) {
  if (!lut) return -1;
  const float* w = static_cast<const float*>(lut);
  return launch_half(stream, in, in_type, out, n, kHalfEven,
                     [=] __device__(float x) { return tanh_lut(x, w, in_type, kHalfEven); });
}

int npu_elementwise_sigmoid_lut_fp8(void* stream, const void* in, const void* lut, void* out,
                                    int64_t n, float ifm_scale, float ofm_scale_recip) {
  if (!lut) return -1;
  const float* w = static_cast<const float*>(lut);
  // no +-448 clamp: overflow is NaN
  return launch_fp8(stream, in, out, n, kHalfAway, 0, [=] __device__(float v) {
    // fp32 interpolation (no 16-bit rounding)
    const float y = interp(mul_q(v, ifm_scale), w, 8.0f, NPU_F32, kHalfAway);
    return mul_q(vclamp(y, 0.0f, 1.0f), ofm_scale_recip);
  });
}

int npu_elementwise_tanh_lut_fp8(void* stream, const void* in, const void* lut, void* out,
                                 int64_t n, npu_dtype compute_type, float ifm_scale,
                                 float ofm_scale_recip) {
  if (!lut) return -1;
  const float* w = static_cast<const float*>(lut);
  return launch_fp8_scaled(
      stream, in, out, n, compute_type, ifm_scale, ofm_scale_recip, kHalfAway,
      [=] __device__(float x) { return tanh_lut(x, w, compute_type, kHalfAway); });
}

int npu_elementwise_lut_a16(void* stream, const void* in, npu_dtype in_type, const void* lut,
                            void* out, npu_dtype out_type, int64_t n, int lut_entries) {
  if (!lut || in_type != NPU_I16 || out_type != NPU_I16 || lut_entries < 1 || lut_entries > 32768)
    return -1;
  const int16_t* w = static_cast<const int16_t*>(lut);
  return launch_int(stream, in, in_type, out, out_type, 16, n, [=] __device__(int64_t x) {
    const int64_t a = x < 0 ? -x : x, k = a < lut_entries ? a : lut_entries - 1;
    return x < 0 ? -int64_t(w[k]) : int64_t(w[k]);
  });
}

}  // extern "C"

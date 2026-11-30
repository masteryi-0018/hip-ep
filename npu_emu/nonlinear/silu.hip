/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * SigTanh (sigmoid / tanh) and SiLU kernels.
 */
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/act.h"
#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/nlf.h"
#include "nonlinear/silu.h"
#include "nonlinear/unary.h"

namespace {

using namespace npu_emu;

constexpr int kSigmoid = 0;
constexpr int kTanh = 1;

bool act_ok(int act) { return act == kSigmoid || act == kTanh; }

// The cores have no subnormal result, so the 16-bit stores give a signed zero there.
struct Silu {
  __device__ float operator()(float x) const { return hw_silu_f32(x); }
};

// Accuracy mode 1: the exponent of sigmoid(xa) = 2^(xa log2(e) - log2(1 + s)), s = e^xa, with
// log2(1 + s) ~ s (c1 + c2 s) and s from a first exp2.
struct SiluExp2Tail {
  __device__ float operator()(float x) const {
    const float xa = neg_f32(fabsf(x));
    const float a = fma_q(1.44434869f, xa, 894.999084f);
    const float s = hw_exp2_bf20(a);
    const float q = fma_q(-0.353582948f, s, 1.3474952f);
    return fma_q(xa, hw_exp2_bf20(msc_q(q, s, a)), vmax(x, -0.0f));
  }
};

// SigTanh with the fixed coefficients.
struct SigTanh {
  bool th;
  __device__ float operator()(float x) const {
    return hw_sigtanh_f32(x, th, kSigTanhK0, th ? kTanhK1 : kSigmoidK1, th ? kTanhK2 : kSigmoidK2);
  }
};

int qdq_sigtanh(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
                int bits, int64_t n, int act, npu_dtype ct, Qdq p, float k0, float k1, float k2) {
  if (!is_half_float(ct) || !act_ok(act)) return -1;
  return launch_qdq(
      stream, in, in_type, out, out_type, bits, n, ct, p, kHalfAway, kFtzIn,
      [=] __device__(float x) { return acc_to_bf16(hw_sigtanh_f32(x, act == kTanh, k0, k1, k2)); });
}

int qdq_silu(void* stream, const void* in, npu_dtype in_type, void* out, npu_dtype out_type,
             int bits, int64_t n, npu_dtype ct, Qdq p) {
  if (!is_half_float(ct)) return -1;
  return launch_qdq(stream, in, in_type, out, out_type, bits, n, ct, p, kHalfAway, kFtzIn,
                    [=] __device__(float x) { return round_float(hw_silu_f32(x), ct, kHalfAway); });
}

// ---- fp32 QDQ SiLU ----

constexpr float kB0 = 895.0f;
// mode 0: e * h2(e) ~ log2(1 + e); P3(f) ~ 2^f on [0, 1)
constexpr float kH2[2] = {1.3720913054337833f, -0.3997208323665843f};
constexpr float kE3[4] = {0.9999278783798218f, 0.6957767605781555f, 0.22623352706432343f,
                          0.07790721952915192f};
// mode 1: h in vertex form (a0, b0, d0), gain, and log2(1 + x) = x * LP(x)
constexpr float kVertex[3] = {0.43281957507133484f, -0.6965541243553162f, 0.9374473094940186f};
constexpr float kG3g = 0.9995263666916724f;
constexpr float kLP[7] = {1.4426963329315186f, -0.7213282585144043f, 0.4806240499019623f,
                          -0.3615472912788391f, 0.2982918620109558f, -0.24276652932167053f,
                          0.11998527497053146f};

struct SiluF32 {
  int mode;
  float zp_out, s_k;
  float b_k, ik;                   // mode 0
  int32_t zi;                      // mode 1
  float K, A, alpha, beta, delta;  // mode 1
};

// Per-call constants, derived as the kernel does from the four coefficients; sqrt_exc: the host
// bitmap of sqrt_q (mode 1).
SiluF32 silu_f32_params(int mode, float dq_zp, float s_in, float q_zp, float inv,
                        const uint32_t* sqrt_exc) {
  SiluF32 p{};
  p.mode = mode;
  p.zp_out = q_zp;
  p.s_k = mul_q(s_in, inv);
  p.b_k = mul_q(dq_zp, neg_f32(p.s_k));
  p.ik = div_q(kLog2e, inv);
  p.zi = scalar_cast_i32(dq_zp);
  const float Cg = mul_q(p.s_k, kG3g);
  p.K = mul_q(s_in, -kLog2e);
  // A = 895 + log2(Cg): exponent from the bits, mantissa reduced to [0.75, 1.5)
  const uint32_t cb = f32_bits(Cg);
  int32_t E = int32_t((cb >> 23) & 0xFF) - 127;
  uint32_t mb = (cb & 0x7FFFFF) | 0x3F800000;
  if (cb & 0x400000) {
    mb = (cb & 0x7FFFFF) | 0x3F000000;
    E += 1;
  }
  const float vx = add_q(bits_f32(mb), -1.0f);
  float lp = kLP[6];
  for (int k = 5; k >= 0; --k) lp = fma_q(vx, lp, kLP[k]);
  p.A = add_q(float(895 + E), mul_q(lp, vx));
  if (mode == 0) return p;
  const float r = div_q(1.0f, Cg);
  const float sqrt_r = sqrt_q(r, sqrt_exc);
  p.alpha = mul_q(mul_q(r, kVertex[0]), sqrt_r);
  p.beta = mul_q(sqrt_r, kVertex[1]);
  p.delta = mul_q(r, kVertex[2]);
  return p;
}

__device__ inline float silu_f32(int64_t q, const SiluF32& p) {
  if (p.mode == 0) {
    const float xk = mac_exact(q, p.s_k, p.b_k);
    const float u = fma_q(p.ik, neg_f32(fabsf(xk)), kB0);
    const float un = bits_f32(f32_bits(u) & 0xFFFFC000u);
    const float f = sub_q(u, un);
    float pf = fma_q(f, kE3[3], kE3[2]);
    pf = fma_q(f, pf, kE3[1]);
    pf = fma_q(f, pf, kE3[0]);
    const float e = mul_q(hw_exp2_bf20(un), pf);
    const float h = fma_q(kH2[1], e, kH2[0]);
    const float s0 = hw_exp2_bf20(fma_q(neg_f32(e), h, kB0));
    const float er = fma_q(neg_f32(add_q(e, 1.0f)), s0, 1.0f);
    const float s1 = fma_q(s0, er, s0);
    return fma_q(vmax(xk, mul_q(xk, e)), s1, p.zp_out);
  }
  const int64_t qi = q - p.zi;
  const int64_t aq = qi < 0 ? -qi : qi;
  const float arg = mac_exact(aq, p.K, p.A);
  const float o1 = mac_exact(qi > 0 ? qi : 0, p.s_k, p.zp_out);
  const float ep = hw_exp2_bf20(arg);
  const float u = fma_q(p.alpha, ep, p.beta);
  const float h = fma_q(u, u, p.delta);
  const float sg = hw_exp2_bf20(fma_q(neg_f32(ep), h, arg));
  return mac_exact(-aq, sg, o1);
}

}  // namespace

extern "C" {

int npu_sigtanh_bf16(void* stream, const void* in, npu_dtype in_type, void* out, int64_t n,
                     int act) {
  if (!act_ok(act)) return -1;
  return launch_half(stream, in, in_type, out, n, kHalfAway, SigTanh{act == kTanh});
}

int npu_silu_bf16(void* stream, const void* in, npu_dtype in_type, void* out, int64_t n,
                  int accuracy_mode) {
  if (accuracy_mode == 1 && in_type == NPU_BF16)
    return launch_half(stream, in, in_type, out, n, kHalfEven, SiluExp2Tail{});
  if (accuracy_mode != 0) return -1;
  return launch_half(stream, in, in_type, out, n, kHalfAway, Silu{});
}

int npu_sigtanh_bfp16(void* stream, const void* in, void* out, int64_t n, int act) {
  if (!act_ok(act)) return -1;
  return launch_bfp16(stream, in, out, n, SigTanh{act == kTanh});
}

int npu_silu_bfp16(void* stream, const void* in, void* out, int64_t n) {
  return launch_bfp16(stream, in, out, n, Silu{});
}

int npu_elementwise_sigtanh_fp8(void* stream, const void* in, void* out, int64_t n, int act,
                                float poly1_coeff, float poly2_coeff, float ofm_coeff) {
  if (!act_ok(act)) return -1;
  return launch_fp8(stream, in, out, n, kHalfAway, 0, [=] __device__(float x) {
    return mul_q(hw_sigtanh_f32(x, act == kTanh, kSigTanhK0, poly1_coeff, poly2_coeff), ofm_coeff);
  });
}

int npu_elementwise_silu_fp8(void* stream, const void* in, void* out, int64_t n,
                             npu_dtype compute_type, float ifm_scale, float ofm_scale_recip) {
  if (!is_half_float(compute_type)) return -1;
  return launch_fp8_scaled(stream, in, out, n, compute_type, ifm_scale, ofm_scale_recip, kHalfAway,
                           Silu{});
}

int npu_qdq_sigtanh_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                       npu_dtype out_type, int64_t n, int act, npu_dtype compute_type,
                       float dq_zp, float dq_sc, float q_zp, float q_sc, float k0, float k1,
                       float k2) {
  return qdq_sigtanh(stream, in, in_type, out, out_type, 8, n, act, compute_type,
                     {dq_zp, dq_sc, q_zp, q_sc}, k0, k1, k2);
}

int npu_qdq_sigtanh_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                        npu_dtype out_type, int64_t n, int act, npu_dtype compute_type,
                        float dq_zp, float dq_sc, float q_zp, float q_sc, float k0, float k1,
                        float k2) {
  return qdq_sigtanh(stream, in, in_type, out, out_type, 16, n, act, compute_type,
                     {dq_zp, dq_sc, q_zp, q_sc}, k0, k1, k2);
}

int npu_qdq_silu_exp2_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                         npu_dtype out_type, int64_t n, npu_dtype compute_type, float dq_zp,
                         float dq_sc, float q_zp, float q_sc) {
  return qdq_silu(stream, in, in_type, out, out_type, 8, n, compute_type,
                  {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_qdq_silu_exp2_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                          npu_dtype out_type, int64_t n, npu_dtype compute_type, float dq_zp,
                          float dq_sc, float q_zp, float q_sc) {
  return qdq_silu(stream, in, in_type, out, out_type, 16, n, compute_type,
                  {dq_zp, dq_sc, q_zp, q_sc});
}

int npu_qdq_silu_fp32_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                          npu_dtype out_type, int64_t n, int mode, float dq_zp, float dq_sc,
                          float q_zp, float q_sc) {
  if (mode != 0 && mode != 1) return -1;
  const uint32_t* exc = nullptr;
  if (mode == 1)
    if (int rc = npu_emu_nlf_table_host(NPU_EMU_NLF_SQRT_F32, &exc)) return rc;
  const SiluF32 p = silu_f32_params(mode, dq_zp, dq_sc, q_zp, q_sc, exc);
  return launch_int(stream, in, in_type, out, out_type, 16, n, [=] __device__(int64_t q) {
    return float_to_int(silu_f32(q, p), out_type, 0, kHalfAway);
  });
}

}  // extern "C"

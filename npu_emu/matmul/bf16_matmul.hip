/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * bf16 matrix multiply and convolution. One thread per output element,
 * running its own chain of MMACs.
 */
#include <hip/hip_runtime.h>

#include "common/act.h"
#include "common/bcast.h"
#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/mmac.h"
#include "common/npu_emu.h"
#include "common/quant.h"
#include "common/window.h"
#include "matmul/bf16_matmul.h"

using namespace npu_emu;

namespace {

// Activation codes next to ActCode; kActLreluF32 is the LeakyReLU of the gemm.
constexpr int kActGelu = 6, kActClip = 8, kActLreluF32 = 103;

// An activation with its coefficients: the alpha (c0) or the clip bounds (c0, c1), and the PReLU
// slope per output channel.
struct Act {
  int act;
  float c0, c1;
  const float* slope;
};

// The accumulator of output channel c as an activated bf16 code: rounded to bf16, activated and
// rounded once more (half away; PReLU half to even).
__device__ inline uint16_t act_bf16(uint32_t acc, const Act& a, int64_t c) {
  float v = acc_to_bf16(bits_f32(acc));
  switch (a.act) {
    case kActGelu:
      v = hw_gelu_f32(v);
      break;
    case kActLreluF32:
      v = vmax(v, mul_q(v, a.c0));
      break;
    case kActClip:
      v = vclamp(v, a.c0, a.c1);
      break;
    case kActPrelu:
      v = fma_q(vmin(v, 0.0f), add_q(a.slope[c], -1.0f), v);
      return f32_to_bf16(v, kHalfEven, kFtzIn);
    default:
      v = activate_bf16(v, a.act, a.c0);
  }
  return f32_to_bf16(v, kHalfAway, kFtzIn);
}

// fp32 bits of element i of a bias (BF16 / F32), 0 without one.
__device__ inline uint32_t bias_bits(const void* bias, npu_dtype t, int64_t i) {
  return bias ? f32_bits(load_float(bias, t, i)) : 0u;
}

// The 16-bit quantize -> dequantize step after the gemm activation.
struct OutQdq {
  bool on;
  float quant_mult, dequant_mult, zero_point;
  npu_dtype type;
};

__global__ void gemm_kernel(int64_t total, const uint16_t* a, const uint16_t* b, const void* bias,
                            npu_dtype bias_type, uint16_t* out, int64_t m, int64_t k, int64_t n,
                            Act act, int transpose, OutQdq q) {
  NPU_TID_OF(total);
  const int64_t row = i / n, col = i % n;
  const uint32_t acc =
      mmac_chain_bf16(bias_bits(bias, bias_type, col), a + row * k, 1, b + col, n, k);
  uint16_t r = act_bf16(acc, act, col);
  if (q.on) {
    const int64_t code = quant(bf16_to_f32(r), q.quant_mult, q.zero_point, q.type);
    const float d = dequant(code, q.dequant_mult, dq_offset(q.zero_point, q.dequant_mult));
    r = f32_to_bf16(d, kHalfEven, kFtzIn);
  }
  out[transpose ? col * m + row : i] = r;
}

__global__ void gemm_w4_kernel(int64_t n, const uint16_t* a, const uint8_t* q, const int8_t* zp,
                               const uint16_t* scale, uint16_t* out, int64_t k, int group) {
  NPU_TID;
  float total[2] = {0.0f, 0.0f};
  for (int64_t k0 = 0; k0 < k; k0 += 64)
    for (int h = 0; h < 2; ++h) {
      const int64_t first = k0 + (group == 32 ? 32 * h : h), g = first / group * n + i;
      float acc = 0.0f;
      for (int z = 0; z < 32; ++z) {
        const int64_t row = first + (group == 32 ? z : 2 * z);
        acc = mac_exact(int8_t(q[row * n + i] - zp[g]), bf16_to_f32(a[row]), acc);
      }
      total[h] = fma_q(acc, bf16_to_f32(scale[g]), total[h]);
    }
  out[i] = f32_to_bf16(add_q(total[0], total[1]), kHalfEven, kFtzIn);
}

struct ConvBf16 {
  const uint16_t* ifm;
  const uint16_t* wts;
  int64_t w, ci, kh, kw, co, ho, wo, kh_sv;
  int stride_h, stride_w;
};

// The MMAC chain for output (oy, ox, oc).
__device__ uint32_t conv_acc(const ConvBf16& p, int64_t oy, int64_t ox, int64_t oc, uint32_t acc) {
  uint16_t xv[32], wv[32];
  for (int64_t k0 = 0; k0 < p.kh; k0 += p.kh_sv) {
    const int64_t k1 = k0 + p.kh_sv < p.kh ? k0 + p.kh_sv : p.kh;
    if (p.ci < 32) {
      for (int64_t y = k0; y < k1; ++y) {
        const int64_t row = p.kw * p.ci;
        for (int64_t c0 = 0; c0 < row; c0 += 32) {
          const int nv = int(row - c0 < 32 ? row - c0 : 32);
          for (int q = 0; q < nv; ++q) {
            const int64_t x = (c0 + q) / p.ci, c = (c0 + q) % p.ci;
            xv[q] = p.ifm[((oy * p.stride_h + y) * p.w + ox * p.stride_w + x) * p.ci + c];
            wv[q] = p.wts[((y * p.kw + x) * p.ci + c) * p.co + oc];
          }
          acc = mmac_bf16(acc, xv, 1, wv, 1, nv);
        }
      }
    } else {
      for (int64_t c0 = 0; c0 < p.ci; c0 += 32) {
        const int nv = int(p.ci - c0 < 32 ? p.ci - c0 : 32);
        for (int64_t y = k0; y < k1; ++y)
          for (int64_t x = 0; x < p.kw; ++x) {
            const int64_t pix = ((oy * p.stride_h + y) * p.w + ox * p.stride_w + x) * p.ci + c0;
            acc = mmac_bf16(acc, p.ifm + pix, 1, p.wts + ((y * p.kw + x) * p.ci + c0) * p.co + oc,
                            p.co, nv);
          }
      }
    }
  }
  return acc;
}

__global__ void conv_kernel(int64_t total, ConvBf16 p, const uint16_t* bias, uint16_t* out,
                            Act act) {
  NPU_TID_OF(total);
  const int64_t oc = i % p.co, ox = (i / p.co) % p.wo, oy = i / (p.co * p.wo);
  out[i] = act_bf16(conv_acc(p, oy, ox, oc, bias_bits(bias, NPU_BF16, oc)), act, oc);
}

// The fp32 activation of the conv-add types 3 (LeakyReLU) and 8 (clamp).
__device__ inline float chain_act(float x, const Act& a) {
  return a.act == kActLrelu ? vmax(x, fma_q(x, a.c0, 0.0f)) : vclamp(x, a.c0, a.c1);
}

// ifm2 broadcasts along the axes in `bcast`; act is applied to the convolution (type 1), to the
// sum (3, 8) or, with `before`, to the convolution in fp32 (3).
__global__ void conv_add_kernel(int64_t total, ConvBf16 p, const uint16_t* bias,
                                const uint16_t* ifm2, uint16_t* out, int bcast, int type,
                                int before, Act act) {
  NPU_TID_OF(total);
  const int64_t oc = i % p.co, ox = (i / p.co) % p.wo, oy = i / (p.co * p.wo);
  const float res = bf16_to_f32(ifm2[bidx(oy, ox, oc, bcast, p.wo, p.co).flat()]);
  if (type == 0) {
    // seed: fp32(residual + bias)
    const float seed = bias ? add_q(res, bf16_to_f32(bias[oc])) : res;
    out[i] = act_bf16(conv_acc(p, oy, ox, oc, f32_bits(seed)), Act{}, oc);
  } else {
    const uint32_t acc = conv_acc(p, oy, ox, oc, bias_bits(bias, NPU_BF16, oc));
    const float v = bf16_to_f32(act_bf16(acc, type == 1 ? act : Act{}, oc));
    float sum = before ? add_q(res, chain_act(v, act)) : add_q(v, res);
    if (type != 1 && !before) sum = chain_act(sum, act);
    out[i] = f32_to_bf16(sum, kHalfEven, kFtzIn);
  }
}

__global__ void depthwise_kernel(int64_t total, const uint16_t* ifm, const void* wts,
                                 npu_dtype wts_type, const uint16_t* bias, uint16_t* out, int64_t w,
                                 int64_t c, int64_t kh, int64_t kw, int64_t wo, int stride_h,
                                 int stride_w, Act act) {
  NPU_TID_OF(total);
  const int64_t oc = i % c, ox = (i / c) % wo, oy = i / (c * wo);
  float acc = bias ? bf16_to_f32(bias[oc]) : 0.0f;
  for (int64_t y = 0; y < kh; ++y)
    for (int64_t x = 0; x < kw; ++x)
      acc = fma_q(bf16_to_f32(ifm[((oy * stride_h + y) * w + ox * stride_w + x) * c + oc]),
                  load_float(wts, wts_type, (y * kw + x) * c + oc), acc);
  out[i] = act_bf16(f32_bits(acc), act, oc);
}

bool relu_code(int a) { return a >= kActNone && a <= kActRelu6; }

// An alpha as the scalar cast of the core rounds it.
float bf16_alpha(float v) { return scalar_cast(v, NPU_BF16, kHalfEven); }

// m / n may be 0 (no output); k is the reduction length.
int gemm(void* stream, const void* a, const void* b, const void* bias, npu_dtype bias_type,
         void* out, int64_t m, int64_t k, int64_t n, const Act& act, int transpose = 0,
         OutQdq q = {}) {
  if (any_null(a, b, out) || (bias_type != NPU_BF16 && bias_type != NPU_F32) || m < 0 || k < 1 ||
      n < 0)
    return -1;
  return launch(stream, elems(m, n), gemm_kernel, a, b, bias, bias_type, out, m, k, n, act,
                transpose, q);
}

// The gemm of the kernels with no activation but ReLU / ReLU6.
int gemm_relu(void* stream, const void* a, const void* b, const void* bias, npu_dtype bias_type,
              void* out, int64_t m, int64_t k, int64_t n, int activation, int transpose = 0,
              OutQdq q = {}) {
  if (!relu_code(activation)) return -1;
  return gemm(stream, a, b, bias, bias_type, out, m, k, n, Act{activation}, transpose, q);
}

// The geometry of a convolution with strides 1, 2 or 4; false for arguments no kernel takes.
bool make_conv(const void* ifm, const void* wts, int64_t h, int64_t w, int64_t ci, int64_t kh,
               int64_t kw, int64_t co, int stride_h, int stride_w, int64_t kh_sv, ConvBf16* p) {
  *p = {static_cast<const uint16_t*>(ifm),
        static_cast<const uint16_t*>(wts),
        w,
        ci,
        kh,
        kw,
        co,
        0,
        0,
        kh_sv,
        stride_h,
        stride_w};
  return !any_null(ifm, wts) && ci >= 1 && co >= 1 && kh_sv >= 1 &&
         (stride_1_2(stride_h) || stride_h == 4) && (stride_1_2(stride_w) || stride_w == 4) &&
         window_out(h, w, kh, kw, stride_h, stride_w, &p->ho, &p->wo);
}

int conv(void* stream, const void* ifm, const void* wts, const void* bias, void* out, int64_t h,
         int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
         int64_t kh_sv, const Act& act) {
  ConvBf16 p;
  if (!make_conv(ifm, wts, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv, &p) || !out) return -1;
  return launch(stream, elems(p.ho, p.wo, co), conv_kernel, p, bias, out, act);
}

int depthwise(void* stream, const void* ifm, const void* wts, npu_dtype wts_type, const void* bias,
              void* out, int64_t h, int64_t w, int64_t c, int64_t kh, int64_t kw, int stride_h,
              int stride_w, float alpha, int activation) {
  int64_t ho, wo;
  if (any_null(ifm, wts, out) || (wts_type != NPU_BF16 && wts_type != NPU_F32) || c < 1 ||
      elems(kh, kw) < 2 || !stride_1_2(stride_h) || !stride_1_2(stride_w) ||
      !window_out(h, w, kh, kw, stride_h, stride_w, &ho, &wo) ||
      !(relu_code(activation) || activation == kActLrelu))
    return -1;
  return launch(stream, elems(ho, wo, c), depthwise_kernel, ifm, wts, wts_type, bias, out, w, c, kh,
                kw, wo, stride_h, stride_w, Act{activation, bf16_alpha(alpha)});
}

}  // namespace

extern "C" {

int npu_gemm_bf16x16(void* stream, const void* a, const void* b, const void* bias,
                     npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                     int activation, float lrelu_alpha) {
  if (activation == kActGelu)
    return gemm(stream, a, b, bias, bias_type, out, m, k, n, Act{kActGelu});
  if (activation == kActLrelu) {
    // the core rounds the alpha half away on its bit pattern
    const uint32_t alpha = (f32_bits(lrelu_alpha) + 0x8000u) & 0xffff0000u;
    return gemm(stream, a, b, bias, bias_type, out, m, k, n,
                Act{kActLreluF32, bf16_alpha(bits_f32(alpha))});
  }
  return gemm_relu(stream, a, b, bias, bias_type, out, m, k, n, activation);
}

int npu_gemm_bf16x16_buffer(void* stream, const void* a, const void* b, const void* bias,
                            npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                            int activation) {
  return gemm_relu(stream, a, b, bias, bias_type, out, m, k, n, activation);
}

int npu_gemm_bf16x16_ifm_reuse(void* stream, const void* a, const void* b, const void* bias,
                               npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                               int activation) {
  return gemm_relu(stream, a, b, bias, bias_type, out, m, k, n, activation);
}

int npu_gemm_bf16x16_transposed(void* stream, const void* a, const void* b, const void* bias,
                                npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                                int activation) {
  return gemm_relu(stream, a, b, bias, bias_type, out, m, k, n, activation, 1);
}

int npu_gemm_quant_dequant_bf16x16(void* stream, const void* a, const void* b, const void* bias,
                                   npu_dtype bias_type, void* out, int64_t m, int64_t k,
                                   int64_t n, float quant_mult, float dequant_mult,
                                   float zero_point, int qdq_sign, int activation) {
  const float lo = qdq_sign ? -32768.0f : 0.0f, hi = qdq_sign ? 32767.0f : 65535.0f;
  if ((qdq_sign != 0 && qdq_sign != 1) || !(zero_point >= lo && zero_point <= hi)) return -1;
  return gemm_relu(stream, a, b, bias, bias_type, out, m, k, n, activation, 0,
                   {true, quant_mult, dequant_mult, zero_point, qdq_sign ? NPU_I16 : NPU_U16});
}

int npu_gemm_quant_dequant_bf16x16_ifm_reuse(void* stream, const void* a, const void* b,
                                             const void* bias, npu_dtype bias_type, void* out,
                                             int64_t m, int64_t k, int64_t n, float quant_mult,
                                             float dequant_mult, float zero_point, int qdq_sign,
                                             int activation) {
  return npu_gemm_quant_dequant_bf16x16(stream, a, b, bias, bias_type, out, m, k, n, quant_mult,
                                        dequant_mult, zero_point, qdq_sign, activation);
}

int npu_gemm_w4_bf16_stream(void* stream, const void* a, const void* q, const void* zp,
                            const void* scale, void* out, int64_t k, int64_t n, int group_size) {
  if (any_null(a, q, zp, scale, out) || n < 0 ||
      (group_size != 32 && group_size != 64 && group_size != 128) || k < 64 || k % 64 ||
      k % group_size || elems(k, n) < 0)
    return -1;
  return launch(stream, n, gemm_w4_kernel, a, q, zp, scale, out, k, group_size);
}

int npu_conv_bf16x16(void* stream, const void* ifm, const void* wts, const void* bias,
                     const void* slope, void* out, int64_t h, int64_t w, int64_t ci, int64_t kh,
                     int64_t kw, int64_t co, int stride_h, int stride_w, int64_t kh_sv,
                     int activation, float activation_coeff0, float activation_coeff1) {
  if (stride_h > 2 || stride_w > 2) return -1;
  Act act{activation, 0.0f, 0.0f, static_cast<const float*>(slope)};
  if (activation == kActClip) {
    act.c0 = acc_to_bf16(activation_coeff0);
    act.c1 = acc_to_bf16(activation_coeff1);
  } else if (activation == kActLrelu) {
    act.c0 = bf16_alpha(activation_coeff0);
  } else if (!relu_code(activation) && !(activation == kActPrelu && slope)) {
    return -1;
  }
  return conv(stream, ifm, wts, bias, out, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv, act);
}

int npu_conv_bf16x16_buffer(void* stream, const void* ifm, const void* wts, const void* bias,
                            void* out, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                            int64_t co, int stride_h, int stride_w, int64_t kh_sv,
                            float lrelu_alpha, int activation) {
  if (!relu_code(activation) && activation != kActLrelu) return -1;
  return conv(stream, ifm, wts, bias, out, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv,
              Act{activation, bf16_alpha(lrelu_alpha)});
}

int npu_conv_add_bf16x16(void* stream, const void* ifm, const void* ifm2, const void* wts,
                         const void* bias, void* out, int64_t h, int64_t w, int64_t ci, int64_t kh,
                         int64_t kw, int64_t co, int64_t h2, int64_t w2, int stride_h, int stride_w,
                         int64_t kh_sv, int activation_type, int activation, int act_before_add,
                         float activation_coeff0, float activation_coeff1) {
  const int type = activation_type, a = activation;
  const bool act_ok = type == 0   ? a == kActNone
                      : type == 1 ? a == kActNone || a == kActRelu
                      : type == 3 ? a == kActLrelu
                                  : type == 8 && (a == kActRelu || a == kActRelu6 || a == kActClip);
  Act act{a, activation_coeff0, activation_coeff1};
  if (type == 8 && a != kActClip) {
    act.c0 = 0.0f;
    act.c1 = a == kActRelu ? max_finite(NPU_F32) : 6.0f;
  }
  ConvBf16 p;
  if (!make_conv(ifm, wts, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv, &p) || stride_h > 2 ||
      stride_w > 2 || any_null(ifm2, out) || !act_ok ||
      (act_before_add != 0 && (act_before_add != 1 || type != 3)))
    return -1;
  // an empty output takes an ifm2 of any height and width
  const int64_t full[3] = {p.ho ? p.ho : h2, p.wo ? p.wo : w2, co}, shape[3] = {h2, w2, co};
  const int bcast = bcast_check(full, shape);
  if (bcast < 0 || (type != 0 && (h2 != full[0] || w2 != full[1]))) return -1;
  return launch(stream, elems(p.ho, p.wo, co), conv_add_kernel, p, bias, ifm2, out, bcast, type,
                act_before_add, act);
}

int npu_depthwise_conv_bf16x16(void* stream, const void* ifm, const void* wts, npu_dtype wts_type,
                               const void* bias, void* out, int64_t h, int64_t w, int64_t c,
                               int64_t kh, int64_t kw, int stride_h, int stride_w, float alpha,
                               int activation) {
  return depthwise(stream, ifm, wts, wts_type, bias, out, h, w, c, kh, kw, stride_h, stride_w,
                   alpha, activation);
}

int npu_depthwise_conv_bf16x16_c32(void* stream, const void* ifm, const void* wts,
                                   const void* bias, void* out, int64_t h, int64_t w, int64_t c,
                                   int64_t kh, int64_t kw, int stride_h, int stride_w,
                                   float alpha, int activation) {
  return depthwise(stream, ifm, wts, NPU_BF16, bias, out, h, w, c, kh, kw, stride_h, stride_w,
                   alpha, activation);
}

}  // extern "C"

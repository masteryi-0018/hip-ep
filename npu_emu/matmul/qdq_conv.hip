/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Kernels and entry points for matmul/qdq_conv.h. One thread per output element.
 */
#include <hip/hip_runtime.h>

#include "common/act.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/npu_emu.h"
#include "common/quant.h"
#include "common/window.h"
#include "matmul/qdq_conv.h"
#include "matmul/silu_device.h"

using namespace npu_emu;

namespace {

// Geometry and QDQ words of one convolution; depthwise has ci = co channels.
struct ConvQdq {
  const void* ifm;
  npu_dtype ifm_type;
  const void* wts;
  npu_dtype wts_type;
  int64_t w, ci, kh, kw, co, wo;  // wo: set by conv_outputs
  int stride_h, stride_w, k_opt;
  const float *c0, *c1, *c2;
};

// Pixel index in the input of the first tap of output element i.
__device__ inline int64_t first_pixel(const ConvQdq& p, int64_t i) {
  const int64_t ox = (i / p.co) % p.wo, oy = i / (p.co * p.wo);
  return oy * p.stride_h * p.w + ox * p.stride_w;
}

// fp32 QDQ accumulator of output element i, before the activation.
template <bool kSplit16>
__device__ float conv_qdq_value(const ConvQdq& p, int64_t i) {
  const int64_t oc = i % p.co, base = first_pixel(p, i);
  int64_t conv_lo = 0, conv_hi = 0;
  // fp32 window sum of the channel sums, one add per tap: row-major in sum[0], or (k_opt)
  // column 0 in sum[0] and the other columns alternating between sum[1] and sum[2].
  float sum[3] = {0.0f, 0.0f, 0.0f};
  for (int64_t y = 0; y < p.kh; ++y) {
    for (int64_t x = 0; x < p.kw; ++x) {
      const int64_t pix = (base + y * p.w + x) * p.ci;
      const int64_t wrow = (y * p.kw + x) * p.ci;
      int64_t ch_lo = 0, ch_hi = 0;
      for (int64_t c = 0; c < p.ci; ++c) {
        const int64_t v = load_int(p.ifm, p.ifm_type, pix + c);
        const int64_t g = load_int(p.wts, p.wts_type, (wrow + c) * p.co + oc);
        if (kSplit16) {
          ch_lo += v & 255;
          ch_hi += v >> 8;
          conv_lo += (v & 255) * g;
          conv_hi += (v >> 8) * g;
        } else {
          ch_lo += v;
          conv_lo += v * g;
        }
      }
      const float cs = fma_q(int_f32(ch_hi), 256.0f, int_f32(ch_lo));
      float& s = sum[p.k_opt && x ? 1 + (x - 1) % 2 : 0];
      s = add_q(s, cs);
    }
  }
  // each product plane is its own 32-bit accumulator
  conv_lo = wrap32(conv_lo), conv_hi = wrap32(conv_hi);
  float v;
  if (kSplit16) {
    const float g = mac_exact(conv_hi, 256.0f, int_f32(conv_lo));
    v = fma_q(g, p.c2[oc], p.c0[oc]);
  } else {
    v = mac_exact(conv_lo, p.c2[oc], p.c0[oc]);
  }
  if (p.c1) v = fma_q(add_q(add_q(sum[0], sum[1]), sum[2]), p.c1[oc], v);
  return v;
}

template <bool kSplit16>
__global__ void conv_qdq_kernel(int64_t n, ConvQdq p, void* out, npu_dtype out_type,
                                int act, float act0, float act1, const float* slope) {
  NPU_TID;
  const float v = conv_qdq_value<kSplit16>(p, i);
  store_int(out, out_type, i,
            activate_out(v, act, act0, act1, slope ? slope[i % p.co] : 0.0f, out_type));
}

__global__ void conv_q_silu_kernel(int64_t n, ConvQdq p, void* out, npu_dtype out_type,
                                   SiluQ silu) {
  NPU_TID;
  store_int(out, out_type, i, silu(requant_tail(conv_qdq_value<false>(p, i), out_type), out_type));
}

// k_opt selects the kernel's window-sum order of the 3 x 3 / 7 x 7 (and the single-tap 1 x 1)
// specializations, which exist only with c1.
bool k_opt_ok(const ConvQdq& p) {
  return p.k_opt == 0 ||
         (p.k_opt == 1 && p.c1 && p.kh == p.kw && (p.kh == 1 || p.kh == 3 || p.kh == 7));
}

// Output elements of the convolution p of an image of height h (sets p->wo), -1 for arguments
// the kernels reject. `bits`: the width of ifm and out.
int64_t conv_outputs(ConvQdq* p, int64_t h, const void* out, npu_dtype out_type, int bits) {
  int64_t ho;
  if (any_null(p->ifm, p->wts, out, p->c0, p->c2) || !is_int_bits(p->ifm_type, bits) ||
      !is_i8(p->wts_type) || !is_int_bits(out_type, bits) || p->ci < 1 || p->co < 1 ||
      !k_opt_ok(*p) || !window_out(h, p->w, p->kh, p->kw, p->stride_h, p->stride_w, &ho, &p->wo))
    return -1;
  return elems(ho, p->wo, p->co);
}

template <bool kSplit16>
int conv_qdq(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
             npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h, int64_t w, int64_t ci,
             int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w, int k_opt,
             const float* c0, const float* c1, const float* c2, int act, float act0,
             float act1, const float* slope) {
  if (!(act == kQdqActNone || act == kQdqActClip || act == kQdqActLrelu || act == kQdqActPrelu) ||
      (act == kQdqActPrelu) != (slope != nullptr))
    return -1;
  ConvQdq p{ifm, ifm_type, wts,      wts_type, w,     ci, kh, kw,
            co,  0,        stride_h, stride_w, k_opt, c0, c1, c2};
  const int64_t n = conv_outputs(&p, h, out, out_type, kSplit16 ? 16 : 8);
  return launch(stream, n, conv_qdq_kernel<kSplit16>, p, out, out_type, act, act0, act1, slope);
}

// Residual add after the convolution: v = mac(ifm2, c1, fma(conv, c0, c2)), or with
// residual_first (and requant_conv) v = mac(conv, c0, mac(ifm2, c1, c2)).
struct AddQdq {
  const void* ifm2;
  npu_dtype ifm2_type;
  float c0, c1, c2;
  int act;
  float act0, act1;
  int act_before_add;
  bool requant_conv;  // the convolution is requantized to the output type before the add
  bool residual_first;
};

template <bool kSplit16>
__global__ void conv_qdq_add_kernel(int64_t n, ConvQdq p, AddQdq a, void* out,
                                    npu_dtype out_type) {
  NPU_TID;
  float v = conv_qdq_value<kSplit16>(p, i);
  if (a.act_before_add) v = activate_f32(v, a.act, a.act0, a.act1);
  const int64_t res = load_int(a.ifm2, a.ifm2_type, i);
  if (a.requant_conv) {
    const int64_t q = requant_tail(v, out_type);
    v = a.residual_first ? mac_exact(q, a.c0, mac_exact(res, a.c1, a.c2))
                         : mac_exact(res, a.c1, mac_exact(q, a.c0, a.c2));
  } else {
    v = mac_exact(res, a.c1, fma_q(v, a.c0, a.c2));
  }
  store_int(out, out_type, i,
            activate_out(v, a.act_before_add ? kQdqActNone : a.act, a.act0, a.act1, 0.0f,
                         out_type));
}

template <bool kSplit16>
int conv_qdq_add(void* stream, ConvQdq p, int64_t h, const AddQdq& a, void* out,
                 npu_dtype out_type) {
  const int bits = kSplit16 ? 16 : 8;
  // CLIP exists only on the 8-bit kernel; an activation before the add only as LRELU.
  const bool act_ok =
      a.act == kQdqActNone || a.act == kQdqActLrelu || (!kSplit16 && a.act == kQdqActClip);
  if (!a.ifm2 || !is_int_bits(a.ifm2_type, bits) || !act_ok ||
      (a.act_before_add != 0 && a.act_before_add != 1) ||
      (a.act_before_add && a.act != kQdqActLrelu))
    return -1;
  const int64_t n = conv_outputs(&p, h, out, out_type, bits);
  return launch(stream, n, conv_qdq_add_kernel<kSplit16>, p, a, out, out_type);
}

// A second quantization of the depthwise output, clamp(q * c1 + c0, lo, hi).
struct ClipQ {
  bool on;
  float c1, c0, lo, hi;
};

__global__ void qdq_dwc_kernel(int64_t n, ConvQdq p, int zp_w, int actv_sum, void* out,
                               npu_dtype out_type, int act, float act0, float act1, ClipQ q) {
  NPU_TID;
  const int64_t oc = i % p.co, base = first_pixel(p, i);
  int64_t conv = 0, conv_lo = 0, conv_hi = 0, s = 0, s_lo = 0, s_hi = 0;
  for (int64_t y = 0; y < p.kh; ++y)
    for (int64_t x = 0; x < p.kw; ++x) {
      const int64_t v = load_int(p.ifm, p.ifm_type, (base + y * p.w + x) * p.co + oc);
      const int64_t g = load_int(p.wts, p.wts_type, (y * p.kw + x) * p.co + oc);
      conv += v * g;
      conv_lo += (v & 255) * g;
      conv_hi += (v >> 8) * g;
      s += v;
      s_lo += v & 255;
      s_hi += v >> 8;
    }
  conv = wrap32(conv), conv_lo = wrap32(conv_lo), conv_hi = wrap32(conv_hi);
  s = wrap32(zp_w * s), s_lo = wrap32(zp_w * s_lo), s_hi = wrap32(zp_w * s_hi);
  float acc;
  if (is_i16(p.ifm_type)) {
    acc = mac_exact(conv_hi, 256.0f, int_f32(conv_lo));
    if (actv_sum) {
      acc = mac_exact(-s_hi, 256.0f, acc);
      acc = mac_exact(-s_lo, 1.0f, acc);
    }
  } else {
    acc = int_f32(conv);
    if (actv_sum) acc = mac_exact(-s, 1.0f, acc);
  }
  const float v = fma_q(acc, p.c2[oc], p.c0[oc]);
  const bool clip = act == kQdqActClip;  // an integer clamp behind the output conversion
  int64_t r = activate_out(v, clip ? kQdqActNone : act, act0, act1, 0.0f, out_type);
  if (clip) r = min(max(r, requant_tail(act0, out_type)), requant_tail(act1, out_type));
  if (q.on) r = activate_out(mac_exact(r, q.c1, q.c0), kQdqActClip, q.lo, q.hi, 0.0f, out_type);
  store_int(out, out_type, i, r);
}

int qdq_dwc(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts, npu_dtype wts_type,
            void* out, npu_dtype out_type, int bits, int64_t h, int64_t w, int64_t c, int64_t kh,
            int64_t kw, int stride_h, int stride_w, int zp_w, int actv_sum, const float* c0,
            const float* c2, int activation, float act0, float act1, const ClipQ& q = {}) {
  // The weight zero point is held in one weight byte, read with the weights' signedness.
  if (!fits(zp_w, wts_type) || (actv_sum != 0 && actv_sum != 1) ||
      !(activation == kQdqActNone || activation == kQdqActClip || activation == kQdqActLrelu))
    return -1;
  ConvQdq p{ifm, ifm_type, wts,      wts_type, w, c,  kh,      kw,
            c,   0,        stride_h, stride_w, 0, c0, nullptr, c2};
  const int64_t n = conv_outputs(&p, h, out, out_type, bits);
  return launch(stream, n, qdq_dwc_kernel, p, zp_w, actv_sum, out, out_type, activation, act0, act1,
                q);
}

}  // namespace

extern "C" {

int npu_conv_qdq_int8x8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                        npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h,
                        int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co,
                        int stride_h, int stride_w, int k_opt, const float* c0,
                        const float* c1, const float* c2, int activation,
                        float act0, float act1, const float* slope) {
  return conv_qdq<false>(stream, ifm, ifm_type, wts, wts_type, out, out_type, h, w, ci, kh, kw,
                         co, stride_h, stride_w, k_opt, c0, c1, c2, activation, act0, act1, slope);
}

int npu_conv_qdq_int16x8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                         npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h,
                         int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co,
                         int stride_h, int stride_w, int k_opt, const float* c0,
                         const float* c1, const float* c2, int activation,
                         float act0, float act1, const float* slope) {
  return conv_qdq<true>(stream, ifm, ifm_type, wts, wts_type, out, out_type, h, w, ci, kh, kw,
                        co, stride_h, stride_w, k_opt, c0, c1, c2, activation, act0, act1, slope);
}

int npu_qdq_conv_q_a8w8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                        npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h, int64_t w,
                        int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                        int k_opt, const float* c0, const float* c1, const float* c2, int silu_zp,
                        float silu_q_zp, float silu_ka, float silu_c, float silu_kdsp) {
  if (!fits(silu_zp, out_type)) return -1;
  ConvQdq p{ifm, ifm_type, wts,      wts_type, w,     ci, kh, kw,
            co,  0,        stride_h, stride_w, k_opt, c0, c1, c2};
  const int64_t n = conv_outputs(&p, h, out, out_type, 8);
  return launch(stream, n, conv_q_silu_kernel, p, out, out_type,
                SiluQ{silu_zp, silu_q_zp, silu_ka, silu_c, silu_kdsp});
}

int npu_qdq_conv_add_a8w8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                          npu_dtype wts_type, const void* ifm2, npu_dtype ifm2_type, void* out,
                          npu_dtype out_type, int64_t h, int64_t w, int64_t ci, int64_t kh,
                          int64_t kw, int64_t co, int stride_h, int stride_w, int k_opt,
                          const float* c0, const float* c1, const float* c2, float add_c0,
                          float add_c1, float add_c2, int act_before_add, int activation,
                          float act0, float act1) {
  const ConvQdq p{ifm, ifm_type, wts,      wts_type, w,     ci, kh, kw,
                  co,  0,        stride_h, stride_w, k_opt, c0, c1, c2};
  const AddQdq a{ifm2, ifm2_type, add_c0,         add_c1, add_c2, activation,
                 act0, act1,      act_before_add, false,  false};
  return conv_qdq_add<false>(stream, p, h, a, out, out_type);
}

int npu_qdq_conv_add_a16w8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                           npu_dtype wts_type, const void* ifm2, npu_dtype ifm2_type,
                           void* out, npu_dtype out_type, int64_t h, int64_t w, int64_t ci,
                           int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                           int k_opt, const float* c0, const float* c1, const float* c2,
                           float add_c0, float add_c1, float add_c2, int act_before_add,
                           int activation, float act0, float act1) {
  const ConvQdq p{ifm, ifm_type, wts,      wts_type, w,     ci, kh, kw,
                  co,  0,        stride_h, stride_w, k_opt, c0, c1, c2};
  const AddQdq a{ifm2, ifm2_type, add_c0,         add_c1, add_c2, activation,
                 act0, act1,      act_before_add, false,  false};
  return conv_qdq_add<true>(stream, p, h, a, out, out_type);
}

int npu_qdq_conv_q_add_a8w8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                            npu_dtype wts_type, const void* ifm2, npu_dtype ifm2_type, void* out,
                            npu_dtype out_type, int64_t h, int64_t w, int64_t ci, int64_t kh,
                            int64_t kw, int64_t co, int stride_h, int stride_w, const float* c0,
                            const float* c2, float add_c0, float add_c1, float add_c2,
                            int residual_first) {
  if (residual_first != 0 && residual_first != 1) return -1;
  const ConvQdq p{ifm, ifm_type, wts,      wts_type, w, ci, kh,      kw,
                  co,  0,        stride_h, stride_w, 0, c0, nullptr, c2};
  const AddQdq a{ifm2, ifm2_type,          add_c0, add_c1, add_c2, kQdqActNone, 0.0f, 0.0f, 0,
                 true, residual_first != 0};
  return conv_qdq_add<false>(stream, p, h, a, out, out_type);
}

int npu_qdq_dwc_int8x8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                       npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h, int64_t w,
                       int64_t c, int64_t kh, int64_t kw, int stride_h, int stride_w, int zp_w,
                       int actv_sum, const float* c0, const float* c2, int activation,
                       float act0, float act1) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 8, h, w, c, kh, kw,
                 stride_h, stride_w, zp_w, actv_sum, c0, c2, activation, act0, act1);
}

int npu_qdq_dwc_int16x8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                        npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h, int64_t w,
                        int64_t c, int64_t kh, int64_t kw, int stride_h, int stride_w, int zp_w,
                        int actv_sum, const float* c0, const float* c2, int activation,
                        float act0, float act1) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 16, h, w, c, kh, kw,
                 stride_h, stride_w, zp_w, actv_sum, c0, c2, activation, act0, act1);
}

int npu_depthwise_conv_a8w8_s1(void* stream, const void* ifm, npu_dtype ifm_type,
                               const void* wts, npu_dtype wts_type, void* out,
                               npu_dtype out_type, int64_t h, int64_t w, int64_t c, int zp_w,
                               const float* c0, const float* c2, int activation, float act0,
                               float act1) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 8, h, w, c, 3, 3, 1, 1,
                 zp_w, 1, c0, c2, activation, act0, act1);
}

int npu_depthwise_conv_a8w8_s2(void* stream, const void* ifm, npu_dtype ifm_type,
                               const void* wts, npu_dtype wts_type, void* out,
                               npu_dtype out_type, int64_t h, int64_t w, int64_t c, int zp_w,
                               const float* c0, const float* c2, int activation, float act0,
                               float act1) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 8, h, w, c, 3, 3, 2, 2,
                 zp_w, 1, c0, c2, activation, act0, act1);
}

int npu_depthwise_conv_a16w8_s1(void* stream, const void* ifm, npu_dtype ifm_type,
                                const void* wts, npu_dtype wts_type, void* out,
                                npu_dtype out_type, int64_t h, int64_t w, int64_t c, int zp_w,
                                int actv_sum, const float* c0, const float* c2, int activation,
                                float act0, float act1) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 16, h, w, c, 3, 3, 1, 1,
                 zp_w, actv_sum, c0, c2, activation, act0, act1);
}

int npu_depthwise_conv_a16w8_s2(void* stream, const void* ifm, npu_dtype ifm_type,
                                const void* wts, npu_dtype wts_type, void* out,
                                npu_dtype out_type, int64_t h, int64_t w, int64_t c, int zp_w,
                                int actv_sum, const float* c0, const float* c2, int activation,
                                float act0, float act1) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 16, h, w, c, 3, 3, 2, 2,
                 zp_w, actv_sum, c0, c2, activation, act0, act1);
}

int npu_depthwise_conv_q_a8w8_s1(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                                 npu_dtype wts_type, void* out, npu_dtype out_type, int64_t h,
                                 int64_t w, int64_t c, int zp_w, const float* c0, const float* c2,
                                 float q_c1, float q_c0, float q_min, float q_max) {
  return qdq_dwc(stream, ifm, ifm_type, wts, wts_type, out, out_type, 8, h, w, c, 3, 3, 1, 1, zp_w,
                 1, c0, c2, kQdqActNone, 0.0f, 0.0f, ClipQ{true, q_c1, q_c0, q_min, q_max});
}

}  // extern "C"

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Kernels and entry points for matmul/xint8_conv.h. One thread per output element.
 */
#include <hip/hip_runtime.h>

#include <algorithm>

#include "common/act.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/nlf.h"
#include "common/npu_emu.h"
#include "common/quant.h"
#include "common/window.h"
#include "matmul/silu_device.h"
#include "matmul/xint8_conv.h"
#include "nonlinear/gelu.h"

using namespace npu_emu;

// The LReLU paths round every fp32 operation separately.

namespace {

// Geometry of one convolution; depthwise has ci = co channels.
struct Geom {
  int64_t w, ci, kh, kw, co, ho, wo;
  int stride_h, stride_w;
};

// Pixel index in the input of the first tap of output pixel `pix`.
__device__ inline int64_t first_pixel(const Geom& g, int64_t pix) {
  return pix / g.wo * g.stride_h * g.w + pix % g.wo * g.stride_w;
}

// v << shift saturated to int32, the UPS of a bias or residual (a negative shift floors).
__device__ inline int64_t ups32(int64_t v, int shift) {
  return saturate(shift_round(v, -shift, kFloor), NPU_I32);
}

// The start value of the accumulators: an int16 bias shifted by `shift`, an int32 bias as it is,
// 0 without one.
struct Bias {
  const void* p;
  npu_dtype type;
  int shift;
  __device__ int64_t at(int64_t c) const {
    if (!p) return 0;
    const int64_t b = load_int(p, type, c);
    return type == NPU_I32 ? b : ups32(b, shift);
  }
  bool ok() const { return (type == NPU_I16 || type == NPU_I32) && fits(shift, NPU_I8); }
};

// conv + bias of output pixel `pix`, channel oc, in a 32-bit accumulator.
__device__ inline int64_t conv_at(const Geom& g, const void* ifm, npu_dtype ifm_type,
                                  const int8_t* wts, const Bias& bias, int64_t pix, int64_t oc) {
  const int64_t base = first_pixel(g, pix);
  int64_t acc = bias.at(oc);
  for (int64_t y = 0; y < g.kh; ++y)
    for (int64_t x = 0; x < g.kw; ++x) {
      const int64_t tap = (base + y * g.w + x) * g.ci;
      const int64_t wrow = (y * g.kw + x) * g.ci;
      for (int64_t c = 0; c < g.ci; ++c)
        acc += load_int(ifm, ifm_type, tap + c) * int64_t(wts[(wrow + c) * g.co + oc]);
    }
  return wrap32(acc);
}

// The same for channel c of a depthwise convolution of g.ci channels.
__device__ inline int64_t dwconv_at(const Geom& g, const int8_t* ifm, const int8_t* wts,
                                    const Bias& bias, int64_t pix, int64_t c) {
  const int64_t base = first_pixel(g, pix);
  int64_t acc = bias.at(c);
  for (int64_t y = 0; y < g.kh; ++y)
    for (int64_t x = 0; x < g.kw; ++x)
      acc +=
          int64_t(ifm[(base + y * g.w + x) * g.ci + c]) * int64_t(wts[(y * g.kw + x) * g.ci + c]);
  return wrap32(acc);
}

// The 1x1 convolution to channel oc of co behind another stage: acc + sum of x(c) * wts[c][oc].
template <typename X>
__device__ int64_t conv1x1_of(X x, int64_t acc, const int8_t* wts, int64_t ci, int64_t co,
                              int64_t oc) {
  for (int64_t c = 0; c < ci; ++c) acc += x(c) * int64_t(wts[c * co + oc]);
  return wrap32(acc);
}

// The fp32 LReLU output stage: max(A, alpha * A + offset), each operation rounded once, then the
// float -> int conversion with the scale 2^-shift: rounded once, half to even, saturated to t.
__device__ inline int64_t lrelu_out(int64_t a, float alpha, float offset, int shift, npu_dtype t) {
  const float v = vmax(int_f32(a), add_q(mac_exact(a, alpha, 0.0f), offset));
  return float_to_int(v, t, -shift, kHalfEven);
}

// max_value 255 clamps nothing: the SRS result is in the range of out_type.
__global__ void xint8_dwc_kernel(int64_t n, const int8_t* ifm, const int8_t* wts, Bias bias,
                                 void* out, npu_dtype out_type, Geom g, int shift_out,
                                 int max_value, Rnd rnd) {
  NPU_TID;
  const int64_t a = dwconv_at(g, ifm, wts, bias, i / g.co, i % g.co);
  store_int(out, out_type, i, min(srs(a, shift_out, out_type, rnd), int64_t(max_value)));
}

// pw_shift: the output shift of the activation, shift_out or shift_lrelu_pos.
__global__ void xint8_dwc_pw_kernel(int64_t n, const int8_t* ifm, const int8_t* dwc_wts,
                                    Bias dwc_bias, const int8_t* pw_wts, Bias pw_bias, int8_t* out,
                                    Geom g, int dwc_shift_out, int pw_shift, bool lrelu,
                                    float lrelu_alpha) {
  NPU_TID;
  const int64_t oc = i % g.co;
  auto dwc = [&](int64_t c) {
    return srs(dwconv_at(g, ifm, dwc_wts, dwc_bias, i / g.co, c), dwc_shift_out, NPU_I8);
  };
  const int64_t a = conv1x1_of(dwc, pw_bias.at(oc), pw_wts, g.ci, g.co, oc);
  out[i] =
      int8_t(lrelu ? lrelu_out(a, lrelu_alpha, 0.0f, pw_shift, NPU_I8) : srs(a, pw_shift, NPU_I8));
}

struct ConvAdd {
  int lrelu_alpha, max_value, shift_lrelu_pos, shift_lrelu_neg, shift_out;
  int shift_in, shift_in1, shift_res, has_conv_output_q, activation;
  int mac_coeff, mac_shift_x0, mac_shift_out;
};

// The output of the accumulator a and the residual x for activation 0, 1 and 2.
__device__ inline int64_t residual_add(int64_t a, int64_t x, const ConvAdd& p) {
  const bool clamp = p.activation != 0;
  const int64_t q8 = srs(a, p.shift_in, NPU_I8);
  // has_conv_output_q 2 drops the power of two common to the three scales before the add
  int m = min(min(p.shift_in, p.shift_in1), p.shift_out);
  if (p.has_conv_output_q != 2 || m < 0 || p.shift_in - m > 7) m = 0;
  const int64_t q = p.has_conv_output_q ? ups32(q8, p.shift_in - m) : a;
  int64_t s = wrap32(q + ups32(x, p.shift_in1 - m));
  if (clamp) s = min(s, shift_round(p.max_value, m - p.shift_out, kFloor));
  return clamp64(shift_round(s, p.shift_out - m, kHalfEven), clamp ? 0 : -128, 127);
}

__global__ void xint8_conv_add_kernel(int64_t n, const int8_t* ifm, const int8_t* ifm2,
                                      const int8_t* wts, Bias bias, const int8_t* x0, int8_t* out,
                                      Geom g, ConvAdd p) {
  NPU_TID;
  const int64_t a = conv_at(g, ifm, NPU_I8, wts, bias, i / g.co, i % g.co);
  // The result is int8 (ReLU / ReLU6: clamped below at 0) also when it feeds the mac stage.
  int64_t r;
  if (p.activation == 3) {
    const int64_t neg = min(srs(a, p.shift_lrelu_neg, NPU_I16), int64_t(0));
    const int64_t pos = srs(a, p.shift_lrelu_pos, NPU_U16);
    const int64_t m = srs(pos, -p.shift_out, NPU_I32, kFloor) + p.lrelu_alpha * neg;
    const int64_t y = srs(m, p.shift_out, NPU_I8);
    const int64_t s = wrap32(ups32(y, p.shift_in) + ups32(ifm2[i], p.shift_in1));
    r = srs(s, p.shift_res, NPU_I8);
  } else {
    r = residual_add(a, ifm2[i], p);
  }
  if (x0) {
    const int64_t m = wrap32(int64_t(p.mac_coeff) * r + ups32(x0[i], p.mac_shift_x0));
    r = srs(m, p.mac_shift_out, NPU_I8);
  }
  out[i] = int8_t(r);
}

// A 1x1 convolution of 64 to 32 channels with int8 output.
struct Distill {
  const int8_t *x, *wts;
  Bias bias;
  int shift_out;
  __device__ int64_t at(int64_t pix, int64_t oc) const {
    auto in = [&](int64_t c) { return int64_t(x[pix * 64 + c]); };
    return srs(conv1x1_of(in, bias.at(oc), wts, 64, 32, oc), shift_out, NPU_I8);
  }
};
struct Distill3 {
  Distill d[3];
};

__global__ void xint8_conv_add_distill_kernel(int64_t n, Distill3 s, const int8_t* c4,
                                              const int8_t* wts, Bias bias, const int8_t* x0,
                                              int8_t* out, ConvAdd p) {
  NPU_TID;
  const int64_t pix = i / 64;
  auto cat = [&](int64_t c) {
    return c < 96 ? s.d[c / 32].at(pix, c % 32) : int64_t(c4[pix * 32 + c - 96]);
  };
  const int64_t oc = i % 64;
  out[i] = int8_t(residual_add(conv1x1_of(cat, bias.at(oc), wts, 128, 64, oc), x0[i], p));
}

// Words of npu_qxint8_conv; activation kActSiluQ is the fused SiLU on the integer output.
constexpr int kActSiluQ = 5;
struct QConv {
  float lrelu_alpha;
  int max_value, shift_lrelu_pos, shift_out;
  float ofm_scale, inv_ofm_scale;
  int ofm_zero_point;
  float output_zero_point_acc;
  int activation;
  SiluQ silu;
};

// The output of the accumulator a.
__device__ inline int64_t qxint8_out(int64_t a, const QConv& p, npu_dtype out_type) {
  int64_t r;
  if (p.activation == 3) {
    // the offset (1 - alpha) * O keeps the slope centred on the output zero point
    const float offset = mul_q(sub_q(1.0f, p.lrelu_alpha), p.output_zero_point_acc);
    r = lrelu_out(a, p.lrelu_alpha, offset, p.shift_lrelu_pos, out_type);
  } else {
    r = srs(a, p.shift_out, out_type);
    if (p.activation == 1 || p.activation == 2)
      r = min(max(r, int64_t(p.ofm_zero_point)), int64_t(p.max_value));
    if (p.activation == 6) {
      // dequantize the saturated conv output, GeLU in fp32, then mul by fp32(1 / s_out)
      // and add the zero point (two roundings), round half to even
      const float zp = int_f32(p.ofm_zero_point);
      const float real = mul_q(sub_q(int_f32(r), zp), p.ofm_scale);
      r = requant_tail(add_q(mul_q(hw_gelu_f32(real), p.inv_ofm_scale), zp), out_type);
    }
    if (p.activation == kActSiluQ) r = p.silu(r, out_type);
  }
  return r;
}

// Each output is the maximum of a pool x pool block of convolution outputs.
__global__ void qxint8_conv_kernel(int64_t n, const void* ifm, npu_dtype ifm_type,
                                   const int8_t* wts, Bias bias, void* out, npu_dtype out_type,
                                   Geom g, QConv p, int pool) {
  NPU_TID;
  const int64_t wo = g.wo / pool, y = i / g.co / wo * pool, x = i / g.co % wo * pool;
  int64_t r = INT64_MIN;
  for (int k = 0; k < pool * pool; ++k) {
    const int64_t pix = (y + k / pool) * g.wo + x + k % pool;
    r = max(r, qxint8_out(conv_at(g, ifm, ifm_type, wts, bias, pix, i % g.co), p, out_type));
  }
  store_int(out, out_type, i, r);
}

// 2 x 2 convolution to 128 channels, 1x1 convolution to 16 and depth-to-space. dense: the 1x1
// stage reads all channels, and phase (i, j) = c / 32 of them the window moved by (i, j);
// otherwise each half of its outputs reads its half of the channels.
__global__ void qxint8_subpixel_kernel(int64_t n, const int8_t* ifm, npu_dtype ifm_type,
                                       const int8_t* wts, Bias bias, int shift_out,
                                       npu_dtype mid_type, const int8_t* pw_wts, Bias pw_bias,
                                       int pw_shift_out, void* out, npu_dtype out_type, Geom g,
                                       bool dense) {
  NPU_TID;
  const int64_t x = i / 4 % (2 * g.wo), y = i / (8 * g.wo);
  const int64_t oc = 8 * (y % 2) + 4 * (x % 2) + i % 4, pix = y / 2 * g.wo + x / 2;
  const int64_t half = dense ? 0 : oc / 8;
  auto mid = [&](int64_t c) {
    const int64_t m = 64 * half + c, phase = dense ? m / 32 : 0;
    const int8_t* in = ifm + (phase / 2 * g.w + phase % 2) * g.ci;
    return srs(conv_at(g, in, ifm_type, wts, bias, pix, m), shift_out, mid_type);
  };
  const int64_t a = dense ? conv1x1_of(mid, pw_bias.at(oc), pw_wts, 128, 16, oc)
                          : conv1x1_of(mid, pw_bias.at(oc), pw_wts + 512 * half, 64, 8, oc % 8);
  store_int(out, out_type, i, srs(a, pw_shift_out, out_type));
}

template <typename... V>
bool all_i8(V... v) {
  return (... && fits(v, NPU_I8));
}

// Fills g; false for sizes, windows or strides the kernels reject. max_k: the largest window side.
bool make_geom(int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h,
               int stride_w, Geom* g, int64_t max_k = INT64_MAX) {
  *g = Geom{w, ci, kh, kw, co, 0, 0, stride_h, stride_w};
  return ci >= 1 && co >= 1 && kw <= max_k && kh <= max_k && stride_1_2(stride_h) &&
         stride_1_2(stride_w) && window_out(h, w, kh, kw, stride_h, stride_w, &g->ho, &g->wo);
}

// The clamp the kernel compares in the output's signedness.
int clamp_word(int max_value, npu_dtype out_type) {
  return out_type == NPU_I8 ? int(int8_t(max_value)) : max_value;
}

int qxint8_conv(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                const Bias& bias, void* out, npu_dtype out_type, const Geom& g, QConv p,
                int pool = 1) {
  if (any_null(ifm, wts, out) || !is_i8(ifm_type) || !is_i8(out_type) || !bias.ok() ||
      !fits(p.max_value, NPU_U8) || !all_i8(p.shift_lrelu_pos, p.shift_out) ||
      !fits(p.ofm_zero_point, out_type) || g.ho % pool || g.wo % pool)
    return -1;
  p.max_value = clamp_word(p.max_value, out_type);
  return launch(stream, elems(g.ho / pool, g.wo / pool, g.co), qxint8_conv_kernel, ifm, ifm_type,
                wts, bias, out, out_type, g, p, pool);
}

int qxint8_subpixel(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                    const Bias& bias, npu_dtype mid_type, const void* pw_wts, const Bias& pw_bias,
                    void* out, npu_dtype out_type, int64_t h, int64_t w, int shift_out,
                    int pw_shift_out, bool dense) {
  Geom g;
  const int64_t k = dense ? 3 : 2;  // the window of all phases
  if (any_null(ifm, wts, pw_wts, out) || !is_i8(ifm_type) || !is_i8(mid_type) || !is_i8(out_type) ||
      !bias.ok() || !pw_bias.ok() || !all_i8(shift_out, pw_shift_out) ||
      !make_geom(h, w, 32, k, k, 128, 1, 1, &g))
    return -1;
  g.kh = g.kw = 2;
  return launch(stream, elems(g.ho, g.wo, 16), qxint8_subpixel_kernel, ifm, ifm_type, wts, bias,
                shift_out, mid_type, pw_wts, pw_bias, pw_shift_out, out, out_type, g, dense);
}

struct Gelu {
  float ka, c, kdsp;
  int up_path, rnd_id, a_shift, b_shift, q4_shift, r_shift, K, P;
  bool ok() const {
    auto sh = [](int s) { return s >= 0 && s <= 23; };
    return (up_path == 0 || up_path == 1) && rnd_id >= 0 && rnd_id <= 2 && sh(a_shift) &&
           sh(b_shift) && sh(q4_shift) && sh(r_shift) && all_i8(K, P);
  }
};

// allowed: bit mask of the activation codes of the entry.
int xint8_conv(void* stream, const void* ifm, const void* wts, const void* bias, void* out,
               npu_dtype out_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
               int64_t co, int stride_h, int stride_w, int lrelu_alpha, int max_value,
               int shift_bias, int shift_lrelu_pos, int shift_out, int activation, unsigned allowed,
               const Gelu& gc) {
  Geom g;
  const bool gelu = activation == 6 || activation == 10;
  if (activation < 0 || activation > 10 || !((allowed >> activation) & 1) ||
      (gelu && out_type != NPU_I8) || (activation == 10 && !gc.ok()) ||
      !fits(lrelu_alpha, NPU_I16) || !make_geom(h, w, ci, kh, kw, co, stride_h, stride_w, &g))
    return -1;
  // The qxint8 convolution with a zero LReLU offset; ReLU / ReLU6 only clamp from above, so
  // their lower bound is the type minimum.
  const QConv p{int_to_float(lrelu_alpha, -16, kHalfEven),
                max_value,
                shift_lrelu_pos,
                shift_out,
                0.0f,
                0.0f,
                out_type == NPU_I8 ? -128 : 0,
                0.0f,
                gelu ? 0 : activation};
  const int rc =
      qxint8_conv(stream, ifm, NPU_I8, wts, Bias{bias, NPU_I16, shift_bias}, out, out_type, g, p);
  if (rc || !gelu) return rc;
  // The GeLU chains run the standalone GeLU kernel in place on the int8 conv output.
  const int64_t n = elems(g.ho, g.wo, co);
  if (activation == 6)
    return npu_qdq_gelu_exp2_a8(stream, out, NPU_I8, out, NPU_I8, n, 0, 0.0f, gc.ka, gc.c, gc.kdsp);
  return npu_xint8_gelu(stream, out, out, n, gc.up_path, gc.rnd_id, gc.a_shift, gc.b_shift,
                        gc.q4_shift, gc.r_shift, gc.K, gc.P, 1);
}

constexpr unsigned kActConv = 1u << 0 | 1u << 1 | 1u << 2 | 1u << 3 | 1u << 6 | 1u << 10;
constexpr unsigned kActPin = kActConv & ~(1u << 3);

int xint8_dwc(void* stream, const void* ifm, const void* wts, const void* bias, void* out,
              npu_dtype out_type, int64_t h, int64_t w, int64_t c, int64_t kh, int64_t kw,
              int stride_h, int stride_w, int shift_bias, int shift_out, int max_value,
              int activation, Rnd rnd) {
  Geom g;
  const Bias b{bias, NPU_I16, shift_bias};
  if (any_null(ifm, wts, out) || !is_i8(out_type) || activation < 0 || activation > 2 ||
      !make_geom(h, w, c, kh, kw, c, stride_h, stride_w, &g, 15) || !b.ok() || !all_i8(shift_out) ||
      !fits(max_value, NPU_U8))
    return -1;
  return launch(stream, elems(g.ho, g.wo, c), xint8_dwc_kernel, ifm, wts, b, out, out_type, g,
                shift_out, activation ? clamp_word(max_value, out_type) : 255, rnd);
}

int xint8_conv_add(void* stream, const void* ifm, const void* ifm2, const void* wts,
                   const Bias& bias, const void* x0, void* out, int64_t h, int64_t w, int64_t ci,
                   int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                   const ConvAdd& p) {
  Geom g;
  if (any_null(ifm, ifm2, wts, out) || !make_geom(h, w, ci, kh, kw, co, stride_h, stride_w, &g) ||
      !bias.ok() || !fits(p.lrelu_alpha, NPU_I16) || !fits(p.max_value, NPU_U8) ||
      !all_i8(p.shift_lrelu_pos, p.shift_lrelu_neg, p.shift_out, p.shift_in, p.shift_in1,
              p.shift_res) ||
      p.has_conv_output_q < 0 || p.has_conv_output_q > 2 || p.activation < 0 || p.activation > 3)
    return -1;
  // the kernels with an int32 bias have the intermediate Q
  if (bias.type == NPU_I32 && p.has_conv_output_q == 0) return -1;
  // LReLU: only without the intermediate Q; shift_in scales by the uint16 1 << shift_in
  if (p.activation == 3 && (p.has_conv_output_q != 0 || p.shift_in < 0 || p.shift_in > 15))
    return -1;
  return launch(stream, elems(g.ho, g.wo, co), xint8_conv_add_kernel, ifm, ifm2, wts, bias, x0, out,
                g, p);
}

}  // namespace

extern "C" {

int npu_xint8_conv(void* stream, const void* ifm, const void* wts, const void* bias, void* out,
                   npu_dtype out_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                   int64_t co, int stride_h, int stride_w, int lrelu_alpha, int max_value,
                   int shift_bias, int shift_lrelu_pos, int shift_out, int activation,
                   float gelu_coeff_ka, float gelu_coeff_c, float gelu_coeff_kdsp,
                   int xgelu_up_path, int xgelu_rnd_id, int xgelu_a_shift, int xgelu_b_shift,
                   int xgelu_q4_shift, int xgelu_r_shift, int xgelu_K, int xgelu_P) {
  const Gelu g{gelu_coeff_ka,  gelu_coeff_c,  gelu_coeff_kdsp, xgelu_up_path, xgelu_rnd_id,
               xgelu_a_shift,  xgelu_b_shift, xgelu_q4_shift,  xgelu_r_shift, xgelu_K,
               xgelu_P};
  return xint8_conv(stream, ifm, wts, bias, out, out_type, h, w, ci, kh, kw, co, stride_h,
                    stride_w, lrelu_alpha, max_value, shift_bias, shift_lrelu_pos, shift_out,
                    activation, kActConv, g);
}

int npu_xint8_conv_pin_buffer(void* stream, const void* ifm, const void* wts, const void* bias,
                              void* out, npu_dtype out_type, int64_t h, int64_t w, int64_t ci,
                              int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                              int max_value, int shift_bias, int shift_out, int activation,
                              float gelu_coeff_ka, float gelu_coeff_c, float gelu_coeff_kdsp,
                              int xgelu_up_path, int xgelu_rnd_id, int xgelu_a_shift,
                              int xgelu_b_shift, int xgelu_q4_shift, int xgelu_r_shift,
                              int xgelu_K, int xgelu_P) {
  const Gelu g{gelu_coeff_ka,  gelu_coeff_c,  gelu_coeff_kdsp, xgelu_up_path, xgelu_rnd_id,
               xgelu_a_shift,  xgelu_b_shift, xgelu_q4_shift,  xgelu_r_shift, xgelu_K,
               xgelu_P};
  return xint8_conv(stream, ifm, wts, bias, out, out_type, h, w, ci, kh, kw, co, stride_h,
                    stride_w, 0, max_value, shift_bias, 0, shift_out, activation, kActPin, g);
}

int npu_xint8_conv_pin_stream(void* stream, const void* ifm, const void* wts, const void* bias,
                              void* out, npu_dtype out_type, int64_t h, int64_t w, int64_t ci,
                              int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                              int max_value, int shift_bias, int shift_out, int activation,
                              float gelu_coeff_ka, float gelu_coeff_c, float gelu_coeff_kdsp,
                              int xgelu_up_path, int xgelu_rnd_id, int xgelu_a_shift,
                              int xgelu_b_shift, int xgelu_q4_shift, int xgelu_r_shift,
                              int xgelu_K, int xgelu_P) {
  return npu_xint8_conv_pin_buffer(stream, ifm, wts, bias, out, out_type, h, w, ci, kh, kw, co,
                                   stride_h, stride_w, max_value, shift_bias, shift_out,
                                   activation, gelu_coeff_ka, gelu_coeff_c, gelu_coeff_kdsp,
                                   xgelu_up_path, xgelu_rnd_id, xgelu_a_shift, xgelu_b_shift,
                                   xgelu_q4_shift, xgelu_r_shift, xgelu_K, xgelu_P);
}

int npu_xint8_conv1x1ci64co64(void* stream, const void* ifm, const void* wts, const void* bias,
                              void* out, int64_t h, int64_t w, int64_t ci, int64_t co,
                              int shift_bias, int shift_out) {
  if (ci != 64 || co != 64) return -1;
  return xint8_conv(stream, ifm, wts, bias, out, NPU_I8, h, w, ci, 1, 1, co, 1, 1, 0, 0,
                    shift_bias, 0, shift_out, 0, 1u, Gelu{});
}

int npu_spec_xint8_conv(void* stream, const void* ifm, const void* wts, const void* bias,
                        void* out, int64_t h, int64_t w, int64_t ci, int64_t co, int shift_bias,
                        int shift_out, int activation, int xgelu_up_path, int xgelu_rnd_id,
                        int xgelu_a_shift, int xgelu_b_shift, int xgelu_q4_shift,
                        int xgelu_r_shift, int xgelu_K, int xgelu_P) {
  if (ci != 96 || co != 64) return -1;
  const Gelu g{0.0f,          0.0f,          0.0f,           xgelu_up_path, xgelu_rnd_id,
               xgelu_a_shift, xgelu_b_shift, xgelu_q4_shift, xgelu_r_shift, xgelu_K,
               xgelu_P};
  return xint8_conv(stream, ifm, wts, bias, out, NPU_I8, h, w, ci, 1, 1, co, 1, 1, 0, 0,
                    shift_bias, 0, shift_out, activation, 1u | 1u << 10, g);
}

int npu_xint8_depthwise_conv(void* stream, const void* ifm, const void* wts, const void* bias,
                             void* out, npu_dtype out_type, int64_t h, int64_t w, int64_t c,
                             int64_t kh, int64_t kw, int stride_h, int stride_w,
                             int shift_bias, int shift_out, int max_value, int activation) {
  return xint8_dwc(stream, ifm, wts, bias, out, out_type, h, w, c, kh, kw, stride_h, stride_w,
                   shift_bias, shift_out, max_value, activation, kHalfEven);
}

int npu_xint8_dwc7x7_s1(void* stream, const void* ifm, const void* wts, const void* bias,
                        void* out, npu_dtype out_type, int64_t h, int64_t w, int64_t c,
                        int shift_bias, int shift_out, int max_value, int activation) {
  return xint8_dwc(stream, ifm, wts, bias, out, out_type, h, w, c, 7, 7, 1, 1, shift_bias,
                   shift_out, max_value, activation, kHalfAway);
}

int npu_xint8_dwc3x3_conv1x1_fused(void* stream, const void* ifm, const void* dwc_wts,
                                   const void* dwc_bias, const void* pw_wts, const void* pw_bias,
                                   npu_dtype bias_type, void* out, int64_t h, int64_t w, int64_t ci,
                                   int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                                   int dwc_shift_bias, int dwc_shift_out, int pw_shift_bias,
                                   int pw_shift_lrelu_pos, int pw_shift_out, float pw_lrelu_alpha,
                                   int pw_activation) {
  Geom g;
  const Bias db{dwc_bias, bias_type, dwc_shift_bias}, pb{pw_bias, bias_type, pw_shift_bias};
  const bool lrelu = pw_activation == 3;
  if (any_null(ifm, dwc_wts, pw_wts, out) || !db.ok() || !pb.ok() ||
      !make_geom(h, w, ci, kh, kw, co, stride_h, stride_w, &g, 15) ||
      !all_i8(dwc_shift_out, pw_shift_lrelu_pos, pw_shift_out) || (pw_activation != 0 && !lrelu))
    return -1;
  return launch(stream, elems(g.ho, g.wo, co), xint8_dwc_pw_kernel, ifm, dwc_wts, db, pw_wts, pb,
                out, g, dwc_shift_out, lrelu ? pw_shift_lrelu_pos : pw_shift_out, lrelu,
                pw_lrelu_alpha);
}

int npu_xint8_conv_add(void* stream, const void* ifm, const void* ifm2, const void* wts,
                       const void* bias, npu_dtype bias_type, void* out, int64_t h, int64_t w,
                       int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h, int stride_w,
                       int lrelu_alpha, int max_value, int shift_bias, int shift_lrelu_pos,
                       int shift_lrelu_neg, int shift_out, int shift_in, int shift_in1,
                       int shift_res, int has_conv_output_q, int activation) {
  const ConvAdd p{lrelu_alpha,
                  max_value,
                  shift_lrelu_pos,
                  shift_lrelu_neg,
                  shift_out,
                  shift_in,
                  shift_in1,
                  shift_res,
                  has_conv_output_q,
                  activation,
                  0,
                  0,
                  0};
  return xint8_conv_add(stream, ifm, ifm2, wts, Bias{bias, bias_type, shift_bias}, nullptr, out, h,
                        w, ci, kh, kw, co, stride_h, stride_w, p);
}

int npu_xint8_conv_add_mac(void* stream, const void* ifm, const void* ifm2, const void* wts,
                           const void* bias, const void* x0, void* out, int64_t h, int64_t w,
                           int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h,
                           int stride_w, int shift_bias, int shift_out, int shift_in,
                           int shift_in1, int mac_coeff, int mac_shift_x0, int mac_shift_out) {
  // the kernel's rescaled adder: m = min of the three shifts, uint8 multiplier 2^(shift_in - m)
  const int m = std::min({shift_in, shift_in1, shift_out});
  if (!x0 || !fits(mac_coeff, NPU_I8) || !fits(mac_shift_x0, NPU_U8) ||
      !fits(mac_shift_out, NPU_U8) || m < 0 || shift_in - m > 7)
    return -1;
  const ConvAdd p{0, 0, 0, 0,         shift_out,    shift_in,     shift_in1,
                  0, 2, 0, mac_coeff, mac_shift_x0, mac_shift_out};
  return xint8_conv_add(stream, ifm, ifm2, wts, Bias{bias, NPU_I16, shift_bias}, x0, out, h, w, ci,
                        kh, kw, co, stride_h, stride_w, p);
}

int npu_xint8_conv_add_distill(void* stream, const void* x0, const void* r1, const void* r2,
                               const void* c4, const void* d1_wts, const void* d1_bias,
                               const void* d2_wts, const void* d2_bias, const void* d3_wts,
                               const void* d3_bias, const void* wts, const void* bias, void* out,
                               int64_t h, int64_t w, int d1_shift_bias, int d1_shift_out,
                               int d2_shift_bias, int d2_shift_out, int d3_shift_bias,
                               int d3_shift_out, int shift_bias, int shift_out, int shift_in,
                               int shift_in1, int has_conv_output_q) {
  auto stage = [](const void* x, const void* w, const void* b, int shift_bias, int shift_out) {
    return Distill{static_cast<const int8_t*>(x), static_cast<const int8_t*>(w),
                   Bias{b, NPU_I16, shift_bias}, shift_out};
  };
  const Distill3 s{{stage(x0, d1_wts, d1_bias, d1_shift_bias, d1_shift_out),
                    stage(r1, d2_wts, d2_bias, d2_shift_bias, d2_shift_out),
                    stage(r2, d3_wts, d3_bias, d3_shift_bias, d3_shift_out)}};
  const Bias b{bias, NPU_I16, shift_bias};
  for (const Distill& d : s.d)
    if (any_null(d.x, d.wts) || !d.bias.ok() || !all_i8(d.shift_out)) return -1;
  if (any_null(c4, wts, out) || !b.ok() || !all_i8(shift_out, shift_in, shift_in1) ||
      (has_conv_output_q != 1 && has_conv_output_q != 2))
    return -1;
  const ConvAdd p{0, 0, 0, 0, shift_out, shift_in, shift_in1, 0, has_conv_output_q, 0, 0, 0, 0};
  return launch(stream, elems(h, w, 64), xint8_conv_add_distill_kernel, s, c4, wts, b, x0, out, p);
}

int npu_qxint8_conv(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                    const void* bias, npu_dtype bias_type, void* out, npu_dtype out_type, int64_t h,
                    int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h,
                    int stride_w, float lrelu_alpha, int max_value, int shift_bias,
                    int shift_lrelu_pos, int shift_out, float ofm_scale, float inv_ofm_scale,
                    int ofm_zero_point, float output_zero_point_acc, int activation) {
  Geom g;
  if ((!(activation >= 0 && activation <= 3) && activation != 6) ||
      !make_geom(h, w, ci, kh, kw, co, stride_h, stride_w, &g))
    return -1;
  const QConv p{lrelu_alpha,   max_value,      shift_lrelu_pos,       shift_out, ofm_scale,
                inv_ofm_scale, ofm_zero_point, output_zero_point_acc, activation};
  return qxint8_conv(stream, ifm, ifm_type, wts, Bias{bias, bias_type, shift_bias}, out, out_type,
                     g, p);
}

int npu_qxint8_conv_q(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                      const void* bias, npu_dtype bias_type, void* out, npu_dtype out_type,
                      int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co,
                      int stride_h, int stride_w, int shift_bias, int shift_out, int silu_zp,
                      float silu_q_zp, float silu_ka, float silu_c, float silu_kdsp) {
  Geom g;
  if (!make_geom(h, w, ci, kh, kw, co, stride_h, stride_w, &g)) return -1;
  const QConv p{0.0f, 0,       0,    shift_out, 0.0f,
                0.0f, silu_zp, 0.0f, kActSiluQ, {silu_zp, silu_q_zp, silu_ka, silu_c, silu_kdsp}};
  return qxint8_conv(stream, ifm, ifm_type, wts, Bias{bias, bias_type, shift_bias}, out, out_type,
                     g, p);
}

int npu_qxint8_conv_pool2x2(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                            const void* bias, void* out, npu_dtype out_type, int64_t h, int64_t w,
                            int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h,
                            int stride_w, int shift_bias, int shift_out, int ofm_zero_point) {
  Geom g;
  if (!make_geom(h, w, ci, kh, kw, co, stride_h, stride_w, &g)) return -1;
  // ReLU with the type maximum as its upper bound
  const QConv p{
      0.0f, out_type == NPU_I8 ? 127 : 255, 0, shift_out, 0.0f, 0.0f, ofm_zero_point, 0.0f, 1};
  return qxint8_conv(stream, ifm, ifm_type, wts, Bias{bias, NPU_I16, shift_bias}, out, out_type, g,
                     p, 2);
}

int npu_qxint8_conv_subpixel_pm(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                                const void* bias, npu_dtype mid_type, const void* pw_wts,
                                const void* pw_bias, void* out, npu_dtype out_type, int64_t h,
                                int64_t w, int shift_bias, int shift_out, int pw_shift_bias,
                                int pw_shift_out) {
  return qxint8_subpixel(stream, ifm, ifm_type, wts, Bias{bias, NPU_I16, shift_bias}, mid_type,
                         pw_wts, Bias{pw_bias, NPU_I16, pw_shift_bias}, out, out_type, h, w,
                         shift_out, pw_shift_out, false);
}

int npu_qxint8_conv_subpixel_dense_pm(void* stream, const void* ifm, npu_dtype ifm_type,
                                      const void* wts, const void* bias, npu_dtype mid_type,
                                      const void* pw_wts, const void* pw_bias, void* out,
                                      npu_dtype out_type, int64_t h, int64_t w, int shift_bias,
                                      int shift_out, int pw_shift_bias, int pw_shift_out) {
  return qxint8_subpixel(stream, ifm, ifm_type, wts, Bias{bias, NPU_I16, shift_bias}, mid_type,
                         pw_wts, Bias{pw_bias, NPU_I16, pw_shift_bias}, out, out_type, h, w,
                         shift_out, pw_shift_out, true);
}

}  // extern "C"

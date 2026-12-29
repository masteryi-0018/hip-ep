/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Kernels and entry points for resize.h. One thread per output element.
 */
#include <hip/hip_runtime.h>

#include "common/npu_emu.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/quant.h"
#include "interpolation/resize.h"

using namespace npu_emu;

namespace {

struct Geom {
  int64_t Hi, Wi, C, Ho, Wo;
};

// Element offset of pixel (y, x), channel c, coordinates clamped to the tensor.
__device__ inline int64_t at(const Geom& g, int64_t y, int64_t x, int64_t c) {
  return (clamp64(y, 0, g.Hi - 1) * g.Wi + clamp64(x, 0, g.Wi - 1)) * g.C + c;
}

// What the bilinear kernels read. t is the image type, for an fp8 image the weight and interior
// type.
struct Bilinear {
  Geom g;
  npu_dtype t;
  const void* in;
  const uint16_t* ih;
  const uint16_t* iw;
  const uint16_t* wts;  // Q15 / separable integers, or raw bits of t
  int64_t sv_wo;
};

struct IntArgs {
  bool separable, requantize;
  float c0, c1q;
  int q;
};

__global__ void resize_bilinear_int_kernel(int64_t n, Bilinear b, void* out, IntArgs a) {
  NPU_TID;
  const Geom& g = b.g;
  const int64_t c = i % g.C, w = (i / g.C) % g.Wo, h = i / (g.C * g.Wo);
  const int64_t y0 = b.ih[h], x0 = b.iw[w];
  auto px = [&](int64_t y, int64_t x) { return load_int(b.in, b.t, at(g, y, x, c)); };
  int64_t acc;
  if (a.separable) {
    const int64_t qy0 = b.wts[2 * h], qy1 = b.wts[2 * h + 1];
    const int64_t qx0 = b.wts[2 * g.Ho + 2 * w], qx1 = b.wts[2 * g.Ho + 2 * w + 1];
    // The H pass reads row y0 + 1 only when its weight is non-zero.
    const int64_t y1 = y0 + (qy1 != 0);
    // H-pass result, saturated to int16.
    auto tmp = [&](int64_t x) {
      return saturate(px(y0, x) * qy0 + px(y1, x) * qy1, NPU_I16);
    };
    acc = tmp(x0) * qx0 + tmp(x0 + 1) * qx1;
  } else {
    const uint16_t* s = b.wts + (h * g.Wo + w) * 4;
    const int64_t w0 = w - w % b.sv_wo;
    const int64_t y1 = y0 + (b.wts[(h * g.Wo + w0) * 4 + 2] != 0);
    const int64_t x1 = x0 + (s[1] != 0);
    acc = px(y0, x0) * s[0] + px(y0, x1) * s[1] + px(y1, x0) * s[2] + px(y1, x1) * s[3];
  }
  int64_t r;
  if (a.requantize) {
    // One fused rounding, then scaled by 2^-Q toward zero.
    r = requant(acc, a.c0, a.c1q, b.t, -a.q, kTrunc);
  } else {
    // The magnitude is shifted (toward zero).
    r = srs(acc, a.q, b.t, kTrunc);
  }
  store_int(out, b.t, i, r);
}

// in / out of b.t, or fp8 scaled by dq / oq.
__global__ void resize_bilinear_float_kernel(int64_t n, Bilinear b, void* out, bool fp8, float dq,
                                             float oq) {
  NPU_TID;
  const Geom& g = b.g;
  const int64_t c = i % g.C, w = (i / g.C) % g.Wo, h = i / (g.C * g.Wo);
  auto px = [&](int64_t y, int64_t x) {
    const int64_t k = at(g, y, x, c);
    // -0 decodes to +0; the scaled value is truncated to t.
    if (fp8)
      return fp8_in(static_cast<const uint8_t*>(b.in), k, g.Hi * g.Wi * g.C, dq, b.t, kTrunc);
    return load_float(b.in, b.t, k);
  };
  auto wt = [&](int64_t k) { return load_float(b.wts, b.t, k); };
  const int64_t base = (h * g.Wo + w) * 4;
  const float s0 = wt(base), s1 = wt(base + 1), s2 = wt(base + 2), s3 = wt(base + 3);
  const int64_t w0 = w - w % b.sv_wo;
  const int64_t y0 = b.ih[h], x0 = b.iw[w];
  // -0 counts as zero, NaN as non-zero.
  const int64_t y1 = y0 + (wt((h * g.Wo + w0) * 4 + 2) != 0.0f);
  const int64_t x1 = x0 + (s1 != 0.0f);
  float acc = mul_q(px(y0, x0), s0);
  acc = fma16_q(px(y0, x1), s1, acc, b.t);
  acc = fma16_q(px(y1, x0), s2, acc, b.t);
  acc = fma16_q(px(y1, x1), s3, acc, b.t);
  if (fp8)
    static_cast<uint8_t*>(out)[i] = fp8_out(acc, oq, kTrunc);
  else
    store_float(out, b.t, i, acc, kTrunc, kFtzIn);
}

__global__ void resize_cubic_kernel(int64_t n, const uint16_t* in, uint16_t* out, Geom g,
                                    const uint16_t* ih, const uint16_t* iw, const uint16_t* cy,
                                    const uint16_t* cx) {
  NPU_TID;
  const int64_t c = i % g.C, w = (i / g.C) % g.Wo, h = i / (g.C * g.Wo);
  const int64_t y = ih[h], x = iw[w];
  auto px = [&](int64_t yy, int64_t xx) { return bf16_to_f32(in[at(g, yy, xx, c)]); };
  // Pass-1 value at column xx, rounded to bf16.
  auto t = [&](int64_t xx) {
    float acc = mul_q(px(y, xx), bf16_to_f32(cy[h * 4]));
    for (int k = 1; k < 4; ++k)
      acc = fma_q(px(y + k, xx), bf16_to_f32(cy[h * 4 + k]), acc);
    return round_float(acc, NPU_BF16, kHalfEven, kFtzIn);
  };
  float acc = mul_q(t(x), bf16_to_f32(cx[w * 4]));
  for (int k = 1; k < 4; ++k)
    acc = fma_q(t(x + k), bf16_to_f32(cx[w * 4 + k]), acc);
  out[i] = f32_to_bf16(acc, kHalfEven, kFtzIn);
}

// Output elements of a resize; -1 for invalid sizes (the kernels address uint16 dimensions and
// indices), or an empty image with output elements.
int64_t work_of(const Geom& g) {
  for (int64_t d : {g.Hi, g.Wi, g.Ho, g.Wo})
    if (!fits(d, NPU_U16)) return -1;
  const int64_t n_in = elems(g.Hi, g.Wi, g.C), n = elems(g.Ho, g.Wo, g.C);
  return n_in < 0 || (n_in == 0 && n != 0) ? -1 : n;
}

// work_of a bilinear resize with its other arguments, which are gathered in b.
int64_t make_bilinear(const void* in, npu_dtype t, const void* idx_h, const void* idx_w,
                      const void* wts, const void* out, const Geom& g, int64_t sv_wo, Bilinear* b) {
  if (any_null(in, idx_h, idx_w, wts, out) || sv_wo < 0) return -1;
  *b = {g,
        t,
        in,
        static_cast<const uint16_t*>(idx_h),
        static_cast<const uint16_t*>(idx_w),
        static_cast<const uint16_t*>(wts),
        sv_wo ? sv_wo : g.Wo};
  return work_of(g);
}

int resize_bilinear_int(void* stream, const void* in, npu_dtype in_type, const void* idx_h,
                        const void* idx_w, const void* wts, void* out, const Geom& g,
                        npu_resize_route route, int64_t sv_wo, int requantize, float c0, float c1) {
  if (route != NPU_RESIZE_4TAP && route != NPU_RESIZE_SEPARABLE) return -1;
  Bilinear b{};
  const int64_t n = make_bilinear(in, in_type, idx_h, idx_w, wts, out, g, sv_wo, &b);
  const bool separable = route == NPU_RESIZE_SEPARABLE;
  const int q = separable && in_type == NPU_U8 ? 14 : 15;
  // c1 in the accumulator's units, rounded to fp32.
  const float c1q = mul_q(c1, float(1u << q));
  return launch(stream, n, resize_bilinear_int_kernel, b, out,
                IntArgs{separable, requantize != 0, c0, c1q, q});
}

int resize_bilinear_float(void* stream, const void* in, bool fp8, npu_dtype t, const void* idx_h,
                          const void* idx_w, const void* wts, void* out, const Geom& g,
                          int64_t sv_wo, float dq, float oq) {
  if (!is_half_float(t)) return -1;
  Bilinear b{};
  const int64_t n = make_bilinear(in, t, idx_h, idx_w, wts, out, g, sv_wo, &b);
  return launch(stream, n, resize_bilinear_float_kernel, b, out, fp8, dq, oq);
}

}  // namespace

extern "C" {

int npu_resize_bilinear(void* stream, const void* in, npu_dtype in_type, const void* idx_h,
                        const void* idx_w, const void* wts, void* out, int64_t Hi,
                        int64_t Wi, int64_t C, int64_t Ho, int64_t Wo,
                        npu_resize_route route, int64_t sv_wo, int requantize, float c0,
                        float c1) {
  if (!is_i8(in_type)) return -1;
  return resize_bilinear_int(stream, in, in_type, idx_h, idx_w, wts, out, Geom{Hi, Wi, C, Ho, Wo},
                             route, sv_wo, requantize, c0, c1);
}

int npu_resize_bilinear_a16(void* stream, const void* in, npu_dtype in_type, const void* idx_h,
                            const void* idx_w, const void* wts, void* out, int64_t Hi,
                            int64_t Wi, int64_t C, int64_t Ho, int64_t Wo, int64_t sv_wo,
                            int requantize, float c0, float c1) {
  if (!is_i16(in_type)) return -1;
  return resize_bilinear_int(stream, in, in_type, idx_h, idx_w, wts, out, Geom{Hi, Wi, C, Ho, Wo},
                             NPU_RESIZE_4TAP, sv_wo, requantize, c0, c1);
}

int npu_resize_bilinear_bf16(void* stream, const void* in, npu_dtype in_type,
                             const void* idx_h, const void* idx_w, const void* wts, void* out,
                             int64_t Hi, int64_t Wi, int64_t C, int64_t Ho, int64_t Wo,
                             int64_t sv_wo) {
  return resize_bilinear_float(stream, in, false, in_type, idx_h, idx_w, wts, out,
                               Geom{Hi, Wi, C, Ho, Wo}, sv_wo, 1.0f, 1.0f);
}

int npu_resize_bilinear_fp8(void* stream, const void* in, const void* idx_h,
                            const void* idx_w, const void* wts, npu_dtype wts_type, void* out,
                            int64_t Hi, int64_t Wi, int64_t C, int64_t Ho, int64_t Wo,
                            int64_t sv_wo, float ifm_dequant_coeff, float ofm_quant_coeff) {
  if (C % 8) return -1;
  return resize_bilinear_float(stream, in, true, wts_type, idx_h, idx_w, wts, out,
                               Geom{Hi, Wi, C, Ho, Wo}, sv_wo, ifm_dequant_coeff, ofm_quant_coeff);
}

int npu_resize_cubic_bf16(void* stream, const void* in, const void* idx_h, const void* idx_w,
                          const void* coef_h, const void* coef_w, void* out, int64_t Hi,
                          int64_t Wi, int64_t C, int64_t Ho, int64_t Wo) {
  if (any_null(in, idx_h, idx_w, coef_h, coef_w, out)) return -1;
  const Geom g{Hi, Wi, C, Ho, Wo};
  return launch(stream, work_of(g), resize_cubic_kernel, in, out, g, idx_h, idx_w, coef_h, coef_w);
}

}  // extern "C"

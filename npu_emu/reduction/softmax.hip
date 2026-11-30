/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Kernels and entry points for reduction/softmax.h. One thread per row.
 */
#include "reduction/softmax.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/mmac.h"
#include "common/nlf.h"
#include "common/quant.h"

namespace {

using namespace npu_emu;

constexpr uint16_t kBf16Guard = 0xff32;  // bfloat16(-2.3660258e38f)

// One vector reduce-add over columns [c0, c0 + 32) of f (columns >= C add +0).
template <typename F>
__device__ inline float add_chunk(const F& f, int64_t c0, int64_t C, float acc) {
  float v[32];
  const int n = int(C - c0 < 32 ? C - c0 : 32);
  for (int k = 0; k < n; ++k) v[k] = f(c0 + k);
  return vaddr_f32_reduce(v, n, true, acc);
}

// Row sum with one accumulator, chunks in column order from +0.
template <typename F>
__device__ inline float chain_sum(const F& f, int64_t C) {
  float s = 0.0f;
  for (int64_t c0 = 0; c0 < C; c0 += 32) s = add_chunk(f, c0, C, s);
  return s;
}

// Bit c of a row's mask (bit c % 8 of byte c / 8); no mask = all valid.
__device__ inline bool valid(const uint8_t* mrow, int64_t c) {
  return !mrow || ((mrow[c >> 3] >> (c & 7)) & 1);
}

// Running vmax of f over the row, from -inf.
template <typename F>
__device__ inline float row_max(const F& f, int64_t C) {
  float m = neg_inf();
  for (int64_t c = 0; c < C; ++c) m = vmax(m, f(c));
  return m;
}

// A row without a finite scaled maximum: 1 / (n * exp2(bias)) at the n elements equal to its
// maximum rmax, 0 elsewhere.
__device__ inline void one_hot_max(const uint16_t* x, uint16_t* y, int64_t C, float rmax,
                                   const uint32_t* inv_exc) {
  int64_t win = 0;
  for (int64_t c = 0; c < C; ++c) win += bf16_to_f32(x[c]) == rmax;
  const float s = mul_q(float(win), hw_exp2_bf20(kExp2Bias));
  const uint16_t inv = f32_to_bf16(hw_inv_f32(s, inv_exc), kHalfAway, kFtzIn);
  for (int64_t c = 0; c < C; ++c) y[c] = bf16_to_f32(x[c]) == rmax ? inv : 0;
}

__global__ void softmax_bf16_kernel(int64_t n, const uint16_t* in, uint16_t* out, int64_t C,
                                    const uint32_t* inv_exc) {
  NPU_TID;
  const uint16_t* x = in + i * C;
  uint16_t* y = out + i * C;
  const float rmax = row_max([&](int64_t c) { return bf16_to_f32(x[c]); }, C);
  // A row headed by -inf / -max whose max is at most 0xff32.
  if ((x[0] == 0xff80 || x[0] == 0xff7f) && rmax <= bf16_to_f32(kBf16Guard))
    return one_hot_max(x, y, C, rmax, inv_exc);
  auto s = [&](int64_t c) { return mul_q(bf16_to_f32(x[c]), kLog2eBf16); };
  const float off = sub_q(kExp2Bias, row_max(s, C));
  // The scaled input is rounded to bf16 (half away) before the exponent.
  auto e = [&](int64_t c) {
    return hw_exp2_bf20(add_q(round_float(s(c), NPU_BF16, kHalfAway), off));
  };
  const uint16_t inv = f32_to_bf16(hw_inv_f32(chain_sum(e, C), inv_exc), kHalfAway, kFtzIn);
  for (int64_t c = 0; c < C; ++c) y[c] = mul16(f32_to_bf16(e(c), kHalfAway), inv, NPU_BF16);
}

// Chunks of cc columns; the columns from C on are -inf padding. The chunks past the last column
// are padding only and leave the maximum and the sum as they are, so they are not run.
__global__ void softmax_2pass_bf16_kernel(int64_t n, const uint16_t* in, uint16_t* out, int64_t C,
                                          int64_t cc, const uint32_t* inv_exc) {
  NPU_TID;
  const uint16_t* x = in + i * C;
  uint16_t* y = out + i * C;
  const float inv_alpha = hw_inv_f32(hw_exp2_bf20(kExp2Bias), inv_exc);
  // x * c_bf16 is exact in fp32 unless it overflows; padding is -inf.
  auto s = [&](int64_t c) { return c < C ? mul_q(bf16_to_f32(x[c]), kLog2eBf16) : neg_inf(); };
  auto e = [&](int64_t c, float off) {
    return hw_exp2_bf20(add_q(round_float(s(c), NPU_BF16, kHalfAway), off));
  };
  float mx = neg_inf(), sum = 0.0f;
  for (int64_t c0 = 0; c0 < C; c0 += cc) {
    const float cmax = row_max([&](int64_t c) { return s(c0 + c); }, cc);
    // compare and select: a chunk with a NaN keeps the running maximum
    const float m = cmax > mx ? cmax : mx;
    if (m > mx && mx != neg_inf() && sum != 0.0f)
      sum = mul_q(sum, mul_q(hw_exp2_bf20(sub_q(kExp2Bias, sub_q(m, mx))), inv_alpha));
    mx = m;
    const float off = mx == neg_inf() ? 0.0f : sub_q(kExp2Bias, mx);
    for (int64_t v0 = c0; v0 < c0 + cc; v0 += 32)
      sum = add_chunk([&](int64_t c) { return e(c, off); }, v0, c0 + cc, sum);
  }
  if (mx == neg_inf())
    return one_hot_max(x, y, C, row_max([&](int64_t c) { return bf16_to_f32(x[c]); }, C), inv_exc);
  const uint16_t inv = f32_to_bf16(hw_inv_f32(sum, inv_exc), kHalfAway, kFtzIn);
  const float off = sub_q(kExp2Bias, mx);
  for (int64_t c = 0; c < C; ++c) y[c] = mul16(f32_to_bf16(e(c, off), kHalfAway), inv, NPU_BF16);
}

__global__ void softmax_fp16x16_kernel(int64_t n, const uint16_t* in, const uint8_t* mask,
                                       uint16_t* out, npu_dtype t, int64_t C,
                                       const uint32_t* inv_exc) {
  NPU_TID;
  const uint16_t* x = in + i * C;
  const uint8_t* mrow = mask ? mask + i * (C / 8) : nullptr;
  uint16_t* y = out + i * C;
  const float k = t == NPU_F16 ? kLog2eF16 : kLog2eBf16;
  auto xv = [&](int64_t c) { return valid(mrow, c) ? decode_float(x[c], t) : neg_inf(); };
  const float off = sub_q(kExp2Bias, mul_q(row_max(xv, C), k));
  auto e = [&](int64_t c) { return hw_exp2_bf20(fma_q(xv(c), k, off)); };
  const uint16_t inv =
      uint16_t(encode_float(hw_inv_f32(chain_sum(e, C), inv_exc), t, kHalfEven, kFtzIn));
  for (int64_t c = 0; c < C; ++c) y[c] = mul16(uint16_t(encode_float(e(c), t, kHalfEven)), inv, t);
}

__global__ void softmax_fp8_kernel(int64_t n, const uint8_t* in, const uint8_t* mask,
                                   uint8_t* out, int64_t C, float ifm_scale, float recip,
                                   const uint32_t* inv_exc) {
  NPU_TID;
  const uint8_t* mrow = mask ? mask + i * (C / 8) : nullptr;
  uint8_t* y = out + i * C;
  // fp8 -> bf16 (half away), then x / ln2, -inf where masked.
  auto s = [&](int64_t c) {
    if (!valid(mrow, c)) return neg_inf();
    return mul_q(fp8_in(in + i * C, c, C, ifm_scale, NPU_BF16, kHalfAway), kLog2eBf16);
  };
  const float off = sub_q(kExp2Bias, row_max(s, C));
  // The scaled input stays in fp32; the bf16 stores of exp2 and inv(sum) round half to even.
  auto e = [&](int64_t c) { return hw_exp2_bf20(add_q(s(c), off)); };
  const uint16_t inv = f32_to_bf16(hw_inv_f32(chain_sum(e, C), inv_exc), kHalfEven, kFtzIn);
  const float r = scalar_cast(recip, NPU_BF16, kHalfEven);  // scalar (bfloat16) cast
  for (int64_t c = 0; c < C; ++c) {
    const float p = bf16_to_f32(mul16(f32_to_bf16(e(c), kHalfEven), inv, NPU_BF16));
    const float q = mul_q(p, r);
    y[c] = f32_to_fp8(q == 0.0f ? 0.0f : q, kHalfAway, kSat);
  }
}

// Accumulator of 32-column chunk k: 64-column groups alternate even / odd in
// pairs, a leftover full group and the tail group go to even; low / high half
// of each group to lo / hi. Index 2 * odd + hi.
__device__ inline int lsm_acc(int64_t k, int64_t C) {
  const int64_t g = k >> 1, pairs = 2 * (C / 64 / 2);
  return 2 * int(g < pairs && (g & 1)) + int(k & 1);
}

// The four sums of f, added ((even_lo + even_hi) + odd_lo) + odd_hi.
template <typename F, typename A>
__device__ inline float sum4(const F& f, int64_t C, const A& acc) {
  float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int64_t c0 = 0; c0 < C; c0 += 32) {
    const int a = acc(c0 >> 5);
    s[a] = add_chunk(f, c0, C, s[a]);
  }
  return add_q(add_q(add_q(s[0], s[1]), s[2]), s[3]);
}

// t = BF16 / F16 with both scales 1 (exact, the plain kernel), or FP8.
__global__ void logsoftmax_kernel(int64_t n, const uint8_t* in, void* out, npu_dtype t, int64_t C,
                                  float in_scale, float out_scale_inv) {
  NPU_TID;
  const uint8_t* x = in + i * C * (t == NPU_FP8 ? 1 : 2);
  auto v = [&](int64_t c) { return load_any(x, t, c, C); };
  const float rmax = row_max([&](int64_t c) { return mul_q(v(c), in_scale); }, C);
  const float es = mul_q(in_scale, kLog2e);
  const float off = sub_q(kExp2Bias, mul_q(rmax, kLog2e));
  auto e = [&](int64_t c) { return hw_exp2_bf20(fma_q(v(c), es, off)); };
  const float sum = sum4(e, C, [&](int64_t k) { return lsm_acc(k, C); });
  const float io = mul_q(in_scale, out_scale_inv);
  const float o = mul_q(sub_q(neg_f32(rmax), hw_approx_ln(sum)), out_scale_inv);
  for (int64_t c = 0; c < C; ++c) store_float(out, t, i * C + c, fma_q(v(c), io, o), kHalfEven);
}

// Largest included integer of row i; the smallest value of t when none is included.
__device__ inline float masked_qmax(const void* in, npu_dtype t, int64_t i, int64_t C,
                                    const uint8_t* mrow) {
  int64_t qmax, hi;
  int_range(t, &qmax, &hi);
  for (int64_t c = 0; c < C; ++c) {
    const int64_t v = load_int(in, t, i * C + c);
    if (valid(mrow, c) && v > qmax) qmax = v;
  }
  return float(qmax);  // exact
}

struct QdqSoftmax {
  npu_dtype t, ot;  // ot: t, or F32 for the dequantized output of path 2
  int path, shift;
  float inv_ln2, ofm_scale, zp_acc;
};

__global__ void qdq_softmax_kernel(int64_t n, const void* in, const uint8_t* mask, void* out,
                                   int64_t C, QdqSoftmax p, const uint32_t* inv_exc) {
  NPU_TID;
  const uint8_t* mrow = mask ? mask + i * (C / 8) : nullptr;
  auto q = [&](int64_t c) { return float(load_int(in, p.t, i * C + c)); };  // exact
  if (p.path == 2) {
    // v = fp32(q * inv_ln2), e = exp2(v - fp32(max(v) - bias)).
    auto v = [&](int64_t c) { return valid(mrow, c) ? mul_q(q(c), p.inv_ln2) : neg_inf(); };
    const float t = sub_q(row_max(v, C), kExp2Bias);
    auto e = [&](int64_t c) { return hw_exp2_bf20(sub_q(v(c), t)); };
    const float inv = hw_inv_f32(mul_q(chain_sum(e, C), p.ofm_scale), inv_exc);
    for (int64_t c = 0; c < C; ++c) {
      const int64_t y = float_to_int(fma_q(e(c), inv, p.zp_acc), p.t, p.shift, kHalfEven);
      if (p.ot == NPU_F32)
        static_cast<float*>(out)[i * C + c] =
            dequant(y, p.ofm_scale, dq_offset(p.zp_acc, p.ofm_scale));
      else
        store_int(out, p.t, i * C + c, y);
    }
    return;
  }
  // Paths 0 / 1: integer max; e and the inverse are rounded to f16 (half to
  // even) before the output fma.
  const float off = msc_q(masked_qmax(in, p.t, i, C, mrow), p.inv_ln2, kExp2Bias);
  auto e = [&](int64_t c) {
    return valid(mrow, c) ? hw_exp2_bf20(fma_q(q(c), p.inv_ln2, off)) : 0.0f;
  };
  // Path 0: even / odd 32-column blocks into two sums.
  const float sum =
      p.path == 0 ? sum4(e, C, [](int64_t k) { return int(k & 1); }) : chain_sum(e, C);
  const float inv =
      round_float(hw_inv_f32(mul_q(sum, p.ofm_scale), inv_exc), NPU_F16, kHalfEven);
  for (int64_t c = 0; c < C; ++c) {
    const float y = fma_q(round_float(e(c), NPU_F16, kHalfEven), inv, p.zp_acc);
    store_int(out, p.t, i * C + c, float_to_int(y, p.t, p.shift, kHalfEven));
  }
}

struct QdqLogSoftmax {
  npu_dtype it, ot;
  float ifm_scale, ofm_scale, zp;
};

__global__ void qdq_logsoftmax_kernel(int64_t n, const void* in, const uint8_t* mask, void* out,
                                      int64_t C, QdqLogSoftmax p, const uint32_t* inv_exc) {
  NPU_TID;
  const uint8_t* mrow = mask ? mask + i * (C / 8) : nullptr;
  auto q = [&](int64_t c) { return float(load_int(in, p.it, i * C + c)); };
  const float osi = hw_inv_f32(p.ofm_scale, inv_exc);
  const float inv_ln2 = mul_q(kLog2e, p.ifm_scale);
  const float io = mul_q(p.ifm_scale, osi);
  const float qmax = masked_qmax(in, p.it, i, C, mrow);
  const float off = msc_q(qmax, inv_ln2, kExp2Bias);
  const float qio = msc_q(qmax, io, p.zp);
  auto e = [&](int64_t c) {
    return valid(mrow, c) ? hw_exp2_bf20(fma_q(q(c), inv_ln2, off)) : 0.0f;
  };
  // Four sums: even / odd 64-column block x low / high 32 columns.
  const float sum = sum4(e, C, [](int64_t k) { return 2 * int((k >> 1) & 1) + int(k & 1); });
  const float nl = msc_q(hw_approx_ln(sum), osi, qio);
  for (int64_t c = 0; c < C; ++c)
    store_int(out, p.ot, i * C + c,
              float_to_int(valid(mrow, c) ? fma_q(q(c), io, nl) : p.zp, p.ot, 0, kHalfEven));
}

// rows x C elements with C a positive multiple of `mult`; rows may be 0.
bool rows_ok(int64_t rows, int64_t C, int mult) {
  return C > 0 && C % mult == 0 && elems(rows, C) >= 0;
}

// One thread per row of a kernel whose last parameter is the reciprocal's exception table.
template <typename K, typename... A>
int launch_inv(void* stream, int64_t rows, K kernel, A... args) {
  if (rows == 0) return 0;
  const uint32_t* exc;
  if (int rc = npu_emu_nlf_table(NPU_EMU_NLF_INV_F32, &exc)) return rc;
  return launch(stream, rows, kernel, args..., exc);
}

int qdq_softmax(void* stream, const void* in, const void* mask, void* out, npu_dtype in_type,
                npu_dtype out_type, int bits, int64_t rows, int64_t C, int path, int shift_res,
                float inv_ln2, float ofm_scale, float zp_acc) {
  const bool dequantized = bits == 8 && out_type == NPU_F32 && path == 2 && shift_res == 0;
  if (any_null(in, out) || !is_int_bits(in_type, bits) || !rows_ok(rows, C, 32) || path < 0 ||
      path > 2 || (path == 0 && C % 64) || (path == 2 && C != 32) || shift_res < -32 ||
      shift_res > 32 || (out_type != in_type && !dequantized))
    return -1;
  return launch_inv(stream, rows, qdq_softmax_kernel, in, mask, out, C,
                    QdqSoftmax{in_type, out_type, path, shift_res, inv_ln2, ofm_scale, zp_acc});
}

int qdq_logsoftmax(void* stream, const void* in, npu_dtype in_type, const void* mask, void* out,
                   npu_dtype out_type, int bits, int64_t rows, int64_t C, int32_t ofm_zero_point,
                   float ifm_scale, float ofm_scale) {
  // The kernel takes the reciprocal of ofm_scale; the zero point is an output value.
  if (any_null(in, out) || !is_int_bits(in_type, bits) || !is_int_bits(out_type, bits) ||
      !rows_ok(rows, C, 128) || !(ofm_scale > 0.0f) || !fits(ofm_zero_point, out_type))
    return -1;
  return launch_inv(stream, rows, qdq_logsoftmax_kernel, in, mask, out, C,
                    QdqLogSoftmax{in_type, out_type, ifm_scale, ofm_scale, float(ofm_zero_point)});
}

}  // namespace

extern "C" {

int npu_softmax_bf16(void* stream, const void* in, void* out, int64_t rows, int64_t cols) {
  if (any_null(in, out) || !rows_ok(rows, cols, 1)) return -1;
  return launch_inv(stream, rows, softmax_bf16_kernel, in, out, cols);
}

// The kernel counts a chunk in 32-column steps in 8 bits.
int npu_softmax_2pass_bf16(void* stream, const void* in, void* out, int64_t rows, int64_t cols,
                           int64_t chunk_cols, int64_t num_chunks) {
  if (any_null(in, out) || !rows_ok(rows, cols, 1) || chunk_cols < 128 || chunk_cols % 64 ||
      chunk_cols > 255 * 32 || num_chunks <= 0 || cols > elems(chunk_cols, num_chunks))
    return -1;
  return launch_inv(stream, rows, softmax_2pass_bf16_kernel, in, out, cols, chunk_cols);
}

int npu_softmax_fp16x16(void* stream, const void* in, npu_dtype in_type, const void* mask,
                        void* out, int64_t rows, int64_t C) {
  if (any_null(in, out) || !is_half_float(in_type) || !rows_ok(rows, C, 32)) return -1;
  return launch_inv(stream, rows, softmax_fp16x16_kernel, in, mask, out, in_type, C);
}

int npu_softmax_fp8(void* stream, const void* in, const void* mask, void* out, int64_t rows,
                    int64_t C, float ifm_scale, float ofm_scale_recip) {
  if (any_null(in, out) || !rows_ok(rows, C, 64)) return -1;
  return launch_inv(stream, rows, softmax_fp8_kernel, in, mask, out, C, ifm_scale, ofm_scale_recip);
}

int npu_logsoftmax_bf16(void* stream, const void* in, npu_dtype in_type, void* out, int64_t rows,
                        int64_t cols) {
  if (any_null(in, out) || !is_half_float(in_type) || !rows_ok(rows, cols, 1)) return -1;
  return launch(stream, rows, logsoftmax_kernel, in, out, in_type, cols, 1.0f, 1.0f);
}

int npu_logsoftmax_fp8(void* stream, const void* in, void* out, int64_t rows, int64_t cols,
                       float ifm_scale, float ofm_scale_recip) {
  if (any_null(in, out) || !rows_ok(rows, cols, 1) || !(ifm_scale > 0.0f) ||
      !(ofm_scale_recip > 0.0f))
    return -1;
  return launch(stream, rows, logsoftmax_kernel, in, out, NPU_FP8, cols, ifm_scale,
                ofm_scale_recip);
}

int npu_qdq_softmax_a8(void* stream, const void* in, npu_dtype in_type, const void* mask, void* out,
                       npu_dtype out_type, int64_t rows, int64_t C, int path, int shift_res,
                       float inv_ln2, float ofm_scale, float zp_acc) {
  return qdq_softmax(stream, in, mask, out, in_type, out_type, 8, rows, C, path, shift_res, inv_ln2,
                     ofm_scale, zp_acc);
}

int npu_qdq_softmax_a16(void* stream, const void* in, npu_dtype in_type, const void* mask,
                        void* out, int64_t rows, int64_t C, int path, int shift_res,
                        float inv_ln2, float ofm_scale, float zp_acc) {
  return qdq_softmax(stream, in, mask, out, in_type, in_type, 16, rows, C, path, shift_res, inv_ln2,
                     ofm_scale, zp_acc);
}

int npu_qdq_logsoftmax_a8(void* stream, const void* in, npu_dtype in_type, const void* mask,
                          void* out, npu_dtype out_type, int64_t rows, int64_t C,
                          int32_t ofm_zero_point, float ifm_scale, float ofm_scale) {
  return qdq_logsoftmax(stream, in, in_type, mask, out, out_type, 8, rows, C, ofm_zero_point,
                        ifm_scale, ofm_scale);
}

int npu_qdq_logsoftmax_a16(void* stream, const void* in, npu_dtype in_type, const void* mask,
                           void* out, npu_dtype out_type, int64_t rows, int64_t C,
                           int32_t ofm_zero_point, float ifm_scale, float ofm_scale) {
  return qdq_logsoftmax(stream, in, in_type, mask, out, out_type, 16, rows, C, ofm_zero_point,
                        ifm_scale, ofm_scale);
}

}  // extern "C"

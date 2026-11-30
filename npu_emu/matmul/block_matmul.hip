/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * bfp16 / mx6 / mxfp4 / fp8 matrix multiply and convolution. One thread per output
 * element (per output block for block-format outputs).
 */
#include <hip/hip_runtime.h>

#include <type_traits>

#include "common/act.h"
#include "common/bcast.h"
#include "common/bits.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/mmac.h"
#include "common/mxfp4.h"
#include "common/nlf.h"
#include "common/npu_emu.h"
#include "common/quant.h"
#include "common/window.h"
#include "matmul/block_matmul.h"

using namespace npu_emu;

namespace {

// An operand format: its packed blocks of kBlk values in kBytes and one MMAC over kBlocks of them.
// pad(e) is a zero block of exponent e; ci_sv_ok: the channel tiles of the block convolutions.
struct Bfp16 {
  using Fields = Bfp16Fields;
  static constexpr int kBlk = 8, kBytes = 9, kBlocks = 8;
  static bool ci_sv_ok(int64_t v) { return v >= 64 && v % 64 == 0; }
  __device__ static Fields pad(int e) { return {e, {}}; }
  __device__ static void fields(const uint8_t* blk, Fields* f) { bfp16_fields(blk, f); }
  __device__ static uint32_t mmac(uint32_t acc, const Fields* x, const Fields* z) {
    return mmac_bfp16(acc, x, z);
  }
};
struct Mx6 {
  using Fields = Mx6Fields;
  static constexpr int kBlk = 16, kBytes = 12, kBlocks = 8;
  static bool ci_sv_ok(int64_t v) { return v == 128 || v == 256; }
  __device__ static Fields pad(int e) { return {e, {}, {}}; }
  __device__ static void fields(const uint8_t* blk, Fields* f) { mx6_fields(blk, f); }
  __device__ static uint32_t mmac(uint32_t acc, const Fields* x, const Fields* z) {
    return mmac_mx6(acc, x, z);
  }
};
struct Mxfp4 {
  using Fields = Mxfp4Fields;
  static constexpr int kBlk = kMxfp4Block, kBytes = kMxfp4Bytes, kBlocks = 2;
  static bool ci_sv_ok(int64_t v) { return v == 64 || v == 128 || v == 256; }
  __device__ static Fields pad(int) { return {}; }
  __device__ static void fields(const uint8_t* blk, Fields* f) { mxfp4_fields(blk, f); }
  __device__ static uint32_t mmac(uint32_t acc, const Fields* x, const Fields* z) {
    return mmac_mxfp4(acc, x, z);
  }
};
struct Fp8 {  // single codes
  using Fields = uint8_t;
  static constexpr int kBlk = 1, kBytes = 1, kBlocks = 64;
  __device__ static Fields pad(int) { return 0; }
  __device__ static void fields(const uint8_t* c, Fields* f) { *f = *c; }
  __device__ static uint32_t mmac(uint32_t acc, const Fields* x, const Fields* z) {
    return mmac_fp8(acc, x, 1, z, 1, 64);
  }
};

// 4 Sigmoid, 5 SiLU, 6 GELU, 7 Tanh on a bf16 value; the result is stored as bf16 half away.
__device__ inline float core_act_bf16(float v, int act) {
  if (act == 4)
    return acc_to_bf16(hw_sigtanh_f32(v, false, kSigTanhK0, kSigmoidK1, kSigmoidK2));
  if (act == 5) return acc_to_bf16(hw_silu_f32(v));
  if (act == 6) return acc_to_bf16(hw_gelu_f32(v));
  if (act == 7) return sigtanh_tanh_bf16(v);
  return v;
}

// Activations with codes of their own: the clamp, and the GELUs left in fp32 (through the
// exponential and through the tanh table).
constexpr int kActClip = 8, kActGeluF32 = 106, kActGeluTanh = 107;

// The activation of a block kernel: narrow rounds the accumulator to bf16 before it; c0 is the
// alpha, c0 and c1 the clamp bounds.
struct BlockAct {
  int narrow, act;
  float c0, c1;
};

__device__ inline float activate_block(float v, const BlockAct& a) {
  if (!a.narrow) return v;
  v = acc_to_bf16(v);
  switch (a.act) {
    case kActClip:
      return vclamp(v, a.c0, a.c1);
    case kActGeluF32:
      return hw_gelu_f32(v);
    case kActGeluTanh:  // x * bf16(0.5 + 0.5 * tanh(x)), exact in fp32
      return mul_q(v, acc_to_bf16(fma_q(tanh_acc(v, NPU_BF16), 0.5f, 0.5f)));
  }
  return a.act <= 3 ? activate_bf16(v, a.act, a.c0) : core_act_bf16(v, a.act);
}

// GELU of a bf16 value in fp32. max_step: the form max(x * e, x - x * e) in place of
// max(x, -0) - |x| * e, which differs from it when e exceeds 0.5 (|x| below 2^-11).
__device__ inline float gelu_f32(float x, bool max_step) {
  if (!max_step) return hw_gelu_f32(x);
  const float v = fma_q(neg_f32(fabsf(x)), kGeluK.ka, kGeluK.kb);
  const float e = ftz(hw_exp2_bf20(msc_q(v, v, kGeluK.kd)));
  return vmax(mul_q(x, e), msc_q(x, e, x));
}

// Whether the GELU build computes output (row, col) next to the MMACs of the following 64 x 64
// output tile: the first 32 rows of every tile but the last with 6 or more K blocks of 64 per
// sub-volume, the first 16 with 4 or 5.
__device__ inline bool gelu_overlap(int64_t row, int64_t col, int64_t m, int64_t n, int64_t sv_k) {
  if (row / 64 == (m - 1) / 64 && col / 64 == (n - 1) / 64) return false;
  return sv_k >= 256 && row % 64 < (sv_k >= 384 ? 32 : 16);
}

// Output values per store: a packed block (bfp16 8, mx6 16, mxfp4 32), else 1.
constexpr int kMaxGroup = kMxfp4Block;
__host__ __device__ inline int out_group(npu_dtype t) {
  return t == NPU_BFP16 ? 8 : t == NPU_MX6 ? 16 : t == NPU_MXFP4 ? kMxfp4Block : 1;
}

// The uint8 output cast (NPU_U8): u8 = sat(rne(fp32(v * quant_multiplier + zero_point))).
struct OutQ {
  float quant_multiplier, zero_point;
};

// Store output group i of out_group(t) values: one bf16 / f16 / fp8 / uint8 element or one packed
// bfp16 / mx6 / mxfp4 block.
__device__ inline void store(void* out, int64_t i, const float* v, npu_dtype t, Rnd rnd,
                             OutQ q = {}) {
  uint8_t* o = static_cast<uint8_t*>(out);
  if (t == NPU_BFP16)
    encode_bfp16(v, rnd, o + i * Bfp16::kBytes);
  else if (t == NPU_MX6)
    encode_mx6(v, rnd, o + i * Mx6::kBytes);
  else if (t == NPU_MXFP4)
    encode_mxfp4(v, rnd, o + i * Mxfp4::kBytes);
  else if (t == NPU_U8)
    o[i] = uint8_t(quant(*v, q.quant_multiplier, q.zero_point, NPU_U8));
  else
    store_float(out, t, i, *v, rnd, t == NPU_FP8 ? 0 : kFtzIn);
}

// fp32 bits of bias element c (0 without a bias), and v + bias element c (v without one).
__device__ inline uint32_t bias_bits(const float* bias, int64_t c) {
  return bias ? f32_bits(bias[c]) : 0u;
}
__device__ inline float add_bias(float v, const float* bias, int64_t c) {
  return bias ? add_q(v, bias[c]) : v;
}

struct Gemm {
  const uint8_t* a;
  const uint8_t* b;
  const float* bias;
  int64_t m, k, n;
};

// The MMAC chain of output (row, col) over the rows [k0, k1) of B.
template <typename F>
__device__ uint32_t gemm_acc(const Gemm& p, int64_t row, int64_t col, uint32_t acc, int64_t k0,
                             int64_t k1) {
  const int64_t kb = p.k / F::kBlk;
  typename F::Fields x[F::kBlocks], z[F::kBlocks];
  for (int64_t c = k0 / F::kBlk; c < k1 / F::kBlk; c += F::kBlocks) {
    for (int j = 0; j < F::kBlocks; ++j) {
      F::fields(p.a + (row * kb + c + j) * F::kBytes, &x[j]);
      F::fields(p.b + ((c + j) * p.n + col) * F::kBytes, &z[j]);
    }
    acc = F::mmac(acc, x, z);
  }
  return acc;
}

// Thread i computes output group i (g values along the output row).
template <typename F>
__global__ void gemm_block_kernel(int64_t groups, Gemm p, void* out, BlockAct act,
                                  int64_t gelu_sv_k, int transpose, npu_dtype ofm_type, OutQ q) {
  NPU_TID_OF(groups);
  const int g = out_group(ofm_type);
  const int64_t cols = transpose ? p.m : p.n, r = i * g / cols, c0 = i * g % cols;
  float v[kMaxGroup];
  for (int j = 0; j < g; ++j) {
    const int64_t row = transpose ? c0 + j : r, col = transpose ? r : c0 + j;
    // the transposed kernel adds the bias of the columns n % 64 < 32 after the last MMAC
    const bool late = transpose && col % 64 < 32;
    const uint32_t acc0 = late ? 0u : bias_bits(p.bias, col);
    const float s = bits_f32(gemm_acc<F>(p, row, col, acc0, 0, p.k));
    const float acc = late ? add_bias(s, p.bias, col) : s;
    if (gelu_sv_k)
      v[j] = gelu_f32(acc_to_bf16(acc), !transpose && gelu_overlap(row, col, p.m, p.n, gelu_sv_k));
    else
      v[j] = activate_block(acc, act);
  }
  store(out, i, v, ofm_type, kHalfAway, q);
}

// act(bf16(gate GEMM)) * bf16(up GEMM), stored as bfp16; the product is exact in fp32.
__global__ void gemm_gated_kernel(int64_t groups, Gemm gate, Gemm up, void* out, int act) {
  NPU_TID_OF(groups);
  const int64_t row = i * 8 / gate.n, c0 = i * 8 % gate.n;
  float v[8];
  for (int j = 0; j < 8; ++j) {
    const int64_t col = c0 + j;
    const auto half = [&](const Gemm& p) {
      const uint32_t acc = gemm_acc<Bfp16>(p, row, col, bias_bits(p.bias, col), 0, p.k);
      return acc_to_bf16(bits_f32(acc));
    };
    v[j] = mul_q(core_act_bf16(half(gate), act), half(up));
  }
  store(out, i, v, NPU_BFP16, kHalfAway);
}

struct Eltwise {
  const void* ifm2;
  int64_t m2, sv_k;
  int bfp, is_mul;
};

// acc + ifm2[row][col] as one identity block MMAC (ifm2 rows of n values, n % 64 == 0).
__device__ uint32_t e_block(const Eltwise& e, int64_t n, int64_t row, int64_t col, uint32_t acc) {
  const uint8_t* x2 = static_cast<const uint8_t*>(e.ifm2);
  const int64_t b = row * (n / 8) + col / 8, g0 = b & ~int64_t(7);
  return f32_bits(mmac_add_bfp16(x2, g0, g0 + 8, b, col % 8, bits_f32(acc)));
}

__global__ void gemm_eltwise_kernel(int64_t groups, Gemm p, Eltwise e, void* out,
                                    npu_dtype ofm_type) {
  NPU_TID_OF(groups);
  const int g = out_group(ofm_type);
  const int64_t row = i * g / p.n, c0 = i * g % p.n, r2 = e.m2 == 1 ? 0 : row;
  float v[8];
  for (int j = 0; j < g; ++j) {
    const int64_t col = c0 + j;
    uint32_t acc = bias_bits(p.bias, col);
    if (e.bfp) {
      // ifm2 enters first in the first 64 x 64 output tile, else after the first 64 K
      const int64_t k2 = (row < 64 && col < 64) || e.sv_k == 64 ? 0 : 64;
      acc = gemm_acc<Bfp16>(p, row, col, acc, 0, k2);
      acc = gemm_acc<Bfp16>(p, row, col, e_block(e, p.n, r2, col, acc), k2, p.k);
      v[j] = bits_f32(acc);
      continue;
    }
    const float x2 = load_float(e.ifm2, NPU_BF16, r2 * p.n + col);
    if (!e.is_mul) acc = f32_bits(add_bias(x2, p.bias, col));  // seed: fp32(ifm2 + bias)
    v[j] = bits_f32(gemm_acc<Bfp16>(p, row, col, acc, 0, p.k));
    if (e.is_mul) v[j] = mul_q(acc_to_bf16(v[j]), x2);
  }
  store(out, i, v, ofm_type, kHalfAway);
}

// The gemm with an integer residual ifm2 and output; q: the accumulator is quantized to codes of
// code_type first.
struct AddQdq {
  const void* ifm2;
  npu_dtype ifm2_type, ofm_type, code_type;
  int q;
  float acc_mul, res_mul, offset, code_zero, code_mul;
};

__global__ void gemm_add_mxfp4_kernel(int64_t total, Gemm p, AddQdq e, void* out) {
  NPU_TID_OF(total);
  const int64_t row = i / p.n, col = i % p.n, x2 = load_int(e.ifm2, e.ifm2_type, i);
  const float acc = bits_f32(gemm_acc<Mxfp4>(p, row, col, bias_bits(p.bias, col), 0, p.k));
  float v;
  if (e.q) {
    const int64_t code = quant(acc, e.acc_mul, e.code_zero, e.code_type);
    v = mac_exact(x2, e.res_mul, mac_exact(code, e.code_mul, e.offset));
  } else {
    v = fma_q(acc, e.acc_mul, mac_exact(x2, e.res_mul, e.offset));
  }
  store_int(out, e.ofm_type, i, float_to_int(v, e.ofm_type, 0, kHalfEven));
}

struct Conv {
  const uint8_t* ifm;
  const uint8_t* wts;
  int64_t w, ci, kh, kw, co, ho, wo, kh_sv, ci_sv, co_sv;
  int sh, sw;
  const uint16_t* ifm16 = nullptr;  // fp8 convolution with an f16 activation (narrowed on load)
  uint16_t ifm_r16 = 0;             // its f16 reciprocal scale
};

// The in-place f16 -> E4M3 narrowing of an f16 activation: the 16-bit f16 product with the
// f16 reciprocal scale, clamped to +-448 in f16, then E4M3 half away (subnormals kept).
__device__ inline uint8_t narrow_f16_fp8(uint16_t x, uint16_t r) {
  const uint16_t p = min16(max16(0xdf00, mul16(x, r, NPU_F16), NPU_F16), 0x5f00, NPU_F16);
  return f32_to_fp8(f16_to_f32(p), kHalfAway);
}

// Folding of output column ox: its lane column, the first input column of its
// folded window and the window geometry.
struct Fold {
  int64_t c, x0, per, ng, cb_n, ktile;
};

__device__ inline Fold fold(const Conv& p, int64_t ox, int ktile) {
  const int64_t fwo = 64 / p.co_sv > 0 ? 64 / p.co_sv : 1;
  const int64_t fkw = p.kw + (fwo - 1) * p.sw;
  const int64_t per = p.ci_sv < ktile ? ktile / p.ci_sv : 1;
  const int64_t fkw_al = (fkw + per - 1) / per * per;
  return {ox % fwo, (ox / fwo) * fwo * p.sw, per, fkw_al / per,
          p.ci_sv >= ktile ? p.ci_sv / ktile : 1, ktile};
}

// Lane l of MMAC (channel group c0, channel block cb, group g): the input pixel
// column and channel, and the kernel column (valid in [0, kw)).
__device__ inline void lane(const Conv& p, const Fold& f, int64_t c0, int64_t cb, int64_t g, int l,
                            int64_t* x, int64_t* ch, int64_t* kx) {
  const int64_t fkx = p.ci_sv >= f.ktile ? g : g * f.per + l / p.ci_sv;
  *ch = p.ci_sv >= f.ktile ? c0 + cb * f.ktile + l : c0 + l % p.ci_sv;
  *x = f.x0 + fkx;
  *kx = fkx - f.c * p.sw;
}

// The MMAC chain of output (oy, ox, oc).
template <typename F>
__device__ uint32_t conv_acc(const Conv& p, int64_t oy, int64_t ox, int64_t oc, uint32_t acc) {
  const Fold f = fold(p, ox, F::kBlk * F::kBlocks);
  const int64_t cib = p.ci / F::kBlk;
  typename F::Fields x[F::kBlocks], z[F::kBlocks];
  for (int64_t kh0 = 0; kh0 < p.kh; kh0 += p.kh_sv)
    for (int64_t c0 = 0; c0 < p.ci; c0 += p.ci_sv)
      for (int64_t cb = 0; cb < f.cb_n; ++cb)
        for (int64_t y = kh0; y < kh0 + p.kh_sv; ++y)
          for (int64_t g = 0; g < f.ng; ++g) {
            for (int b = 0; b < F::kBlocks; ++b) {
              int64_t xx, ch, kx;
              lane(p, f, c0, cb, g, b * F::kBlk, &xx, &ch, &kx);
              const int64_t xi = ((oy * p.sh + y) * p.w + xx) * cib + ch / F::kBlk;
              const int64_t zi = ((y * p.kw + kx) * cib + ch / F::kBlk) * p.co + oc;
              x[b] = F::pad(0);
              if (xx < p.w) {
                if constexpr (std::is_same_v<F, Fp8>)
                  x[b] = p.ifm16 ? narrow_f16_fp8(p.ifm16[xi], p.ifm_r16) : p.ifm[xi];
                else
                  F::fields(p.ifm + xi * F::kBytes, &x[b]);
              }
              // A padding weight block has exponent 1.
              z[b] = F::pad(1);
              if (kx >= 0 && kx < p.kw) F::fields(p.wts + zi * F::kBytes, &z[b]);
            }
            acc = F::mmac(acc, x, z);
          }
  return acc;
}

// ifm2 of the output, broadcast along the axes in `bcast`.
struct Residual {
  const void* ifm2;
  npu_dtype ifm2_type;
  int bcast;
  float coeff;
};

__device__ inline float residual(const Residual& r, const Conv& p, int64_t oy, int64_t ox,
                                 int64_t oc) {
  const int64_t j = bidx(oy, ox, oc, r.bcast, p.wo, p.co).flat();
  if (r.ifm2_type == NPU_FP8) return fp8_to_f32(static_cast<const uint8_t*>(r.ifm2)[j]);
  return load_float(r.ifm2, r.ifm2_type, j);
}

template <typename F>
__global__ void conv_block_kernel(int64_t groups, Conv p, const float* bias, Residual res,
                                  void* out, BlockAct act, npu_dtype ofm_type) {
  NPU_TID_OF(groups);
  const int g = out_group(ofm_type);
  const int64_t pix = i * g / p.co, oc0 = i * g % p.co, oy = pix / p.wo, ox = pix % p.wo;
  float v[kMaxGroup];
  for (int j = 0; j < g; ++j) {
    const int64_t oc = oc0 + j;
    const uint32_t acc0 =
        res.ifm2 ? f32_bits(add_bias(residual(res, p, oy, ox, oc), bias, oc)) : bias_bits(bias, oc);
    v[j] = activate_block(bits_f32(conv_acc<F>(p, oy, ox, oc, acc0)), act);
  }
  store(out, i, v, ofm_type, res.ifm2 ? kHalfEven : kHalfAway);
}

struct ActFp8 {
  int act;
  float coeff0, coeff1, relu6_max;
  const float* slope;
};

__device__ inline float act_fp8(float v, const ActFp8& a, int64_t oc) {
  switch (a.act) {
    case kActRelu:
      return vmax(v, 0.0f);
    case kActRelu6:
      return vclamp(v, 0.0f, a.relu6_max);
    case kActLrelu:
      return fma_q(vmin(v, 0.0f), a.coeff0, vmax(v, 0.0f));
    case kActClip:
      return vclamp(v, a.coeff0, a.coeff1);
    case kActPrelu:
      return v < 0.0f ? mul_q(v, a.slope[oc]) : v;
    default:
      return v;
  }
}

// The in-place narrowing of an f16 activation of the gemm and the depthwise convolution:
// the exact fp32 product with the f16 multiplier, clamped to +-448, then E4M3 half to even.
__device__ inline uint8_t quantize_f16_fp8(uint16_t x, float r) {
  return fp8_out(f16_to_f32(x), r, kHalfEven);
}

__global__ void gemm_fp8_kernel(int64_t total, const void* a, npu_dtype a_type, const uint8_t* b,
                                const float* c0, const float* c2, void* out, int64_t k, int64_t n,
                                float r, npu_dtype ofm_type) {
  NPU_TID_OF(total);
  const int64_t row = i / n, col = i % n;
  uint32_t acc = 0;
  uint8_t xq[64];
  for (int64_t k0 = 0; k0 < k; k0 += 64) {
    const int nv = int(k - k0 < 64 ? k - k0 : 64);
    const int64_t e = row * k + k0;
    const uint8_t* x = xq;
    if (a_type == NPU_F16)
      for (int l = 0; l < nv; ++l)
        xq[l] = quantize_f16_fp8(static_cast<const uint16_t*>(a)[e + l], r);
    else
      x = static_cast<const uint8_t*>(a) + e;
    acc = mmac_fp8(acc, x, 1, b + k0 * n + col, n, nv);
  }
  const float v = fma_q(bits_f32(acc), c2[col], c0[col]);
  store(out, i, &v, ofm_type, kHalfAway);
}

__global__ void conv_fp8_kernel(int64_t total, Conv p, const float* c0, const float* c2,
                                Residual res, void* out, ActFp8 act, npu_dtype ofm_type) {
  NPU_TID_OF(total);
  const int64_t oc = i % p.co, ox = (i / p.co) % p.wo, oy = i / (p.co * p.wo);
  const float acc = bits_f32(conv_acc<Fp8>(p, oy, ox, oc, 0u));
  const float off = res.ifm2 ? fma_q(residual(res, p, oy, ox, oc), res.coeff, c0[oc]) : c0[oc];
  const float v = act_fp8(fma_q(acc, c2[oc], off), act, oc);
  store(out, i, &v, ofm_type, kHalfAway);
}

__global__ void dwc_fp8_kernel(int64_t total, const void* ifm, npu_dtype ifm_type,
                               const uint8_t* wts, const float* c0, const float* c2, void* out,
                               int64_t w, int64_t c, int64_t kh, int64_t kw, int64_t wo, int sh,
                               int sw, float r, int act, float alpha, float relu6_max,
                               npu_dtype ofm_type) {
  NPU_TID_OF(total);
  const int64_t oc = i % c, ox = (i / c) % wo, oy = i / (c * wo);
  float acc = 0.0f;
  for (int64_t y = 0; y < kh; ++y)
    for (int64_t x = 0; x < kw; ++x) {
      const int64_t e = ((oy * sh + y) * w + ox * sw + x) * c + oc;
      const uint8_t xq = ifm_type == NPU_F16
                             ? quantize_f16_fp8(static_cast<const uint16_t*>(ifm)[e], r)
                             : static_cast<const uint8_t*>(ifm)[e];
      acc = add_q(acc, mul_q(fp8_to_f32(xq), fp8_to_f32(wts[(y * kw + x) * c + oc])));
    }
  float v = fma_q(acc, c2[oc], c0[oc]);
  if (act == kActRelu)
    v = vmax(v, 0.0f);
  else if (act == kActRelu6)
    v = vclamp(v, 0.0f, relu6_max);
  else if (act == kActLrelu)
    v = vmax(v, mul_q(v, alpha));
  store(out, i, &v, ofm_type, kHalfAway);
}

// Output types: bf16 or the entry's packed block format; the fp8 entries bf16 / f16 / fp8.
bool block_ofm_ok(npu_dtype t, npu_dtype packed) { return t == NPU_BF16 || t == packed; }
bool fp8_ofm_ok(npu_dtype t) { return is_half_float(t) || t == NPU_FP8; }
bool mxfp4_ofm_ok(npu_dtype t) { return fp8_ofm_ok(t) || t == NPU_MXFP4; }
const uint8_t* u8p(const void* p) { return static_cast<const uint8_t*>(p); }
const float* f32p(const void* p) { return static_cast<const float*>(p); }

// m / n may be 0 (no output); k takes whole MMACs of `lanes` values.
bool gemm_sizes_ok(int64_t m, int64_t k, int64_t n, int lanes) {
  return m >= 0 && n >= 0 && k >= lanes && k % lanes == 0;
}

// The geometry of a convolution whose ci_sv and co_sv its kernel takes (both > 0), kmax the
// limit of kh_sv and kw; false for other arguments it does not take.
bool make_conv(const void* ifm, const void* wts, int64_t h, int64_t w, int64_t ci, int64_t kh,
               int64_t kw, int64_t co, int sh, int sw, int64_t kh_sv, int64_t ci_sv, int64_t co_sv,
               int kmax, Conv* p) {
  *p = {u8p(ifm), u8p(wts), w, ci, kh, kw, co, 0, 0, kh_sv, ci_sv, co_sv, sh, sw};
  return !any_null(ifm, wts) && ci >= 1 && co >= 1 && ci % ci_sv == 0 && co % co_sv == 0 &&
         kh_sv >= 1 && kh_sv <= kmax && kh % kh_sv == 0 && kw <= kmax && stride_1_2(sh) &&
         stride_1_2(sw) && window_out(h, w, kh, kw, sh, sw, &p->ho, &p->wo);
}

// Broadcast bits of ifm2 (h2 x w2 x c2) over the output of p, -1 if it does not broadcast; an
// empty output takes an ifm2 of any height and width.
int residual_bcast(const Conv& p, int64_t h2, int64_t w2, int64_t c2) {
  const int64_t full[3] = {p.ho ? p.ho : h2, p.wo ? p.wo : w2, p.co}, shape[3] = {h2, w2, c2};
  return bcast_check(full, shape);
}

// narrow / activation / output type rules of the bfp16 and mx6 kernels: the activation needs
// the bf16 rounding of narrow and a block-format output.
bool block_act(int narrow, int activation, int max_act, float alpha, npu_dtype ofm_type,
               BlockAct* a) {
  *a = {narrow, activation, scalar_cast(alpha, NPU_BF16, kHalfEven), 0.0f};
  return activation == 0 ||
         (activation > 0 && activation <= max_act && narrow && ofm_type != NPU_BF16);
}

// The activation of the mxfp4 kernels: what the build `type` makes of the runtime code.
bool mxfp4_act(int type, int activation, float alpha, int accuracy_mode, BlockAct* a) {
  const float top = max_finite(NPU_BF16), inf = -neg_inf();
  *a = {type != 0, kActNone, 0.0f, 0.0f};
  if ((accuracy_mode != 1 && (accuracy_mode != 0 || type != 6)) || activation < 0) return false;
  switch (type) {
    case 0:
      return activation == 0;
    case 1:
    case 2:  // an unused bound is the largest finite bf16; the ReLU build has no upper one
      *a = {1, kActClip, activation ? 0.0f : -top, type == 1 ? inf : activation == 2 ? 6.0f : top};
      return activation <= type;
    case 3:
      *a = {1, kActLrelu,
            activation == 3 ? scalar_cast(alpha, NPU_BF16, kHalfEven)
            : activation    ? 0.0f
                            : 1.0f,
            0.0f};
      return activation <= 3 && activation != 2;
    case 6:
      if (activation == 6) a->act = accuracy_mode ? kActGeluF32 : kActGeluTanh;
      return activation == 0 || activation == 6;
  }
  return false;
}

template <typename F>
int gemm_block(void* stream, const void* a, const void* b, const void* bias, void* out,
               npu_dtype ofm_type, int64_t m, int64_t k, int64_t n, const BlockAct& act,
               int64_t gelu_sv_k = 0, int transpose = 0, OutQ q = {}) {
  const int64_t rows = transpose ? n : m, cols = transpose ? m : n;
  const int g = out_group(ofm_type);
  if (any_null(a, b, out) || !gemm_sizes_ok(m, k, n, F::kBlk * F::kBlocks) || cols % g) return -1;
  return launch(stream, elems(rows, cols / g), gemm_block_kernel<F>,
                Gemm{u8p(a), u8p(b), f32p(bias), m, k, n}, out, act, gelu_sv_k, transpose, ofm_type,
                q);
}

int gemm_eltwise(void* stream, const void* a, const void* b, const void* bias,
                 const void* ifm2, npu_dtype ifm2_type, int64_t m2, void* out, int64_t m,
                 int64_t k, int64_t n, int64_t sv_k, int is_mul, npu_dtype ofm_type) {
  const int bfp = ifm2_type == NPU_BFP16, g = out_group(ofm_type);
  if (any_null(a, b, ifm2, out) || !gemm_sizes_ok(m, k, n, 64) || (m2 != 1 && m2 != m) ||
      (ifm2_type != NPU_BF16 && !bfp) || (bfp && (is_mul || n % 64)) ||
      (!is_mul && (sv_k < 64 || sv_k > 4096 || sv_k % 64)) || !block_ofm_ok(ofm_type, NPU_BFP16) ||
      n % g)
    return -1;
  return launch(stream, elems(m, n / g), gemm_eltwise_kernel,
                Gemm{u8p(a), u8p(b), f32p(bias), m, k, n}, Eltwise{ifm2, m2, sv_k, bfp, is_mul},
                out, ofm_type);
}

template <typename F>
int conv_block(void* stream, const void* ifm, const void* wts, const void* bias, const void* ifm2,
               int64_t h2, int64_t w2, int64_t c2, void* out, npu_dtype ofm_type, int64_t h,
               int64_t w, int64_t ci, int64_t kh, int64_t kw, int64_t co, int stride_h,
               int stride_w, int64_t kh_sv, int64_t ci_sv, const BlockAct& act) {
  const int g = out_group(ofm_type);
  Conv p;
  if (!out || !F::ci_sv_ok(ci_sv) ||
      !make_conv(ifm, wts, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv, ci_sv, 64, 15, &p) ||
      co % g)
    return -1;
  const Residual r{ifm2, NPU_BF16, residual_bcast(p, h2, w2, c2), 1.0f};
  if (r.bcast < 0) return -1;
  return launch(stream, elems(p.ho, p.wo, co / g), conv_block_kernel<F>, p, bias, r, out, act,
                ofm_type);
}

int conv_fp8(void* stream, const void* ifm, npu_dtype ifm_type, uint16_t ifm_r16,
             const void* wts, const void* c0, const void* c2, const void* ifm2,
             npu_dtype ifm2_type, int64_t h2, int64_t w2, int64_t c2_dim, float ifm2_coeff,
             void* out, npu_dtype ofm_type, int64_t h, int64_t w, int64_t ci, int64_t kh,
             int64_t kw, int64_t co, int stride_h, int stride_w, int64_t kh_sv, int64_t ci_sv,
             int64_t co_sv, const ActFp8& act) {
  const auto pow2_from_8 = [](int64_t v, int64_t hi) {
    return v >= 8 && v <= hi && (v & (v - 1)) == 0;
  };
  const int a = act.act;
  Conv p;
  if (any_null(c0, c2, out) || (ifm_type != NPU_FP8 && ifm_type != NPU_F16) ||
      !fp8_ofm_ok(ifm2_type) || !fp8_ofm_ok(ofm_type) || !pow2_from_8(ci_sv, 256) ||
      !pow2_from_8(co_sv, 64) ||
      !make_conv(ifm, wts, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv, ci_sv, co_sv, 7, &p) ||
      !((a >= kActNone && a <= kActLrelu) || a == kActClip || (a == kActPrelu && act.slope)))
    return -1;
  if (ifm_type == NPU_F16) {
    p.ifm16 = static_cast<const uint16_t*>(ifm);
    p.ifm_r16 = ifm_r16;
  }
  const Residual r{ifm2, ifm2_type, residual_bcast(p, h2, w2, c2_dim), ifm2_coeff};
  if (r.bcast < 0) return -1;
  return launch(stream, elems(p.ho, p.wo, co), conv_fp8_kernel, p, c0, c2, r, out, act, ofm_type);
}

}  // namespace

extern "C" {

int npu_gemm_bfp16(void* stream, const void* a, const void* b, const void* bias, void* out,
                   npu_dtype ofm_type, int64_t m, int64_t k, int64_t n, int transpose,
                   float quant_multiplier, float zero_point, int narrow, int activation,
                   float lrelu_alpha, int64_t gelu_sv_k) {
  const bool u8 = ofm_type == NPU_U8;
  BlockAct act;
  if (!block_act(narrow, activation, 7, lrelu_alpha, ofm_type, &act) ||
      !(block_ofm_ok(ofm_type, NPU_BFP16) || u8) || (u8 && (!narrow || activation)) ||
      (transpose && ((activation >= 1 && activation <= 3) || ofm_type == NPU_BF16)) ||
      (gelu_sv_k != 0 &&
       (activation != 6 || gelu_sv_k < 64 || gelu_sv_k % 64 != 0 || k % gelu_sv_k != 0)))
    return -1;
  return gemm_block<Bfp16>(stream, a, b, bias, out, ofm_type, m, k, n, act, gelu_sv_k, transpose,
                           {quant_multiplier, zero_point});
}

int npu_gemm_gelu_mul_bfp16(void* stream, const void* a, const void* b_gate, const void* b_up,
                            const void* bias_gate, const void* bias_up, void* out, int64_t m,
                            int64_t k, int64_t n, int activation) {
  if (any_null(a, b_gate, b_up, out) || !gemm_sizes_ok(m, k, n, 64) || n % 8 ||
      !(activation == 0 || (activation >= 5 && activation <= 7)))
    return -1;
  const Gemm gate{u8p(a), u8p(b_gate), f32p(bias_gate), m, k, n};
  const Gemm up{u8p(a), u8p(b_up), f32p(bias_up), m, k, n};
  return launch(stream, elems(m, n / 8), gemm_gated_kernel, gate, up, out, activation);
}

int npu_gemm_add_bfp16(void* stream, const void* a, const void* ifm2, npu_dtype ifm2_type,
                       const void* b, const void* bias, void* out, npu_dtype ofm_type,
                       int64_t m, int64_t k, int64_t n, int64_t m2, int64_t sv_k) {
  return gemm_eltwise(stream, a, b, bias, ifm2, ifm2_type, m2, out, m, k, n, sv_k, 0, ofm_type);
}

int npu_gemm_mul_bfp16(void* stream, const void* a, const void* ifm2, const void* b,
                       const void* bias, void* out, npu_dtype ofm_type, int64_t m, int64_t k,
                       int64_t n, int64_t m2) {
  return gemm_eltwise(stream, a, b, bias, ifm2, NPU_BF16, m2, out, m, k, n, 64, 1, ofm_type);
}

int npu_conv_bfp16(void* stream, const void* ifm, const void* wts, const void* bias, void* out,
                   npu_dtype ofm_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                   int64_t co, int stride_h, int stride_w, int64_t kh_sv, int64_t ci_sv,
                   int narrow, int activation, float lrelu_alpha) {
  BlockAct act;
  if (!block_ofm_ok(ofm_type, NPU_BFP16) ||
      !block_act(narrow, activation, 3, lrelu_alpha, ofm_type, &act))
    return -1;
  return conv_block<Bfp16>(stream, ifm, wts, bias, nullptr, 1, 1, 1, out, ofm_type, h, w, ci, kh,
                           kw, co, stride_h, stride_w, kh_sv, ci_sv, act);
}

int npu_conv_add_bfp16(void* stream, const void* ifm, const void* ifm2, const void* wts,
                       const void* bias, void* out, npu_dtype ofm_type, int64_t h, int64_t w,
                       int64_t ci, int64_t kh, int64_t kw, int64_t co, int64_t h2, int64_t w2,
                       int64_t c2, int stride_h, int stride_w, int64_t kh_sv, int64_t ci_sv) {
  if (!ifm2 || !block_ofm_ok(ofm_type, NPU_BFP16)) return -1;
  return conv_block<Bfp16>(stream, ifm, wts, bias, ifm2, h2, w2, c2, out, ofm_type, h, w, ci, kh,
                           kw, co, stride_h, stride_w, kh_sv, ci_sv, BlockAct{});
}

int npu_gemm_mx6(void* stream, const void* a, const void* b, const void* bias, void* out,
                 npu_dtype ofm_type, int64_t m, int64_t k, int64_t n, int narrow, int activation,
                 float lrelu_alpha) {
  BlockAct act;
  if (!block_ofm_ok(ofm_type, NPU_MX6) ||
      !block_act(narrow, activation, 3, lrelu_alpha, ofm_type, &act))
    return -1;
  return gemm_block<Mx6>(stream, a, b, bias, out, ofm_type, m, k, n, act);
}

int npu_conv_mx6(void* stream, const void* ifm, const void* wts, const void* bias, void* out,
                 npu_dtype ofm_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                 int64_t co, int stride_h, int stride_w, int64_t kh_sv, int64_t ci_sv, int narrow,
                 int activation, float lrelu_alpha) {
  BlockAct act;
  if (!block_ofm_ok(ofm_type, NPU_MX6) ||
      !block_act(narrow, activation, 3, lrelu_alpha, ofm_type, &act))
    return -1;
  return conv_block<Mx6>(stream, ifm, wts, bias, nullptr, 1, 1, 1, out, ofm_type, h, w, ci, kh, kw,
                         co, stride_h, stride_w, kh_sv, ci_sv, act);
}

int npu_gemm_mxfp4(void* stream, const void* a, const void* b, const void* bias, void* out,
                   npu_dtype ofm_type, int64_t m, int64_t k, int64_t n, int activation_type,
                   int activation, float lrelu_alpha, int activation_accuracy_mode) {
  BlockAct act;
  if (!mxfp4_ofm_ok(ofm_type) ||
      !mxfp4_act(activation_type, activation, lrelu_alpha, activation_accuracy_mode, &act))
    return -1;
  return gemm_block<Mxfp4>(stream, a, b, bias, out, ofm_type, m, k, n, act);
}

int npu_conv_mxfp4(void* stream, const void* ifm, const void* wts, const void* bias, void* out,
                   npu_dtype ofm_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                   int64_t co, int stride_h, int stride_w, int64_t kh_sv, int64_t ci_sv,
                   int activation_type, int activation, float lrelu_alpha) {
  BlockAct act;
  if (!mxfp4_ofm_ok(ofm_type) || activation_type > 3 ||
      !mxfp4_act(activation_type, activation, lrelu_alpha, 1, &act))
    return -1;
  return conv_block<Mxfp4>(stream, ifm, wts, bias, nullptr, 1, 1, 1, out, ofm_type, h, w, ci, kh,
                           kw, co, stride_h, stride_w, kh_sv, ci_sv, act);
}

int npu_gemm_add_mxfp4(void* stream, const void* a, const void* ifm2, npu_dtype ifm2_type,
                       const void* b, const void* bias, void* out, npu_dtype ofm_type, int64_t m,
                       int64_t k, int64_t n, float acc_quant_mul, float residual_coeff,
                       float add_constant, int has_gemm_output_q, npu_dtype gemm_output_type,
                       float gemm_zero, float code_coeff) {
  const auto ok = [](npu_dtype t) { return t == NPU_I8 || t == NPU_I16; };
  if (any_null(a, b, ifm2, out) || !gemm_sizes_ok(m, k, n, 64) || !ok(ifm2_type) || !ok(ofm_type) ||
      (has_gemm_output_q != 0 && has_gemm_output_q != 1) ||
      (has_gemm_output_q && !ok(gemm_output_type)))
    return -1;
  return launch(stream, elems(m, n), gemm_add_mxfp4_kernel,
                Gemm{u8p(a), u8p(b), f32p(bias), m, k, n},
                AddQdq{ifm2, ifm2_type, ofm_type, gemm_output_type, has_gemm_output_q,
                       acc_quant_mul, residual_coeff, add_constant, gemm_zero, code_coeff},
                out);
}

int npu_gemm_fp8(void* stream, const void* a, npu_dtype a_type, const void* b, const void* c0,
                 const void* c2, void* out, npu_dtype ofm_type, int64_t m, int64_t k, int64_t n,
                 float ifm_quant_mult) {
  if (any_null(a, b, c0, c2, out) || (a_type != NPU_FP8 && a_type != NPU_F16) || m < 0 ||
      k < 1 || n < 0 || !fp8_ofm_ok(ofm_type))
    return -1;
  // the fp32 multiplier is rounded to f16 on the core (half to even)
  const float r = scalar_cast(ifm_quant_mult, NPU_F16, kHalfEven);
  return launch(stream, elems(m, n), gemm_fp8_kernel, a, a_type, b, c0, c2, out, k, n, r, ofm_type);
}

int npu_conv_fp8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                 const void* c0, const void* c2, const void* slope, void* out,
                 npu_dtype ofm_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                 int64_t co, int stride_h, int stride_w, int64_t kh_sv, int64_t ci_sv,
                 int64_t co_sv, uint16_t ifm_scale_recip_f16, int activation,
                 float activation_coeff0, float activation_coeff1, float relu6_max) {
  const ActFp8 act{activation, activation_coeff0, activation_coeff1, relu6_max, f32p(slope)};
  return conv_fp8(stream, ifm, ifm_type, ifm_scale_recip_f16, wts, c0, c2, nullptr, NPU_FP8, 1,
                  1, 1, 0.0f, out, ofm_type, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv,
                  ci_sv, co_sv, act);
}

int npu_conv_add_fp8(void* stream, const void* ifm, const void* ifm2, npu_dtype ifm2_type,
                     const void* wts, const void* c0, const void* c2, void* out,
                     npu_dtype ofm_type, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                     int64_t co, int64_t h2, int64_t w2, int64_t c2_dim, int stride_h,
                     int stride_w, int64_t kh_sv, int64_t ci_sv, int64_t co_sv,
                     float ifm2_coeff) {
  if (!ifm2) return -1;
  return conv_fp8(stream, ifm, NPU_FP8, 0, wts, c0, c2, ifm2, ifm2_type, h2, w2, c2_dim, ifm2_coeff,
                  out, ofm_type, h, w, ci, kh, kw, co, stride_h, stride_w, kh_sv, ci_sv, co_sv,
                  ActFp8{});
}

int npu_depthwise_conv_fp8(void* stream, const void* ifm, npu_dtype ifm_type, const void* wts,
                           const void* c0, const void* c2, void* out, npu_dtype ofm_type, int64_t h,
                           int64_t w, int64_t c, int64_t kh, int64_t kw, int stride_h, int stride_w,
                           uint16_t ifm_scale_recip_f16, int activation, float alpha,
                           float relu6_max) {
  int64_t ho, wo;
  if (any_null(ifm, wts, c0, c2, out) || (ifm_type != NPU_FP8 && ifm_type != NPU_F16) || kh > 15 ||
      kw > 15 || c < 64 || c % 64 || !stride_1_2(stride_h) || !stride_1_2(stride_w) ||
      !window_out(h, w, kh, kw, stride_h, stride_w, &ho, &wo) || activation < kActNone ||
      activation > kActLrelu || !fp8_ofm_ok(ofm_type))
    return -1;
  return launch(stream, elems(ho, wo, c), dwc_fp8_kernel, ifm, ifm_type, wts, c0, c2, out, w, c, kh,
                kw, wo, stride_h, stride_w, f16_to_f32(ifm_scale_recip_f16), activation, alpha,
                relu6_max, ofm_type);
}

}  // extern "C"

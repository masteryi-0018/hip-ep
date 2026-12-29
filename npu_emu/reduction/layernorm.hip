/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Layer norm, RMS norm and L2 norm kernels. One thread per row: the lane walk
 * of a row is sequential.
 */
#include <hip/hip_runtime.h>

#include "common/npu_emu.h"
#include "common/bits.h"
#include "common/block_fp.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/mmac.h"
#include "common/nlf.h"
#include "common/quant.h"
#include "reduction/layernorm.h"

using namespace npu_emu;

namespace {

constexpr int kLanes = 32;

struct Src {
  const void* p;
  npu_dtype t;
  int64_t n;  // elements in the buffer (fp8 / bfp16 decode groups are buffer-aligned)
};

__device__ inline float ld(const Src& s, int64_t i) { return load_any(s.p, s.t, i, s.n); }
__device__ inline int64_t ld_int(const Src& s, int64_t i) { return load_int(s.p, s.t, i); }

// Output sink. bfp16 blocks are encoded from values rounded to `block_t` (BF16 / F16); integer
// types take sat(rne(v * q_scale + q_zp)) when quantize is set, else sat(rne(v)).
struct Dst {
  void* p;
  npu_dtype t, block_t;
  bool quantize;
  float q_scale, q_zp;
};

__device__ inline void st1(const Dst& d, int64_t i, float v) {
  if (!is_small_int(d.t)) return store_float(d.p, d.t, i, v, kHalfEven);
  store_int(d.p, d.t, i,
            d.quantize ? quant(v, d.q_scale, d.q_zp, d.t) : float_to_int(v, d.t, 0, kHalfEven));
}

// Stores f(c) for the C channels of the row at element `base` (bfp16: C % 8 == 0).
template <typename F>
__device__ inline void st_row(const Dst& d, int64_t base, int C, F f) {
  float v[8];
  for (int c = 0; c < C; ++c) {
    if (d.t != NPU_BFP16) {
      st1(d, base + c, f(c));
      continue;
    }
    v[c & 7] = round_float(f(c), d.block_t, kHalfEven);
    if ((c & 7) == 7)
      encode_bfp16(v, kHalfEven, static_cast<uint8_t*>(d.p) + ((base + c) >> 3) * 9);
  }
}

// Sums of f(c)^2 over the channels of each lane, from +0.
template <typename F>
__device__ inline void lane_sumsq(F f, int C, float* acc) {
  for (int l = 0; l < kLanes; ++l) acc[l] = 0.0f;
  for (int c = 0; c < C; ++c) {
    const float x = f(c);
    acc[c & (kLanes - 1)] = fma_q(x, x, acc[c & (kLanes - 1)]);
  }
}

// x = dequant(q, scale, offset) rounded half to even to the compute type; the offset is the
// negated product -(zp * scale), not dq_offset's (-zp) * scale.
struct Dq {
  float scale, offset;
};
__device__ inline float dq(const Dq& c, int64_t q, npu_dtype compute) {
  return round_float(dequant(q, c.scale, c.offset), compute, kHalfEven);
}

// Reciprocal square root: bf16 exponent seed and two Newton steps.
__device__ inline float fast_rsqrt(float x) {
  x = vmax(x, 1.0e-5f);
  const int half = int(f32_to_bf16(x, kHalfEven)) >> 1;  // positive: floor == shift
  float y = bf16_to_f32(uint16_t(0x5f37 - half));
  const float h = mul_q(x, 0.5f);
  for (int k = 0; k < 2; ++k) {
    const float yy = mul_q(y, y);
    y = mul_q(y, msc_q(h, yy, 1.5f));
  }
  return y;
}

// Reciprocal square root: f16 seed 0x59bb - rne(bits / 2) from the clamped
// value, Newton steps on the unclamped one.
__device__ inline float rsqrt16(float v) {
  const float vs = vclamp(v, 6.2e-5f, 65000.0f);
  const int b = int(f32_to_f16(vs, kHalfEven));  // positive, < 0x7c00
  const int bh = int(shift_round(b, 1, kHalfEven));  // b / 2, half to even
  float y = f16_to_f32(uint16_t(0x59bb - bh));
  const float h = mul_q(v, 0.5f);
  for (int k = 0; k < 2; ++k) {
    const float y2 = mul_q(y, y);
    y = mul_q(y, msc_q(h, y2, 1.5f));
  }
  return y;
}

// Statistics over channels [0, c_real) with divisor c_real; the rest of the
// row only takes part in the normalization.
__global__ void core_layernorm_kernel(int64_t n, Src in, Src alpha, Src beta, Dst out, int C,
                                      int c_real, float eps, npu_dtype ik_type, NlfTables t) {
  NPU_TID;
  const int64_t base = i * C;
  const float inv_s = hw_inv_f32(float(c_real), t.inv);
  float ax[kLanes], ax2[kLanes];
  for (int l = 0; l < kLanes; ++l) ax[l] = ax2[l] = 0.0f;
  for (int c = 0; c < C; ++c) {
    const float x = c < c_real ? ld(in, base + c) : 0.0f;
    const int l = c & (kLanes - 1);
    ax[l] = fma_q(x, inv_s, ax[l]);
    ax2[l] = fma_q(x, x, ax2[l]);
  }
  for (int l = 0; l < kLanes; ++l) ax2[l] = mul_q(ax2[l], inv_s);
  const float mu = vaddr_f32_reduce(ax, kLanes);
  float var = vaddr_f32_reduce(ax2, kLanes, true, eps);
  var = msc_q(mu, mu, var);
  const float istd = hw_invsqrt_f32(var, t.isq);
  const float mis = negmul_q(istd, mu);
  const float ik = round_float(istd, ik_type, kHalfEven);
  st_row(out, base, C,
         [&](int c) { return fma_q(fma_q(ld(in, base + c), ik, mis), ld(alpha, c), ld(beta, c)); });
}

__global__ void rmsnorm_kernel(int64_t n, Src in, Src gamma, Dst out, int C, float inv_inner,
                               float eps, NlfTables t) {
  NPU_TID;
  const int64_t base = i * C;
  float acc[kLanes];
  lane_sumsq([&](int c) { return ld(in, base + c); }, C, acc);
  const float s = vaddr_f32_reduce(acc, kLanes);
  // Unfused multiply and add.
  const float r = hw_invsqrt_f32(add_q(mul_q(s, inv_inner), eps), t.isq);
  st_row(out, base, C, [&](int c) { return mul_q(mul_q(ld(in, base + c), r), ld(gamma, c)); });
}

__global__ void l2norm_kernel(int64_t n, Src in, Src alpha, Src beta, Dst out, int C, NlfTables t) {
  NPU_TID;
  const int64_t base = i * C;
  float acc[kLanes];
  lane_sumsq([&](int c) { return ld(in, base + c); }, C, acc);
  const float r = hw_invsqrt_f32(vaddr_f32_reduce(acc, kLanes, true, 1e-12f), t.isq);
  st_row(out, base, C,
         [&](int c) { return fma_q(mul_q(ld(alpha, c), ld(in, base + c)), r, ld(beta, c)); });
}

// Quantized L2 norm, bf16 compute; alpha and beta may both be null.
__global__ void qdq_l2norm_kernel(int64_t n, Src in, Dq dqc, Src alpha, Src beta, Dst out, int C,
                                  NlfTables t) {
  NPU_TID;
  const int64_t base = i * C;
  auto x = [&](int c) { return dq(dqc, ld_int(in, base + c), NPU_BF16); };
  float acc[kLanes];
  lane_sumsq(x, C, acc);
  const float r = vmin(hw_invsqrt_f32(vaddr_f32_reduce(acc, kLanes), t.isq), 1e12f);
  st_row(out, base, C, [&](int c) {
    const float y = alpha.p ? fma_q(x(c), mul_q(ld(alpha, c), r), ld(beta, c)) : mul_q(x(c), r);
    return round_float(y, NPU_BF16, kHalfEven);
  });
}

// How a row's layer-norm input is formed; cd() = rounded half to even to the compute type,
// A = cd(dq_a(a)) for an integer a, else a itself.
enum PreMode {
  kPreDq = 0,       // A
  kPreAdd = 1,      // cd(A + b), b float
  kPreDqAdd = 2,    // cd(A + cd(dq_b(b)))
  kPreAddAddC = 3,  // cd(A + fp32(dq_b(b) + k[c]))
};

struct Pre {
  int mode;
  Src a, b, k;  // k: per-channel add_const (kPreAddAddC)
  Dq da, db;
  npu_dtype compute;  // BF16 / F16 / F32
};

__device__ inline float pre(const Pre& p, int64_t i, int c) {
  // a (integers dequantized), then the sum with b in one fp32 add, rounded to the compute type
  const float a = is_small_int(p.a.t) ? dq(p.da, ld_int(p.a, i), p.compute) : ld(p.a, i);
  float b;
  switch (p.mode) {
    case kPreDq:
      return a;
    case kPreDqAdd:
      b = dq(p.db, ld_int(p.b, i), p.compute);
      break;
    case kPreAddAddC:
      b = add_q(dequant(ld_int(p.b, i), p.db.scale, p.db.offset), ld(p.k, c));
      break;
    default:  // kPreAdd
      b = ld(p.b, i);
      break;
  }
  return round_float(add_q(a, b), p.compute, kHalfEven);
}

enum Stats {
  kFused = 0,        // reduce-add of scaled lanes, eps in lane 16
  kBatched = 1,      // reduce-add of raw lane sums
  kBatchedFast = 2,  // as kBatched with fast_rsqrt
  kC8Fused = 3,
  kC8BatchedFast = 4,
  kFusedMmac = 5,  // as kFused, the lane sums of bf16 values in the matrix unit
};

struct Ln {
  int stats;
  float eps;
};

// mu and inv_std of one row whose values come from pre(); ik is inv_std
// rounded to the compute type, mis = -mu * inv_std.
__device__ inline void ln_stats(const Pre& p, int64_t base, int C, const Ln& ln, float inv_s,
                                const NlfTables& t, float* ik_out, float* mis_out) {
  float mu, istd;
  if (ln.stats == kC8Fused || ln.stats == kC8BatchedFast) {
    float sx[8], sq[8];
    for (int l = 0; l < 8; ++l) {
      const float x = pre(p, base + l, l);
      sx[l] = x;  // x * 1.0 into a cleared accumulator
      sq[l] = mul_q(x, x);
    }
    int c = 8;
    if (ln.stats == kC8Fused && C > 8) {
      // The second group is added with unfused squares.
      for (int l = 0; l < 8; ++l) {
        const float x = pre(p, base + 8 + l, 8 + l);
        sx[l] = add_q(sx[l], x);
        sq[l] = add_q(sq[l], mul_q(x, x));
      }
      c = 16;
    }
    for (; c < C; ++c) {
      const float x = pre(p, base + c, c);
      sx[c & 7] = add_q(sx[c & 7], x);
      sq[c & 7] = fma_q(x, x, sq[c & 7]);
    }
    // Tree ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7)).
    auto fold = [](const float* v) {
      float a[4], b[2];
      for (int k = 0; k < 4; ++k) a[k] = add_q(v[k], v[k + 4]);
      for (int k = 0; k < 2; ++k) b[k] = add_q(a[k], a[k + 2]);
      return add_q(b[0], b[1]);
    };
    const float s1 = fold(sx), s2 = fold(sq);
    mu = mul_q(s1, inv_s);
    const float va = add_q(mul_q(s2, inv_s), ln.eps);
    const float var = msc_q(mu, mu, va);
    istd = ln.stats == kC8Fused ? hw_invsqrt_f32(var, t.isq) : fast_rsqrt(var);
    *mis_out = mul_q(neg_f32(mu), istd);
    *ik_out = round_float(istd, p.compute, kHalfEven);
    return;
  }
  float sx[kLanes], sq[kLanes];
  for (int l = 0; l < kLanes; ++l) sx[l] = sq[l] = 0.0f;
  const bool mmac = ln.stats == kFusedMmac;
  for (int c = 0; c < C; ++c) {
    const float x = pre(p, base + c, c);
    const int l = c & (kLanes - 1);
    // An infinite or NaN x makes the whole row NaN, whichever lanes its MMAC spreads it to.
    sx[l] = mmac ? mmac_add_bf16(sx[l], x) : add_q(sx[l], x);
    sq[l] = fma_q(x, x, sq[l]);
  }
  if (ln.stats == kFused || mmac) {
    for (int l = 0; l < kLanes; ++l) {
      sx[l] = mul_q(sx[l], inv_s);
      sq[l] = fma_q(sq[l], inv_s, l == 16 ? ln.eps : 0.0f);
    }
    mu = vaddr_f32_reduce(sx, kLanes);
    const float var = msc_q(mu, mu, vaddr_f32_reduce(sq, kLanes));
    istd = hw_invsqrt_f32(var, t.isq);
  } else {
    mu = mul_q(vaddr_f32_reduce(sx, kLanes), inv_s);
    const float e2 = fma_q(vaddr_f32_reduce(sq, kLanes), inv_s, ln.eps);
    const float var = msc_q(mu, mu, e2);
    istd = ln.stats == kBatched ? hw_invsqrt_f32(var, t.isq) : fast_rsqrt(var);
  }
  *mis_out = negmul_q(mu, istd);
  *ik_out = round_float(istd, p.compute, kHalfEven);
}

// out_round: the dtype the result is rounded to before the store (F32 = none).
__global__ void layernorm_kernel(int64_t n, Pre p, Ln ln, Src alpha, Src beta, Dst out,
                                 npu_dtype out_round, int C, NlfTables t) {
  NPU_TID;
  const int64_t base = i * C;
  const float inv_s = hw_inv_f32(float(C), t.inv);
  float ik, mis;
  ln_stats(p, base, C, ln, inv_s, t, &ik, &mis);
  st_row(out, base, C, [&](int c) {
    const float t0 = fma_q(pre(p, base + c, c), ik, mis);
    return round_float(fma_q(t0, ld(alpha, c), ld(beta, c)), out_round, kHalfEven);
  });
}

// Integer statistics on the raw codes.
__global__ void qln_integer_kernel(int64_t n, Src in, const float* alpha, const float* beta,
                                   Dst out, int C, float dq_scale, NlfTables t) {
  NPU_TID;
  const int64_t base = i * C;
  int64_t S = 0, Q = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t q = ld_int(in, base + c);
    S += q;
    Q += q * q;
  }
  const float inv_c = hw_inv_f32(float(C), t.inv);
  const float eps2 = mul_q(1e-5f, hw_inv_f32(mul_q(dq_scale, dq_scale), t.inv));
  // Centred on the rounded mean m: ds = sum(q - m) and dq = sum((q - m)^2) are exact.
  const int64_t m = float_to_int(mac_exact(S, inv_c, 0.0f), NPU_I16, 0, kHalfEven);
  const int64_t ds = S - C * m, dq = Q - C * m * m - 2 * m * ds;
  const float mu = mac_exact(ds, inv_c, 0.0f);
  const float e2 = mac_exact(dq, inv_c, eps2);
  const float var = vmax(msc_q(mu, mu, e2), eps2);
  const float r = round_float(rsqrt16(var), NPU_F16, kHalfEven);
  const float mub = mac_exact(S, inv_c, 1536.0f);
  const float cc = negmul_q(mub, r);
  st_row(out, base, C, [&](int c) {
    // 1536 + q is exact in f16 for 8-bit q.
    const float x = float(1536 + ld_int(in, base + c));
    return fma_q(fma_q(x, r, cc), alpha[c], beta[c]);
  });
}

Dst dst(void* p, npu_dtype t, npu_dtype block_t = NPU_BF16) {
  return Dst{p, t, block_t, false, 0.0f, 0.0f};
}
Dst qdst(void* p, npu_dtype t, float q_scale, float q_zp) {
  return Dst{p, t, NPU_BF16, true, q_scale, q_zp};
}
Dq dqc(float scale, float zp) { return Dq{scale, negmul_q(zp, scale)}; }

// Type of the per-channel weights of a float norm.
npu_dtype weight_type(npu_dtype t) { return t == NPU_FP8 ? NPU_F16 : t; }

bool is_io_float(npu_dtype t) { return is_half_float(t) || t == NPU_FP8; }

// rows x C elements with C a positive multiple of `mult`; rows may be 0.
bool rows_ok(int64_t rows, int C, int mult) {
  return C > 0 && C % mult == 0 && elems(rows, C) >= 0;
}

// One thread per row of a kernel whose last parameter is the function-unit tables.
template <typename K, typename... A>
int launch_nlf(void* stream, int64_t rows, K kernel, A... args) {
  if (rows == 0) return 0;
  NlfTables t;
  if (int rc = nlf_tables(&t)) return rc;
  return launch(stream, rows, kernel, args..., t);
}

// ik_type: the type inv_std is rounded to before the normalization (F32 = kept).
int core_impl(void* stream, const void* in, npu_dtype in_type, const void* alpha, const void* beta,
              void* out, npu_dtype out_type, npu_dtype weights, npu_dtype ik_type, int64_t rows,
              int C, int c_real = 0, float eps = 1e-12f) {
  if (!rows_ok(rows, C, 32) || any_null(in, alpha, beta, out)) return -1;
  return launch_nlf(stream, rows, core_layernorm_kernel, Src{in, in_type, rows * C},
                    Src{alpha, weights, C}, Src{beta, weights, C}, dst(out, out_type), C,
                    c_real ? c_real : C, eps, ik_type);
}

// The output type is the input type.
int rms_impl(void* stream, const void* in, npu_dtype type, npu_dtype gamma_type, const void* gamma,
             void* out, int64_t rows, int C, float inv_inner, float eps) {
  if (!rows_ok(rows, C, 32) || any_null(in, gamma, out)) return -1;
  // The kernel takes an all-zero epsilon word for 1e-12 (+0 only; -0 stays -0).
  if (f32_bits(eps) == 0) eps = 1e-12f;
  return launch_nlf(stream, rows, rmsnorm_kernel, Src{in, type, rows * C},
                    Src{gamma, gamma_type, C}, dst(out, type), C, inv_inner, eps);
}

int qdq_l2_impl(int bits, void* stream, const void* in, npu_dtype in_type, const void* alpha,
                const void* beta, void* out, npu_dtype out_type, int64_t rows, int C, float dq_zp,
                float dq_sc, float q_zp, float q_sc) {
  if (!rows_ok(rows, C, 32) || any_null(in, out) || !is_int_bits(in_type, bits) ||
      !is_int_bits(out_type, bits) || (alpha == nullptr) != (beta == nullptr))
    return -1;
  return launch_nlf(stream, rows, qdq_l2norm_kernel, Src{in, in_type, rows * C}, dqc(dq_sc, dq_zp),
                    Src{alpha, NPU_BF16, C}, Src{beta, NPU_BF16, C},
                    qdst(out, out_type, q_sc, q_zp), C);
}

// Layer norm of the add entries: `stats` is an NPU_LN_STATS_* code, alpha / beta are of `weights`.
int ln_impl(void* stream, const Pre& p, npu_dtype weights, const void* alpha, const void* beta,
            Dst out, npu_dtype out_round, int64_t rows, int C, float eps, int stats) {
  if (!rows_ok(rows, C, 1) || any_null(p.a.p, p.b.p, alpha, beta, out.p) ||
      (stats != NPU_LN_STATS_FUSED && stats != NPU_LN_STATS_BATCHED) ||
      (stats == NPU_LN_STATS_BATCHED && C != 64 && C != 96))
    return -1;
  return launch_nlf(stream, rows, layernorm_kernel, p,
                    Ln{stats == NPU_LN_STATS_FUSED ? kFused : kBatched, eps},
                    Src{alpha, weights, C}, Src{beta, weights, C}, out, out_round, C);
}

int add_ln(void* stream, const void* a, const void* b, npu_dtype in_type, const void* alpha,
           const void* beta, void* out, int64_t rows, int C, float eps, int stats) {
  if (!is_io_float(in_type) || (in_type == NPU_FP8 && C % 8)) return -1;
  const int64_t n = elems(rows, C);
  // fp8: the sum is f16, the result is stored straight to fp8.
  const npu_dtype compute = weight_type(in_type);
  const Pre p{kPreAdd, {a, in_type, n}, {b, in_type, n}, {}, {}, {}, compute};
  return ln_impl(stream, p, compute, alpha, beta, dst(out, in_type), NPU_F32, rows, C, eps, stats);
}

}  // namespace

extern "C" {

int npu_layer_norm_bf16(void* stream, const void* in, npu_dtype in_type, const void* alpha,
                        const void* beta, void* out, int64_t rows, int C, int C_real,
                        float epsilon) {
  const bool fp8 = in_type == NPU_FP8;
  if (!is_io_float(in_type) || (fp8 && C % 64) || C_real < 0 || C_real > C ||
      (C_real == 0 ? epsilon != 1e-12f : in_type != NPU_BF16))
    return -1;
  return core_impl(stream, in, in_type, alpha, beta, out, in_type, weight_type(in_type),
                   fp8 ? NPU_F32 : in_type, rows, C, C_real, epsilon);
}

int npu_layer_norm_bfp16(void* stream, const void* in, const void* alpha, const void* beta,
                         void* out, int64_t rows, int C) {
  return core_impl(stream, in, NPU_BFP16, alpha, beta, out, NPU_BFP16, NPU_BF16, NPU_BF16, rows, C);
}

int npu_layer_norm_bf16_bfp16(void* stream, const void* in, const void* alpha,
                              const void* beta, void* out, int64_t rows, int C) {
  return core_impl(stream, in, NPU_BF16, alpha, beta, out, NPU_BFP16, NPU_BF16, NPU_BF16, rows, C);
}

int npu_rmsnorm_bf16(void* stream, const void* in, npu_dtype in_type, const void* gamma,
                     void* out, int64_t rows, int C, float inv_inner_dim, float epsilon) {
  if (!is_io_float(in_type)) return -1;
  return rms_impl(stream, in, in_type, weight_type(in_type), gamma, out, rows, C, inv_inner_dim,
                  epsilon);
}

int npu_rmsnorm_bfp16(void* stream, const void* in, const void* gamma, void* out,
                      int64_t rows, int C, float inv_inner_dim, float epsilon) {
  return rms_impl(stream, in, NPU_BFP16, NPU_BF16, gamma, out, rows, C, inv_inner_dim, epsilon);
}

int npu_l2_norm_bf16(void* stream, const void* in, npu_dtype in_type, const void* alpha,
                     const void* beta, void* out, int64_t rows, int C) {
  if (!is_io_float(in_type) || !rows_ok(rows, C, in_type == NPU_FP8 ? 64 : 32) ||
      any_null(in, alpha, beta, out))
    return -1;
  const npu_dtype weights = weight_type(in_type);
  return launch_nlf(stream, rows, l2norm_kernel, Src{in, in_type, rows * C}, Src{alpha, weights, C},
                    Src{beta, weights, C}, dst(out, in_type), C);
}

int npu_qdq_l2norm_a8(void* stream, const void* in, npu_dtype in_type, const void* alpha,
                      const void* beta, void* out, npu_dtype out_type, int64_t rows, int C,
                      float dq_zp, float dq_sc, float q_zp, float q_sc) {
  return qdq_l2_impl(8, stream, in, in_type, alpha, beta, out, out_type, rows, C, dq_zp, dq_sc,
                     q_zp, q_sc);
}

int npu_qdq_l2norm_a16(void* stream, const void* in, npu_dtype in_type, const void* alpha,
                       const void* beta, void* out, npu_dtype out_type, int64_t rows, int C,
                       float dq_zp, float dq_sc, float q_zp, float q_sc) {
  return qdq_l2_impl(16, stream, in, in_type, alpha, beta, out, out_type, rows, C, dq_zp, dq_sc,
                     q_zp, q_sc);
}

int npu_add_layernorm_bf16(void* stream, const void* a, const void* b, npu_dtype in_type,
                           const void* alpha, const void* beta, void* out, int64_t rows,
                           int C, float epsilon, npu_ln_stats stats) {
  return add_ln(stream, a, b, in_type, alpha, beta, out, rows, C, epsilon, stats);
}

int npu_add_layernorm_const_bf16(void* stream, const void* a, const void* add_const,
                                 npu_dtype in_type, const void* alpha, const void* beta,
                                 void* out, int64_t rows, int C, float epsilon,
                                 npu_ln_stats stats) {
  return add_ln(stream, a, add_const, in_type, alpha, beta, out, rows, C, epsilon, stats);
}

int npu_qdq_add_layernorm(void* stream, const void* a, const void* b, npu_dtype in_type,
                          const void* alpha, const void* beta, npu_dtype compute_type,
                          void* out, npu_dtype out_type, int64_t rows, int C, float dq_zp,
                          float dq_sc, float q_zp, float q_sc, float dq2_zp, float dq2_sc,
                          float epsilon, npu_ln_stats stats) {
  if (!is_small_int(in_type) || !is_small_int(out_type) || !is_half_float(compute_type)) return -1;
  const int64_t n = elems(rows, C);
  const Pre p{kPreDqAdd,         {a, in_type, n},     {b, in_type, n}, {},
              dqc(dq_sc, dq_zp), dqc(dq2_sc, dq2_zp), compute_type};
  return ln_impl(stream, p, compute_type, alpha, beta, qdst(out, out_type, q_sc, q_zp),
                 compute_type, rows, C, epsilon, stats);
}

int npu_qdq_add_layernorm_const(void* stream, const void* a, npu_dtype in_type,
                                const void* add_const, npu_dtype compute_type,
                                const void* alpha, const void* beta, void* out,
                                npu_dtype out_type, int64_t rows, int C, float dq_zp,
                                float dq_sc, float q_zp, float q_sc, float epsilon,
                                npu_ln_stats stats) {
  if (!is_small_int(in_type) || !is_small_int(out_type) || !is_half_float(compute_type)) return -1;
  const int64_t n = elems(rows, C);
  const Pre p{kPreAdd, {a, in_type, n}, {add_const, compute_type, n}, {}, dqc(dq_sc, dq_zp),
              {},      compute_type};
  return ln_impl(stream, p, compute_type, alpha, beta, qdst(out, out_type, q_sc, q_zp),
                 compute_type, rows, C, epsilon, stats);
}

int npu_qdq_add_add_const_layernorm(void* stream, const void* a, npu_dtype a_type,
                                    const void* b, npu_dtype b_type, const void* add_const,
                                    npu_dtype compute_type, const void* alpha,
                                    const void* beta, void* out, npu_dtype out_type,
                                    int64_t rows, int C, float dq_zp, float dq_sc, float q_zp,
                                    float q_sc, float dq2_zp, float dq2_sc, float epsilon,
                                    npu_ln_stats stats) {
  // An integer a is read with b's width and signedness: the types must agree.
  if (!add_const || !is_small_int(b_type) || !is_small_int(out_type) ||
      !is_plain_float(compute_type) || !(a_type == b_type || a_type == compute_type))
    return -1;
  const int64_t n = elems(rows, C);
  const Pre p{kPreAddAddC,       {a, a_type, n},      {b, b_type, n}, {add_const, compute_type, C},
              dqc(dq_sc, dq_zp), dqc(dq2_sc, dq2_zp), compute_type};
  return ln_impl(stream, p, compute_type, alpha, beta, qdst(out, out_type, q_sc, q_zp),
                 compute_type, rows, C, epsilon, stats);
}

int npu_qdq_layernorm(void* stream, const void* in, npu_dtype in_type, const void* alpha,
                      const void* beta, void* out, npu_dtype out_type, int64_t rows, int C,
                      npu_dtype compute_type, float dq_zp, float dq_sc, npu_qln_variant variant) {
  if (!rows_ok(rows, C, 1) || any_null(in, alpha, beta, out) || !is_small_int(in_type) ||
      !is_small_int(out_type) || !is_plain_float(compute_type))
    return -1;
  const Src x{in, in_type, rows * C};
  int stats;
  bool ok = true;
  switch (variant) {
    case NPU_QLN_INTEGER:
      if (!is_i8(in_type) || !is_i8(out_type) || compute_type != NPU_F16 ||
          (C != 64 && C != 96 && C != 192 && (C % 64 || C < 256 || C > 768)))
        return -1;
      return launch_nlf(stream, rows, qln_integer_kernel, x, alpha, beta, dst(out, out_type), C,
                        dq_sc);
    case NPU_QLN_FUSED:
      stats = kFused;
      break;
    case NPU_QLN_FUSED_MMAC:
      stats = kFusedMmac, ok = compute_type == NPU_BF16 && C % kLanes == 0 && C >= 1024;
      break;
    case NPU_QLN_BATCHED:
      stats = kBatchedFast, ok = C == 64 || C == 96;
      break;
    case NPU_QLN_C8_FUSED:
      stats = kC8Fused, ok = C % 8 == 0 && C < 32;
      break;
    case NPU_QLN_C8_BATCHED:
      stats = kC8BatchedFast, ok = C == 8 || C == 16;
      break;
    default:
      return -1;
  }
  if (!ok) return -1;
  return launch_nlf(stream, rows, layernorm_kernel,
                    Pre{kPreDq, x, {}, {}, dqc(dq_sc, dq_zp), {}, compute_type}, Ln{stats, 1.0e-5f},
                    Src{alpha, NPU_F32, C}, Src{beta, NPU_F32, C}, dst(out, out_type), NPU_F32, C);
}

int npu_layer_norm_a8_bfp16(void* stream, const void* in, npu_dtype in_type, const void* alpha,
                            const void* beta, void* out, int64_t rows, int C, float dq_zp,
                            float dq_sc, npu_qln_variant variant) {
  if (!rows_ok(rows, C, 32) || any_null(in, alpha, beta, out) || !is_i8(in_type) ||
      (variant != NPU_QLN_FUSED && variant != NPU_QLN_BATCHED) ||
      (variant == NPU_QLN_BATCHED && C != 64 && C != 96))
    return -1;
  const Pre p{kPreDq, {in, in_type, rows * C}, {}, {}, dqc(dq_sc, dq_zp), {}, NPU_F16};
  return launch_nlf(stream, rows, layernorm_kernel, p,
                    Ln{variant == NPU_QLN_FUSED ? kFused : kBatchedFast, 1.0e-5f},
                    Src{alpha, NPU_F16, C}, Src{beta, NPU_F16, C}, dst(out, NPU_BFP16, NPU_F16),
                    NPU_F32, C);
}

}  // extern "C"

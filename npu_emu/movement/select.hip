/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Selection entry points: one thread per output element (per 8-channel fp8
 * row, per row for top-k).
 */
#include <hip/hip_runtime.h>

#include "common/bcast.h"
#include "common/block_fp.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/minmax.h"
#include "common/mmac.h"
#include "common/quant.h"
#include "common/window.h"
#include "movement/select.h"

using namespace npu_emu;

namespace {

__global__ void abs_half_kernel(int64_t n, const uint16_t* in, uint16_t* out) {
  NPU_TID;
  out[i] = in[i] & 0x7fff;
}

// 0 - x as a 16-bit vector subtract.
__global__ void neg_half_kernel(int64_t n, const uint16_t* in, npu_dtype dtype, uint16_t* out) {
  NPU_TID;
  out[i] = sub16(0, in[i], dtype);
}

__global__ void clip_half_kernel(int64_t n, const uint16_t* in, npu_dtype dtype,
                                 uint16_t* out, uint16_t lo, uint16_t hi) {
  NPU_TID;
  out[i] = min16(max16(in[i], lo, dtype), hi, dtype);
}

enum Fp8Unary { kAbs, kNeg, kClip };

__global__ void fp8_unary_kernel(int64_t n, const uint8_t* in, uint8_t* out,
                                 Fp8Unary op, float scale, float lo, float hi) {
  NPU_TID;
  float v = fp8_decode_identity(in, i, n);
  if (op == kAbs) v = fabsf(v);
  v = mul_q(v, scale);
  if (op == kClip) v = vclamp(v, lo, hi);
  out[i] = f32_to_fp8(v, kHalfAway);
}

enum BinOp { kEq, kGt, kGe, kMax, kMin };

// The compare ops of BinOp (IEEE order) as int8 0 / 1; false for kMax / kMin, nothing stored.
__device__ inline bool store_compare(void* out, int64_t i, BinOp op, float a, float b) {
  if (op == kMax || op == kMin) return false;
  static_cast<int8_t*>(out)[i] = op == kEq ? a == b : op == kGt ? a > b : a >= b;
  return true;
}

__global__ void bcast_half_kernel(int64_t n, const uint16_t* a, int abc,
                                  const uint16_t* b, int bbc, npu_dtype dtype,
                                  void* out, BinOp op, int64_t W, int64_t C) {
  NPU_TID;
  const uint16_t xa = a[bidx_flat(i, abc, W, C).flat()], xb = b[bidx_flat(i, bbc, W, C).flat()];
  if (store_compare(out, i, op, decode_float(xa, dtype), decode_float(xb, dtype))) return;
  static_cast<uint16_t*>(out)[i] = cmp_pick16(xa, xb, op == kMax, dtype);
}

__global__ void bcast_fp8_kernel(int64_t n, const uint8_t* a, int abc, float as,
                                 const uint8_t* b, int bbc, float bs, void* out,
                                 BinOp op, int64_t W, int64_t C) {
  NPU_TID;
  const BIdx ia = bidx_flat(i, abc, W, C), ib = bidx_flat(i, bbc, W, C);
  // fp8 rows are 8 consecutive channels of the operand's own pixel.
  const float fa = mul_q(fp8_decode_identity(a + ia.pixel, ia.c, ia.cn), as);
  const float fb = mul_q(fp8_decode_identity(b + ib.pixel, ib.c, ib.cn), bs);
  if (store_compare(out, i, op, fa, fb)) return;
  store_float(out, NPU_FP8, i, op == kMax ? vmax(fa, fb) : vmin(fa, fb), kHalfAway);
}

// Comparable key: integer value, or decoded BF16 / F16 / FP8 (no row decode).
struct Key {
  bool is_float;
  int64_t iv;
  float fv;
};

__device__ inline Key load_key(const void* p, npu_dtype t, int64_t i) {
  if (t == NPU_FP8) return {true, 0, fp8_to_f32(static_cast<const uint8_t*>(p)[i])};
  if (is_half_float(t)) return {true, 0, load_float(p, t, i)};
  return {false, load_int(p, t, i), 0.0f};
}

__device__ inline bool is_nan(const Key& k) { return k.is_float && k.fv != k.fv; }

// Strictly better (greater for max, less for min); NaN is never better.
__device__ inline bool better(const Key& x, const Key& m, bool is_max) {
  if (x.is_float) return is_max ? x.fv > m.fv : x.fv < m.fv;
  return is_max ? x.iv > m.iv : x.iv < m.iv;
}

// `better` in the value order of the vector max / min: -0 below +0 for floats.
__device__ inline bool value_better(const Key& x, const Key& m, bool is_max) {
  if (x.is_float) return is_max ? above(x.fv, m.fv) : above(m.fv, x.fv);
  return is_max ? x.iv > m.iv : x.iv < m.iv;
}

__device__ inline bool at_least(const Key& x, const Key& m, bool is_max) {
  if (x.is_float) return is_max ? x.fv >= m.fv : x.fv <= m.fv;
  return is_max ? x.iv >= m.iv : x.iv <= m.iv;
}

// Index as the output type: zero-extended integer, or fp32.
__device__ inline void store_index(void* out, npu_dtype t, int64_t i, uint32_t idx) {
  if (t == NPU_F32)
    static_cast<float*>(out)[i] = float(idx);
  else
    store_int(out, t, i, idx);
}

struct ScanArgs {
  npu_dtype type;
  bool is_max;
  Key init;      // start value of every lane
  uint32_t mod;  // indices wrap modulo `mod`
};

// The running best of one lane: its value, the last element that was strictly better in IEEE
// order (the lane's first element if none) and the element holding the value (-1: the start
// value).
struct Lane {
  Key val;
  int64_t idx, src;
};

// Scans the elements p[base + j * step], j = first, first + inc, ... < len. A NaN element
// replaces the value (the lane keeps its last NaN) and nothing is better afterwards; the fp8
// compare skips a NaN.
__device__ inline Lane scan_lane(const void* p, const ScanArgs& a, int64_t base, int64_t step,
                                 int64_t first, int64_t inc, int64_t len) {
  Lane r{a.init, first, -1};
  for (int64_t j = first; j < len; j += inc) {
    const Key x = load_key(p, a.type, base + j * step);
    if (better(x, r.val, a.is_max)) r.idx = j;
    if ((is_nan(x) && a.type != NPU_FP8) || value_better(x, r.val, a.is_max)) r.val = x, r.src = j;
  }
  return r;
}

// Scans the row p[base .. base + len) in 64 lanes, lane L over the elements L, L + 64, ...
// Returns the element holding the overall best (-1: the start value): the lanes are folded by
// halves with the lower one kept on a tie or two NaN (the vector reduce). *idx is the smallest
// wrapped index among the lanes equal to the best, mod - 1 for a NaN best (no lane compares
// equal to it).
__device__ inline int64_t scan_row(const void* p, const ScanArgs& a, int64_t base, int64_t len,
                                   uint32_t* idx) {
  Lane lane[64], fold[64];
  for (int l = 0; l < 64; ++l) lane[l] = fold[l] = scan_lane(p, a, base, 1, l, 64, len);
  for (int h = 32; h > 0; h /= 2)
    for (int l = 0; l < h; ++l)
      if (!is_nan(fold[l].val) &&
          (is_nan(fold[l + h].val) || value_better(fold[l + h].val, fold[l].val, a.is_max)))
        fold[l] = fold[l + h];
  *idx = a.mod - 1;
  for (int l = 0; l < 64; ++l) {
    const uint32_t cand = uint32_t(lane[l].idx % a.mod);
    if (at_least(lane[l].val, fold[0].val, a.is_max) && cand < *idx) *idx = cand;
  }
  return fold[0].src;
}

struct ArgParams {
  ScanArgs scan;
  npu_dtype out_type;
  int64_t H, W, C;
  int axis_flags;
};

__global__ void arg_reduce_kernel(int64_t n, const void* in, void* out, ArgParams p) {
  NPU_TID;
  uint32_t idx;
  if (p.axis_flags == 1) {
    scan_row(in, p.scan, i * p.C, p.C, &idx);
  } else {
    const Lane r = p.axis_flags == 2
                       ? scan_lane(in, p.scan, i / p.C * p.W * p.C + i % p.C, p.C, 0, 1, p.W)
                       : scan_lane(in, p.scan, i, p.W * p.C, 0, 1, p.H);
    idx = uint32_t(r.idx % p.scan.mod);
  }
  store_index(out, p.out_type, i, idx);
}

inline Key float_key(float v) { return {true, 0, v}; }
// The end of the range of the integer type t that a max (min) starts from.
Key int_start(npu_dtype t, bool is_max) {
  int64_t lo, hi;
  int_range(t, &lo, &hi);
  return {false, is_max ? lo : hi, 0.0f};
}

inline bool idx_out_wide(npu_dtype t) {
  return t == NPU_U8 || t == NPU_U16 || t == NPU_U32 || t == NPU_I64 || t == NPU_F32;
}
inline bool idx_out_narrow(npu_dtype t) { return t == NPU_U8 || t == NPU_U16; }

inline uint16_t half_bits(float v, npu_dtype t) {
  return uint16_t(encode_float(v, t, kHalfEven));
}

// Output elements of a reduction over axis_flags (bit 0 / 1 / 2 = C / W / H), -1 for invalid
// extents: a reduced axis needs >= 1 element, a kept one may be empty.
int64_t reduce_count(int64_t H, int64_t W, int64_t C, int axis_flags) {
  const bool rh = axis_flags & 4, rw = axis_flags & 2, rc = axis_flags & 1;
  if (H < rh || W < rw || C < rc) return -1;
  return elems(rh ? 1 : H, rw ? 1 : W, rc ? 1 : C);
}

struct RedParams {
  npu_dtype dtype;
  int64_t H, W, C;
  int axes;
  bool is_max;
  uint16_t init;  // start value (bits)
};

__global__ void reduce_half_kernel(int64_t n, const uint16_t* in, uint16_t* out, RedParams p) {
  NPU_TID;
  const int64_t nc = p.axes & 1 ? 1 : p.C, nw = p.axes & 2 ? 1 : p.W;
  const int64_t oc = i % nc, ow = (i / nc) % nw, oh = i / (nc * nw);
  const int64_t hn = p.axes & 4 ? p.H : 1, wn = p.axes & 2 ? p.W : 1, cn = p.axes & 1 ? p.C : 1;
  if (p.axes == 1) {  // 64 lanes over the channels, then the vector reduce
    uint16_t lane[64];
    for (int l = 0; l < 64; ++l) lane[l] = p.init;
    for (int64_t c = 0; c < p.C; ++c) {
      const uint16_t x = in[i * p.C + c];
      lane[c % 64] = pick16(lane[c % 64], x, p.is_max, p.dtype);
    }
    out[i] = reduce16(lane, 64, p.is_max, p.dtype);
    return;
  }
  uint16_t r = p.init;
  for (int64_t h = 0; h < hn; ++h)
    for (int64_t w = 0; w < wn; ++w)
      for (int64_t c = 0; c < cn; ++c) {
        const int64_t hh = p.axes & 4 ? h : oh, ww = p.axes & 2 ? w : ow, cc = p.axes & 1 ? c : oc;
        const uint16_t x = in[(hh * p.W + ww) * p.C + cc];
        r = pick16(r, x, p.is_max, p.dtype);
      }
  out[i] = r;
}

__global__ void maxpool_half_kernel(int64_t n, const uint16_t* in, npu_dtype dtype, uint16_t* out,
                                    Pool p) {
  NPU_TID;
  const int64_t base = window_of(p, i);
  uint16_t m = in[base];
  for (int64_t y = 0; y < p.kh; ++y)
    for (int64_t x = 0; x < p.kw; ++x) m = max16(m, in[tap_at(p, base, y, x)], dtype);
  out[i] = m;
}

// 8-channel fp8 rows of a pixel.
__host__ __device__ inline int64_t fp8_rows(int64_t C) { return C / 8 + (C % 8 != 0); }

// fma(v, c2, c0), the activation, fp8 half to even.
__device__ inline uint8_t fp8_requant(float v, float c2, float c0, int act, float lo, float hi) {
  return f32_to_fp8(activate_f32(fma_q(v, c2, c0), act, lo, hi), kHalfEven);
}

struct Fp8PoolParams {
  Pool pool;
  const float *c0, *c2;  // `channels` coefficients (1 or C), or null: the scalars s0 / s2
  float s0, s2;
  int64_t channels;
  int act;
  float lo, hi;
};

// One thread per output pixel and 8-channel row.
__global__ void maxpool_fp8_kernel(int64_t n, const uint8_t* in, uint8_t* out,
                                   Fp8PoolParams q) {
  NPU_TID;
  const Pool& p = q.pool;
  const int64_t rows = fp8_rows(p.C), c0 = i % rows * 8, o0 = i / rows * p.C + c0;
  const int cn = int(p.C - c0 < 8 ? p.C - c0 : 8);
  uint8_t m[8];
  for (int k = 0; k < cn; ++k) {
    const int64_t base = window_of(p, o0 + k);
    m[k] = in[base];
    for (int64_t y = 0; y < p.kh; ++y)
      for (int64_t x = 0; x < p.kw; ++x)
        m[k] = uint8_t(max16(m[k], in[tap_at(p, base, y, x)], NPU_FP8));
  }
  for (int k = 0; k < cn; ++k) {
    const int64_t ch = q.channels == 1 ? 0 : c0 + k;
    const float s2 = q.c2 ? q.c2[ch] : q.s2, s0 = q.c0 ? q.c0[ch] : q.s0;
    out[o0 + k] = fp8_requant(fp8_decode_identity(m, k, cn), s2, s0, q.act, q.lo, q.hi);
  }
}

// One thread per output 8-value block; each pixel and channel block holds 8 bfp16 blocks, which
// form one decode group.
__global__ void maxpool_bfp16_kernel(int64_t n, const uint8_t* in, uint8_t* out, bool u8,
                                     int64_t Wi, int64_t cb, float qm, float zp) {
  NPU_TID;
  const int64_t Wo = Wi / 2, j = i % 8, wo = (i / 8) % Wo, c = (i / (8 * Wo)) % cb,
                ho = i / (8 * Wo * cb);
  const int64_t nblk = 2 * (n / Wo) * Wi;
  float v[8];
  for (int k = 0; k < 8; ++k) {
    uint16_t t[4];
    for (int q = 0; q < 4; ++q) {
      const int64_t b = (((2 * ho + q / 2) * cb + c) * Wi + 2 * wo + q % 2) * 8 + j;
      t[q] = decode_bfp16_bf16(in, b, nblk, k);
    }
    v[k] = bf16_to_f32(max16(max16(t[0], t[1], NPU_BF16), max16(t[2], t[3], NPU_BF16), NPU_BF16));
  }
  if (!u8) {
    encode_bfp16(v, kHalfEven, out + 9 * i);
    return;
  }
  for (int k = 0; k < 8; ++k)
    out[8 * i + k] = uint8_t(quant(v[k], qm, zp, NPU_U8));
}

// `work` holds rows x Wp elements, the tail padded with the start value; each
// pick is overwritten there. `raw` is the integer type the element bits move as.
__global__ void topk_pad_kernel(int64_t n, const void* in, npu_dtype raw, void* work,
                                int64_t W, int64_t Wp, uint64_t init_bits) {
  NPU_TID;
  const int64_t row = i / Wp, col = i % Wp;
  store_int(work, raw, i, col < W ? load_int(in, raw, row * W + col) : int64_t(init_bits));
}

struct TopkParams {
  ScanArgs scan;
  npu_dtype raw, out_indices_type;
  int64_t Wp, K;
  uint64_t init_bits;
};

__global__ void topk_kernel(int64_t n, void* work, void* out_val, void* out_idx, TopkParams p) {
  NPU_TID;
  const int64_t base = i * p.Wp;
  for (int64_t k = 0; k < p.K; ++k) {
    uint32_t res;
    const int64_t best = scan_row(work, p.scan, base, p.Wp, &res), o = i * p.K + k;
    store_int(out_val, p.raw, o, best >= 0 ? load_int(work, p.raw, base + best) : p.init_bits);
    store_int(out_idx, p.out_indices_type, o, res);
    if (int64_t(res) < p.Wp) store_int(work, p.raw, base + res, int64_t(p.init_bits));
  }
}

int topk(void* stream, const void* in, npu_dtype dtype, void* out_val, void* out_idx,
         npu_dtype out_indices_type, int64_t rows, int64_t W, int64_t K, int largest) {
  if (any_null(in, out_val, out_idx) || W <= 0 || K < 0 || K > W || (largest != 0 && largest != 1))
    return -1;
  const bool half = is_half_float(dtype);
  const Key init = half ? float_key(largest ? -INFINITY : INFINITY) : int_start(dtype, largest);
  TopkParams p{{dtype, largest == 1, init, out_indices_type == NPU_U8 ? 256u : 65536u},
               half ? NPU_U16 : dtype,
               out_indices_type,
               elems(W / 64 + (W % 64 != 0), 64),
               K,
               half ? half_bits(init.fv, dtype) : uint64_t(init.iv)};
  const int64_t cells = elems(rows, p.Wp), bytes = elems(cells, is_i8(dtype) ? 1 : 2);
  if (bytes < 0) return -1;
  if (rows == 0 || K == 0) return 0;
  return with_scratch<uint8_t>(stream, bytes, [&](uint8_t* work) {
    const int rc = launch(stream, cells, topk_pad_kernel, in, p.raw, work, W, p.Wp, p.init_bits);
    return rc ? rc : launch(stream, rows, topk_kernel, work, out_val, out_idx, p);
  });
}

// The arg max / min along one axis (axis_flags 4 / 2 / 1 = H / W / C). The indices wrap modulo
// 2^16, or 2^8 for a U8 output with wrap_u8.
int arg_entry(void* stream, const void* in, npu_dtype t, void* out, npu_dtype out_type, int64_t H,
              int64_t W, int64_t C, int axis_flags, bool is_max, bool wrap_u8) {
  if (any_null(in, out) || (axis_flags != 1 && axis_flags != 2 && axis_flags != 4)) return -1;
  const Key init = t == NPU_FP8       ? float_key(-max_finite(t))
                   : is_half_float(t) ? float_key(is_max ? min_normal(t) : max_finite(t))
                                      : int_start(t, is_max);
  ArgParams p{{t, is_max, init, wrap_u8 && out_type == NPU_U8 ? 256u : 65536u},
              out_type,
              H,
              W,
              C,
              axis_flags};
  return launch(stream, reduce_count(H, W, C, axis_flags), arg_reduce_kernel, in, out, p);
}

// The full shape (per dimension the larger, or 0 against 1: an empty output) and both
// operands' broadcast bits; false unless the shapes broadcast with one operand of the full
// shape.
bool bcast_args(const int64_t* sa, const int64_t* sb, int64_t* f, int* abc, int* bbc) {
  if (any_null(sa, sb)) return false;
  for (int d = 0; d < 3; ++d) {
    if (sa[d] < 0 || sb[d] < 0 || (sa[d] != sb[d] && sa[d] != 1 && sb[d] != 1)) return false;
    f[d] = sa[d] == 1 ? sb[d] : sa[d];
  }
  *abc = bcast_bits(f, sa);
  *bbc = bcast_bits(f, sb);
  return (sa[0] == f[0] && sa[1] == f[1] && sa[2] == f[2]) ||
         (sb[0] == f[0] && sb[1] == f[1] && sb[2] == f[2]);
}

// make_pool with the largest window / stride the kernel takes.
bool pool_params(int64_t Hi, int64_t Wi, int64_t C, int kh, int kw, int sh, int sw, int kmax,
                 Pool* p) {
  return kh <= kmax && kw <= kmax && sh <= kmax && sw <= kmax &&
         make_pool(Hi, Wi, C, kh, kw, sh, sw, p);
}

int bcast_half(void* stream, const void* a, npu_dtype dtype, const void* b, void* out,
               const int64_t* sa, const int64_t* sb, BinOp op) {
  int64_t f[3];
  int abc, bbc;
  if (!is_half_float(dtype) || any_null(a, b, out) || !bcast_args(sa, sb, f, &abc, &bbc))
    return -1;
  return launch(stream, elems(f[0], f[1], f[2]), bcast_half_kernel, a, abc, b, bbc, dtype, out, op,
                f[1], f[2]);
}

int bcast_fp8(void* stream, const void* a, const void* b, void* out, const int64_t* sa,
              const int64_t* sb, float as, float bs, BinOp op) {
  int64_t f[3];
  int abc, bbc;
  if (any_null(a, b, out) || !bcast_args(sa, sb, f, &abc, &bbc)) return -1;
  return launch(stream, elems(f[0], f[1], f[2]), bcast_fp8_kernel, a, abc, as, b, bbc, bs, out, op,
                f[1], f[2]);
}

int reduce_half(void* stream, const void* in, npu_dtype dtype, void* out, int64_t H, int64_t W,
                int64_t C, int axes, bool is_max, float init) {
  if (!is_half_float(dtype) || any_null(in, out) || axes < 1 || axes > 7) return -1;
  RedParams p{dtype, H, W, C, axes, is_max, half_bits(init, dtype)};
  return launch(stream, reduce_count(H, W, C, axes), reduce_half_kernel, in, out, p);
}

int fp8_maxpool(void* stream, const void* in, void* out, const Fp8PoolParams& q) {
  return launch(stream, elems(q.pool.Ho, q.pool.Wo, fp8_rows(q.pool.C)), maxpool_fp8_kernel, in,
                out, q);
}

}  // namespace

extern "C" {

int npu_elementwise_abs_bf16(void* stream, const void* in, npu_dtype dtype, void* out,
                             int64_t n) {
  if (!is_half_float(dtype) || !buffers_ok(in, out, n)) return -1;
  return launch(stream, n, abs_half_kernel, in, out);
}

int npu_elementwise_neg_bf16(void* stream, const void* in, npu_dtype dtype, void* out,
                             int64_t n) {
  if (!is_half_float(dtype) || !buffers_ok(in, out, n)) return -1;
  return launch(stream, n, neg_half_kernel, in, dtype, out);
}

int npu_elementwise_clip_bf16(void* stream, const void* in, npu_dtype dtype, void* out,
                              int64_t n, float f_min, float f_max) {
  if (!is_half_float(dtype) || !buffers_ok(in, out, n) || !(f_min <= f_max)) return -1;
  return launch(stream, n, clip_half_kernel, in, dtype, out, half_bits(f_min, dtype),
                half_bits(f_max, dtype));
}

int npu_elementwise_abs_fp8(void* stream, const void* in, void* out, int64_t n,
                            float ifm_coeff) {
  if (!buffers_ok(in, out, n)) return -1;
  return launch(stream, n, fp8_unary_kernel, in, out, kAbs, ifm_coeff, 0.0f, 0.0f);
}

int npu_elementwise_neg_fp8(void* stream, const void* in, void* out, int64_t n,
                            float ifm_coeff) {
  if (!buffers_ok(in, out, n)) return -1;
  return launch(stream, n, fp8_unary_kernel, in, out, kNeg, ifm_coeff, 0.0f, 0.0f);
}

int npu_elementwise_clip_fp8(void* stream, const void* in, void* out, int64_t n,
                             float input_coeff, float output_min, float output_max) {
  if (!buffers_ok(in, out, n) || !(output_min <= output_max)) return -1;
  return launch(stream, n, fp8_unary_kernel, in, out, kClip, input_coeff, output_min, output_max);
}

int npu_elementwise_broadcasting3d_equal_bf16(void* stream, const void* a, npu_dtype dtype,
                                              const void* b, void* out, const int64_t* shape_a,
                                              const int64_t* shape_b) {
  return bcast_half(stream, a, dtype, b, out, shape_a, shape_b, kEq);
}
int npu_elementwise_broadcasting3d_greater_bf16(void* stream, const void* a, npu_dtype dtype,
                                              const void* b, void* out, const int64_t* shape_a,
                                              const int64_t* shape_b) {
  return bcast_half(stream, a, dtype, b, out, shape_a, shape_b, kGt);
}
int npu_elementwise_broadcasting3d_greater_or_equal_bf16(void* stream, const void* a,
                                                         npu_dtype dtype, const void* b,
                                                         void* out, const int64_t* shape_a,
                                                         const int64_t* shape_b) {
  return bcast_half(stream, a, dtype, b, out, shape_a, shape_b, kGe);
}
int npu_elementwise_broadcasting3d_max_bf16(void* stream, const void* a, npu_dtype dtype,
                                              const void* b, void* out, const int64_t* shape_a,
                                              const int64_t* shape_b) {
  return bcast_half(stream, a, dtype, b, out, shape_a, shape_b, kMax);
}
int npu_elementwise_broadcasting3d_min_bf16(void* stream, const void* a, npu_dtype dtype,
                                              const void* b, void* out, const int64_t* shape_a,
                                              const int64_t* shape_b) {
  return bcast_half(stream, a, dtype, b, out, shape_a, shape_b, kMin);
}
int npu_elementwise_broadcasting3d_equal_fp8(void* stream, const void* a, const void* b,
                                             void* out, const int64_t* shape_a,
                                             const int64_t* shape_b, float ifm1_coeff,
                                             float ifm2_coeff) {
  return bcast_fp8(stream, a, b, out, shape_a, shape_b, ifm1_coeff, ifm2_coeff, kEq);
}
int npu_elementwise_broadcasting3d_greater_fp8(void* stream, const void* a, const void* b,
                                             void* out, const int64_t* shape_a,
                                             const int64_t* shape_b, float ifm1_coeff,
                                             float ifm2_coeff) {
  return bcast_fp8(stream, a, b, out, shape_a, shape_b, ifm1_coeff, ifm2_coeff, kGt);
}
int npu_elementwise_broadcasting3d_greater_or_equal_fp8(void* stream, const void* a, const void* b,
                                             void* out, const int64_t* shape_a,
                                             const int64_t* shape_b, float ifm1_coeff,
                                             float ifm2_coeff) {
  return bcast_fp8(stream, a, b, out, shape_a, shape_b, ifm1_coeff, ifm2_coeff, kGe);
}
int npu_elementwise_broadcasting3d_max_fp8(void* stream, const void* a, const void* b,
                                             void* out, const int64_t* shape_a,
                                             const int64_t* shape_b, float ifm1_coeff,
                                             float ifm2_coeff) {
  return bcast_fp8(stream, a, b, out, shape_a, shape_b, ifm1_coeff, ifm2_coeff, kMax);
}
int npu_elementwise_broadcasting3d_min_fp8(void* stream, const void* a, const void* b,
                                             void* out, const int64_t* shape_a,
                                             const int64_t* shape_b, float ifm1_coeff,
                                             float ifm2_coeff) {
  return bcast_fp8(stream, a, b, out, shape_a, shape_b, ifm1_coeff, ifm2_coeff, kMin);
}

int npu_arg_max_c64_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                       npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_i8(in_type) || !idx_out_wide(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, true, false);
}

int npu_arg_max_c64_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                        npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_i16(in_type) || !idx_out_narrow(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, true, true);
}

int npu_arg_max_c64_a16_int64(void* stream, const void* in, npu_dtype in_type, void* out,
                              int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_i16(in_type)) return -1;
  return arg_entry(stream, in, in_type, out, NPU_I64, H, W, C, axis_flags, true, false);
}

int npu_arg_max_c64_a32(void* stream, const void* in, npu_dtype in_type, void* out,
                        npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_32(in_type) || !idx_out_wide(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, true, false);
}

int npu_arg_max_c64_bf16(void* stream, const void* in, npu_dtype in_type, void* out,
                         npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_half_float(in_type) || !idx_out_narrow(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, true, true);
}

int npu_arg_max_c64_fp8(void* stream, const void* in, void* out, npu_dtype out_type,
                        int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!idx_out_wide(out_type)) return -1;
  return arg_entry(stream, in, NPU_FP8, out, out_type, H, W, C, axis_flags, true, false);
}

int npu_arg_min_c64_a8(void* stream, const void* in, npu_dtype in_type, void* out,
                       npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_i8(in_type) || !idx_out_narrow(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, false, true);
}

int npu_arg_min_c64_a16(void* stream, const void* in, npu_dtype in_type, void* out,
                        npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_i16(in_type) || !idx_out_narrow(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, false, true);
}

int npu_arg_min_c64_bf16(void* stream, const void* in, npu_dtype in_type, void* out,
                         npu_dtype out_type, int64_t H, int64_t W, int64_t C, int axis_flags) {
  if (!is_half_float(in_type) || !idx_out_narrow(out_type)) return -1;
  return arg_entry(stream, in, in_type, out, out_type, H, W, C, axis_flags, false, true);
}

int npu_reduce_max_c64_bf16(void* stream, const void* in, npu_dtype dtype, void* out,
                            int64_t H, int64_t W, int64_t C, int axis_flags) {
  return reduce_half(stream, in, dtype, out, H, W, C, axis_flags, true, -max_finite(dtype));
}

int npu_reduce_min_c64_bf16(void* stream, const void* in, npu_dtype dtype, void* out,
                            int64_t H, int64_t W, int64_t C, int axis_flags) {
  return reduce_half(stream, in, dtype, out, H, W, C, axis_flags, false, max_finite(dtype));
}

int npu_maxpool_bf16(void* stream, const void* in, npu_dtype dtype, void* out, int64_t Hi,
                     int64_t Wi, int64_t C, int kh, int kw, int sh, int sw) {
  Pool p;
  if (!is_half_float(dtype) || any_null(in, out) || !pool_params(Hi, Wi, C, kh, kw, sh, sw, 15, &p))
    return -1;
  return launch(stream, elems(p.Ho, p.Wo, C), maxpool_half_kernel, in, dtype, out, p);
}

int npu_maxpool_bf16_c32(void* stream, const void* in, void* out, int64_t Hi, int64_t Wi,
                         int64_t C, int kh, int kw, int sh, int sw) {
  return npu_maxpool_bf16(stream, in, NPU_BF16, out, Hi, Wi, C, kh, kw, sh, sw);
}

int npu_maxpool_fp8(void* stream, const void* in, void* out, int64_t Hi, int64_t Wi,
                    int64_t C, int kh, int kw, int sh, int sw, const void* c0, const void* c2,
                    int64_t channels, int activation, float act_lo, float act_hi) {
  Fp8PoolParams q{};
  if (any_null(in, out, c0, c2) || !pool_params(Hi, Wi, C, kh, kw, sh, sw, 32, &q.pool) ||
      channels < 1 || (channels != 1 && channels != C) ||
      (activation != kQdqActNone && activation != kQdqActClip))
    return -1;
  q.c0 = static_cast<const float*>(c0), q.c2 = static_cast<const float*>(c2);
  q.channels = channels, q.act = activation, q.lo = act_lo, q.hi = act_hi;
  return fp8_maxpool(stream, in, out, q);
}

int npu_maxpool_bfp16(void* stream, const void* in, void* out, npu_dtype out_type, int64_t Hi,
                      int64_t Wi, int64_t C, float quant_multiplier, float zero_point) {
  if ((out_type != NPU_BFP16 && out_type != NPU_U8) || any_null(in, out) || Hi < 0 || Wi < 0 ||
      Hi % 2 || Wi % 2 || C % 64)
    return -1;
  return launch(stream, elems(Hi / 2, C / 64, Wi / 2, 8), maxpool_bfp16_kernel, in, out,
                out_type == NPU_U8, Wi, C / 64, quant_multiplier, zero_point);
}

// The global max pooling is the max over H and W, from the smallest positive normal.
int npu_globalmaxpool_bf16(void* stream, const void* in, npu_dtype dtype, void* out,
                           int64_t H, int64_t W, int64_t C) {
  return reduce_half(stream, in, dtype, out, H, W, C, 6, true, min_normal(dtype));
}

int npu_globalmaxpool_fp8(void* stream, const void* in, void* out, int64_t H, int64_t W,
                          int64_t C, float c0, float c1) {
  Fp8PoolParams q{};  // one H x W window; c0 / c2 stay null
  if (any_null(in, out) || !make_pool(H, W, C, H, W, 1, 1, &q.pool)) return -1;
  q.s0 = c0, q.s2 = c1, q.act = kQdqActNone;
  return fp8_maxpool(stream, in, out, q);
}

int npu_topk2d_bf16(void* stream, const void* in, npu_dtype in_type, void* out_values,
                    void* out_indices, npu_dtype out_indices_type, int64_t rows, int64_t W,
                    int64_t K, int largest) {
  if (!is_half_float(in_type) || !idx_out_narrow(out_indices_type)) return -1;
  return topk(stream, in, in_type, out_values, out_indices, out_indices_type, rows, W, K, largest);
}

int npu_topk2d_a8(void* stream, const void* in, npu_dtype in_type, void* out_values,
                  void* out_indices, npu_dtype out_indices_type, int64_t rows, int64_t W, int64_t K,
                  int largest) {
  if (!is_i8(in_type) || !idx_out_narrow(out_indices_type)) return -1;
  return topk(stream, in, in_type, out_values, out_indices, out_indices_type, rows, W, K, largest);
}

int npu_topk2d_a16(void* stream, const void* in, npu_dtype dtype, void* out_values,
                   void* out_indices, int64_t rows, int64_t W, int64_t K, int largest) {
  if (!is_i16(dtype)) return -1;
  return topk(stream, in, dtype, out_values, out_indices, NPU_U16, rows, W, K, largest);
}

}  // extern "C"

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Kernels and entry points for rope.h. One thread per output element, or per
 * block of 8 for bfp16.
 */
#include <hip/hip_runtime.h>

#include "common/npu_emu.h"
#include "common/block_fp.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/mmac.h"
#include "common/quant.h"
#include "interpolation/rope.h"

using namespace npu_emu;

namespace {

// One rotated output from its pair (xn, xr) and (c, s). `second` selects
// out_r = xn*s + xr*c over out_n = xn*c - xr*s.
__device__ inline float rotate(float xn, float xr, float c, float s, bool second, bool fused) {
  if (fused)
    return second ? fma_q(xr, c, mul_q(xn, s)) : msc_q(xr, s, mul_q(xn, c));
  return second ? add_q(mul_q(xn, s), mul_q(xr, c)) : sub_q(mul_q(xn, c), mul_q(xr, s));
}

// Rotation of rows of K elements: the prefix rot (half = rot / 2) with the [seq][half] tables
// cs / sn of type wt.
struct RopeArgs {
  int64_t seq, K, rot, half;
  const void* cs;
  const void* sn;
  npu_dtype wt;
  bool interleave, fused;
};

// Element k < rot of the rotated row at sequence position m; in(j) is element j of the row.
template <typename In>
__device__ inline float rope_elem(const RopeArgs& g, int64_t m, int64_t k, In in) {
  bool second;
  int64_t p, jn, jr;  // pair (also the table column), its two elements
  if (g.interleave) {
    second = k & 1;
    p = k / 2;
    jn = 2 * p;
    jr = jn + 1;
  } else {
    second = k >= g.half;
    p = jn = second ? k - g.half : k;
    jr = jn + g.half;
  }
  const float c = load_float(g.cs, g.wt, m * g.half + p);
  const float s = load_float(g.sn, g.wt, m * g.half + p);
  return rotate(in(jn), in(jr), c, s, second, g.fused);
}

__global__ void rope_16_kernel(int64_t n, const uint16_t* x, npu_dtype t, uint16_t* out,
                               RopeArgs g) {
  NPU_TID;
  const int64_t k = i % g.K, row = i - k, m = (i / g.K) % g.seq;
  if (k >= g.rot) {
    out[i] = x[i];  // tail: copied
    return;
  }
  const float y = rope_elem(g, m, k, [&](int64_t j) { return load_float(x, t, row + j); });
  store_float(out, t, i, y, kHalfEven);
}

__global__ void rope_fp8_kernel(int64_t n, const uint8_t* x, npu_dtype t, uint8_t* out, RopeArgs g,
                                float ifm_scale, float recip) {
  NPU_TID;
  const int64_t k = i % g.K, m = (i / g.K) % g.seq;
  const uint8_t* row = x + (i - k);
  auto in = [&](int64_t j) { return fp8_in(row, j, g.K, ifm_scale, t, kHalfEven); };
  const float y = k < g.rot ? round_float(rope_elem(g, m, k, in), t, kHalfEven) : in(k);
  // The product is exact.
  // no +-448 clamp: overflow is NaN
  out[i] = fp8_out(y, recip, kHalfEven, 0);
}

// One output block of 8 elements per thread: the bf16-rounded rotation of
// each element, then the bfp16 encode of the block. The input decode aligns
// each 64-group of a row's blocks to its largest exponent.
__global__ void rope_bfp16_kernel(int64_t n, const uint8_t* x, uint8_t* out, RopeArgs g) {
  NPU_TID;
  const int64_t bpr = g.K / 8;  // blocks per row
  const int64_t r = i / bpr, k0 = (i % bpr) * 8, m = r % g.seq;
  const uint8_t* row = x + r * bpr * 9;
  // the decoded values are stored as bf16 (exact; it shortens a NaN's payload)
  auto in = [&](int64_t k) { return bf16_to_f32(decode_bfp16_bf16(row, k / 8, bpr, int(k % 8))); };
  float v[8];
  for (int e = 0; e < 8; ++e) v[e] = round_float(rope_elem(g, m, k0 + e, in), NPU_BF16, kHalfEven);
  encode_bfp16(v, kHalfEven, out + i * 9);
}

// Fused rotate_half arguments; false for a null table, a head_dim that is not a positive
// multiple of `mod` or an unsupported rotary_emb_dim.
bool make_rope(const void* cos, const void* sin, npu_dtype wt, int64_t seq, int64_t K, int mod,
               int rotary_emb_dim, RopeArgs* g) {
  const int64_t rot = rotary_emb_dim ? rotary_emb_dim : K;
  *g = {seq, K, rot, rot / 2, cos, sin, wt, false, true};
  if (any_null(cos, sin) || K <= 0 || K % mod) return false;
  return rot == K || (rot > 0 && rot < K && rot % 32 == 0 && K % 128 == 0);
}

}  // namespace

extern "C" {

int npu_rope_bf16_stream(void* stream, const void* x, npu_dtype x_type, const void* cos,
                         const void* sin, void* out, int64_t rows, int64_t seq_len,
                         int64_t head_dim, int rotary_emb_dim) {
  RopeArgs g;
  if (!is_half_float(x_type) || any_null(x, out) ||
      !make_rope(cos, sin, NPU_F32, seq_len, head_dim, 4, rotary_emb_dim, &g))
    return -1;
  return launch(stream, elems(rows, seq_len, head_dim), rope_16_kernel, x, x_type, out, g);
}

int npu_rope_fp8_stream(void* stream, const void* x, const void* cos, const void* sin,
                        void* out, int64_t rows, int64_t seq_len, int64_t head_dim,
                        npu_dtype compute_type, int rotary_emb_dim, float ifm_scale,
                        float ofm_scale) {
  RopeArgs g;
  if (!is_half_float(compute_type) || any_null(x, out) ||
      !make_rope(cos, sin, NPU_F32, seq_len, head_dim, 64, rotary_emb_dim, &g))
    return -1;
  return launch(stream, elems(rows, seq_len, head_dim), rope_fp8_kernel, x, compute_type, out, g,
                ifm_scale, scalar_cast(div_q(1.0f, ofm_scale), compute_type, kHalfEven));
}

int npu_rope_bfp16_stream(void* stream, const void* x, const void* cos, const void* sin,
                          npu_dtype wts_type, void* out, int64_t rows, int64_t seq_len,
                          int64_t head_dim, int interleave, int rotary_emb_dim) {
  RopeArgs g;
  if ((wts_type != NPU_BF16 && wts_type != NPU_F32) || any_null(x, out) ||
      (interleave != 0 && interleave != 1) || rotary_emb_dim != 0 ||
      !make_rope(cos, sin, wts_type, seq_len, head_dim, 128, 0, &g))
    return -1;
  g.interleave = interleave == 1;
  // Fused only for rotate_half with head_dim > 128.
  g.fused = !g.interleave && head_dim > 128;
  return launch(stream, elems(rows, seq_len, head_dim / 8), rope_bfp16_kernel, x, out, g);
}

}  // extern "C"

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Flash attention kernels and entry points. Per KV block: scores (with masks), softmax (row
 * max, P, row sum, l) and PV with the O update; a last kernel rescales and converts O. Rows
 * whose Q block does not visit the KV block keep their state.
 */
#include <hip/hip_runtime.h>

#include <initializer_list>

#include "common/npu_emu.h"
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
#include "common/bits.h"
#include "attention/attention.h"

using namespace npu_emu;

namespace {

enum Kind { kBf16 = 0, kQ16 = 1, kU8 = 2, kMx = 3 };

constexpr int kBand = 2;  // enable_sliding_window

constexpr float kMaxBias = -895.00099f;  // folded into max * log2e

// The integer MACs flush subnormal coefficients and results to a signed zero, as fma_q does.

struct Sizes {
  int64_t heads, q_len, kv_len, head_dim, v_head_dim, mask_heads;
};

// One call, as the kernels read it.
struct Fa {
  npu_flash_attention_cfg c;
  Sizes z;
  float ofm_c0;  // the output type's value of the bits in c.ofm_c0
  int kind;
  bool guard;         // KV blocks may be fully masked: a maximum of -inf counts as 0
  bool guard_l;       // whole rows may be masked: they give 0
  bool fused_causal;  // the mask is applied as the scores leave the matrix unit
  bool offset_mask;   // hidden key columns get -inf as the offset of the integer score sums
  bool fp32_l;        // l keeps fp32 across the KV blocks
  npu_dtype t;        // the type of integer tensors
  const void* q;
  const void* k;
  const void* v;
  const uint16_t* mask;
  void* out;
  float* s;         // [H][M][bc] scores, then P (values / codes / mx mantissas)
  uint8_t* pe;      // [H][M][bc / 8] mx exponents of P
  float* m;         // [H][M]
  float* l;         // [H][M]
  float* emd;       // [H][M]
  float* o;         // [H][M][dv]
  const uint32_t* inv_exc;
  bool state;       // a state entry: rows may be fully masked, see visits()
};

// Rounding of the alt_round-dependent conversions: ties away, or to even with alt_round.
__device__ inline Rnd rnd(const Fa& f) { return f.c.alt_round ? kHalfEven : kHalfAway; }

// Rounding of the masked scores: the integer QK MatMuls leave the mode at half to even.
__device__ inline Rnd mode_s(const Fa& f) {
  return f.kind == kU8 || f.c.enable_qdq == 2 ? kHalfEven : rnd(f);
}

__device__ inline int64_t nblocks(const Fa& f) { return f.z.kv_len / f.c.block_column_dim; }

__host__ __device__ inline bool is_causal(const npu_flash_attention_cfg& c) {
  return c.mask_type == 1 || c.mask_type == 8;
}

// Q position of a row (causal, grouped, band).
__device__ inline int64_t q_pos(const Fa& f, int64_t row) {
  const int64_t sh = f.c.q_shards, br = f.c.block_row_dim;
  if (sh == 0) return f.c.q_mask_offset;
  const int wrap = f.c.q_mask_wrap > 0 ? f.c.q_mask_wrap : 1;
  const int64_t n = (f.c.q_shard + sh * (row / br % wrap)) * br + row % br;
  return f.c.q_mask_offset + (f.c.mask_type == 8 ? n / f.c.q_group : n);
}

// [default] floor division: a negative position must not round toward zero into block 0.
__device__ inline int64_t floor_div(int64_t a, int64_t b) { return a / b - (a % b < 0 ? 1 : 0); }

__device__ inline bool visits(const Fa& f, int64_t sc, int64_t blk) {
  const bool band = f.c.enable_sliding_window == kBand;
  if (!is_causal(f.c) && !band) return true;
  const int64_t br = f.c.block_row_dim, bc = f.c.block_column_dim;
  const int64_t first = q_pos(f, sc * br), last = q_pos(f, sc * br + br - 1);
  if (band) return blk * bc <= last + f.c.mask_band_hi && (blk + 1) * bc > first - f.c.mask_band_lo;
  const int64_t end = floor_div(f.state || f.c.mask_type == 8 ? last : first, bc) + 1;
  const int64_t lo = first - f.c.sliding_window_size + 1;
  const bool windowed = f.c.enable_sliding_window && f.c.sliding_window_size > 0;
  return blk >= (windowed && lo >= bc ? lo / bc : 0) && blk < end;
}

__device__ inline int valid_keys(const Fa& f, int64_t blk) {
  const int v = f.c.k_seq_tail_value;
  return (blk == nblocks(f) - 1 && v > 0 && v < f.c.block_column_dim) ? v : f.c.block_column_dim;
}

// Whether column col of KV block blk is hidden from the whole Q block of row through the offset
// of the score sums: the KV tail, and the causal bound where all rows share it (one position, or a
// tile of 64 keys past the last row).
__device__ inline bool offset_hidden(const Fa& f, int64_t row, int64_t blk, int64_t col) {
  if (col >= valid_keys(f, blk)) return true;
  if (!is_causal(f.c)) return false;
  const int64_t br = f.c.block_row_dim;
  const int64_t first = q_pos(f, row / br * br) - blk * f.c.block_column_dim;
  return f.c.q_shards == 0 ? col > first : (col & ~int64_t(63)) >= first + br;
}

// Score s of column col when the block has nv valid keys. -inf is added within the 32 lanes (Br
// 1, 2: 64) around the end, where a NaN or +inf score gives NaN, and stored from there on.
__device__ inline float pad_tail(const Fa& f, float s, int64_t col, int64_t nv) {
  const int64_t lanes = f.c.block_row_dim < 8 ? 64 : 32, begin = nv / lanes * lanes;
  if (col < begin) return s;
  return col < begin + lanes ? add_q(s, col < nv ? 0.0f : neg_inf()) : neg_inf();
}

// Values per row of a rank 3 mask.
__host__ __device__ inline int64_t relpos_len(int width) { return width == 64 ? 128 : 32; }

// Row sum of the uint8 QDQ MatMuls over n integer values (uint8, or P codes kept as floats).
template <typename T>
__device__ inline int64_t act_sum(const T* a, int64_t n) {
  int64_t s = 0;
  for (int64_t i = 0; i < n; ++i) s += int64_t(a[i]);
  return s;
}

// QDQ mode 2 int16x16 GEMM output for one row x column given the byte-split
// integer sums. hidden: -inf in place of the offset and the column sums.
struct Sums16 {
  int64_t ll = 0, mix = 0, hh = 0, alo = 0, ahi = 0, wlo = 0, whi = 0;
  __device__ void add(int64_t a, int64_t w) {
    a &= 0xffff;
    w &= 0xffff;
    const int64_t al = a & 0xff, ah = a >> 8, wl = w & 0xff, wh = w >> 8;
    ll += al * wl;
    mix += al * wh + ah * wl;
    hh += ah * wh;
    alo += al;
    ahi += ah;
    wlo += wl;
    whi += wh;
  }
  __device__ float result(const float* c, bool hidden = false) const {
    const float a_sum = mac_exact(ahi, 256.0f, float(alo));
    const float w_lo = mac_exact(wlo, c[3], c[0]);
    const float w_sum = mac_exact(whi, mul_q(c[3], 256.0f), w_lo);
    float acc = mac_exact(ll, c[2], hidden ? neg_inf() : w_sum);
    acc = mac_exact(mix, mul_q(c[2], 256.0f), acc);
    acc = mac_exact(hh, mul_q(c[2], 65536.0f), acc);
    return fma_q(c[1], a_sum, acc);
  }
};

// Score s plus the relative position bias of its key, rec the row's [rel_h | rel_w].
__device__ inline float add_relpos(float s, const uint16_t* rec, int64_t key, int width) {
  const int64_t kh = key / width, kw = key % width;
  if (width == 64)  // two MACs
    return add_q(bf16_to_f32(rec[kh]), add_q(s, bf16_to_f32(rec[64 + kw])));
  // one MMAC of the record with a column that picks both terms
  uint16_t pick[32] = {};
  if (kh < 16) pick[kh] = 0x3f80;
  pick[16 + kw] = 0x3f80;
  return bits_f32(mmac_bf16(f32_bits(s), rec, 1, pick, 1, 32));
}

__global__ void fa_init_kernel(int64_t n, Fa f) {
  NPU_TID;
  f.m[i] = neg_inf();
  f.l[i] = 0.0f;
}

// One score of KV block blk: thread (h, row, key).
__global__ void fa_scores_kernel(int64_t n, Fa f, int64_t blk) {
  NPU_TID;
  const int64_t bc = f.c.block_column_dim, M = f.z.q_len, N = f.z.kv_len, d = f.z.head_dim;
  const int64_t col = i % bc, hr = i / bc, row = hr % M, h = hr / M;
  const int64_t sc = row / f.c.block_row_dim;
  if (!visits(f, sc, blk)) return;
  const int64_t key = blk * bc + col;
  const float* qc = f.c.matmul_qk_c;
  const bool hidden = f.offset_mask && offset_hidden(f, row, blk, col);
  float s;
  if (f.kind == kBf16) {
    const uint16_t* q = static_cast<const uint16_t*>(f.q) + (h * M + row) * d;
    const uint16_t* k = static_cast<const uint16_t*>(f.k) + (h * N + key) * d;
    // times the bf16 scale (16-bit vector multiply)
    const float qk = acc_to_bf16(bits_f32(mmac_chain_bf16(0u, q, 1, k, 1, d)));
    s = mul16_f32(qk, bf16_to_f32(uint16_t(f.c.alpha_bf16)), NPU_BF16);
  } else if (f.kind == kQ16 && f.c.enable_qdq == 1) {
    // Q / K dequantized to bf16 (ties away), then the bf16 MMAC. No softmax scale: it is
    // folded into the dequant coefficients (the kernel's masked QK path still multiplies by
    // its bf16 scalar, which is then 1.0).
    const int64_t qo = (h * M + row) * d, ko = (h * N + key) * d;
    uint16_t x[32], z[32];
    uint32_t acc = 0;
    for (int64_t k0 = 0; k0 < d; k0 += 32) {
      const int n_valid = int(d - k0 < 32 ? d - k0 : 32);
      for (int p = 0; p < n_valid; ++p) {
        const float xq = dequant(load_int(f.q, f.t, qo + k0 + p), qc[0], qc[1]);
        const float zk = dequant(load_int(f.k, f.t, ko + k0 + p), qc[2], qc[3]);
        x[p] = f32_to_bf16(xq, kHalfAway, kFtzIn);
        z[p] = f32_to_bf16(zk, kHalfAway, kFtzIn);
      }
      acc = mmac_bf16(acc, x, 1, z, 1, n_valid);
    }
    s = acc_to_bf16(bits_f32(acc));
  } else if (f.kind == kQ16) {
    const int64_t qo = (h * M + row) * d, ko = (h * N + key) * d;
    Sums16 t;
    for (int64_t j = 0; j < d; ++j) t.add(load_int(f.q, f.t, qo + j), load_int(f.k, f.t, ko + j));
    s = round_float(t.result(qc, hidden), NPU_BF16, kHalfEven, kFtzIn);
  } else if (f.kind == kU8) {
    const uint8_t* q = static_cast<const uint8_t*>(f.q) + (h * M + row) * d;
    const uint8_t* k = static_cast<const uint8_t*>(f.k) + (h * N + key) * d;
    int64_t g = 0, w = 0;
    for (int64_t j = 0; j < d; ++j) {
      g += int64_t(q[j]) * k[j];
      w += k[j];
    }
    const float a = float(act_sum(q, d));
    float acc;
    if (f.c.block_row_dim == 1) {
      // scalar bias c0 + c1 * sum(Q) in two roundings, then + c3 * sum(K), + c2 * QK
      const float bias = add_q(qc[0], mul_q(qc[1], a));
      acc = mac_exact(g, qc[2], fma_q(float(w), qc[3], bias));
    } else {
      acc = mac_exact(g, qc[2], hidden ? neg_inf() : fma_q(float(w), qc[3], qc[0]));
      acc = fma_q(qc[1], a, acc);
    }
    s = round_float(acc, NPU_BF16, kHalfEven, kFtzIn);
  } else {
    // mx MMAC chain over d in steps of 64
    const int64_t rb = d / 8 * 9;
    const uint8_t* q = static_cast<const uint8_t*>(f.q) + (h * M + row) * rb;
    const uint8_t* k = static_cast<const uint8_t*>(f.k) + (h * N + key) * rb;
    s = acc_to_bf16(bits_f32(mmac_chain_bfp16(0u, q, 1, k, 1, d / 8)));
  }

  // masks
  const Rnd ms = mode_s(f);
  const int nv = valid_keys(f, blk);
  const int64_t qpos = q_pos(f, row);
  const bool band = f.c.enable_sliding_window == kBand;
  // the mx scores are scaled by the MAC that adds the mask
  const auto add_mask = [&](float v) {
    return f.kind == kMx ? fma_q(s, bf16_to_f32(f.c.alpha_bf16), v) : add_q(s, v);
  };
  const auto to_bf16 = [](float v, Rnd r) { return round_float(v, NPU_BF16, r, kFtzIn); };
  const int64_t mh = h % f.z.mask_heads;
  if (f.mask && f.c.mask_rank == 2)
    s = to_bf16(add_mask(bf16_to_f32(f.mask[(mh * M + row) * N + key])), kHalfAway);
  if (f.mask && f.c.mask_rank == 3) {
    const int w = f.c.relpos_grid_width;
    s = to_bf16(add_relpos(s, f.mask + (mh * M + row) * relpos_len(w), key, w), kHalfAway);
  }
  if (is_causal(f.c) && !f.mask) {
    bool ok = key <= qpos && col < nv;
    if (f.c.enable_sliding_window && f.c.sliding_window_size > 0)
      ok = ok && key >= qpos - f.c.sliding_window_size + 1;
    // selected, or added: a masked NaN stays NaN
    if (f.fused_causal)
      s = ok ? s : neg_inf();
    else
      s = to_bf16(add_q(s, ok ? 0.0f : neg_inf()), ms);
  }
  if (f.c.mask_type == 7) {
    int64_t group = floor_div(qpos, f.c.q_group_size);
    if (f.c.enable_qdq == 2) {  // one KV block; rows past it see the last group with a valid key
      const int64_t last = (nv - 1) / f.c.kv_group_size;
      group = group < last ? group : last;
    }
    // selected (mx up to Br 32, qdq 2 from 9 groups per Q block on), or the min with -inf, which
    // keeps a NaN
    const int64_t br = f.c.block_row_dim;
    const bool select =
        f.kind == kMx ? br < 64 : f.c.enable_qdq == 2 && int64_t(f.c.q_group_size) * 9 <= br;
    if (floor_div(key, f.c.kv_group_size) != group) s = select ? neg_inf() : vmin(s, neg_inf());
  }
  if (nv < bc && !f.offset_mask && !band && !(is_causal(f.c) && !f.mask) &&
      !(f.kind == kMx && f.mask && f.c.mask_rank == 1))
    s = pad_tail(f, s, col, nv);
  if (f.mask && f.c.mask_rank == 1) {
    const uint16_t mc = f.mask[mh * N + key];
    float mv = f.kind == kBf16 || f.kind == kMx
                   ? bf16_to_f32(mc)
                   : to_bf16(dequant(mc, f.c.mask_dequant_c0, f.c.mask_dequant_c1), ms);
    if (f.kind == kMx && col >= nv) mv = neg_inf();  // the KV tail of the key row
    float t = add_mask(mv);
    if (f.c.mask_type == 1) {
      // per tile of 64 keys: visible to every row, to none (stored as -inf), or added
      const int64_t k0 = key & ~int64_t(63), r0 = sc * f.c.block_row_dim;
      if (q_pos(f, r0 + f.c.block_row_dim - 1) < k0)
        t = neg_inf();
      else if (q_pos(f, r0) < k0 + 63)
        t = add_q(t, key <= qpos ? 0.0f : neg_inf());
    }
    s = to_bf16(t, ms);
  }
  if (band) {
    const bool ok = key >= qpos - f.c.mask_band_lo && key <= qpos + f.c.mask_band_hi && col < nv;
    s = vmin(s, ok ? -neg_inf() : neg_inf());
  }
  f.s[i] = s;
}

__device__ inline float round_l(const Fa& f, float l) {
  return round_float(l, NPU_BF16, f.c.block_row_dim < 8 ? kHalfEven : rnd(f), kFtzIn);
}

// Row max, P, row sum and l of KV block blk: thread (h, row).
__global__ void fa_softmax_kernel(int64_t n, Fa f, int64_t blk) {
  NPU_TID;
  const int64_t bc = f.c.block_column_dim, M = f.z.q_len;
  const int64_t row = i % M;
  if (!visits(f, row / f.c.block_row_dim, blk)) return;
  float* s = f.s + i * bc;
  const int qdq = f.c.enable_qdq, br = f.c.block_row_dim;
  const float alpha = bf16_to_f32(uint16_t(f.c.alpha_bf16));
  const float c = f.kind == kMx && !f.mask
                      ? round_float(mul_q(alpha, kLog2eBf16), NPU_BF16, kHalfEven, kFtzIn)
                      : kLog2eBf16;
  float cur = s[0];
  for (int64_t j = 1; j < bc; ++j) cur = vmax(cur, s[j]);
  const float m_pre = f.m[i];
  float m_new;
  if (br == 1) {
    m_new = cur > m_pre ? cur : m_pre;  // compare and select: a NaN is never selected
  } else {
    if (cur != cur) cur = bits_f32(0x7fffffffu);  // the vector reduce's NaN
    m_new = vmax(cur, m_pre);
  }
  float delta = sub_q(m_pre, m_new);
  if (f.guard && (m_new == neg_inf() || (f.fused_causal && delta != delta))) delta = 0.0f;
  const float emd = exp2_bf16(mul_q(delta, c));

  const float mm = f.guard && m_new < -3.0e38f ? 0.0f : m_new;
  const float ml = fma_q(c, mm, kMaxBias);
  const float neg_ml = neg_f32(ml);
  float acc[32];
  for (int64_t t0 = 0; t0 < bc; t0 += 64) {
    float p[64];
    for (int j = 0; j < 64; ++j) p[j] = hw_exp2_bf16(fma_q(s[t0 + j], c, neg_ml));
    for (int j = 0; j < 32; ++j) {
      if (br == 1 && f.kind != kMx && qdq != 2) {
        const float e = add_q(p[j], p[32 + j]);
        acc[j] = t0 == 0 ? e : add_q(e, acc[j]);
      } else {
        acc[j] = add_q(t0 == 0 ? p[j] : add_q(p[j], acc[j]), p[32 + j]);
      }
    }
    // P as the PV operand
    if (f.kind == kMx) {
      for (int b = 0; b < 8; ++b) {
        uint8_t blkb[9];
        encode_bfp16(p + 8 * b, kHalfEven, blkb);
        f.pe[(i * bc + t0) / 8 + b] = blkb[0];
        for (int u = 0; u < 8; ++u) s[t0 + 8 * b + u] = float(int8_t(blkb[1 + u]));
      }
    } else if (qdq == 2) {
      for (int j = 0; j < 64; ++j) s[t0 + j] = float(quant(p[j], f.c.p_c1, float(f.c.p_c0), f.t));
    } else {
      for (int j = 0; j < 64; ++j) s[t0 + j] = p[j];
    }
  }
  if (f.kind == kQ16 && qdq == 2 && br >= 32)
    for (int j = 0; j < 32; ++j) acc[j] = round_float(acc[j], NPU_BF16, kHalfEven, kFtzIn);
  const float rs = round_float(vaddr_f32_reduce(acc, 32), NPU_BF16, kHalfEven, kFtzIn);
  const float l = fma_q(emd, f.l[i], rs);
  f.l[i] = f.fp32_l ? l : round_l(f, l);
  f.m[i] = m_new;
  f.emd[i] = emd;
}

// Value col of the bf16 V row v (dv values) after the kernel's transpose, an identity MMAC over
// the 32 columns around it: the zero products spread a NaN over all of them and an infinity as
// NaN over the others.
__device__ inline uint16_t transposed_v(const uint16_t* v, int64_t col, int64_t dv) {
  const int64_t c0 = col & ~int64_t(31);
  uint16_t one[32] = {};
  one[col - c0] = 0x3f80;
  const int n = int(dv - c0 < 32 ? dv - c0 : 32);
  return f32_to_bf16(bits_f32(mmac_bf16(0u, v + c0, 1, one, 1, n)), kHalfEven, kFtzIn);
}

// PV of KV block blk and the O update: thread (h, row, column).
__global__ void fa_pv_kernel(int64_t n, Fa f, int64_t blk) {
  NPU_TID;
  const int64_t dv = f.z.v_head_dim, M = f.z.q_len, N = f.z.kv_len, bc = f.c.block_column_dim;
  const int64_t col = i % dv, hr = i / dv, row = hr % M, h = hr / M;
  if (!visits(f, row / f.c.block_row_dim, blk)) return;
  const float* p = f.s + hr * bc;
  const int64_t k0 = blk * bc;
  const float* c = f.c.matmul_pv_c;
  float pv;
  if (f.kind == kMx) {
    // V^T block column `col`: as given, or V decoded and re-encoded along the keys
    const uint8_t* v = static_cast<const uint8_t*>(f.v);
    uint32_t acc = 0;
    Bfp16Fields x[8], z[8];
    for (int64_t j0 = 0; j0 < bc / 8; j0 += 8) {
      for (int b = 0; b < 8; ++b) {
        const int64_t j = j0 + b;  // block of 8 keys within the KV block
        x[b].e = f.pe[(hr * bc) / 8 + j];
        for (int u = 0; u < 8; ++u) x[b].m[u] = int(p[8 * j + u]);
        if (f.c.mat_v_transpose) {
          bfp16_fields(v + (h * dv + col) * (N / 8 * 9) + (k0 / 8 + j) * 9, &z[b]);
        } else {
          float vals[8];
          for (int u = 0; u < 8; ++u)
            vals[u] = decode_bfp16(v + (h * N + k0 + 8 * j + u) * (dv / 8 * 9) + (col / 8) * 9,
                                   col % 8);
          uint8_t eb[9];
          encode_bfp16(vals, rnd(f), eb);
          bfp16_fields(eb, &z[b]);
        }
      }
      acc = mmac_bfp16(acc, x, z);
    }
    pv = bits_f32(acc);
  } else if (f.kind == kQ16 && f.c.enable_qdq == 2) {
    Sums16 t;
    for (int64_t j = 0; j < bc; ++j)
      t.add(int64_t(p[j]), load_int(f.v, f.t, (h * N + k0 + j) * dv + col));
    pv = t.result(c);
  } else if (f.kind == kU8 && f.c.enable_qdq == 2) {
    const uint8_t* v = static_cast<const uint8_t*>(f.v) + (h * N + k0) * dv + col;
    const int64_t chunk = f.c.block_row_dim == 1 ? bc : int64_t(f.c.tile_k) * 64;
    const bool swapped = f.c.mat_v_transpose == 3;  // V^T P^T: P gives the column sums
    pv = 0.0f;
    for (int64_t j0 = 0; j0 < bc; j0 += chunk) {
      const int64_t len = bc - j0 < chunk ? bc - j0 : chunk;
      int64_t g = 0, vs = 0;
      for (int64_t j = j0; j < j0 + len; ++j) {
        g += int64_t(p[j]) * v[j * dv];
        vs += v[j * dv];
      }
      const int64_t ps = act_sum(p + j0, len);
      const float c0t = mac_exact(swapped ? ps : vs, c[swapped ? 1 : 3], j0 == 0 ? c[0] : 0.0f);
      float acc = mac_exact(g, c[2], c0t);
      acc = fma_q(c[swapped ? 3 : 1], float(swapped ? vs : ps), acc);
      pv = j0 == 0 ? acc : add_q(acc, pv);
    }
  } else {
    // V as bf16 (bf16, or dequantized for QDQ mode 1)
    const Rnd v_rnd = (f.kind == kU8 || f.c.mat_v_transpose == 2) ? rnd(f) : kHalfAway;
    const bool v_by_identity = f.c.mat_v_transpose == 0 && f.c.block_row_dim != 1;
    auto vbits = [&](int64_t j) -> uint16_t {
      const int64_t idx = (h * N + k0 + j) * dv + col;
      if (f.kind == kBf16) {
        const uint16_t* v = static_cast<const uint16_t*>(f.v);
        return v_by_identity ? transposed_v(v + idx - col, col, dv) : v[idx];
      }
      return f32_to_bf16(dequant(load_int(f.v, f.t, idx), c[1], c[0]), v_rnd, kFtzIn);
    };
    if (f.c.block_row_dim == 1 && (f.kind == kBf16 || f.c.mat_v_transpose == 0)) {
      // GEMV: four MAC chains over the keys, summed pairwise
      float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int64_t j = 0; j < bc; ++j) a[j & 3] = fma_q(bf16_to_f32(vbits(j)), p[j], a[j & 3]);
      pv = add_q(add_q(a[0], a[1]), add_q(a[2], a[3]));
    } else {
      uint16_t x[32], z[32];
      uint32_t acc = 0;
      for (int64_t j0 = 0; j0 < bc; j0 += 32) {
        for (int u = 0; u < 32; ++u) {
          x[u] = uint16_t(f32_bits(p[j0 + u]) >> 16);
          z[u] = vbits(j0 + u);
        }
        acc = mmac_bf16(acc, x, 1, z, 1, 32);
      }
      pv = bits_f32(acc);
    }
  }
  f.o[i] = fma_q(f.o[i], f.emd[hr], pv);
}

// out = O * inv(l), converted: thread (h, row).
__global__ void fa_out_kernel(int64_t n, Fa f) {
  NPU_TID;
  const int64_t dv = f.z.v_head_dim;
  const float l = f.fp32_l ? round_l(f, f.l[i]) : f.l[i];
  float inv = hw_inv_f32(l, f.inv_exc);
  if (f.guard_l && !(l > 0.0f)) inv = 0.0f;  // an empty row gives 0
  const float* o = f.o + i * dv;
  if (f.kind == kBf16) {
    uint16_t* out = static_cast<uint16_t*>(f.out) + i * dv;
    for (int64_t j = 0; j < dv; ++j) out[j] = f32_to_bf16(mul_q(o[j], inv), rnd(f), kFtzIn);
    return;
  }
  if (f.kind == kMx) {
    uint8_t* out = static_cast<uint8_t*>(f.out) + i * (dv / 8 * 9);
    for (int64_t j0 = 0; j0 < dv; j0 += 8) {
      float vals[8];
      for (int u = 0; u < 8; ++u) {
        vals[u] = mul_q(o[j0 + u], inv);
        // swapped PV: the normalized O passes through bf16 before the encoding
        if (f.c.mat_v_transpose == 3) vals[u] = round_float(vals[u], NPU_BF16, rnd(f), kFtzIn);
      }
      encode_bfp16(vals, rnd(f), out + j0 / 8 * 9);
    }
    return;
  }
  const float scale = mul_q(f.c.ofm_c1, inv);
  for (int64_t j = 0; j < dv; ++j)
    store_int(f.out, f.t, i * dv + j, quant(o[j], scale, f.ofm_c0, f.t, rnd(f)));
}

// The running state of the state entries: loaded before the first KV block, stored after the
// last one. Null pointers: not loaded (the initial state) / not stored.
struct State {
  const uint16_t* m_in = nullptr;
  const uint16_t* l_in = nullptr;
  const uint16_t* u16_in = nullptr;  // U as bf16
  const float* u32_in = nullptr;
  uint16_t* m_out = nullptr;
  uint16_t* l_out = nullptr;
  uint16_t* u16_out = nullptr;
  float* u32_out = nullptr;
  bool final = true;                 // write O to out
};

// Thread (h, row).
__global__ void fa_state_load_kernel(int64_t n, Fa f, State t) {
  NPU_TID;
  const int64_t dv = f.z.v_head_dim;
  f.m[i] = bf16_to_f32(t.m_in[i]);
  f.l[i] = bf16_to_f32(t.l_in[i]);
  for (int64_t j = 0; j < dv; ++j)
    f.o[i * dv + j] = t.u16_in ? bf16_to_f32(t.u16_in[i * dv + j]) : t.u32_in[i * dv + j];
}

__global__ void fa_state_store_kernel(int64_t n, Fa f, State t) {
  NPU_TID;
  const int64_t dv = f.z.v_head_dim;
  // m and l are bf16 values
  t.m_out[i] = f32_to_bf16(f.m[i], kHalfEven, 0);
  t.l_out[i] = f32_to_bf16(f.l[i], kHalfEven, 0);
  for (int64_t j = 0; j < dv; ++j) {
    const float u = f.o[i * dv + j];
    if (t.u16_out) t.u16_out[i * dv + j] = f32_to_bf16(u, rnd(f), kFtzIn);
    if (t.u32_out) t.u32_out[i * dv + j] = u;
  }
}

bool in_set(int64_t v, std::initializer_list<int64_t> set) {
  for (int64_t x : set)
    if (v == x) return true;
  return false;
}

bool is_bool(int32_t v) { return v == 0 || v == 1; }

constexpr int64_t kMaxOffset = int64_t(1) << 62;  // of a state entry, either sign

// The masks beyond one value per key: which the kernel builds where.
bool mask_ok(const npu_flash_attention_cfg* c, const Sizes& z, int kind, bool has_mask) {
  const int64_t br = c->block_row_dim, bc = c->block_column_dim, mt = c->mask_type;
  const int sw = c->enable_sliding_window, rank = c->mask_rank, w = c->relpos_grid_width;
  const bool one_tile = c->m_granularity == br && in_set(c->mat_v_transpose, {0, 2});
  if (!in_set(sw, {0, 1, kBand}) || !in_set(rank, {1, 2, 3})) return false;
  if (sw == 1 && (mt != 1 || c->enable_qdq == 2 || has_mask)) return false;
  if (sw == kBand && (kind != kBf16 || !in_set(mt, {0, 2}) || rank != 1 || br < 32 || !one_tile ||
                      c->mask_band_lo < 0 || c->mask_band_lo > 1 << 28 || c->mask_band_hi < 0 ||
                      c->mask_band_hi > 1 << 28))
    return false;
  if (mt == 8 &&
      (sw || br < 8 || !one_tile || c->q_shards < 1 || c->q_group < 1 || c->q_group > 0xffff))
    return false;
  if (mt == 1 && has_mask && (kind != kBf16 || br < 32 || !one_tile)) return false;
  if (kind == kMx && mt == 2 && (br < 32 || !one_tile)) return false;
  if (rank == 1) return true;
  if (mt != 2 || br < 32 || !one_tile || sw || !(kind == kBf16 || (kind == kMx && rank == 2)))
    return false;
  if (rank == 2) return true;
  if (w == 64) return in_set(bc, {64, 128, 256}) && z.kv_len <= 64 * 64;
  return w >= 2 && w <= 16 && w % 2 == 0;
}

// The kernel and metadata ranges of one entry; state: a state entry (relative positions).
bool cfg_ok(const npu_flash_attention_cfg* c, const Sizes& z, int kind, bool sgn, bool state,
            bool has_mask) {
  if (!c) return false;
  const int64_t br = c->block_row_dim, bc = c->block_column_dim, mt = c->mask_type;
  const int qdq = c->enable_qdq;
  if (!in_set(br, {1, 8, 32, 64}) && !(br == 2 && (kind == kMx || (kind == kU8 && qdq == 2))))
    return false;
  if (z.heads < 0 || z.head_dim < 1 || z.v_head_dim < 1 || z.mask_heads < 1 || bc < 64 ||
      bc % 64 || bc > 255 * 64 || z.q_len < 0 || z.q_len % br || z.kv_len < bc ||
      z.kv_len % bc)
    return false;
  if (c->tile_k < 1 || c->tile_k > 255 ||
      c->k_seq_tail_value < 0 || c->k_seq_tail_value > bc)
    return false;
  if (!is_bool(c->alt_round) || !mask_ok(c, z, kind, has_mask)) return false;
  if (c->sliding_window_size < 0 || c->sliding_window_size > 0xffffffffll ||
      c->q_mask_wrap < 0 || c->q_mask_wrap > 0xffff || !in_set(c->q_shards, {0, 1, 2, 4, 6, 12}) ||
      c->q_shard < 0 || c->q_shard >= (c->q_shards > 0 ? c->q_shards : 1))
    return false;
  if (c->q_mask_offset < (state ? -kMaxOffset : 0) ||
      c->q_mask_offset > (state ? kMaxOffset : 0xffffff))
    return false;
  if (mt == 7 && (c->q_group_size < 1 || c->kv_group_size < 1 || br < 8 || c->q_shards < 1 ||
                  (qdq == 2 && (bc != 64 || z.kv_len != 64))))
    return false;
  const int vt = c->mat_v_transpose;
  const int64_t mg = c->m_granularity;
  const bool mg_1_8_32_64 = in_set(mg, {1, 8, 32, 64});
  if (vt == 2 && mg < 32) return false;
  switch (kind) {
    case kBf16:
      return qdq == 0 && in_set(mt, {0, 1, 2, 8}) && in_set(vt, {0, 1, 2, 3}) && mg_1_8_32_64;
    case kQ16:
      // int16 is built for qdq 1 without a mask only
      if (sgn && (qdq != 1 || mt != 0)) return false;
      if (br == 8 && qdq == 1 && (sgn || mt != 0 || vt != 0 || mg != 8)) return false;
      if (qdq == 2)
        return in_set(vt, {0, 1}) && in_set(mt, {0, 1, 2}) && (br >= 32 || mt != 2) &&
               mg == (br >= 32 ? 16 : br);
      return qdq == 1 && in_set(mt, {0, 1, 2}) && in_set(vt, {0, 1, 2}) && mg_1_8_32_64;
    case kU8:
      if (qdq == 2)
        return in_set(mt, {0, 1, 2, 7}) && mg == br && (mt != 2 || br == 64) &&
               (br != 2 || (mt == 0 && vt == 1)) &&
               (in_set(vt, {0, 1}) || (vt == 3 && br == 64 && mt == 0));
      return qdq == 1 && in_set(mt, {0, 2, 7}) && in_set(vt, {0, 1}) && mg_1_8_32_64 &&
             (mg == 1) == (br == 1);
    default:  // kMx
      return qdq == 0 && z.head_dim % 64 == 0 && z.v_head_dim % 8 == 0 &&
             in_set(mt, {0, 1, 2, 7}) && in_set(vt, {0, 1, 3}) && in_set(mg, {1, 2, 8, 32, 64});
  }
}

int run(void* stream, const npu_flash_attention_cfg* cfg, const Sizes& z, int kind, bool sgn,
        const void* q, const void* k, const void* v, const void* mask, void* out,
        const State* state = nullptr) {
  if (cfg && cfg->mask_type != 1 && cfg->mask_type != 2) mask = nullptr;
  if (any_null(q, k, v) || (!out && (!state || state->final)) ||
      !cfg_ok(cfg, z, kind, sgn, state != nullptr, mask != nullptr))
    return -1;
  if (cfg->mask_type == 2 && !mask) return -1;
  const int rank = cfg->mask_rank;
  if (mask && elems(z.mask_heads, rank == 1 ? 1 : z.q_len,
                    rank == 3 ? relpos_len(cfg->relpos_grid_width) : z.kv_len, 2) < 0)
    return -1;
  // every tensor has at most 4 bytes per element
  if (elems(z.heads, z.q_len, z.head_dim, 4) < 0 || elems(z.heads, z.kv_len, z.head_dim, 4) < 0 ||
      elems(z.heads, z.q_len, z.v_head_dim, 4) < 0 || elems(z.heads, z.kv_len, z.v_head_dim, 4) < 0)
    return -1;
  const int64_t rows = elems(z.heads, z.q_len), bc = cfg->block_column_dim, dv = z.v_head_dim;
  if (rows == 0) return 0;
  // s, o, m, l, emd and pe (bc / 8 bytes, a multiple of 8) of every row
  const int64_t scratch = elems(rows, bc + dv + 3 + bc / 32);
  if (elems(scratch, 4) < 0) return -1;
  Fa f{};
  f.c = *cfg;
  f.z = z;
  f.kind = kind;
  f.t = kind == kU8 ? NPU_U8 : sgn ? NPU_I16 : NPU_U16;
  f.ofm_c0 = float(wrap(cfg->ofm_c0, f.t));
  f.q = q;
  f.k = k;
  f.v = v;
  f.mask = static_cast<const uint16_t*>(mask);
  f.out = out;
  f.state = state != nullptr;
  const int br = cfg->block_row_dim, sw = cfg->enable_sliding_window;
  f.guard_l = f.state || sw == kBand || (mask && (kind == kBf16 || kind == kMx));
  f.guard = f.guard_l || sw == 1;
  f.fused_causal = is_causal(*cfg) && !mask && br >= 8 && cfg->m_granularity == br &&
                   (kind == kBf16 || (kind == kMx && !sw));
  // The integer QK MatMuls that hide a key (KV tail, causal bound) by its offset, at Br 64: uint8
  // qdq 1 without a mask, qdq 2 with a transposed V or an uint8 causal mask.
  const bool u8 = kind == kU8, causal = cfg->mask_type == 1;
  f.offset_mask = br == 64 && ((u8 && cfg->enable_qdq == 1 && cfg->mask_type == 0) ||
                               (cfg->enable_qdq == 2 && (causal || cfg->mask_type == 0) &&
                                (cfg->mat_v_transpose != 0 || (u8 && causal))));
  f.fp32_l = kind == kBf16 && br <= 8 && !f.state;
  if (int rc = npu_emu_nlf_table(NPU_EMU_NLF_INV_F32, &f.inv_exc)) return rc;
  return with_scratch<float>(stream, scratch, [&](float* work) {
    f.s = work;
    f.o = f.s + rows * bc;
    f.m = f.o + rows * dv;
    f.l = f.m + rows;
    f.emd = f.l + rows;
    f.pe = reinterpret_cast<uint8_t*>(f.emd + rows);
    int rc = 0;
    if (state && state->m_in) {
      rc = launch(stream, rows, fa_state_load_kernel, f, *state);
    } else {
      rc = int(hipMemsetAsync(f.o, 0, size_t(rows * dv) * 4, static_cast<hipStream_t>(stream)));
      if (!rc) rc = launch(stream, rows, fa_init_kernel, f);
    }
    for (int64_t blk = 0; !rc && blk < z.kv_len / bc; ++blk) {
      rc = launch(stream, rows * bc, fa_scores_kernel, f, blk);
      if (!rc) rc = launch(stream, rows, fa_softmax_kernel, f, blk);
      if (!rc) rc = launch(stream, rows * dv, fa_pv_kernel, f, blk);
    }
    if (!rc && state && state->m_out) rc = launch(stream, rows, fa_state_store_kernel, f, *state);
    if (!rc && (!state || state->final)) rc = launch(stream, rows, fa_out_kernel, f);
    return rc;
  });
}

// The state entries: bf16 causal, every key valid.
bool state_cfg_ok(const npu_flash_attention_cfg* cfg) {
  return cfg && cfg->mask_type == 1 && cfg->k_seq_tail_value == 0;
}

}  // namespace

extern "C" {

int npu_flash_attention_bf16(void* stream, const void* q, const void* k, const void* v,
                             const void* mask, void* out, int64_t heads, int64_t q_len,
                             int64_t kv_len, int64_t head_dim, int64_t v_head_dim,
                             int64_t mask_heads, const npu_flash_attention_cfg* cfg) {
  return run(stream, cfg, {heads, q_len, kv_len, head_dim, v_head_dim, mask_heads}, kBf16, false,
             q, k, v, mask, out);
}

int npu_flash_attention_q16(void* stream, const void* q, npu_dtype dtype, const void* k,
                            const void* v, const void* mask, void* out, int64_t heads,
                            int64_t q_len, int64_t kv_len, int64_t head_dim, int64_t v_head_dim,
                            int64_t mask_heads, const npu_flash_attention_cfg* cfg) {
  if (!is_i16(dtype)) return -1;
  return run(stream, cfg, {heads, q_len, kv_len, head_dim, v_head_dim, mask_heads}, kQ16,
             dtype == NPU_I16, q, k, v, mask, out);
}

int npu_flash_attention_u8(void* stream, const void* q, const void* k, const void* v,
                           const void* mask, void* out, int64_t heads, int64_t q_len,
                           int64_t kv_len, int64_t head_dim, int64_t v_head_dim,
                           int64_t mask_heads, const npu_flash_attention_cfg* cfg) {
  return run(stream, cfg, {heads, q_len, kv_len, head_dim, v_head_dim, mask_heads}, kU8, false,
             q, k, v, mask, out);
}

int npu_flash_attention_mx(void* stream, const void* q, const void* k, const void* v,
                           const void* mask, void* out, int64_t heads, int64_t q_len,
                           int64_t kv_len, int64_t head_dim, int64_t v_head_dim, int64_t mask_heads,
                           const npu_flash_attention_cfg* cfg) {
  return run(stream, cfg, {heads, q_len, kv_len, head_dim, v_head_dim, mask_heads}, kMx, false, q,
             k, v, mask, out);
}

int npu_flash_attention_state_io(void* stream, const void* q, const void* k, const void* v,
                                 const void* m_in, const void* l_in, const void* u_in,
                                 void* m_out, void* l_out, void* out, int64_t heads,
                                 int64_t q_len, int64_t kv_len, int64_t head_dim,
                                 int64_t v_head_dim, const npu_flash_attention_cfg* cfg,
                                 int output_final) {
  if (!state_cfg_ok(cfg) || !is_bool(output_final) ||
      any_null(m_in, l_in, u_in, m_out, l_out, out))
    return -1;
  State t;
  t.m_in = static_cast<const uint16_t*>(m_in);
  t.l_in = static_cast<const uint16_t*>(l_in);
  t.u16_in = static_cast<const uint16_t*>(u_in);
  t.m_out = static_cast<uint16_t*>(m_out);
  t.l_out = static_cast<uint16_t*>(l_out);
  t.u16_out = output_final ? nullptr : static_cast<uint16_t*>(out);
  t.final = output_final == 1;
  return run(stream, cfg, {heads, q_len, kv_len, head_dim, v_head_dim, 1}, kBf16, false, q, k, v,
             nullptr, out, &t);
}

int npu_flash_attention_state_cache(void* stream, const void* q, const void* k, const void* v,
                                    void* m, void* l, void* u, void* out, int64_t heads,
                                    int64_t q_len, int64_t kv_len, int64_t head_dim,
                                    int64_t v_head_dim, const npu_flash_attention_cfg* cfg,
                                    int flags) {
  if (!state_cfg_ok(cfg) || any_null(m, l, u) || ((flags & 1) && !out) || (flags & ~3)) return -1;
  State t;
  if (!(flags & 2)) {
    t.m_in = static_cast<const uint16_t*>(m);
    t.l_in = static_cast<const uint16_t*>(l);
    t.u32_in = static_cast<const float*>(u);
  }
  t.m_out = static_cast<uint16_t*>(m);
  t.l_out = static_cast<uint16_t*>(l);
  t.u32_out = static_cast<float*>(u);
  t.final = flags & 1;
  return run(stream, cfg, {heads, q_len, kv_len, head_dim, v_head_dim, 1}, kBf16, false, q, k, v,
             nullptr, flags & 1 ? out : nullptr, &t);
}

}  // extern "C"

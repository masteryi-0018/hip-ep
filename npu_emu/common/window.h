/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Sliding windows without padding: output extent, validation and the taps of a pooling window.
 *
 * Special values: an image with H or W = 0 has no output pixel (Ho = Wo = 0) and is valid for
 * every window [default].
 */
#ifndef NPU_EMU_WINDOW_H_
#define NPU_EMU_WINDOW_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace npu_emu {

inline bool stride_1_2(int s) { return s == 1 || s == 2; }

// Output extent of a kh x kw window with strides sh, sw over an h x w image; false for a
// negative image, a window or stride below 1, or a non-empty image smaller than the window.
inline bool window_out(int64_t h, int64_t w, int64_t kh, int64_t kw, int sh, int sw, int64_t* ho,
                       int64_t* wo) {
  if (h < 0 || w < 0 || kh < 1 || kw < 1 || sh < 1 || sw < 1) return false;
  *ho = *wo = 0;
  if (h == 0 || w == 0) return true;
  if (h < kh || w < kw) return false;
  *ho = (h - kh) / sh + 1;
  *wo = (w - kw) / sw + 1;
  return true;
}

// Pooling of [H][W][C] to [Ho][Wo][C].
struct Pool {
  int64_t H, W, C, Ho, Wo, kh, kw;
  int sh, sw;
};

inline bool make_pool(int64_t H, int64_t W, int64_t C, int64_t kh, int64_t kw, int sh, int sw,
                      Pool* g) {
  *g = Pool{H, W, C, 0, 0, kh, kw, sh, sw};
  return C >= 0 && window_out(H, W, kh, kw, sh, sw, &g->Ho, &g->Wo);
}

// Offset of the first tap of the window of output element i; the tap (y, x) of the window is
// tap_at.
__device__ inline int64_t window_of(const Pool& g, int64_t i) {
  const int64_t c = i % g.C, ow = (i / g.C) % g.Wo, oh = i / (g.C * g.Wo);
  return (oh * g.sh * g.W + ow * g.sw) * g.C + c;
}
__device__ inline int64_t tap_at(const Pool& g, int64_t base, int64_t y, int64_t x) {
  return base + (y * g.W + x) * g.C;
}

}  // namespace npu_emu

#endif  // NPU_EMU_WINDOW_H_

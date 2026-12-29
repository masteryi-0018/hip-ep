/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * The fused dequantize + SiLU + quantize that the convolutions with a quantized intermediate run on
 * their integer result.
 *
 * Special values: the float words follow the NaN rule of mac_exact / msc_q, the output conversion
 * maps NaN to 0 and saturates the rest [default].
 */
#ifndef NPU_EMU_SILU_DEVICE_H_
#define NPU_EMU_SILU_DEVICE_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/act.h"
#include "common/bits.h"
#include "common/mac.h"
#include "common/nlf.h"
#include "common/quant.h"

namespace npu_emu {

// SiLU of q - zp folded into the scales: ka = -0.329241553 * s_in, c = s_in / s_out,
// kdsp = 895.507801 + log2(c).
struct SiluQ {
  int zp;
  float q_zp, ka, c, kdsp;

  // The integer code of type t; the output conversion rounds half away from zero.
  __device__ int64_t operator()(int64_t q, npu_dtype t) const {
    const int64_t u = q - zp, a = u < 0 ? -u : u;
    const float v = mac_exact(a, ka, kSiluK.kb);
    const float e = hw_exp2_bf20(msc_q(v, v, kdsp));
    return requant(u > 0 ? u : 0, c, mac_exact(a, neg_f32(e), q_zp), t, 0, kHalfAway);
  }
};

}  // namespace npu_emu

#endif  // NPU_EMU_SILU_DEVICE_H_

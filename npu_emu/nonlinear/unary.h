/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Elementwise kernels of one operand around a device functor `core`, by element type: integers,
 * bf16 / f16, fp8 and bfp16, and the QDQ and scaled fp8 sequences on top of them. One thread per
 * element, per block of 8 values for bfp16. The launchers check the buffers and the count.
 *
 * Special values: those of the conversions used (float_cvt.h, quant.h, mmac.h): an integer output
 * saturates, NaN -> 0; a NaN in a group of 8 fp8 or 64 bfp16 elements spreads over the group.
 */
#ifndef NPU_EMU_UNARY_H_
#define NPU_EMU_UNARY_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/block_fp.h"
#include "common/check.h"
#include "common/float_cvt.h"
#include "common/int_round.h"
#include "common/launch.h"
#include "common/mac.h"
#include "common/mmac.h"
#include "common/npu_emu.h"
#include "common/quant.h"

namespace npu_emu {

// ---- integers of `bits` bits: core(int64_t) -> int64_t in the range of out_t ----

template <typename Core>
__global__ void int_kernel(int64_t n, const void* in, npu_dtype in_t, void* out, npu_dtype out_t,
                           Core core) {
  NPU_TID;
  store_int(out, out_t, i, core(load_int(in, in_t, i)));
}

template <typename Core>
int launch_int(void* stream, const void* in, npu_dtype in_t, void* out, npu_dtype out_t, int bits,
               int64_t n, Core core) {
  if (!qdq_args_ok(in, in_t, out, out_t, bits, n)) return -1;
  return launch(stream, n, int_kernel<Core>, in, in_t, out, out_t, core);
}

// Coefficients of the QDQ sequence, q_sc = 1 / s_out.
struct Qdq {
  float dq_zp, dq_sc, q_zp, q_sc;
};

// Dequantize, round to ct with `rnd` (dq_flags: its kFtz* flags), core(float) -> float, quantize
// with `rnd`.
template <typename Core>
int launch_qdq(void* stream, const void* in, npu_dtype in_t, void* out, npu_dtype out_t, int bits,
               int64_t n, npu_dtype ct, Qdq p, Rnd rnd, int dq_flags, Core core) {
  const float off = dq_offset(p.dq_zp, p.dq_sc);
  return launch_int(stream, in, in_t, out, out_t, bits, n, [=] __device__(int64_t q) {
    const float x = round_float(dequant(q, p.dq_sc, off), ct, rnd, dq_flags);
    return quant(core(x), p.q_sc, p.q_zp, out_t, rnd);
  });
}

// ---- bf16 / f16 (t, also the output type): core(float) -> float, stored with `rnd` ----

template <typename Core>
__global__ void half_kernel(int64_t n, const uint16_t* in, uint16_t* out, npu_dtype t, Rnd rnd,
                            Core core) {
  NPU_TID;
  out[i] = encode_float(core(decode_float(in[i], t)), t, rnd);
}

template <typename Core>
int launch_half(void* stream, const void* in, npu_dtype t, void* out, int64_t n, Rnd rnd,
                Core core) {
  if (!is_half_float(t) || !buffers_ok(in, out, n)) return -1;
  return launch(stream, n, half_kernel<Core>, in, out, t, rnd, core);
}

// ---- fp8: core(float) -> float on the identity decode, stored with `rnd` ----

// flags: kSat clamps to +-448, 0 leaves an overflow to the rounding (NaN).
template <typename Core>
__global__ void fp8_kernel(int64_t n, const uint8_t* in, uint8_t* out, Rnd rnd, int flags,
                           Core core) {
  NPU_TID;
  out[i] = f32_to_fp8(core(fp8_decode_identity(in, i, n)), rnd, flags);
}

template <typename Core>
int launch_fp8(void* stream, const void* in, void* out, int64_t n, Rnd rnd, int flags, Core core) {
  if (!buffers_ok(in, out, n)) return -1;
  return launch(stream, n, fp8_kernel<Core>, in, out, rnd, flags, core);
}

// core in the compute type ct (BF16 / F16): the scaled input and the result of core are rounded
// to ct, times ct(recip) (exact: two 16-bit significands), saturated; every rounding is `rnd`, but
// the cast of recip is half to even for bf16.
template <typename Core>
int launch_fp8_scaled(void* stream, const void* in, void* out, int64_t n, npu_dtype ct,
                      float ifm_scale, float recip, Rnd rnd, Core core) {
  if (!is_half_float(ct)) return -1;
  const float r = scalar_cast(recip, ct, rnd);
  return launch_fp8(stream, in, out, n, rnd, kSat, [=] __device__(float v) {
    return mul_q(round_float(core(round_float(mul_q(v, ifm_scale), ct, rnd)), ct, rnd), r);
  });
}

// ---- bfp16: core(float) -> float on the identity decode (exact in bf16) ----

// n = number of blocks. The result is rounded to bf16, then encoded, half away from zero.
template <typename Core>
__global__ void bfp16_kernel(int64_t n, const uint8_t* in, uint8_t* out, Core core) {
  NPU_TID;
  float y[8];
  for (int k = 0; k < 8; ++k) y[k] = acc_to_bf16(core(decode_bfp16_group(in, i, n, k)));
  encode_bfp16(y, kHalfAway, out + i * 9);
}

// The kernels run whole sub-volumes of 512 elements.
template <typename Core>
int launch_bfp16(void* stream, const void* in, void* out, int64_t n, Core core) {
  if (n % 512 || !buffers_ok(in, out, n)) return -1;
  return launch(stream, n / 8, bfp16_kernel<Core>, in, out, core);
}

}  // namespace npu_emu

#endif  // NPU_EMU_UNARY_H_

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * bf16 matrix multiply and convolution on the 32-lane bf16 MMAC (fp32
 * accumulator); bf16 tensors are uint16 bit patterns.
 *
 * One MMAC adds 32 products to the accumulator: lanes 0-15 and 16-31 are each
 * aligned to their largest exponent (guard + sticky, half to even) and summed;
 * the accumulator and the two half sums are aligned, summed and rounded half
 * to even to fp32. Results below the normal range give +0.
 *
 * Tensors are logical and contiguous: A M x K, B K x N, output M x N; the
 * convolution input H x W x Ci, weights Kh x Kw x Ci x Co, output Ho x Wo x Co
 * (Ho = (H - Kh) / stride_h + 1, no padding). bias: N / Co values or null; the gemm bias is
 * bf16 or fp32 (bias_type), the convolution bias bf16. K, Ci, Co, Kh, Kw >= 1; M, N, H and W
 * may be 0 (an empty output: nothing is launched; the output is empty in both axes when H or W
 * is 0, and an ifm2 may then have any h2 and w2 >= 0), otherwise H >= Kh and W >= Kw. Every
 * entry returns -1 for a null pointer other than bias / slope, for arguments outside the ranges
 * stated and for an element count beyond int64.
 */
#ifndef NPU_EMU_BF16_MATMUL_H_
#define NPU_EMU_BF16_MATMUL_H_

#include <stdint.h>

#include "common/npu_emu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* acc = bias (or 0), one MMAC per 32 consecutive K (zero-padded), v = bf16 (ties
 * away), then activation 0 none, 1 ReLU, 2 ReLU6, 3 LeakyReLU bf16(max(v, fp32(v * a))) with
 * a = bf16(lrelu_alpha), 6 GELU bf16(gelu(v)), all ties away. The LeakyReLU build runs a linear or
 * ReLU layer with alpha 1 or 0 (which gives -0 for a negative v). */
int npu_gemm_bf16x16(void* stream, const void* a, const void* b, const void* bias,
                     npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                     int activation, float lrelu_alpha);
/* npu_gemm_bf16x16 with activation 0 - 2 for the kernel that reads weights and bias from a
 * buffer. */
int npu_gemm_bf16x16_buffer(void* stream, const void* a, const void* b, const void* bias,
                            npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                            int activation);
/* npu_gemm_bf16x16_buffer for the kernel that keeps one input buffer across output tiles. */
int npu_gemm_bf16x16_ifm_reuse(void* stream, const void* a, const void* b, const void* bias,
                               npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                               int activation);
/* npu_gemm_bf16x16_buffer with the output written transposed, N x M. */
int npu_gemm_bf16x16_transposed(void* stream, const void* a, const void* b, const void* bias,
                                npu_dtype bias_type, void* out, int64_t m, int64_t k, int64_t n,
                                int activation);

/* The npu_gemm_bf16x16 output v (activation 0 - 2) quantized to 16 bits and dequantized:
 * q = sat(rne(fp32(v * quant_mult + zero_point))) (one rounding), int16 (qdq_sign 1) or
 * uint16 (qdq_sign 0); out = rne_bf16(fp32(q * dequant_mult + fp32(-zero_point *
 * dequant_mult))). zero_point lies in the range of the 16-bit type. */
int npu_gemm_quant_dequant_bf16x16(void* stream, const void* a, const void* b, const void* bias,
                                   npu_dtype bias_type, void* out, int64_t m, int64_t k,
                                   int64_t n, float quant_mult, float dequant_mult,
                                   float zero_point, int qdq_sign, int activation);
/* npu_gemm_quant_dequant_bf16x16 for the kernel that keeps one input buffer across output
 * tiles. */
int npu_gemm_quant_dequant_bf16x16_ifm_reuse(void* stream, const void* a, const void* b,
                                             const void* bias, npu_dtype bias_type, void* out,
                                             int64_t m, int64_t k, int64_t n, float quant_mult,
                                             float dequant_mult, float zero_point, int qdq_sign,
                                             int activation);

/* One row a (K bf16) times 4-bit weights: q K x N codes 0..15 (one per byte), zp (int8) and scale
 * (bf16) K / group_size x N, group_size 32, 64 or 128. No MMACs: per 64 K two halves (rows 0-31
 * and 32-63 for group_size 32, else the even and the odd rows) each sum (q - zp) * a in fused
 * fp32 multiply-adds from 0, the difference wrapping in int8, and add that sum * scale to the total
 * of the half in one more; out = rne_bf16(fp32(total 0 + total 1)). K a positive multiple of
 * max(64, group_size). */
int npu_gemm_w4_bf16_stream(void* stream, const void* a, const void* q, const void* zp,
                            const void* scale, void* out, int64_t k, int64_t n, int group_size);

/* acc = bias (or 0), MMACs ordered: groups of kh_sv kernel rows outermost,
 * then blocks of 32 input channels, the rows and the columns; with ci < 32 the
 * kw * ci values of a row are packed into the 32 lanes in order; v = bf16(acc), ties away.
 * Strides 1 or 2. activation 0 none, 1 ReLU, 2 ReLU6, 3 LeakyReLU max(v, bf16(v * a)) with
 * a = bf16(activation_coeff0), both half to even, 8 clamp min(max(v, lo), hi) to
 * [activation_coeff0, activation_coeff1] rounded to bf16 (ties away), 9 PReLU
 * rne_bf16(fp32(min(v, 0) * fp32(slope[co] - 1) + v)). slope: Co fp32 values on the device, may be
 * null for the other activations. */
int npu_conv_bf16x16(void* stream, const void* ifm, const void* wts, const void* bias,
                     const void* slope, void* out, int64_t h, int64_t w, int64_t ci, int64_t kh,
                     int64_t kw, int64_t co, int stride_h, int stride_w, int64_t kh_sv,
                     int activation, float activation_coeff0, float activation_coeff1);
/* npu_conv_bf16x16 with activation 0 - 3 for the kernel that reads weights from a buffer: strides
 * 1, 2 or 4. */
int npu_conv_bf16x16_buffer(void* stream, const void* ifm, const void* wts, const void* bias,
                            void* out, int64_t h, int64_t w, int64_t ci, int64_t kh, int64_t kw,
                            int64_t co, int stride_h, int stride_w, int64_t kh_sv,
                            float lrelu_alpha, int activation);

/* Residual ifm2: bf16, h2 x w2 x Co broadcast to Ho x Wo x Co (h2 / w2 1 or full;
 * full only for a type other than 0). Strides 1 or 2. activation_type 0: acc =
 * fp32(residual + bias), MMACs, bf16 ties away (activation 0). The other types add the residual
 * to v, the npu_conv_bf16x16 output, and round once: 1: rne_bf16(fp32(v + residual)), activation
 * 0 / 1 inside the convolution. 3 (activation 3) and 8 (activation 1 ReLU, clamp to [0, FLT_MAX],
 * 2 ReLU6, 8 clamp to [activation_coeff0, activation_coeff1]): v without activation, then
 * rne_bf16(act(fp32(v + residual))), with fp32 bounds and act(x) = max(x, fp32(x *
 * activation_coeff0 + 0)) for type 3. act_before_add 1 (type 3 only):
 * rne_bf16(fp32(act(v) + residual)). */
int npu_conv_add_bf16x16(void* stream, const void* ifm, const void* ifm2, const void* wts,
                         const void* bias, void* out, int64_t h, int64_t w, int64_t ci, int64_t kh,
                         int64_t kw, int64_t co, int64_t h2, int64_t w2, int stride_h, int stride_w,
                         int64_t kh_sv, int activation_type, int activation, int act_before_add,
                         float activation_coeff0, float activation_coeff1);

/* Per channel acc = bias (or 0), then over the window (row-major) one fused fp32
 * multiply-add per tap; bf16 ties away; activation 1 / 2 on bf16;
 * 3 LeakyReLU as in npu_conv_bf16x16. wts_type NPU_BF16, or NPU_F32 (the weights enter the
 * multiply-adds unrounded). Kh * Kw >= 2, strides 1 or 2. */
int npu_depthwise_conv_bf16x16(void* stream, const void* ifm, const void* wts, npu_dtype wts_type,
                               const void* bias, void* out, int64_t h, int64_t w, int64_t c,
                               int64_t kh, int64_t kw, int stride_h, int stride_w, float alpha,
                               int activation);
/* npu_depthwise_conv_bf16x16 with bf16 weights for the kernel that works on 32-channel blocks; the
 * same logical tensors and arithmetic. */
int npu_depthwise_conv_bf16x16_c32(void* stream, const void* ifm, const void* wts,
                                   const void* bias, void* out, int64_t h, int64_t w, int64_t c,
                                   int64_t kh, int64_t kw, int stride_h, int stride_w,
                                   float alpha, int activation);

#ifdef __cplusplus
}
#endif

#endif  // NPU_EMU_BF16_MATMUL_H_

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy mirror of unary.h: the sequences around a core (fp32 array -> fp32 array)."""

import numpy as np

from golden_block_fp import encode_bfp16
from golden_float_cvt import acc_to_bf16, encode_float, load_float, round_float, scalar_cast
from golden_int_round import Rnd
from golden_mmac import decode_bfp16_identity
from golden_quant import dequant, dq_offset, fp8_in, fp8_out, quant

F32 = np.float32


def qdq(q, out_t, ct, p, rnd, dq_flags, core):
    """Dequantize, round to ct with rnd (dq_flags: its kFtz* flags), core, quantize to out_t with
    rnd; p = (dq_zp, dq_sc, q_zp, q_sc)."""
    dq_zp, dq_sc, q_zp, q_sc = (F32(v) for v in p)
    d = dequant(np.asarray(q, np.int64), dq_sc, dq_offset(dq_zp, dq_sc))
    return quant(core(round_float(d, ct, rnd, dq_flags)), q_sc, q_zp, out_t, rnd)


def half(bits, t, rnd, core):
    """bf16 / f16 (t) bits in and out, stored with rnd."""
    return encode_float(core(load_float(bits, t)), t, rnd).astype(np.uint16)


def fp8_scaled(codes, ct, ifm_scale, recip, rnd, core):
    """fp8 codes in and out, core in ct: the scaled input, the result of core and recip are rounded
    to ct with rnd (recip half to even for bf16); saturating."""
    y = round_float(core(fp8_in(codes, F32(ifm_scale), ct, rnd)), ct, rnd)
    return fp8_out(y, scalar_cast(recip, ct, rnd), rnd)


def bfp16(blk, core):
    """bfp16 blocks in and out: the result is rounded to bf16, then encoded, half away."""
    return encode_bfp16(acc_to_bf16(core(decode_bfp16_identity(blk))), Rnd.kHalfAway)

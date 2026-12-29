<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# npu_emu

`libnpu_emu.so` reproduces NPU kernels bit for bit on an AMD GPU. It is a
standalone HIP library with a C ABI and does not depend on the rest of hip-ep.

Tensors use the NPU's element types: f32, f16, bf16, fp8 (E4M3FN), 8 / 16 / 32 /
64-bit integers, and the block floating point formats bfp16, mx6 and
mxfp4. Every
entry point runs on a `hipStream_t` and returns a `hipError_t` value, or -1 for
unsupported arguments. The entries that need a scratch buffer (attention,
top-k, reduce, group / instance norm, BiLSTM, gated delta) wait for the stream, the others
are asynchronous. Every argument is validated before anything is launched: a
null required pointer, a negative size or a size product past int64 returns -1,
and a call with no output elements (after that validation) returns 0 without
launching; so does an image with H or W = 0 for the convolution, pooling and
resize entries. Sizes a kernel needs at least one of (reduction length, window,
stride, group / block / tile sizes, channel counts) keep their minimum.

## Layout

| Folder | Kernels |
|---|---|
| `common/` | shared types, one model per instruction (rounding, float and block-float codecs, multiply-add, MMAC, function units, activations), the quantize / dequantize sequences, test helpers |
| `movement/` | data movement and selection |
| `convert/` | cast, convert, quantize, dequantize, requantize |
| `arithmetic/` | elementwise arithmetic |
| `nonlinear/` | nonlinear and transcendental functions |
| `reduction/` | reduction and normalization |
| `interpolation/` | grid sample, resize, RoPE |
| `matmul/` | matrix multiply, convolution, LSTM, gated delta rule |
| `attention/` | flash attention |

`common/` has one C header per topic with a numpy mirror of the same function
names (`x.h` <-> `golden_x.py`):

- plumbing: `npu_emu.h` (public types), `bits.h` (fp32 bits, NaN patterns),
  `check.h` (argument validation), `bcast.h` (broadcast indexing), `window.h`
  (sliding windows), `launch.h` (launch, element counts, scratch buffers)
- one model per instruction: `int_round.h` (rounding modes, shift-round,
  saturate, wrap), `float_cvt.h` (float formats, float <-> integer),
  `minmax.h`, `mac.h` (multiply-add), `mmac.h` (matrix multiply-accumulate),
  `block_fp.h` (bfp16 / mx6 codecs), `mxfp4.h` (mxfp4 codec and MMAC), `nlf.h` (function units), `act.h` (float
  activations), `grid.h`
- sequences shared by several kernels: `quant.h` (dequantize, quantize,
  requantize, fp8 scaling, output activation)

A folder holds its C headers (`*.h`), HIP sources (`*.hip`), numpy reference
models (`golden_*.py`) and tests. Kernel folders depend only on `common/`
(`matmul/conv_instancenorm` also uses the instance norm of `reduction/`,
`arithmetic/arith_int` and `matmul/xint8_conv` the quantized GeLU of `nonlinear/`).

## Build and test

    make HIPCC=<path to hipcc> [ARCH=gfx1151]
    make test [PYTHON=python3] [K=<pytest -k expression>]

`test_golden_*.py` compare every entry point with its numpy reference.
Their edge-value inputs come from `common/edge.py`, by data type: `edge` for
elementwise operands, `lines` for reductions, `mixed` for NaN propagation,
`blocks` for block formats.
`test_fixture_*.py` compare with NPU reference outputs and are skipped unless a
source is given:

- `NPU_EMU_MODEL_REPO`: a checkout of the model repository; its reference model
  generates each case on first use (interpreter `NPU_EMU_MODEL_PYTHON`; cases
  are kept in `NPU_EMU_FIXTURE_CACHE` if set, else in a temporary directory
  removed at exit).
- `NPU_EMU_SIM_ROOT`: recorded simulator outputs (all folders except `matmul/`).

`NPU_EMU_FIXTURE_LIMIT=<n>` runs at most n cases per directory.

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Helpers shared by the arithmetic tests: an entry point next to its numpy model and the operands of the fixture cases."""

import inspect

import numpy as np

import golden_arith_float as gf
import golden_arith_int as gi
import golden_arith_misc as gm
from fixture import data
from npu import I64, NPU_BFP16, NPU_FP8, OUT, Host, f32
from testing import HALF, INT_ALL, call_n, same, shp

TYPE = {**INT_ALL, **{t: (code, np.uint16) for t, (code, _) in HALF.items()},
        "fp8": (NPU_FP8, np.uint8), "bfp16": (NPU_BFP16, np.uint8)}
BC3D = "elementwise_broadcasting3d_"
BITS = {8: ["i8", "u8"], 16: ["i16", "u16"]}


def words(vals):
    """A coefficient struct as a host array of 32-bit words: int values are int32 fields, the
    others fp32."""
    return Host(np.array([v & 0xFFFFFFFF if isinstance(v, int) else np.float32(v).view(np.uint32)
                          for v in vals], np.uint32))


def _c_arg(k, v):
    if isinstance(v, str):
        return TYPE[v][0]
    if k.startswith("shape"):
        return shp(v)
    if k == "coeff":
        return words(v)
    return I64(v) if k in ("n", "rows", "C") else v


def run_both(name, *args):
    """(output of the entry npu_<name>, output of its model as the same type) for the model's
    arguments: the entry's without the output buffer, types as names, shapes as tuples and a
    coefficient struct as the list of its fields."""
    model = next(getattr(m, name) for m in (gf, gi, gm) if hasattr(m, name))
    args = [f32(v) if isinstance(v, (float, np.floating)) else v for v in args]
    params = dict(zip(inspect.signature(model).parameters, args))
    # the output buffer comes before its type, else before the sizes
    out_at = next(k for k in ("out_type", "shape1", "n", "rows") if k in params)
    cargs = []
    for k, v in params.items():
        cargs += [OUT] * (k == out_at) + [_c_arg(k, v)]
    want = np.asarray(model(*args))
    if want.dtype == np.int64:  # the integer models: the output type, else ifm1's, else int8
        t = params.get("out_type") or next((v for v in args if isinstance(v, str)), "i8")
        want = want.astype(TYPE[t][1])
    return call_n(f"npu_{name}", *cargs, n=want.size, dt=want.dtype), want.reshape(-1)


def check(name, *args):
    """run_both, compared bit for bit; returns the output."""
    got, want = run_both(name, *args)
    same(got, want, f"{name} {[v for v in args if not isinstance(v, np.ndarray)]}")
    return got


# ---- fixture cases ----

DIMS = ("height", "width", "channel")


def valid(t, k):
    """Logical (H, W, C) of operand k (1 = ifm1) of the case parameters t."""
    return tuple(t[f"ifm{k}_valid_full_{d}"] for d in DIMS)


def phys(t, k):
    """Physical shape of operand k: broadcast dimensions are not repeated."""
    return [t[f"ifm{k}_physical_sv_{d}"] * (t[f"ifm1_{d}_iteration"] if k == 1 or v != 1 else 1)
            for d, v in zip(DIMS, valid(t, k))]


def volume(case, t, k, fname, dt, C=None):
    """Operand k (numpy type dt) cropped from its physical volume to its logical shape (C: a
    larger channel count to keep)."""
    p, (h, w, c) = phys(t, k), valid(t, k)
    x = data(case, fname, dt)[:np.prod(p)].reshape(p)
    return np.ascontiguousarray(x[:h, :w, :C or c])


def batchnorm_layout(t, C, cs):
    """(to_logical, one_copy, n) of a batchnorm case with c_stride cs: the function that turns
    the stream [H][C / cs][W][N][cs] into the flat [H][W][N][C], the one that drops the repeats
    of the coefficients ([C / cs][32 / cs][cs], cs lanes repeated to 32), the element count."""
    H = t["ifm_sv_height"] * t["ifm_height_iteration"]
    W = t["ifm_sv_width"] * t["ifm_width_iteration"]
    N = t["ifm_sv_batch"]
    n = H * W * N * C

    def to_logical(v):
        v = v[:n].reshape(H, C // cs, W, N, cs).transpose(0, 2, 3, 1, 4)
        return np.ascontiguousarray(v).reshape(-1)

    def one_copy(v):
        return np.ascontiguousarray(v.reshape(C // cs, 32 // cs, cs)[:, 0, :]).reshape(-1)
    return to_logical, one_copy, n

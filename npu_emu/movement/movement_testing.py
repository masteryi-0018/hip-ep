# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Helpers shared by the movement tests: type lists, inputs of reductions, coefficients, calls."""

import ctypes

import numpy as np

from edge import all_lines
from npu import FILL, Host, callx
from testing import call_n, same

INT_OF = {8: ("i8", "u8"), 16: ("i16", "u16")}  # integer types of a width


def pairs(bits):
    """(input type, output type) of a width."""
    return [(a, b) for a in INT_OF[bits] for b in INT_OF[bits]]


def S16(v):
    """An int16_t argument."""
    return Host(ctypes.c_int16(v))


def fill_of(dt):
    """The element of numpy type dt an unwritten output holds."""
    return np.frombuffer(bytes([FILL]) * np.dtype(dt).itemsize, dt)[0]


def reduced_lines(t, shape, flags):
    """all_lines for a reduction of [H][W][C] over the axes in `flags` (4 / 2 / 1 = H / W / C)."""
    return all_lines(t, shape, tuple(a for a, bit in enumerate((4, 2, 1)) if flags & bit))


def call2(name, *args, outs):
    """Two outputs (OUT, OUT2); outs = ((count, dtype), (count, dtype))."""
    res = callx(name, *args, outs=[int(c) * np.dtype(d).itemsize for c, d in outs])
    return [r.view(d) for r, (_, d) in zip(res, outs)]


def mv(name, *args, want):
    """The one output of the entry equals `want`."""
    same(call_n(name, *args, n=tuple(want.shape), dt=want.dtype), want, name)

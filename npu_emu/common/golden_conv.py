# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Exact integer convolution sums shared by the quantized convolution models (no padding)."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _windows(ifm, wts, sh, sw):
    return sliding_window_view(np.asarray(ifm, np.int64), wts.shape[:2], axis=(0, 1))[::sh, ::sw]


def conv_int(ifm, wts, sh, sw):
    """ifm H x W x Ci, wts Kh x Kw x Ci x Co -> int64 Ho x Wo x Co."""
    return np.einsum("hwcyx,yxco->hwo", _windows(ifm, wts, sh, sw), np.asarray(wts, np.int64),
                     optimize=True)


def dwc_int(ifm, wts, sh, sw):
    """Depthwise: wts Kh x Kw x C -> int64 Ho x Wo x C."""
    return np.einsum("hwcyx,yxc->hwc", _windows(ifm, wts, sh, sw), np.asarray(wts, np.int64),
                     optimize=True)

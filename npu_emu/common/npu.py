# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""ctypes binding for libnpu_emu.so: host numpy arrays in, host arrays out."""

import ctypes
import os

import numpy as np

NPU_F32, NPU_F16, NPU_BF16, NPU_FP8 = 0, 1, 2, 3
NPU_I8, NPU_U8, NPU_I16, NPU_U16 = 4, 5, 6, 7
NPU_I32, NPU_U32, NPU_I64, NPU_U64 = 8, 9, 10, 11
NPU_BFP16, NPU_MX6, NPU_MXFP4 = 12, 13, 14


class GridQdq(ctypes.Structure):
    """npu_gridsample_qdq of npu_emu.h."""

    _fields_ = [("grid_zp", ctypes.c_int32), ("grid_scale", ctypes.c_float),
                ("ifm_zp", ctypes.c_int32), ("ifm_scale", ctypes.c_float),
                ("ofm_zp", ctypes.c_int32), ("ofm_scale", ctypes.c_float)]


_hip = ctypes.CDLL("libamdhip64.so")
_lib = ctypes.CDLL(os.environ["NPU_EMU_LIB"])


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed: {rc}")


def _copy(dst, src, nbytes, kind):
    """A synchronous copy (kind 1: to the device, 2: to the host): the data is there on return."""
    _check(_hip.hipMemcpy(dst, src, ctypes.c_size_t(nbytes), kind), "hipMemcpy")
    _check(_hip.hipDeviceSynchronize(), "hipDeviceSynchronize")


def _pages(nbytes):
    """Uninitialized host bytes in whole pages from a page boundary: copies of buffers that start or
    end inside a page have been seen to miss that part when several processes share the GPU."""
    size = -(-max(nbytes, 1) // PAGE) * PAGE
    raw = np.empty(size + PAGE, np.uint8)
    at = -raw.ctypes.data % PAGE
    return raw[at:at + size]


def _to_device(a):
    """A device copy of a, followed by FILL up to the end of its last page."""
    a = np.ascontiguousarray(a)
    host = _pages(a.nbytes)
    host[:a.nbytes] = a.view(np.uint8).reshape(-1) if a.size else 0
    host[a.nbytes:] = FILL
    p = ctypes.c_void_p()
    _check(_hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(host.nbytes)), "hipMalloc")
    _copy(p, host.ctypes.data_as(ctypes.c_void_p), host.nbytes, 1)
    return p


class I64(int):
    """Marks an int64_t argument (counts); plain ints are passed as int."""


class U32(int):
    """Marks a uint32_t argument."""


class U64(int):
    """Marks a uint64_t argument (raw pad bits)."""


class Out:
    """The k-th output buffer."""

    def __init__(self, k=0):
        self.k = k


OUT, OUT2 = Out(0), Out(1)


class Host:
    """An argument passed by host pointer (numpy array or ctypes object)."""

    def __init__(self, x):
        self.x = np.ascontiguousarray(x) if isinstance(x, (list, tuple, np.ndarray)) else x


class DevList:
    """A host array of device pointers, one per numpy array."""

    def __init__(self, arrays):
        self.arrays = arrays


FILL = 0xA5  # outputs are pre-filled with this so unwritten bytes show up
PAGE = 4096
GUARD = 1 << 16  # filled bytes behind every output
NOT_COPIED = 0x5A  # bytes of a host buffer the device copy did not reach


def _arg(a, outs, ptrs, keep):
    if isinstance(a, Out):
        return outs[a.k]
    if isinstance(a, np.ndarray):
        p = _to_device(a)
        ptrs.append(p)
        return p
    if isinstance(a, Host):
        if isinstance(a.x, np.ndarray):
            keep.append(a.x)
            return ctypes.c_void_p(a.x.ctypes.data)
        return a.x
    if isinstance(a, DevList):
        arr = (ctypes.c_void_p * max(len(a.arrays), 1))()
        for k, x in enumerate(a.arrays):
            p = _to_device(x)
            ptrs.append(p)
            arr[k] = p.value
        keep.append(arr)
        return arr
    if isinstance(a, ctypes.Structure):
        return ctypes.byref(a)
    if a is None:
        return ctypes.c_void_p(0)
    if isinstance(a, float):
        return ctypes.c_float(a)
    for kind, ct in ((I64, ctypes.c_int64), (U32, ctypes.c_uint32), (U64, ctypes.c_uint64)):
        if isinstance(a, kind):
            return ct(a)
    return ctypes.c_int(a)


def callx(name, *args, outs):
    """Call entry `name` with a null stream prepended. numpy arrays are copied to the device;
    Out(k) marks the k-th output pointer; `outs` lists the output byte sizes, or numpy arrays
    an output buffer starts with (in / out arguments). A write within GUARD bytes past the end of
    an output is an error."""
    ptrs, keep, dev = [], [], []
    try:
        init, outs = outs, [x.nbytes if isinstance(x, np.ndarray) else x for x in outs]
        for x, nb in zip(init, outs):
            buf = np.full(nb + GUARD, FILL, np.uint8)
            if isinstance(x, np.ndarray):
                buf[:nb] = np.ascontiguousarray(x).view(np.uint8).reshape(-1)
            dev.append(_to_device(buf))
            ptrs.append(dev[-1])
        cargs = [ctypes.c_void_p(0)] + [_arg(a, dev, ptrs, keep) for a in args]
        fn = getattr(_lib, name)
        fn.restype = ctypes.c_int
        _check(fn(*cargs), name)
        _check(_hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
        res = []
        for p, nb in zip(dev, outs):
            host = _pages(nb + GUARD)
            host[:] = NOT_COPIED
            _copy(host.ctypes.data_as(ctypes.c_void_p), p, host.nbytes, 2)
            assert not (host[nb:] == NOT_COPIED).any(), f"{name}: output not copied to the host"
            assert (host[nb:] == FILL).all(), f"{name} wrote past the end of an output"
            res.append(host[:nb].copy())
        return res
    finally:
        for p in ptrs:
            _hip.hipFree(p)


def call(name, *args, out_nbytes, out_dtype):
    """callx with one output, returned as a host array of `out_dtype`."""
    return callx(name, *args, outs=[out_nbytes])[0].view(out_dtype)


def raw_rc(name, *args):
    """Return code of an entry point called with host-only or null arguments."""
    keep = []
    fn = getattr(_lib, name)
    fn.restype = ctypes.c_int
    return fn(ctypes.c_void_p(0), *[_arg(a, [], [], keep) for a in args])


def f32(x):
    return float(np.float32(x))

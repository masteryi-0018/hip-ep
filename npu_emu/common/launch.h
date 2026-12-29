/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Kernel launch, element counts and scratch buffers shared by the npu_emu translation units.
 *
 * Special values: a negative work count is rejected (-1), a zero one returns 0 without
 * launching; an element count past int64 is -1, so launch rejects it [default].
 */
#ifndef NPU_EMU_LAUNCH_H_
#define NPU_EMU_LAUNCH_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace npu_emu {

constexpr int kThreads = 256;

// Product of the dimensions d: 0 if any is 0, -1 if any is negative or the product overflows.
template <typename... D>
inline int64_t elems(D... d) {
  if ((... || (d < 0))) return -1;
  if ((... || (d == 0))) return 0;
  int64_t n = 1;
  return (... || __builtin_mul_overflow(n, int64_t(d), &n)) ? -1 : n;
}

// An argument as the kernel's parameter type F: an untyped buffer becomes the typed pointer.
template <typename F, typename A>
inline F kernel_arg(A a) {
  if constexpr (std::is_pointer_v<F> && std::is_pointer_v<A>)
    return static_cast<F>(a);
  else
    return a;
}

// Launches k(work, args...) with at least `work` threads.
template <typename... F, typename... Args>
int launch(void* stream, int64_t work, void (*k)(int64_t, F...), Args... args) {
  static_assert(sizeof...(F) == sizeof...(Args), "one argument per kernel parameter");
  if (work < 0) return -1;
  if (work == 0) return 0;
  const int64_t blocks = work / kThreads + (work % kThreads != 0);
  if (blocks > int64_t(UINT32_MAX)) return -1;
  (void)hipGetLastError();
  hipLaunchKernelGGL(k, dim3(unsigned(blocks)), dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     work, kernel_arg<F>(args)...);
  return int(hipGetLastError());
}

// Runs body(T* scratch) -> rc with a buffer of `count` elements; -1 for a count that is not
// positive or too large. The buffer is allocated synchronously and freed after the stream has
// finished, so the entries that use it block: with hipMallocAsync the kernels of processes
// sharing a GPU read and wrote stale scratch memory.
template <typename T, typename Body>
int with_scratch(void* stream, int64_t count, Body body) {
  if (count <= 0 || count > INT64_MAX / int64_t(sizeof(T))) return -1;
  void* p = nullptr;
  if (int rc = int(hipMalloc(&p, size_t(count) * sizeof(T)))) return rc;
  const int rc = body(static_cast<T*>(p));
  const int rc_sync = int(hipStreamSynchronize(static_cast<hipStream_t>(stream)));
  const int rc_free = int(hipFree(p));
  return rc ? rc : rc_sync ? rc_sync : rc_free;
}

// The thread's flat index i; returns past the `count` items of the launch.
#define NPU_TID_OF(count)                                           \
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; \
  if (i >= (count)) return
#define NPU_TID NPU_TID_OF(n)

}  // namespace npu_emu

#endif  // NPU_EMU_LAUNCH_H_

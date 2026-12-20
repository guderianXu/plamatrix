#pragma once

#ifdef PLAMATRIX_WITH_CUDA
#include <new>
#include <cuda_runtime_api.h>
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal::cuda
{
    // Negative index means "leave the caller's device alone", including CPU-only calls.
    class DeviceGuard
    {
    public:
        explicit DeviceGuard(int device)
        {
            if (device < 0) return;
            int previous = -1;
            PLAMATRIX_CHECK_CUDA(cudaGetDevice(&previous));
            if (previous == device) return;
            PLAMATRIX_CHECK_CUDA(cudaSetDevice(device));
            _restore = previous;
        }

        DeviceGuard(int device, std::nothrow_t) noexcept
        {
            int previous = -1;
            if (device >= 0 && cudaGetDevice(&previous) == cudaSuccess && previous != device &&
                cudaSetDevice(device) == cudaSuccess)
                _restore = previous;
        }

        ~DeviceGuard() noexcept
        {
            if (_restore >= 0) static_cast<void>(cudaSetDevice(_restore));
        }

        DeviceGuard(const DeviceGuard&) = delete;
        DeviceGuard& operator=(const DeviceGuard&) = delete;

    private:
        int _restore = -1;
    };
}
#endif

#pragma once

#ifdef PLAMATRIX_WITH_CUDA
#include <cublas_v2.h>
#include <cusolverDn.h>
#include "plamatrix/internal/core/api.h"

namespace plamatrix::internal::cuda
{
    enum class BlasMode { Host, Device, Pedantic };

    // An exclusive lease for one operation. Never hold a pool lock during a CUDA call.
    // Returning handles here avoids invoking CUDA from Windows thread-detach callbacks.
    class PLAMATRIX_API Handles
    {
    public:
        explicit Handles(BlasMode mode = BlasMode::Host);
        ~Handles() noexcept;
        Handles(const Handles&) = delete;
        Handles& operator=(const Handles&) = delete;
        cublasHandle_t blas(cudaStream_t stream);
        cusolverDnHandle_t solver(cudaStream_t stream = nullptr);

    private:
        struct Cache;
        Cache* _cache;
        BlasMode _mode;
        cublasHandle_t _blas = nullptr;
        cusolverDnHandle_t _solver = nullptr;
    };
}
#endif

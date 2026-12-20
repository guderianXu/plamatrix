#pragma once

#include <cstdint>
#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Snapshot for one CUDA Tensor context. Byte counts exclude borrowed memory and scratch workspaces.
    struct CudaMemoryStats
    {
        bool poolEnabled = false;
        std::uint64_t activeBytes = 0;
        std::uint64_t peakActiveBytes = 0;
        std::uint64_t cachedBytes = 0;
        std::uint64_t reservedBytes = 0;
        std::uint64_t allocations = 0;
        std::uint64_t cacheHits = 0;
        std::uint64_t evictions = 0;
        std::uint64_t trims = 0;
        std::uint64_t retries = 0;
        std::uint64_t lockContentions = 0;
        std::uint64_t lockWaitNanoseconds = 0;

        double cacheHitRate() const noexcept
        {
            return allocations ? static_cast<double>(cacheHits) / static_cast<double>(allocations) : 0.0;
        }
    };

    PLAMATRIX_API CudaMemoryStats cudaMemoryStats(Device device = Device(kCUDA));
    /// Release unused blocks of the private Tensor pool without invalidating live views.
    PLAMATRIX_API void trimCudaMemory(Device device = Device(kCUDA));
}

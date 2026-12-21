#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "plamatrix/internal/cuda/native.h"

#ifdef PLAMATRIX_WITH_CUDA
namespace plamatrix::internal::tensor
{
    class CudaReadyCache;
    // Private to one Tensor context; callers serialize access with Context::mutex.
    // Does not change the CUDA device's current pool.
    class PLAMATRIX_API CudaPool
    {
    public:
        // Smaller blocks use a separate admission quota within the same global limits.
        static constexpr std::size_t MIN_BLOCK_BYTES = 4096;
        static constexpr std::size_t MAX_SMALL_CACHED_BLOCKS = 32;
        static constexpr std::size_t MAX_BLOCK_BYTES = 16 * 1024 * 1024;
        static constexpr std::size_t MAX_CACHED_BYTES = 64 * 1024 * 1024;
        static constexpr std::size_t MAX_CACHED_BLOCKS = 256;
        explicit CudaPool(ExecutionContext& execution);
        ~CudaPool() noexcept;
        CudaPool(const CudaPool&) = delete;
        CudaPool& operator=(const CudaPool&) = delete;
        bool enabled() const noexcept;
        void* allocate(std::size_t requested, std::size_t* write_capacity = nullptr);
        std::size_t capacity(std::size_t bytes) const noexcept;
        void release(void* pointer, std::size_t bytes) noexcept;
        void read(void* target, const void* source, std::size_t bytes);
        void write(void* target, const void* source, std::size_t bytes);
        void copy(void* target, const void* source, std::size_t bytes);
        // Caller holds the context mutex. Live allocations are never invalidated.
        void trim();
        std::uint64_t reservedBytes() const;
        // Retained payload only; excludes active allocations, events and CUDA-pool reserved pages.
        std::size_t cachedBytes() const noexcept;
        std::uint64_t cacheHits() const noexcept { return _hits; }
        std::uint64_t trims() const noexcept { return _trims; }
        std::uint64_t retries() const noexcept { return _retries; }
        std::uint64_t evictions() const noexcept;

    private:
        ExecutionContext& _execution;
        int _device;
        bool _buckets = true, _defer = true;
        std::uint64_t _hits = 0, _trims = 0, _retries = 0;
        std::unique_ptr<CudaReadyCache> _cache;
#if CUDART_VERSION >= 11020
        cudaMemPool_t _pool = nullptr;
#endif
    };
}
#endif

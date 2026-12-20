#pragma once

#include <cstddef>
#include <map>
#include <mutex>
#include <vector>

#include "plamatrix/core/export.h"

namespace plamatrix::internal::tensor
{
    // Tensor-only aligned CPU cache. Live allocations are independent of the retained-byte limit.
    class PLAMATRIX_API CpuPool
    {
    public:
        static constexpr std::size_t MIN_BLOCK_BYTES = 4096;
        static constexpr std::size_t MAX_BLOCK_BYTES = 16 * 1024 * 1024;
        static constexpr std::size_t MAX_CACHED_BYTES = 64 * 1024 * 1024;

        CpuPool();
        ~CpuPool() noexcept;
        CpuPool(const CpuPool&) = delete;
        CpuPool& operator=(const CpuPool&) = delete;
        bool enabled() const noexcept
        {
            return _enabled;
        }
        void* allocate(std::size_t bytes);
        void release(void* pointer, std::size_t bytes) noexcept;
        // Frees only cached blocks; live Tensor owners/views remain valid.
        void trim();
        std::size_t cachedBytes() const;

    private:
        bool _enabled;
        mutable std::mutex _mutex;
        std::map<std::size_t, std::vector<void*>> _blocks;
        std::size_t _cached_bytes = 0;
    };
}

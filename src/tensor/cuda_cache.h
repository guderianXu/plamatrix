#pragma once

#include <map>
#include <unordered_map>
#include <vector>

#include "plamatrix/internal/tensor/cuda_pool.h"

namespace plamatrix::internal::tensor
{
    // All calls are serialized by the owning Tensor Context. Only completed blocks are returned.
    class CudaReadyCache
    {
    public:
        CudaReadyCache(cudaStream_t stream, bool cache_small) : _stream(stream), _cache_small(cache_small)
        {
        }
        ~CudaReadyCache() noexcept;
        void* take(std::size_t bytes);
        bool retain(void* pointer, std::size_t bytes);
        void forget(void* pointer) noexcept;
        void clear();
        std::uint64_t evictions() const noexcept { return _evictions; }
        std::size_t bytes() const noexcept
        {
            return _cached_bytes;
        }

    private:
        struct Block
        {
            cudaEvent_t event = nullptr;
            bool ready = true;
        };
        void evictLargest();
        cudaStream_t _stream;
        bool _cache_small;
        std::unordered_map<void*, Block> _blocks;
        std::map<std::size_t, std::vector<void*>> _free;
        std::uint64_t _evictions = 0;
        std::size_t _cached_bytes = 0;
        std::size_t _cached_blocks = 0;
        std::size_t _cached_small_blocks = 0;
    };
}

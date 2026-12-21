#include <algorithm>
#include <iterator>

#include "cuda_cache.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal::tensor
{
    CudaReadyCache::~CudaReadyCache() noexcept
    {
        try
        {
            clear();
        }
        catch (...)
        {
        }
        // Active blocks cannot outlive the owning Context; retain may also have failed mid-bookkeeping.
        for (const auto& item : _blocks)
            if (item.second.event) static_cast<void>(cudaEventDestroy(item.second.event));
    }

    void* CudaReadyCache::take(std::size_t bytes)
    {
        auto entry = _free.find(bytes);
        if (entry == _free.end()) return nullptr;
        auto& pointers = entry->second.pointers;
        for (std::size_t i = pointers.size(); i-- > 0;)
        {
            auto* pointer = pointers[i];
            auto& block = _blocks.at(pointer);
            if (!block.ready)
            {
                const auto status = cudaEventQuery(block.event);
                if (status == cudaErrorNotReady) continue;
                PLAMATRIX_CHECK_CUDA(status);
                block.ready = true;
            }
            pointers[i] = pointers.back();
            pointers.pop_back();
            if (pointers.empty()) _free.erase(entry);
            _cached_bytes -= bytes;
            --_cached_blocks;
            if (bytes < CudaPool::MIN_BLOCK_BYTES) --_cached_small_blocks;
            return pointer;
        }
        return nullptr;
    }

    bool CudaReadyCache::retain(void* pointer, std::size_t bytes)
    {
        if (bytes == 0 || bytes > CudaPool::MAX_BLOCK_BYTES) return false;
        const bool small = bytes < CudaPool::MIN_BLOCK_BYTES;
        // Tiny temporaries must not evict larger reusable allocations when either budget is full.
        if (small && (!_cache_small || _cached_small_blocks >= CudaPool::MAX_SMALL_CACHED_BLOCKS ||
            _cached_blocks >= CudaPool::MAX_CACHED_BLOCKS || bytes > CudaPool::MAX_CACHED_BYTES - _cached_bytes))
            return false;
        auto& block = _blocks.try_emplace(pointer).first->second;
        const auto status = cudaStreamQuery(_stream);
        if (status == cudaSuccess) block.ready = true;
        else
        {
            if (status != cudaErrorNotReady) PLAMATRIX_CHECK_CUDA(status);
            if (!block.event) PLAMATRIX_CHECK_CUDA(cudaEventCreateWithFlags(&block.event, cudaEventDisableTiming));
            PLAMATRIX_CHECK_CUDA(cudaEventRecord(block.event, _stream));
            block.ready = false;
        }
        while (_cached_blocks >= CudaPool::MAX_CACHED_BLOCKS ||
               bytes > CudaPool::MAX_CACHED_BYTES - _cached_bytes)
            evict(_cached_blocks >= CudaPool::MAX_CACHED_BLOCKS);
        auto entry = _free.try_emplace(bytes);
        try
        {
            entry.first->second.pointers.push_back(pointer);
            entry.first->second.age = ++_clock;
        }
        catch (...)
        {
            if (entry.second) _free.erase(entry.first);
            throw;
        }
        _cached_bytes += bytes;
        ++_cached_blocks;
        if (small) ++_cached_small_blocks;
        return true;
    }

    void CudaReadyCache::forget(void* pointer) noexcept
    {
        const auto entry = _blocks.find(pointer);
        if (entry == _blocks.end()) return;
        if (entry->second.event) static_cast<void>(cudaEventDestroy(entry->second.event));
        _blocks.erase(entry);
    }

    void CudaReadyCache::evict(bool oldest)
    {
        // Evicting the largest class under count pressure gradually pins the
        // cache to obsolete small sizes. Prefer stale bins in that case.
        auto entry = oldest ? std::min_element(_free.begin(), _free.end(), [](const auto& a, const auto& b)
            { return a.second.age < b.second.age; }) : std::prev(_free.end());
        auto* pointer = entry->second.pointers.back();
#if CUDART_VERSION >= 11020
        PLAMATRIX_CHECK_CUDA(cudaFreeAsync(pointer, _stream));
#else
        PLAMATRIX_CHECK_CUDA(cudaFree(pointer)); // Cache construction is disabled on older runtimes.
#endif
        ++_evictions;
        entry->second.pointers.pop_back();
        _cached_bytes -= entry->first;
        --_cached_blocks;
        if (entry->first < CudaPool::MIN_BLOCK_BYTES) --_cached_small_blocks;
        if (entry->second.pointers.empty()) _free.erase(entry);
        forget(pointer);
    }

    void CudaReadyCache::clear()
    {
        while (!_free.empty()) evict();
    }
}

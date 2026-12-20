#include <cstdlib>
#include <iterator>
#include <new>
#include <string>

#include "plamatrix/internal/core/allocator.h"
#include "plamatrix/internal/tensor/cpu_pool.h"

namespace plamatrix::internal::tensor
{
    CpuPool::CpuPool()
    {
        const auto* disabled = std::getenv("PLAMATRIX_TENSOR_DISABLE_CPU_POOL");
        _enabled = !(disabled && std::string(disabled) == "1");
    }

    CpuPool::~CpuPool() noexcept
    {
        // No remaining live Storage can refer to a pool whose owning Context is destroyed.
        for (auto& entry : _blocks)
            for (auto* pointer : entry.second)
                CpuAllocator<std::uint8_t>::deallocateNoThrow(static_cast<std::uint8_t*>(pointer));
    }

    void* CpuPool::allocate(std::size_t bytes)
    {
        if (bytes == 0) return nullptr;
        if (_enabled && bytes >= MIN_BLOCK_BYTES && bytes <= MAX_BLOCK_BYTES)
        {
            std::lock_guard<std::mutex> lock(_mutex);
            auto entry = _blocks.find(bytes);
            if (entry != _blocks.end())
            {
                auto& blocks = entry->second;
                auto* pointer = blocks.back();
                blocks.pop_back();
                if (blocks.empty()) _blocks.erase(entry);
                _cached_bytes -= bytes;
                return pointer;
            }
        }
        // Exact requests preserve convolution workspace budgets and avoid live-size inflation.
        try
        {
            return CpuAllocator<std::uint8_t>::allocate(bytes);
        }
        catch (const std::bad_alloc&)
        {
            if (!_enabled) throw;
            trim();
            return CpuAllocator<std::uint8_t>::allocate(bytes);
        }
    }

    void CpuPool::release(void* pointer, std::size_t bytes) noexcept
    {
        if (!pointer) return;
        if (_enabled && bytes >= MIN_BLOCK_BYTES && bytes <= MAX_BLOCK_BYTES)
        {
            try
            {
                std::lock_guard<std::mutex> lock(_mutex);
                while (bytes > MAX_CACHED_BYTES - _cached_bytes && !_blocks.empty())
                {
                    auto largest = std::prev(_blocks.end());
                    auto* old = largest->second.back();
                    largest->second.pop_back();
                    _cached_bytes -= largest->first;
                    if (largest->second.empty()) _blocks.erase(largest);
                    CpuAllocator<std::uint8_t>::deallocateNoThrow(static_cast<std::uint8_t*>(old));
                }
                if (bytes <= MAX_CACHED_BYTES - _cached_bytes)
                {
                    auto entry = _blocks.try_emplace(bytes);
                    try
                    {
                        entry.first->second.push_back(pointer);
                    }
                    catch (...)
                    {
                        if (entry.second) _blocks.erase(entry.first);
                        throw;
                    }
                    _cached_bytes += bytes;
                    return;
                }
            }
            catch (...) {} // Cache bookkeeping must not make Storage destruction throw.
        }
        CpuAllocator<std::uint8_t>::deallocateNoThrow(static_cast<std::uint8_t*>(pointer));
    }

    void CpuPool::trim()
    {
        std::lock_guard<std::mutex> lock(_mutex);
        for (auto& entry : _blocks)
        {
            for (auto* pointer : entry.second)
                CpuAllocator<std::uint8_t>::deallocateNoThrow(static_cast<std::uint8_t*>(pointer));
        }
        _blocks.clear();
        _cached_bytes = 0;
    }

    std::size_t CpuPool::cachedBytes() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        return _cached_bytes;
    }
}

#include "plamatrix/internal/cuda/device_guard.h"
#include <cstdlib>
#include <string>

#include "cuda_cache.h"

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/tensor/cuda_pool.h"

namespace plamatrix::internal::tensor
{
    CudaPool::CudaPool(ExecutionContext& execution)
        : _execution(execution), _device(static_cast<int>(execution.device().index))
    {
#if CUDART_VERSION >= 11020
        const auto enabled = [](const char* name)
        {
            const auto* value = std::getenv(name);
            return !value || std::string(value) != "1";
        };
        _defer = enabled("PLAMATRIX_TENSOR_SYNC_ALLOCATIONS");
        _buckets = enabled("PLAMATRIX_TENSOR_EXACT_CACHE");
        const auto* disabled = std::getenv("PLAMATRIX_TENSOR_DISABLE_CUDA_POOL");
        if (disabled && std::string(disabled) == "1") return;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
        int supported = 0;
        PLAMATRIX_CHECK_CUDA(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, _device));
        if (!supported) return;
        cudaMemPoolProps properties{};
        properties.allocType = cudaMemAllocationTypePinned;
        properties.location.type = cudaMemLocationTypeDevice;
        properties.location.id = _device;
        PLAMATRIX_CHECK_CUDA(cudaMemPoolCreate(&_pool, &properties));
        try
        {
            // A release threshold, not a limit on live Tensor memory. CUDA attempts to
            // return excess unused pages at synchronization points.
            std::uint64_t retained = 128 * 1024 * 1024;
            PLAMATRIX_CHECK_CUDA(cudaMemPoolSetAttribute(_pool, cudaMemPoolAttrReleaseThreshold, &retained));
            const auto* disabled_cache = std::getenv("PLAMATRIX_TENSOR_DISABLE_READY_CACHE");
            if (!(disabled_cache && std::string(disabled_cache) == "1"))
            {
                const auto* disabled_small = std::getenv("PLAMATRIX_TENSOR_DISABLE_SMALL_CACHE");
                const bool cache_small = !(disabled_small && std::string(disabled_small) == "1");
                _cache = std::make_unique<CudaReadyCache>(cuda::NativeAccess::stream(_execution), cache_small);
            }
        }
        catch (...)
        {
            static_cast<void>(cudaMemPoolDestroy(_pool));
            _pool = nullptr;
            throw;
        }
#endif
    }

    CudaPool::~CudaPool() noexcept
    {
#if CUDART_VERSION >= 11020
        if (!_pool) return;
        try
        {
            ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
            _execution.synchronize();
            _cache.reset();
            _execution.synchronize();
            PLAMATRIX_CHECK_CUDA(cudaMemPoolDestroy(_pool));
        }
        catch (...) {} // Destruction must remain noexcept after runtime/device failure.
#endif
    }

    bool CudaPool::enabled() const noexcept
    {
#if CUDART_VERSION >= 11020
        return _pool != nullptr;
#else
        return false;
#endif
    }

    std::size_t CudaPool::capacity(std::size_t bytes) const noexcept
    {
        // Eight size classes per octave. Never move tiny buffers into the large quota.
        if (!_buckets || !_cache || bytes < 64 || bytes > MAX_BLOCK_BYTES) return bytes;
        std::size_t quantum = 8;
        while (quantum < bytes / 16) quantum *= 2;
        const auto rounded = (bytes + quantum - 1) & ~(quantum - 1);
        return bytes < MIN_BLOCK_BYTES && rounded == MIN_BLOCK_BYTES ? bytes : rounded;
    }

    void* CudaPool::allocate(std::size_t requested, std::size_t* write_capacity)
    {
#if CUDART_VERSION >= 11020
        const auto bytes = write_capacity ? capacity(requested) : requested;
        if (write_capacity) *write_capacity = bytes;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
        if (_cache)
            if (auto* pointer = _cache->take(bytes))
            {
                ++_hits;
                return pointer;
            }
        void* pointer = nullptr;
        const auto stream = cuda::NativeAccess::stream(_execution);
        auto result = cudaMallocFromPoolAsync(&pointer, bytes, _pool, stream);
        if (result == cudaErrorMemoryAllocation && (cachedBytes() || bytes != requested))
        {
            // Padding must not make an otherwise viable allocation fail.
            static_cast<void>(cudaGetLastError());
            ++_retries;
            if (cachedBytes()) trim();
            if (write_capacity) *write_capacity = requested;
            result = cudaMallocFromPoolAsync(&pointer, requested, _pool, stream);
        }
        PLAMATRIX_CHECK_CUDA(result);
        if (write_capacity && _defer) return pointer;
        try
        {
            // empty()/data_ptr() keep their synchronous allocation semantics, including
            // consumers that pass the returned pointer to a different native stream.
            _execution.synchronize();
        }
        catch (...)
        {
            static_cast<void>(cudaFreeAsync(pointer, stream));
            throw;
        }
        return pointer;
#else
        throw std::runtime_error("CUDA stream-ordered pools require CUDA 11.2 or newer");
#endif
    }

    void CudaPool::release(void* pointer, std::size_t bytes) noexcept
    {
#if CUDART_VERSION >= 11020
        try
        {
            ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
            if (_cache)
            {
                try
                {
                    if (_cache->retain(pointer, bytes)) return;
                }
                catch (...) {} // Optional cache bookkeeping must not make Storage destruction throw.
                _cache->forget(pointer);
            }
            PLAMATRIX_CHECK_CUDA(cudaFreeAsync(pointer, cuda::NativeAccess::stream(_execution)));
        }
        catch (...) {}
#endif
    }

    void CudaPool::read(void* target, const void* source, std::size_t bytes)
    {
        ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
        PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToHost,
            cuda::NativeAccess::stream(_execution)));
        _execution.synchronize();
    }

    void CudaPool::write(void* target, const void* source, std::size_t bytes)
    {
        ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
        PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice,
            cuda::NativeAccess::stream(_execution)));
        _execution.synchronize();
    }

    void CudaPool::copy(void* target, const void* source, std::size_t bytes)
    {
        ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
        PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToDevice,
            cuda::NativeAccess::stream(_execution)));
        _execution.synchronize();
    }

    void CudaPool::trim()
    {
#if CUDART_VERSION >= 11020
        if (!_pool) return;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(_device);
        _execution.synchronize();
        if (_cache) _cache->clear();
        _execution.synchronize();
        PLAMATRIX_CHECK_CUDA(cudaMemPoolTrimTo(_pool, 0));
        ++_trims;
#endif
    }

    std::uint64_t CudaPool::reservedBytes() const
    {
        std::uint64_t bytes = 0;
#if CUDART_VERSION >= 11020
        if (_pool) PLAMATRIX_CHECK_CUDA(cudaMemPoolGetAttribute(_pool, cudaMemPoolAttrReservedMemCurrent, &bytes));
#endif
        return bytes;
    }

    std::uint64_t CudaPool::evictions() const noexcept
    {
        return _cache ? _cache->evictions() : 0;
    }

    std::size_t CudaPool::cachedBytes() const noexcept
    {
        return _cache ? _cache->bytes() : 0;
    }
}

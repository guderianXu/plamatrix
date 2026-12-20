#include "plamatrix/internal/cuda/handles.h"
#include "plamatrix/internal/cuda/device_guard.h"

#include <array>
#include <map>
#include <mutex>

namespace plamatrix::internal::cuda
{
    namespace
    {
        template <typename T> struct IdleHandles
        {
            std::array<T, 2> slots{};
            std::size_t size = 0;

            T take() noexcept { return size ? slots[--size] : nullptr; }

            void put(T& handle) noexcept
            {
                if (handle && size < slots.size())
                {
                    slots[size++] = handle;
                    handle = nullptr;
                }
            }
        };
    }

    struct Handles::Cache
    {
        explicit Cache(int index) : device(index) {}
        int device;
        std::mutex mutex;
        IdleHandles<cublasHandle_t> blas[3];
        IdleHandles<cusolverDnHandle_t> solver;

        ~Cache() noexcept
        {
            DeviceGuard guard(device, std::nothrow);
            for (auto& group : blas)
                while (auto handle = group.take()) static_cast<void>(cublasDestroy(handle));
            while (auto handle = solver.take()) static_cast<void>(cusolverDnDestroy(handle));
        }
    };

    Handles::Handles(BlasMode mode) : _mode(mode)
    {
        static std::mutex mutex;
        static std::map<int, Cache> caches;
        int device = -1;
        PLAMATRIX_CHECK_CUDA(cudaGetDevice(&device));
        std::lock_guard<std::mutex> lock(mutex);
        _cache = &caches.try_emplace(device, device).first->second;
    }

    Handles::~Handles() noexcept
    {
        {
            std::lock_guard<std::mutex> lock(_cache->mutex);
            _cache->blas[static_cast<int>(_mode)].put(_blas);
            _cache->solver.put(_solver);
        }
        if (_blas || _solver)
        {
            DeviceGuard guard(_cache->device, std::nothrow);
            if (_blas) static_cast<void>(cublasDestroy(_blas));
            if (_solver) static_cast<void>(cusolverDnDestroy(_solver));
        }
    }

    cublasHandle_t Handles::blas(cudaStream_t stream)
    {
        if (!_blas)
        {
            std::lock_guard<std::mutex> lock(_cache->mutex);
            _blas = _cache->blas[static_cast<int>(_mode)].take();
        }
        if (!_blas)
        {
            cublasHandle_t handle = nullptr;
            PLAMATRIX_CHECK_CUBLAS(cublasCreate(&handle));
            try
            {
                if (_mode == BlasMode::Device)
                    PLAMATRIX_CHECK_CUBLAS(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
                if (_mode == BlasMode::Pedantic)
                    PLAMATRIX_CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
            }
            catch (...)
            {
                static_cast<void>(cublasDestroy(handle));
                throw;
            }
            _blas = handle;
        }
        PLAMATRIX_CHECK_CUBLAS(cublasSetStream(_blas, stream));
        return _blas;
    }

    cusolverDnHandle_t Handles::solver(cudaStream_t stream)
    {
        if (!_solver)
        {
            std::lock_guard<std::mutex> lock(_cache->mutex);
            _solver = _cache->solver.take();
        }
        if (!_solver) PLAMATRIX_CHECK_CUSOLVER(cusolverDnCreate(&_solver));
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSetStream(_solver, stream));
        return _solver;
    }
}

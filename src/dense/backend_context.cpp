#include "backend_context.h"

#include <type_traits>
#ifdef PLAMATRIX_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

namespace plamatrix::internal::detail
{
    std::shared_ptr<ExecutionContext> sharedContext(Backend backend) noexcept
    {
        try
        {
#ifdef PLAMATRIX_WITH_OPENCL
            if (backend == Backend::OpenCl)
            {
                static const auto context = ExecutionContext::createShared({Backend::OpenCl, 0});
                return context;
            }
#endif
#ifdef PLAMATRIX_WITH_VULKAN
            if (backend == Backend::Vulkan)
            {
                static const auto context = ExecutionContext::createShared({Backend::Vulkan, 0});
                return context;
            }
#endif
        }
        catch (...)
        {
        }
        return {};
    }

    template <typename Scalar> bool backendAvailable(Backend backend) noexcept
    {
        if (backend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            int count = 0;
            return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
#else
            return false;
#endif
        }
        if (backend == Backend::OpenCl || backend == Backend::Vulkan)
        {
            const auto context = sharedContext(backend);
            if (!context)
            {
                return false;
            }
            if constexpr (std::is_same_v<Scalar, double>)
            {
                return backend == Backend::OpenCl && context->capabilities().float64;
            }
            return std::is_same_v<Scalar, float>;
        }
        return false;
    }

    [[noreturn]] void unavailable(Backend backend)
    {
        throw Error(ErrorCode::BackendUnavailable,
                    "Requested dense GPU backend is unavailable or lacks scalar support",
                    backend);
    }

    template bool backendAvailable<float>(Backend) noexcept;
    template bool backendAvailable<double>(Backend) noexcept;
} // namespace plamatrix::internal::detail

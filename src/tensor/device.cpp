#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/internal/tensor/cuda_pool.h"

#include <map>
#include <utility>

#include "plamatrix/internal/opencl/runtime.h"
#include "plamatrix/internal/vulkan/capabilities.h"

namespace plamatrix::internal::tensor
{
    void validateDtype(ScalarType dtype)
    {
        switch (dtype)
        {
        case kInt64: return;
        case kBool: return;
        case kUInt8: return;
        case kUInt16: return;
        case kInt32: return;
#ifdef PLAMATRIX_USE_FLOAT
        case kFloat32: return;
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        case kFloat64: return;
#endif
        default: throw std::invalid_argument("Tensor dtype is invalid or disabled in this build");
        }
    }

    std::size_t scalarBytes(ScalarType dtype)
    {
        validateDtype(dtype);
        if (dtype == kInt64) return sizeof(Index);
        if (dtype == kBool || dtype == kUInt8) return 1;
        if (dtype == kUInt16) return sizeof(std::uint16_t);
        if (dtype == kInt32) return sizeof(std::int32_t);
        return dtype == kFloat32 ? sizeof(float) : sizeof(double);
    }

    Backend backendFor(DeviceType type)
    {
        switch (type)
        {
        case kCPU: return Backend::Cpu;
        case kCUDA: return Backend::Cuda;
        case kOpenCL: return Backend::OpenCl;
        case kVulkan: return Backend::Vulkan;
        default: throw std::invalid_argument("Expected a concrete Tensor device");
        }
    }

    plamatrix::Device publicDevice(const ExecutionContext& context)
    {
        DeviceType type = kCPU;
        switch (context.backend())
        {
        case Backend::Cpu: type = kCPU; break;
        case Backend::Cuda: type = kCUDA; break;
        case Backend::OpenCl: type = kOpenCL; break;
        case Backend::Vulkan: type = kVulkan; break;
        }
        return plamatrix::Device(type, static_cast<int>(context.device().index));
    }

    namespace
    {
        std::shared_ptr<Context> concreteContext(plamatrix::Device device, ScalarType dtype)
        {
            static std::mutex mutex;
            static std::map<std::pair<DeviceType, int>, std::shared_ptr<Context>> contexts;
            if (device.index() < 0) throw std::invalid_argument("Tensor device index must be nonnegative");
            std::lock_guard<std::mutex> lock(mutex);
            const auto key = std::make_pair(device.type(), device.index());
            auto found = contexts.find(key);
            if (found == contexts.end())
            {
                auto context = std::make_shared<Context>();
                context->execution = ExecutionContext::createShared(
                    {backendFor(device.type()), static_cast<std::size_t>(device.index())});
                found = contexts.emplace(key, std::move(context)).first;
            }
            const auto& capabilities = found->second->execution->capabilities();
            if ((dtype == kFloat32 || dtype == kFloat64) &&
                !(dtype == kFloat32 ? capabilities.float32 : capabilities.float64))
                throw Error(ErrorCode::UnsupportedOperation, "Tensor device does not support requested dtype",
                            backendFor(device.type()));
            return found->second;
        }

        std::size_t candidateCount(DeviceType type)
        {
            if (type == kCPU) return 1;
#ifdef PLAMATRIX_WITH_CUDA
            if (type == kCUDA)
            {
                int count = 0;
                if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
                return static_cast<std::size_t>(count);
            }
#endif
            if (type == kOpenCL) return opencl::enumerateOpenClGpuDevices().size();
            if (type == kVulkan) return vulkan::enumerateVulkanDevices().size();
            return 0;
        }
    }

    std::shared_ptr<Context> contextFor(plamatrix::Device device, ScalarType dtype)
    {
        validateDtype(dtype);
        if (device.type() != kAuto) return concreteContext(device, dtype);
        if (device.index() != 0) throw std::invalid_argument("Auto device does not accept a device index");
        static std::mutex selection_mutex;
        static std::map<ScalarType, std::shared_ptr<Context>> selections;
        std::lock_guard<std::mutex> selection_lock(selection_mutex);
        const auto cached = selections.find(dtype);
        if (cached != selections.end()) return cached->second;
        // Only capability/initialization failures are fallback conditions. Allocation and
        // numerical failures after selection propagate to the caller.
        for (const auto type : {kCUDA, kOpenCL, kVulkan, kCPU})
        {
            std::size_t count = 0;
            try { count = candidateCount(type); }
            catch (const std::runtime_error&) { continue; }
            for (std::size_t index = 0; index < count; ++index)
            {
                try
                {
                    auto context = concreteContext(plamatrix::Device(type, static_cast<int>(index)), dtype);
                    selections.emplace(dtype, context);
                    return context;
                }
                catch (const std::runtime_error&) { /* Try the next device/backend. */ }
            }
        }
        throw Error(ErrorCode::BackendUnavailable, "No usable Tensor device");
    }
}

namespace plamatrix::v1
{
    CudaMemoryStats cudaMemoryStats(Device device)
    {
        if (!device.is_cuda()) throw std::invalid_argument("Expected a CUDA device");
        auto context = internal::tensor::contextFor(device, kInt64);
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        auto stats = context->stats;
#ifdef PLAMATRIX_WITH_CUDA
        if (const auto& pool = context->cuda_pool)
        {
            stats.poolEnabled = pool->enabled();
            stats.cachedBytes = pool->cachedBytes();
            stats.reservedBytes = pool->reservedBytes();
            stats.cacheHits = pool->cacheHits();
            stats.evictions = pool->evictions();
            stats.trims = pool->trims();
            stats.retries = pool->retries();
        }
#endif
        return stats;
    }

    void trimCudaMemory(Device device)
    {
        if (!device.is_cuda()) throw std::invalid_argument("Expected a CUDA device");
        auto context = internal::tensor::contextFor(device, kInt64);
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
#ifdef PLAMATRIX_WITH_CUDA
        if (context->cuda_pool) context->cuda_pool->trim();
#endif
    }

    Device defaultDevice(ScalarType dtype)
    {
        return internal::tensor::publicDevice(*internal::tensor::contextFor(Device(kAuto), dtype)->execution);
    }

    bool isAvailable(Device device, ScalarType dtype)
    {
        try { static_cast<void>(internal::tensor::contextFor(device, dtype)); return true; }
        catch (const std::runtime_error&) { return false; }
        catch (const std::invalid_argument&) { return false; }
    }
}

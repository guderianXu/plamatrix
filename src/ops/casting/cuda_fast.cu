#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <type_traits>

#include "casting.h"
#include "../elementwise/algorithm.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/reduction.h"

namespace plamatrix::internal::casting
{
    namespace
    {
        template <bool Linear>
        __device__ Index address(const Index* metadata, int slot, Index i)
        {
            if constexpr (Linear) return i;
            else return tensorops::offset(metadata, slot, i);
        }

        template <typename Source, typename Target>
        __device__ Target castValue(Source value)
        {
            if constexpr (std::is_floating_point_v<Source> &&
                          (std::is_same_v<Target, std::uint8_t> || std::is_same_v<Target, std::uint16_t>))
                return static_cast<Target>(static_cast<Index>(value));
            else return static_cast<Target>(value);
        }

        template <typename Source, typename Target, bool Linear>
        __global__ void convertFresh(const Source* source, Target* target, const Index* metadata,
                                    Index count, Source limit, int* invalid, int* mapped)
        {
            bool bad = false;
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const auto value = source[address<Linear>(metadata, 0, i)];
                // Ordered comparisons also reject NaN and both infinities. Both bounds are
                // exact powers of two in Source, avoiding Float32 promotion to FP64.
                const bool valid = value >= -limit && value < limit;
                bad = bad || !valid;
                // Never cast a nonfinite/out-of-range value. This allocation is unexposed and
                // discarded on any error, so valid lanes may write before other lanes validate.
                if (valid) target[address<Linear>(metadata, 3, i)] = castValue<Source, Target>(value);
            }
            const auto block_invalid = __syncthreads_or(bad);
            if (threadIdx.x == 0 && block_invalid)
            {
                if (mapped)
                {
                    mapped[blockIdx.x] = 1;
                    __threadfence_system();
                }
                else atomicExch(invalid, 1);
            }
        }

        template <typename Source, bool Linear>
        __global__ void validate(const Source* source, const Index* metadata, Index count, Source limit,
                                int* invalid, int* mapped)
        {
            bool bad = false;
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const auto value = source[address<Linear>(metadata, 0, i)];
                bad = bad || !(value >= -limit && value < limit);
            }
            const auto block_invalid = __syncthreads_or(bad);
            if (threadIdx.x == 0 && block_invalid)
            {
                atomicExch(invalid, 1);
                if (mapped)
                {
                    // Each block has its own host word; atomics only address device memory.
                    mapped[blockIdx.x] = 1;
                    __threadfence_system();
                }
            }
        }

        template <typename Source, typename Target, bool Linear>
        __global__ void convert(const Source* source, Target* target, const Index* metadata,
                               Index count, const int* invalid)
        {
            // Stream order guarantees all validation blocks finished before any target write.
            if (invalid && *invalid) return;
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const auto value = source[address<Linear>(metadata, 0, i)];
                target[address<Linear>(metadata, 3, i)] = castValue<Source, Target>(value);
            }
        }

        template <typename Source, typename Target, bool Linear>
        void launch(tensorops::Task& task, const Index* metadata, cudaStream_t stream,
                    unsigned groups, int* invalid, int* mapped, bool fresh)
        {
            const Source* source;
            Target* target;
            if constexpr (Linear)
            {
                source = task.a.data_ptr<Source>();
                target = task.out.data_ptr<Target>();
            }
            else
            {
                source = static_cast<const Source*>(tensor::Access::storage(task.a).pointer());
                target = static_cast<Target*>(tensor::Access::storage(task.out).pointer());
            }
            if constexpr (std::is_floating_point_v<Source> && std::is_integral_v<Target> &&
                          !std::is_same_v<Target, bool>)
            {
                if (fresh)
                {
                    const Source limit = static_cast<Source>(std::is_same_v<Target, std::int32_t> ?
                        2147483648.0 : 9223372036854775808.0);
                    convertFresh<Source, Target, Linear><<<groups, 256, 0, stream>>>(
                        source, target, metadata, task.parameters.count, limit, invalid, mapped);
                    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                    return;
                }
            }
            convert<Source, Target, Linear><<<groups, 256, 0, stream>>>(
                source, target, metadata, task.parameters.count, invalid);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }

        template <typename Source, bool Linear>
        void execute(tensorops::Task& task, const Index* metadata, cudaStream_t stream, unsigned groups,
                     int* invalid, int* mapped, bool fresh)
        {
            if constexpr (std::is_floating_point_v<Source>)
            {
                if (invalid && !fresh)
                {
                    const auto* source = Linear ? task.a.data_ptr<Source>() :
                        static_cast<const Source*>(tensor::Access::storage(task.a).pointer());
                    const Source limit = static_cast<Source>(task.out.dtype() == kInt32 ?
                        2147483648.0 : 9223372036854775808.0);
                    validate<Source, Linear><<<groups, 256, 0, stream>>>(
                        source, metadata, task.parameters.count, limit, invalid, mapped);
                    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                }
            }
            switch (task.out.dtype())
            {
            case kFloat32: launch<Source, float, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kFloat64: launch<Source, double, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kInt64: launch<Source, Index, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kInt32: launch<Source, std::int32_t, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kUInt8: launch<Source, std::uint8_t, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kUInt16: launch<Source, std::uint16_t, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kBool: launch<Source, bool, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            }
        }

        template <bool Linear>
        void dispatch(tensorops::Task& task, const Index* metadata, cudaStream_t stream,
                      unsigned groups, int* invalid, int* mapped, bool fresh)
        {
            switch (task.a.dtype())
            {
            case kFloat32: execute<float, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kFloat64: execute<double, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kInt64: execute<Index, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kInt32: execute<std::int32_t, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kUInt8: execute<std::uint8_t, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kUInt16: execute<std::uint16_t, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            case kBool: execute<bool, Linear>(task, metadata, stream, groups, invalid, mapped, fresh); break;
            }
        }
    }

    bool fastCuda(tensorops::Task& task, TargetState target_state)
    {
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_FAST_CAST");
            return value && std::string(value) == "1";
        }();
        if (disabled) return false;
        static const bool fresh_disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_FRESH_CAST");
            return value && std::string(value) == "1";
        }();
        auto& owner = *tensor::Access::storage(task.out).context;
        // casting::copy owns owner.mutex through launch, synchronization and status inspection.
        ::plamatrix::internal::cuda::DeviceGuard device_guard(task.out.device().index());
        const auto stream = cuda::NativeAccess::stream(*owner.execution);
        const auto groups = static_cast<unsigned>(std::min<Index>(
            (task.parameters.count - 1) / 256 + 1, tensor::CUDA_INDEX_STATUS_GROUPS));
        // Matching dense permutations can traverse physical storage, including offset views.
        const bool linear = (task.a.is_contiguous() && task.out.is_contiguous()) ||
            (task.a.strides() == task.out.strides() &&
             tensor::nonOverlapping(task.out.sizes(), task.out.strides(), true));
        ReductionWorkspace overflow;
        const auto* metadata = linear ? nullptr : tensorops::cudaMetadata(task, overflow, stream);
        const bool checked = tensorops::floating(task.a.dtype()) &&
            !tensorops::floating(task.out.dtype()) && task.out.dtype() != kBool;
        const bool fresh = checked && target_state == TargetState::Fresh && !fresh_disabled;
        int* invalid = nullptr;
        int* mapped = nullptr;
        if (checked)
        {
            mapped = tensor::indexStatusMapped(owner);
            if (mapped) std::fill_n(owner.index_host_status.get(), groups, 0);
            if (!fresh || !mapped)
            {
                if (!owner.index_status) owner.index_status = std::make_shared<ReductionWorkspace>();
                owner.index_status->reserveBytes(sizeof(int));
                invalid = static_cast<int*>(owner.index_status->data());
                PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
            }
        }
        if (linear) dispatch<true>(task, metadata, stream, groups, invalid, mapped, fresh);
        else dispatch<false>(task, metadata, stream, groups, invalid, mapped, fresh);
        int status = 0;
        if (checked && !mapped)
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(&status, invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
        overflow.closeAsyncAllocation();
        owner.execution->synchronize();
        if (mapped)
            for (unsigned group = 0; group < groups; ++group) status |= owner.index_host_status.get()[group];
        if (status) throw std::out_of_range("Tensor floating value is outside the target conversion range");
        return true;
    }
}

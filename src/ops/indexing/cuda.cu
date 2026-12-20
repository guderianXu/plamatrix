#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <string>

#include "cuda_histogram.cuh"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/reduction.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        __global__ void checkIndices(const Index* values, Index count, Index limit, int* invalid,
                                     bool mapped, int* device_invalid, int invalid_value = 1)
        {
            __shared__ int block_invalid;
            if (threadIdx.x == 0) block_invalid = 0;
            __syncthreads();
            bool bad = false;
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
                bad = bad || values[i] < 0 || values[i] >= limit;
            const auto ballot = __ballot_sync(0xffffffffu, bad);
            if (threadIdx.x % 32 == 0 && ballot) atomicExch(&block_invalid, 1);
            __syncthreads();
            if (threadIdx.x == 0 && block_invalid)
            {
                if (mapped && device_invalid) atomicExch(device_invalid, invalid_value);
                if (mapped)
                {
                    invalid[blockIdx.x] = 1;
                    __threadfence_system();
                }
                else atomicExch(invalid, invalid_value);
            }
        }

        bool directScatter(const Tensor& destination, const Tensor& index, const Tensor& source)
        {
            static const bool disabled = []
            {
                const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_DIRECT_SCATTER");
                return value && std::string(value) == "1";
            }();
            if (disabled || !index.is_contiguous()) return false;
            const auto& target = tensor::Access::storage(destination);
            const auto& indices = tensor::Access::storage(index);
            const auto& input = tensor::Access::storage(source);
            // Only distinct owned allocations prove disjointness; borrowed wrappers may overlap.
            return !target.borrowed && !indices.borrowed && !input.borrowed &&
                &target != &indices && &target != &input;
        }

        int* scatterStatus(tensor::Context& owner, cudaStream_t stream, bool direct, int& invalid_value)
        {
            static const bool disabled = []
            {
                const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_SCATTER_EPOCH");
                return value && std::string(value) == "1";
            }();
            const bool use_epoch = direct && !disabled;
            auto& workspace = use_epoch ? owner.scatter_status : owner.index_status;
            if (!workspace) workspace = std::make_shared<ReductionWorkspace>();
            workspace->reserveBytes(sizeof(int));
            auto* status = static_cast<int*>(workspace->data());
            if (!use_epoch)
            {
                PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(status, 0, sizeof(int), stream));
                invalid_value = 1;
                return status;
            }
            auto& epoch = owner.scatter_status_epoch;
            if (epoch == 0 || epoch == std::numeric_limits<int>::max())
            {
                // Only commit the new host epoch after the reset has been accepted on this stream.
                PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(status, 0, sizeof(int), stream));
                epoch = 2;
            }
            else ++epoch;
            // Never reuse this epoch after a later failure: a queued check may still publish it.
            invalid_value = epoch;
            return status;
        }


    }

    void checkIndicesCuda(const Tensor& index, Index limit)
    {
        auto& context = *tensor::Access::storage(index).context;
        auto lock = context.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(index.device().index());
        const auto dense = index.contiguous();
        const auto stream = cuda::NativeAccess::stream(*context.execution);
        auto* status = tensor::indexStatusMapped(context);
        const bool mapped = status != nullptr;
        const auto groups = static_cast<unsigned>(std::min<Index>((index.numel() - 1) / 256 + 1,
                                                                 tensor::CUDA_INDEX_STATUS_GROUPS));
        int invalid = 0;
        if (mapped)
            std::fill_n(context.index_host_status.get(), groups, 0);
        else
        {
            if (!context.index_status) context.index_status = std::make_shared<ReductionWorkspace>();
            context.index_status->reserveBytes(sizeof(int));
            status = static_cast<int*>(context.index_status->data());
            PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(status, 0, sizeof(int), stream));
        }
        checkIndices<<<groups, 256, 0, stream>>>(dense.data_ptr<Index>(), dense.numel(), limit, status, mapped, nullptr);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        if (!mapped)
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(&invalid, status, sizeof(int), cudaMemcpyDeviceToHost, stream));
        context.execution->synchronize();
        if (mapped)
            for (unsigned group = 0; group < groups; ++group) invalid |= context.index_host_status.get()[group];
        if (invalid) throw std::out_of_range("Tensor index exceeds source axis");
    }

    bool scatterCuda(Task& t, const Index* metadata, cudaStream_t stream)
    {
        if (t.parameters.kind != Kind::Scatter || t.out.size(t.parameters.args[0]) > 256) return false;
        switch (t.a.dtype())
        {
        case kFloat32: scatter_detail::scatter<float>(t, metadata, stream); break;
        case kFloat64: scatter_detail::scatter<double>(t, metadata, stream); break;
        case kInt64: scatter_detail::scatter<Index>(t, metadata, stream); break;
        case kInt32: scatter_detail::scatter<std::int32_t>(t, metadata, stream); break;
        case kUInt8: scatter_detail::scatter<std::uint8_t>(t, metadata, stream); break;
        case kUInt16: scatter_detail::scatter<std::uint16_t>(t, metadata, stream); break;
        case kBool: scatter_detail::scatter<bool>(t, metadata, stream); break;
        }
        return true;
    }

    bool scatterCheckedCuda(Tensor& destination, const Tensor& index, const Tensor& source, Index axis)
    {
        if (!destination.is_cuda() || index.device() != destination.device() || index.dtype() != kInt64 ||
            source.dtype() != destination.dtype() || source.dim() != destination.dim() ||
            index.dim() != destination.dim() || destination.size(axis) == 0 || destination.size(axis) > 256)
            return false;
        for (Index d = 0; d < destination.dim(); ++d)
            if (index.size(d) > source.size(d) || (d != axis && index.size(d) > destination.size(d))) return false;
        static const bool fast_frontend = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_SCATTER_FRONTEND");
            return !value || std::string(value) != "1";
        }();
        if ((!fast_frontend || !destination.is_contiguous()) &&
            !tensor::nonOverlapping(destination.sizes(), destination.strides())) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_FUSED_SCATTER");
            return value && std::string(value) == "1";
        }();
        if (disabled) return false;

        auto& owner = *tensor::Access::storage(destination).context;
        auto lock = owner.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(destination.device().index());
        const bool direct = directScatter(destination, index, source);
        const bool dense = direct && scatter_detail::denseRows(source, index, destination, axis);
        Tensor owned_result;
        if (!direct) owned_result = empty(destination.sizes(), destination.options());
        else if (!fast_frontend) owned_result = destination;
        const Tensor& result = direct && fast_frontend ? destination : owned_result;
        auto t = dense && fast_frontend ? Task{source, index, destination, result} :
            task(source, index, destination, result);
        t.parameters.count = result.numel();
        t.parameters.kind = Kind::Scatter;
        t.parameters.args[0] = axis;
        t.parameters.args[1] = index.size(axis);
        if (!dense || !fast_frontend)
            t.metadata.insert(t.metadata.end(), index.sizes().begin(), index.sizes().end());
        const auto stream = cuda::NativeAccess::stream(*owner.execution);
        const auto lanes = result.numel() / result.size(axis);
        const auto blocks = direct ? (index.numel() - 1) / 256 + 1 : (lanes - 1) / 4 + 1;
        const auto groups = static_cast<unsigned>(std::min<Index>(blocks,
                                                                 tensor::CUDA_INDEX_STATUS_GROUPS));
        auto* mapped = tensor::indexStatusMapped(owner);
        if (mapped) std::fill_n(owner.index_host_status.get(), groups, 0);
        int invalid_value = 1;
        auto* invalid = scatterStatus(owner, stream, direct, invalid_value);
        ReductionWorkspace overflow;
        const auto* metadata = dense ? nullptr : cudaMetadata(t, overflow, stream);
        int status = 0;
        try
        {
            if (direct)
            {
                checkIndices<<<groups, 256, 0, stream>>>(index.data_ptr<Index>(), index.numel(), result.size(axis),
                    mapped ? mapped : invalid, mapped != nullptr, invalid, invalid_value);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
            switch (source.dtype())
            {
            case kFloat32:
                scatter_detail::checkedScatter<float>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            case kFloat64:
                scatter_detail::checkedScatter<double>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            case kInt64:
                scatter_detail::checkedScatter<Index>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            case kInt32:
                scatter_detail::checkedScatter<std::int32_t>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            case kUInt8:
                scatter_detail::checkedScatter<std::uint8_t>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            case kUInt16:
                scatter_detail::checkedScatter<std::uint16_t>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            case kBool:
                scatter_detail::checkedScatter<bool>(t, metadata, stream, groups,
                    invalid, mapped, direct, invalid_value);
                break;
            }
            if (!mapped)
            {
                PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(&status, invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
            }
            overflow.closeAsyncAllocation();
            owner.execution->synchronize();
        }
        catch (...)
        {
            // Drain submitted checks before another call can reset their mapped host slots.
            owner.execution->synchronize();
            throw;
        }
        if (mapped)
            for (unsigned group = 0; group < groups; ++group) status |= owner.index_host_status.get()[group];
        else status = status == invalid_value;
        if (status) throw std::out_of_range("Tensor index exceeds source axis");
        return true;
    }
}

#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>

#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/reduction.h"
#include "gather.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        template <typename Scalar, bool Selection, bool LastAxis, bool Checked>
        __global__ void gather(const Scalar* input, const Index* index, Scalar* output, GatherPlan plan, Index count,
                               int* invalid, bool mapped)
        {
            __shared__ int block_invalid;
            if constexpr (Checked)
            {
                if (threadIdx.x == 0) block_invalid = 0;
                __syncthreads();
            }
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const Index block = LastAxis ? i : i / plan.inner;
                const Index row = block / plan.output_axis;
                const Index position = Selection ? index[(block % plan.output_axis) * plan.index_stride] : index[i];
                if constexpr (Checked)
                {
                    if (static_cast<std::uint64_t>(position) >= static_cast<std::uint64_t>(plan.input_axis))
                    {
                        atomicExch(&block_invalid, 1);
                        continue; // Never issue a source load through an invalid index.
                    }
                }
                const Index lane = LastAxis ? 0 : i % plan.inner;
                output[i] = input[(row * plan.input_axis + position) * plan.inner + lane];
            }
            if constexpr (Checked)
            {
                __syncthreads();
                if (threadIdx.x == 0 && block_invalid)
                {
                    if (mapped)
                    {
                        invalid[blockIdx.x] = 1; // One writer per naturally aligned host word; no host atomics.
                        __threadfence_system();
                    }
                    else atomicExch(invalid, 1);
                }
            }
        }

        template <typename Scalar, bool Checked>
        void launch(Task& task, GatherPlan plan, cudaStream_t stream, int* invalid, bool mapped)
        {
            const auto limit = Checked ? tensor::CUDA_INDEX_STATUS_GROUPS : 65535u;
            const auto groups = static_cast<unsigned>(std::min<Index>((task.parameters.count - 1) / 256 + 1, limit));
            const auto* input = task.a.data_ptr<Scalar>();
            const auto* index = task.b.data_ptr<Index>();
            auto* output = task.out.data_ptr<Scalar>();
#define PM_GATHER_LAUNCH(Select, Last) gather<Scalar, Select, Last, Checked><<<groups, 256, 0, stream>>>( \
            input, index, output, plan, task.parameters.count, invalid, mapped)
            if (plan.selection)
            {
                if (plan.inner == 1)
                {
                    PM_GATHER_LAUNCH(true, true);
                }
                else
                {
                    PM_GATHER_LAUNCH(true, false);
                }
            }
            else
            {
                if (plan.inner == 1)
                {
                    PM_GATHER_LAUNCH(false, true);
                }
                else
                {
                    PM_GATHER_LAUNCH(false, false);
                }
            }
#undef PM_GATHER_LAUNCH
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }

        template <bool Checked>
        void dispatch(Task& task, GatherPlan plan, cudaStream_t stream, int* invalid = nullptr, bool mapped = false)
        {
            switch (task.a.dtype())
            {
            case kFloat32: launch<float, Checked>(task, plan, stream, invalid, mapped); break;
            case kFloat64: launch<double, Checked>(task, plan, stream, invalid, mapped); break;
            case kInt64: launch<Index, Checked>(task, plan, stream, invalid, mapped); break;
            case kInt32: launch<std::int32_t, Checked>(task, plan, stream, invalid, mapped); break;
            case kUInt8: launch<std::uint8_t, Checked>(task, plan, stream, invalid, mapped); break;
            case kUInt16: launch<std::uint16_t, Checked>(task, plan, stream, invalid, mapped); break;
            case kBool: launch<bool, Checked>(task, plan, stream, invalid, mapped); break;
            }
        }
    }

    bool gatherCuda(Task& task, cudaStream_t stream)
    {
        GatherPlan plan;
        if (!gatherPlan(task, plan)) return false;
        dispatch<false>(task, plan, stream);
        return true;
    }

    bool gatherCheckedCuda(const Tensor& input, const Tensor& index, Index axis, bool selection, Tensor& output)
    {
        if (!input.is_cuda() || index.device() != input.device() || index.dtype() != kInt64 ||
            !input.is_contiguous() || index.numel() == 0 || input.size(axis) == 0) return false;
        auto shape = input.sizes();
        if (selection)
            shape[axis] = index.numel();
        else
        {
            if (!index.is_contiguous() || index.dim() != input.dim()) return false;
            shape = index.sizes();
            for (Index d = 0; d < input.dim(); ++d)
                if (d != axis && shape[d] != input.size(d)) return false;
        }
        // A zero output can leave index entries unvisited; retain the ordinary validation in that case.
        if (tensor::checkedProduct(shape) == 0) return false;
        auto& owner = *tensor::Access::storage(input).context;
        auto lock = owner.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
        auto result = empty(shape, input.options());
        Task task{input, index, input, result};
        task.parameters.kind = Kind::Gather;
        task.parameters.count = result.numel();
        task.parameters.args[0] = axis;
        task.parameters.args[1] = selection;
        GatherPlan plan;
        if (!gatherPlan(task, plan)) throw std::logic_error("Invalid checked CUDA gather plan");
        const auto stream = internal::cuda::NativeAccess::stream(*owner.execution);
        auto* invalid = tensor::indexStatusMapped(owner);
        const bool mapped = invalid != nullptr;
        const auto groups = static_cast<unsigned>(std::min<Index>((task.parameters.count - 1) / 256 + 1,
                                                                 tensor::CUDA_INDEX_STATUS_GROUPS));
        int status = 0;
        if (mapped)
            std::fill_n(owner.index_host_status.get(), groups, 0);
        else
        {
            if (!owner.index_status) owner.index_status = std::make_shared<ReductionWorkspace>();
            owner.index_status->reserveBytes(sizeof(int));
            invalid = static_cast<int*>(owner.index_status->data());
            PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
        }
        dispatch<true>(task, plan, stream, invalid, mapped);
        if (!mapped)
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(&status, invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
        owner.execution->synchronize();
        if (mapped)
            for (unsigned group = 0; group < groups; ++group) status |= owner.index_host_status.get()[group];
        if (status) throw std::out_of_range("Tensor index exceeds source axis");
        output = std::move(result);
        return true;
    }
}

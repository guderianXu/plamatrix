#include "plamatrix/internal/cuda/device_guard.h"
#include <cstdlib>
#include <cstring>

#include "linear.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/reduction.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        struct InlineMetadata
        {
            Index values[64]{};
        };
        __device__ const Index* metadataPointer(const InlineMetadata& metadata)
        {
            return metadata.values;
        }
        __device__ const Index* metadataPointer(const Index* metadata)
        {
            return metadata;
        }

        bool inlineMetadataEnabled()
        {
            static const bool enabled = []
            {
                const auto* disabled = std::getenv("PLAMATRIX_TENSOR_DISABLE_INLINE_METADATA");
                return !disabled || std::strcmp(disabled, "1") != 0;
            }();
            return enabled;
        }
        template <typename T, Op Operation>
        __global__ void linearKernel(const T* a, const T* b, const bool* c, T* out, LinearPlan plan, Index count)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
                linearPoint<T, Operation>(a, b, c, out, plan, i);
        }
        template <typename T> void linear(Task& t, LinearPlan plan, cudaStream_t stream)
        {
            const auto groups = static_cast<unsigned>(std::min<Index>((t.parameters.count - 1) / 256 + 1, 65535));
            const auto* c = static_cast<const bool*>(tensor::Access::storage(t.c).pointer()) + tensor::Access::offset(t.c);
            auto* out = static_cast<T*>(tensor::Access::storage(t.out).pointer()) + tensor::Access::offset(t.out);
            switch (static_cast<Op>(t.parameters.op))
            {
#define PM_LINEAR_CASE(Name) case Op::Name: \
                linearKernel<T, Op::Name><<<groups, 256, 0, stream>>>(t.a.data_ptr<T>(), t.b.data_ptr<T>(), \
                    c, out, plan, t.parameters.count); break;
                PM_LINEAR_OPERATIONS(PM_LINEAR_CASE)
#undef PM_LINEAR_CASE
            }
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
        template <typename T, typename Metadata>
        __global__ void kernel(T* a, const T* b, const unsigned char* c, T* out, unsigned char* aux,
                              const Index* indices, Metadata metadata, Parameters p)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < p.count; i += static_cast<Index>(gridDim.x) * blockDim.x)
                point(a, b, c, out, aux, indices, metadataPointer(metadata), p, i);
        }
        template <typename T, typename Metadata> void execute(Task& t, Metadata metadata, cudaStream_t stream)
        {
            const auto raw = [](const Tensor& x) { return tensor::Access::storage(x).pointer(); };
            const auto groups = static_cast<unsigned>(std::min<Index>((t.parameters.count - 1) / 256 + 1, 65535));
            kernel<<<groups, 256, 0, stream>>>(static_cast<T*>(raw(t.a)), static_cast<const T*>(raw(t.b)),
                static_cast<const unsigned char*>(raw(t.c)), static_cast<T*>(raw(t.out)),
                t.aux.defined() ? static_cast<unsigned char*>(raw(t.aux)) : nullptr,
                static_cast<const Index*>(raw(t.b)), metadata, t.parameters);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
        template <typename Metadata> void dispatch(Task& t, Metadata metadata, cudaStream_t stream)
        {
            switch (t.a.dtype())
            {
            case kFloat32: execute<float>(t, metadata, stream); break;
            case kFloat64: execute<double>(t, metadata, stream); break;
            case kInt64: execute<Index>(t, metadata, stream); break;
            case kInt32: execute<std::int32_t>(t, metadata, stream); break;
            case kUInt8: execute<std::uint8_t>(t, metadata, stream); break;
            case kUInt16: execute<std::uint16_t>(t, metadata, stream); break;
            case kBool: execute<bool>(t, metadata, stream); break;
            }
        }
    }
    void cuda(Task& t)
    {
        auto& context = *tensor::Access::storage(t.out).context->execution;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(t.out.device().index());
        const auto stream = internal::cuda::NativeAccess::stream(context);
        if (t.parameters.kind == Kind::Reduce)
        {
            reduceCuda(t, stream);
            context.synchronize();
            return;
        }
        LinearPlan plan;
        if (linearPlan(t, plan))
        {
            switch (t.a.dtype())
            {
            case kFloat32: linear<float>(t, plan, stream); break;
            case kFloat64: linear<double>(t, plan, stream); break;
            case kInt64: linear<Index>(t, plan, stream); break;
            case kInt32: linear<std::int32_t>(t, plan, stream); break;
            case kUInt8: linear<std::uint8_t>(t, plan, stream); break;
            case kUInt16: linear<std::uint16_t>(t, plan, stream); break;
            case kBool: linear<bool>(t, plan, stream); break;
            }
            context.synchronize();
            return;
        }
        if (gatherCuda(t, stream))
        {
            context.synchronize();
            return;
        }
        ReductionWorkspace overflow;
        if (t.parameters.kind == Kind::Scatter)
        {
            const auto* metadata = cudaMetadata(t, overflow, stream);
            // The small-bin kernel declines larger histograms; retain the general executor.
            if (!scatterCuda(t, metadata, stream)) dispatch(t, metadata, stream);
            overflow.closeAsyncAllocation();
            context.synchronize();
            return;
        }
        if (inlineMetadataEnabled() && t.metadata[0] <= 8 && t.metadata.size() <= 64)
        {
            InlineMetadata metadata;
            std::copy(t.metadata.begin(), t.metadata.end(), metadata.values);
            dispatch(t, metadata, stream);
        }
        else
        {
            auto lock = tensor::Access::storage(t.out).context->acquire();
            dispatch(t, cudaMetadata(t, overflow, stream), stream);
            overflow.closeAsyncAllocation();
            context.synchronize();
            return;
        }
        overflow.closeAsyncAllocation();
        context.synchronize();
    }
}

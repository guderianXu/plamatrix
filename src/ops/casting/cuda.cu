#include "plamatrix/internal/cuda/device_guard.h"
#include <cmath>
#include <type_traits>
#include "casting.h"
#include "../elementwise/algorithm.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/reduction.h"

namespace plamatrix::internal::casting
{
    namespace
    {
        template <typename Source>
        __global__ void convert(const Source* source, unsigned char* target, int* status,
                               const Index* metadata, tensorops::Parameters p)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < p.count; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const Source value = source[tensorops::offset(metadata, 0, i)];
                if (p.op == 0)
                {
                    if constexpr (std::is_floating_point_v<Source>)
                    {
                        const double limit = p.args[1] == static_cast<int>(kInt32) ? 2147483648.0 : 9223372036854775808.0;
                        if (!isfinite(value) || value < -limit || value >= limit) atomicExch(status, 1);
                    }
                    continue;
                }
                const Index out = tensorops::offset(metadata, 3, i);
                switch (static_cast<ScalarType>(p.args[1]))
                {
                case kFloat32: reinterpret_cast<float*>(target)[out] = static_cast<float>(value); break;
                case kFloat64: reinterpret_cast<double*>(target)[out] = static_cast<double>(value); break;
                case kInt64: reinterpret_cast<Index*>(target)[out] = static_cast<Index>(value); break;
                case kInt32: reinterpret_cast<std::int32_t*>(target)[out] = static_cast<std::int32_t>(value); break;
                case kBool: target[out] = value != 0; break;
                case kUInt16:
                    if constexpr (std::is_floating_point_v<Source>)
                        reinterpret_cast<std::uint16_t*>(target)[out] =
                            static_cast<std::uint16_t>(static_cast<Index>(value));
                    else reinterpret_cast<std::uint16_t*>(target)[out] = static_cast<std::uint16_t>(value);
                    break;
                case kUInt8:
                    if constexpr (std::is_floating_point_v<Source>) target[out] = static_cast<unsigned char>(static_cast<Index>(value));
                    else target[out] = static_cast<unsigned char>(value);
                    break;
                }
            }
        }
        template <typename Source>
        void execute(tensorops::Task& t, const Index* metadata, cudaStream_t stream)
        {
            const auto groups = static_cast<unsigned>(std::min<Index>((t.parameters.count - 1) / 256 + 1, 65535));
            convert<<<groups, 256, 0, stream>>>(
                static_cast<const Source*>(tensor::Access::storage(t.a).pointer()),
                static_cast<unsigned char*>(tensor::Access::storage(t.out).pointer()),
                t.aux.data_ptr<int>(), metadata, t.parameters);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }
    void cuda(tensorops::Task& t)
    {
        auto& context = *tensor::Access::storage(t.out).context->execution;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(t.out.device().index());
        const auto stream = internal::cuda::NativeAccess::stream(context);
        ReductionWorkspace overflow;
        const auto* metadata = tensorops::cudaMetadata(t, overflow, stream);
        switch (t.a.dtype())
        {
        case kFloat32: execute<float>(t, metadata, stream); break;
        case kFloat64: execute<double>(t, metadata, stream); break;
        case kInt64: execute<Index>(t, metadata, stream); break;
        case kInt32: execute<std::int32_t>(t, metadata, stream); break;
        case kUInt16: execute<std::uint16_t>(t, metadata, stream); break;
        default: execute<std::uint8_t>(t, metadata, stream); break;
        }
        overflow.closeAsyncAllocation();
        context.synchronize();
    }
}

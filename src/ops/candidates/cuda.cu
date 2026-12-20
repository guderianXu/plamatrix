#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include "algorithm.h"
#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        unsigned int blocks(Index n)
        {
            return static_cast<unsigned int>(std::min<Index>((n - 1) / 256 + 1, 65535));
        }
        template <typename Scalar>
        __global__ void elementwise(const Scalar* a, const Scalar* b, Scalar* values, bool* flags,
                                    const Index* indices, Index n, Index na, Index nb,
                                    Operation operation, Predicate pred, Neighborhood plan, Index fill)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                if (operation == Operation::Predicate)
                    flags[i] = evaluate(a[na == 1 ? 0 : i], b[nb == 1 ? 0 : i], pred);
                else if (operation == Operation::Gather)
                    values[i] = indices[i] >= 0 ? a[indices[i]] : static_cast<Scalar>(fill);
                else
                {
                    if constexpr (std::is_floating_point_v<Scalar>)
                    {
                        const auto value = neighborhoodValue(a, i, plan);
                        if (plan.extrema) flags[i] = value != 0;
                        else values[i] = value;
                    }
                }
            }
        }
        __global__ void coordinatesKernel(const Index* ids, const Index* shape, Index* output,
                                           Index rows, Index n, Index rank, Index fill)
        {
            for (Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 row < rows; row += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                auto value = row < n ? ids[row] : -1;
                for (Index axis = rank; axis-- > 0;)
                {
                    output[row * rank + axis] = value < 0 ? fill : value % shape[axis];
                    if (value >= 0) value /= shape[axis];
                }
            }
        }
        template <typename Scalar>
        void typed(const Task& t, cudaStream_t stream)
        {
            const auto* a = t.a->data_ptr<Scalar>();
            const auto* b = t.operation == Operation::Predicate ? t.b->data_ptr<Scalar>() : a;
            const auto* indices = t.operation == Operation::Gather ? t.b->data_ptr<Index>() : nullptr;
            const bool boolean = t.operation == Operation::Predicate || t.plan.extrema;
            elementwise<<<blocks(t.out->numel()), 256, 0, stream>>>(a, b,
                boolean ? nullptr : t.out->data_ptr<Scalar>(), boolean ? t.out->data_ptr<bool>() : nullptr,
                indices, t.out->numel(), t.a->numel(), t.b ? t.b->numel() : 0,
                t.operation, t.predicate, t.plan, t.fill);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }
    void cuda(const Task& t)
    {
        auto& context = *tensor::Access::storage(*t.a).context->execution;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(static_cast<int>(context.device().index));
        const auto stream = internal::cuda::NativeAccess::stream(context);
        if (t.operation == Operation::Compact)
        {
            compactCuda(t);
            return;
        }
        if (t.operation == Operation::Coordinates)
        {
            coordinatesKernel<<<blocks(t.out->size(0)), 256, 0, stream>>>(t.a->data_ptr<Index>(),
                t.b->data_ptr<Index>(), t.out->data_ptr<Index>(), t.out->size(0), t.a->numel(),
                static_cast<Index>(t.shape.size()), t.fill);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
        else if (t.a->dtype() == kBool) typed<bool>(t, stream);
        else if (t.a->dtype() == kInt64) typed<Index>(t, stream);
#ifdef PLAMATRIX_USE_FLOAT
        else if (t.a->dtype() == kFloat32) typed<float>(t, stream);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        else if (t.a->dtype() == kFloat64) typed<double>(t, stream);
#endif
        else throw std::invalid_argument("Candidate dtype disabled");
        context.synchronize();
    }
}

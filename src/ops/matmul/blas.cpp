#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/ops/tensor_ops.h"
#include "../gemm_batch.h"
#ifdef PLAMATRIX_WITH_CUDA
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/gemm.h"
#endif

namespace plamatrix::internal::tensorops
{
    namespace
    {
        Index batchOffset(const Tensor& tensor, Index batch)
        {
            Index offset = 0;
            for (Index d = tensor.dim() - 2; d-- > 0;)
            {
                offset += (batch % tensor.size(d)) * tensor.stride(d);
                batch /= tensor.size(d);
            }
            return offset;
        }
        Tensor packedMatrices(const Tensor& x)
        {
            if ((x.size(-1) > 1 && x.stride(-1) != 1) ||
                (x.size(-2) > 1 && x.stride(-2) != x.size(-1)))
            {
                // Pack each distinct matrix once, then restore zero-stride batch axes.
                auto source = x;
                for (Index d = 0; d < x.dim() - 2; ++d)
                    if (x.size(d) > 1 && x.stride(d) == 0) source = source.narrow(d, 0, 1);
                return expanded(materialize(source), x.sizes());
            }
            if (x.is_cuda())
            {
                // A sliding window can be dense within each matrix yet overlap the next
                // read-only batch. Pack only that case. Zero stride is a valid broadcast.
                for (Index d = x.dim() - 2; d-- > 0;)
                {
                    if (x.size(d) <= 1) continue;
                    if (x.stride(d) && x.stride(d) < x.size(-2) * x.size(-1))
                        return materialize(x);
                    break;
                }
            }
            return x;
        }
        // The largest common affine batch suffix can be submitted in one cuBLAS call,
        // including zero-stride broadcast operands. Outer partial broadcasts form separate runs.
        Index batchRun(const Tensor& a, const Tensor& b, Index& stride_a, Index& stride_b)
        {
            Index run = 1;
            stride_a = stride_b = 0;
            bool initialized = false;
            for (Index d = a.dim() - 2; d-- > 0;)
            {
                if (a.size(d) <= 1) continue;
                if (!initialized)
                {
                    stride_a = a.stride(d);
                    stride_b = b.stride(d);
                    initialized = true;
                }
                else if ((stride_a != 0 && run > std::numeric_limits<Index>::max() / stride_a) ||
                         (stride_b != 0 && run > std::numeric_limits<Index>::max() / stride_b) ||
                         a.stride(d) != stride_a * run || b.stride(d) != stride_b * run) break;
                run *= a.size(d);
            }
            return run;
        }
        template <typename T> void compute(Task& t)
        {
            auto a = packedMatrices(t.a), b = packedMatrices(t.b);
            const auto m = t.out.size(-2), n = t.out.size(-1), k = a.size(-1);
            const auto batches = t.out.numel() / (m * n);
            auto* out = t.out.data_ptr<T>();
#ifdef PLAMATRIX_WITH_CUDA
            auto& context = *tensor::Access::storage(t.out).context->execution;
            ::plamatrix::internal::cuda::DeviceGuard device_guard(t.out.is_cuda() ? t.out.device().index() : -1);
#endif
            Index stride_a = 0, stride_b = 0;
            const auto run = batchRun(a, b, stride_a, stride_b);
            for (Index batch = 0; batch < batches;)
            {
                const auto submitted = std::min<Index>(run - batch % run, std::numeric_limits<int>::max());
                const auto* left = a.data_ptr<T>() + batchOffset(a, batch);
                const auto* right = b.data_ptr<T>() + batchOffset(b, batch);
                // Row-major C=A*B is the same storage as column-major C^T=B^T*A^T.
                if (t.out.is_cpu())
                    detail::cpuGemmBatch(right, left, out + batch * m * n, n, m, k, submitted, stride_b, stride_a);
#ifdef PLAMATRIX_WITH_CUDA
                else gemmStridedBatchedAsync(right, left, out + batch * m * n, n, k, m,
                    submitted, stride_b, stride_a, n * m, internal::cuda::NativeAccess::stream(context));
#endif
                batch += submitted;
            }
#ifdef PLAMATRIX_WITH_CUDA
            if (t.out.is_cuda()) context.synchronize();
#endif
        }
    }
    bool blas(Task& t)
    {
        if (!floating(t.a.dtype()) || t.parameters.args[0] == 0 ||
            (!t.out.is_cpu() && !t.out.is_cuda())) return false;
#ifdef PLAMATRIX_USE_FLOAT
        if (t.a.dtype() == kFloat32) { compute<float>(t); return true; }
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (t.a.dtype() == kFloat64) { compute<double>(t); return true; }
#endif
        return false;
    }
}

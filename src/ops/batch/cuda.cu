#include <algorithm>
#include "stream.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal::batch
{
    namespace
    {
        using Op = Command::Op;

        // Keep the rounding boundary of each eager command even in a fused pair.
        __device__ float apply(float a, float b, Op op)
        {
            if (op == Op::Mul) return __fmul_rn(a, b);
            return __fadd_rn(a, op == Op::Sub ? -b : b);
        }
        __device__ double apply(double a, double b, Op op)
        {
            if (op == Op::Mul) return __dmul_rn(a, b);
            return __dadd_rn(a, op == Op::Sub ? -b : b);
        }

        template <typename T> struct Input
        {
            const T* data;
            bool scalar;
            __device__ T get(Index i) const { return data[scalar ? 0 : i]; }
        };

        template <typename T>
        __global__ void binary(Input<T> a, Input<T> b, T* out, Index n, Op op)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<Index>(gridDim.x) * blockDim.x)
                out[i] = apply(a.get(i), b.get(i), op);
        }

        template <typename T>
        __global__ void fused(Input<T> a, Input<T> b, Input<T> c, Input<T> d,
                              T* intermediate, T* out, Index n, Op first, Op second)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const T value = apply(a.get(i), b.get(i), first);
                if (intermediate) intermediate[i] = value;
                out[i] = apply(c.data ? c.get(i) : value, d.data ? d.get(i) : value, second);
            }
        }

        template <typename T> void execute(Work& work, cudaStream_t stream)
        {
            const auto input = [&](std::size_t id)
            {
                const auto& x = work.values[id];
                return Input<T>{x.data_ptr<T>(), x.numel() == 1};
            };
            for (std::size_t i = 0; i < work.commands.size(); ++i)
            {
                const auto& op = work.commands[i];
                auto& out = work.values[op.out];
                const auto n = out.numel();
                if (!n) continue;
                const auto blocks = static_cast<unsigned>(std::min<Index>((n - 1) / 256 + 1, 65535));
                if (i + 1 < work.commands.size())
                {
                    const auto& next = work.commands[i + 1];
                    auto& result = work.values[next.out];
                    if ((next.a == op.out || next.b == op.out) && result.numel() == n)
                    {
                        const auto c = next.a == op.out ? Input<T>{} : input(next.a);
                        const auto d = next.b == op.out ? Input<T>{} : input(next.b);
                        fused<<<blocks, 256, 0, stream>>>(input(op.a), input(op.b), c, d,
                            op.keep ? out.data_ptr<T>() : nullptr, result.data_ptr<T>(), n, op.op, next.op);
                        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                        ++i;
                        continue;
                    }
                }
                binary<<<blocks, 256, 0, stream>>>(input(op.a), input(op.b), out.data_ptr<T>(), n, op.op);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
        }
    }

    void executeCuda(Work& work, cudaStream_t stream)
    {
        if (work.values.front().dtype() == kFloat32) execute<float>(work, stream);
        else execute<double>(work, stream);
    }
}

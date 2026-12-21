#include <algorithm>
#include "stream.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal::batch
{
    namespace
    {
        using Op = Command::Op;

        // Keep the rounding boundary of each eager command within a fused group.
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
            __device__ T get(Index i, T previous) const { return data ? data[scalar ? 0 : i] : previous; }
        };

        template <typename T> struct Step
        {
            Input<T> a, b;
            Input<bool> condition;
            T* numeric;
            bool* mask;
            Op op;
        };

        constexpr int MAX_STEPS = 8;
        template <typename T> struct Group
        {
            Step<T> steps[MAX_STEPS];
            int count;
        };

        // Every dependency within a group is lane-local. A scalar produced
        // for a larger consumer always crosses a kernel boundary.
        template <typename T>
        __global__ void fused(Group<T> group, Index n)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                T previous = 0;
                bool condition = false;
                for (int j = 0; j < group.count; ++j)
                {
                    const auto& step = group.steps[j];
                    const T a = step.a.get(i, previous), b = step.b.get(i, previous);
                    if (step.op == Op::Lt || step.op == Op::Ne)
                    {
                        condition = step.op == Op::Lt ? a < b : a != b;
                        if (step.mask) step.mask[i] = condition;
                    }
                    else
                    {
                        previous = step.op == Op::Where ? (step.condition.get(i, condition) ? a : b)
                                                        : apply(a, b, step.op);
                        if (step.numeric) step.numeric[i] = previous;
                    }
                }
            }
        }

        template <typename T> void execute(Work& work, cudaStream_t stream)
        {
            for (std::size_t i = 0; i < work.commands.size();)
            {
                const auto n = work.values[work.commands[i].out].numel();
                if (!n) { ++i; continue; }
                Group<T> group{};
                auto previous = work.values.size();
                const auto input = [&](std::size_t id)
                {
                    const auto& value = work.values[id];
                    return Input<T>{id == previous ? nullptr : value.data_ptr<T>(), value.numel() == 1};
                };
                while (i < work.commands.size() && group.count < MAX_STEPS &&
                       work.values[work.commands[i].out].numel() == n)
                {
                    const auto& cmd = work.commands[i++];
                    auto& step = group.steps[group.count++];
                    step.op = cmd.op;
                    step.a = input(cmd.a);
                    step.b = input(cmd.b);
                    if (cmd.op == Op::Where && cmd.condition != previous)
                    {
                        const auto& mask = work.values[cmd.condition];
                        step.condition = {mask.data_ptr<bool>(), mask.numel() == 1};
                    }
                    if (cmd.keep || group.count == MAX_STEPS || i == work.commands.size() ||
                        work.values[work.commands[i].out].numel() != n)
                    {
                        auto& output = work.values[cmd.out];
                        if (output.dtype() == kBool) step.mask = output.data_ptr<bool>();
                        else step.numeric = output.data_ptr<T>();
                    }
                    previous = cmd.out;
                }
                const auto blocks = static_cast<unsigned>(std::min<Index>((n - 1) / 256 + 1, 65535));
                fused<<<blocks, 256, 0, stream>>>(group, n);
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

#include <algorithm>
#include <omp.h>

#include "linear.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        template <typename T, Op Operation, Index A, Index B>
        void arithmetic(const T* a, const T* b, T* out, Index begin, Index end)
        {
            for (Index i = begin; i < end; ++i)
                out[i] = apply(a[i * A], b[i * B], T(0), Operation);
        }
        template <typename T, Op Operation>
        void linearRange(const T* a, const T* b, const bool* c, T* out, LinearPlan plan, Index begin, Index end)
        {
            if constexpr (Operation == Op::Add || Operation == Op::Sub || Operation == Op::Mul || Operation == Op::Div)
            {
                if (plan.a == 0)
                {
                    if (plan.b == 0) return arithmetic<T, Operation, 0, 0>(a, b, out, begin, end);
                    return arithmetic<T, Operation, 0, 1>(a, b, out, begin, end);
                }
                if (plan.b == 0) return arithmetic<T, Operation, 1, 0>(a, b, out, begin, end);
                return arithmetic<T, Operation, 1, 1>(a, b, out, begin, end);
            }
            else
            {
                for (Index i = begin; i < end; ++i)
                    linearPoint<T, Operation>(a, b, c, out, plan, i);
            }
        }
        template <typename T> void linear(Task& t, LinearPlan plan)
        {
            const auto* a = t.a.data_ptr<T>();
            const auto* b = t.b.data_ptr<T>();
            const auto* c = static_cast<const bool*>(tensor::Access::storage(t.c).pointer()) + tensor::Access::offset(t.c);
            auto* out = static_cast<T*>(tensor::Access::storage(t.out).pointer()) + tensor::Access::offset(t.out);
            const auto op = static_cast<Op>(t.parameters.op);
            constexpr Index BLOCK = 4096;
            const auto count = t.parameters.count;
            const auto blocks = count / BLOCK + (count % BLOCK != 0);
            // Dispatch per block, keeping the serial inner loop free of operation/stride branches.
#pragma omp parallel for if(count > 16384)
            for (Index block = 0; block < blocks; ++block)
            {
                const auto begin = block * BLOCK, end = begin + std::min(BLOCK, count - begin);
                switch (op)
                {
#define PM_LINEAR_CASE(Name) case Op::Name: linearRange<T, Op::Name>(a, b, c, out, plan, begin, end); break;
                    PM_LINEAR_OPERATIONS(PM_LINEAR_CASE)
#undef PM_LINEAR_CASE
                }
            }
        }
        template <typename T> void solveBatch(Task& t)
        {
            const auto n = t.parameters.args[0], rhs = t.parameters.args[1];
            const auto count = t.parameters.count;
            auto* a = t.a.data_ptr<T>();
            auto* out = t.out.data_ptr<T>();
            auto* info = t.aux.data_ptr<std::int32_t>();
            const bool parallel = count > 1 && !omp_in_parallel() &&
                                  (count >= 4096 || n >= 32 || (count >= 32 && n >= 8));
            if (parallel)
            {
                const int threads = static_cast<int>(std::min<Index>(count, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(threads)
                for (Index i = 0; i < count; ++i) solveOne(a, out, info, i, n, rhs);
            }
            else
                for (Index i = 0; i < count; ++i) solveOne(a, out, info, i, n, rhs);
        }

        template <typename T> void execute(Task& t)
        {
            LinearPlan plan;
            if (linearPlan(t, plan))
            {
                return linear<T>(t, plan);
            }
            const auto raw = [](const Tensor& x) { return tensor::Access::storage(x).pointer(); };
            auto* a = static_cast<T*>(raw(t.a));
            const auto* b = static_cast<const T*>(raw(t.b));
            const auto* c = static_cast<const unsigned char*>(raw(t.c));
            auto* out = static_cast<T*>(raw(t.out));
            auto* aux = t.aux.defined() ? static_cast<unsigned char*>(raw(t.aux)) : nullptr;
            const auto* indices = static_cast<const Index*>(raw(t.b));
#pragma omp parallel for if(t.parameters.count > 4096)
            for (Index i = 0; i < t.parameters.count; ++i)
                point(a, b, c, out, aux, indices, t.metadata.data(), t.parameters, i);
        }
    }
    void cpu(Task& t)
    {
        if (t.parameters.kind == Kind::Reduce) return reduceCpu(t);
        if (t.parameters.kind == Kind::Solve)
        {
            if (t.a.dtype() == kFloat32) return solveBatch<float>(t);
            return solveBatch<double>(t);
        }
        if (t.parameters.kind == Kind::Scatter) return scatterCpu(t);
        if (gatherCpu(t)) return;
        switch (t.a.dtype())
        {
        case kFloat32: return execute<float>(t);
        case kFloat64: return execute<double>(t);
        case kInt64: return execute<Index>(t);
        case kInt32: return execute<std::int32_t>(t);
        case kUInt8: return execute<std::uint8_t>(t);
        case kUInt16: return execute<std::uint16_t>(t);
        case kBool: return execute<bool>(t);
        }
        throw std::invalid_argument("Unsupported Tensor operation dtype");
    }
}

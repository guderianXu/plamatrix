#pragma once

#include "algorithm.h"

namespace plamatrix::internal::tensorops
{
    // A whole operand is either dense or one broadcast scalar. Other broadcasts and
    // strided views retain the generic stride executor.
    inline bool linearOperand(const Task& t, int slot, Index& step)
    {
        const auto* m = t.metadata.data();
        const auto rank = m[0];
        Index expected = 1;
        bool dense = true, scalar = true;
        for (Index d = rank; d-- > 0;)
        {
            const auto stride = m[1 + (slot + 1) * rank + d];
            if (m[1 + d] > 1)
            {
                dense = dense && stride == expected;
                scalar = scalar && stride == 0;
            }
            expected *= m[1 + d];
        }
        step = scalar ? 0 : 1;
        return dense || scalar;
    }

    struct LinearPlan
    {
        Index a = 0, b = 0, c = 0;
    };

    inline bool linearPlan(const Task& t, LinearPlan& plan)
    {
        if (t.parameters.kind != Kind::Elementwise || !t.out.is_contiguous()) return false;
        if (!linearOperand(t, 0, plan.a)) return false;
        const auto op = static_cast<Op>(t.parameters.op);
        const bool unary = op == Op::Neg || op == Op::Abs || op == Op::Copy || op == Op::IsFinite ||
            (op >= Op::Sqrt && op <= Op::Cos) || op == Op::Floor || op == Op::Round;
        if (!unary && op != Op::Clamp && !linearOperand(t, 1, plan.b)) return false;
        return op != Op::Where || linearOperand(t, 2, plan.c);
    }

#ifdef __CUDACC__
#define PM_LINEAR_HD __host__ __device__
#else
#define PM_LINEAR_HD
#endif
    template <typename T, Op Operation>
    PM_LINEAR_HD void linearPoint(const T* a, const T* b, const bool* c, T* out,
                                  LinearPlan plan, Index i)
    {
        const auto av = a[i * plan.a];
        if constexpr (Operation == Op::IsFinite)
            reinterpret_cast<bool*>(out)[i] = av == av && av <= std::numeric_limits<T>::max() &&
                av >= std::numeric_limits<T>::lowest();
        else if constexpr (Operation == Op::Where) out[i] = c[i * plan.c] ? av : b[i * plan.b];
        else if constexpr (Operation == Op::Copy) out[i] = av;
        else if constexpr (Operation == Op::Clamp) out[i] = apply(av, b[0], b[1], Operation);
        else if constexpr (Operation == Op::Arange)
            out[i] = addValue(av, apply(static_cast<T>(i), b[i * plan.b], T(0), Op::Mul));
        else out[i] = apply(av, b[i * plan.b], T(0), Operation);
    }
#undef PM_LINEAR_HD

    // Dispatch once per invocation, allowing each loop/kernel to inline one operation.
#define PM_LINEAR_OPERATIONS(M) \
    M(Add) M(Sub) M(Mul) M(Div) M(Neg) M(Abs) M(Clamp) M(Sqrt) M(Exp) M(Sin) M(Cos) \
    M(Atan2) M(Floor) M(Round) M(Remainder) M(BitXor) M(BitAnd) M(LeftShift) M(RightShift) \
    M(IsFinite) M(Copy) M(Where) M(Arange)
}

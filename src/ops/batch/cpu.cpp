#include "plamatrix/internal/ops/batch.h"

namespace plamatrix::internal::batch
{
    template <typename T> void execute(Work& work)
    {
        for (const auto& command : work.commands)
        {
            const auto& a = work.values[command.a];
            const auto& b = work.values[command.b];
            auto& out = work.values[command.out];
            const auto* ap = a.data_ptr<T>();
            const auto* bp = b.data_ptr<T>();
            auto* target = out.data_ptr<T>();
#pragma omp parallel for if (out.numel() > 16384)
            for (Index i = 0; i < out.numel(); ++i)
            {
                const auto av = ap[a.numel() == 1 ? 0 : i], bv = bp[b.numel() == 1 ? 0 : i];
                target[i] = command.op == Command::Op::Mul ? av * bv :
                            command.op == Command::Op::Sub ? av - bv : av + bv;
            }
        }
    }
    void cpu(Work& work)
    {
        if (work.values.front().dtype() == kFloat32)
            execute<float>(work);
        else
            execute<double>(work);
    }
} // namespace plamatrix::internal::batch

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
            const auto& condition = work.values[command.condition];
            const auto* mask = command.op == Command::Op::Where ? condition.data_ptr<bool>() : nullptr;
            auto* target = out.dtype() == kBool ? nullptr : out.data_ptr<T>();
            auto* flags = out.dtype() == kBool ? out.data_ptr<bool>() : nullptr;
#pragma omp parallel for if (out.numel() > 16384)
            for (Index i = 0; i < out.numel(); ++i)
            {
                const auto av = ap[a.numel() == 1 ? 0 : i], bv = bp[b.numel() == 1 ? 0 : i];
                switch (command.op)
                {
                case Command::Op::Add: target[i] = av + bv; break;
                case Command::Op::Sub: target[i] = av - bv; break;
                case Command::Op::Mul: target[i] = av * bv; break;
                case Command::Op::Lt: flags[i] = av < bv; break;
                case Command::Op::Ne: flags[i] = av != bv; break;
                case Command::Op::Where: target[i] = mask[condition.numel() == 1 ? 0 : i] ? av : bv; break;
                }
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

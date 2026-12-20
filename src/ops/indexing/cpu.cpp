#include "../elementwise/algorithm.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        template <typename T> void scatter(Task& t)
        {
            const auto* m = t.metadata.data();
            const auto rank = m[0], axis = t.parameters.args[0];
            const auto bins = t.out.size(axis), length = t.parameters.args[1];
            const auto lanes = t.out.numel() / bins;
            const auto extra = 5 * rank + 5;
            const auto* input = t.a.data_ptr<T>();
            const auto* indices = t.b.data_ptr<Index>();
            const auto* initial = t.c.data_ptr<T>();
            auto* output = t.out.data_ptr<T>();
#pragma omp parallel for if(t.out.numel() > 16384 || t.b.numel() > 16384)
            for (Index lane = 0; lane < lanes; ++lane)
            {
                Index remainder = lane, ao = 0, bo = 0, co = 0, target = 0;
                bool active = true;
                for (Index d = rank; d-- > 0;)
                {
                    if (d == axis) continue;
                    const auto coordinate = remainder % m[1 + d];
                    remainder /= m[1 + d];
                    ao += coordinate * m[1 + rank + d];
                    bo += coordinate * m[1 + 2 * rank + d];
                    co += coordinate * m[1 + 3 * rank + d];
                    target += coordinate * m[1 + 4 * rank + d];
                    active = active && coordinate < m[extra + d];
                }
                const auto output_step = m[1 + 4 * rank + axis];
                for (Index pos = 0; pos < bins; ++pos)
                    output[target + pos * output_step] = initial[co + pos * m[1 + 3 * rank + axis]];
                if (!active) continue;
                // Each lane owns every bin and visits source entries in order. This is O(src+self),
                // preserves repeated-index rounding order, and requires no atomic additions.
                for (Index j = 0; j < length; ++j)
                {
                    const auto dest = target + indices[bo + j * m[1 + 2 * rank + axis]] * output_step;
                    output[dest] = addValue(output[dest], input[ao + j * m[1 + rank + axis]]);
                }
            }
        }
    }

    void scatterCpu(Task& t)
    {
        switch (t.a.dtype())
        {
        case kFloat32: return scatter<float>(t);
        case kFloat64: return scatter<double>(t);
        case kInt64: return scatter<Index>(t);
        case kInt32: return scatter<std::int32_t>(t);
        case kUInt8: return scatter<std::uint8_t>(t);
        case kUInt16: return scatter<std::uint16_t>(t);
        case kBool: return scatter<bool>(t);
        }
    }
}

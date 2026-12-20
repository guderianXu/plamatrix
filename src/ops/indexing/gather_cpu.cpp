#include <algorithm>

#include "gather.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        template <typename Scalar>
        void compute(Task& task, GatherPlan plan)
        {
            const auto* input = task.a.data_ptr<Scalar>();
            const auto* index = task.b.data_ptr<Index>();
            auto* output = task.out.data_ptr<Scalar>();
            const auto rows = task.parameters.count / plan.inner / plan.output_axis;
            if (plan.inner == 1)
            {
                constexpr Index TILE = 1024;
                const auto tiles = (plan.output_axis - 1) / TILE + 1;
                const auto tile_count = tensor::checkedMultiply(rows, tiles);
#pragma omp parallel for if(task.parameters.count > 16384)
                for (Index tile = 0; tile < tile_count; ++tile)
                {
                    const auto row = tile / tiles;
                    const auto start = (tile % tiles) * TILE;
                    const auto end = start + std::min(TILE, plan.output_axis - start);
                    const auto* source = input + row * plan.input_axis;
                    auto* destination = output + row * plan.output_axis;
                    const auto* positions = plan.selection ? index : index + row * plan.output_axis;
                    for (Index col = start; col < end; ++col)
                        destination[col] = source[positions[col * (plan.selection ? plan.index_stride : 1)]];
                }
                return;
            }
            const auto blocks = task.parameters.count / plan.inner;
#pragma omp parallel for if(task.parameters.count > 16384)
            for (Index block = 0; block < blocks; ++block)
            {
                const auto row = block / plan.output_axis;
                const auto col = block % plan.output_axis;
                auto* destination = output + block * plan.inner;
                if (plan.selection)
                {
                    const auto* source = input + (row * plan.input_axis + index[col * plan.index_stride]) * plan.inner;
                    std::copy_n(source, plan.inner, destination);
                }
                else
                {
                    const auto* positions = index + block * plan.inner;
                    const auto* source = input + row * plan.input_axis * plan.inner;
                    for (Index lane = 0; lane < plan.inner; ++lane)
                        destination[lane] = source[positions[lane] * plan.inner + lane];
                }
            }
        }
    }

    bool gatherCpu(Task& task)
    {
        GatherPlan plan;
        if (!gatherPlan(task, plan)) return false;
        switch (task.a.dtype())
        {
        case kFloat32: compute<float>(task, plan); break;
        case kFloat64: compute<double>(task, plan); break;
        case kInt64: compute<Index>(task, plan); break;
        case kInt32: compute<std::int32_t>(task, plan); break;
        case kUInt8: compute<std::uint8_t>(task, plan); break;
        case kUInt16: compute<std::uint16_t>(task, plan); break;
        case kBool: compute<bool>(task, plan); break;
        }
        return true;
    }
}

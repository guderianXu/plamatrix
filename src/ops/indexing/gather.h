#pragma once

#include "plamatrix/internal/ops/tensor_ops.h"

namespace plamatrix::internal::tensorops
{
    struct GatherPlan
    {
        Index inner = 1;
        Index output_axis = 0;
        Index input_axis = 0;
        Index index_stride = 0;
        bool selection = false;
    };

    inline bool gatherPlan(const Task& task, GatherPlan& plan)
    {
        if (task.parameters.kind != Kind::Gather || !task.a.is_contiguous() || !task.out.is_contiguous())
            return false;
        const auto axis = task.parameters.args[0];
        plan.selection = task.parameters.args[1] != 0;
        if (!plan.selection)
        {
            if (!task.b.is_contiguous()) return false;
            for (Index d = 0; d < task.a.dim(); ++d)
                if (d != axis && task.a.size(d) != task.out.size(d)) return false;
        }
        plan.output_axis = task.out.size(axis);
        plan.input_axis = task.a.size(axis);
        plan.index_stride = task.b.dim() == 0 ? 0 : task.b.stride(0);
        for (Index d = axis + 1; d < task.out.dim(); ++d)
            plan.inner = tensor::checkedMultiply(plan.inner, task.out.size(d));
        return true;
    }
}

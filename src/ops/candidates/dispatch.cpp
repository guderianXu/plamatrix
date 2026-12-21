#include "plamatrix/internal/ops/candidates.h"
#include "plamatrix/internal/ops/tensor_ops.h"

namespace plamatrix::internal::candidates
{
    void run(const Task& task)
    {
        if (task.operation != Operation::Compact && task.out->numel() == 0) return;
        // Portable candidate shaders bind whole buffers. A dense slice can retain a
        // nonzero offset, so normalize such inputs on the device before binding them.
        Task adapted = task;
        Tensor a, b;
        const bool portable = task.a->device().type() == kOpenCL || task.a->device().type() == kVulkan;
        if (portable && tensor::Access::offset(*task.a) != 0)
        {
            a = tensorops::materialize(*task.a);
            adapted.a = &a;
        }
        if (portable && task.b && tensor::Access::offset(*task.b) != 0)
        {
            b = tensorops::materialize(*task.b);
            adapted.b = &b;
        }
        auto& storage = tensor::Access::storage(*task.a);
#ifdef PLAMATRIX_WITH_CUDA
        if (task.operation == Operation::Predicate && task.a->is_cuda()) return cuda(adapted);
#endif
        auto lock = storage.context->acquire();
        switch (task.a->device().type())
        {
        case kCPU: return cpu(adapted);
#ifdef PLAMATRIX_WITH_CUDA
        case kCUDA: return cuda(adapted);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
        case kOpenCL: return openCl(adapted);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        case kVulkan: return vulkan(adapted);
#endif
        default: throw std::runtime_error("Candidate operation backend unavailable");
        }
    }
    void predicate(const Tensor& a, const Tensor& b, Tensor& out, Predicate operation)
    {
        Task task{Operation::Predicate, &a, &b, &out};
        task.predicate = operation;
        run(task);
    }
    void neighborhood(const Tensor& input, Tensor& out, const Neighborhood& plan)
    {
        Task task{Operation::Neighborhood, &input, nullptr, &out};
        task.plan = plan;
        run(task);
    }
    void compact(const Tensor& mask, Tensor& indices, Tensor& count)
    {
        if (mask.numel() == 0) { count.zero_(); return; }
        Task task{Operation::Compact, &mask, nullptr, &indices, &count};
        run(task);
    }
    void gather(const Tensor& input, const Tensor& indices, Tensor& output, Index fill_value)
    {
        Task task{Operation::Gather, &input, &indices, &output};
        task.fill = fill_value;
        run(task);
    }
    void coordinates(const Tensor& indices, Tensor& output, const std::vector<Index>& shape, Index fill_value)
    {
        if (output.numel() == 0) return;
        if (indices.numel() == 0) { output.fill_(fill_value); return; }
#ifdef PLAMATRIX_WITH_CUDA
        if (coordinatesCuda(indices, output, shape, fill_value)) return;
#endif
        auto dimensions = from_blob(const_cast<Index*>(shape.data()), {static_cast<Index>(shape.size())},
            TensorOptions().dtype(kInt64).device(kCPU)).to(indices.device());
        Task task{Operation::Coordinates, &indices, &dimensions, &output};
        task.fill = fill_value;
        task.shape = shape;
        run(task);
    }
}

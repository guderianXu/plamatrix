#pragma once
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::candidates
{
    enum class Predicate : std::uint32_t { Eq, Ne, Gt, Ge, Lt, Le, And, Or, Not };
    struct Neighborhood
    {
        Index input[3]{1, 1, 1}, output[3]{1, 1, 1}, kernel[3]{1, 1, 1};
        Index stride[3]{1, 1, 1}, padding[3]{0, 0, 0}, dilation[3]{1, 1, 1};
        Index count = 0;
        std::uint32_t extrema = 0, strict = 1, border = 1, mode = 3;
        double threshold = 0;
    };
    void predicate(const Tensor& a, const Tensor& b, Tensor& out, Predicate operation);
    void neighborhood(const Tensor& input, Tensor& out, const Neighborhood& plan);
    // Stable flat source indices and a device count; caller allocates numel-sized capacity.
    void compact(const Tensor& mask, Tensor& indices, Tensor& count);
    void gather(const Tensor& input, const Tensor& indices, Tensor& output, Index fill_value = 0);
    void coordinates(const Tensor& indices, Tensor& output, const std::vector<Index>& shape, Index fill_value);

    enum class Operation : std::uint32_t { Predicate, Neighborhood, Compact, Gather, Coordinates };
    // One descriptor serves CPU/CUDA and portable adapters; references live through the synchronous call.
    struct Task
    {
        Operation operation;
        const Tensor* a;
        const Tensor* b;
        Tensor* out;
        Tensor* count = nullptr;
        Predicate predicate = Predicate::Eq;
        Neighborhood plan;
        Index fill = 0;
        std::vector<Index> shape;
    };
    void cpu(const Task& task);
#ifdef PLAMATRIX_WITH_CUDA
    void cuda(const Task& task);
    // Synchronous indices-only compaction. Caller holds the input Context::mutex through completion.
    void compactCuda(const Task& task);
    // Stable selected prefix and synchronous host count; false leaves outputs untouched.
    // Reuses mapped status only when numel fits int32; the unused index tail is unspecified.
    bool compactCountCuda(const Tensor& mask, Tensor& indices, Index& count);
    // Small ranks pass their complete Index shape by value, avoiding a device shape Tensor.
    bool coordinatesCuda(const Tensor& indices, Tensor& output, const std::vector<Index>& shape, Index fill);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
    void openCl(const Task& task);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
    void vulkan(const Task& task);
#endif
    void run(const Task& task);
}

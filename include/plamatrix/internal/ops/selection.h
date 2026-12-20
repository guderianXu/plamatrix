#pragma once

#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/tensor/ops/selection.h"

namespace plamatrix::internal::selection
{
    struct TopkShape
    {
        Index lanes, axis, inner, k;
        Index offset = 0; // Logical origin of a contiguous input view, in elements.
        Index first = 0;  // Zero-based first rank for a single order statistic.
        bool sorted = true;
    };

    // Shared portable-kernel ABI; checked before converting from 64-bit Index.
    struct TopkParameters
    {
        std::uint32_t lanes, axis, inner, k, largest, kind;
    };
    static_assert(sizeof(TopkParameters) == 24, "Topk parameter ABI mismatch");

    void topkCpu(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                 TopkShape shape, bool largest);
#ifdef PLAMATRIX_WITH_CUDA
    void topkCuda(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                  TopkShape shape, bool largest);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
    void topkOpenCl(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                    TopkParameters parameters);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
    void topkVulkan(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                    TopkParameters parameters);
#endif
}

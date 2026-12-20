#pragma once
#include "plamatrix/internal/ops/tensor_ops.h"

namespace plamatrix::internal::casting
{
    enum class TargetState { Existing, Fresh };
    // Same-device conversion; invalid floating-to-integer casts preserve an Existing target.
    // Fresh is reserved for a new, unexposed allocation discarded if conversion throws.
    void copy(const Tensor& source, Tensor& target, TargetState target_state = TargetState::Existing);
#ifdef PLAMATRIX_WITH_CUDA
    bool fastCuda(tensorops::Task& task, TargetState target_state);
    void cuda(tensorops::Task& task);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
    void openCl(tensorops::Task& task);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
    void vulkan(tensorops::Task& task);
#endif
}

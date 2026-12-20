#pragma once

#include <memory>

#include "plamatrix/internal/core/error.h"
#include "plamatrix/internal/core/execution_context.h"

namespace plamatrix::internal::detail
{
    std::shared_ptr<ExecutionContext> sharedContext(Backend backend) noexcept;
    template <typename Scalar> bool backendAvailable(Backend backend) noexcept;
    [[noreturn]] void unavailable(Backend backend);
} // namespace plamatrix::internal::detail

#pragma once

#include "plamatrix/backend/v1/opencl_runtime.h"
#include "plamatrix/internal/opencl/execution.h"

namespace plamatrix::backend::v1::opencl
{
    using internal::opencl::CommandQueue;
    using internal::opencl::CompiledKernel;
    using internal::opencl::DeviceBuffer;
    using internal::opencl::byteSize;
    using internal::opencl::inOutVector;
    using internal::opencl::inputVector;
    using internal::opencl::kernelArg;
    using internal::opencl::kernelBufferArg;
    using internal::opencl::readVector;
    using internal::opencl::requireFp64;
} // namespace plamatrix::backend::v1::opencl

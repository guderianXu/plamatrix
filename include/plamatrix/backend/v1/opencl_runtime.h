#pragma once

#include "plamatrix/internal/opencl/runtime.h"

namespace plamatrix::backend::v1::opencl
{
    using internal::opencl::OpenClDeviceInfo;
    using internal::opencl::enumerateOpenClGpuDevices;
    using internal::opencl::hasUsableOpenClDevice;
    using internal::opencl::requireUsableOpenClDevice;
    using internal::opencl::selectedOpenClDeviceIndex;
    using internal::opencl::selectedOpenClDeviceName;

#ifdef PLAMATRIX_WITH_OPENCL
    using internal::opencl::OpenClRuntime;
    using internal::opencl::checkOpenCl;
#endif
} // namespace plamatrix::backend::v1::opencl

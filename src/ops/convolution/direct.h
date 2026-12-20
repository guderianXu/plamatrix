#pragma once

#include <type_traits>

#include "plamatrix/internal/ops/convolution.h"

namespace plamatrix::internal::convolution
{
    template <typename Function>
    void dispatchSmallKernel(const ConvShape& shape, Function&& function)
    {
        // Only called after smallDepthwise() selected one of these geometries.
        switch (shape.kh * 8 + shape.kw)
        {
#define PM_SMALL_KERNEL(H, W) case H * 8 + W: \
            function(std::integral_constant<int, H>{}, std::integral_constant<int, W>{}); return;
        PM_SMALL_KERNEL(3, 3)
        PM_SMALL_KERNEL(5, 5)
        PM_SMALL_KERNEL(7, 7)
        PM_SMALL_KERNEL(1, 3)
        PM_SMALL_KERNEL(1, 5)
        PM_SMALL_KERNEL(1, 7)
        PM_SMALL_KERNEL(3, 1)
        PM_SMALL_KERNEL(5, 1)
        PM_SMALL_KERNEL(7, 1)
#undef PM_SMALL_KERNEL
        }
        throw std::logic_error("Unsupported small depthwise convolution kernel");
    }
}

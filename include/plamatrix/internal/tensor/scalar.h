#pragma once

#include <cmath>
#include <stdexcept>
#include <type_traits>

#include "plamatrix/core/types.h"

namespace plamatrix::internal::tensor
{
    template <typename Target, typename Source>
    Target scalarCast(Source value)
    {
        if constexpr ((std::is_same_v<Target, std::uint8_t> || std::is_same_v<Target, std::uint16_t>) &&
                      std::is_floating_point_v<Source>)
        {
            constexpr double limit = 9223372036854775808.0;
            if (!std::isfinite(value) || value < -limit || value >= limit)
                throw std::out_of_range(std::is_same_v<Target, std::uint8_t>
                    ? "Tensor value cannot be converted safely to UInt8"
                    : "Tensor value cannot be converted safely to UInt16");
            return static_cast<Target>(static_cast<Index>(value));
        }
        if constexpr (std::is_same_v<Target, Index> && std::is_floating_point_v<Source>)
        {
            // 2^63 is exactly representable; INT64_MAX is not representable as double.
            constexpr double limit = 9223372036854775808.0;
            if (!std::isfinite(value) || value < -limit || value >= limit)
                throw std::out_of_range("Tensor floating value is outside the Int64 conversion range");
        }
        if constexpr (std::is_same_v<Target, std::int32_t> && std::is_floating_point_v<Source>)
        {
            if (!std::isfinite(value) || value < -2147483648.0 || value >= 2147483648.0)
                throw std::out_of_range("Tensor value is outside Int32 range");
        }
        return static_cast<Target>(value);
    }
}

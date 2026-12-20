#pragma once

#include <limits>
#include <stdexcept>
#include <type_traits>
#include "plamatrix/core/types.h"
#include "plamatrix/core/export.h"

namespace plamatrix::v1
{
    /// Wrapped numeric scalar. Integral construction preserves all signed 64-bit bits.
    class PLAMATRIX_API Scalar
    {
    public:
        Scalar(double value) : _floating(value), _integral(false) {}
        Scalar(float value) : Scalar(static_cast<double>(value)) {}
        Scalar(bool value) : _integer(value), _integral(true), _boolean(true) {}
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Scalar(Integer value) : _integer(static_cast<Index>(value)), _integral(true)
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (value > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Scalar exceeds Int64 range");
            }
        }
        bool isIntegral() const noexcept { return _integral; }
        bool isBoolean() const noexcept { return _boolean; }
        /// Truncate a floating value toward zero; nonfinite/out-of-Int64 values throw out_of_range.
        Index toLong() const;
        double toDouble() const noexcept { return _integral ? static_cast<double>(_integer) : _floating; }
    private:
        Index _integer = 0;
        double _floating = 0;
        bool _integral;
        bool _boolean = false;
    };
}

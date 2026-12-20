#pragma once

#include "plamatrix/core/types.h"

namespace plamatrix::v1
{
    /// Runtime scalar identity for Tensor and numerical operator options.
    enum class ScalarType
    {
        Float32,
        Float64,
        Int64,
        Bool,
        UInt8,
        Int32,
        UInt16
    };

    inline constexpr auto kFloat32 = ScalarType::Float32;
    inline constexpr auto kFloat64 = ScalarType::Float64;
    /// Default floating dtype for factories and device probes in this build.
#if defined(PLAMATRIX_USE_DOUBLE) && !defined(PLAMATRIX_USE_FLOAT)
    inline constexpr auto kDefaultFloat = kFloat64;
#else
    inline constexpr auto kDefaultFloat = kFloat32;
#endif
    inline constexpr auto kInt64 = ScalarType::Int64;
    inline constexpr auto kLong = ScalarType::Int64;
    inline constexpr auto kBool = ScalarType::Bool;
    inline constexpr auto kUInt8 = ScalarType::UInt8;
    inline constexpr auto kByte = ScalarType::UInt8;
    inline constexpr auto kInt32 = ScalarType::Int32;
    inline constexpr auto kInt = ScalarType::Int32;
    inline constexpr auto kUInt16 = ScalarType::UInt16;
}

#pragma once
#include <limits>
#include "plamatrix/internal/ops/candidates.h"

#ifdef __CUDACC__
#define PLAMATRIX_CANDIDATE_HD __host__ __device__
#else
#define PLAMATRIX_CANDIDATE_HD
#endif

namespace plamatrix::internal::candidates
{
    template <typename Scalar>
    PLAMATRIX_CANDIDATE_HD bool evaluate(Scalar a, Scalar b, Predicate operation)
    {
        switch (operation)
        {
        case Predicate::Eq: return a == b;
        case Predicate::Ne: return a != b;
        case Predicate::Gt: return a > b;
        case Predicate::Ge: return a >= b;
        case Predicate::Lt: return a < b;
        case Predicate::Le: return a <= b;
        case Predicate::And: return a != 0 && b != 0;
        case Predicate::Or: return a != 0 || b != 0;
        case Predicate::Not: return a == 0;
        }
        return false;
    }
    template <typename Scalar>
    PLAMATRIX_CANDIDATE_HD bool finiteValue(Scalar v)
    {
        return v == v && v <= std::numeric_limits<Scalar>::max() && v >= -std::numeric_limits<Scalar>::max();
    }
    template <typename Scalar>
    PLAMATRIX_CANDIDATE_HD Scalar neighborhoodValue(const Scalar* input, Index index, const Neighborhood& p)
    {
        Index position[3];
        auto remaining = index;
        for (int a = 2; a >= 0; --a)
        {
            position[a] = remaining % p.output[a];
            remaining /= p.output[a];
        }
        const auto plane = remaining;
        const auto volume = p.input[0] * p.input[1] * p.input[2];
        Scalar center = 0;
        bool maximum = (p.mode & 1) != 0, minimum = (p.mode & 2) != 0;
        if (p.extrema)
        {
            for (int a = 0; a < 3; ++a)
                if (p.border && (position[a] < p.kernel[a] / 2 ||
                    position[a] >= p.input[a] - p.kernel[a] / 2)) return 0;
            center = input[plane * volume + (position[0] * p.input[1] + position[1]) * p.input[2] + position[2]];
            if (!finiteValue(center) || (center < 0 ? -center : center) < static_cast<Scalar>(p.threshold)) return 0;
        }
        Scalar best = -std::numeric_limits<Scalar>::infinity();
        for (Index z = 0; z < p.kernel[0]; ++z)
        {
            const auto iz = position[0] * p.stride[0] - p.padding[0] + z * p.dilation[0];
            if (iz < 0 || iz >= p.input[0]) continue;
            for (Index y = 0; y < p.kernel[1]; ++y)
            {
                const auto iy = position[1] * p.stride[1] - p.padding[1] + y * p.dilation[1];
                if (iy < 0 || iy >= p.input[1]) continue;
                for (Index x = 0; x < p.kernel[2]; ++x)
                {
                    const auto ix = position[2] * p.stride[2] - p.padding[2] + x * p.dilation[2];
                    if (ix < 0 || ix >= p.input[2]) continue;
                    if (p.extrema && iz == position[0] && iy == position[1] && ix == position[2]) continue;
                    const auto value = input[plane * volume + (iz * p.input[1] + iy) * p.input[2] + ix];
                    if (p.extrema)
                    {
                        if (!finiteValue(value)) return 0;
                        maximum = maximum && (p.strict ? center > value : center >= value);
                        minimum = minimum && (p.strict ? center < value : center <= value);
                    }
                    else if (value != value || value > best) best = value;
                }
            }
        }
        return p.extrema ? static_cast<Scalar>(maximum || minimum) : best;
    }
}
#undef PLAMATRIX_CANDIDATE_HD

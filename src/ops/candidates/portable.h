#pragma once
#include <cstring>
#include <limits>
#include "plamatrix/internal/ops/candidates.h"

namespace plamatrix::internal::candidates
{
    struct Parameters
    {
        std::uint32_t operation, n, na, nb, predicate, kind, rank;
        std::uint32_t input[3], output[3], kernel[3], stride[3], padding[3], dilation[3];
        std::uint32_t flags, threshold_lo, threshold_hi, fill_lo, fill_hi;
    };
    static_assert(sizeof(Parameters) == 120, "Candidate portable parameter layout mismatch");
    inline Parameters parameters(const Task& t)
    {
        constexpr Index limit = (static_cast<Index>(UINT32_MAX) - 65535) / 4;
        const auto narrow = [limit](Index value)
        {
            if (value < 0 || value > limit) throw std::overflow_error("Candidate portable index exceeds safe range");
            return static_cast<std::uint32_t>(value);
        };
        Parameters p{};
        p.operation = static_cast<std::uint32_t>(t.operation);
        p.n = narrow(t.operation == Operation::Compact ? t.a->numel() : t.out->numel());
        p.na = narrow(t.a->numel()); p.nb = t.b ? narrow(t.b->numel()) : 0;
        p.predicate = static_cast<std::uint32_t>(t.predicate);
        p.kind = t.a->dtype() == kFloat32 ? 0 : t.a->dtype() == kFloat64 ? 1 : t.a->dtype() == kInt64 ? 2 : 3;
        p.rank = narrow(static_cast<Index>(t.shape.size()));
        for (int a = 0; a < 3; ++a)
        {
            p.input[a] = narrow(t.plan.input[a]); p.output[a] = narrow(t.plan.output[a]);
            p.kernel[a] = narrow(t.plan.kernel[a]); p.stride[a] = narrow(t.plan.stride[a]);
            p.padding[a] = narrow(t.plan.padding[a]); p.dilation[a] = narrow(t.plan.dilation[a]);
            if (static_cast<std::uint64_t>(p.input[a]) * p.stride[a] +
                static_cast<std::uint64_t>(p.kernel[a]) * p.dilation[a] > INT32_MAX)
                throw std::overflow_error("Candidate portable coordinate exceeds int32 range");
        }
        p.flags = t.plan.extrema | (t.plan.strict << 1) | (t.plan.border << 2) | (t.plan.mode << 3);
        if (t.a->dtype() == kFloat64)
        {
            std::uint64_t bits;
            std::memcpy(&bits, &t.plan.threshold, 8);
            p.threshold_lo = static_cast<std::uint32_t>(bits); p.threshold_hi = static_cast<std::uint32_t>(bits >> 32);
        }
        else
        {
            const auto threshold = static_cast<float>(t.plan.threshold);
            std::memcpy(&p.threshold_lo, &threshold, 4);
        }
        const auto fill = static_cast<std::uint64_t>(t.fill);
        p.fill_lo = static_cast<std::uint32_t>(fill); p.fill_hi = static_cast<std::uint32_t>(fill >> 32);
        for (const auto size : t.shape) narrow(size);
        return p;
    }
}

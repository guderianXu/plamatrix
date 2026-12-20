#include <cmath>
#include <cstdint>
#include "distance.h"

namespace plamatrix::internal::distance
{
    namespace
    {
        template <typename T> Index bitCount(T x)
        {
            auto bits = static_cast<std::make_unsigned_t<T>>(x);
            Index count = 0;
            while (bits)
            {
                bits &= bits - 1;
                ++count;
            }
            return count;
        }

        template <typename T>
        void countCpu(batch::Work& work)
        {
            const auto* values = work.values[0].data_ptr<T>();
            auto* result = work.outputs[0].data_ptr<Index>();
            for (Index i = 0; i < work.values[0].numel(); ++i) result[i] = bitCount(values[i]);
        }

        template <typename T> using Result = std::conditional_t<std::is_integral_v<T>, Index, T>;

        template <typename T>
        Result<T> distanceCpu(const T* a, const T* b, Index width, DistanceMetric metric)
        {
            Result<T> sum = 0;
            for (Index j = 0; j < width; ++j)
            {
                if constexpr (std::is_integral_v<T>)
                    sum += bitCount(static_cast<T>(a[j] ^ b[j]));
                else
                {
                    const T delta = a[j] - b[j];
                    sum += delta * delta;
                }
            }
            if constexpr (std::is_floating_point_v<T>)
                if (metric == DistanceMetric::L2) return std::sqrt(sum);
            return sum;
        }

        template <typename T>
        void compute(batch::Work& work, DistanceMetric metric, bool nearest)
        {
            using R = Result<T>;
            const auto& a = work.values[0];
            const auto& b = work.values[1];
            const auto m = a.size(0), n = b.size(0), width = a.size(1);
            const auto* q = a.data_ptr<T>();
            const auto* t = b.data_ptr<T>();
            auto* values = work.outputs[0].data_ptr<R>();
            const bool reverse = work.outputs.size() == 4;
            std::vector<Best<R>> backward(reverse ? n : 0, Best<R>::empty());
            const auto save = [&](int slot, Index row, Best<R> best)
            {
                auto* d = work.outputs[slot].data_ptr<R>() + 2 * row;
                auto* ids = work.outputs[slot + 1].data_ptr<Index>() + 2 * row;
                d[0] = best.a.value;
                d[1] = best.b.value;
                ids[0] = best.a.id;
                ids[1] = best.b.id;
            };
            for (Index i = 0; i < m; ++i)
            {
                auto best = Best<R>::empty();
                for (Index j = 0; j < n; ++j)
                {
                    const R d = distanceCpu(q + i * width, t + j * width, width, metric);
                    if (!nearest) values[i * n + j] = d;
                    else
                    {
                        best.insert({d, j});
                        if (reverse) backward[j].insert({d, i});
                    }
                }
                if (nearest) save(0, i, best);
            }
            if (reverse)
                for (Index j = 0; j < n; ++j) save(2, j, backward[j]);
        }

        bool integer(ScalarType type)
        {
            return type == kUInt8 || type == kUInt16 || type == kInt64;
        }
    }

    TensorBatchJob submit(const TensorStream& stream, const Tensor& a, const Tensor& b,
                          DistanceMetric metric, bool nearest, bool reverse)
    {
        const auto type = a.dtype();
        if (a.device() != stream.device() || b.device() != a.device() || type != b.dtype() ||
            a.dim() != 2 || b.dim() != 2 || a.size(1) != b.size(1) || a.size(1) == 0)
            throw std::invalid_argument("Distances require same-device [M,D] and [N,D] with matching dtype and D > 0");
        if (metric == DistanceMetric::Hamming)
        {
            if (!integer(type)) throw std::invalid_argument("Hamming requires UInt8, UInt16 or Int64");
            if (a.size(1) > std::numeric_limits<Index>::max() / 64)
                throw std::overflow_error("Hamming count exceeds Int64");
        }
        else if ((metric != DistanceMetric::L2 && metric != DistanceMetric::SquaredL2) ||
                 (type != kFloat32 && type != kFloat64))
            throw std::invalid_argument("L2 requires Float32 or Float64");
        batch::Work work;
        work.values = {a.contiguous(), b.contiguous()};
        const auto options = a.options().dtype(integer(type) ? kInt64 : type);
        const auto allocate = [&](Index rows)
        {
            work.outputs.push_back(empty({rows, 2}, options));
            work.outputs.push_back(empty({rows, 2}, options.dtype(kInt64)));
        };
        if (nearest)
        {
            allocate(a.size(0));
            if (reverse) allocate(b.size(0));
        }
        else work.outputs.push_back(empty({a.size(0), b.size(0)}, options));
#ifdef PLAMATRIX_WITH_CUDA
        if (a.is_cuda())
            return batch::StreamAccess::enqueue(stream, std::move(work),
                [=](batch::Work& job, cudaStream_t native) { launch(job, native, metric, nearest); });
#endif
        if (type == kUInt8) compute<std::uint8_t>(work, metric, nearest);
        else if (type == kUInt16) compute<std::uint16_t>(work, metric, nearest);
        else if (type == kInt64) compute<Index>(work, metric, nearest);
        else if (type == kFloat32) compute<float>(work, metric, nearest);
        else compute<double>(work, metric, nearest);
        return batch::Access::make(std::move(work), {});
    }

    Tensor count(const Tensor& x)
    {
        if (!integer(x.dtype())) throw std::invalid_argument("popcount requires UInt8, UInt16 or Int64");
        TensorStream stream(x.device());
        batch::Work work;
        work.values = {x.contiguous()};
        work.outputs = {empty(x.sizes(), x.options().dtype(kInt64))};
        if (x.numel() == 0) return work.outputs.front();
#ifdef PLAMATRIX_WITH_CUDA
        if (x.is_cuda()) return batch::StreamAccess::enqueue(stream, std::move(work), bits).wait().front();
#endif
        if (x.dtype() == kUInt8) countCpu<std::uint8_t>(work);
        else if (x.dtype() == kUInt16) countCpu<std::uint16_t>(work);
        else countCpu<Index>(work);
        return work.outputs.front();
    }
}

namespace plamatrix::v1
{
    TensorBatchJob TensorStream::pairwiseDistance(const Tensor& a, const Tensor& b, DistanceMetric metric) const
    {
        return internal::distance::submit(*this, a, b, metric, false, false);
    }
    TensorBatchJob TensorStream::nearest2(const Tensor& a, const Tensor& b, DistanceMetric metric, bool reverse) const
    {
        return internal::distance::submit(*this, a, b, metric, true, reverse);
    }
    Tensor pairwise_distance(const Tensor& a, const Tensor& b, DistanceMetric metric)
    {
        return TensorStream(a.device()).pairwiseDistance(a, b, metric).wait().front();
    }
    std::tuple<Tensor, Tensor> nearest2(const Tensor& a, const Tensor& b, DistanceMetric metric)
    {
        auto result = TensorStream(a.device()).nearest2(a, b, metric).wait();
        return {std::move(result[0]), std::move(result[1])};
    }
    Tensor popcount(const Tensor& input) { return internal::distance::count(input); }
}

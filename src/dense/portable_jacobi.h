#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "plamatrix/internal/dense/auto_backend.h"

namespace plamatrix::internal::detail
{
    template <typename Scalar> struct JacobiPairSchedule
    {
        std::vector<Scalar> pairs;
        std::vector<std::size_t> offsets;
        std::vector<std::size_t> counts;
    };

    template <typename Scalar> JacobiPairSchedule<Scalar> makeJacobiPairSchedule(Index size)
    {
        JacobiPairSchedule<Scalar> result;
        if (size < 2)
            return result;
        const Index participantCount = size + (size & 1);
        std::vector<Index> participants(static_cast<std::size_t>(participantCount));
        for (Index index = 0; index < participantCount; ++index)
            participants[static_cast<std::size_t>(index)] = index;
        for (Index round = 0; round < participantCount - 1; ++round)
        {
            result.offsets.push_back(result.pairs.size() / 2);
            std::size_t count = 0;
            for (Index pair = 0; pair < participantCount / 2; ++pair)
            {
                const Index first = participants[static_cast<std::size_t>(pair)];
                const Index second = participants[static_cast<std::size_t>(participantCount - 1 - pair)];
                if (first < size && second < size)
                {
                    result.pairs.push_back(static_cast<Scalar>(std::min(first, second)));
                    result.pairs.push_back(static_cast<Scalar>(std::max(first, second)));
                    ++count;
                }
            }
            result.counts.push_back(count);
            const Index last = participants.back();
            for (Index index = participantCount - 1; index > 1; --index)
                participants[static_cast<std::size_t>(index)] = participants[static_cast<std::size_t>(index - 1)];
            participants[1] = last;
        }
        return result;
    }

    template <typename Scalar>
    GpuSvdResult<Scalar>
    finalizePortableSvd(const std::vector<Scalar>& work, const std::vector<Scalar>& rawV, Index rows, Index columns)
    {
        const Index minor = std::min(rows, columns);
        std::vector<Scalar> norms(static_cast<std::size_t>(columns), Scalar{});
        std::vector<Index> order(static_cast<std::size_t>(columns));
        for (Index column = 0; column < columns; ++column)
        {
            Scalar squared{};
            for (Index row = 0; row < rows; ++row)
            {
                const Scalar value = work[static_cast<std::size_t>(row + column * rows)];
                squared += value * value;
            }
            norms[static_cast<std::size_t>(column)] = std::sqrt(std::max(Scalar{}, squared));
            order[static_cast<std::size_t>(column)] = column;
        }
        std::stable_sort(order.begin(),
                         order.end(),
                         [&norms](Index left, Index right)
                         { return norms[static_cast<std::size_t>(left)] > norms[static_cast<std::size_t>(right)]; });

        GpuSvdResult<Scalar> result;
        result.u.assign(static_cast<std::size_t>(rows * rows), Scalar{});
        result.v.assign(static_cast<std::size_t>(columns * columns), Scalar{});
        result.singular.resize(static_cast<std::size_t>(minor));
        for (Index column = 0; column < columns; ++column)
        {
            const Index source = order[static_cast<std::size_t>(column)];
            for (Index row = 0; row < columns; ++row)
                result.v[static_cast<std::size_t>(row + column * columns)] =
                    rawV[static_cast<std::size_t>(row + source * columns)];
        }
        const Scalar largest = columns == 0 ? Scalar{} : norms[static_cast<std::size_t>(order.front())];
        const Scalar threshold =
            std::numeric_limits<Scalar>::epsilon() * static_cast<Scalar>(std::max(rows, columns)) * largest;
        for (Index column = 0; column < rows; ++column)
        {
            bool fromDecomposition = false;
            if (column < minor)
            {
                const Index source = order[static_cast<std::size_t>(column)];
                const Scalar norm = norms[static_cast<std::size_t>(source)];
                result.singular[static_cast<std::size_t>(column)] = norm;
                if (norm > threshold)
                {
                    for (Index row = 0; row < rows; ++row)
                        result.u[static_cast<std::size_t>(row + column * rows)] =
                            work[static_cast<std::size_t>(row + source * rows)] / norm;
                    fromDecomposition = true;
                }
            }
            if (!fromDecomposition)
            {
                Scalar norm{};
                for (Index candidate = 0; candidate < rows && !(norm > threshold); ++candidate)
                {
                    for (Index row = 0; row < rows; ++row)
                        result.u[static_cast<std::size_t>(row + column * rows)] =
                            row == candidate ? Scalar{1} : Scalar{};
                    for (int pass = 0; pass < 2; ++pass)
                    {
                        for (Index previous = 0; previous < column; ++previous)
                        {
                            Scalar projection{};
                            for (Index row = 0; row < rows; ++row)
                                projection += result.u[static_cast<std::size_t>(row + previous * rows)] *
                                              result.u[static_cast<std::size_t>(row + column * rows)];
                            for (Index row = 0; row < rows; ++row)
                                result.u[static_cast<std::size_t>(row + column * rows)] -=
                                    projection * result.u[static_cast<std::size_t>(row + previous * rows)];
                        }
                    }
                    Scalar squared{};
                    for (Index row = 0; row < rows; ++row)
                    {
                        const Scalar value = result.u[static_cast<std::size_t>(row + column * rows)];
                        squared += value * value;
                    }
                    norm = std::sqrt(std::max(Scalar{}, squared));
                }
                if (!(norm > threshold))
                    throw Error(ErrorCode::BackendFailure, "GPU SVD failed to complete an orthogonal U basis");
                for (Index row = 0; row < rows; ++row)
                    result.u[static_cast<std::size_t>(row + column * rows)] /= norm;
            }
        }
        return result;
    }

    template <typename Scalar>
    GpuSelfAdjointEigenResult<Scalar>
    finalizePortableEigen(const std::vector<Scalar>& matrix, const std::vector<Scalar>& vectors, Index size)
    {
        std::vector<Index> order(static_cast<std::size_t>(size));
        for (Index index = 0; index < size; ++index)
            order[static_cast<std::size_t>(index)] = index;
        std::stable_sort(order.begin(),
                         order.end(),
                         [&matrix, size](Index left, Index right)
                         {
                             return matrix[static_cast<std::size_t>(left + left * size)] <
                                    matrix[static_cast<std::size_t>(right + right * size)];
                         });
        GpuSelfAdjointEigenResult<Scalar> result;
        result.values.resize(static_cast<std::size_t>(size));
        result.vectors.resize(static_cast<std::size_t>(size * size));
        for (Index column = 0; column < size; ++column)
        {
            const Index source = order[static_cast<std::size_t>(column)];
            result.values[static_cast<std::size_t>(column)] = matrix[static_cast<std::size_t>(source + source * size)];
            for (Index row = 0; row < size; ++row)
                result.vectors[static_cast<std::size_t>(row + column * size)] =
                    vectors[static_cast<std::size_t>(row + source * size)];
        }
        return result;
    }
} // namespace plamatrix::internal::detail

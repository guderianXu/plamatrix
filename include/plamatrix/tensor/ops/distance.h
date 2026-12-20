#pragma once

#include "plamatrix/tensor/batch.h"

#define PLAMATRIX_TENSOR_DISTANCE_API 1

namespace plamatrix::internal::batch
{
    struct StreamAccess;
}

namespace plamatrix::v1
{
    enum class DistanceMetric { SquaredL2, L2, Hamming };

    /// CPU or non-blocking CUDA submission stream. Copies share the same queue.
    /// Jobs retain their device inputs until completion. Do not mutate them or
    /// their aliases before wait(). Outputs are available only through wait().
    class PLAMATRIX_API TensorStream
    {
        friend struct internal::batch::StreamAccess;
        struct State;
        std::shared_ptr<State> _state;

    public:
        /// A concrete CPU or CUDA device is required. No implicit backend fallback.
        explicit TensorStream(Device device);
        Device device() const;

        /// Copy between this CUDA device and CPU. Upload snapshots borrowed host data
        /// before returning. Staging/allocation and packing strided inputs can block.
        TensorBatchJob transfer(const Tensor& input, Device target) const;
        /// Return one [queries, targets] tensor. Inputs are rank two with equal width.
        TensorBatchJob pairwiseDistance(const Tensor& queries, const Tensor& targets, DistanceMetric metric) const;
        /// Return [distances, indices] plus the reverse pair if requested. Each has
        /// two columns. Missing entries use index -1 and +infinity (Int64 max for Hamming).
        TensorBatchJob nearest2(const Tensor& queries, const Tensor& targets,
                                DistanceMetric metric, bool reverse = false) const;
    };

    /// Pairwise L2 or squared L2 for matching Float32/64 matrices, Hamming for
    /// UInt8, UInt16 or Int64 bit strings. Shape, dtype or device mismatches throw.
    PLAMATRIX_API Tensor pairwise_distance(const Tensor& queries, const Tensor& targets, DistanceMetric metric);
    /// Per-row two smallest distances and original Int64 target indices, ties by lower index.
    PLAMATRIX_API std::tuple<Tensor, Tensor> nearest2(const Tensor& queries, const Tensor& targets, DistanceMetric metric);
    /// Count set bits per element of a UInt8, UInt16 or Int64 tensor. Result is Int64.
    PLAMATRIX_API Tensor popcount(const Tensor& input);
}

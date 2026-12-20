#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <tuple>
#include <utility>
#include <vector>

#include "plamatrix/core/types.h"
#include "plamatrix/core/scalar.h"
#include "plamatrix/tensor/options.h"

namespace plamatrix::internal::tensor
{
    struct Storage;
    struct Access;
}

namespace plamatrix::v1
{
    /// Shared-storage, runtime-rank tensor. Copies alias; clone() copies values.
    /// Contiguous storage has the last dimension adjacent (C order).
    class PLAMATRIX_API Tensor
    {
    public:
        Tensor() noexcept = default;
        bool defined() const noexcept { return static_cast<bool>(_storage); }
        Index dim() const noexcept { return static_cast<Index>(_sizes.size()); }
        Index numel() const noexcept { return _numel; }
        const std::vector<Index>& sizes() const noexcept { return _sizes; }
        const std::vector<Index>& strides() const noexcept { return _strides; }
        /// Negative dimensions count from the last dimension; invalid dimensions throw.
        Index size(Index dimension) const;
        Index stride(Index dimension) const;
        ScalarType dtype() const;
        ScalarType scalar_type() const { return dtype(); }
        Device device() const;
        bool is_cpu() const { return device().is_cpu(); }
        bool is_cuda() const { return device().is_cuda(); }
        TensorOptions options() const;
        bool is_contiguous() const noexcept;

        /// View without copying. Incompatible strides/shapes throw invalid_argument.
        Tensor view(std::vector<Index> shape) const;
        /// Return a view when possible, otherwise materialize contiguous values.
        Tensor reshape(std::vector<Index> shape) const;
        Tensor permute(const std::vector<Index>& dimensions) const;
        Tensor transpose(Index first, Index second) const;
        /// Shared-storage views; dimensions/indices may be negative. slice requires positive step.
        Tensor slice(Index dim = 0, std::optional<Index> start = std::nullopt,
                     std::optional<Index> end = std::nullopt, Index step = 1) const;
        Tensor narrow(Index dim, Index start, Index length) const;
        Tensor select(Index dim, Index index) const;
        /// Append a window axis. Windows alias; copy_/scatter writes through internal overlaps are rejected.
        Tensor unfold(Index dim, Index size, Index step) const;
        Tensor contiguous() const;
        /// Copy values, preserving strides for the supported dense layouts.
        Tensor clone() const;
        /// Select k values and Int64 indices along dim (default last axis).
        /// Invalid dimensions/k throw; ties select the lower index. Outputs remain on this device.
        std::tuple<Tensor, Tensor> topk(Index k, Index dim = -1, bool largest = true, bool sorted = true) const;
        /// C-order nonzero coordinates, or selected flattened values; results stay on this device.
        Tensor nonzero() const;
        Tensor masked_select(const Tensor& mask) const;
        Tensor logical_and(const Tensor& other) const;
        Tensor logical_or(const Tensor& other) const;
        Tensor logical_not() const;
        Tensor eq(const Tensor& other) const;
        Tensor ne(const Tensor& other) const;
        Tensor gt(const Tensor& other) const;
        Tensor ge(const Tensor& other) const;
        Tensor lt(const Tensor& other) const;
        Tensor le(const Tensor& other) const;
        Tensor eq(double other) const;
        Tensor eq(Index other) const;
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Tensor eq(Integer other) const
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (other > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Tensor scalar exceeds Int64 range");
            }
            return eq(static_cast<Index>(other));
        }
        Tensor ne(double other) const;
        Tensor ne(Index other) const;
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Tensor ne(Integer other) const
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (other > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Tensor scalar exceeds Int64 range");
            }
            return ne(static_cast<Index>(other));
        }
        Tensor gt(double other) const;
        Tensor gt(Index other) const;
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Tensor gt(Integer other) const
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (other > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Tensor scalar exceeds Int64 range");
            }
            return gt(static_cast<Index>(other));
        }
        Tensor ge(double other) const;
        Tensor ge(Index other) const;
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Tensor ge(Integer other) const
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (other > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Tensor scalar exceeds Int64 range");
            }
            return ge(static_cast<Index>(other));
        }
        Tensor lt(double other) const;
        Tensor lt(Index other) const;
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Tensor lt(Integer other) const
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (other > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Tensor scalar exceeds Int64 range");
            }
            return lt(static_cast<Index>(other));
        }
        Tensor le(double other) const;
        Tensor le(Index other) const;
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
        Tensor le(Integer other) const
        {
            if constexpr (std::is_unsigned_v<Integer>)
            {
                if (other > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                    throw std::out_of_range("Tensor scalar exceeds Int64 range");
            }
            return le(static_cast<Index>(other));
        }
        /// Elementwise operations broadcast; all operands must be on the same device.
        Tensor add(const Tensor& other, Scalar alpha = 1) const;
        Tensor add(Scalar other, Scalar alpha = 1) const;
        Tensor sub(const Tensor& other, Scalar alpha = 1) const;
        Tensor sub(Scalar other, Scalar alpha = 1) const;
        Tensor mul(const Tensor& other) const;
        Tensor mul(Scalar other) const;
        Tensor div(const Tensor& other) const;
        Tensor div(Scalar other) const;
        Tensor atan2(const Tensor& other) const;
        Tensor atan2(Scalar other) const;
        Tensor remainder(const Tensor& other) const;
        Tensor remainder(Scalar other) const;
        Tensor bitwise_xor(const Tensor& other) const;
        Tensor bitwise_xor(Scalar other) const;
        Tensor bitwise_and(const Tensor& other) const;
        Tensor bitwise_and(Scalar other) const;
        Tensor bitwise_left_shift(const Tensor& other) const;
        Tensor bitwise_left_shift(Scalar other) const;
        Tensor bitwise_right_shift(const Tensor& other) const;
        Tensor bitwise_right_shift(Scalar other) const;
        Tensor neg() const;
        Tensor abs() const;
        Tensor sqrt() const;
        Tensor exp() const;
        Tensor sin() const;
        Tensor cos() const;
        Tensor floor() const;
        Tensor round() const;
        Tensor isfinite() const;
        Tensor clamp(std::optional<Scalar> min = std::nullopt, std::optional<Scalar> max = std::nullopt) const;
        Tensor masked_fill(const Tensor& mask, Scalar value) const;
        Tensor& masked_fill_(const Tensor& mask, Scalar value);
        /// Sum promotes integral/Bool inputs to Int64 unless dtype is specified.
        Tensor sum(std::optional<ScalarType> dtype = std::nullopt) const;
        Tensor sum(const std::vector<Index>& dims, bool keepdim = false, std::optional<ScalarType> dtype = std::nullopt) const;
        Tensor sum(Index dim, bool keepdim = false, std::optional<ScalarType> dtype = std::nullopt) const;
        /// Axis extrema return values and Int64 indices; ties choose the first index.
        std::tuple<Tensor, Tensor> max(Index dim, bool keepdim = false) const;
        std::tuple<Tensor, Tensor> min(Index dim, bool keepdim = false) const;
        Tensor max() const;
        Tensor min() const;
        Tensor index_select(Index dim, const Tensor& index) const;
        Tensor gather(Index dim, const Tensor& index, bool sparse_grad = false) const;
        /// Repeated indices accumulate. index/src do not broadcast; internal overlap is rejected.
        Tensor& scatter_add_(Index dim, const Tensor& index, const Tensor& src);
        Tensor matmul(const Tensor& other) const;
        /// Convert explicitly specified properties, preserving other properties and dense strides.
        /// Unchanged requests alias unless copy=true. non_blocking is accepted; execution is synchronous.
        Tensor to(Device target, bool non_blocking = false, bool copy = false) const;
        Tensor to(DeviceType target, bool non_blocking = false, bool copy = false) const
        {
            return to(Device(target), non_blocking, copy);
        }
        Tensor to(ScalarType target, bool non_blocking = false, bool copy = false) const;
        Tensor to(Device target, ScalarType dtype, bool non_blocking = false, bool copy = false) const;
        Tensor to(TensorOptions target, bool non_blocking = false, bool copy = false) const;
        Tensor to(const Tensor& other, bool non_blocking = false, bool copy = false) const;
        Tensor cpu() const { return to(Device(kCPU)); }
        Tensor cuda(int index = 0) const { return to(Device(kCUDA, index)); }
        /// Fill/copy logical values. copy_ broadcasts source to this shape and converts dtype/device.
        /// Overlapping source views are snapshotted. non_blocking currently completes synchronously.
        Tensor& fill_(double value);
        Tensor& fill_(Index value);
        template <typename Integer, std::enable_if_t<std::is_integral_v<Integer> &&
                                                     std::is_signed_v<Integer>, int> = 0>
        Tensor& fill_(Integer value) { return fill_(static_cast<Index>(value)); }
        Tensor& zero_() { return fill_(0); }
        Tensor& copy_(const Tensor& source, bool non_blocking = false);
        /// Wait for this device; reports execution errors. Current tensor kernels are synchronous.
        void synchronize() const;

        /// CPU/CUDA address of the first element; never downloads. Portable buffers have no pointer.
        template <typename Scalar> Scalar* data_ptr() const
        {
            static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double> ||
                          std::is_same_v<Scalar, Index> || std::is_same_v<Scalar, bool> ||
                          std::is_same_v<Scalar, std::uint8_t> || std::is_same_v<Scalar, std::uint16_t> ||
                          std::is_same_v<Scalar, std::int32_t>);
            const auto expected = std::is_same_v<Scalar, float> ? kFloat32 :
                                  std::is_same_v<Scalar, double> ? kFloat64 :
                                  std::is_same_v<Scalar, bool> ? kBool :
                                  std::is_same_v<Scalar, std::uint8_t> ? kUInt8 :
                                  std::is_same_v<Scalar, std::uint16_t> ? kUInt16 :
                                  std::is_same_v<Scalar, std::int32_t> ? kInt32 : kInt64;
            if (dtype() != expected) throw std::invalid_argument("Tensor data_ptr dtype mismatch");
            return static_cast<Scalar*>(dataPointer());
        }
        /// Read a single-element tensor, synchronizing/transferring as necessary.
        template <typename Scalar> Scalar item() const
        {
            if (numel() != 1) throw std::invalid_argument("Tensor item requires one element");
            const auto host = cpu().contiguous();
            if (host.dtype() == kBool) return static_cast<Scalar>(*host.data_ptr<bool>());
            if (host.dtype() == kUInt8) return static_cast<Scalar>(*host.data_ptr<std::uint8_t>());
            if (host.dtype() == kUInt16) return static_cast<Scalar>(*host.data_ptr<std::uint16_t>());
            if (host.dtype() == kInt32) return static_cast<Scalar>(*host.data_ptr<std::int32_t>());
            if (host.dtype() == kInt64) return static_cast<Scalar>(*host.data_ptr<Index>());
            return host.dtype() == kFloat32 ? static_cast<Scalar>(*host.data_ptr<float>())
                                           : static_cast<Scalar>(*host.data_ptr<double>());
        }

    private:
        friend struct internal::tensor::Access;
        void* dataPointer() const;
        std::shared_ptr<internal::tensor::Storage> _storage;
        std::vector<Index> _sizes;
        std::vector<Index> _strides;
        Index _offset = 0;
        Index _numel = 0;
    };

    /// Allocate uninitialized storage; invalid sizes and overflowing products throw.
    PLAMATRIX_API Tensor empty(std::vector<Index> shape, TensorOptions options = {});
    PLAMATRIX_API Tensor zeros(std::vector<Index> shape, TensorOptions options = {});
    PLAMATRIX_API Tensor ones(std::vector<Index> shape, TensorOptions options = {});
    PLAMATRIX_API Tensor full(std::vector<Index> shape, double value, TensorOptions options = {});
    /// Integral fill avoids rounding Int64 values through double.
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer> &&
                                                 std::is_signed_v<Integer>, int> = 0>
    Tensor full(std::vector<Index> shape, Integer value, TensorOptions options = {})
    {
        auto result = empty(std::move(shape), options);
        result.fill_(static_cast<Index>(value));
        return result;
    }
    /// Standard normal samples. Generation is on CPU followed by upload to the selected device.
    PLAMATRIX_API Tensor randn(std::vector<Index> shape, TensorOptions options = {});
    /// Borrow contiguous CPU memory. Caller retains lifetime; no implicit upload or ownership transfer.
    PLAMATRIX_API Tensor from_blob(void* data, std::vector<Index> shape,
                                   TensorOptions options = TensorOptions().device(kCPU));
}

#pragma once
#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Broadcast same-device operands to an independent result; incompatible shapes/dtypes throw.
    /// Numeric dtype promotion applies; alpha scales the second add/sub operand.
    PLAMATRIX_API Tensor add(const Tensor& input, const Tensor& other, Scalar alpha = 1);
    PLAMATRIX_API Tensor add(const Tensor& input, Scalar other, Scalar alpha = 1);
    PLAMATRIX_API Tensor sub(const Tensor& input, const Tensor& other, Scalar alpha = 1);
    PLAMATRIX_API Tensor sub(const Tensor& input, Scalar other, Scalar alpha = 1);
    PLAMATRIX_API Tensor mul(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor mul(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor div(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor div(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor atan2(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor atan2(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor remainder(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor remainder(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor bitwise_xor(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor bitwise_xor(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor bitwise_and(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor bitwise_and(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor bitwise_left_shift(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor bitwise_left_shift(const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor bitwise_right_shift(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor bitwise_right_shift(const Tensor& input, Scalar other);
    /// Same-shape numeric transforms; transcendental operations promote integral inputs to float.
    PLAMATRIX_API Tensor neg(const Tensor& input);
    PLAMATRIX_API Tensor abs(const Tensor& input);
    PLAMATRIX_API Tensor sqrt(const Tensor& input);
    PLAMATRIX_API Tensor exp(const Tensor& input);
    PLAMATRIX_API Tensor sin(const Tensor& input);
    PLAMATRIX_API Tensor cos(const Tensor& input);
    PLAMATRIX_API Tensor floor(const Tensor& input);
    PLAMATRIX_API Tensor round(const Tensor& input);
    /// Same-shape Bool result; true for finite values and every integral/Bool element.
    PLAMATRIX_API Tensor isfinite(const Tensor& input);
    /// Clamp inclusively; require at least one bound. NaNs propagate, min>max selects max.
    PLAMATRIX_API Tensor clamp(const Tensor& input, std::optional<Scalar> min = std::nullopt,
                               std::optional<Scalar> max = std::nullopt);
    /// Broadcast three operands; condition must be Bool on the same device as the value tensors.
    PLAMATRIX_API Tensor where(const Tensor& condition, const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor where(const Tensor& condition, const Tensor& input, Scalar other);
    PLAMATRIX_API Tensor where(const Tensor& condition, Scalar input, const Tensor& other);
    PLAMATRIX_API Tensor where(const Tensor& condition, Scalar input, Scalar other);
    /// Preserve input shape/dtype and replace true Bool-mask entries; mask must broadcast to input.
    PLAMATRIX_API Tensor masked_fill(const Tensor& input, const Tensor& mask, Scalar value);
    inline Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }
    inline Tensor operator+(const Tensor& a, Scalar b) { return add(a, b); }
    inline Tensor operator+(Scalar a, const Tensor& b) { return add(b, a); }
    inline Tensor operator-(const Tensor& a, const Tensor& b) { return sub(a, b); }
    inline Tensor operator-(const Tensor& a, Scalar b) { return sub(a, b); }
    PLAMATRIX_API Tensor operator-(Scalar a, const Tensor& b);
    inline Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }
    inline Tensor operator*(const Tensor& a, Scalar b) { return mul(a, b); }
    inline Tensor operator*(Scalar a, const Tensor& b) { return mul(b, a); }
    inline Tensor operator/(const Tensor& a, const Tensor& b) { return div(a, b); }
    inline Tensor operator/(const Tensor& a, Scalar b) { return div(a, b); }
    PLAMATRIX_API Tensor operator/(Scalar a, const Tensor& b);
    inline Tensor operator-(const Tensor& a) { return neg(a); }
}

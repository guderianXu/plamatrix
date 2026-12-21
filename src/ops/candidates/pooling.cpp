#include <algorithm>
#include <cmath>
#include <limits>
#include "cuda_pooling.h"
#include "plamatrix/internal/ops/candidates.h"
#include "plamatrix/nn/functional/pooling.h"
#include "plamatrix/tensor/ops/extrema.h"

namespace plamatrix::v1
{
    namespace impl = internal::candidates;
    namespace
    {
        void validate(const Tensor& input, Index spatial)
        {
            if (input.dtype() != kFloat32 && input.dtype() != kFloat64)
                throw std::invalid_argument("Neighborhood operations require floating dtype");
            if (input.dim() < spatial || input.dim() > spatial + 2)
                throw std::invalid_argument("Neighborhood input rank mismatch");
            for (Index i = std::max<Index>(0, input.dim() - spatial - 1); i < input.dim(); ++i)
                if (input.size(i) <= 0) throw std::invalid_argument("Channels/spatial axes must be nonempty");
        }
        template <std::size_t D>
        Tensor pool(const Tensor& input, const nn::MaxPoolOptions<D>& options)
        {
            validate(input, D);
            if (input.dim() < static_cast<Index>(D + 1)) throw std::invalid_argument("max_pool requires channels");
            impl::Neighborhood p;
            auto shape = input.sizes();
            for (std::size_t j = 0; j < D; ++j)
            {
                const auto axis = j + 3 - D;
                const auto length = shape[shape.size() - D + j];
                const auto k = options.kernel_size()[j], s = options.stride()[j];
                const auto pad = options.padding()[j], d = options.dilation()[j];
                if (k <= 0 || s <= 0 || d <= 0 || pad < 0 || pad > k / 2)
                    throw std::invalid_argument("Invalid max_pool kernel/stride/padding/dilation");
                const auto effective = internal::tensor::checkedMultiply(d, k - 1);
                if (length > std::numeric_limits<Index>::max() - 2 * pad - s)
                    throw std::overflow_error("max_pool geometry overflows Index");
                const auto numerator = length + 2 * pad - effective - 1 + (options.ceil_mode() ? s - 1 : 0);
                auto out = numerator / s + (numerator < 0 && numerator % s != 0 ? -1 : 0) + 1;
                if (options.ceil_mode() && out > 0 && (out - 1) * s >= length + pad) --out;
                if (out <= 0) throw std::invalid_argument("max_pool output size must be positive");
                p.input[axis] = length; p.output[axis] = out; p.kernel[axis] = k;
                p.stride[axis] = s; p.padding[axis] = pad; p.dilation[axis] = d;
                shape[shape.size() - D + j] = out;
            }
            auto result = internal::tensor::emptyForWrite(shape, input.options());
            p.count = result.numel();
            const auto x = input.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
            if constexpr (D == 2)
            {
                if (impl::pool2dCuda(x, result, p)) return result;
            }
#endif
            impl::neighborhood(x, result, p);
            return result;
        }
        Tensor extrema(const Tensor& input, const LocalExtremaOptions& options, Index spatial)
        {
            validate(input, spatial);
            if (options.kernel_size() < 3 || options.kernel_size() % 2 != 1 ||
                !std::isfinite(options.threshold()) || options.threshold() < 0 ||
                (!options.maxima() && !options.minima()))
                throw std::invalid_argument("Extrema requires odd kernel >=3 and finite nonnegative threshold");
            impl::Neighborhood p;
            p.extrema = 1; p.strict = options.strict(); p.border = options.exclude_border();
            p.mode = (options.maxima() ? 1u : 0u) | (options.minima() ? 2u : 0u);
            p.threshold = options.threshold(); p.count = input.numel();
            for (Index i = 0; i < spatial; ++i)
            {
                const auto a = 3 - spatial + i;
                p.input[a] = p.output[a] = input.size(input.dim() - spatial + i);
                p.kernel[a] = options.kernel_size(); p.padding[a] = options.kernel_size() / 2;
            }
            auto result = internal::tensor::emptyForWrite(input.sizes(), input.options().dtype(kBool));
            const auto x = input.contiguous();
            impl::neighborhood(x, result, p);
            return result;
        }
    }
    Tensor local_extrema2d(const Tensor& x, const LocalExtremaOptions& o) { return extrema(x, o, 2); }
    Tensor local_extrema3d(const Tensor& x, const LocalExtremaOptions& o) { return extrema(x, o, 3); }
    namespace nn::functional
    {
        Tensor max_pool2d(const Tensor& x, const MaxPool2dFuncOptions& o) { return pool(x, o); }
        Tensor max_pool3d(const Tensor& x, const MaxPool3dFuncOptions& o) { return pool(x, o); }
    }
}

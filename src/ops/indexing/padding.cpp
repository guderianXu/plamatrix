#include <algorithm>
#include <limits>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/nn/functional/padding.h"
#include "padding_cuda.h"

namespace plamatrix::v1::nn::functional
{
    PadFuncOptions& PadFuncOptions::mode(const std::string& mode)
    {
        if (mode == "constant") _mode = kConstant;
        else if (mode == "replicate") _mode = kReplicate;
        else if (mode == "reflect") _mode = kReflect;
        else if (mode == "circular") _mode = kCircular;
        else throw std::invalid_argument("Unknown padding mode");
        return *this;
    }
    Tensor pad(const Tensor& input, const PadFuncOptions& options)
    {
        namespace impl = internal::tensorops;
        const auto& pads = options.pad();
        if (options.mode() < kConstant || options.mode() > kCircular) throw std::invalid_argument("Invalid padding mode");
        if (pads.size() % 2 != 0 || pads.size() / 2 > input.sizes().size())
            throw std::invalid_argument("pad requires pairs for at most input rank axes");
        const auto axes = static_cast<Index>(pads.size() / 2);
        if (options.mode() != kConstant && (axes < 1 || axes > 3 ||
            (input.dim() != axes + 1 && input.dim() != axes + 2)))
            throw std::invalid_argument("Nonconstant padding requires 1..3 spatial axes and CHW/NCHW-style ranks");
        if (options.mode() != kConstant && options.value() != 0)
            throw std::invalid_argument("Only constant padding accepts a nonzero value");
        auto shape = input.sizes();
        auto source = input;
        std::vector<Index> before(shape.size(), 0);
        for (Index j = 0; j < axes; ++j)
        {
            const auto d = input.dim() - 1 - j;
            const auto left = pads[2 * j], right = pads[2 * j + 1];
            if (left < -shape[d] || right < -shape[d]) throw std::invalid_argument("Padding crop exceeds input size");
            // Avoid signed overflow, including INT64_MIN padding.
            const long double length = static_cast<long double>(shape[d]) + left + right;
            if (length < 0 || length >= static_cast<long double>(std::numeric_limits<Index>::max()))
                throw std::invalid_argument("Padding produces invalid/overflowing output size");
            if (left == std::numeric_limits<Index>::min() || right == std::numeric_limits<Index>::min())
                throw std::invalid_argument("Padding exceeds coordinate range");
            if (options.mode() == kReflect && (left >= shape[d] || right >= shape[d]))
                throw std::invalid_argument("Reflection padding must be smaller than input dimension");
            if (options.mode() == kCircular && (left > shape[d] || right > shape[d]))
                throw std::invalid_argument("Circular padding cannot wrap more than once");
            if (options.mode() != kConstant && (shape[d] <= 0 || length <= 0))
                throw std::invalid_argument("Nonconstant padding requires nonempty spatial dimensions");
            shape[d] = static_cast<Index>(length); before[d] = left;
            if (options.mode() == kCircular)
            {
                const auto crop_left = left < 0 ? -left : 0, crop_right = right < 0 ? -right : 0;
                source = source.narrow(d, crop_left, input.size(d) - crop_left - crop_right);
                if (source.size(d) == 0) throw std::invalid_argument("Cannot wrap an empty cropped dimension");
                before[d] = std::max<Index>(left, 0);
            }
        }
        auto result = empty(shape, input.options());
#ifdef PLAMATRIX_WITH_CUDA
        if (options.mode() == kReplicate && axes == 2 && impl::replicatePadCuda(source, result, before)) return result;
#endif
        auto value = impl::scalar(options.value(), input.options());
        auto t = impl::task(source, value, source, result);
        t.parameters.kind = impl::Kind::Pad; t.parameters.op = static_cast<int>(options.mode());
        t.metadata.insert(t.metadata.end(), source.sizes().begin(), source.sizes().end());
        t.metadata.insert(t.metadata.end(), before.begin(), before.end());
        impl::run(t);
        return result;
    }
}

#include "plamatrix/internal/ops/convolution.h"

#include <algorithm>
#include <limits>

namespace plamatrix::internal::convolution
{
    using tensor::Access;
    using tensor::Storage;
    using tensor::scalarBytes;
    using tensor::checkedMultiply;
    using tensor::checkedProduct;
    namespace
    {
        Index checkedAdd(Index left, Index right)
        {
            if (left > std::numeric_limits<Index>::max() - right)
                throw std::overflow_error("Conv2d dimension addition overflows Index");
            return left + right;
        }

        Index outputSize(Index input, Index kernel, Index stride, Index padding, Index dilation)
        {
            if (input <= 0 || kernel <= 0 || stride <= 0 || padding < 0 || dilation <= 0)
                throw std::invalid_argument("Conv2d dimensions/stride/dilation must be positive; padding nonnegative");
            const auto effective = checkedAdd(checkedMultiply(kernel - 1, dilation), 1);
            const auto padded = checkedAdd(input, checkedMultiply(padding, 2));
            if (padded < effective) throw std::invalid_argument("Conv2d kernel exceeds padded input");
            return checkedAdd((padded - effective) / stride, 1);
        }

        ConvShape validate(const Tensor& input, const Tensor& weight, const ConvOptions& options)
        {
            if (input.defined() && input.dtype() != kFloat32 && input.dtype() != kFloat64)
                throw std::invalid_argument("Conv2d requires floating dtype");
            if (!input.defined() || !weight.defined() || input.dim() != 4 || weight.dim() != 4)
                throw std::invalid_argument("Conv2d expects NCHW input and OIHW weight tensors");
            if (input.dtype() != weight.dtype() || input.device() != weight.device())
                throw std::invalid_argument("Conv2d operands must have matching device and dtype");
            const auto groups = options.groups;
            if (groups <= 0 || input.size(1) <= 0 || weight.size(0) <= 0 ||
                input.size(1) % groups != 0 || weight.size(0) % groups != 0 ||
                weight.size(1) != input.size(1) / groups)
                throw std::invalid_argument("Conv2d channel/group mismatch");
            const auto& bias = options.bias;
            if (bias.defined() && (bias.dim() != 1 || bias.size(0) != weight.size(0) ||
                bias.dtype() != input.dtype() || bias.device() != input.device()))
                throw std::invalid_argument("Conv2d bias must be [Cout] with matching device and dtype");
            ConvShape shape{input.size(0), input.size(1), input.size(2), input.size(3),
                            weight.size(0), weight.size(2), weight.size(3), 0, 0, 0, weight.size(0) / groups};
            shape.oh = outputSize(shape.ih, shape.kh, options.stride[0], options.padding[0], options.dilation[0]);
            shape.ow = outputSize(shape.iw, shape.kw, options.stride[1], options.padding[1], options.dilation[1]);
            shape.inner = checkedMultiply(checkedMultiply(weight.size(1), shape.kh), shape.kw);
            checkedProduct(shape.outputShape());
            return shape;
        }

        void reserveWorkspace(const Tensor& input, const ConvShape& shape,
                              const ConvOptions& options, ConvWorkspace& workspace)
        {
            const auto& storage = Access::storage(input);
            if (workspace.context != storage.context || workspace.dtype != input.dtype()) workspace.reset();
            workspace.context = storage.context;
            workspace.dtype = input.dtype();
            if (shape.pointwise(options))
            {
                workspace.patches.reset();
                workspace.product.reset();
                workspace.bytes = 0;
                workspace.tile_capacity = checkedMultiply(shape.oh, shape.ow);
                return;
            }
            const auto scalar_bytes = scalarBytes(input.dtype());
            const auto entries = checkedAdd(shape.inner, shape.outputs_per_group);
            if (static_cast<std::uint64_t>(entries) > std::numeric_limits<std::size_t>::max() / scalar_bytes)
                throw std::overflow_error("Conv2d workspace row size overflows size_t");
            const auto bytes_per_position = static_cast<std::size_t>(entries) * scalar_bytes;
            const auto budget = options.workspace_limit_bytes;
            const auto positions = checkedMultiply(shape.oh, shape.ow);
            auto tile = static_cast<Index>(std::min<std::uint64_t>(budget / bytes_per_position,
                                                                  static_cast<std::uint64_t>(positions)));
            if (!input.device().is_cpu())
                tile = std::min<Index>(tile, std::numeric_limits<std::uint32_t>::max() / entries);
            if (tile == 0) throw std::invalid_argument("Conv2d workspace budget cannot hold one output position");
            if (shape.smallDepthwise(options) && (input.is_cpu() || input.is_cuda()))
            {
                workspace.patches.reset();
                workspace.product.reset();
                workspace.backend_state.reset();
                workspace.bytes = 0;
                workspace.tile_capacity = positions;
                return;
            }
            const auto patch_count = checkedMultiply(tile, shape.inner);
            const auto product_count = checkedMultiply(tile, shape.outputs_per_group);
            workspace.tile_capacity = tile;
            if (workspace.patches && workspace.patches->count >= patch_count &&
                workspace.product->count >= product_count && workspace.bytes <= budget) return;
            // Release old scratch before growing so the budget also bounds retained algorithm storage.
            workspace.patches.reset();
            workspace.product.reset();
            workspace.bytes = 0;
            auto patches = std::make_shared<Storage>(storage.context, input.dtype(), patch_count);
            auto product = std::make_shared<Storage>(storage.context, input.dtype(), product_count);
            workspace.patches = std::move(patches);
            workspace.product = std::move(product);
            workspace.bytes = static_cast<std::size_t>(tile) * bytes_per_position;
        }

        bool overlaps(const Tensor& left, const Tensor& right)
        {
            const auto& a = Access::storage(left);
            const auto& b = Access::storage(right);
            if (&a == &b) return true;
            if (!left.device().is_cpu() || !right.device().is_cpu() || a.count == 0 || b.count == 0) return false;
            const auto first = reinterpret_cast<std::uintptr_t>(a.pointer());
            const auto second = reinterpret_cast<std::uintptr_t>(b.pointer());
            const auto a_bytes = static_cast<std::uint64_t>(a.count) * scalarBytes(a.dtype);
            const auto b_bytes = static_cast<std::uint64_t>(b.count) * scalarBytes(b.dtype);
            return first <= second ? second - first < a_bytes : first - second < b_bytes;
        }
    }

    bool ConvShape::pointwise(const ConvOptions& options) const
    {
        return kh == 1 && kw == 1 && options.padding == std::array<Index, 2>{0, 0} &&
               options.stride == std::array<Index, 2>{1, 1};
    }

    bool ConvShape::smallDepthwise(const ConvOptions& options) const
    {
        const auto small = [](Index k) { return k == 3 || k == 5 || k == 7; };
        return ic == options.groups && outputs_per_group == 1 &&
               options.stride == std::array<Index, 2>{1, 1} &&
               options.dilation == std::array<Index, 2>{1, 1} &&
               ((kh == kw && small(kh)) || (kh == 1 && small(kw)) || (kw == 1 && small(kh)));
    }

    void ConvWorkspace::reset()
    {
        backend_state.reset();
        patches.reset();
        product.reset();
        context.reset();
        bytes = 0;
        tile_capacity = 0;
    }

    void runConv2d(const Tensor& input, const Tensor& weight, Tensor& output,
                   const ConvOptions& options, ConvWorkspace& workspace)
    {
        const auto shape = validate(input, weight, options);
        if (output.defined() && (overlaps(output, input) || overlaps(output, weight) ||
            (options.bias.defined() && overlaps(output, options.bias))))
            throw std::invalid_argument("Conv2d output may not alias input, weight or bias");
        if (shape.n == 0)
        {
            output = empty(shape.outputShape(), input.options());
            workspace.reset();
            return;
        }
        // Normalize unusual views once; contiguous device inputs never round-trip through the host.
        const auto x = input.contiguous();
        const auto w = weight.contiguous();
        const auto b = options.bias.defined() ? options.bias.contiguous() : Tensor();
        auto& storage = Access::storage(x);
        std::lock_guard<std::recursive_mutex> lock(storage.context->mutex);
        reserveWorkspace(x, shape, options, workspace);
        if (!output.defined() || output.sizes() != shape.outputShape() || output.dtype() != input.dtype() ||
            output.device() != input.device() || !output.is_contiguous())
            output = empty(shape.outputShape(), input.options());
        if (output.numel() == 0) return;
        if (input.device().is_cpu()) convCpu(x, w, b, output, shape, options, workspace);
        else convDevice(x, w, b, output, shape, options, workspace);
    }
}

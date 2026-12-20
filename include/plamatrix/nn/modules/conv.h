#pragma once

#include <memory>

#include "plamatrix/nn/functional/conv.h"

namespace plamatrix::internal::convolution
{
    struct ConvWorkspace;
}

namespace plamatrix::v1::nn
{
    /// Forward-only convolution module. Owns parameter handles and reusable scratch.
    /// Parameters use Kaiming-uniform initialization; bias uses +/-1/sqrt(fan_in).
    /// One instance is not concurrently callable. Copying is disabled; moving is supported.
    class PLAMATRIX_API Conv2d
    {
    public:
        explicit Conv2d(Conv2dOptions options);
        ~Conv2d();
        Conv2d(Conv2d&&) noexcept;
        Conv2d& operator=(Conv2d&&) noexcept;
        Conv2d(const Conv2d&) = delete;
        Conv2d& operator=(const Conv2d&) = delete;

        Tensor forward(const Tensor& input);
        Tensor operator()(const Tensor& input) { return forward(input); }
        void apply(const Tensor& input, Tensor& output);
        Conv2d& to(Device device);
        Conv2d& to(ScalarType dtype);
        const Conv2dOptions& options() const noexcept { return _options; }
        std::size_t workspaceBytes() const noexcept;

        Tensor weight;
        Tensor bias;
    private:
        Conv2dOptions _options;
        std::unique_ptr<internal::convolution::ConvWorkspace> _workspace;
    };
}

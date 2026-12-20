#pragma once

#include <array>

#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::convolution
{
    // Logical operator configuration. No public nn/module dependency is allowed here.
    struct ConvOptions
    {
        std::array<Index, 2> stride{1, 1};
        std::array<Index, 2> padding{0, 0};
        std::array<Index, 2> dilation{1, 1};
        Index groups = 1;
        std::size_t workspace_limit_bytes = 64 * 1024 * 1024;
        Tensor bias;
    };

    // Identical std430/OpenCL/CUDA layout. Device bounds are checked before narrowing.
    struct ConvParameters
    {
        std::uint32_t ih, iw, ic, oc, kh, kw, oh, ow;
        std::uint32_t sh, sw, dh, dw, ph, pw, groups;
        std::uint32_t batch = 0, group = 0, start = 0, tile = 0, inner = 0;
        std::uint32_t has_bias = 0, pointwise = 0, operation = 0;
    };
    static_assert(sizeof(ConvParameters) == 23 * sizeof(std::uint32_t), "Conv2d kernel parameter layout mismatch");

    struct ConvShape
    {
        Index n, ic, ih, iw, oc, kh, kw, oh, ow, inner, outputs_per_group;
        std::vector<Index> outputShape() const { return {n, oc, oh, ow}; }
        bool pointwise(const ConvOptions& options) const;
        bool smallDepthwise(const ConvOptions& options) const;
    };

    struct ConvWorkspace
    {
        std::shared_ptr<tensor::Storage> patches;
        std::shared_ptr<tensor::Storage> product;
        std::shared_ptr<void> backend_state;
        std::shared_ptr<tensor::Context> context;
        ScalarType dtype = kFloat32;
        std::size_t bytes = 0;
        Index tile_capacity = 0;
        void reset();
    };

    void runConv2d(const Tensor& input, const Tensor& weight, Tensor& output,
                   const ConvOptions& options, ConvWorkspace& workspace);
    void convCpu(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                 const ConvShape& shape, const ConvOptions& options,
                 ConvWorkspace& workspace);
    void convCpuDirect(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                       const ConvShape& shape, const ConvOptions& options);
    void convDevice(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                    const ConvShape& shape, const ConvOptions& options,
                    ConvWorkspace& workspace);
#ifdef PLAMATRIX_WITH_CUDA
    void convCudaDirect(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                        const ConvShape& shape, ConvParameters parameters);
    void convCuda(const tensor::Storage& input, const tensor::Storage& weight, const tensor::Storage* bias,
                  tensor::Storage& output, ConvParameters parameters, ConvWorkspace& workspace);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
    void convOpenCl(const tensor::Storage& input, const tensor::Storage& weight, const tensor::Storage* bias,
                    tensor::Storage& output, ConvParameters parameters, ConvWorkspace& workspace);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
    void convVulkan(const tensor::Storage& input, const tensor::Storage& weight, const tensor::Storage* bias,
                    tensor::Storage& output, ConvParameters parameters, ConvWorkspace& workspace);
#endif
}

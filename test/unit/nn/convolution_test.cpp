#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include <plamatrix/nn.h>
#include <plamatrix/internal/tensor/storage.h>

namespace
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
    using Parameter = std::tuple<pm::DeviceType, pm::ScalarType>;

    pm::Tensor pattern(std::vector<pm::Index> shape, pm::ScalarType dtype, int seed)
    {
        auto result = pm::empty(std::move(shape), pm::TensorOptions().dtype(dtype).device(pm::kCPU));
        for (pm::Index i = 0; i < result.numel(); ++i)
        {
            const auto value = static_cast<double>((i * 7 + seed) % 23 - 11) / 17;
            if (dtype == pm::kFloat32) result.data_ptr<float>()[i] = static_cast<float>(value);
            else result.data_ptr<double>()[i] = value;
        }
        return result;
    }

    double at(const pm::Tensor& host, pm::Index index)
    {
        return host.dtype() == pm::kFloat32 ? host.data_ptr<float>()[index] : host.data_ptr<double>()[index];
    }

    // Independent direct convolution in long double; no im2col, GEMM or production shape helper.
    void expectReference(const pm::Tensor& input, const pm::Tensor& weight, const pm::Tensor& bias,
                         const pm::Tensor& output, const F::Conv2dFuncOptions& options)
    {
        const auto x = input.cpu().contiguous(), w = weight.cpu().contiguous();
        const auto b = bias.defined() ? bias.cpu() : pm::Tensor();
        const auto y = output.cpu();
        const auto ic = x.size(1), ih = x.size(2), iw = x.size(3), oc = w.size(0);
        const auto kh = w.size(2), kw = w.size(3), cpg = ic / options.groups(), opg = oc / options.groups();
        const auto oh = (ih + 2 * options.padding()[0] - options.dilation()[0] * (kh - 1) - 1) / options.stride()[0] + 1;
        const auto ow = (iw + 2 * options.padding()[1] - options.dilation()[1] * (kw - 1) - 1) / options.stride()[1] + 1;
        ASSERT_EQ(y.sizes(), (std::vector<pm::Index>{x.size(0), oc, oh, ow}));
        for (pm::Index n = 0; n < x.size(0); ++n)
        for (pm::Index o = 0; o < oc; ++o)
        for (pm::Index r = 0; r < oh; ++r)
        for (pm::Index s = 0; s < ow; ++s)
        {
            long double sum = b.defined() ? at(b, o) : 0;
            for (pm::Index c = 0; c < cpg; ++c)
            for (pm::Index kr = 0; kr < kh; ++kr)
            for (pm::Index ks = 0; ks < kw; ++ks)
            {
                const auto ir = r * options.stride()[0] - options.padding()[0] + kr * options.dilation()[0];
                const auto is = s * options.stride()[1] - options.padding()[1] + ks * options.dilation()[1];
                if (ir < 0 || ir >= ih || is < 0 || is >= iw) continue;
                const auto channel = (o / opg) * cpg + c;
                sum += static_cast<long double>(at(x, ((n * ic + channel) * ih + ir) * iw + is)) *
                       at(w, ((o * cpg + c) * kh + kr) * kw + ks);
            }
            const auto actual = at(y, ((n * oc + o) * oh + r) * ow + s);
            const double tolerance = y.dtype() == pm::kFloat32 ? 2e-5 : 2e-12;
            EXPECT_NEAR(actual, static_cast<double>(sum), tolerance * std::max(1.0, std::abs(static_cast<double>(sum))));
        }
    }

    class Conv2dTest : public ::testing::TestWithParam<Parameter>
    {
    protected:
        pm::DeviceType backend() const { return std::get<0>(GetParam()); }
        pm::ScalarType dtype() const { return std::get<1>(GetParam()); }
        void SetUp() override
        {
            if (!pm::isAvailable(backend(), dtype())) GTEST_SKIP() << "Backend/dtype unavailable";
        }
    };

    TEST(Conv2dDefault, AutomaticDeviceExecutesTheWholeConvolution)
    {
#ifdef PLAMATRIX_USE_FLOAT
        constexpr auto scalar = pm::kFloat32;
#else
        constexpr auto scalar = pm::kFloat64;
#endif
        const auto x = pm::ones({1, 2, 8, 8}, pm::TensorOptions().dtype(scalar));
        const auto w = pm::ones({3, 2, 3, 3}, pm::TensorOptions().dtype(scalar));
        const auto y = F::conv2d(x, w);
        EXPECT_EQ(y.device(), pm::defaultDevice(scalar));
        EXPECT_DOUBLE_EQ(at(y.cpu(), 0), 18);
    }

    TEST(Conv2dDefault, RejectsOverlappingIndependentlyBorrowedCpuBuffers)
    {
#ifdef PLAMATRIX_USE_FLOAT
        using Scalar = float;
        constexpr auto scalar = pm::kFloat32;
#else
        using Scalar = double;
        constexpr auto scalar = pm::kFloat64;
#endif
        Scalar buffer[20]{};
        const auto options = pm::TensorOptions().dtype(scalar).device(pm::kCPU);
        const auto x = pm::from_blob(buffer, {1, 1, 4, 4}, options);
        auto output = pm::from_blob(buffer + 2, {1, 1, 4, 4}, options);
        const auto w = pm::ones({1, 1, 1, 1}, options);
        EXPECT_THROW(F::conv2dOut(x, w, output), std::invalid_argument);
    }

    TEST_P(Conv2dTest, GroupedRectangularDilatedStridedConvolutionUsesBoundedTailTiles)
    {
        auto x = pattern({2, 4, 7, 8}, dtype(), 3).to(backend());
        auto w = pattern({6, 2, 2, 3}, dtype(), 5).to(backend());
        auto b = pattern({6}, dtype(), 7).to(backend());
        const auto scalar_bytes = dtype() == pm::kFloat32 ? 4 : 8;
        const auto options = F::Conv2dFuncOptions().stride({2, 1}).padding({1, 2}).dilation({2, 1})
            .groups(2).bias(b).workspaceLimitBytes(4 * (12 + 3) * scalar_bytes + 1);
        const auto y = F::conv2d(x, w, options);
        EXPECT_EQ(y.device(), x.device());
        expectReference(x, w, b, y, options);
    }

    TEST_P(Conv2dTest, DepthwiseMultiplierAndPointwiseZeroWorkspace)
    {
        const auto x = pattern({1, 3, 5, 6}, dtype(), 1).to(backend());
        const auto depthwise = pattern({6, 1, 3, 3}, dtype(), 2).to(backend());
        const auto options = F::Conv2dFuncOptions().padding(1).groups(3);
        expectReference(x, depthwise, {}, F::conv2d(x, depthwise, options), options);
        const auto pointwise = pattern({6, 1, 1, 1}, dtype(), 4).to(backend());
        const auto b = pattern({6}, dtype(), 6).to(backend());
        const auto point_options = F::Conv2dFuncOptions().groups(3).bias(b).workspaceLimitBytes(0);
        expectReference(x, pointwise, b, F::conv2d(x, pointwise, point_options), point_options);
        const auto no_bias = F::Conv2dFuncOptions().groups(3).workspaceLimitBytes(0);
        expectReference(x, pointwise, {}, F::conv2d(x, pointwise, no_bias), no_bias);
    }

    TEST_P(Conv2dTest, MultipleChannelTilesAndGroupedPointwiseMixChannels)
    {
        const auto x = pattern({2, 4, 6, 7}, dtype(), 3).to(backend());
        const auto w = pattern({26, 2, 3, 3}, dtype(), 5).to(backend());
        const auto options = F::Conv2dFuncOptions().groups(2).padding(1);
        expectReference(x, w, {}, F::conv2d(x, w, options), options);
        const auto pointwise = pattern({26, 2, 1, 1}, dtype(), 4).to(backend());
        const auto point_options = F::Conv2dFuncOptions().groups(2).workspaceLimitBytes(0);
        expectReference(x, pointwise, {}, F::conv2d(x, pointwise, point_options), point_options);
        const auto strided = F::Conv2dFuncOptions().groups(2).stride(2).padding(1);
        expectReference(x, pointwise, {}, F::conv2d(x, pointwise, strided), strided);
    }

    TEST_P(Conv2dTest, NoncontiguousInputsAndOutputStorageReuse)
    {
        const auto x = pattern({1, 2, 5, 6}, dtype(), 1).to(backend()).transpose(2, 3);
        const auto w = pattern({3, 2, 2, 3}, dtype(), 2).to(backend()).transpose(2, 3);
        auto options = F::Conv2dFuncOptions().padding(1);
        auto y = F::conv2d(x, w, options);
        expectReference(x, w, {}, y, options);
        auto alias = y;
        y.zero_();
        F::conv2dOut(x, w, y, options);
        // A shared handle sees the recomputed values when the original allocation is reused.
        expectReference(x, w, {}, alias, options);
        auto output_alias = x;
        EXPECT_THROW(F::conv2dOut(x, w, output_alias, options), std::invalid_argument);
    }

    TEST_P(Conv2dTest, ModuleCachesScratchAndObservesUpdatedParameterValues)
    {
        auto options = pm::nn::Conv2dOptions(4, 6, 3).padding(1).groups(2).dtype(dtype()).device(backend())
            .workspaceLimitBytes(2048);
        pm::nn::Conv2d module(options);
        const auto x = pattern({1, 4, 5, 6}, dtype(), 1).to(backend());
        module.weight.copy_(pattern(module.weight.sizes(), dtype(), 2));
        module.bias.copy_(pattern({6}, dtype(), 3));
        pm::Tensor y;
        module.apply(x, y);
        const auto budget = module.workspaceBytes();
        EXPECT_GT(budget, 0u);
        EXPECT_LE(budget, 2048u);
        const auto reference_options = F::Conv2dFuncOptions().padding(1).groups(2).bias(module.bias);
        expectReference(x, module.weight, module.bias, y, reference_options);
        module.weight.fill_(0.25);
        module.apply(x, y);
        EXPECT_EQ(module.workspaceBytes(), budget);
        expectReference(x, module.weight, module.bias, y, reference_options);
        module.to(pm::kCPU);
        EXPECT_EQ(module.workspaceBytes(), 0u);
        EXPECT_EQ(module.forward(x.cpu()).device().type(), pm::kCPU);
    }

    TEST_P(Conv2dTest, SmallDepthwiseKernelsHandleHalosTailsBatchesAndOffsetViews)
    {
        for (const auto kernel : {std::pair<int, int>{3, 3}, {5, 5}, {7, 7},
                                   {1, 3}, {1, 5}, {1, 7}, {3, 1}, {5, 1}, {7, 1}})
        {
            SCOPED_TRACE(::testing::Message() << kernel.first << "x" << kernel.second);
            const auto x = pattern({4, 3, 11, 37}, dtype(), 1).to(backend()).narrow(0, 1, 2);
            const auto w = pattern({5, 1, kernel.first, kernel.second}, dtype(), 2).to(backend()).narrow(0, 1, 3);
            const auto b = pattern({5}, dtype(), 3).to(backend()).narrow(0, 1, 3);
            for (const auto padded : {false, true})
            {
                const std::array<pm::Index, 2> padding = padded
                    ? std::array<pm::Index, 2>{kernel.first / 2 + 1, kernel.second / 2 + 1}
                    : std::array<pm::Index, 2>{0, 0};
                const auto options = F::Conv2dFuncOptions().groups(3).padding(padding).bias(padded ? b : pm::Tensor());
                const auto oh = 11 + 2 * padding[0] - kernel.first + 1;
                const auto ow = 37 + 2 * padding[1] - kernel.second + 1;
                auto backing = pm::full({4, 3, oh, ow}, -19, x.options());
                auto output = backing.narrow(0, 1, 2);
                const auto before = pm::internal::tensor::Access::storage(x).context->host_download_bytes;
                F::conv2dOut(x, w, output, options);
                EXPECT_EQ(pm::internal::tensor::Access::storage(x).context->host_download_bytes, before);
                expectReference(x, w, padded ? b : pm::Tensor(), output, options);
                EXPECT_DOUBLE_EQ(backing.select(0, 0).sum().item<double>(), -19.0 * 3 * oh * ow);
                EXPECT_DOUBLE_EQ(backing.select(0, 3).sum().item<double>(), -19.0 * 3 * oh * ow);
            }
        }
        auto module_options = pm::nn::Conv2dOptions(3, 3, 5).groups(3).padding(2).dtype(dtype()).device(backend());
        pm::nn::Conv2d module(module_options);
        const auto x = pattern({2, 3, 1, 2}, dtype(), 1).to(backend());
        module.weight.fill_(1);
        module.bias.fill_(0);
        const auto y = module.forward(x);
        expectReference(x, module.weight, module.bias, y, F::Conv2dFuncOptions().groups(3).padding(2));
        if (backend() == pm::kCPU || backend() == pm::kCUDA) EXPECT_EQ(module.workspaceBytes(), 0u);
        // Direct convolution retains the established minimum-budget validation contract.
        EXPECT_THROW(F::conv2d(x, module.weight, F::Conv2dFuncOptions().groups(3).padding(2)
            .workspaceLimitBytes(1)), std::invalid_argument);
    }

    TEST_P(Conv2dTest, GeneralDeviceConvolutionPreservesOffsetInputsAndOutputSentinels)
    {
        const auto x = pattern({3, 2, 5, 7}, dtype(), 1).to(backend()).narrow(0, 1, 1);
        const auto w = pattern({5, 2, 3, 3}, dtype(), 2).to(backend()).narrow(0, 1, 3);
        const auto b = pattern({5}, dtype(), 3).to(backend()).narrow(0, 1, 3);
        auto backing = pm::full({3, 3, 5, 7}, -23, x.options());
        auto output = backing.narrow(0, 1, 1);
        const auto options = F::Conv2dFuncOptions().padding(1).bias(b);
        F::conv2dOut(x, w, output, options);
        expectReference(x, w, b, output, options);
        EXPECT_DOUBLE_EQ(backing.select(0, 0).sum().item<double>(), -23.0 * 3 * 5 * 7);
        EXPECT_DOUBLE_EQ(backing.select(0, 2).sum().item<double>(), -23.0 * 3 * 5 * 7);
    }

    TEST_P(Conv2dTest, DirectPaddingRetainsNonfiniteMultiplication)
    {
        const auto x = pm::ones({1, 1, 1, 1}, pm::TensorOptions().dtype(dtype()).device(backend()));
        auto host_weight = pattern({1, 1, 3, 3}, dtype(), 1);
        if (dtype() == pm::kFloat32) host_weight.data_ptr<float>()[0] = std::numeric_limits<float>::infinity();
        else host_weight.data_ptr<double>()[0] = std::numeric_limits<double>::infinity();
        const auto result = F::conv2d(x, host_weight.to(backend()), F::Conv2dFuncOptions().padding(1));
        EXPECT_TRUE(std::isnan(result.item<double>()));
    }

    TEST_P(Conv2dTest, RejectsBadShapesOptionsBiasAndInsufficientWorkspace)
    {
        const auto x = pattern({1, 2, 5, 6}, dtype(), 1).to(backend());
        const auto w = pattern({3, 2, 3, 3}, dtype(), 2).to(backend());
        EXPECT_THROW(F::conv2d(x, w, F::Conv2dFuncOptions().stride(0)), std::invalid_argument);
        EXPECT_THROW(F::conv2d(x, w, F::Conv2dFuncOptions().padding(-1)), std::invalid_argument);
        EXPECT_THROW(F::conv2d(x, w, F::Conv2dFuncOptions().groups(2)), std::invalid_argument);
        EXPECT_THROW(F::conv2d(x, w, F::Conv2dFuncOptions().workspaceLimitBytes(1)), std::invalid_argument);
        EXPECT_THROW(F::conv2d(x, w, F::Conv2dFuncOptions().bias(pattern({2}, dtype(), 3).to(backend()))),
                     std::invalid_argument);
        EXPECT_THROW(F::conv2d(x.view({2, 5, 6}), w), std::invalid_argument);
        if (backend() != pm::kCPU) EXPECT_THROW(F::conv2d(x, w.cpu()), std::invalid_argument);
        auto empty = pm::empty({0, 2, 5, 6}, x.options());
        EXPECT_EQ(F::conv2d(empty, w, F::Conv2dFuncOptions().workspaceLimitBytes(0)).numel(), 0);
        EXPECT_THROW(F::conv2d(x, w, F::Conv2dFuncOptions().padding(std::numeric_limits<pm::Index>::max())),
                     std::overflow_error);
    }

    std::vector<Parameter> parameters()
    {
        std::vector<Parameter> result;
        for (const auto device : {pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan})
        {
#ifdef PLAMATRIX_USE_FLOAT
            result.emplace_back(device, pm::kFloat32);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
            result.emplace_back(device, pm::kFloat64);
#endif
        }
        return result;
    }
    INSTANTIATE_TEST_SUITE_P(Backends, Conv2dTest, ::testing::ValuesIn(parameters()));
}

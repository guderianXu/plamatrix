#include <gtest/gtest.h>

#include <limits>

#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
#ifdef PLAMATRIX_USE_FLOAT
    constexpr auto dtype = pm::kFloat32;
    using Scalar = float;
#else
    constexpr auto dtype = pm::kFloat64;
    using Scalar = double;
#endif
    pm::TensorOptions cpuOptions() { return pm::TensorOptions().dtype(dtype).device(pm::kCPU); }

    TEST(Tensor, DefaultPrefersAvailableGpuAndExplicitDevicesAreStrict)
    {
        const auto selected = pm::defaultDevice(dtype);
        const auto value = pm::zeros({2, 3}, pm::TensorOptions().dtype(dtype));
        EXPECT_EQ(value.device(), selected);
        EXPECT_TRUE(pm::isAvailable(selected, dtype));
        EXPECT_NE(selected.type(), pm::kAuto);
        if (pm::isAvailable(pm::kCUDA, dtype)) EXPECT_EQ(selected.type(), pm::kCUDA);
        else if (pm::isAvailable(pm::kOpenCL, dtype)) EXPECT_EQ(selected.type(), pm::kOpenCL);
        else if (pm::isAvailable(pm::kVulkan, dtype)) EXPECT_EQ(selected.type(), pm::kVulkan);
        else EXPECT_EQ(selected.type(), pm::kCPU);
        EXPECT_FALSE(pm::isAvailable(pm::Device(pm::kCUDA, std::numeric_limits<int>::max()), dtype));
        EXPECT_ANY_THROW(pm::empty({2}, cpuOptions().device(pm::Device(pm::kCUDA, std::numeric_limits<int>::max()))));
        EXPECT_ANY_THROW(pm::empty({2}, cpuOptions().device(pm::Device(pm::kCPU, 1))));
        EXPECT_THROW(pm::empty({2}, cpuOptions().device(pm::Device(pm::kAuto, 1))), std::invalid_argument);
    }

    TEST(Tensor, ScalarEmptyUndefinedAndOverflowHaveDistinctSemantics)
    {
        const pm::Tensor undefined;
        EXPECT_FALSE(undefined.defined());
        EXPECT_EQ(undefined.numel(), 0);
        EXPECT_THROW(undefined.device(), std::logic_error);
        const auto scalar = pm::full({}, 3.5, cpuOptions());
        EXPECT_EQ(scalar.dim(), 0);
        EXPECT_EQ(scalar.numel(), 1);
        EXPECT_DOUBLE_EQ(scalar.item<double>(), 3.5);
        const auto empty = pm::zeros({2, 0, 4}, cpuOptions());
        EXPECT_TRUE(empty.defined());
        EXPECT_EQ(empty.numel(), 0);
        EXPECT_TRUE(empty.clone().is_contiguous());
        EXPECT_THROW(pm::empty({2, -1}, cpuOptions()), std::invalid_argument);
        EXPECT_THROW(pm::empty({std::numeric_limits<pm::Index>::max(), 2}, cpuOptions()), std::overflow_error);
        EXPECT_THROW(pm::empty({std::numeric_limits<pm::Index>::max()}, cpuOptions()), std::overflow_error);
        EXPECT_THROW(scalar.size(0), std::out_of_range);
    }

    TEST(Tensor, CopiesViewsAndBorrowedMemoryShareButCloneIsIndependent)
    {
        Scalar data[] = {1, 2, 3, 4, 5, 6};
        auto x = pm::from_blob(data, {2, 3}, cpuOptions());
        auto alias = x;
        alias.data_ptr<Scalar>()[1] = Scalar(7);
        EXPECT_EQ(data[1], Scalar(7));
        auto copy = x.clone();
        copy.zero_();
        EXPECT_EQ(data[0], Scalar(1));
        auto view = x.view({3, -1});
        EXPECT_EQ(view.data_ptr<Scalar>(), data);
        EXPECT_EQ(view.sizes(), (std::vector<pm::Index>{3, 2}));
        EXPECT_EQ(view.strides(), (std::vector<pm::Index>{2, 1}));
        EXPECT_EQ(x.size(-1), 3);
        EXPECT_THROW(x.view({-1, -1}), std::invalid_argument);
        EXPECT_THROW(x.view({5}), std::invalid_argument);
        EXPECT_THROW(pm::from_blob(nullptr, {2}, cpuOptions()), std::invalid_argument);
        EXPECT_THROW(pm::from_blob(data, {2}, cpuOptions().device(pm::kAuto)), std::invalid_argument);
        EXPECT_THROW(pm::from_blob(data, {std::numeric_limits<pm::Index>::max()}, cpuOptions()), std::overflow_error);
    }

    TEST(Tensor, PermuteReshapeAndOverlappingCopyPreserveLogicalOrder)
    {
        Scalar data[] = {1, 2, 3, 4, 5, 6};
        auto x = pm::from_blob(data, {2, 3}, cpuOptions()).clone();
        auto t = x.transpose(0, 1);
        EXPECT_FALSE(t.is_contiguous());
        EXPECT_EQ(t.strides(), (std::vector<pm::Index>{1, 3}));
        EXPECT_THROW(t.view({6}), std::invalid_argument);
        const auto flat = t.reshape({6});
        const Scalar expected[] = {1, 4, 2, 5, 3, 6};
        for (int i = 0; i < 6; ++i) EXPECT_EQ(flat.data_ptr<Scalar>()[i], expected[i]);
        t.fill_(9);
        EXPECT_EQ(x.data_ptr<Scalar>()[4], Scalar(9));
        auto square = pm::from_blob(data, {2, 2}, cpuOptions()).clone();
        square.copy_(square.transpose(0, 1));
        EXPECT_EQ(square.data_ptr<Scalar>()[1], Scalar(3));
        EXPECT_EQ(square.data_ptr<Scalar>()[2], Scalar(2));
        EXPECT_THROW(x.permute({0, 0}), std::invalid_argument);
        EXPECT_THROW(x.permute({0}), std::invalid_argument);
    }

    TEST(Tensor, TransfersCloneDtypeConversionAndPortablePointerRules)
    {
        for (const auto type : {pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan})
        {
            if (!pm::isAvailable(type, dtype)) continue;
            auto x = pm::full({2, 3}, 2.5, cpuOptions()).to(type);
            EXPECT_EQ(x.device().type(), type);
            auto y = x.clone();
            y.zero_();
            EXPECT_DOUBLE_EQ(x.cpu().data_ptr<Scalar>()[5], 2.5);
            EXPECT_DOUBLE_EQ(y.cpu().data_ptr<Scalar>()[5], 0);
            auto same = x.to(x.device());
            same.fill_(4);
            EXPECT_DOUBLE_EQ(x.cpu().data_ptr<Scalar>()[0], 4);
            if (type == pm::kOpenCL || type == pm::kVulkan)
                EXPECT_ANY_THROW(x.data_ptr<Scalar>());
            else EXPECT_NE(x.data_ptr<Scalar>(), nullptr);
            const auto transposed = x.transpose(0, 1).contiguous();
            EXPECT_TRUE(transposed.is_contiguous());
            EXPECT_EQ(transposed.device(), x.device());
        }
#if defined(PLAMATRIX_USE_FLOAT) && defined(PLAMATRIX_USE_DOUBLE)
        auto source = pm::full({3}, 1.25, cpuOptions().dtype(pm::kFloat32));
        auto converted = source.to(pm::kFloat64);
        EXPECT_DOUBLE_EQ(converted.data_ptr<double>()[2], 1.25);
        EXPECT_DOUBLE_EQ(converted.to(pm::kFloat32).data_ptr<float>()[1], 1.25);
        EXPECT_THROW(converted.data_ptr<float>(), std::invalid_argument);
#endif
        const auto samples = pm::randn({32}, cpuOptions());
        bool different = false;
        for (int i = 1; i < 32; ++i) different |= samples.data_ptr<Scalar>()[i] != samples.data_ptr<Scalar>()[0];
        EXPECT_TRUE(different);
    }
}

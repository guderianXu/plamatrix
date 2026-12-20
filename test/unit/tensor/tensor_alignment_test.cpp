#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <optional>
#include <type_traits>

#include <plamatrix/nn/options.h>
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

    pm::TensorOptions cpuOptions()
    {
        return pm::TensorOptions().dtype(dtype).device(pm::kCPU);
    }

    TEST(TensorAlignment, OptionsAreImmutableOptionalAndMergeOnlySpecifiedFields)
    {
        const pm::TensorOptions defaults;
        EXPECT_FALSE(defaults.has_dtype());
        EXPECT_FALSE(defaults.has_device());
        EXPECT_EQ(defaults.dtype(), pm::kFloat32);
        EXPECT_EQ(defaults.device().type(), pm::kAuto);
        const auto base = cpuOptions();
        const auto gpu = base.device(pm::kCUDA);
        EXPECT_EQ(base.device().type(), pm::kCPU);
        EXPECT_EQ(gpu.device().type(), pm::kCUDA);
        EXPECT_TRUE(base.has_dtype());
        EXPECT_TRUE(base.has_device());
        EXPECT_EQ(base.dtype_opt().value(), dtype);
        EXPECT_EQ(base.device_opt().value(), pm::Device(pm::kCPU));
        EXPECT_FALSE(base.dtype(std::nullopt).has_dtype());
        EXPECT_FALSE(base.device(std::nullopt).has_device());
        const auto merged = base.merge_in(pm::TensorOptions(pm::kCUDA));
        EXPECT_EQ(merged.dtype(), dtype);
        EXPECT_EQ(merged.device().type(), pm::kCUDA);
        EXPECT_EQ(base.merge_in(defaults).device().type(), pm::kCPU);
        EXPECT_EQ(base.merge_in(gpu.device(std::nullopt)).device().type(), pm::kCPU);
        static_assert(std::is_same_v<decltype(base.dtype(dtype)), pm::TensorOptions>);
        static_assert(std::is_same_v<decltype(base.device(pm::kCPU)), pm::TensorOptions>);
    }

    TEST(TensorAlignment, PartialConversionOptionsPreserveSourceAndForcedCopiesDoNotAlias)
    {
        auto source = pm::full({2, 3}, 7, cpuOptions());
        auto same = source.to(pm::TensorOptions());
        EXPECT_EQ(same.data_ptr<Scalar>(), source.data_ptr<Scalar>());
        auto device_only = source.to(pm::TensorOptions(pm::kCPU));
        EXPECT_EQ(device_only.scalar_type(), dtype);
        EXPECT_EQ(device_only.data_ptr<Scalar>(), source.data_ptr<Scalar>());
        auto type_only = source.to(pm::TensorOptions(dtype));
        EXPECT_TRUE(type_only.is_cpu());
        EXPECT_FALSE(type_only.is_cuda());
        auto copy = source.to(pm::TensorOptions(), true, true);
        EXPECT_NE(copy.data_ptr<Scalar>(), source.data_ptr<Scalar>());
        copy.zero_();
        EXPECT_EQ(source.data_ptr<Scalar>()[0], Scalar(7));
        const auto other = pm::zeros({1}, cpuOptions());
        EXPECT_EQ(source.to(other).data_ptr<Scalar>(), source.data_ptr<Scalar>());
        EXPECT_NE(source.to(other, false, true).data_ptr<Scalar>(), source.data_ptr<Scalar>());
        EXPECT_EQ(source.to(pm::kCPU, dtype).device().type(), pm::kCPU);
        EXPECT_EQ(source.to(pm::TensorOptions(pm::kAuto)).device(), pm::defaultDevice(dtype));
#if defined(PLAMATRIX_USE_FLOAT) && defined(PLAMATRIX_USE_DOUBLE)
        auto fp64 = source.to(pm::kFloat64);
        EXPECT_TRUE(fp64.to(pm::TensorOptions(pm::kFloat32)).is_cpu());
        EXPECT_EQ(fp64.to(pm::TensorOptions(pm::kCPU)).dtype(), pm::kFloat64);
        const auto fp32 = pm::zeros({9}, cpuOptions().dtype(pm::kFloat32));
        EXPECT_EQ(fp64.to(fp32).dtype(), pm::kFloat32);
#endif
    }

    TEST(TensorAlignment, BorrowedMemoryWithOnlyDtypeUsesCpuAndModuleOptionsStillUpdate)
    {
        Scalar data[] = {1, 2, 3};
        const auto borrowed = pm::from_blob(data, {3}, pm::TensorOptions(dtype));
        EXPECT_TRUE(borrowed.is_cpu());
        EXPECT_EQ(borrowed.data_ptr<Scalar>(), data);
        auto options = pm::nn::Conv2dOptions(1, 1, 1);
        options.dtype(dtype).device(pm::kCPU);
        EXPECT_EQ(options.tensorOptions().dtype(), dtype);
        EXPECT_EQ(options.tensorOptions().device().type(), pm::kCPU);
    }

    TEST(TensorAlignment, CopyBroadcastValidationIncludesScalarsZeroAxesAndNoDestinationResize)
    {
        auto scalar = pm::full({}, 4, cpuOptions());
        auto target = pm::zeros({2, 3}, cpuOptions());
        EXPECT_EQ(&target.copy_(scalar), &target);
        for (int i = 0; i < 6; ++i) EXPECT_EQ(target.data_ptr<Scalar>()[i], Scalar(4));
        EXPECT_THROW(target.copy_(pm::ones({2}, cpuOptions())), std::invalid_argument);
        EXPECT_THROW(target.copy_(pm::ones({1, 2, 3}, cpuOptions())), std::invalid_argument);
        EXPECT_THROW(target.copy_(pm::Tensor()), std::invalid_argument);
        auto undefined = pm::Tensor();
        EXPECT_THROW(undefined.copy_(scalar), std::invalid_argument);
        EXPECT_EQ(target.sizes(), (std::vector<pm::Index>{2, 3}));
        auto empty = pm::empty({2, 0, 3}, cpuOptions());
        EXPECT_NO_THROW(empty.copy_(pm::ones({1, 3}, cpuOptions())));
        EXPECT_NO_THROW(empty.copy_(pm::empty({0, 3}, cpuOptions())));
        EXPECT_THROW(target.copy_(empty), std::invalid_argument);
        EXPECT_NO_THROW(scalar.copy_(pm::ones({}, cpuOptions())));
        EXPECT_EQ(scalar.item<Scalar>(), Scalar(1));
        EXPECT_THROW(scalar.copy_(pm::ones({1}, cpuOptions())), std::invalid_argument);
    }

    TEST(TensorAlignment, ViewHandlesScalarsSingletonsAndEmptyShapes)
    {
        auto scalar = pm::full({}, 5, cpuOptions());
        EXPECT_EQ(scalar.view({1, 1}).strides(), (std::vector<pm::Index>{1, 1}));
        auto singleton = scalar.view({1, 1, 1}).permute({2, 0, 1}).view({});
        EXPECT_EQ(singleton.data_ptr<Scalar>(), scalar.data_ptr<Scalar>());
        auto empty = pm::empty({2, 0, 3}, cpuOptions()).permute({2, 0, 1});
        const auto flat = empty.view({0, 6});
        EXPECT_EQ(flat.numel(), 0);
        EXPECT_EQ(flat.strides(), (std::vector<pm::Index>{6, 1}));
        EXPECT_EQ(empty.view(empty.sizes()).strides(), empty.strides());
        EXPECT_THROW(empty.view({0, -1}), std::invalid_argument);
        EXPECT_EQ(empty.view({-1, 6}).sizes(), (std::vector<pm::Index>{0, 6}));
        auto with_singletons = pm::ones({2, 1, 3, 4}, cpuOptions()).permute({2, 1, 0, 3});
        const auto view = with_singletons.view({3, 2, 2, 2});
        EXPECT_EQ(view.strides(), (std::vector<pm::Index>{4, 12, 2, 1}));
        const auto trailing_singleton = pm::ones({2, 1, 3, 4}, cpuOptions()).permute({0, 2, 3, 1});
        EXPECT_EQ(trailing_singleton.view({24, 1}).strides(), (std::vector<pm::Index>{1, 12}));
        EXPECT_EQ(trailing_singleton.reshape({2, 1, 12, 1}).strides(),
                  (std::vector<pm::Index>{12, 12, 1, 12}));
    }

    TEST(TensorAlignment, ViewCompatibilityMatchesLogicalOffsetsAcrossPermutations)
    {
        Scalar data[24];
        std::iota(std::begin(data), std::end(data), Scalar(0));
        const auto source = pm::from_blob(data, {2, 1, 3, 4}, cpuOptions());
        std::vector<pm::Index> permutation{0, 1, 2, 3};
        const std::vector<std::vector<pm::Index>> shapes{
            {24}, {2, 12}, {3, 8}, {4, 6}, {6, 4}, {8, 3}, {12, 2},
            {2, 3, 4}, {4, 3, 2}, {1, 3, 2, 4}, {3, 2, 2, 2}, {2, 1, 12, 1}, {24, 1}};
        do
        {
            const auto input = source.permute(permutation);
            const auto logical = input.contiguous();
            for (const auto& shape : shapes)
            {
                // Unique source values identify physical offsets, independent of the chunk algorithm.
                std::vector<pm::Index> proposed_strides(shape.size());
                pm::Index step = 1;
                for (std::size_t axis = shape.size(); axis-- > 0;)
                {
                    if (shape[axis] > 1) proposed_strides[axis] = static_cast<pm::Index>(logical.data_ptr<Scalar>()[step]);
                    step *= shape[axis];
                }
                bool compatible = true;
                for (pm::Index index = 0; index < 24; ++index)
                {
                    pm::Index remaining = index;
                    pm::Index offset = 0;
                    for (std::size_t axis = shape.size(); axis-- > 0;)
                    {
                        offset += (remaining % shape[axis]) * proposed_strides[axis];
                        remaining /= shape[axis];
                    }
                    compatible &= offset == static_cast<pm::Index>(logical.data_ptr<Scalar>()[index]);
                }
                if (!compatible)
                {
                    EXPECT_THROW(input.view(shape), std::invalid_argument);
                    continue;
                }
                const auto view = input.view(shape);
                EXPECT_EQ(view.data_ptr<Scalar>(), source.data_ptr<Scalar>());
                for (std::size_t axis = 0; axis < shape.size(); ++axis)
                {
                    if (shape[axis] > 1) EXPECT_EQ(view.strides()[axis], proposed_strides[axis]);
                }
            }
        } while (std::next_permutation(permutation.begin(), permutation.end()));
    }

    class TensorBackendAlignment : public ::testing::TestWithParam<pm::DeviceType>
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(GetParam(), dtype)) GTEST_SKIP() << "Backend/dtype unavailable";
        }
    };

    TEST_P(TensorBackendAlignment, CompatibleNoncontiguousViewsAliasAndReshapeCopiesOnlyWhenNeeded)
    {
        Scalar data[24];
        std::iota(std::begin(data), std::end(data), Scalar(1));
        auto source = pm::from_blob(data, {2, 3, 4}, cpuOptions()).clone().to(GetParam());
        auto transposed = source.permute({1, 0, 2});
        auto view = transposed.view({3, 2, 2, 2});
        EXPECT_EQ(view.strides(), (std::vector<pm::Index>{4, 12, 2, 1}));
        EXPECT_FALSE(view.is_contiguous());
        view.fill_(3);
        EXPECT_EQ(source.cpu().data_ptr<Scalar>()[23], Scalar(3));
        auto alias = transposed.reshape({3, 2, 2, 2});
        alias.fill_(5);
        EXPECT_EQ(source.cpu().data_ptr<Scalar>()[0], Scalar(5));
        EXPECT_THROW(transposed.view({3, 8}), std::invalid_argument);
        auto materialized = transposed.reshape({3, 8});
        EXPECT_TRUE(materialized.is_contiguous());
        materialized.zero_();
        EXPECT_EQ(source.cpu().data_ptr<Scalar>()[0], Scalar(5));
    }

    TEST_P(TensorBackendAlignment, CloneAndConversionsPreserveStridesWhileContiguousMaterializes)
    {
        Scalar data[] = {1, 2, 3, 4, 5, 6};
        auto source = pm::from_blob(data, {2, 3}, cpuOptions()).clone().to(GetParam()).transpose(0, 1);
        auto cloned = source.clone();
        EXPECT_EQ(cloned.strides(), source.strides());
        EXPECT_FALSE(cloned.is_contiguous());
        const auto physical = cloned.cpu();
        for (int i = 0; i < 6; ++i) EXPECT_EQ(physical.data_ptr<Scalar>()[i], data[i]);
        cloned.zero_();
        EXPECT_EQ(source.cpu().data_ptr<Scalar>()[5], Scalar(6));
        auto forced = source.to(source.options(), false, true);
        EXPECT_EQ(forced.strides(), source.strides());
        forced.fill_(8);
        EXPECT_EQ(source.cpu().data_ptr<Scalar>()[0], Scalar(1));
        const auto contiguous = source.contiguous();
        const auto host = contiguous.cpu();
        const Scalar expected[] = {1, 4, 2, 5, 3, 6};
        EXPECT_TRUE(contiguous.is_contiguous());
        for (int i = 0; i < 6; ++i) EXPECT_EQ(host.data_ptr<Scalar>()[i], expected[i]);
#if defined(PLAMATRIX_USE_FLOAT) && defined(PLAMATRIX_USE_DOUBLE)
        const auto other_dtype = dtype == pm::kFloat32 ? pm::kFloat64 : pm::kFloat32;
        if (pm::isAvailable(source.device(), other_dtype))
        {
            const auto converted = source.to(other_dtype);
            EXPECT_EQ(converted.strides(), source.strides());
            EXPECT_EQ(converted.device(), source.device());
            const auto flat = converted.cpu().contiguous();
            for (int i = 0; i < 6; ++i)
            {
                const auto value = other_dtype == pm::kFloat64 ? flat.data_ptr<double>()[i]
                                                              : flat.data_ptr<float>()[i];
                EXPECT_DOUBLE_EQ(value, expected[i]);
            }
        }
#endif
    }

    TEST_P(TensorBackendAlignment, CopyBroadcastsIntoNoncontiguousTargetsAndAcrossDevicesAndDtypes)
    {
        Scalar values[] = {1, 2, 3};
        auto source = pm::from_blob(values, {3}, cpuOptions());
        auto physical = pm::zeros({3, 2}, cpuOptions()).to(GetParam());
        auto target = physical.transpose(0, 1);
        target.copy_(source, true);
        const auto flat = target.cpu().contiguous();
        for (int i = 0; i < 6; ++i) EXPECT_EQ(flat.data_ptr<Scalar>()[i], values[i % 3]);
        auto back = pm::zeros({2, 3}, cpuOptions());
        back.copy_(target);
        for (int i = 0; i < 6; ++i) EXPECT_EQ(back.data_ptr<Scalar>()[i], values[i % 3]);
        // Distinct borrowed wrappers may still overlap; broadcast must read the original source.
        Scalar overlapping[] = {1, 2, 3, 4, 5, 6};
        auto borrowed_source = pm::from_blob(overlapping, {3}, cpuOptions());
        auto borrowed_target = pm::from_blob(overlapping, {3, 2}, cpuOptions()).transpose(0, 1);
        borrowed_target.copy_(borrowed_source);
        const auto snapshot = borrowed_target.contiguous();
        for (int i = 0; i < 6; ++i) EXPECT_EQ(snapshot.data_ptr<Scalar>()[i], Scalar(i % 3 + 1));
#if defined(PLAMATRIX_USE_FLOAT) && defined(PLAMATRIX_USE_DOUBLE)
        auto doubles = pm::full({1, 3}, 1.25, cpuOptions().dtype(pm::kFloat64));
        auto floats = pm::zeros({2, 3}, cpuOptions().dtype(pm::kFloat32)).to(GetParam());
        floats.copy_(doubles);
        const auto host = floats.cpu();
        for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(host.data_ptr<float>()[i], 1.25f);
        doubles.copy_(pm::full({}, 2.5, cpuOptions().dtype(pm::kFloat32)));
        for (int i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(doubles.data_ptr<double>()[i], 2.5);
#endif
    }

    INSTANTIATE_TEST_SUITE_P(Devices, TensorBackendAlignment,
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan));
}

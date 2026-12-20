#include <algorithm>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/internal/ops/candidates.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    namespace impl = pm::internal;

    class TensorCudaCollection : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        }

        void equal(const pm::Tensor& actual, const pm::Tensor& expected)
        {
            ASSERT_EQ(actual.sizes(), expected.sizes());
            ASSERT_EQ(actual.dtype(), expected.dtype());
            const auto a = actual.to(pm::kInt64).cpu().contiguous();
            const auto b = expected.to(pm::kInt64).cpu().contiguous();
            for (pm::Index i = 0; i < a.numel(); ++i)
                ASSERT_EQ(a.data_ptr<pm::Index>()[i], b.data_ptr<pm::Index>()[i]) << "item " << i;
        }
    };

    TEST_F(TensorCudaCollection, StablePrefixAndGatherAcrossDensitiesOffsetsAndGrowth)
    {
        const auto opts = pm::TensorOptions().device(pm::kCPU).dtype(pm::kBool);
        for (const pm::Index n : {0, 1, 127, 128, 129, 4097, 1048576, 33})
        {
            for (const int rate : {0, 1, 50, 100})
            {
                auto host = pm::empty({n + 4}, opts);
                for (pm::Index i = 0; i < host.numel(); ++i) host.data_ptr<bool>()[i] = i % 100 < rate;
                const auto source = host.to(pm::kCUDA);
                const auto mask = source.narrow(0, 1, n), cpu_mask = host.narrow(0, 1, n);
                equal(mask.nonzero(), cpu_mask.nonzero());
                const auto values = pm::arange(n, opts.dtype(pm::kInt64)).add((pm::Index(1) << 54) + 3);
                equal(values.to(pm::kCUDA).masked_select(mask), values.masked_select(cpu_mask));
            }
        }
    }

    TEST_F(TensorCudaCollection, RanksStaticPaddingAndByteGatherRetainPublicSemantics)
    {
        const auto opts = pm::TensorOptions().device(pm::kCPU).dtype(pm::kUInt8);
        const auto fill = -(pm::Index(1) << 54) - 7;
        for (std::size_t rank = 1; rank <= 10; ++rank)
        {
            std::vector<pm::Index> shape(rank, 1);
            shape.back() = 6;
            auto host = pm::arange(6, opts).reshape(shape);
            const auto source = host.to(pm::kCUDA);
            equal(source.nonzero(), host.nonzero());
            for (const pm::Index size : {0, 1, 5, 8})
                equal(pm::nonzero_static(source, size, fill), pm::nonzero_static(host, size, fill));
            equal(source.masked_select(source.gt(pm::Index(2))), host.masked_select(host.gt(pm::Index(2))));
        }
        for (const pm::Index value : {0, 1})
        {
            const auto host = pm::full({}, value, opts);
            equal(host.to(pm::kCUDA).nonzero(), host.nonzero());
            equal(pm::nonzero_static(host.to(pm::kCUDA), 3, fill), pm::nonzero_static(host, 3, fill));
        }
    }

    TEST_F(TensorCudaCollection, CoordinateParametersPreserveFullIndexAndOutputOffsets)
    {
        const auto opts = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
        auto ids = pm::empty({5}, opts);
        const pm::Index values[]{17, 0, (pm::Index(1) << 54) + 5, (pm::Index(1) << 56) - 1, -1};
        std::copy(std::begin(values), std::end(values), ids.data_ptr<pm::Index>());
        const auto gpu_ids = ids.to(pm::kCUDA).narrow(0, 1, 4);
        const auto cpu_ids = ids.narrow(0, 1, 4);
        const auto fill = (pm::Index(1) << 54) + 9;
        for (const std::size_t rank : {2, 8, 9})
        {
            std::vector<pm::Index> shape(rank, 1);
            shape[rank - 2] = shape[rank - 1] = pm::Index(1) << 28;
            auto output = pm::full({8, static_cast<pm::Index>(rank)}, pm::Index(-23), opts.device(pm::kCUDA));
            auto view = output.narrow(0, 1, 6);
            auto expected = pm::empty(view.sizes(), opts);
            impl::candidates::coordinates(gpu_ids, view, shape, fill);
            impl::candidates::coordinates(cpu_ids, expected, shape, fill);
            equal(view, expected);
            EXPECT_EQ(output.select(0, 0).min().item<pm::Index>(), -23);
            EXPECT_EQ(output.select(0, 7).max().item<pm::Index>(), -23);
        }
    }

#ifdef PLAMATRIX_WITH_CUDA
    TEST_F(TensorCudaCollection, MappedCountsShareStatusSafelyAndPreserveLegacyTail)
    {
        const auto opts = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
        auto values = pm::arange(4097, opts);
        const auto context = impl::tensor::Access::storage(values).context;
        for (const pm::Index limit : {0, 1, 2048, 4097, 5})
        {
            const auto mask = values.lt(limit);
            auto ids = pm::empty({mask.numel()}, opts);
            pm::Index count = -7;
            const auto mapped = impl::candidates::compactCountCuda(mask, ids, count);
            if (mapped)
            {
                EXPECT_EQ(count, limit);
                const auto prefix = ids.narrow(0, 0, count).cpu();
                for (pm::Index i = 0; i < count; ++i) EXPECT_EQ(prefix.data_ptr<pm::Index>()[i], i);
                // Trigger the same Context's cast/index status slots, then collect again.
                const auto floating = pm::isAvailable(pm::kCUDA, pm::kFloat64) ? pm::kFloat64 : pm::kFloat32;
                const auto byte_values = values.to(floating).to(pm::kInt64);
                equal(byte_values, values);
                auto bad = pm::full({1}, pm::Index(4097), opts);
                EXPECT_THROW(values.gather(0, bad), std::out_of_range);
                EXPECT_TRUE(impl::candidates::compactCountCuda(mask, ids, count));
                EXPECT_EQ(count, limit);
            }
            else
            {
                EXPECT_EQ(count, -7);
            }
            const auto before = context->host_download_bytes;
            const auto found = mask.nonzero();
            EXPECT_EQ(context->host_download_bytes - before, mapped ? 0 : sizeof(pm::Index));
            EXPECT_EQ(found.size(0), limit);
            auto device_count = pm::empty({}, opts);
            impl::candidates::compact(mask, ids, device_count);
            EXPECT_EQ(device_count.item<pm::Index>(), limit);
            if (limit < ids.numel()) EXPECT_EQ(ids.select(0, ids.numel() - 1).item<pm::Index>(), -1);
        }
        EXPECT_NE(context, nullptr);
    }
#endif
}

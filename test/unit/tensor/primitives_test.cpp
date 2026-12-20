#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <tuple>
#include <plamatrix/tensor.h>
#include <plamatrix/nn/functional.h>
#include <plamatrix/linalg.h>
#include "primitives_reference.h"

namespace
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
    class Primitives : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::DeviceType backend() const { return std::get<0>(GetParam()); }
        pm::ScalarType dtype() const { return std::get<1>(GetParam()); }
        pm::TensorOptions options() const { return pm::TensorOptions().device(backend()).dtype(dtype()); }
        bool floating() const { return dtype() == pm::kFloat32 || dtype() == pm::kFloat64; }
        void SetUp() override
        {
            if (!pm::isAvailable(backend(), dtype())) GTEST_SKIP() << "Backend/dtype unavailable";
        }
        pm::Tensor data(std::vector<pm::Index> shape, std::vector<double> values)
        {
            auto x = pm::empty(shape, options().device(pm::kCPU));
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                if (dtype() == pm::kFloat32) x.data_ptr<float>()[i] = static_cast<float>(values[i]);
                else if (dtype() == pm::kFloat64) x.data_ptr<double>()[i] = values[i];
                else if (dtype() == pm::kInt64) x.data_ptr<pm::Index>()[i] = static_cast<pm::Index>(values[i]);
                else if (dtype() == pm::kInt32) x.data_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(values[i]);
                else if (dtype() == pm::kUInt8) x.data_ptr<std::uint8_t>()[i] = static_cast<std::uint8_t>(values[i]);
                else if (dtype() == pm::kUInt16) x.data_ptr<std::uint16_t>()[i] = static_cast<std::uint16_t>(values[i]);
                else x.data_ptr<bool>()[i] = values[i] != 0;
            }
            return x.to(backend());
        }
        void values(const pm::Tensor& input, const std::vector<double>& expected, double tolerance = 0)
        {
            const auto x = input.cpu().contiguous();
            if (tolerance == 0) tolerance = x.dtype() == pm::kFloat64 ? 1e-12 : 1e-5;
            ASSERT_EQ(x.numel(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
            {
                const double v = x.dtype() == pm::kBool ? x.data_ptr<bool>()[i] :
                    x.dtype() == pm::kUInt8 ? x.data_ptr<std::uint8_t>()[i] :
                    x.dtype() == pm::kUInt16 ? x.data_ptr<std::uint16_t>()[i] :
                    x.dtype() == pm::kInt32 ? x.data_ptr<std::int32_t>()[i] :
                    x.dtype() == pm::kInt64 ? static_cast<double>(x.data_ptr<pm::Index>()[i]) :
                    x.dtype() == pm::kFloat32 ? x.data_ptr<float>()[i] : x.data_ptr<double>()[i];
                if (std::isnan(expected[i])) EXPECT_TRUE(std::isnan(v)) << i;
                else if (std::isinf(expected[i])) EXPECT_EQ(v, expected[i]) << i;
                else EXPECT_NEAR(v, expected[i], tolerance) << i;
            }
        }
        pm::Tensor indices(std::vector<pm::Index> shape, std::vector<pm::Index> values)
        {
            return pm::from_blob(values.data(), shape, pm::TensorOptions().dtype(pm::kInt64)).to(backend(), pm::kInt64, false, true);
        }
    };

    TEST_P(Primitives, ViewsAliasAndMaterializeStridedOverlappingWindows)
    {
        const auto x = data({2, 4}, {0, 1, 2, 3, 4, 5, 6, 7});
        auto y = x.slice(1, 0, std::nullopt, 2);
        values(y.clone(), dtype() == pm::kBool ? std::vector<double>{0,1,1,1} : std::vector<double>{0,2,4,6});
        auto converted = y.to(pm::TensorOptions(), false, true);
        EXPECT_TRUE(converted.is_contiguous());
        auto alias = x.narrow(-1, -2, 1);
        alias.fill_(0);
        values(x.select(1, 2), {0, 0});
        auto u = x.unfold(1, 3, 1);
        EXPECT_EQ(u.sizes(), (std::vector<pm::Index>{2,2,3}));
        const auto clone = u.clone();
        EXPECT_TRUE(clone.is_contiguous());
        EXPECT_THROW(u.copy_(clone), std::invalid_argument);
        u.fill_(1); // Constant fills are safe even when windows alias.
        values(x, std::vector<double>(8,1));
        EXPECT_THROW(x.slice(0, {}, {}, 0), std::invalid_argument);
        EXPECT_THROW(x.select(1, 4), std::out_of_range);
        EXPECT_EQ(x.slice(1, 9).numel(), 0);
    }

    TEST_P(Primitives, PadReplicateCropAndCompose)
    {
        const auto x = data({1,2,3}, {0,1,2,3,4,5});
        auto y = F::pad(x, F::PadFuncOptions({1,2,1,0}).mode(pm::kReplicate));
        EXPECT_EQ(y.sizes(), (std::vector<pm::Index>{1,3,6}));
        std::vector<double> expected;
        for (int row : {0,0,1}) for (int col : {0,0,1,2,2,2})
            expected.push_back(dtype() == pm::kBool ? (row*3+col != 0) : row*3+col);
        values(y, expected);
        values(F::pad(x, F::PadFuncOptions({-1,2}).value(7)), dtype() == pm::kBool
            ? std::vector<double>{1,1,1,1,1,1,1,1} : std::vector<double>{1,2,7,7,4,5,7,7});
        const auto stacked = pm::stack({x,x}, 1);
        EXPECT_EQ(stacked.sizes(), (std::vector<pm::Index>{1,2,2,3}));
        EXPECT_EQ(pm::cat({x,x}, -1).size(-1), 6);
        EXPECT_EQ(pm::cat({pm::empty({0}, options()),x}, 0).sizes(), x.sizes());
        EXPECT_THROW(F::pad(x, F::PadFuncOptions({3,0}).mode(pm::kReflect)), std::invalid_argument);
    }

    TEST_P(Primitives, BroadcastArithmeticConditionalAndReductions)
    {
        if (dtype() == pm::kBool) GTEST_SKIP();
        const auto a = data({2,1}, {1,4}), b = data({1,3}, {1,2,3});
        values(a + b, {2,3,4,5,6,7});
        values(a.add(b, 2), {3,5,7,6,8,10});
        values((a * b).div(2), {0.5,1,1.5,2,4,6});
        values((a+b).clamp(3,5), {3,3,4,5,5,5});
        values((a+b).clamp(8,2), {2,2,2,2,2,2});
        const auto mask = (a+b).gt(4);
        values(pm::where(mask, a+b, 0), {0,0,0,5,6,7});
        values((a+b).masked_fill(mask, 9), {2,3,4,9,9,9});
        auto filled = a+b; filled.masked_fill_(mask, 8); values(filled, {2,3,4,8,8,8});
        values((a+b).sum(0), {7,9,11});
        values((a+b).sum(std::vector<pm::Index>{0,1},true), {27});
        const auto x = data({2,3}, {3,3,1,2,4,4});
        const auto [hi, hi_idx] = x.max(-1);
        const auto [lo, lo_idx] = x.min(-1,true);
        values(hi,{3,4}); values(hi_idx,{0,1}); values(lo,{1,2}); values(lo_idx,{2,0});
        EXPECT_EQ(pm::empty({2,0}, options()).sum(1).numel(), 2);
        values(pm::empty({2,0}, options()).sum(1), {0,0});
        EXPECT_THROW(pm::empty({2,0}, options()).max(1), std::invalid_argument);
    }

    TEST_P(Primitives, GatherIndexSelectAndRepeatedIndexScatter)
    {
        const auto x = data({2,3}, {0,1,2,3,4,5});
        const auto index = indices({2,2}, {2,0,1,1});
        values(x.gather(1,index), dtype() == pm::kBool ? std::vector<double>{1,0,1,1} : std::vector<double>{2,0,4,4});
        values(x.index_select(0,indices({3},{1,0,1})), dtype() == pm::kBool
            ? std::vector<double>{1,1,1,0,1,1,1,1,1} : std::vector<double>{3,4,5,0,1,2,3,4,5});
        auto histogram = pm::zeros({2,3}, options());
        histogram.scatter_add_(1,indices({2,4},{0,1,1,2,2,2,0,0}),pm::ones({2,4},options()));
        values(histogram,dtype() == pm::kBool ? std::vector<double>{1,1,1,1,0,1} : std::vector<double>{1,2,1,2,0,2});
        EXPECT_THROW(x.gather(1, indices({1,1},{3})), std::out_of_range);
        EXPECT_THROW(histogram.scatter_add_(1,indices({1},{0}),pm::ones({1},options())), std::invalid_argument);
    }

    TEST_P(Primitives, RangeIntegerPrecisionAndBytePacking)
    {
        if (dtype() == pm::kBool) GTEST_SKIP();
        values(pm::arange(5,options()),{0,1,2,3,4});
        if (dtype() != pm::kUInt8 && dtype() != pm::kUInt16) values(pm::arange(4,-1,-2,options()),{4,2,0});
        EXPECT_THROW(pm::arange(0,2,0,options()),std::invalid_argument);
        const auto exact = pm::arange(pm::Index(9007199254740993),pm::Index(9007199254740996),
            pm::TensorOptions().device(backend()).dtype(pm::kInt64)).cpu();
        ASSERT_EQ(exact.numel(),3);
        EXPECT_EQ(exact.data_ptr<pm::Index>()[0],pm::Index(9007199254740993));
        EXPECT_EQ(exact.data_ptr<pm::Index>()[2],pm::Index(9007199254740995));
        if (!floating())
        {
            const auto bits = data({4},{0,1,2,15});
            values(bits.bitwise_xor(3),{3,2,1,12});
            values(bits.bitwise_and(3),{0,1,2,3});
            values(bits.bitwise_left_shift(2),{0,4,8,60});
            values(bits.bitwise_right_shift(1),{0,0,1,7});
        }
    }

    TEST_P(Primitives, FloatingMathNanAndFirstNanReduction)
    {
        if (!floating()) GTEST_SKIP();
        const auto x = data({5},{-2.5,-0.5,0.5,1.5,2.5});
        values(x.round(),{-2,0,0,2,2}); values(x.floor(),{-3,-1,0,1,2});
        values(x.neg().abs(),{2.5,0.5,0.5,1.5,2.5});
        values(data({3},{1,4,9}).sqrt(),{1,2,3});
        values(data({2},{0,1}).exp(),{1,std::exp(1.0)});
        values(data({2},{0,1}).sin(),{0,std::sin(1.0)});
        values(data({2},{0,1}).cos(),{1,std::cos(1.0)});
        values(data({2},{1,-1}).atan2(data({2},{1,1})),{std::atan2(1.0,1.0),std::atan2(-1.0,1.0)});
        values(data({3},{-5,5,-5}).remainder(data({3},{3,-3,-3})),{1,-1,-2});
        const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
        auto nonfinite = data({4},{1,nan,inf,nan});
        const double pi=std::acos(-1.0);
        values(data({4},{-0.0,0.0,0.0,-0.0}).atan2(data({4},{-0.0,0.0,-0.0,0.0})),{-pi,0,pi,0});
        values(data({4},{inf,inf,-inf,-inf}).atan2(data({4},{inf,-inf,inf,-inf})),
            {pi/4,3*pi/4,-pi/4,-3*pi/4});
        values(data({4},{1,-1,1,-1}).remainder(data({4},{inf,inf,-inf,-inf})),{1,inf,-inf,-1});
        values(nonfinite.isfinite(),{1,0,0,0});
        const auto [v,idx] = nonfinite.max(0); values(v,{nan}); values(idx,{1});
        EXPECT_THROW(x.bitwise_xor(1),std::invalid_argument);
    }

    TEST_P(Primitives, MatmulVectorsBatchesAndEmptyContractingAxis)
    {
        if (dtype() == pm::kBool) GTEST_SKIP();
        auto a = data({2,3},{1,2,3,4,5,6}), b = data({3,2},{1,2,3,4,5,6});
        values(a.matmul(b),{22,28,49,64});
        values(a.select(0,0).matmul(b),{22,28});
        values(a.select(0,0).matmul(a.select(0,1)),{32});
        auto batched = pm::ones({2,1,2,3},options()).matmul(pm::ones({1,4,3,2},options()));
        EXPECT_EQ(batched.sizes(),(std::vector<pm::Index>{2,4,2,2}));
        values(batched,std::vector<double>(32,3));
        values(pm::empty({2,0},options()).matmul(pm::empty({0,3},options())),std::vector<double>(6,0));
    }

    TEST_P(Primitives, BatchedSolveReturnsPerMatrixInfoAndSupportsRightSolve)
    {
        if (!floating()) GTEST_SKIP();
        auto a = data({2,3,3},{1,0,0,0,2,0,0,0,3,1,0,0,0,0,0,0,0,1});
        auto b = pm::ones({3},options());
        const auto [x,info] = pm::linalg::solve_ex(a,b);
        EXPECT_EQ(info.dtype(),pm::kInt32); values(info,{0,2});
        EXPECT_EQ(x.sizes(),(std::vector<pm::Index>{2,3}));
        values(x.select(0,0),{1,0.5,1.0/3});
        EXPECT_THROW(pm::linalg::solve_ex(a,b,true,true),std::runtime_error);
        const auto [no_rhs,no_rhs_info]=pm::linalg::solve_ex(a,pm::empty({3,0},options()));
        EXPECT_EQ(no_rhs.numel(),0); values(no_rhs_info,{0,2});
        auto invertible = data({2,2},{0,2,1,3});
        auto rhs = data({2,2},{4,8,2,4});
        auto [right,right_info] = pm::linalg::solve_ex(invertible,rhs,false,true);
        values(right.matmul(invertible),{4,8,2,4}); values(right_info,{0});
        auto [empty,empty_info] = pm::linalg::solve_ex(pm::empty({0,0},options()),pm::empty({0,1},options()));
        EXPECT_EQ(empty.numel(),0); values(empty_info,{0});
    }

    TEST_P(Primitives, TorchReferencePivotedFiveByFiveBroadcastSolve)
    {
        if (!floating()) GTEST_SKIP();
        using namespace tensor_reference;
        const auto a = data({2,5,5}, std::vector<double>(std::begin(solve_a),std::end(solve_a)));
        const auto b = data({1,5,3}, std::vector<double>(std::begin(solve_b),std::end(solve_b)));
        const auto [x,info] = pm::linalg::solve_ex(a,b,true,true);
        values(x,std::vector<double>(std::begin(solve_x),std::end(solve_x)),dtype()==pm::kFloat64 ? 1e-11 : 3e-5);
        values(info,{0,0});
        values(a.matmul(x),std::vector<double>{solve_b[0],solve_b[1],solve_b[2],solve_b[3],solve_b[4],solve_b[5],
            solve_b[6],solve_b[7],solve_b[8],solve_b[9],solve_b[10],solve_b[11],solve_b[12],solve_b[13],solve_b[14],
            solve_b[0],solve_b[1],solve_b[2],solve_b[3],solve_b[4],solve_b[5],solve_b[6],solve_b[7],solve_b[8],
            solve_b[9],solve_b[10],solve_b[11],solve_b[12],solve_b[13],solve_b[14]},dtype()==pm::kFloat64 ? 1e-11 : 3e-5);
    }

    TEST_P(Primitives, TorchScalarAndEmptyAxisSemantics)
    {
        auto scalar = pm::ones({},options());
        values(scalar.index_select(0,indices({1},{0})),{1});
        values(scalar.gather(0,indices({2},{0,0})),{1,1});
        EXPECT_EQ(scalar.gather(-1,indices({},{0})).dim(),0);
        EXPECT_EQ(scalar.unfold(0,1,1).sizes(),(std::vector<pm::Index>{1}));
        EXPECT_EQ(scalar.unfold(-1,0,1).numel(),0);
        const auto empty_index = pm::empty({0},options().dtype(pm::kInt64));
        EXPECT_EQ(pm::ones({2,3},options()).gather(1,empty_index).sizes(),empty_index.sizes());
        values(pm::where(scalar.eq(scalar),3,7),{3});
        if (dtype()==pm::kBool) EXPECT_EQ(scalar.add(true).dtype(),pm::kBool);
        if (floating())
        {
            const double nan=std::numeric_limits<double>::quiet_NaN();
            values(scalar.clamp(nan,3),{nan});
            values(pm::ones({16500},options()).mul(0.25).sum(),{4125});
        }
        else if (dtype()!=pm::kBool)
        {
            EXPECT_THROW(pm::arange(0,2,0.5,options()),std::invalid_argument);
            const auto x=data({1,1,3},{0,1,2});
            values(F::pad(x,F::PadFuncOptions({-1,2}).mode(pm::kCircular)),{1,2,1,2});
            values(F::pad(x,F::PadFuncOptions({-1,2}).mode(pm::kReflect)),{1,2,1,0});
            EXPECT_THROW(F::pad(x,F::PadFuncOptions({-4,4})),std::invalid_argument);
        }
    }

    TEST_P(Primitives, BytePopcountCompositionAndInt64Wrap)
    {
        if (dtype()==pm::kUInt8)
        {
            auto a=data({4},{0,15,170,255}), b=data({4},{255,3,85,254});
            std::vector<pm::Index> counts(256);
            for (int i=0;i<256;++i) for(int bit=0;bit<8;++bit) counts[i]+=(i>>bit)&1;
            const auto lut=indices({256},counts);
            EXPECT_EQ(lut.index_select(0,a.bitwise_xor(b).to(pm::kInt64)).sum().item<pm::Index>(),19);
            values(a.masked_select(a.ne(0)),{15,170,255});
            const auto [top,where]=a.topk(2);
            values(top,{255,170}); values(where,{3,2});
        }
        if (dtype()==pm::kInt64)
        {
            const auto x=pm::full({},pm::Index(1)<<62,options());
            EXPECT_EQ(x.add(x).item<pm::Index>(),std::numeric_limits<pm::Index>::min());
            EXPECT_EQ(x.bitwise_left_shift(1).item<pm::Index>(),std::numeric_limits<pm::Index>::min());
            EXPECT_EQ(x.bitwise_right_shift(62).item<pm::Index>(),1);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Backends, Primitives, ::testing::Combine(
        ::testing::Values(pm::kCPU,pm::kCUDA,pm::kOpenCL,pm::kVulkan),
        ::testing::Values(pm::kFloat32,pm::kFloat64,pm::kInt64,pm::kBool,pm::kUInt8,pm::kUInt16,pm::kInt32)));
}

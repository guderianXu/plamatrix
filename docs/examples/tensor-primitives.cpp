#include <iostream>
#include <plamatrix/tensor.h>
#include <plamatrix/nn/functional.h>
#include <plamatrix/linalg.h>

int main()
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
#ifdef PLAMATRIX_USE_FLOAT
    using Number = float;
    constexpr auto dtype = pm::kFloat32;
#else
    using Number = double;
    constexpr auto dtype = pm::kFloat64;
#endif
    const auto options = pm::TensorOptions().dtype(dtype); // GPU-first Auto.
    const auto image = pm::arange(16, options).reshape({1,1,4,4});
    const auto padded = F::pad(image, F::PadFuncOptions({1,1,1,1}).mode(pm::kReplicate));
    const auto windows = padded.unfold(2,3,1).unfold(3,3,1);
    const auto local_sum = windows.sum(std::vector<pm::Index>{4,5});
    const auto differences = image.slice(3,1) - image.slice(3,0,-1);
    const auto filtered = pm::where(local_sum.isfinite(), local_sum.div(9).clamp(0,15), 0);
    const auto samples = filtered.reshape({16}).index_select(0,
        pm::arange(0,16,5,image.options().dtype(pm::kInt64)));

    // Independently usable gather and histogram accumulation.
    const auto indices = pm::arange(16,image.options().dtype(pm::kInt64)).remainder(4);
    const auto repeated = image.reshape({16}).gather(0,indices);
    auto histogram = pm::zeros({4},image.options());
    histogram.scatter_add_(0,indices,pm::ones({16},image.options()));
    const auto gram = image.reshape({4,4}).transpose(0,1).matmul(image.reshape({4,4}));
    const auto levels = pm::stack({image,image},0);
    const auto joined = pm::cat({samples,samples},0);

    // UInt8 bit packing stays separate from floating-point image operations.
    const auto byte_options = image.options().dtype(pm::kUInt8);
    const auto bits = pm::ones({4},byte_options).bitwise_left_shift(pm::arange(4,byte_options));
    const auto packed = bits.bitwise_xor(3).bitwise_and(15);

    // Preserve 16-bit sensor samples, then convert to floating point before scaling.
    std::uint16_t depth_mm[]{0, 1000, 40000, 65535};
    const auto depth = pm::from_blob(depth_mm, {2,2}, pm::TensorOptions().dtype(pm::kUInt16))
        .to(image.device());
    const auto depth_m = depth.to(dtype).mul(0.001);

    Number matrix[]{1,0,0,0,2,0,0,0,4};
    const auto A = pm::from_blob(matrix,{3,3},pm::TensorOptions().dtype(dtype)).to(image.device());
    const auto [solution,info] = pm::linalg::solve_ex(A,pm::ones({3},image.options()));
    std::cout << "window sums=" << local_sum.numel() << " histogram sum=" << histogram.sum().item<Number>()
              << " solve info=" << info.item<std::int32_t>() << '\n';
    return differences.numel()==12 && samples.numel()==4 && repeated.numel()==16 && gram.numel()==16 &&
           levels.size(0)==2 && joined.numel()==8 && packed.sum().item<pm::Index>()==21 &&
           histogram.sum().item<Number>()==Number(16) && info.item<std::int32_t>()==0 &&
           depth.max().item<std::uint16_t>()==65535 && depth_m.numel()==4 &&
           solution.select(0,2).item<Number>()==Number(0.25) ? 0 : 1;
}

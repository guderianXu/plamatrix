#include <iostream>

#include <plamatrix/tensor.h>

int main()
{
    namespace pm = plamatrix;
#ifdef PLAMATRIX_USE_FLOAT
    using Scalar = float;
    constexpr auto dtype = pm::kFloat32;
#else
    using Scalar = double;
    constexpr auto dtype = pm::kFloat64;
#endif
    Scalar distances[]{5, 1, 3, 2, 8, 4, 7, 6};
    const auto host = pm::from_blob(distances, {2, 4}, pm::TensorOptions().dtype(dtype));
    // Auto selects CUDA -> OpenCL -> Vulkan -> CPU for the enabled backends/dtype.
    const auto input = host.to(pm::TensorOptions().device(pm::kAuto));
    const auto [values, indices] = input.topk(2, -1, false, true);
    const auto sorted = pm::argsort(input, -1).cpu();
    const auto [lower, lower_ids] = pm::median(input, -1);
    const auto [upper, upper_ids] = pm::kthvalue(input, 3, -1);
    const auto totals = pm::cumsum(input, -1).cpu();
    if (sorted.data_ptr<pm::Index>()[0] != 1 || lower.select(0, 0).item<Scalar>() != Scalar(2) ||
        upper.select(0, 0).item<Scalar>() != Scalar(3) || totals.data_ptr<Scalar>()[3] != Scalar(11))
        return 1;
    const auto v = values.cpu();
    const auto i = indices.cpu();
    for (pm::Index row = 0; row < 2; ++row)
    {
        for (pm::Index rank = 0; rank < 2; ++rank)
        {
            const auto offset = row * 2 + rank;
            std::cout << "row=" << row << " rank=" << rank << " value=" << v.data_ptr<Scalar>()[offset]
                      << " index=" << i.data_ptr<pm::Index>()[offset] << '\n';
        }
    }
    return v.data_ptr<Scalar>()[0] == Scalar(1) && i.data_ptr<pm::Index>()[0] == 1 &&
           v.data_ptr<Scalar>()[1] == Scalar(2) && i.data_ptr<pm::Index>()[1] == 3 &&
           v.data_ptr<Scalar>()[2] == Scalar(4) && i.data_ptr<pm::Index>()[2] == 1 &&
           v.data_ptr<Scalar>()[3] == Scalar(6) && i.data_ptr<pm::Index>()[3] == 3 ? 0 : 1;
}

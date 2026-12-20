#include <iostream>
#include <vector>

#include <plamatrix/nn/functional.h>
#include <plamatrix/tensor.h>

int main()
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
#ifdef PLAMATRIX_USE_FLOAT
    using Scalar = float;
    constexpr auto dtype = pm::kFloat32;
#else
    using Scalar = double;
    constexpr auto dtype = pm::kFloat64;
#endif
    std::vector<Scalar> data(5 * 7 * 7, Scalar(0));
    data[(1 * 7 + 2) * 7 + 2] = Scalar(2);
    data[(3 * 7 + 4) * 7 + 4] = Scalar(-3);
    const auto host = pm::from_blob(data.data(), {1, 1, 5, 7, 7}, pm::TensorOptions().dtype(dtype));
    const auto volume = host.to(pm::TensorOptions().device(pm::kAuto));

    // General strict 3D extrema: compare the center against its 26 neighbors.
    const auto mask = pm::local_extrema3d(volume, pm::LocalExtremaOptions().threshold(0.1));
    const auto coordinates = mask.nonzero().cpu();
    const auto values = volume.masked_select(mask).cpu();
    for (pm::Index i = 0; i < coordinates.size(0); ++i)
    {
        const auto* coordinate = coordinates.data_ptr<pm::Index>() + i * volume.dim();
        std::cout << "depth=" << coordinate[2] << " row=" << coordinate[3]
                  << " col=" << coordinate[4] << " value=" << values.data_ptr<Scalar>()[i] << '\n';
    }

    // A fixed output shape avoids reading the candidate count to allocate the result.
    // Rows beyond the candidate count contain -1; candidates beyond capacity are truncated.
    const auto fixed = pm::nonzero_static(mask, 128);

    // Pooling and masks remain independently composable (this includes tied maxima).
    const auto pooled = F::max_pool3d(volume, F::MaxPool3dFuncOptions(3).stride(1).padding(1));
    const auto positive_maxima = volume.eq(pooled).logical_and(volume.gt(0.1));
    const auto positive_coordinates = positive_maxima.nonzero();
    return coordinates.size(0) == 2 && values.data_ptr<Scalar>()[0] == Scalar(2) &&
           values.data_ptr<Scalar>()[1] == Scalar(-3) && fixed.size(0) == 128 &&
           positive_coordinates.size(0) == 1 ? 0 : 1;
}

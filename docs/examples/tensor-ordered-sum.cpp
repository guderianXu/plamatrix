#include <iostream>
#include <plamatrix/tensor.h>

int main()
{
#if defined(PLAMATRIX_USE_FLOAT) || defined(PLAMATRIX_USE_DOUBLE)
    namespace pm = plamatrix;
#ifdef PLAMATRIX_USE_FLOAT
    const auto dtype = pm::kFloat32;
#else
    const auto dtype = pm::kFloat64;
#endif
    const auto options = pm::TensorOptions().device(pm::kCPU).dtype(dtype);
    const auto samples = pm::arange(1, 7, options).view({2, 3});
    const auto initial = pm::arange(10, 30, 10, options);
    const auto result = pm::ordered_sum(samples, 1, initial);
    // (10 + 1) + 2 + 3 = 16; (20 + 4) + 5 + 6 = 35.
    std::cout << result.select(0, 0).item<double>() << ' ' << result.select(0, 1).item<double>() << '\n';
    return result.select(0, 0).item<double>() == 16 && result.select(0, 1).item<double>() == 35 ? 0 : 1;
#else
    std::cout << "ordered_sum requires a floating dtype\n";
    return 0;
#endif
}

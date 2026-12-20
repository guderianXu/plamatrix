#include <cmath>
#include <iostream>

#include <plamatrix/nn.h>

int main()
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
#ifdef PLAMATRIX_USE_FLOAT
    const auto dtype = pm::kFloat32;
#else
    const auto dtype = pm::kFloat64;
#endif
    // Auto selects CUDA, OpenCL, Vulkan, then CPU, respecting dtype capabilities.
    const auto options = pm::TensorOptions().dtype(dtype);
    const auto input = pm::ones({1, 2, 8, 8}, options);
    const auto weight = pm::ones({3, 2, 3, 3}, input.options());
    const auto output = F::conv2d(input, weight, F::Conv2dFuncOptions().padding(1));
    const auto host = output.cpu();
    const auto value = dtype == pm::kFloat32 ? static_cast<double>(host.data_ptr<float>()[3 * 8 + 3])
                                           : host.data_ptr<double>()[3 * 8 + 3];
    const char* backend = "CPU";
    switch (output.device().type())
    {
    case pm::kCUDA: backend = "CUDA"; break;
    case pm::kOpenCL: backend = "OpenCL"; break;
    case pm::kVulkan: backend = "Vulkan"; break;
    default: break;
    }
    std::cout << "backend=" << backend << ", center=" << value << '\n';
    if (std::abs(value - 18.0) > 1e-5) return 1;

    // Partial options preserve dtype. A forced copy can be filled through scalar broadcasting.
    const auto host_alias = host.to(pm::TensorOptions().device(pm::kCPU));
    if (host_alias.dtype() != dtype) return 1;
    auto independent = host.to(pm::TensorOptions(), false, true);
    independent.copy_(pm::full({}, 2.5, host.options()));
    const auto filled = dtype == pm::kFloat32 ? static_cast<double>(independent.data_ptr<float>()[0])
                                            : independent.data_ptr<double>()[0];
    if (std::abs(filled - 2.5) > 1e-5) return 1;

    pm::nn::Conv2d convolution(pm::nn::Conv2dOptions(2, 3, 3).padding(1).dtype(dtype).device(input.device()));
    convolution.weight.copy_(weight);
    convolution.bias.zero_();
    pm::Tensor reused;
    for (int frame = 0; frame < 3; ++frame)
    {
        convolution.apply(input, reused);
    }
    const auto difference = reused.cpu();
    const auto actual = dtype == pm::kFloat32 ? static_cast<double>(difference.data_ptr<float>()[3 * 8 + 3])
                                            : difference.data_ptr<double>()[3 * 8 + 3];
    return std::abs(actual - value) > 1e-5 ? 1 : 0;
}

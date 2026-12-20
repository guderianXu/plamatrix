#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <plamatrix/plamatrix.h>
#include <plamatrix/backend/v1/device.h>
#include <plamatrix/backend/v1/execution.h>
#include <plamatrix/backend/v1/execution_policy.h>
#include <plamatrix/tensor.h>

namespace pm = plamatrix;
namespace api = plamatrix::backend::v1;
static_assert(!std::is_same_v<pm::Device, api::Device>);

namespace
{
    void require(bool ok, const char* message)
    {
        if (!ok)
            throw std::runtime_error(message);
    }

    template <typename Scalar>
    void check(pm::DeviceType device, api::Backend backend, bool no_device)
    {
        constexpr auto dtype = std::is_same_v<Scalar, float> ? pm::kFloat32 : pm::kFloat64;
        const auto options = pm::TensorOptions().dtype(dtype).device(device);
        if (no_device)
        {
            require(pm::defaultDevice(dtype).is_cpu(), "Auto did not select CPU");
            require(!pm::isAvailable(pm::kCUDA, dtype), "CUDA still visible");
            bool rejected = false;
            try
            {
                static_cast<void>(pm::ones({2, 2}, pm::TensorOptions().dtype(dtype).device(pm::kCUDA)));
            }
            catch (const std::runtime_error&)
            {
                rejected = true;
            }
            require(rejected, "Explicit CUDA request silently succeeded");
        }

        require(pm::isAvailable(device, dtype), "Requested Tensor backend or precision unavailable");
        const auto a = pm::full({2, 3}, 2.0, options);
        const auto b = pm::ones({3, 4}, options);
        const auto product = pm::matmul(a, b);
        require(product.device() == pm::Device(device) && product.dtype() == dtype, "Tensor fallback");
        require(product.size(0) == 2 && product.size(1) == 4, "Incorrect Tensor shape");
        const auto host = product.cpu();
        for (pm::Index i = 0; i < host.numel(); ++i)
            require(host.data_ptr<Scalar>()[i] == 6, "Incorrect Tensor product");

        const api::ScopedExecutionPolicy policy(device == pm::kCPU ? api::ExecutionPolicy::CpuOnly
                                                                  : api::ExecutionPolicy::GpuRequired, backend);
        using Matrix = pm::Matrix<Scalar, pm::Dynamic, pm::Dynamic>;
        const Matrix left = Matrix::Ones(2, 3);
        const Matrix right = Matrix::Ones(3, 4);
        const Matrix result = left * right + left * right;
        for (pm::Index row = 0; row < 2; ++row)
            for (pm::Index col = 0; col < 4; ++col)
                require(result(row, col) == 6, "Incorrect Matrix result");
        std::cout << "Matrix, backend/v1 and Tensor passed Float" << sizeof(Scalar) * 8 << '\n';
    }
}

int main(int argc, char** argv)
{
    try
    {
        const std::string mode = argc == 2 ? argv[1] : "";
        auto device = pm::kCPU;
        auto backend = api::Backend::Cuda; // Ignored by CpuOnly, but must be a GPU preference.
        if (mode == "cuda")
        {
            device = pm::kCUDA;
            backend = api::Backend::Cuda;
        }
        else if (mode == "opencl")
        {
            device = pm::kOpenCL;
            backend = api::Backend::OpenCl;
        }
        else if (mode == "vulkan")
        {
            device = pm::kVulkan;
            backend = api::Backend::Vulkan;
        }
        else
            require(mode == "cpu" || mode == "no-device", "Unknown device");
        require(pm::ones({1}, pm::kCPU).dtype() == pm::kDefaultFloat, "Invalid factory default dtype");
        require(pm::isAvailable(pm::kCPU), "Default CPU dtype unavailable");
        std::cout << "Required backend " << mode << '\n';
#ifdef PLAMATRIX_USE_FLOAT
        check<float>(device, backend, mode == "no-device");
#else
        require(device != pm::kVulkan, "Vulkan dense operations require Float32");
        require(!pm::isAvailable(pm::kCPU, pm::kFloat32), "Unexpected Float32 support");
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (device != pm::kVulkan && (device != pm::kOpenCL || pm::isAvailable(device, pm::kFloat64)))
            check<double>(device, backend, mode == "no-device");
        else
            std::cout << "Float64 outside this device's dense/Tensor capabilities\n";
#else
        require(!pm::isAvailable(pm::kCPU, pm::kFloat64), "Unexpected Float64 support");
#endif
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

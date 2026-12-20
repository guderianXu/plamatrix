#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include "casting.h"
#include "opencl_kernels.h"
#include "plamatrix/internal/opencl/native.h"
#include "plamatrix/internal/opencl/runtime.h"

namespace plamatrix::internal::casting
{
    namespace
    {
        struct State
        {
            cl_program program = nullptr;
            cl_kernel kernel = nullptr;
            ~State()
            {
                if (kernel) static_cast<void>(clReleaseKernel(kernel));
                if (program) static_cast<void>(clReleaseProgram(program));
            }
        };
        std::shared_ptr<State> stateFor(const Tensor& input, ScalarType target)
        {
            static std::mutex mutex;
            static std::map<std::tuple<tensor::Context*, ScalarType, ScalarType>, std::shared_ptr<State>> states;
            std::lock_guard<std::mutex> lock(mutex);
            const auto key = std::make_tuple(tensor::Access::storage(input).context.get(), input.dtype(), target);
            const auto found = states.find(key);
            if (found != states.end()) return found->second;
            const auto name = [](ScalarType type)
            {
                return type == kFloat32 ? "float" : type == kFloat64 ? "double" :
                    type == kInt64 ? "long" : type == kInt32 ? "int" : type == kUInt16 ? "ushort" : "uchar";
            };
            std::string source = input.dtype() == kFloat64 || target == kFloat64 ?
                "#if defined(cl_khr_fp64)\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                "#elif defined(cl_amd_fp64)\n#pragma OPENCL EXTENSION cl_amd_fp64 : enable\n#endif\n" : "";
            source += std::string("typedef ") + name(input.dtype()) + " Source; typedef " + name(target) + " Target;\n";
            source += "#define SOURCE_REAL " + std::to_string(tensorops::floating(input.dtype())) +
                "\n#define TARGET_KIND " + std::to_string(static_cast<int>(target)) + "\n";
            source += castOpenClSource;
            auto state = std::make_shared<State>();
            auto& context = *std::get<0>(key)->execution;
            const auto* text = source.c_str(); const auto length = source.size(); cl_int status;
            state->program = clCreateProgramWithSource(opencl::NativeAccess::context(context), 1, &text, &length, &status);
            opencl::checkOpenCl(status, "Create Tensor operation program");
            const auto device = opencl::NativeAccess::device(context);
            status = clBuildProgram(state->program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
            if (status != CL_SUCCESS)
            {
                std::size_t length = 0;
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    0, nullptr, &length), "Query Tensor build log");
                std::string log(length, '\0');
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    length, log.data(), nullptr), "Read Tensor build log");
                throw Error(ErrorCode::BackendFailure, "Tensor OpenCL build failed: " + log, Backend::OpenCl, status);
            }
            state->kernel = clCreateKernel(state->program, "tensor_cast", &status);
            opencl::checkOpenCl(status, "Create Tensor operation kernel");
            states.emplace(key, state);
            return state;
        }
    }
    void openCl(tensorops::Task& t)
    {
        auto state = stateFor(t.a,t.out.dtype());
        auto metadata = from_blob(t.metadata.data(), {static_cast<Index>(t.metadata.size())},
            TensorOptions().device(kCPU).dtype(kInt64)).to(t.out.device());
        auto dummy = empty({8}, t.a.options());
        const auto memory = [&](const Tensor& x)
        {
            return static_cast<cl_mem>(tensor::Access::storage(x.defined() && x.numel() ? x : dummy).native());
        };
        const cl_mem buffers[]{memory(t.a), memory(t.out), memory(t.aux), memory(metadata)};
        for (cl_uint i = 0; i < 4; ++i)
            opencl::checkOpenCl(clSetKernelArg(state->kernel, i, sizeof(cl_mem), &buffers[i]), "Bind Tensor buffer");
        opencl::checkOpenCl(clSetKernelArg(state->kernel, 4, sizeof(t.parameters), &t.parameters), "Bind Tensor parameters");
        const std::size_t local = 64;
        const auto groups = static_cast<std::size_t>(std::min<Index>((t.parameters.count - 1) / 64 + 1, 65535));
        const auto global = groups * local;
        auto& context = *tensor::Access::storage(t.out).context->execution;
        opencl::checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(context), state->kernel,
            1, nullptr, &global, &local, 0, nullptr, nullptr), "Dispatch Tensor operation");
        context.synchronize();
    }
}

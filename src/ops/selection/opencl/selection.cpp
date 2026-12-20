#include <algorithm>
#include <map>
#include <string>

#include "kernels.h"
#include "plamatrix/internal/opencl/native.h"
#include "plamatrix/internal/opencl/runtime.h"
#include "plamatrix/internal/ops/selection.h"

namespace plamatrix::internal::selection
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

        std::shared_ptr<State> stateFor(const tensor::Storage& input)
        {
            static std::mutex mutex;
            static std::map<std::pair<tensor::Context*, ScalarType>, std::shared_ptr<State>> states;
            std::lock_guard<std::mutex> lock(mutex);
            const auto key = std::make_pair(input.context.get(), input.dtype);
            const auto cached = states.find(key);
            if (cached != states.end()) return cached->second;
            auto state = std::make_shared<State>();
            std::string source;
            if (input.dtype == kInt64) source = "#define IS_INTEGER 1\ntypedef long scalar_t;\n";
            else if (input.dtype == kFloat32) source = "#define IS_INTEGER 0\ntypedef float scalar_t;\n";
            else source = "#define IS_INTEGER 0\n#if defined(cl_khr_fp64)\n"
                          "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#elif defined(cl_amd_fp64)\n"
                          "#pragma OPENCL EXTENSION cl_amd_fp64 : enable\n#endif\ntypedef double scalar_t;\n";
            source += topkOpenClSource;
            const auto* data = source.c_str();
            const auto size = source.size();
            auto& context = *input.context->execution;
            cl_int status;
            state->program = clCreateProgramWithSource(
                opencl::NativeAccess::context(context), 1, &data, &size, &status);
            opencl::checkOpenCl(status, "Create topk program");
            const auto device = opencl::NativeAccess::device(context);
            status = clBuildProgram(state->program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
            if (status != CL_SUCCESS)
            {
                std::size_t size = 0;
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    0, nullptr, &size), "Query topk build log size");
                std::string log(size, '\0');
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    size, log.data(), nullptr), "Read topk build log");
                throw Error(ErrorCode::BackendFailure, "topk OpenCL build failed: " + log, Backend::OpenCl, status);
            }
            state->kernel = clCreateKernel(state->program, "topk_op", &status);
            opencl::checkOpenCl(status, "Create topk kernel");
            std::size_t max_group = 0;
            opencl::checkOpenCl(clGetKernelWorkGroupInfo(state->kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                sizeof(max_group), &max_group, nullptr), "Query topk workgroup size");
            if (max_group < 64) throw Error(ErrorCode::UnsupportedOperation, "topk requires 64 OpenCL work items");
            states.emplace(key, state);
            return state;
        }
    }

    void topkOpenCl(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                    TopkParameters p)
    {
        const auto state = stateFor(input);
        const cl_mem buffers[]{static_cast<cl_mem>(input.native()), static_cast<cl_mem>(values.native()),
                               static_cast<cl_mem>(indices.native())};
        for (cl_uint index = 0; index < 3; ++index)
            opencl::checkOpenCl(clSetKernelArg(state->kernel, index, sizeof(cl_mem), &buffers[index]),
                               "Bind topk buffer");
        opencl::checkOpenCl(clSetKernelArg(state->kernel, 3, sizeof(p), &p), "Bind topk parameters");
        const std::size_t local = 64;
        const auto groups = std::min<std::size_t>(p.k <= 2 ? p.lanes : (p.lanes - 1) / 64 + 1, 65535);
        const std::size_t global = groups * local;
        opencl::checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(*input.context->execution),
            state->kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr), "Dispatch topk");
        input.context->execution->synchronize();
    }
}

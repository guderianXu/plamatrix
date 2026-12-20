#include <algorithm>
#include <map>
#include <string>
#include "portable.h"
#include "opencl_kernels.h"
#include "plamatrix/internal/opencl/native.h"
#include "plamatrix/internal/opencl/runtime.h"

namespace plamatrix::internal::candidates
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
        std::shared_ptr<State> stateFor(const Tensor& input)
        {
            static std::mutex mutex;
            static std::map<std::pair<tensor::Context*, ScalarType>, std::shared_ptr<State>> states;
            std::lock_guard<std::mutex> lock(mutex);
            const auto key = std::make_pair(tensor::Access::storage(input).context.get(), input.dtype());
            const auto found = states.find(key);
            if (found != states.end()) return found->second;
            auto state = std::make_shared<State>();
            std::string source;
            if (input.dtype() == kFloat64)
                source = "#if defined(cl_khr_fp64)\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                    "#elif defined(cl_amd_fp64)\n#pragma OPENCL EXTENSION cl_amd_fp64 : enable\n#endif\n"
                    "#define IS_FLOAT 1\n#define IS_DOUBLE 1\ntypedef double scalar_t;\n";
            else if (input.dtype() == kFloat32)
                source = "#define IS_FLOAT 1\n#define IS_DOUBLE 0\ntypedef float scalar_t;\n";
            else if (input.dtype() == kInt64)
                source = "#define IS_FLOAT 0\n#define IS_DOUBLE 0\ntypedef long scalar_t;\n";
            else source = "#define IS_FLOAT 0\n#define IS_DOUBLE 0\ntypedef uchar scalar_t;\n";
            source += candidateOpenClSource;
            const auto* text = source.c_str();
            const auto length = source.size();
            auto& context = *key.first->execution;
            cl_int status;
            state->program = clCreateProgramWithSource(opencl::NativeAccess::context(context), 1, &text, &length, &status);
            opencl::checkOpenCl(status, "Create candidate program");
            const auto device = opencl::NativeAccess::device(context);
            status = clBuildProgram(state->program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
            if (status != CL_SUCCESS)
            {
                std::size_t length = 0;
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    0, nullptr, &length), "Query candidate build log");
                std::string log(length, '\0');
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    length, log.data(), nullptr), "Read candidate build log");
                throw Error(ErrorCode::BackendFailure, "Candidate OpenCL build failed: " + log, Backend::OpenCl, status);
            }
            state->kernel = clCreateKernel(state->program, "candidates", &status);
            opencl::checkOpenCl(status, "Create candidate kernel");
            std::size_t max_group = 0;
            opencl::checkOpenCl(clGetKernelWorkGroupInfo(state->kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                sizeof(max_group), &max_group, nullptr), "Query candidate work group size");
            if (max_group < 64)
            {
                throw Error(ErrorCode::BackendFailure, "Candidate kernels require 64 work items per group",
                    Backend::OpenCl);
            }
            states.emplace(key, state);
            return state;
        }
    }
    void openCl(const Task& t)
    {
        auto p = parameters(t);
        auto state = stateFor(*t.a);
        const auto options = t.a->options().dtype(kInt64);
        auto prefix = t.operation == Operation::Compact ? empty({t.a->numel()}, options) : *t.a;
        auto sums = t.operation == Operation::Compact ? empty({(t.a->numel() + 63) / 64}, options) : *t.a;
        const auto memory = [](const Tensor& x) { return static_cast<cl_mem>(tensor::Access::storage(x).native()); };
        const cl_mem buffers[]{memory(*t.a), memory(t.b ? *t.b : *t.a), memory(*t.out),
            memory(prefix), memory(sums), memory(t.count ? *t.count : *t.a)};
        for (cl_uint i = 0; i < 6; ++i)
            opencl::checkOpenCl(clSetKernelArg(state->kernel, i, sizeof(cl_mem), &buffers[i]), "Bind candidate buffer");
        const auto dispatch = [&](std::uint32_t op, std::size_t groups)
        {
            p.operation = op;
            opencl::checkOpenCl(clSetKernelArg(state->kernel, 6, sizeof(p), &p), "Bind candidate parameters");
            const std::size_t local = 64, global = std::min<std::size_t>(groups, 65535) * local;
            opencl::checkOpenCl(clEnqueueNDRangeKernel(
                opencl::NativeAccess::queue(*tensor::Access::storage(*t.a).context->execution),
                state->kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr), "Dispatch candidates");
        };
        dispatch(p.operation, (static_cast<std::size_t>(p.n) + 63) / 64);
        if (t.operation == Operation::Compact)
        {
            dispatch(5, 1);
            dispatch(6, (static_cast<std::size_t>(p.n) + 63) / 64);
        }
        tensor::Access::storage(*t.a).context->execution->synchronize();
    }
}

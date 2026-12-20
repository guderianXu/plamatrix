#include "plamatrix/internal/ops/convolution.h"

#ifdef PLAMATRIX_WITH_OPENCL

#include <string>

#include "kernels.h"
#include "plamatrix/internal/opencl/native.h"
#include "plamatrix/internal/opencl/runtime.h"

namespace plamatrix::internal::convolution
{
    using tensor::Storage;
    namespace
    {
        struct OpenClState
        {
            cl_program program = nullptr;
            cl_kernel kernel = nullptr;
            ~OpenClState()
            {
                if (kernel) static_cast<void>(clReleaseKernel(kernel));
                if (program) static_cast<void>(clReleaseProgram(program));
            }
        };

        std::shared_ptr<OpenClState> createState(const Storage& input)
        {
            auto state = std::make_shared<OpenClState>();
            auto& context = *input.context->execution;
            std::string source = input.dtype == kFloat32 ? "typedef float scalar_t;\n" :
                "#if defined(cl_khr_fp64)\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                "#elif defined(cl_amd_fp64)\n#pragma OPENCL EXTENSION cl_amd_fp64 : enable\n"
                "#endif\ntypedef double scalar_t;\n";
            source += convolutionOpenClSource;
            const char* pointer = source.c_str();
            const std::size_t size = source.size();
            cl_int status;
            state->program = clCreateProgramWithSource(opencl::NativeAccess::context(context), 1, &pointer, &size, &status);
            opencl::checkOpenCl(status, "Create Conv2d program");
            const auto device = opencl::NativeAccess::device(context);
            status = clBuildProgram(state->program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
            if (status != CL_SUCCESS)
            {
                std::size_t log_size = 0;
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                                                        0, nullptr, &log_size), "Read Conv2d build log size");
                std::string log(log_size, '\0');
                opencl::checkOpenCl(clGetProgramBuildInfo(state->program, device, CL_PROGRAM_BUILD_LOG,
                    log_size, log.data(), nullptr), "Read Conv2d build log");
                throw Error(ErrorCode::BackendFailure, "Conv2d OpenCL build failed: " + log, Backend::OpenCl, status);
            }
            state->kernel = clCreateKernel(state->program, "conv_op", &status);
            opencl::checkOpenCl(status, "Create Conv2d kernel");
            std::size_t max_group = 0;
            opencl::checkOpenCl(clGetKernelWorkGroupInfo(state->kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                sizeof(max_group), &max_group, nullptr), "Query Conv2d workgroup size");
            if (max_group < 64) throw Error(ErrorCode::UnsupportedOperation, "Conv2d requires 64 OpenCL work items");
            return state;
        }
    }

    void convOpenCl(const Storage& input, const Storage& weight, const Storage* bias, Storage& output,
                    ConvParameters p, ConvWorkspace& workspace)
    {
        if (!workspace.backend_state) workspace.backend_state = createState(input);
        const auto state = std::static_pointer_cast<OpenClState>(workspace.backend_state);
        const cl_mem buffers[] = {static_cast<cl_mem>(input.native()), static_cast<cl_mem>(weight.native()),
            static_cast<cl_mem>(bias ? bias->native() : input.native()),
            static_cast<cl_mem>(p.pointwise ? input.native() : workspace.patches->native()),
            static_cast<cl_mem>(p.pointwise ? output.native() : workspace.product->native()),
            static_cast<cl_mem>(output.native())};
        for (cl_uint index = 0; index < 6; ++index)
            opencl::checkOpenCl(clSetKernelArg(state->kernel, index, sizeof(cl_mem), &buffers[index]), "Bind Conv2d buffer");
        const auto queue = opencl::NativeAccess::queue(*input.context->execution);
        const auto dispatch = [&](std::uint32_t operation, std::size_t count)
        {
            p.operation = operation;
            opencl::checkOpenCl(clSetKernelArg(state->kernel, 6, sizeof(p), &p), "Bind Conv2d parameters");
            const std::size_t local = 64, global = ((count + local - 1) / local) * local;
            opencl::checkOpenCl(clEnqueueNDRangeKernel(queue, state->kernel, 1, nullptr, &global, &local,
                                                     0, nullptr, nullptr), "Dispatch Conv2d");
        };
        if (!p.pointwise) dispatch(0, static_cast<std::size_t>(p.tile) * p.inner);
        dispatch(1, ((static_cast<std::size_t>(p.tile) + 7) / 8) *
                    ((static_cast<std::size_t>(p.oc / p.groups) + 7) / 8) * 64);
        if (!p.pointwise) dispatch(2, static_cast<std::size_t>(p.tile) * (p.oc / p.groups));
        input.context->execution->synchronize();
    }
}
#endif

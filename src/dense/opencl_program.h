#pragma once

#include <memory>
#include <string>
#include <type_traits>

#include <CL/cl.h>

#include "plamatrix/internal/opencl/native.h"
#include "opencl_kernels.h"

namespace plamatrix::internal::detail
{
    namespace
    {
        void checkOpenCl(cl_int status, const char* operation)
        {
            if (status != CL_SUCCESS)
            {
                throw Error(
                    ErrorCode::BackendFailure, std::string("OpenCL ") + operation + " failed", Backend::OpenCl, status);
            }
        }

        template <typename Scalar> class OpenClProgram
        {
        public:
            explicit OpenClProgram(ExecutionContext& context) : _context(&context)
            {
                const char* source = openclDenseKernels;
                cl_int status = CL_SUCCESS;
                _program.reset(clCreateProgramWithSource(
                    opencl::NativeAccess::context(context), 1, &source, nullptr, &status));
                checkOpenCl(status, "clCreateProgramWithSource");
                const char* options = std::is_same_v<Scalar, double> ? "-DUSE_DOUBLE=1" : "";
                const cl_device_id device = opencl::NativeAccess::device(context);
                std::size_t maximum_work_group_size = 0;
                _supportsTiledGemm = clGetDeviceInfo(device,
                                                     CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                                     sizeof(maximum_work_group_size),
                                                     &maximum_work_group_size,
                                                     nullptr) == CL_SUCCESS &&
                                     maximum_work_group_size >= 256;
                status = clBuildProgram(_program.get(), 1, &device, options, nullptr, nullptr);
                if (status != CL_SUCCESS)
                {
                    std::size_t size = 0;
                    clGetProgramBuildInfo(_program.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
                    std::string log(size, '\0');
                    if (size != 0)
                    {
                        clGetProgramBuildInfo(_program.get(), device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
                    }
                    throw Error(
                        ErrorCode::BackendFailure, "OpenCL dense kernel build failed: " + log, Backend::OpenCl, status);
                }
            }

            cl_kernel kernel(const char* name) const
            {
                cl_int status = CL_SUCCESS;
                cl_kernel result = clCreateKernel(_program.get(), name, &status);
                checkOpenCl(status, "clCreateKernel");
                return result;
            }

            ExecutionContext& context() const noexcept
            {
                return *_context;
            }

            bool supportsTiledGemm() const noexcept
            {
                return _supportsTiledGemm;
            }

        private:
            ExecutionContext* _context;
            using Program = std::unique_ptr<std::remove_pointer_t<cl_program>, decltype(&clReleaseProgram)>;
            Program _program{nullptr, &clReleaseProgram};
            bool _supportsTiledGemm = false;
        };

        template <typename Scalar> OpenClProgram<Scalar>& openClProgram(ExecutionContext& context)
        {
            static OpenClProgram<Scalar> program(context);
            return program;
        }

        template <typename Value> void setOpenClArg(cl_kernel kernel, cl_uint index, const Value& value)
        {
            checkOpenCl(clSetKernelArg(kernel, index, sizeof(Value), &value), "clSetKernelArg");
        }
    } // namespace
} // namespace plamatrix::internal::detail

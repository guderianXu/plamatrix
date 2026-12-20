#include <algorithm>
#include <map>
#include <string>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/internal/tensor_opencl_source.h"
#include "plamatrix/internal/opencl/native.h"
#include "plamatrix/internal/opencl/runtime.h"

namespace plamatrix::internal::tensorops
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
            const auto kind = static_cast<int>(input.dtype());
            const bool real = floating(input.dtype());
            const auto scalar_name = input.dtype() == kFloat32 ? "float" : input.dtype() == kFloat64 ? "double" :
                input.dtype() == kInt64 ? "long" : input.dtype() == kInt32 ? "int" :
                input.dtype() == kUInt16 ? "ushort" : "uchar";
            std::string source = input.dtype() == kFloat64 ?
                "#if defined(cl_khr_fp64)\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                "#elif defined(cl_amd_fp64)\n#pragma OPENCL EXTENSION cl_amd_fp64 : enable\n#endif\n" : "";
            source += "#define KIND " + std::to_string(kind) + "\n#define REAL " + std::to_string(real) +
                "\n#define BITS " + std::to_string(tensor::scalarBytes(input.dtype()) * 8) +
                "\n#define SMIN " + (input.dtype() == kInt64 ? std::string("(-9223372036854775807L-1L)") :
                    input.dtype() == kInt32 ? std::string("(-2147483647-1)") : std::string("0")) + "\n";
            source += std::string("typedef ") + scalar_name + " scalar_t; typedef scalar_t S; typedef long I; typedef ulong U;\n";
            source += R"CLC(
#define S(x) ((scalar_t)(x))
#define ORDERED_VALUE volatile
#define I(x) ((long)(x))
#define U(x) ((ulong)(x))
#define int(x) ((int)(x))
#define uint(x) ((uint)(x))
typedef struct { long count; long args[8]; int kind, op; } Params;
#define P p
#define META_PARAM __global const long* m,
#define META_ARG m,
#define ALL_PARAMS __global S* a, __global const S* b, __global const uchar* c, __global S* out, __global uchar* aux, __global const long* m, Params p,
#define ALL_ARGS a,b,c,out,aux,m,p,
#define M(i) m[(i)]
#define A(i) a[(i)]
#define ASTORE(i,v) a[(i)]=(v)
#define B(i) b[(i)]
#define C(i) c[(i)]
#define CVAL(i) ((__global const S*)c)[(i)]
#define Y(i,v) out[(i)]=(v)
#define YLOAD(i) out[(i)]
#define FLAG(i,v) ((__global uchar*)out)[(i)]=(uchar)(v)
#define INFO(i,v) ((__global int*)aux)[(i)]=(v)
#define INFO_LOAD(i) ((__global int*)aux)[(i)]
#define Z(i,v) ((__global long*)aux)[(i)]=(v)
#define IDX(i) ((__global const long*)b)[(i)]
#define ATAN2(a,b) atan2(a,b)
#define ROUND(a) rint(a)
#define FMOD(a,b) fmod(a,b)
#define ABS(a) fabs(a)
#if REAL
#define FINITE(a) isfinite(a)
#else
#define FINITE(a) 1
#endif
)CLC";
            source += input.dtype() == kFloat32 ? "#define FILL_VALUE(lo,hi) as_float((uint)(lo))\n" :
                input.dtype() == kFloat64 ? "#define FILL_VALUE(lo,hi) as_double(((ulong)(hi)<<32)|(ulong)(lo))\n" :
                input.dtype() == kInt64 ? "#define FILL_VALUE(lo,hi) as_long(((ulong)(hi)<<32)|(ulong)(lo))\n" :
                input.dtype() == kInt32 ? "#define FILL_VALUE(lo,hi) as_int((uint)(lo))\n" :
                input.dtype() == kUInt16 ? "#define FILL_VALUE(lo,hi) ((scalar_t)((lo)&65535u))\n" :
                "#define FILL_VALUE(lo,hi) ((scalar_t)((lo)&255u))\n";
            source += deviceSource;
            source += R"CLC(
__kernel void tensor_ops(__global S* a, __global const S* b, __global const uchar* c,
                         __global S* out, __global uchar* aux, __global const long* m, Params p)
{
    if (p.kind==0 && p.op==23 && p.args[4]!=0)
    {
        if (get_global_id(0)!=0) return;
        for (long i=0; i<p.count; ++i) compute(ALL_ARGS i);
        return;
    }
    for (long i=get_global_id(0); i<p.count; i+=get_global_size(0)) compute(ALL_ARGS i);
}
)CLC";
            auto state = std::make_shared<State>();
            auto& context = *key.first->execution;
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
            state->kernel = clCreateKernel(state->program, "tensor_ops", &status);
            opencl::checkOpenCl(status, "Create Tensor operation kernel");
            states.emplace(key, state);
            return state;
        }
    }
    void openCl(Task& t)
    {
        auto state = stateFor(t.a);
        auto metadata = from_blob(t.metadata.data(), {static_cast<Index>(t.metadata.size())},
            TensorOptions().device(kCPU).dtype(kInt64)).to(t.out.device());
        auto dummy = empty({8}, t.a.options());
        const auto memory = [&](const Tensor& x)
        {
            return static_cast<cl_mem>(tensor::Access::storage(x.defined() && x.numel() ? x : dummy).native());
        };
        const cl_mem buffers[]{memory(t.a), memory(t.b), memory(t.c), memory(t.out), memory(t.aux), memory(metadata)};
        for (cl_uint i = 0; i < 6; ++i)
            opencl::checkOpenCl(clSetKernelArg(state->kernel, i, sizeof(cl_mem), &buffers[i]), "Bind Tensor buffer");
        opencl::checkOpenCl(clSetKernelArg(state->kernel, 6, sizeof(t.parameters), &t.parameters), "Bind Tensor parameters");
        const std::size_t local = 64;
        const auto groups = static_cast<std::size_t>(std::min<Index>((t.parameters.count - 1) / 64 + 1, 65535));
        const auto global = groups * local;
        auto& context = *tensor::Access::storage(t.out).context->execution;
        opencl::checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(context), state->kernel,
            1, nullptr, &global, &local, 0, nullptr, nullptr), "Dispatch Tensor operation");
        context.synchronize();
    }
}

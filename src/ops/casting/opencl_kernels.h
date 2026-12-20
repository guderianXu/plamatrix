#pragma once
namespace plamatrix::internal::casting
{
    inline constexpr const char* castOpenClSource = R"CLC(
typedef struct { long count; long args[8]; int kind, op; } Params;
long tensor_offset(__global const long* m, int slot, long index)
{
    long rank = m[0], result = m[1 + 5 * rank + slot];
    for (long d = rank; d-- > 0;)
    {
        result += (index % m[1 + d]) * m[1 + (slot + 1) * rank + d];
        index /= m[1 + d];
    }
    return result;
}
__kernel void tensor_cast(__global const Source* source, __global Target* target,
                          __global int* status, __global const long* metadata, Params p)
{
    for (long i = get_global_id(0); i < p.count; i += get_global_size(0))
    {
        Source value = source[tensor_offset(metadata,0,i)];
        if (p.op == 0)
        {
#if SOURCE_REAL
            Source limit = (Source)(TARGET_KIND == 5 ? 2147483648.0 : 9223372036854775808.0);
            if (!isfinite(value) || value < -limit || value >= limit) atomic_or(status,1);
#endif
            continue;
        }
        long out = tensor_offset(metadata,3,i);
#if TARGET_KIND == 3
        target[out] = value != 0;
#elif (TARGET_KIND == 4 || TARGET_KIND == 6) && SOURCE_REAL
        target[out] = (Target)((long)value);
#else
        target[out] = (Target)value;
#endif
    }
}
)CLC";
}

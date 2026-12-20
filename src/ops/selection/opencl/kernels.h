#pragma once

namespace plamatrix::internal::selection
{
    inline constexpr const char* topkOpenClSource = R"CLC(
typedef struct { uint lanes, axis, inner, k, largest, kind; } Params;
int better(scalar_t a, uint ia, scalar_t b, uint ib, uint largest)
{
    if (ia == 0xffffffffu) return 0;
    if (ib == 0xffffffffu) return 1;
#if !IS_INTEGER
    int an = isnan(a), bn = isnan(b);
    if (an != bn) return largest ? an : bn;
    if (an) return ia < ib;
#endif
    if (a == b) return ia < ib;
    return largest ? a > b : a < b;
}
void insert(scalar_t v, uint idx, scalar_t* a, uint* ia, scalar_t* b, uint* ib, uint largest)
{
    if (better(v, idx, *a, *ia, largest))
    {
        *b = *a; *ib = *ia; *a = v; *ia = idx;
    }
    else if (better(v, idx, *b, *ib, largest))
    {
        *b = v; *ib = idx;
    }
}
__kernel void topk_op(__global const scalar_t* input, __global scalar_t* values,
                      __global long* indices, Params p)
{
    if (p.k > 2)
    {
        for (uint lane = get_global_id(0); lane < p.lanes; lane += get_global_size(0))
        {
            uint start = (lane / p.inner) * p.axis * p.inner + lane % p.inner;
            scalar_t prev = 0;
            uint pi = 0xffffffffu;
            for (uint rank = 0; rank < p.k; ++rank)
            {
                scalar_t best = 0;
                uint bi = 0xffffffffu;
                for (uint j = 0; j < p.axis; ++j)
                {
                    scalar_t value = input[start + j * p.inner];
                    if (rank > 0 && !better(prev, pi, value, j, p.largest)) continue;
                    if (better(value, j, best, bi, p.largest)) { best = value; bi = j; }
                }
                uint out = (lane / p.inner) * p.k * p.inner + rank * p.inner + lane % p.inner;
                values[out] = best; indices[out] = (long)bi;
                prev = best; pi = bi;
            }
        }
        return;
    }
    __local scalar_t first[64], second[64];
    __local uint i1[64], i2[64];
    uint tid = get_local_id(0);
    for (uint lane = get_group_id(0); lane < p.lanes; lane += get_num_groups(0))
    {
        scalar_t a = 0, b = 0;
        uint ia = 0xffffffffu, ib = 0xffffffffu;
        uint start = (lane / p.inner) * p.axis * p.inner + lane % p.inner;
        for (uint j = tid; j < p.axis; j += 64)
            insert(input[start + j * p.inner], j, &a, &ia, &b, &ib, p.largest);
        first[tid] = a; second[tid] = b; i1[tid] = ia; i2[tid] = ib;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint step = 32; step > 0; step /= 2)
        {
            if (tid < step)
            {
                insert(first[tid + step], i1[tid + step], &a, &ia, &b, &ib, p.largest);
                insert(second[tid + step], i2[tid + step], &a, &ia, &b, &ib, p.largest);
                first[tid] = a; second[tid] = b; i1[tid] = ia; i2[tid] = ib;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0)
        {
            uint out = (lane / p.inner) * p.k * p.inner + lane % p.inner;
            values[out] = a; indices[out] = (long)ia;
            if (p.k == 2) { values[out + p.inner] = b; indices[out + p.inner] = (long)ib; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
)CLC";
}

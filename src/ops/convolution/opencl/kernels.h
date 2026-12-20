#pragma once

namespace plamatrix::internal::convolution
{
    inline constexpr const char* convolutionOpenClSource = R"CLC(
#pragma OPENCL FP_CONTRACT OFF
typedef struct
{
    uint ih, iw, ic, oc, kh, kw, oh, ow;
    uint sh, sw, dh, dw, ph, pw, groups;
    uint batch, group, start, tile, inner;
    uint has_bias, pointwise, operation;
} Params;

__kernel void conv_op(__global const scalar_t* input,
    __global const scalar_t* weight, __global const scalar_t* bias,
    __global scalar_t* patches, __global scalar_t* product, __global scalar_t* output, Params p)
{
    __local scalar_t a[8][8];
    __local scalar_t b[8][8];
    const ulong opg = p.oc / p.groups;
    const ulong plane = (ulong)p.oh * p.ow;
    const ulong destination_base = ((ulong)p.batch * p.oc + p.group * opg) * plane;
    if (p.operation == 0)
    {
        const ulong index = get_global_id(0);
        if (index >= (ulong)p.tile * p.inner) return;
        const ulong k = index / p.tile, position = p.start + index % p.tile;
        const ulong c = k / ((ulong)p.kh * p.kw);
        const ulong ky = (k / p.kw) % p.kh, kx = k % p.kw;
        const long iy = (long)((position / p.ow) * p.sh + ky * p.dh) - p.ph;
        const long ix = (long)((position % p.ow) * p.sw + kx * p.dw) - p.pw;
        const ulong channel = (ulong)p.batch * p.ic + p.group * (p.ic / p.groups) + c;
        patches[index] = iy >= 0 && iy < p.ih && ix >= 0 && ix < p.iw
            ? input[channel * p.ih * p.iw + iy * p.iw + ix] : 0;
    }
    else if (p.operation == 2)
    {
        const ulong index = get_global_id(0);
        if (index >= (ulong)p.tile * opg) return;
        const ulong column = index / p.tile;
        const ulong destination = destination_base + column * plane + p.start + index % p.tile;
        output[destination] = p.has_bias ? product[index] + bias[p.group * opg + column] : product[index];
    }
    else
    {
        const ulong lane = get_local_id(0), lr = lane % 8, lc = lane / 8;
        const ulong tile_rows = ((ulong)p.tile + 7) / 8;
        const ulong row = (get_group_id(0) % tile_rows) * 8 + lr;
        const ulong column = (get_group_id(0) / tile_rows) * 8 + lc;
        scalar_t sum = 0;
        for (ulong base = 0; base < p.inner; base += 8)
        {
            const ulong ak = base + lc, bk = base + lr;
            a[lc][lr] = row < p.tile && ak < p.inner
                ? (p.pointwise ? input[((ulong)p.batch * p.ic + p.group * (p.ic / p.groups) + ak) * plane + row]
                               : patches[ak * p.tile + row]) : 0;
            b[lc][lr] = column < opg && bk < p.inner
                ? weight[(p.group * opg + column) * p.inner + bk] : 0;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint k = 0; k < 8; ++k) sum += a[k][lr] * b[lc][k];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (row < p.tile && column < opg)
        {
            if (p.pointwise)
                output[destination_base + column * plane + row] = p.has_bias
                    ? sum + bias[p.group * opg + column] : sum;
            else product[column * p.tile + row] = sum;
        }
    }
}
)CLC";
}

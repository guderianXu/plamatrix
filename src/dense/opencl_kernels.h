#pragma once

namespace plamatrix::internal::detail
{
    inline constexpr const char* openclDenseKernels = R"CLC(
#ifdef USE_DOUBLE
#if defined(cl_khr_fp64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#elif defined(cl_amd_fp64)
#pragma OPENCL EXTENSION cl_amd_fp64 : enable
#endif
typedef double scalar_t;
#else
typedef float scalar_t;
#endif

__kernel void binary_op(__global const scalar_t* left,
                        __global const scalar_t* right,
                        __global scalar_t* output,
                        ulong count,
                        uint operation)
{
    const ulong index = get_global_id(0);
    if (index >= count) return;
    if (operation == 0) output[index] = left[index] + right[index];
    else if (operation == 1) output[index] = left[index] - right[index];
    else output[index] = left[index] * right[index];
}

__kernel void scale_op(__global const scalar_t* input,
                       __global scalar_t* output,
                       scalar_t factor,
                       ulong count)
{
    const ulong index = get_global_id(0);
    if (index < count) output[index] = input[index] * factor;
}

__kernel void transpose_op(__global const scalar_t* input,
                           __global scalar_t* output,
                           ulong rows,
                           ulong columns)
{
    const ulong index = get_global_id(0);
    if (index >= rows * columns) return;
    const ulong row = index % rows;
    const ulong column = index / rows;
    output[column + row * columns] = input[index];
}

__kernel void gemm_naive_op(__global const scalar_t* left,
                            __global const scalar_t* right,
                            __global scalar_t* output,
                            ulong rows,
                            ulong columns,
                            ulong inner)
{
    const ulong index = get_global_id(0);
    if (index >= rows * columns) return;
    const ulong row = index % rows;
    const ulong column = index / rows;
    scalar_t sum = (scalar_t)0;
    for (ulong k = 0; k < inner; ++k)
        sum += left[row + k * rows] * right[k + column * inner];
    output[index] = sum;
}

#define GEMM_TILE_SIZE 16
__kernel void gemm_tiled_op(__global const scalar_t* left,
                            __global const scalar_t* right,
                            __global scalar_t* output,
                            ulong rows,
                            ulong columns,
                            ulong inner)
{
    const ulong local_index = get_local_id(0);
    const ulong local_row = local_index & (GEMM_TILE_SIZE - 1);
    const ulong local_column = local_index >> 4;
    const ulong tile_rows = (rows + GEMM_TILE_SIZE - 1) / GEMM_TILE_SIZE;
    const ulong tile_row = get_group_id(0) % tile_rows;
    const ulong tile_column = get_group_id(0) / tile_rows;
    const ulong row = tile_row * GEMM_TILE_SIZE + local_row;
    const ulong column = tile_column * GEMM_TILE_SIZE + local_column;
    __local scalar_t left_tile[GEMM_TILE_SIZE][GEMM_TILE_SIZE];
    __local scalar_t right_tile[GEMM_TILE_SIZE][GEMM_TILE_SIZE];
    scalar_t sum = (scalar_t)0;
    const ulong tile_count = (inner + GEMM_TILE_SIZE - 1) / GEMM_TILE_SIZE;
    for (ulong tile = 0; tile < tile_count; ++tile)
    {
        const ulong left_k = tile * GEMM_TILE_SIZE + local_column;
        const ulong right_k = tile * GEMM_TILE_SIZE + local_row;
        left_tile[local_column][local_row] = row < rows && left_k < inner ? left[row + left_k * rows] : (scalar_t)0;
        right_tile[local_column][local_row] =
            right_k < inner && column < columns ? right[right_k + column * inner] : (scalar_t)0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (ulong k = 0; k < GEMM_TILE_SIZE; ++k)
            sum += left_tile[k][local_row] * right_tile[local_column][k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < rows && column < columns)
        output[row + column * rows] = sum;
}

#define REDUCTION_SIZE 64
__kernel void reduce_op(__global const scalar_t* left,
                        __global const scalar_t* right,
                        __global scalar_t* output,
                        ulong count,
                        uint operation)
{
    __local scalar_t values[REDUCTION_SIZE];
    const ulong index = get_global_id(0);
    const uint lane = get_local_id(0);
    scalar_t value = (scalar_t)0;
    if (index < count)
        value = operation == 0 ? left[index] : left[index] * right[index];
    values[lane] = value;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = REDUCTION_SIZE / 2; stride > 0; stride >>= 1)
    {
        if (lane < stride) values[lane] += values[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) output[get_group_id(0)] = values[0];
}

__kernel void qr_op(__global const scalar_t* input,
                    __global scalar_t* qr,
                    __global scalar_t* tau,
                    __global scalar_t* q,
                    __global scalar_t* r,
                    __global scalar_t* status,
                    ulong rows,
                    ulong columns,
                    ulong step,
                    uint operation,
                    scalar_t epsilon)
{
    __local scalar_t scratch[REDUCTION_SIZE];
    __local scalar_t shared_tau;
    __local scalar_t shared_denominator;
    const uint lane = get_local_id(0);
    if (operation == 0)
    {
        const ulong index = get_global_id(0);
        const ulong qr_count = rows * columns;
        const ulong q_count = rows * rows;
        if (index < qr_count)
        {
            qr[index] = input[index];
            r[index] = (scalar_t)0;
        }
        if (index < q_count) q[index] = index % rows == index / rows ? (scalar_t)1 : (scalar_t)0;
        if (index < min(rows, columns)) tau[index] = (scalar_t)0;
        if (index == 0) status[0] = (scalar_t)0;
        return;
    }
    if (operation == 1)
    {
        scalar_t local_norm = (scalar_t)0;
        for (ulong row = step + lane; row < rows; row += REDUCTION_SIZE)
        {
            const scalar_t value = qr[row + step * rows];
            local_norm += value * value;
        }
        scratch[lane] = local_norm;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = REDUCTION_SIZE / 2; stride > 0; stride >>= 1)
        {
            if (lane < stride) scratch[lane] += scratch[lane + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const scalar_t norm = sqrt(max(scratch[0], (scalar_t)0));
        if (lane == 0)
        {
            const scalar_t leading = qr[step + step * rows];
            const scalar_t alpha = leading >= (scalar_t)0 ? -norm : norm;
            const scalar_t denominator = leading - alpha;
            const scalar_t tolerance = epsilon * (scalar_t)max(rows, columns) * max((scalar_t)1, norm);
            shared_denominator = denominator;
            shared_tau = norm > tolerance && fabs(denominator) > tolerance
                             ? (scalar_t)2 /
                                   ((scalar_t)1 + max((scalar_t)0,
                                                      (norm * norm - leading * leading) /
                                                          (denominator * denominator)))
                             : (scalar_t)0;
            tau[step] = shared_tau;
            if (shared_tau != (scalar_t)0)
            {
                qr[step + step * rows] = alpha;
                status[0] += (scalar_t)1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (shared_tau != (scalar_t)0)
            for (ulong row = step + 1 + lane; row < rows; row += REDUCTION_SIZE)
                qr[row + step * rows] /= shared_denominator;
        return;
    }
    if (operation == 2)
    {
        const ulong column = step + 1 + get_group_id(0);
        if (column >= columns || tau[step] == (scalar_t)0) return;
        scalar_t local_projection = (scalar_t)0;
        for (ulong row = step + lane; row < rows; row += REDUCTION_SIZE)
        {
            const scalar_t vector_value = row == step ? (scalar_t)1 : qr[row + step * rows];
            local_projection += vector_value * qr[row + column * rows];
        }
        scratch[lane] = local_projection;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = REDUCTION_SIZE / 2; stride > 0; stride >>= 1)
        {
            if (lane < stride) scratch[lane] += scratch[lane + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const scalar_t projection = scratch[0] * tau[step];
        for (ulong row = step + lane; row < rows; row += REDUCTION_SIZE)
        {
            const scalar_t vector_value = row == step ? (scalar_t)1 : qr[row + step * rows];
            qr[row + column * rows] -= vector_value * projection;
        }
        return;
    }
    if (operation == 3)
    {
        const ulong index = get_global_id(0);
        const ulong qr_count = rows * columns;
        const ulong q_count = rows * rows;
        if (index < qr_count)
        {
            const ulong row = index % rows;
            const ulong column = index / rows;
            r[index] = row <= column ? qr[index] : (scalar_t)0;
        }
        if (index < q_count) q[index] = index % rows == index / rows ? (scalar_t)1 : (scalar_t)0;
        return;
    }
    const ulong q_column = get_group_id(0);
    scalar_t local_projection = (scalar_t)0;
    for (ulong row = step + lane; row < rows; row += REDUCTION_SIZE)
    {
        const scalar_t vector_value = row == step ? (scalar_t)1 : qr[row + step * rows];
        local_projection += vector_value * q[row + q_column * rows];
    }
    scratch[lane] = local_projection;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = REDUCTION_SIZE / 2; stride > 0; stride >>= 1)
    {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const scalar_t projection = scratch[0] * tau[step];
    for (ulong row = step + lane; row < rows; row += REDUCTION_SIZE)
    {
        const scalar_t vector_value = row == step ? (scalar_t)1 : qr[row + step * rows];
        q[row + q_column * rows] -= vector_value * projection;
    }
}

__kernel void svd_jacobi_op(__global scalar_t* work,
                            __global scalar_t* v,
                            __global const scalar_t* pairs,
                            ulong rows,
                            ulong columns,
                            ulong pair_offset,
                            ulong pair_count,
                            scalar_t tolerance)
{
    __local scalar_t first_sum[REDUCTION_SIZE];
    __local scalar_t second_sum[REDUCTION_SIZE];
    __local scalar_t cross_sum[REDUCTION_SIZE];
    __local scalar_t shared_cosine;
    __local scalar_t shared_sine;
    const ulong local_pair = get_group_id(0);
    if (local_pair >= pair_count) return;
    const ulong pair_index = pair_offset + local_pair;
    const ulong p = (ulong)pairs[2 * pair_index];
    const ulong q_index = (ulong)pairs[2 * pair_index + 1];
    const uint lane = get_local_id(0);
    scalar_t app = (scalar_t)0;
    scalar_t aqq = (scalar_t)0;
    scalar_t apq = (scalar_t)0;
    for (ulong row = lane; row < rows; row += REDUCTION_SIZE)
    {
        const scalar_t first = work[row + p * rows];
        const scalar_t second = work[row + q_index * rows];
        app += first * first;
        aqq += second * second;
        apq += first * second;
    }
    first_sum[lane] = app;
    second_sum[lane] = aqq;
    cross_sum[lane] = apq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = REDUCTION_SIZE / 2; stride > 0; stride >>= 1)
    {
        if (lane < stride)
        {
            first_sum[lane] += first_sum[lane + stride];
            second_sum[lane] += second_sum[lane + stride];
            cross_sum[lane] += cross_sum[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0)
    {
        app = first_sum[0];
        aqq = second_sum[0];
        apq = cross_sum[0];
        const scalar_t scale = sqrt(max(app * aqq, (scalar_t)0));
        if (scale <= (scalar_t)0 || fabs(apq) <= tolerance * scale)
        {
            shared_cosine = (scalar_t)1;
            shared_sine = (scalar_t)0;
        }
        else
        {
            const scalar_t zeta = (aqq - app) / ((scalar_t)2 * apq);
            const scalar_t tangent = (zeta >= (scalar_t)0 ? (scalar_t)1 : (scalar_t)-1) /
                                     (fabs(zeta) + sqrt((scalar_t)1 + zeta * zeta));
            shared_cosine = (scalar_t)1 / sqrt((scalar_t)1 + tangent * tangent);
            shared_sine = shared_cosine * tangent;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const scalar_t cosine = shared_cosine;
    const scalar_t sine = shared_sine;
    if (sine == (scalar_t)0) return;
    for (ulong row = lane; row < rows; row += REDUCTION_SIZE)
    {
        const scalar_t first = work[row + p * rows];
        const scalar_t second = work[row + q_index * rows];
        work[row + p * rows] = cosine * first - sine * second;
        work[row + q_index * rows] = sine * first + cosine * second;
    }
    for (ulong row = lane; row < columns; row += REDUCTION_SIZE)
    {
        const scalar_t first = v[row + p * columns];
        const scalar_t second = v[row + q_index * columns];
        v[row + p * columns] = cosine * first - sine * second;
        v[row + q_index * columns] = sine * first + cosine * second;
    }
}

__kernel void eigen_jacobi_op(__global scalar_t* matrix,
                              __global scalar_t* vectors,
                              __global const scalar_t* pairs,
                              __global scalar_t* rotations,
                              ulong size,
                              ulong pair_offset,
                              ulong pair_count,
                              uint operation,
                              scalar_t tolerance)
{
    const ulong local_pair = get_group_id(0);
    if (local_pair >= pair_count) return;
    const ulong pair_index = pair_offset + local_pair;
    const ulong p = (ulong)pairs[2 * pair_index];
    const ulong q_index = (ulong)pairs[2 * pair_index + 1];
    const uint lane = get_local_id(0);
    if (operation == 0)
    {
        if (lane == 0)
        {
            const scalar_t app = matrix[p + p * size];
            const scalar_t aqq = matrix[q_index + q_index * size];
            const scalar_t apq = ((scalar_t)0.5) * (matrix[p + q_index * size] + matrix[q_index + p * size]);
            const scalar_t scale = max((scalar_t)1, max(fabs(app), fabs(aqq)));
            scalar_t cosine = (scalar_t)1;
            scalar_t sine = (scalar_t)0;
            if (fabs(apq) > tolerance * scale)
            {
                const scalar_t angle = ((scalar_t)0.5) * atan2((scalar_t)2 * apq, aqq - app);
                cosine = cos(angle);
                sine = sin(angle);
            }
            rotations[2 * local_pair] = cosine;
            rotations[2 * local_pair + 1] = sine;
        }
        return;
    }
    const scalar_t cosine = rotations[2 * local_pair];
    const scalar_t sine = rotations[2 * local_pair + 1];
    if (sine == (scalar_t)0) return;
    if (operation == 1)
    {
        for (ulong row = lane; row < size; row += REDUCTION_SIZE)
        {
            scalar_t first = matrix[row + p * size];
            scalar_t second = matrix[row + q_index * size];
            matrix[row + p * size] = cosine * first - sine * second;
            matrix[row + q_index * size] = sine * first + cosine * second;
            first = vectors[row + p * size];
            second = vectors[row + q_index * size];
            vectors[row + p * size] = cosine * first - sine * second;
            vectors[row + q_index * size] = sine * first + cosine * second;
        }
        return;
    }
    for (ulong column = lane; column < size; column += REDUCTION_SIZE)
    {
        const scalar_t first = matrix[p + column * size];
        const scalar_t second = matrix[q_index + column * size];
        matrix[p + column * size] = cosine * first - sine * second;
        matrix[q_index + column * size] = sine * first + cosine * second;
    }
}

)CLC";
} // namespace plamatrix::internal::detail

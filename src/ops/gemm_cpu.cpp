#include <algorithm>
#include <array>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <omp.h>

#include "plamatrix/internal/core/parallel.h"
#include "plamatrix/internal/core/checked_math.h"
#include "plamatrix/internal/ops/gemm.h"

#include "gemm_batch.h"
#include "gemm_microkernel.h"

namespace plamatrix::internal
{

namespace
{

inline int chooseGemmThreadCount(Index work, Index tile_count)
{
    constexpr Index work_per_thread = Index(2) * 1024 * 1024;
    const int available = std::max(1, omp_get_max_threads());
    const Index useful_count = work / work_per_thread + (work % work_per_thread != 0 ? 1 : 0);
    const int useful = std::max(1, static_cast<int>(std::min<Index>(useful_count, 16)));
    return std::min({available, useful, std::max(1, static_cast<int>(std::min<Index>(tile_count, 16))), 16});
}

template <typename Scalar>
void packedScalarMicrokernel(const Scalar* left,
                             const Scalar* packed_right,
                             Scalar* output,
                             Index rows,
                             Index inner_size,
                             Index columns,
                             Index row_begin,
                             Index row_end,
                             Index column_begin,
                             Index column_end)
{
    for (Index row = row_begin; row < row_end; ++row)
    {
        std::array<Scalar, 4> accumulators{};
        for (Index inner = 0; inner < inner_size; ++inner)
        {
            const Scalar left_value = left[inner * rows + row];
            const Scalar* right = packed_right +
                (column_begin / 4 * inner_size + inner) * 4;
            #pragma omp simd
            for (Index column = column_begin; column < column_end; ++column)
            {
                accumulators[static_cast<std::size_t>(column - column_begin)] +=
                    left_value * right[column - column_begin];
            }
        }
        for (Index column = column_begin; column < column_end; ++column)
        {
            output[column * rows + row] =
                accumulators[static_cast<std::size_t>(column - column_begin)];
        }
    }
}

constexpr Index COLUMN_MICRO_SIZE = 4;

Index packedSize(Index n, Index k)
{
    const Index blocks = (n - 1) / COLUMN_MICRO_SIZE + 1;
    const auto panels = detail::checkedIndexMul(blocks, k, "GEMM packed panels");
    return detail::checkedIndexMul(panels, COLUMN_MICRO_SIZE, "GEMM packed size");
}

template <typename Scalar>
void packRight(const Scalar* input, Scalar* packed, Index n, Index k, int threads)
{
    const Index blocks = (n - 1) / COLUMN_MICRO_SIZE + 1;
    const auto pack = [&](Index block)
    {
        const Index start = block * COLUMN_MICRO_SIZE;
        const Index width = std::min(COLUMN_MICRO_SIZE, n - start);
        for (Index inner = 0; inner < k; ++inner)
        {
            auto* destination = packed + (block * k + inner) * COLUMN_MICRO_SIZE;
            for (Index j = 0; j < width; ++j) destination[j] = input[(start + j) * k + inner];
        }
    };
    if (threads > 1 && detail::shouldUseOpenMp(k * n))
    {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (Index block = 0; block < blocks; ++block) pack(block);
    }
    else
        for (Index block = 0; block < blocks; ++block) pack(block);
}

template <typename Scalar>
void multiplyPacked(const Scalar* A_data, const Scalar* packed_right, Scalar* C_data,
                    Index m, Index n, Index k, int thread_count)
{
    constexpr Index column_micro_size = COLUMN_MICRO_SIZE;
    const Index row_block_size = std::is_same_v<Scalar, float> ? 128 : 96;
    const Index row_block_count = (m - 1) / row_block_size + 1;
    const Index column_block_count = (n - 1) / column_micro_size + 1;
    const Index tile_count = row_block_count * column_block_count;
#ifdef PLAMATRIX_HAVE_AVX2_KERNEL
    static const bool use_avx2 = detail::cpuSupportsAvx2Fma();
#else
    constexpr bool use_avx2 = false;
#endif

    const auto multiply_tile = [&](Index tile)
    {
        const Index column_block = tile / row_block_count;
        const Index row_block = tile % row_block_count;
        const Index row_begin = row_block * row_block_size;
        const Index column_begin = column_block * column_micro_size;
        const Index row_end = std::min(row_begin + row_block_size, m);
        const Index column_end = std::min(column_begin + column_micro_size, n);
#ifdef PLAMATRIX_HAVE_AVX2_KERNEL
        if (use_avx2)
        {
            detail::packedGemmMicrokernelAvx2(
                A_data,
                packed_right,
                C_data,
                m,
                k,
                n,
                row_begin,
                row_end,
                column_begin,
                column_end);
            return;
        }
#endif
        packedScalarMicrokernel(
            A_data,
            packed_right,
            C_data,
            m,
            k,
            n,
            row_begin,
            row_end,
            column_begin,
            column_end);
    };

    if (thread_count > 1)
    {
        #pragma omp parallel for schedule(static) num_threads(thread_count)
        for (Index tile = 0; tile < tile_count; ++tile)
        {
            multiply_tile(tile);
        }
        return;
    }
    for (Index tile = 0; tile < tile_count; ++tile)
    {
        multiply_tile(tile);
    }
}

template <typename Scalar>
void nativeGemm(const Scalar* left, const Scalar* right, Scalar* out, Index m, Index n, Index k)
{
    if (m == 0 || n == 0) return;
    if (k == 0)
    {
        std::fill_n(out, detail::checkedIndexMul(m, n, "GEMM output"), Scalar(0));
        return;
    }
    const Index work = detail::checkedIndexMul(detail::checkedIndexMul(m, n, "GEMM work"), k, "GEMM work");
    const Index rows = std::is_same_v<Scalar, float> ? 128 : 96;
    const Index tiles = ((m - 1) / rows + 1) * ((n - 1) / COLUMN_MICRO_SIZE + 1);
    const int threads = omp_in_parallel() ? 1 : chooseGemmThreadCount(work, tiles);
    std::vector<Scalar> packed(static_cast<std::size_t>(packedSize(n, k)));
    packRight(right, packed.data(), n, k, threads);
    multiplyPacked(left, packed.data(), out, m, n, k, threads);
}

} // anonymous namespace

namespace detail
{

template <typename Scalar>
void cpuGemmBatch(const Scalar* left, const Scalar* right, Scalar* out, Index m, Index n, Index k,
                  Index count, Index left_step, Index right_step)
{
    if (count == 1) return nativeGemm(left, right, out, m, n, k);
    const Index area = checkedIndexMul(m, n, "GEMM output");
    const Index work = checkedIndexMul(area, k, "GEMM work");
    const Index packed_size = packedSize(n, k);
    const bool shared = right_step == 0;
    // Bound extra packing space and allocate before entering the OpenMP region.
    constexpr Index MAX_EXTRA = 32 * 1024 * 1024 / sizeof(Scalar);
    const Index limit = shared ? 16 : std::min<Index>(16, 1 + MAX_EXTRA / packed_size);
    const bool outer = !omp_in_parallel() && count > 32768 / work;
    const int threads = outer ? static_cast<int>(std::min<Index>({count, omp_get_max_threads(), limit})) : 1;
    const int inner = threads == 1 && !omp_in_parallel() ? chooseGemmThreadCount(work, n) : 1;
    std::vector<Scalar> packed(static_cast<std::size_t>(checkedIndexMul(
        packed_size, shared ? 1 : threads, "GEMM batch workspace")));
    if (shared) packRight(right, packed.data(), n, k, inner);
    const auto multiply = [&](Index batch, int worker)
    {
        auto* panel = packed.data() + (shared ? 0 : worker * packed_size);
        if (!shared) packRight(right + batch * right_step, panel, n, k, inner);
        multiplyPacked(left + batch * left_step, panel, out + batch * area, m, n, k, inner);
    };
    if (threads > 1)
    {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (Index batch = 0; batch < count; ++batch) multiply(batch, omp_get_thread_num());
    }
    else
        for (Index batch = 0; batch < count; ++batch) multiply(batch, 0);
}

template void cpuGemmBatch(const float*, const float*, float*, Index, Index, Index, Index, Index, Index);
template void cpuGemmBatch(const double*, const double*, double*, Index, Index, Index, Index, Index, Index);

void cpuGemm(const float* left, const float* right, float* output, Index rows, Index columns, Index inner)
{
    nativeGemm(left, right, output, rows, columns, inner);
}

void cpuGemm(const double* left, const double* right, double* output, Index rows, Index columns, Index inner)
{
    nativeGemm(left, right, output, rows, columns, inner);
}

} // namespace detail

template <typename Scalar>
DenseStorage<Scalar, Device::CPU> gemm(const DenseStorage<Scalar, Device::CPU>& A,
                                       const DenseStorage<Scalar, Device::CPU>& B)
{
    Index m = A.rows();
    Index k = A.cols();
    Index n = B.cols();

    if (k != B.rows())
    {
        std::ostringstream oss;
        oss << "GEMM dimension mismatch: A is " << m << "x" << k
            << ", B is " << B.rows() << "x" << n;
        throw std::runtime_error(oss.str());
    }

    auto C = DenseStorage<Scalar, Device::CPU>::uninitialized(m, n);
    if (m == 0 || n == 0)
    {
        return C;
    }

    if (k == 0)
    {
        C.fill(Scalar(0));
        return C;
    }

    const Scalar* A_data = A.data();
    const Scalar* B_data = B.data();
    Scalar* C_data = C.data();

    nativeGemm(A_data, B_data, C_data, m, n, k);

    return C;
}

// Explicit template instantiations
#ifdef PLAMATRIX_USE_FLOAT
template DenseStorage<float, Device::CPU> gemm(const DenseStorage<float, Device::CPU>&,
                                                const DenseStorage<float, Device::CPU>&);
#endif

#ifdef PLAMATRIX_USE_DOUBLE
template DenseStorage<double, Device::CPU> gemm(const DenseStorage<double, Device::CPU>&,
                                                 const DenseStorage<double, Device::CPU>&);
#endif

} // namespace plamatrix::internal

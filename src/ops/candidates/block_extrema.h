#pragma once

#include "plamatrix/tensor/tensor.h"

#ifdef __CUDACC__
#define PM_TILE_HD __host__ __device__
#else
#define PM_TILE_HD
#endif

namespace plamatrix::internal::candidates
{
    struct TileGrid
    {
        Index depth, height, width, border, rows, cols, count;
    };

    // One winner per sign and tile. Equal values within the tile retain the
    // first C-order position. Outside the tile, even a tie rejects the winner.
    template <class T>
    PM_TILE_HD bool isolated(const T* data, TileGrid grid, Index z, Index y, Index x,
                             int winner, T value, bool maximum)
    {
        const Index cz = z + (winner >> 2), cy = y + ((winner >> 1) & 1), cx = x + (winner & 1);
        if (cz >= grid.depth - 1 || cy >= grid.height - grid.border || cx >= grid.width - grid.border)
            return false;
        if (maximum ? !(value >= 0) : !(value <= 0)) return false;
        for (Index k = cz - 1; k <= cz + 1; ++k)
            for (Index j = cy - 1; j <= cy + 1; ++j)
                for (Index i = cx - 1; i <= cx + 1; ++i)
                {
                    if (k >= z && k <= z + 1 && j >= y && j <= y + 1 && i >= x && i <= x + 1) continue;
                    const T other = data[(k * grid.height + j) * grid.width + i];
                    if (maximum ? !(value > other) : !(value < other)) return false;
                }
        return true;
    }

    template <class T>
    PM_TILE_HD void evaluateTile(const T* data, TileGrid grid, Index tile, Index* coords, bool* flags)
    {
        const Index x = grid.border + 2 * (tile % grid.cols);
        const Index y = grid.border + 2 * ((tile / grid.cols) % grid.rows);
        const Index z = 1 + 2 * (tile / grid.cols / grid.rows);
        const Index base = (z * grid.height + y) * grid.width + x;
        T high = data[base], low = high;
        int hi = 0, lo = 0;
        for (int i = 1; i < 8; ++i)
        {
            const T v = data[base + ((i >> 2) * grid.height + ((i >> 1) & 1)) * grid.width + (i & 1)];
            if (v != v)
            {
                high = low = v;
                break;
            }
            if (v > high) { high = v; hi = i; }
            if (v < low) { low = v; lo = i; }
        }
        for (int sign = 0; sign < 2; ++sign)
        {
            const Index row = 2 * tile + sign;
            const int winner = sign ? lo : hi;
            flags[row] = (!sign || lo != hi) && isolated(data, grid, z, y, x, winner, sign ? low : high, !sign);
            coords[3 * row] = z + (winner >> 2);
            coords[3 * row + 1] = y + ((winner >> 1) & 1);
            coords[3 * row + 2] = x + (winner & 1);
        }
    }

#ifdef PLAMATRIX_WITH_CUDA
    void blockExtremaCuda(const Tensor& input, TileGrid grid, Tensor& coords, Tensor& flags);
#endif
}
#undef PM_TILE_HD

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;

    template <class Run>
    void measure(const char* name, int rows, int cols, int k, Run run)
    {
        using Clock = std::chrono::steady_clock;
        std::vector<double> times;
        for (int pass = 0; pass < 34; ++pass)
        {
            const auto start = Clock::now();
            const auto output = run();
            const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            if (pass >= 3) times.push_back(elapsed);
        }
        std::sort(times.begin(), times.end());
        std::cout << name << ',' << rows << ',' << cols << ',' << k << ',' << times[15] << ',' << times[29] << '\n';
    }
}

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "cpu";
    if (argc > 2 || (mode != "cpu" && mode != "cuda"))
    {
        std::cerr << "Usage: plamatrix_ordering_benchmark [cpu|cuda]\n";
        return 2;
    }
    const auto device = mode == "cuda" ? pm::kCUDA : pm::kCPU;
#ifdef PLAMATRIX_USE_FLOAT
    using T = float;
    constexpr auto type = pm::kFloat32;
#else
    using T = double;
    constexpr auto type = pm::kFloat64;
#endif
    if (!pm::isAvailable(device, type))
    {
        std::cerr << "Requested device or scalar type unavailable\n";
        return 1;
    }
    std::cout << "operation,rows,columns,k,median_us,p95_us\n";
    for (const int rows : {64, 128})
    {
        const int cols = rows * 8;
        std::vector<T> data(rows * cols);
        std::iota(data.begin(), data.end(), T(0));
        std::mt19937 rng(173);
        std::shuffle(data.begin(), data.end(), rng);
        const auto host = pm::TensorOptions().device(pm::kCPU).dtype(type);
        const auto x = pm::from_blob(data.data(), {rows, cols}, host).to(device);
        for (const int k : {2, 3, 10, 64, 512})
            measure("topk", rows, cols, k, [&] { return x.topk(k, 1, false, true); });
        measure("argsort", rows, cols, 0, [&] { return pm::argsort(x); });
        measure("cumsum", rows, cols, 0, [&] { return pm::cumsum(x, -1); });
        measure("cummax", rows, cols, 0, [&] { return pm::cummax(x, -1); });
        measure("median", rows, cols, 0, [&] { return pm::median(x, 1); });
    }
}

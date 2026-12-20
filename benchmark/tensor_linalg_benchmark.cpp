#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include <plamatrix/linalg.h>
#include <plamatrix/tensor.h>
#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/ops/decomposition.h>
#endif

namespace
{
    namespace pm = plamatrix;
    using I = pm::Index;
    using Clock = std::chrono::steady_clock;

    template <typename F> void measure(const std::string& label, F f)
    {
        std::vector<double> samples;
        for (int i = -3; i < 31; ++i)
        {
            const auto start = Clock::now();
            f();
            const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            if (i >= 0) samples.push_back(elapsed);
        }
        std::sort(samples.begin(), samples.end());
        std::cout << label << ',' << samples[15] << ',' << samples[29] << std::endl;
    }

    void multiply(pm::TensorOptions opts, I count, I m, I k, I n, bool broadcast)
    {
        const auto a = pm::full({broadcast ? 1 : count, m, k}, 0.5, opts);
        const auto b = pm::full({count, k, n}, 0.25, opts);
        const auto c = a.matmul(b);
        if (c.sum().item<double>() != count * m * n * k / 8.0) throw std::runtime_error("matmul mismatch");
        measure("gemm_" + std::to_string(count) + "x" + std::to_string(m) + "x" + std::to_string(k) +
                    "x" + std::to_string(n) + (broadcast ? "_shared" : ""), [&] { a.matmul(b); });
    }

    void solve(pm::TensorOptions opts, I count, I n, I rhs, bool broadcast)
    {
        std::vector<float> v(static_cast<std::size_t>(n * n), 0.0f);
        for (I i = 0; i < n; ++i)
        {
            v[i * n + i] = 4;
            if (i) v[i * n + i - 1] = 0.5f;
            if (i + 1 < n) v[i * n + i + 1] = -0.25f;
        }
        const auto a = pm::empty({broadcast ? 1 : count, n, n}, opts);
        auto work = a;
        work.copy_(pm::from_blob(v.data(), {n, n}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32))
                       .to(a.device()));
        const auto b = pm::ones({count, n, rhs}, opts);
        const auto [x, info] = pm::linalg::solve_ex(a, b);
        if (info.sum().item<I>() != 0 || !((a.matmul(x) - b).abs().max().item<float>() < 1e-4f))
            throw std::runtime_error("solve mismatch");
        measure("solve_" + std::to_string(count) + "x" + std::to_string(n) + "x" + std::to_string(rhs) +
                    (broadcast ? "_shared" : ""), [&] { pm::linalg::solve_ex(a, b); });
    }

#ifdef PLAMATRIX_WITH_CUDA
    void decompose()
    {
        namespace impl = pm::internal;
        using Host = impl::DenseStorage<double, impl::Device::CPU>;
        for (auto shape : {std::pair<int,int>{256, 64}, {128, 128}, {64, 256}})
        {
            const auto [m, n] = shape;
            Host a(m, n);
            for (I j = 0; j < n; ++j)
                for (I i = 0; i < m; ++i)
                    a(i, j) = (i == j ? 5.0 : 0.0) + double((i + j * 3) % 17) / 1024;
            const auto gpu = a.toGpu();
            measure("qr_" + std::to_string(m) + "x" + std::to_string(n), [&] { impl::qr(gpu); });
        }
        for (I n : {127, 256})
        {
            Host a(n, n);
            for (I i = 0; i < n; ++i)
                for (I j = 0; j < n; ++j)
                    a(i, j) = i == j ? 3 : (i + 1 == j || j + 1 == i ? -1 : 0);
            const auto gpu = a.toGpu();
            measure("eigh_" + std::to_string(n), [&] { impl::eigh(gpu); });
        }
    }
#endif
}

int main(int argc, char** argv)
{
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "cpu" && mode != "cuda" && mode != "decomp") return 2;
    const auto device = mode == "cpu" ? pm::kCPU : pm::kCUDA;
    if (!pm::isAvailable(device, pm::kFloat32)) return 3;
    const auto opts = pm::TensorOptions().device(device).dtype(pm::kFloat32);
    std::cout << "case,median_us,p95_us\n";
    if (mode == "cpu")
    {
        multiply(opts, 8192, 3, 3, 3, false);
        multiply(opts, 2048, 9, 9, 9, false);
        multiply(opts, 512, 16, 32, 9, true);
        multiply(opts, 128, 32, 64, 32, false);
        multiply(opts, 128, 32, 64, 32, true);
        multiply(opts, 16, 16, 128, 256, true);
        multiply(opts, 1, 256, 256, 256, false);
    }
    if (mode != "decomp")
    {
        solve(opts, 4096, 3, 1, false);
        solve(opts, 512, 9, 3, false);
        solve(opts, 128, 16, 2, false);
        solve(opts, 64, 32, 4, false);
        solve(opts, 64, 32, 4, true);
        solve(opts, 8, 64, 4, false);
        for (I n : {16, 32, 64, 96, 128, 256}) solve(opts, 1, n, 2, false);
    }
#ifdef PLAMATRIX_WITH_CUDA
    if (mode == "decomp") decompose();
#endif
}

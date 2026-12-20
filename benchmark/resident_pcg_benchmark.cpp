#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

#include "plamatrix/internal/sparse/iterative_solver.h"

int main()
{
    using namespace plamatrix::internal;
    using plamatrix::SparseMatrix;
    using plamatrix::VectorXd;
    auto context = ExecutionContext::create({Backend::Cuda, 0});
    constexpr int n = 4096;
    SparseMatrix<double> a(n, n);
    VectorXd b(n);
    for (int i = 0; i < n; ++i)
    {
        a.insert(i, i) = 2.05;
        if (i) a.insert(i, i - 1) = -1;
        if (i + 1 < n) a.insert(i, i + 1) = -1;
        b(i) = 1.0 + (i % 17) / 17.0;
    }
    const auto matrix = ResidentCsrMatrix<double>::copyFrom(a, context);
    const auto rhs = ResidentVector<double>::copyFrom(b, context);
    SolveOptions opts;
    opts.relativeTolerance = 1e-10;
    opts.requireConvergence = true;
    std::vector<double> times;
    for (int run = -2; run < 15; ++run)
    {
        auto x = ResidentVector<double>::copyFrom(VectorXd::Zero(n), context);
        const auto start = std::chrono::steady_clock::now();
        const auto report = pcg(matrix, rhs, x, opts, context);
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        const auto v = x.toHostVector();
        double norm = 0;
        for (int i = 0; i < n; ++i)
        {
            double r = 2.05 * v(i) - b(i);
            if (i) r -= v(i - 1);
            if (i + 1 < n) r -= v(i + 1);
            norm += r * r;
        }
        if (!(std::sqrt(norm) <= report.initialResidual * 1.01e-10)) return 1;
        if (run == 0)
            std::cout << "iterations=" << report.iterations << " residual=" << std::sqrt(norm)
                      << " reported=" << report.finalResidual << " submissions="
                      << report.diagnostics.commandSubmissions << '\n';
        if (run >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    std::cout << "median_ms=" << times[7] << " p95_ms=" << times.back() << '\n';
}

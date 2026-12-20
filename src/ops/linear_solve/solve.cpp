#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/linalg/solve.h"

namespace plamatrix::v1::linalg
{
    std::tuple<Tensor, Tensor> solve_ex(const Tensor& A, const Tensor& B, bool left, bool check_errors)
    {
        namespace impl = internal::tensorops;
        impl::sameDevice(A, B);
        if (!impl::floating(A.dtype()) || A.dtype() != B.dtype() || A.dim() < 2 || A.size(-1) != A.size(-2))
            throw std::invalid_argument("solve_ex requires square floating A and matching B dtype");
        if (!left)
        {
            if (B.dim() < 2) throw std::invalid_argument("Right solve requires a matrix RHS");
            auto [result, info] = solve_ex(A.transpose(-2, -1), B.transpose(-2, -1), true, check_errors);
            return {result.transpose(-2, -1).contiguous(), std::move(info)};
        }
        const auto n = A.size(-1);
        if (n > INT32_MAX) throw std::overflow_error("solve_ex pivot index exceeds Int32 info range");
        const bool vector = B.dim() == 1;
        auto rhs = vector ? B.view({B.numel(), 1}) : B;
        if (rhs.dim() < 2 || rhs.size(-2) != n) throw std::invalid_argument("solve_ex RHS dimension mismatch");
        auto ab = A.sizes(), bb = rhs.sizes(); ab.resize(A.dim() - 2); bb.resize(rhs.dim() - 2);
        auto batch = impl::broadcastShape(ab, bb), ashape = batch, bshape = batch;
        ashape.insert(ashape.end(), {n, n}); bshape.insert(bshape.end(), {n, rhs.size(-1)});
        auto work = impl::materialize(impl::expanded(A, ashape));
        auto result = impl::materialize(impl::expanded(rhs, bshape));
        auto info = empty(batch, A.options().dtype(kInt32));
        auto t = impl::task(work, work, work, result);
        t.parameters.kind = impl::Kind::Solve; t.parameters.args[0] = n; t.parameters.args[1] = rhs.size(-1);
        t.parameters.count = info.numel(); t.aux = info;
        impl::run(t);
        if (check_errors && info.ne(0).nonzero().size(0) != 0)
            throw std::runtime_error("solve_ex encountered a singular system; inspect info with check_errors=false");
        if (vector) { bshape.pop_back(); result = result.view(bshape); }
        return {std::move(result), std::move(info)};
    }
}

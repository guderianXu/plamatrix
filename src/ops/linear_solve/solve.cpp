#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/linalg/solve.h"

#ifdef PLAMATRIX_WITH_CUDA
namespace plamatrix::internal::tensorops
{
    void solveCuda(Tensor& a, Tensor& b, Tensor& info, Index rhs);
}
#endif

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
        const auto columns = rhs.size(-1);
        const auto count = internal::tensor::checkedProduct(batch);
        const bool shared = n >= 9 && count > 1 && A.numel() == n * n &&
                            columns <= INT32_MAX / count;
        const auto info_options = A.options().dtype(kInt32);
        Tensor result, info;
#ifdef PLAMATRIX_WITH_CUDA
        if (A.is_cuda() && count && n >= 9 && columns <= INT32_MAX)
        {
            // Stack the RHS columns of broadcast systems behind a single LU.
            // Work tensors are column-major copies. Never overwrite caller storage.
            auto work = impl::materialize((shared ? A : impl::expanded(A, ashape)).transpose(-2, -1));
            auto packed = impl::materialize(impl::expanded(rhs, bshape).transpose(-2, -1));
            info = empty(shared ? std::vector<Index>{} : batch, info_options);
            impl::solveCuda(work, packed, info, shared ? count * columns : columns);
            if (shared) info = impl::materialize(impl::expanded(info, batch));
            result = packed.transpose(-2, -1).contiguous();
        }
        else
#endif
        {
            const bool merge = shared && A.is_cpu();
            auto work = impl::materialize(merge ? A : impl::expanded(A, ashape));
            const auto values = impl::expanded(rhs, bshape);
            if (merge)
            {
                auto order = std::vector<Index>{values.dim() - 2};
                for (Index d = 0; d < values.dim() - 2; ++d) order.push_back(d);
                order.push_back(values.dim() - 1);
                result = impl::materialize(values.permute(order));
            }
            else result = impl::materialize(values);
            info = empty(merge ? std::vector<Index>{} : batch, info_options);
            auto t = impl::task(work, work, work, result);
            t.parameters.kind = impl::Kind::Solve;
            t.parameters.args[0] = n;
            t.parameters.args[1] = merge ? count * columns : columns;
            t.parameters.count = info.numel();
            t.aux = info;
            impl::run(t);
            if (merge)
            {
                std::vector<Index> inverse;
                for (Index d = 1; d < result.dim() - 1; ++d) inverse.push_back(d);
                inverse.insert(inverse.end(), {0, result.dim() - 1});
                result = result.permute(inverse).contiguous();
                info = impl::materialize(impl::expanded(info, batch));
            }
        }
        if (check_errors && info.ne(0).nonzero().size(0) != 0)
            throw std::runtime_error("solve_ex encountered a singular system; inspect info with check_errors=false");
        if (vector) { bshape.pop_back(); result = result.view(bshape); }
        return {std::move(result), std::move(info)};
    }
}

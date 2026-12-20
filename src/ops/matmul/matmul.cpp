#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/tensor/ops/matmul.h"

namespace plamatrix::v1
{
    Tensor matmul(const Tensor& input, const Tensor& other)
    {
        namespace impl = internal::tensorops;
        impl::sameDevice(input, other);
        if (input.dim() == 0 || other.dim() == 0 || input.dtype() != other.dtype() || input.dtype() == kBool)
            throw std::invalid_argument("matmul requires rank >=1, matching dtype, and non-Bool inputs");
        const bool av = input.dim() == 1, bv = other.dim() == 1;
        auto a = av ? input.view({1, input.numel()}) : input;
        auto b = bv ? other.view({other.numel(), 1}) : other;
        if (a.size(-1) != b.size(-2)) throw std::invalid_argument("matmul contracting dimensions mismatch");
        auto ab = a.sizes(), bb = b.sizes(); ab.resize(a.dim() - 2); bb.resize(b.dim() - 2);
        auto batch = impl::broadcastShape(ab, bb);
        auto ashape = batch, bshape = batch, shape = batch;
        ashape.insert(ashape.end(), {a.size(-2), a.size(-1)});
        bshape.insert(bshape.end(), {b.size(-2), b.size(-1)});
        shape.insert(shape.end(), {a.size(-2), b.size(-1)});
        a = impl::expanded(a, ashape); b = impl::expanded(b, bshape);
        auto result = empty(shape, input.options());
        auto t = impl::task(a, b, a, result);
        t.parameters.kind = impl::Kind::Matmul;
        t.parameters.args[0] = a.size(-1); t.parameters.args[1] = a.stride(-1); t.parameters.args[2] = b.stride(-2);
        t.metadata[1 + 2 * result.dim() - 1] = 0; // A does not vary with output column.
        t.metadata[1 + 3 * result.dim() - 2] = 0; // B does not vary with output row.
        impl::run(t);
        if (av) shape.erase(shape.end() - 2);
        if (bv) shape.pop_back();
        return result.view(shape);
    }
    Tensor Tensor::matmul(const Tensor& other) const { return plamatrix::matmul(*this, other); }
}

#include "../elementwise/algorithm.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        template <typename T> struct Partial
        {
            T value = 0;
            Index index = -1;
        };

        template <typename T> Partial<T> extreme(Partial<T> a, Partial<T> b, int op)
        {
            if (a.index < 0) return b;
            if (b.index < 0) return a;
            if ((a.value != a.value) != (b.value != b.value)) return b.value != b.value ? b : a;
            if (op == 1 ? b.value > a.value : b.value < a.value) return b;
            if (!(a.value < b.value) && !(b.value < a.value) && b.index < a.index) return b;
            return a;
        }

        template <typename T> void execute(Task& t)
        {
            constexpr Index CHUNK_SIZE = 4096;
            const auto count = t.parameters.count, length = t.parameters.args[0];
            const auto chunks = length == 0 ? Index(1) : (length - 1) / CHUNK_SIZE + 1;
            const auto total = tensor::checkedMultiply(count, chunks);
            const auto* input = t.a.data_ptr<T>();
            auto* output = t.out.data_ptr<T>();
            const auto op = t.parameters.op;
            if (op == 3)
            {
                const auto* initial = t.b.data_ptr<T>();
#pragma omp parallel for if(count > 256)
                for (Index row = 0; row < count; ++row)
                {
                    // Volatile round-trips prevent reassociation and wider register accumulation.
                    volatile T value = initial[row * t.parameters.args[1]];
                    for (Index j = 0; j < length; ++j) value = value + input[row * length + j];
                    output[row] = value;
                }
                return;
            }
            std::vector<Partial<T>> partials(static_cast<std::size_t>(total));
#pragma omp parallel for if(count * length > 16384)
            for (Index i = 0; i < total; ++i)
            {
                const auto row = i / chunks, begin = (i % chunks) * CHUNK_SIZE;
                const auto end = begin + std::min(length - begin, CHUNK_SIZE);
                Partial<T> value;
                if (op == 0)
                {
                    T sum = 0;
                    for (Index j = begin; j < end; ++j) sum = addValue(sum, input[row * length + j]);
                    value.value = sum;
                }
                else
                    for (Index j = begin; j < end; ++j)
                        value = extreme(value, Partial<T>{input[row * length + j], j}, op);
                partials[static_cast<std::size_t>(i)] = value;
            }
#pragma omp parallel for if(count > 4096)
            for (Index row = 0; row < count; ++row)
            {
                auto value = partials[static_cast<std::size_t>(row * chunks)];
                for (Index j = 1; j < chunks; ++j)
                {
                    const auto next = partials[static_cast<std::size_t>(row * chunks + j)];
                    if (op == 0) value.value = addValue(value.value, next.value);
                    else value = extreme(value, next, op);
                }
                output[row] = value.value;
                if (op != 0) t.aux.data_ptr<Index>()[row] = value.index;
            }
        }
    }

    void reduceCpu(Task& t)
    {
        switch (t.a.dtype())
        {
        case kFloat32: return execute<float>(t);
        case kFloat64: return execute<double>(t);
        case kInt64: return execute<Index>(t);
        case kInt32: return execute<std::int32_t>(t);
        case kUInt8: return execute<std::uint8_t>(t);
        case kUInt16: return execute<std::uint16_t>(t);
        case kBool: return execute<bool>(t);
        }
    }
}

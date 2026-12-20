#pragma once

#include "../batch/stream.h"
#include <limits>
#include <type_traits>

namespace plamatrix::internal::distance
{
    template <typename T> struct Candidate
    {
        T value;
        Index id;
    };

    template <typename T> struct Best
    {
        Candidate<T> a, b;
        static constexpr T missing = std::is_integral_v<T> ? std::numeric_limits<T>::max() :
                                                             std::numeric_limits<T>::infinity();

#ifdef __CUDACC__
        __host__ __device__
#endif
        static bool before(Candidate<T> x, Candidate<T> y)
        {
            if (x.id < 0) return false;
            if (y.id < 0) return true;
            const bool nx = x.value != x.value, ny = y.value != y.value;
            if (nx != ny) return !nx;
            return x.value < y.value || ((nx || x.value == y.value) && x.id < y.id);
        }

#ifdef __CUDACC__
        __host__ __device__
#endif
        void insert(Candidate<T> x)
        {
            if (before(x, a))
            {
                b = a;
                a = x;
            }
            else if (before(x, b)) b = x;
        }

#ifdef __CUDACC__
        __host__ __device__
#endif
        static Best empty()
        {
            return {{missing, -1}, {missing, -1}};
        }
    };

#ifdef PLAMATRIX_WITH_CUDA
    void launch(batch::Work& work, cudaStream_t stream, DistanceMetric metric, bool nearest);
    void bits(batch::Work& work, cudaStream_t stream);
#endif
}

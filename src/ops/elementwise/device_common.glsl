// Shared OpenCL C / GLSL arithmetic. Adapters supply storage, type and parameter macros.
I tensorOffset(META_PARAM int slot, I index)
{
    I rank = M(0), result = M(1 + 5 * rank + slot);
    for (I d = rank; d-- > 0;)
    {
        result += (index % M(1 + d)) * M(1 + (slot + 1) * rank + d);
        index /= M(1 + d);
    }
    return result;
}
I tensorCoordinate(META_PARAM I index, I axis)
{
    for (I d = M(0); --d > axis;) index /= M(1 + d);
    return index % M(1 + axis);
}
#ifndef VALUE
#define VALUE(x) S(x)
#define EQUAL(a,b) ((a)==(b))
#define LESS(a,b) ((a)<(b))
#endif
#if !SOFT64
S wrapValue(S x)
{
#if KIND == 3
    return S(x != S(0));
#elif KIND == 4
    return S(U(x) & U(255));
#elif KIND == 6
    return S(U(x) & U(65535));
#elif KIND == 5
    return S(int(x));
#else
    return x;
#endif
}
S addValue(S a, S b)
{
#if REAL
    return a + b;
#elif KIND == 3
    return S(a != S(0) || b != S(0));
#else
    return wrapValue(S(U(a) + U(b)));
#endif
}
S applyValue(S a, S b, S upper, int op)
{
    if (op == 0) return addValue(a, b);
    if (op == 1 || op == 4 || op == 5)
    {
#if REAL
        if (op == 4) return -a;
        if (op == 5) return ABS(a);
        return a - b;
#else
        if (op == 5 && a >= S(0)) return a;
        S x = op == 1 ? a : S(0), y = op == 1 ? b : a;
        return wrapValue(S(U(x) - U(y)));
#endif
    }
    if (op == 2)
    {
#if REAL
        return a * b;
#else
        return wrapValue(S(U(a) * U(b)));
#endif
    }
    if (op == 6) return a != a ? a : b != b ? b : upper != upper ? upper : b > upper ? upper : a < b ? b : a > upper ? upper : a;
#if REAL
    if (op == 3) return a / b;
    if (op == 7) return sqrt(a);
    if (op == 8) return exp(a);
    if (op == 9) return sin(a);
    if (op == 10) return cos(a);
    if (op == 11) return ATAN2(a, b);
    if (op == 12) return floor(a);
    if (op == 13) return ROUND(a);
    if (op == 14)
    {
#ifdef FLOAT_REMAINDER
        return FLOAT_REMAINDER(a, b);
#else
        S r = FMOD(a, b);
        return r != S(0) && ((r < S(0)) != (b < S(0))) ? r + b : r;
#endif
    }
#else
    if (op == 14)
    {
        if (b == S(0)) return S(0);
        // Signed GLSL % is undefined for negative inputs. Unsigned magnitudes
        // also represent abs(INT64_MIN) without overflowing a signed value.
        U divisor = b < S(0) ? U(0) - U(b) : U(b);
        U r = (a < S(0) ? U(0) - U(a) : U(a)) % divisor;
        if (r != U(0) && ((a < S(0)) != (b < S(0)))) r = divisor - r;
        return wrapValue(S(b < S(0) ? U(0) - r : r));
    }
    if (op == 15) return wrapValue(a ^ b);
    if (op == 16) return wrapValue(a & b);
    if (op == 17 || op == 18)
    {
        if (b < S(0) || b >= S(BITS)) return op == 18 && a < S(0) ? S(-1) : S(0);
        return wrapValue(op == 17 ? S(U(a) << uint(b)) : a >> uint(b));
    }
#endif
    return a;
}
#endif
void solveOne(ALL_PARAMS I batch)
{
#if REAL
    I n = P.args[0], rhs = P.args[1], base = batch * n * n, dest = batch * n * rhs;
    INFO(batch, 0);
    for (I k = 0; k < n; ++k)
    {
        I pivot = k;
        for (I row = k + 1; row < n; ++row)
            if (ABS(A(base + row * n + k)) > ABS(A(base + pivot * n + k))) pivot = row;
        if (A(base + pivot * n + k) == S(0))
        {
            if (INFO_LOAD(batch) == 0) INFO(batch, int(k + 1));
            continue;
        }
        for (I col = 0; col < n; ++col)
        {
            S v = A(base + k * n + col);
            ASTORE(base + k * n + col, A(base + pivot * n + col)); ASTORE(base + pivot * n + col, v);
        }
        for (I col = 0; col < rhs; ++col)
        {
            S v = YLOAD(dest + k * rhs + col);
            Y(dest + k * rhs + col, YLOAD(dest + pivot * rhs + col)); Y(dest + pivot * rhs + col, v);
        }
        for (I row = k + 1; row < n; ++row)
        {
            S scale = A(base + row * n + k) / A(base + k * n + k);
            for (I col = k + 1; col < n; ++col)
                ASTORE(base + row * n + col, A(base + row * n + col) - scale * A(base + k * n + col));
            for (I col = 0; col < rhs; ++col)
                Y(dest + row * rhs + col, YLOAD(dest + row * rhs + col) - scale * YLOAD(dest + k * rhs + col));
        }
    }
    for (I row = n; row-- > 0;)
        for (I col = 0; col < rhs; ++col)
        {
            S v = YLOAD(dest + row * rhs + col);
            for (I k = row + 1; k < n; ++k) v -= A(base + row * n + k) * YLOAD(dest + k * rhs + col);
            Y(dest + row * rhs + col, v / A(base + row * n + row));
        }
#endif
}
void compute(ALL_PARAMS I i)
{
    if (P.kind == 0 && P.op == 23)
    {
        uint lo = uint(P.args[0]) | (uint(P.args[1]) << 16);
        uint hi = uint(P.args[2]) | (uint(P.args[3]) << 16);
        Y(tensorOffset(META_ARG 3, i), FILL_VALUE(lo, hi));
        return;
    }
    if (P.kind == 6) { solveOne(ALL_ARGS i); return; }
    I target = tensorOffset(META_ARG 3, i), ao = tensorOffset(META_ARG 0, i), bo = tensorOffset(META_ARG 1, i);
    if (P.kind == 0)
    {
        if (P.op == 19) FLAG(target, FINITE(A(ao)));
        else if (P.op == 21) Y(target, C(tensorOffset(META_ARG 2, i)) != 0 ? A(ao) : B(bo));
        else if (P.op == 20) Y(target, A(ao));
        else if (P.op == 22) Y(target, addValue(A(ao), applyValue(VALUE(i), B(bo), VALUE(0), 2)));
        else Y(target, applyValue(A(ao), P.op == 6 ? B(0) : B(bo), P.op == 6 ? B(1) : VALUE(0), P.op));
    }
    else if (P.kind == 1)
    {
        I source = M(1 + 5 * M(0)), rem = i, extra = 5 * M(0) + 5;
        bool valid = true;
        for (I d = M(0); d-- > 0;)
        {
            I x = rem % M(1 + d) - M(extra + M(0) + d); rem /= M(1 + d);
            I length = M(extra + d);
            if (x < 0 || x >= length)
            {
                if (P.op == 0) { valid = false; x = 0; }
                else if (P.op == 1) x = x < 0 ? I(0) : length - 1;
                else if (P.op == 2) x = x < 0 ? -x : 2 * length - 2 - x;
                else x = (x % length + length) % length;
            }
            source += x * M(1 + M(0) + d);
        }
        Y(target, valid ? A(source) : B(0));
    }
    else if (P.kind == 2)
    {
        I axis = P.args[0], pos = tensorCoordinate(META_ARG i, axis);
        I io = P.args[1] != 0 ? P.args[3] + pos * P.args[4] : bo;
        Y(target, A(ao + (IDX(io) - pos) * M(1 + M(0) + axis)));
    }
    else if (P.kind == 3)
    {
        I base = M(1 + 5 * M(0)) + i * P.args[0], selected = 0;
#if REAL
        if (P.op == 3)
        {
            ORDERED_VALUE S accumulated = B(M(1 + 5 * M(0) + 1) + i * P.args[1]);
            for (I j = 0; j < P.args[0]; ++j) accumulated = accumulated + A(base + j);
            Y(target, accumulated);
            return;
        }
#endif
        S value = P.op == 0 ? VALUE(0) : A(base);
        for (I j = P.op == 0 ? I(0) : I(1); j < P.args[0]; ++j)
        {
            S v = A(base + j);
            if (P.op == 0) value = addValue(value, v);
            else if ((EQUAL(value,value) && !EQUAL(v,v)) || (P.op == 1 ? LESS(value,v) : LESS(v,value))) { value = v; selected = j; }
        }
        Y(target, value);
        if (P.op != 0) Z(i, selected);
    }
    else if (P.kind == 4)
    {
        S value = CVAL(tensorOffset(META_ARG 2, i));
        I axis = P.args[0], pos = tensorCoordinate(META_ARG i, axis), extra = 5 * M(0) + 5;
        bool participating = true;
        for (I d = 0; d < M(0); ++d)
            if (d != axis && tensorCoordinate(META_ARG i, d) >= M(extra + d)) participating = false;
        if (participating)
            for (I j = 0; j < P.args[1]; ++j)
                if (IDX(bo + (j - pos) * M(1 + 2 * M(0) + axis)) == pos)
                    value = addValue(value, A(ao + (j - pos) * M(1 + M(0) + axis)));
        Y(target, value);
    }
    else if (P.kind == 5)
    {
        S value = VALUE(0);
        for (I k = 0; k < P.args[0]; ++k)
            value = addValue(value, applyValue(A(ao + k * P.args[1]), B(bo + k * P.args[2]), VALUE(0), 2));
        Y(target, value);
    }
}

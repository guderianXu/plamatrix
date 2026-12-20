// Two's-complement Int64 using core Vulkan uint operations; x is the low word.
uvec2 softFromInt(int v) { return uvec2(uint(v), v < 0 ? 0xffffffffu : 0u); }
bool softEqual(uvec2 a, uvec2 b) { return all(equal(a,b)); }
bool softUnsignedLess(uvec2 a, uvec2 b) { return a.y == b.y ? a.x < b.x : a.y < b.y; }
bool softLess(uvec2 a, uvec2 b) { return a.y == b.y ? a.x < b.x : int(a.y) < int(b.y); }
uvec2 softAdd(uvec2 a, uvec2 b)
{
    uint lo = a.x + b.x;
    return uvec2(lo, a.y + b.y + uint(lo < a.x));
}
uvec2 softNeg(uvec2 a) { return softAdd(~a, uvec2(1u,0u)); }
uvec2 softSub(uvec2 a, uvec2 b) { return softAdd(a,softNeg(b)); }
uvec2 softMul(uvec2 a, uvec2 b)
{
    uint hi, lo;
    umulExtended(a.x,b.x,hi,lo);
    return uvec2(lo,hi + a.x*b.y + a.y*b.x);
}
uvec2 softLeft(uvec2 a, uint n)
{
    if (n == 0u) return a;
    if (n >= 64u) return uvec2(0u);
    if (n >= 32u) return uvec2(0u,a.x << (n-32u));
    return uvec2(a.x << n,(a.y << n) | (a.x >> (32u-n)));
}
uvec2 softRight(uvec2 a, uint n)
{
    if (n == 0u) return a;
    if (n >= 64u) return uvec2(0u);
    if (n >= 32u) return uvec2(a.y >> (n-32u),0u);
    return uvec2((a.x >> n) | (a.y << (32u-n)),a.y >> n);
}
uvec2 softSignedRight(uvec2 a, uint n)
{
    if (int(a.y) >= 0) return softRight(a,n);
    return ~softRight(~a,n);
}
uvec2 softRemainder(uvec2 a, uvec2 b)
{
    if (softEqual(b,uvec2(0u))) return uvec2(0u);
    bool an = int(a.y) < 0, bn = int(b.y) < 0;
    uvec2 dividend = an ? softNeg(a) : a, divisor = bn ? softNeg(b) : b, rem = uvec2(0u);
    for (int bit = 63; bit >= 0; --bit)
    {
        bool carry = (rem.y & 0x80000000u) != 0u;
        rem = softLeft(rem,1u);
        rem.x |= softRight(dividend,uint(bit)).x & 1u;
        if (carry || !softUnsignedLess(rem,divisor)) rem = softSub(rem,divisor);
    }
    if (an) rem = softNeg(rem);
    if (!softEqual(rem,uvec2(0u)) && an != bn) rem = softAdd(rem,b);
    return rem;
}
// Integer-to-float rounding is done once, including ties to even.
float softToFloat(uvec2 a)
{
    bool negative = int(a.y) < 0;
    uvec2 magnitude = negative ? softNeg(a) : a;
    if (softEqual(magnitude,uvec2(0u))) return 0.0;
    int msb = magnitude.y != 0u ? 32 + findMSB(magnitude.y) : findMSB(magnitude.x);
    int shift = max(msb-23,0);
    uint significand = softRight(magnitude,uint(shift)).x;
    if (shift > 0)
    {
        uvec2 discarded = softSub(magnitude,softLeft(uvec2(significand,0u),uint(shift)));
        uvec2 halfway = softLeft(uvec2(1u,0u),uint(shift-1));
        if (softUnsignedLess(halfway,discarded) || (softEqual(halfway,discarded) && (significand & 1u) != 0u))
            ++significand;
    }
    float result = float(significand) * exp2(float(shift));
    return negative ? -result : result;
}
// Caller validates finite values in [-2^63,2^63) before using this conversion.
uvec2 softFromFloat(float value)
{
    uint bits = floatBitsToUint(value);
    int exponent = int((bits >> 23u) & 255u) - 127;
    if (exponent < 0) return uvec2(0u);
    uvec2 significand = uvec2((bits & 0x7fffffu) | 0x800000u,0u);
    uvec2 result = exponent >= 23 ? softLeft(significand,uint(exponent-23)) : softRight(significand,uint(23-exponent));
    return (bits & 0x80000000u) != 0u ? softNeg(result) : result;
}

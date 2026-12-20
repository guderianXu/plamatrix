uvec2 wrapValue(uvec2 v) { return v; }
uvec2 addValue(uvec2 a, uvec2 b) { return softAdd(a,b); }
uvec2 applyValue(uvec2 a, uvec2 b, uvec2 upper, int op)
{
    if (op == 0) return softAdd(a,b);
    if (op == 1) return softSub(a,b);
    if (op == 2) return softMul(a,b);
    if (op == 4) return softNeg(a);
    if (op == 5) return int(a.y) < 0 ? softNeg(a) : a;
    if (op == 6) return softLess(upper,b) ? upper : softLess(a,b) ? b : softLess(upper,a) ? upper : a;
    if (op == 14) return softRemainder(a,b);
    if (op == 15) return a ^ b;
    if (op == 16) return a & b;
    if (op == 17 || op == 18)
    {
        if (b.y != 0u || b.x >= 64u) return op == 18 && int(a.y) < 0 ? uvec2(0xffffffffu) : uvec2(0u);
        return op == 17 ? softLeft(a,b.x) : softSignedRight(a,b.x);
    }
    return a;
}

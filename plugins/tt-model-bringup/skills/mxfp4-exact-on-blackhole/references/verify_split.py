#!/usr/bin/env python3
"""Pure-Python check of the MXFP4 -> bfloat4_b + bfloat2_b split (no torch, no device).

Models the rules of tt-metal models/demos/gpt_oss/tt/fused_decode/mxfp4_split.py:
  - a BFP group = 16 values that share the largest FP32 exponent E of the group;
  - BFP with `bits` magnitude bits stores |v| = q * 2^(E - 127 - (bits - 1)), q integer, 0 <= q <= 2^bits - 1
    (bfloat8_b: bits 7, bfloat4_b: bits 3, bfloat2_b: bits 1);
  - split (per 16-value group along K): u = 2^(floor(log2 max|v|) - 3), c = v / u in {0,1,2,3,4,6,8,12},
    big = 8u sign(v) if |c| >= 8 else 0, small = v - big.
Run: python3 verify_split.py   (exit code 0 = every check passed)
"""
import math
import random
from fractions import Fraction as F

CODES = [F(0), F(1, 2), F(1), F(3, 2), F(2), F(3), F(4), F(6)]  # E2M1 magnitudes


def exp2_floor(x):
    """floor(log2 x) for a positive Fraction (the FP32 exponent of x, unbiased)."""
    e = math.floor(math.log2(x))
    while F(2) ** e > x:
        e -= 1
    while F(2) ** (e + 1) <= x:
        e += 1
    return e


def bfp_exact(group, bits):
    """Whether every value of a 16-value group is exactly representable in BFP with `bits` magnitude bits."""
    nz = [abs(v) for v in group if v != 0]
    if not nz:
        return True
    step = F(2) ** (exp2_floor(max(nz)) - (bits - 1))
    for v in group:
        q = abs(v) / step
        if q.denominator != 1 or q > 2**bits - 1:
            return False
    return True


def bfp4_device(group):
    """Device bfloat4_b value of each element (round half to even, magnitude <= 7 steps)."""
    nz = [abs(v) for v in group if v != 0]
    if not nz:
        return list(group)
    step = F(2) ** (exp2_floor(max(nz)) - 2)
    out = []
    for v in group:
        q = min(round(abs(v) / step), 7)  # Fraction round() is half-to-even
        out.append(q * step * (1 if v >= 0 else -1))
    return out


def split(group):
    m = max(abs(v) for v in group)
    u = F(2) ** (exp2_floor(m) - 3) if m else F(1)
    small, big = [], []
    for v in group:
        c = v / u
        assert abs(c) in (0, 1, 2, 3, 4, 6, 8, 12), (v, u)
        b = (8 if c >= 8 else -8 if c <= -8 else 0) * u
        big.append(b)
        small.append(v - b)
    return small, big, u


fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1
        print("FAIL:", msg)


# 1. All 16 MXFP4 codes, in a group whose largest code is 6 (the usual case) and 4, scale 2^s = 1.
print("1. the 16 codes (sign x 8 magnitudes), group max 6 -> u = 0.5; group max 4 -> u = 0.5")
print(f"{'code':>6} {'small':>6} {'big':>4} {'bfp4 alone (max 6)':>19}")
for gmax in (F(6), F(4)):
    for sgn in (1, -1):
        for c in CODES:
            v = sgn * c
            grp = [v, gmax] + [F(0)] * 14
            small, big, u = split(grp)
            check(small[0] + big[0] == v, f"sum {v}")
            check(bfp_exact(small, 3), f"small not BFP4-exact for {v} (max {gmax})")
            check(bfp_exact(big, 1), f"big not BFP2-exact for {v} (max {gmax})")
            check(abs(big[0]) in (0, 4), f"big {big[0]} not 0 or 4")
            check(abs(small[0]) in (0, F(1, 2), 1, F(3, 2), 2, 3), f"small {small[0]}")
            if gmax == 6:
                print(f"{str(v):>6} {str(small[0]):>6} {str(big[0]):>4} {str(bfp4_device(grp)[0]):>19}")

# 2. Exhaustive: each element's exactness depends only on its own value and the group's max, so every
#    (value, group max) pair over every scale offset covers every possible 16-value group.
pairs = 0
for s in range(-3, 4):
    sc = F(2) ** s
    for gm in CODES[1:]:
        for c in CODES:
            if c > gm:
                continue
            for sgn in (1, -1):
                grp = [sgn * c * sc, gm * sc] + [F(0)] * 14
                small, big, _ = split(grp)
                check(small[0] + big[0] == grp[0], "sum")
                check(bfp_exact(small, 3) and bfp_exact(big, 1), f"pair {c} max {gm} s {s}")
                pairs += 1
print(f"2. exhaustive (value, group max, scale) pairs: {pairs} checked")

# 3. What plain bfloat4_b loses, and bfloat8_b keeps (groups along K = one MXFP4 scale).
lost = {}
for gm in CODES[1:]:
    for c in CODES:
        if c <= gm and not bfp_exact([c, gm] + [F(0)] * 14, 3):
            lost.setdefault(str(gm), []).append(str(c))
print("3. bfloat4_b cannot hold (group max -> lost codes):", lost)
check(all(bfp_exact([c, gm] + [F(0)] * 14, 7) for gm in CODES[1:] for c in CODES if c <= gm), "bfp8 along K")
print("   bfloat8_b along K: every code exact for every group max")

# 4. bfloat8_b with mixed MXFP4 scales in one group (the normal, non-transposed tile: 16 values along N).
span_ok = []
for d in range(0, 8):
    ok = all(bfp_exact([F(6), c * F(2) ** (-d)] + [F(0)] * 14, 7) for c in CODES)
    span_ok.append((d, ok))
print("4. bfloat8_b, group = a code-6 value at scale 2^s plus any code at scale 2^(s-d):", span_ok)

# 5. Random groups: 2,000 groups of 16 codes at one random scale.
rng = random.Random(0)
for _ in range(2000):
    s = rng.randint(-14, 2)
    grp = [rng.choice(CODES) * rng.choice((1, -1)) * F(2) ** s for _ in range(16)]
    if all(v == 0 for v in grp):
        continue
    small, big, _ = split(grp)
    check(all(a + b == v for a, b, v in zip(small, big, grp)), "random sum")
    check(bfp_exact(small, 3) and bfp_exact(big, 1), "random exact")
print("5. random 16-value groups: 2,000 checked")

# 6. Bytes per 16 values (one exponent byte per 16-value face row + packed sign|magnitude codes).
b4, b2, b8 = 1 + 16 * 4 // 8, 1 + 16 * 2 // 8, 1 + 16 * 8 // 8
print(f"6. bytes / 16 values: bfp4 {b4}, bfp2 {b2}, split {b4 + b2}, bfp8 {b8}; "
      f"tiles: bfp4 {64 * b4}, bfp2 {64 * b2}, bfp8 {64 * b8}")
check((64 * b4, 64 * b2) == (576, 320), "tile bytes vs mxfp4_split.BFP4_BYTES / BFP2_BYTES")

print("ALL PASSED" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

"""
fixedpoint.py — shared number formats, allpass sections and C code helpers
for the pyhiir structures that generate C (dcblock, lphp).

Internal module: the names keep a leading underscore on purpose.

Allpass sections are tuples of denominator coefficients after the leading 1:

    (c1,)     →  (c1 + z⁻¹) / (1 + c1·z⁻¹)
    (c1, c2)  →  (c2 + c1·z⁻¹ + z⁻²) / (1 + c1·z⁻¹ + c2·z⁻²)

computed in Direct Form I.  In the Q formats, data is converted to Q31,
coefficients are Q31 (1st order) or Q2.30 (2nd order), products are 64-bit,
and error feedback keeps the bits each product drops.
"""
import math
import numpy as np

FORMATS = ('float64', 'float32', 'Q31', 'Q15', 'Q7')
_FB = {'Q31': 31, 'Q15': 15, 'Q7': 7}
_CTYPE = {'float64': 'double', 'float32': 'float',
          'Q31': 'int32_t', 'Q15': 'int16_t', 'Q7': 'int8_t'}
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1


# ═══════════════════════════════════════════════════════════════════════════
# Number formats
# ═══════════════════════════════════════════════════════════════════════════

def _check_fmt(fmt):
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")


def is_fixed(fmt):
    """True for the Q formats."""
    _check_fmt(fmt)
    return fmt in _FB


def lsb(fmt):
    """Value of one LSB of a fixed-point data format."""
    return 2.0 ** -_FB[fmt]


def quantize(x, fmt):
    """Float signal in [−1, 1) → data words of ``fmt`` (round, saturate)."""
    _check_fmt(fmt)
    x = np.asarray(x, dtype=float)
    if fmt == 'float64':
        return x.copy()
    if fmt == 'float32':
        return x.astype(np.float32)
    fb = _FB[fmt]
    q = np.round(x * 2.0 ** fb)
    return np.clip(q, -(2 ** fb), 2 ** fb - 1).astype(np.int64)


def dequantize(xq, fmt):
    """Data words of ``fmt`` → float64."""
    _check_fmt(fmt)
    if fmt in _FB:
        return np.asarray(xq, dtype=float) * 2.0 ** -_FB[fmt]
    return np.asarray(xq, dtype=float)


def _rounder(fmt):
    """Rounding after every float operation: models C float / double."""
    if fmt == 'float32':
        f32 = np.float32
        return lambda v: float(f32(v))
    return float


def _q(c, frac):
    """Coefficient → integer with ``frac`` fractional bits (int32 range)."""
    v = int(round(float(c) * (1 << frac)))
    return max(_I32_MIN, min(_I32_MAX, v))


def _sat32(v):
    return _I32_MAX if v > _I32_MAX else (_I32_MIN if v < _I32_MIN else v)


def _half(v):
    """v / 2 rounded half to even (no DC bias), saturated to int32."""
    q = v >> 1
    q += v & q & 1
    return _sat32(q)


def _to31(x, fb):
    return x << (31 - fb)


def _from31(v, fb):
    if fb == 31:
        return v
    sh = 31 - fb
    r = (v + (1 << (sh - 1))) >> sh
    lo, hi = -(1 << fb), (1 << fb) - 1
    return hi if r > hi else (lo if r < lo else r)


# ═══════════════════════════════════════════════════════════════════════════
# Allpass sections:  (c1,)    → (c1 + z⁻¹) / (1 + c1·z⁻¹)
#                    (c1, c2) → (c2 + c1·z⁻¹ + z⁻²) / (1 + c1·z⁻¹ + c2·z⁻²)
# DF-I:  y = c1·(x − y1) + x1
#        y = c2·(x − y2) + c1·(x1 − y1) + x2
# ═══════════════════════════════════════════════════════════════════════════

def _sec_frac(sec):
    """Fractional bits of a section's coefficients: Q31 or Q2.30."""
    return 31 if len(sec) == 1 else 30


def _coef_values(sec, fmt):
    """Coefficient values as the implementation in ``fmt`` sees them."""
    if fmt in _FB:
        frac = _sec_frac(sec)
        return tuple(_q(c, frac) / (1 << frac) for c in sec)
    if fmt == 'float32':
        return tuple(float(np.float32(c)) for c in sec)
    return tuple(float(c) for c in sec)


def _sec_resp(sec, z1):
    if len(sec) == 1:
        (c1,) = sec
        return (c1 + z1) / (1 + c1 * z1)
    c1, c2 = sec
    z2 = z1 * z1
    return (c2 + c1 * z1 + z2) / (1 + c1 * z1 + c2 * z2)


def _branch_resp(secs, w, fmt='float64'):
    """Response of a chain of sections at normalised frequencies w [rad]."""
    z1 = np.exp(-1j * np.asarray(w, dtype=float))
    h = np.ones_like(z1)
    for sec in secs:
        h = h * _sec_resp(_coef_values(sec, fmt), z1)
    return h


class _AP1Fix:
    __slots__ = ('c', 'ef', 'x1', 'y1', 'err')

    def __init__(self, c, ef):
        self.c, self.ef = c, ef
        self.x1 = self.y1 = self.err = 0

    def step(self, x):
        acc = self.c * (x - self.y1) + self.err            # Q62
        y = (acc >> 31) + self.x1
        y = _I32_MAX if y > _I32_MAX else (_I32_MIN if y < _I32_MIN else y)
        if self.ef:
            self.err = acc & 0x7FFFFFFF
        self.x1 = x
        self.y1 = y
        return y


class _AP2Fix:
    __slots__ = ('c1', 'c2', 'ef', 'x1', 'x2', 'y1', 'y2', 'err')

    def __init__(self, c1, c2, ef):
        self.c1, self.c2, self.ef = c1, c2, ef
        self.x1 = self.x2 = self.y1 = self.y2 = self.err = 0

    def step(self, x):
        acc = (self.c2 * (x - self.y2) + self.c1 * (self.x1 - self.y1)
               + self.err)                                  # Q61
        y = (acc >> 30) + self.x2
        y = _I32_MAX if y > _I32_MAX else (_I32_MIN if y < _I32_MIN else y)
        if self.ef:
            self.err = acc & 0x3FFFFFFF
        self.x2 = self.x1
        self.x1 = x
        self.y2 = self.y1
        self.y1 = y
        return y


class _AP1Flt:
    __slots__ = ('c', 'r', 'x1', 'y1')

    def __init__(self, c, r):
        self.c, self.r = r(c), r
        self.x1 = self.y1 = 0.0

    def step(self, x):
        r = self.r
        y = r(r(self.c * r(x - self.y1)) + self.x1)
        self.x1 = x
        self.y1 = y
        return y


class _AP2Flt:
    __slots__ = ('c1', 'c2', 'r', 'x1', 'x2', 'y1', 'y2')

    def __init__(self, c1, c2, r):
        self.c1, self.c2, self.r = r(c1), r(c2), r
        self.x1 = self.x2 = self.y1 = self.y2 = 0.0

    def step(self, x):
        r = self.r
        p2 = r(self.c2 * r(x - self.y2))
        p1 = r(self.c1 * r(self.x1 - self.y1))
        y = r(r(p2 + p1) + self.x2)
        self.x2 = self.x1
        self.x1 = x
        self.y2 = self.y1
        self.y1 = y
        return y


def _make_secs(secs, fmt, ef):
    out = []
    for sec in secs:
        if fmt in _FB:
            if len(sec) == 1:
                out.append(_AP1Fix(_q(sec[0], 31), ef))
            else:
                out.append(_AP2Fix(_q(sec[0], 30), _q(sec[1], 30), ef))
        else:
            r = _rounder(fmt)
            out.append(_AP1Flt(sec[0], r) if len(sec) == 1
                       else _AP2Flt(sec[0], sec[1], r))
    return out


def _run_chain(secs, x):
    for s in secs:
        x = s.step(x)
    return x


# ═══════════════════════════════════════════════════════════════════════════
# C code helpers
# ═══════════════════════════════════════════════════════════════════════════

def _flit(v, fmt):
    """C literal for a float coefficient."""
    if fmt == 'float32':
        s = format(float(np.float32(v)), '.9g')
        suf = 'f'
    else:
        s = format(float(v), '.17g')
        suf = ''
    if not any(ch in s for ch in '.en'):
        s += '.0'
    return s + suf


def _c_common(fmt, ef, with_ap):
    """Includes, number-format helpers and (optionally) allpass sections."""
    T = _CTYPE[fmt]
    out = ["#include <stdint.h>", "#include <string.h>", ""]
    if fmt in _FB:
        fb = _FB[fmt]
        out += [
            "#ifndef @P@_EF",
            f"#define @P@_EF {1 if ef else 0}   "
            "/* 1: error feedback (keep the bits dropped by each product) */",
            "#endif",
            "",
        ]
        if with_ap:
            out += [
                "static inline int32_t @p@_sat32(int64_t v)",
                "{",
                "    return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t)v;",
                "}",
                "",
                "/* v / 2, rounded half to even (no DC bias) */",
                "static inline int32_t @p@_half(int64_t v)",
                "{",
                "    int64_t q = v >> 1;",
                "    q += v & q & 1;",
                "    return @p@_sat32(q);",
                "}",
                "",
            ]
            if fb == 31:
                out += [
                    "static inline int32_t @p@_in(int32_t x)  { return x; }",
                    "static inline int32_t @p@_out(int32_t v) { return v; }",
                ]
            else:
                sh = 31 - fb
                lo, hi = -(1 << fb), (1 << fb) - 1
                out += [
                    f"/* {fmt} data <-> Q31 internal */",
                    f"static inline int32_t @p@_in({T} x) {{ return (int32_t)x * {1 << sh}; }}",
                    f"static inline {T} @p@_out(int32_t v)",
                    "{",
                    f"    int32_t r = (int32_t)(((int64_t)v + {1 << (sh - 1)}) >> {sh});",
                    f"    return ({T})(r > {hi} ? {hi} : r < {lo} ? {lo} : r);",
                    "}",
                ]
            out += [
                "",
                "/* 1st-order allpass (c + z^-1)/(1 + c z^-1), c in Q31, DF-I:",
                " *   y = c*(x - y1) + x1 */",
                "typedef struct { int32_t x1, y1; int64_t err; } @p@_ap1_t;",
                "",
                "static inline int32_t @p@_ap1(@p@_ap1_t *s, int32_t c, int32_t x)",
                "{",
                "    int64_t acc = (int64_t)c * ((int64_t)x - s->y1) + s->err;   /* Q62 */",
                "    int32_t y = @p@_sat32((acc >> 31) + s->x1);",
                "#if @P@_EF",
                "    s->err = acc & 0x7FFFFFFF;        /* bits dropped by >> 31 */",
                "#endif",
                "    s->x1 = x;",
                "    s->y1 = y;",
                "    return y;",
                "}",
                "",
                "/* 2nd-order allpass (c2 + c1 z^-1 + z^-2)/(1 + c1 z^-1 + c2 z^-2),",
                " * c1, c2 in Q2.30, DF-I:  y = c2*(x - y2) + c1*(x1 - y1) + x2",
                " * Each product fits in 64 bits; the sum is taken modulo 2^64 and is",
                " * exact whenever the result fits (|y - x2| < 4). */",
                "typedef struct { int32_t x1, x2, y1, y2; int64_t err; } @p@_ap2_t;",
                "",
                "static inline int32_t @p@_ap2(@p@_ap2_t *s, int32_t c1, int32_t c2, int32_t x)",
                "{",
                "    uint64_t u = (uint64_t)((int64_t)c2 * ((int64_t)x - s->y2))",
                "               + (uint64_t)((int64_t)c1 * ((int64_t)s->x1 - s->y1))",
                "               + (uint64_t)s->err;",
                "    int64_t acc = (int64_t)u;                                    /* Q61 */",
                "    int32_t y = @p@_sat32((acc >> 30) + s->x2);",
                "#if @P@_EF",
                "    s->err = acc & 0x3FFFFFFF;        /* bits dropped by >> 30 */",
                "#endif",
                "    s->x2 = s->x1;",
                "    s->x1 = x;",
                "    s->y2 = s->y1;",
                "    s->y1 = y;",
                "    return y;",
                "}",
                "",
                "static inline int32_t @p@_chain(@p@_ap1_t *s, const int32_t *c, int n, int32_t x)",
                "{",
                "    int i;",
                "    for (i = 0; i < n; i++)",
                "        x = @p@_ap1(&s[i], c[i], x);",
                "    return x;",
                "}",
                "",
            ]
    elif with_ap:
        out += [
            f"/* 1st-order allpass (c + z^-1)/(1 + c z^-1), DF-I */",
            f"typedef struct {{ {T} x1, y1; }} @p@_ap1_t;",
            "",
            f"static inline {T} @p@_ap1(@p@_ap1_t *s, {T} c, {T} x)",
            "{",
            f"    {T} y = c * (x - s->y1) + s->x1;",
            "    s->x1 = x;",
            "    s->y1 = y;",
            "    return y;",
            "}",
            "",
            "/* 2nd-order allpass (c2 + c1 z^-1 + z^-2)/(1 + c1 z^-1 + c2 z^-2), DF-I */",
            f"typedef struct {{ {T} x1, x2, y1, y2; }} @p@_ap2_t;",
            "",
            f"static inline {T} @p@_ap2(@p@_ap2_t *s, {T} c1, {T} c2, {T} x)",
            "{",
            f"    {T} y = c2 * (x - s->y2) + c1 * (s->x1 - s->y1) + s->x2;",
            "    s->x2 = s->x1;",
            "    s->x1 = x;",
            "    s->y2 = s->y1;",
            "    s->y1 = y;",
            "    return y;",
            "}",
            "",
            f"static inline {T} @p@_chain(@p@_ap1_t *s, const {T} *c, int n, {T} x)",
            "{",
            "    int i;",
            "    for (i = 0; i < n; i++)",
            "        x = @p@_ap1(&s[i], c[i], x);",
            "    return x;",
            "}",
            "",
        ]
    return out


def _c_sec_call(field, sec, var, fmt):
    """One allpass section call, e.g.  a = dcb_ap1(&s->p0, c, a);"""
    if fmt in _FB:
        frac = _sec_frac(sec)
        args = ", ".join(f"{_q(c, frac)} /* {c:+.12f} */" for c in sec)
    else:
        args = ", ".join(_flit(c, fmt) for c in sec)
    kind = "ap1" if len(sec) == 1 else "ap2"
    return f"{var} = @p@_{kind}(&s->{field}, {args}, {var});"


def _c_finish(lines, prefix):
    txt = "\n".join(lines) + "\n"
    return txt.replace("@p@", prefix.lower()).replace("@P@", prefix.upper())


def _c_banner(title, body, fmt, ef,
              usage="static @p@_state_t s;  @p@_init(&s);  y = @p@_process(&s, x);",
              source="DCB*.simulate()"):
    fixed = fmt in _FB
    lines = ["/*", f" * {title}", " *"]
    lines += [f" * {b}" if b else " *" for b in body]
    lines += [" *", f" * Format: {fmt}  ({_CTYPE[fmt]} in/out)"]
    if fixed:
        lines.append(f" * Error feedback: {'on' if ef else 'off'}  (@P@_EF)")
    lines += [
        " *",
        f" * Usage:  {usage}",
        f" * Generated by pyhiir — bit-exact with {source}.",
        " */",
        "",
    ]
    return lines


def _sec_text(k, sec, fmt):
    if len(sec) == 1:
        s = f"[{k}] 1st  c = {sec[0]:+.12f}"
    else:
        s = f"[{k}] 2nd  c1 = {sec[0]:+.12f}  c2 = {sec[1]:+.12f}"
    if fmt in _FB:
        frac = _sec_frac(sec)
        q = ", ".join(str(_q(c, frac)) for c in sec)
        s += f"   Q{'31' if frac == 31 else '2.30'}: {q}"
    elif fmt == 'float32':
        s += "   f32: " + ", ".join(_flit(c, fmt) for c in sec)
    return s

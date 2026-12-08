"""
dcblock.py — DC-blocker design, bit-exact simulation and C code generation.

Structures
----------
DCBAllpass        Butterworth high-pass of odd order N, built as the
                  difference of two allpass branches:  H = (A_p − A_n) / 2.
                  N = 1 is the classic DC blocker
                      H(z) = (1+r)/2 · (1 − z⁻¹) / (1 − r·z⁻¹)
                  with the −3 dB point exactly at f_c and unity gain at fs/2.
DCBShift          Multiplier-free first-order blocker, r = 1 − 2⁻ᵏ:
                      y = x − m,   m += y · 2⁻ᵏ
DCBMovingAverage  Linear-phase blocker:
                      y[n] = x[n−D] − MA_M^K(x)[n],   D = K(M−1)/2
                  (K cascaded M-sample moving averages).  With M = fs/f_grid
                  the grid frequency and all its harmonics pass with gain 1.
DCBMultirate      Estimate the DC at a low rate and subtract it:
                      half-band decimators → Butterworth low-pass →
                      half-band interpolators,  y = x[n−D] − low[n]

Number formats (``fmt``)
------------------------
'float64', 'float32'   floating point (C double / float).
'Q31', 'Q15', 'Q7'     fixed-point data (int32_t / int16_t / int8_t I/O).
                       The IIR structures (allpass, multirate) compute in Q31
                       internally with 64-bit products; coefficients are Q31
                       (1st-order sections) or Q2.30 (2nd-order sections).
                       The shift and moving-average structures work on the
                       data integers directly.

Error feedback (``ef``) keeps the bits that a fixed-point product or shift
drops and adds them back on the next sample ("fraction saving").  The
quantisation error then has a zero at DC, so it cannot build up into a DC
offset or a dead band.

Every design offers:
    freq_response(f, fmt)          complex response (LTI part)
    simulate(x, fmt, ef)           bit-exact model of the generated C code
    c_code(fmt, ef, prefix)        self-contained C header
    describe(fmt, ef)              text summary

Example::

    from pyhiir.dcblock import DCBAllpass
    d = DCBAllpass(fs=1000, f_c=0.5, order=3)
    y = d.simulate(x, fmt='Q15', ef=True)
    open('dcb.h', 'w').write(d.c_code(fmt='Q15'))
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


def _c_banner(title, body, fmt, ef):
    fixed = fmt in _FB
    lines = ["/*", f" * {title}", " *"]
    lines += [f" * {b}" if b else " *" for b in body]
    lines += [" *", f" * Format: {fmt}  ({_CTYPE[fmt]} in/out)"]
    if fixed:
        lines.append(f" * Error feedback: {'on' if ef else 'off'}  (@P@_EF)")
    lines += [
        " *",
        " * Usage:  static @p@_state_t s;  @p@_init(&s);  y = @p@_process(&s, x);",
        " * Generated by pyhiir.dcblock — bit-exact with DCB*.simulate().",
        " */",
        "",
    ]
    return lines


# ═══════════════════════════════════════════════════════════════════════════
# Base class
# ═══════════════════════════════════════════════════════════════════════════

class _DCBBase:
    kind = ''

    def __init__(self, fs):
        if fs <= 0:
            raise ValueError("fs must be > 0")
        self.fs = float(fs)
        self.latency = 0          # direct-path delay D [samples]

    # ── frequency domain ─────────────────────────────────────────────────

    def freq_response(self, f, fmt='float64'):
        """Complex frequency response at f [Hz] (LTI part of the structure)."""
        _check_fmt(fmt)
        w = 2.0 * np.pi * np.asarray(f, dtype=float) / self.fs
        return self._resp(w, fmt)

    def f3db(self, fmt='float64'):
        """Lowest frequency where |H| reaches −3 dB  [Hz]."""
        from scipy.optimize import brentq
        f = np.geomspace(self.fs * 1e-8, self.fs * 0.4999999, 20000)
        g = np.abs(self.freq_response(f, fmt)) ** 2 - 0.5
        idx = np.nonzero(g >= 0)[0]
        if not len(idx):
            return None
        i = int(idx[0])
        if i == 0:
            return float(f[0])
        fn = lambda ff: abs(self.freq_response([ff], fmt)[0]) ** 2 - 0.5
        return float(brentq(fn, f[i - 1], f[i], xtol=1e-12 * f[i]))

    def peak_gain_db(self, fmt='float64'):
        """Maximum of |H| in dB over (0, fs/2]."""
        f = np.geomspace(self.fs * 1e-6, self.fs * 0.5, 40000)
        return float(20 * np.log10(np.max(np.abs(self.freq_response(f, fmt)))))

    # ── time domain ──────────────────────────────────────────────────────

    def simulate(self, x, fmt='float64', ef=True):
        """Run float signal x (in [−1, 1)) through the implementation in fmt."""
        xq = quantize(x, fmt)
        return dequantize(self.simulate_raw(xq, fmt, ef), fmt)

    def simulate_raw(self, xq, fmt='float64', ef=True):
        """Bit-exact run on data words (ints for Q formats)."""
        _check_fmt(fmt)
        out = self._run(np.asarray(xq).tolist(), fmt, bool(ef))
        if fmt in _FB:
            return np.asarray(out, dtype=np.int64)
        return np.asarray(out, dtype=np.float32 if fmt == 'float32' else float)

    def settle_samples(self):
        raise NotImplementedError

    def uses_ef(self, fmt):
        """Whether error feedback changes anything for this design / format."""
        return fmt in _FB


# ═══════════════════════════════════════════════════════════════════════════
# 1. Allpass-based Butterworth high-pass
# ═══════════════════════════════════════════════════════════════════════════

class DCBAllpass(_DCBBase):
    """
    Butterworth high-pass of odd order N as two allpass branches:

        H(z) = [A_p(z) − A_n(z)] / 2

    N = 1 gives the classic first-order DC blocker, written in allpass form:
        H(z) = [1 − A(z)] / 2 = (1+r)/2 · (1 − z⁻¹)/(1 − r·z⁻¹)
    with the −3 dB point exactly at f_c and unity gain at fs/2.
    Higher N gives 6·N dB/octave below f_c.

    Args:
        fs:     Sample rate [Hz].
        f_c:    −3 dB frequency [Hz].
        order:  Odd Butterworth order N (1, 3, 5, …).
    """
    kind = 'allpass'

    def __init__(self, fs, f_c, order=1):
        super().__init__(fs)
        from .design import crossover
        order = int(order)
        if order < 1 or order % 2 == 0:
            raise ValueError(f"order must be odd (1, 3, 5, …), got {order}")
        if not 0 < f_c < fs / 2:
            raise ValueError(f"f_c must be in (0, fs/2) = (0, {fs/2:g}) Hz")
        self.f_c = float(f_c)
        self.order = order
        b0, b1 = crossover(fs, f_c, n=order)
        # pick the sign that gives +1 (not −1) at fs/2
        a0 = _branch_resp(b0, [np.pi])[0]
        a1 = _branch_resp(b1, [np.pi])[0]
        if ((a0 - a1) / 2).real > 0:
            self.pos, self.neg = b0, b1
        else:
            self.pos, self.neg = b1, b0

    def _resp(self, w, fmt):
        return (_branch_resp(self.pos, w, fmt) - _branch_resp(self.neg, w, fmt)) / 2

    def settle_samples(self):
        tau = self.fs / (2 * np.pi * self.f_c * np.sin(np.pi / (2 * self.order)))
        return int(12 * tau) + 16

    def _run(self, xs, fmt, ef):
        P = _make_secs(self.pos, fmt, ef)
        N = _make_secs(self.neg, fmt, ef)
        out = []
        if fmt in _FB:
            fb = _FB[fmt]
            for x in xs:
                v = _to31(x, fb)
                out.append(_from31(_half(_run_chain(P, v) - _run_chain(N, v)), fb))
        else:
            r = _rounder(fmt)
            for x in xs:
                out.append(r(r(_run_chain(P, x) - _run_chain(N, x)) * 0.5))
        return out

    def describe(self, fmt='float64', ef=True):
        lines = [f"IIR allpass DC blocker — Butterworth HP, N={self.order}",
                 f"fs = {self.fs:g} Hz   f_c = {self.f_c:g} Hz  (−3 dB)", "",
                 "H(z) = [ A_p(z) − A_n(z) ] / 2", ""]
        for name, secs in (("A_p", self.pos), ("A_n", self.neg)):
            lines.append(f"{name}(z):" + ("  1  (identity)" if not secs else ""))
            for k, sec in enumerate(secs):
                lines.append("  " + _sec_text(k, sec, fmt))
        return lines

    def c_code(self, fmt='Q15', ef=True, prefix='dcb'):
        _check_fmt(fmt)
        T = _CTYPE[fmt]
        fixed = fmt in _FB
        body = [f"Butterworth high-pass, order {self.order}, f_c = {self.f_c:g} Hz "
                f"at fs = {self.fs:g} Hz",
                "H(z) = [A_p(z) - A_n(z)] / 2   (difference of two allpass branches)"]
        L = _c_banner("DC blocker — allpass form", body, fmt, ef)
        L += _c_common(fmt, ef, with_ap=True)
        L += ["typedef struct {"]
        for tag, secs in (("p", self.pos), ("n", self.neg)):
            for k, sec in enumerate(secs):
                L.append(f"    @p@_ap{len(sec)}_t {tag}{k};")
        L += ["} @p@_state_t;", "",
              "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
              f"static inline {T} @p@_process(@p@_state_t *s, {T} xin)", "{"]
        L.append("    int32_t x = @p@_in(xin);" if fixed else f"    {T} x = xin;")
        R = "int32_t" if fixed else T
        L.append(f"    {R} a = x, b = x;")
        for tag, var, secs in (("p", "a", self.pos), ("n", "b", self.neg)):
            for k, sec in enumerate(secs):
                L.append("    " + _c_sec_call(f"{tag}{k}", sec, var, fmt))
        if fixed:
            L.append("    return @p@_out(@p@_half((int64_t)a - b));")
        else:
            L.append(f"    return (a - b) * {_flit(0.5, fmt)};")
        L.append("}")
        return _c_finish(L, prefix)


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


# ═══════════════════════════════════════════════════════════════════════════
# 2. Shift-only first-order blocker
# ═══════════════════════════════════════════════════════════════════════════

class DCBShift(_DCBBase):
    """
    Multiplier-free first-order DC blocker with r = 1 − 2⁻ᵏ:

        y[n] = x[n] − m[n−1],   m[n] = m[n−1] + 2⁻ᵏ·y[n]
        H(z) = (1 − z⁻¹) / (1 − r·z⁻¹)

    With error feedback the DC estimate is kept as an integer accumulator
    with k extra fraction bits (acc += y, m = acc >> k): nothing is dropped,
    so a constant input is removed exactly.  Without it, m += y >> k drops
    the low bits and leaves a dead band of up to 2ᵏ LSB.

    Args:
        fs:   Sample rate [Hz].
        f_c:  Wanted −3 dB frequency [Hz]; the nearest k is used.
        k:    Shift (overrides f_c).
    """
    kind = 'shift'

    def __init__(self, fs, f_c=None, k=None):
        super().__init__(fs)
        if k is None:
            if f_c is None or not 0 < f_c < fs / 2:
                raise ValueError("give k, or f_c in (0, fs/2)")
            ks = np.arange(1, 31)
            fcs = np.array([self.fc_for_k(fs, kk) for kk in ks])
            k = int(ks[np.argmin(np.abs(np.log(fcs / f_c)))])
        k = int(k)
        if not 1 <= k <= 30:
            raise ValueError(f"k must be in 1..30, got {k}")
        self.k = k
        self.r = 1.0 - 2.0 ** -k
        self.f_c_req = f_c
        self.f_c = self.fc_for_k(fs, k)

    @staticmethod
    def fc_for_k(fs, k):
        """Exact −3 dB frequency of (1 − z⁻¹)/(1 − r·z⁻¹), r = 1 − 2⁻ᵏ."""
        a = 2.0 ** -k
        delta = a * a / (2 * (1 + a))          # 1 − cos(w)
        w = 2 * math.asin(math.sqrt(delta / 2))
        return w * fs / (2 * math.pi)

    def _resp(self, w, fmt):
        z1 = np.exp(-1j * w)
        return (1 - z1) / (1 - self.r * z1)

    def settle_samples(self):
        return int(12 * 2 ** self.k) + 16

    def _run(self, xs, fmt, ef):
        k = self.k
        out = []
        if fmt in _FB:
            fb = _FB[fmt]
            lo, hi = -(1 << fb), (1 << fb) - 1
            if ef:
                acc = 0
                for x in xs:
                    y = x - (acc >> k)
                    y = hi if y > hi else (lo if y < lo else y)
                    acc += y
                    out.append(y)
            else:
                m = 0
                for x in xs:
                    y = x - m
                    y = hi if y > hi else (lo if y < lo else y)
                    m += y >> k
                    out.append(y)
        else:
            r = _rounder(fmt)
            sc = 2.0 ** -k
            m = 0.0
            for x in xs:
                y = r(x - m)
                m = r(m + y * sc)
                out.append(y)
        return out

    def describe(self, fmt='float64', ef=True):
        lines = [f"Shift-only DC blocker   k = {self.k}   r = 1 − 2⁻ᵏ = {self.r:.12f}",
                 f"fs = {self.fs:g} Hz   f_c = {self.f_c:.6g} Hz  (−3 dB, exact)"]
        if self.f_c_req:
            lines.append(f"requested f_c = {self.f_c_req:g} Hz → nearest k")
        lines += ["", "y = x − m,   m += y·2⁻ᵏ        H(z) = (1 − z⁻¹)/(1 − r·z⁻¹)",
                  f"gain at fs/2 = 2/(1+r) = {20*np.log10(2/(1+self.r)):+.4f} dB"]
        if fmt in _FB:
            lines.append("error feedback: acc += y, m = acc >> k  (exact)" if ef else
                         f"no error feedback: m += y >> k  (dead band up to 2^{self.k} LSB)")
        return lines

    def c_code(self, fmt='Q15', ef=True, prefix='dcb'):
        _check_fmt(fmt)
        T = _CTYPE[fmt]
        body = [f"First-order, multiplier-free: r = 1 - 2^-{self.k},  "
                f"f_c = {self.f_c:.6g} Hz at fs = {self.fs:g} Hz",
                "y = x - m,  m += y * 2^-k      H(z) = (1 - z^-1)/(1 - r z^-1)"]
        L = _c_banner("DC blocker — shift only", body, fmt, ef)
        L += _c_common(fmt, ef, with_ap=False)
        L += [f"#define @P@_K  {self.k}", ""]
        if fmt in _FB:
            fb = _FB[fmt]
            lo, hi = -(1 << fb), (1 << fb) - 1
            lo_s = "INT32_MIN" if fb == 31 else str(lo)
            hi_s = "INT32_MAX" if fb == 31 else str(hi)
            L += [
                "typedef struct {",
                "    int64_t acc;   /* EF: DC estimate with K extra fraction bits */",
                "    int64_t m;     /* no EF: DC estimate at data precision */",
                "} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                "#if @P@_EF",
                "    int64_t y = (int64_t)x - (s->acc >> @P@_K);",
                "#else",
                "    int64_t y = (int64_t)x - s->m;",
                "#endif",
                f"    y = y > {hi_s} ? {hi_s} : y < {lo_s} ? {lo_s} : y;",
                "#if @P@_EF",
                "    s->acc += y;                 /* exact integrator: nothing is lost */",
                "#else",
                "    s->m += y >> @P@_K;          /* drops the low K bits: dead band */",
                "#endif",
                f"    return ({T})y;",
                "}",
            ]
        else:
            L += [
                f"typedef struct {{ {T} m; }} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                f"    {T} y = x - s->m;",
                f"    s->m += y * {_flit(2.0 ** -self.k, fmt)};   /* 2^-K */",
                "    return y;",
                "}",
            ]
        return _c_finish(L, prefix)


# ═══════════════════════════════════════════════════════════════════════════
# 3. Linear-phase moving-average blocker
# ═══════════════════════════════════════════════════════════════════════════

class DCBMovingAverage(_DCBBase):
    """
    Linear-phase DC blocker (Lyons):

        y[n] = x[n−D] − MA_M^K(x)[n],   D = K·(M−1)/2

    MA_M^K is K cascaded M-sample moving averages.  The response is
    e^(−jωD)·(1 − P(ω)^K), P the Dirichlet kernel: exactly linear phase,
    gain exactly 1 at multiples of fs/M.  With M = fs/f_grid the grid
    fundamental and all its harmonics pass unchanged.

    Fixed point is exact: the sums are integers (CIC form, wrap-around is
    harmless) and the input is scaled by M^K before subtracting, so a
    constant input gives exactly 0.  D = K(M−1)/2 must be an integer:
    for even M use even K.

    Args:
        fs:  Sample rate [Hz].
        M:   Moving-average length [samples].
        K:   Number of cascaded averages (1–4; 2 is the usual choice).
    """
    kind = 'ma'

    def __init__(self, fs, M, K=2):
        super().__init__(fs)
        M, K = int(M), int(K)
        if M < 2:
            raise ValueError("M must be ≥ 2")
        if not 1 <= K <= 4:
            raise ValueError("K must be in 1..4")
        if (K * (M - 1)) % 2:
            raise ValueError(f"D = K(M−1)/2 = {K*(M-1)/2} is not an integer: "
                             "use an even K, or an odd M")
        self.M, self.K = M, K
        self.latency = K * (M - 1) // 2
        self.MK = M ** K

    def _resp(self, w, fmt):
        s2 = np.sin(w / 2)
        small = np.abs(s2) < 1e-15
        dirich = np.where(small, 1.0,
                          np.sin(self.M * w / 2) / (self.M * np.where(small, 1.0, s2)))
        return np.exp(-1j * w * self.latency) * (1 - dirich ** self.K)

    def settle_samples(self):
        return 2 * self.latency + self.M + 16

    def uses_ef(self, fmt):
        return False                     # fixed point is already exact

    def acc_bits(self, fmt):
        """Bits needed by M^K·x − sum (incl. sign)."""
        fb = _FB.get(fmt, 31)
        return fb + 1 + math.ceil(math.log2(self.MK)) + 1

    def _check_bits(self, fmt):
        if self.acc_bits(fmt) > 63:
            raise ValueError(f"M^K = {self.MK} needs {self.acc_bits(fmt)} bits "
                             f"with {fmt}: reduce M or K (max 63)")

    def _run(self, xs, fmt, ef):
        M, K, D = self.M, self.K, self.latency
        if fmt in _FB:
            self._check_bits(fmt)
            fb = _FB[fmt]
            x = np.asarray(xs, dtype=np.int64)
            v = x.copy()
            with np.errstate(over='ignore'):
                for _ in range(K):          # exact box sums (mod 2^64)
                    c = np.cumsum(v)
                    prev = np.zeros_like(c)
                    prev[M:] = c[:-M]
                    v = c - prev
                xd = np.zeros_like(x)
                xd[D:] = x[:len(x) - D]
                e = xd * self.MK - v
            out = []
            MK = self.MK
            pow2 = (MK & (MK - 1)) == 0
            sh = MK.bit_length() - 1
            lo, hi = -(1 << fb), (1 << fb) - 1
            for ei in e.tolist():
                if pow2:
                    y = (ei + (MK >> 1)) >> sh
                elif ei >= 0:
                    y = (ei + MK // 2) // MK
                else:
                    y = -((-ei + MK // 2) // MK)
                out.append(hi if y > hi else (lo if y < lo else y))
            return out
        r = _rounder(fmt)
        inv = r(1.0 / M)
        bufs = [[0.0] * M for _ in range(K)]
        sums = [0.0] * K
        dline = [0.0] * D
        ci = di = 0
        out = []
        for x in xs:
            v = x
            for k in range(K):
                b = bufs[k]
                old = b[ci]
                b[ci] = v
                sums[k] = r(r(sums[k] + v) - old)
                v = r(sums[k] * inv)
            ci += 1
            if ci == M:
                ci = 0
                for k in range(K):          # re-sum: no rounding drift
                    acc = 0.0
                    for bv in bufs[k]:
                        acc = r(acc + bv)
                    sums[k] = acc
            xd = dline[di]
            dline[di] = x
            di = di + 1 if di + 1 < D else 0
            out.append(r(xd - v))
        return out

    def describe(self, fmt='float64', ef=True):
        lines = [f"Moving-average DC blocker (linear phase)   M = {self.M}   K = {self.K}",
                 f"fs = {self.fs:g} Hz   fs/M = {self.fs/self.M:.6g} Hz  "
                 "(gain exactly 1 at its multiples)",
                 f"delay D = K(M−1)/2 = {self.latency} samples "
                 f"= {1e3*self.latency/self.fs:.4g} ms", "",
                 "y[n] = x[n−D] − MA^K(x)[n]      H = e^(−jωD)·(1 − P(ω)^K)"]
        if fmt in _FB:
            lines += [f"integer CIC sums, M^K = {self.MK}, {self.acc_bits(fmt)}-bit "
                      "accumulators: exact, constant input → 0"]
        else:
            lines += ["running sums, re-summed every M samples (no drift)"]
        mem = self.latency + self.K * self.M
        lines.append(f"state: {self.latency} delay + {self.K}×{self.M} sum samples "
                     f"({mem} words)")
        return lines

    def c_code(self, fmt='Q15', ef=True, prefix='dcb'):
        _check_fmt(fmt)
        T = _CTYPE[fmt]
        M, K, D = self.M, self.K, self.latency
        body = [f"Linear phase: y[n] = x[n-D] - MA_M^K(x)[n],  M = {M}, K = {K}, D = {D}",
                f"fs = {self.fs:g} Hz;  gain exactly 1 at multiples of fs/M = "
                f"{self.fs/M:.6g} Hz"]
        L = _c_banner("DC blocker — moving average", body, fmt, ef)
        L += ["#include <stdint.h>", "#include <string.h>", "",
              f"#define @P@_M  {M}", f"#define @P@_K  {K}", f"#define @P@_D  {D}", ""]
        if fmt in _FB:
            self._check_bits(fmt)
            fb = _FB[fmt]
            MK = self.MK
            lo, hi = -(1 << fb), (1 << fb) - 1
            lo_s = "INT32_MIN" if fb == 31 else str(lo)
            hi_s = "INT32_MAX" if fb == 31 else str(hi)
            pow2 = (MK & (MK - 1)) == 0
            L += [
                f"#define @P@_MK INT64_C({MK})   /* M^K */", "",
                "typedef struct {",
                f"    {T} dline[@P@_D];             /* x[n-D] */",
                "    uint32_t di;",
                "    uint64_t integ[@P@_K];          /* integrators (wrap-around is harmless) */",
                "    uint64_t comb[@P@_K][@P@_M];    /* comb delay lines */",
                "    uint32_t ci;",
                "} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                "    uint64_t v = (uint64_t)(int64_t)x;",
                "    int k;",
                "    for (k = 0; k < @P@_K; k++) {",
                "        s->integ[k] += v;",
                "        v = s->integ[k];",
                "    }",
                "    for (k = 0; k < @P@_K; k++) {",
                "        uint64_t old = s->comb[k][s->ci];",
                "        s->comb[k][s->ci] = v;",
                "        v -= old;",
                "    }",
                "    if (++s->ci == @P@_M) s->ci = 0;",
                "",
                f"    {T} xd = s->dline[s->di];",
                "    s->dline[s->di] = x;",
                "    if (++s->di == @P@_D) s->di = 0;",
                "",
                "    /* M^K * x[n-D] - sum: exact, and exactly 0 for a constant input */",
                "    int64_t e = (int64_t)((uint64_t)((int64_t)xd * @P@_MK) - v);",
            ]
            if pow2:
                sh = MK.bit_length() - 1
                L.append(f"    int64_t y = (e + (@P@_MK >> 1)) >> {sh};")
            else:
                L += ["    /* divide by M^K, rounding half away from zero (M^K is not a",
                      "       power of two: a power-of-two M avoids this division) */",
                      "    int64_t y = e >= 0 ? (e + @P@_MK / 2) / @P@_MK",
                      "                       : -((-e + @P@_MK / 2) / @P@_MK);"]
            L += [f"    y = y > {hi_s} ? {hi_s} : y < {lo_s} ? {lo_s} : y;",
                  f"    return ({T})y;", "}"]
        else:
            L += [
                "typedef struct {",
                f"    {T} dline[@P@_D];             /* x[n-D] */",
                "    uint32_t di;",
                f"    {T} buf[@P@_K][@P@_M];        /* moving-average windows */",
                f"    {T} sum[@P@_K];",
                "    uint32_t ci;",
                "} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                f"    {T} v = x;",
                "    int k, j;",
                "    for (k = 0; k < @P@_K; k++) {",
                f"        {T} old = s->buf[k][s->ci];",
                "        s->buf[k][s->ci] = v;",
                "        s->sum[k] = s->sum[k] + v - old;",
                f"        v = s->sum[k] * {_flit(1.0 / M, fmt)};   /* 1/M */",
                "    }",
                "    if (++s->ci == @P@_M) {",
                "        s->ci = 0;",
                "        for (k = 0; k < @P@_K; k++) {   /* re-sum: stops rounding drift */",
                f"            {T} acc = 0;",
                "            for (j = 0; j < @P@_M; j++)",
                "                acc += s->buf[k][j];",
                "            s->sum[k] = acc;",
                "        }",
                "    }",
                "",
                f"    {T} xd = s->dline[s->di];",
                "    s->dline[s->di] = x;",
                "    if (++s->di == @P@_D) s->di = 0;",
                "    return xd - v;",
                "}",
            ]
        return _c_finish(L, prefix)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Multirate blocker
# ═══════════════════════════════════════════════════════════════════════════

class DCBMultirate(_DCBBase):
    """
    DC estimated at a low rate and subtracted from the delayed input:

        x ─┬─ z⁻ᴰ ─────────────────────────────────────────(+)── y
           └─ [↓2 HB]ˢ ── Butterworth LP (f_c) ── [↑2 HB]ˢ ──(−)┘

    The half-band stages are pyhiir polyphase allpass filters; the low-pass
    is the allpass-form Butterworth (A0 + A1)/2 at fs/2ˢ.  D is the low
    path's group delay at DC, rounded.  Very low cutoffs become cheap and
    well conditioned, because the low-pass runs at fs/2ˢ.

    Aliasing: every half-band stage protects [0, fs/2ˢ/4] with
    ``rejection_db``; above that the low-pass itself must reject.  With
    ``stages=None`` the largest S where the low-pass gives ``rejection_db``
    at fs/2ˢ/4 is used.

    Args:
        fs:            Sample rate [Hz].
        f_c:           −3 dB frequency of the blocker [Hz] (the low-pass
                       cutoff ``f_lp`` is tuned to give it).
        lp_order:      Odd Butterworth order of the low-pass.
        stages:        Number of ↓2 stages S (None = auto).
        rejection_db:  Half-band stopband attenuation / alias target [dB].
    """
    kind = 'multirate'
    MAX_STAGES = 10

    def __init__(self, fs, f_c, lp_order=3, stages=None, rejection_db=80.0):
        super().__init__(fs)
        from .design import halfband
        lp_order = int(lp_order)
        if lp_order < 1 or lp_order % 2 == 0:
            raise ValueError("lp_order must be odd")
        if not 0 < f_c < fs / 2:
            raise ValueError(f"f_c must be in (0, fs/2) = (0, {fs/2:g}) Hz")
        self.f_c = float(f_c)
        self.lp_order = lp_order
        self.rejection_db = float(rejection_db)

        if stages is None or stages == 0:
            b_need = f_c * 10 ** (rejection_db / (20 * lp_order))
            S = 0
            while S < self.MAX_STAGES and fs / 2 ** (S + 1) >= 4 * b_need:
                S += 1
            if S == 0:
                raise ValueError(
                    f"No decimation possible: a Butterworth LP of order {lp_order} "
                    f"rejects {rejection_db:g} dB only above {b_need:.4g} Hz, "
                    f"which needs fs/2^S ≥ {4*b_need:.4g} Hz.  Raise the LP order, "
                    "lower the rejection, or set the stages by hand.")
        else:
            S = int(stages)
            if not 1 <= S <= self.MAX_STAGES:
                raise ValueError(f"stages must be in 1..{self.MAX_STAGES}")
        self.stages = S
        self.fs_low = fs / 2 ** S
        if not f_c < self.fs_low / 4:
            raise ValueError(f"f_c must be < fs/2^S/4 = {self.fs_low/4:.4g} Hz "
                             f"with S = {S} stages")
        band = self.fs_low / 4
        self.hb = []                       # per stage: (coefs, branch0, branch1)
        for i in range(S):
            fs_i = fs / 2 ** i
            c = np.asarray(halfband(fs_i, band, attenuation_db=rejection_db), float)
            self.hb.append((c, [(v,) for v in c[0::2]], [(v,) for v in c[1::2]]))

        # The blocker is x − LP, so its −3 dB point is not the LP cutoff:
        # tune the LP cutoff until the blocker is −3 dB at f_c.
        self.f_lp = f_c
        for _ in range(8):
            self._set_lp(self.f_lp)
            got = self.f3db()
            if got is None or abs(got / f_c - 1) < 1e-4:
                break
            self.f_lp = min(self.f_lp * f_c / got, self.fs_low / 4)

    def _set_lp(self, f_lp):
        from .design import crossover
        self.lp0, self.lp1 = crossover(self.fs_low, f_lp, n=self.lp_order)
        w0 = 2 * np.pi * min(f_lp, self.fs_low / 4) * 1e-4 / self.fs
        self.gd0 = float(-np.angle(self._low_resp(np.array([w0]), 'float64'))[0] / w0)
        self.latency = int(round(self.gd0))

    def _low_resp(self, w, fmt):
        w = np.asarray(w, dtype=float)
        L = (_branch_resp(self.lp0, w * 2 ** self.stages, fmt)
             + _branch_resp(self.lp1, w * 2 ** self.stages, fmt)) / 2
        for i, (_, b0, b1) in enumerate(self.hb):
            wi = w * 2 ** i
            h = (_branch_resp(b0, 2 * wi, fmt)
                 + np.exp(-1j * wi) * _branch_resp(b1, 2 * wi, fmt)) / 2
            L = L * h * h
        return L

    def _resp(self, w, fmt):
        return np.exp(-1j * w * self.latency) - self._low_resp(w, fmt)

    def alias_rejection_db(self):
        """Estimated rejection of components aliased into the low band."""
        lp = (_branch_resp(self.lp0, [np.pi / 2]) + _branch_resp(self.lp1, [np.pi / 2])) / 2
        lp_db = -20 * np.log10(abs(lp[0]) + 1e-300)
        return float(min(self.rejection_db, lp_db))

    def settle_samples(self):
        tau = self.fs / (2 * np.pi * self.f_lp * np.sin(np.pi / (2 * self.lp_order)))
        return int(12 * tau) + 2 * self.latency + 2 ** self.stages * 8

    def _run(self, xs, fmt, ef):
        S, D = self.stages, self.latency
        fixed = fmt in _FB
        dec = [(_make_secs(b0, fmt, ef), _make_secs(b1, fmt, ef)) for _, b0, b1 in self.hb]
        itp = [(_make_secs(b0, fmt, ef), _make_secs(b1, fmt, ef)) for _, b0, b1 in self.hb]
        lp0 = _make_secs(self.lp0, fmt, ef)
        lp1 = _make_secs(self.lp1, fmt, ef)
        if fixed:
            fb = _FB[fmt]
            zero = 0
            half = lambda a, b: _half(a + b)
        else:
            r = _rounder(fmt)
            zero = 0.0
            half = lambda a, b: r(r(a + b) * 0.5)
        ph = [0] * S
        odd = [zero] * S
        dline = [zero] * D
        fifo = [zero] * (1 << S)
        di = fi = 0
        out = []
        for x in xs:
            xin = _to31(x, fb) if fixed else x
            v = xin
            produced = True
            for i in range(S):
                if ph[i]:
                    odd[i] = v
                    ph[i] = 0
                    produced = False
                    break
                ph[i] = 1
                a0, a1 = dec[i]
                v = half(_run_chain(a0, v), _run_chain(a1, odd[i]))
            if produced:
                v = half(_run_chain(lp0, v), _run_chain(lp1, v))
                buf = [v]
                for i in reversed(range(S)):
                    a0, a1 = itp[i]
                    nb = []
                    for u in buf:
                        nb.append(_run_chain(a0, u))
                        nb.append(_run_chain(a1, u))
                    buf = nb
                fifo = buf
                fi = 0
            lo = fifo[fi]
            fi += 1
            if D:
                xd = dline[di]
                dline[di] = xin
                di = di + 1 if di + 1 < D else 0
            else:
                xd = xin
            if fixed:
                out.append(_from31(_sat32(xd - lo), fb))
            else:
                out.append(r(xd - lo))
        return out

    def describe(self, fmt='float64', ef=True):
        S = self.stages
        lines = [f"Multirate DC blocker   S = {S} stages (÷{2**S})   "
                 f"low rate = {self.fs_low:.6g} Hz",
                 f"fs = {self.fs:g} Hz   f_c = {self.f_c:g} Hz  (−3 dB of the blocker)",
                 f"LP: Butterworth N = {self.lp_order}, cutoff {self.f_lp:.6g} Hz "
                 "at the low rate",
                 f"delay D = {self.latency} samples (low-path group delay at DC "
                 f"{self.gd0:.3f})",
                 f"alias rejection ≈ {self.alias_rejection_db():.1f} dB", "",
                 "y[n] = x[n−D] − interp(LP(decim(x)))[n]", ""]
        for i, (c, b0, b1) in enumerate(self.hb):
            fi = self.fs / 2 ** i
            lines.append(f"half-band {i}: {fi:.6g} → {fi/2:.6g} Hz, {len(c)} coefs: "
                         + ", ".join(f"{v:.10f}" for v in c))
            if fmt in _FB:
                lines.append("    Q31: " + ", ".join(str(_q(v, 31)) for v in c))
        lines.append("")
        for name, secs in (("LP A0", self.lp0), ("LP A1", self.lp1)):
            lines.append(f"{name}(z):" + ("  1  (identity)" if not secs else ""))
            for k, sec in enumerate(secs):
                lines.append("  " + _sec_text(k, sec, fmt))
        lines.append(f"state: {self.latency}-sample delay line + {2**S}-sample FIFO")
        return lines

    def c_code(self, fmt='Q15', ef=True, prefix='dcb'):
        _check_fmt(fmt)
        T = _CTYPE[fmt]
        fixed = fmt in _FB
        R = "int32_t" if fixed else T
        S, D = self.stages, self.latency
        N = 1 << S
        body = [f"x - interp(LP(decim(x))):  {S} half-band stages (/{N}), "
                f"Butterworth LP N = {self.lp_order},",
                f"LP cutoff {self.f_lp:.6g} Hz at fs/{N} = {self.fs_low:.6g} Hz;  "
                f"blocker -3 dB at {self.f_c:g} Hz;  direct-path delay D = {D}",
                "Processing is per sample; every 2^S-th sample also runs the low",
                "rate and the interpolators (burst)."]
        L = _c_banner("DC blocker — multirate", body, fmt, ef)
        L += _c_common(fmt, ef, with_ap=True)
        L += [f"#define @P@_D     {D}", f"#define @P@_FIFO  {N}", ""]

        def lit(v):
            return f"{_q(v, 31)}" if fixed else _flit(v, fmt)

        for i, (_, b0, b1) in enumerate(self.hb):
            for tag, br in (("a", b0), ("b", b1)):
                if br:
                    vals = ", ".join(lit(sec[0]) for sec in br)
                    L.append(f"static const {R} @p@_hb{i}{tag}[{len(br)}] = {{ {vals} }};")
        L += ["", "typedef struct {"]
        for i, (_, b0, b1) in enumerate(self.hb):
            f_in = self.fs / 2 ** i
            L.append(f"    /* half-band {i}: {f_in:.6g} <-> {f_in/2:.6g} Hz */")
            for tag, br in (("a", b0), ("b", b1)):
                if br:
                    L.append(f"    @p@_ap1_t d{i}{tag}[{len(br)}], i{i}{tag}[{len(br)}];")
            L.append(f"    {R} d{i}odd;  uint8_t d{i}ph;")
        L.append("    /* low-pass at the low rate */")
        for tag, secs in (("a", self.lp0), ("b", self.lp1)):
            for k, sec in enumerate(secs):
                L.append(f"    @p@_ap{len(sec)}_t lp{tag}{k};")
        if D:
            L.append(f"    {R} dline[@P@_D];  uint32_t di;")
        L += [f"    {R} fifo[@P@_FIFO], scratch[@P@_FIFO];  uint32_t fi;",
              "} @p@_state_t;", "",
              "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
              f"static inline {T} @p@_process(@p@_state_t *s, {T} xin)", "{"]
        L.append("    int32_t x = @p@_in(xin);" if fixed else f"    {T} x = xin;")
        L += [f"    {R} v = x;", "    do {"]

        def chain(state, coefs, n, arg):
            return f"@p@_chain(s->{state}, @p@_{coefs}, {n}, {arg})" if n else arg

        def halfsum(a, b):
            return (f"@p@_half((int64_t){a} + {b})" if fixed
                    else f"({a} + {b}) * {_flit(0.5, fmt)}")

        for i, (_, b0, b1) in enumerate(self.hb):
            L += [f"        /* decimator {i} */",
                  f"        if (s->d{i}ph) {{ s->d{i}odd = v; s->d{i}ph = 0; break; }}",
                  f"        s->d{i}ph = 1;",
                  f"        v = {halfsum(chain(f'd{i}a', f'hb{i}a', len(b0), 'v'), chain(f'd{i}b', f'hb{i}b', len(b1), f's->d{i}odd'))};"]
        L += ["        /* low-pass at the low rate */", "        {",
              f"            {R} a = v, b = v;"]
        for tag, var, secs in (("a", "a", self.lp0), ("b", "b", self.lp1)):
            for k, sec in enumerate(secs):
                L.append("            " + _c_sec_call(f"lp{tag}{k}", sec, var, fmt))
        L += [f"            v = {halfsum('a', 'b')};", "        }",
              "        /* interpolators: 1 low-rate sample -> FIFO of 2^S samples */",
              "        {",
              "            int j;"]
        # ping-pong so that the last stage writes into fifo
        bufs = ("fifo", "scratch") if S % 2 == 0 else ("scratch", "fifo")
        src = bufs[0]
        L.append(f"            s->{src}[0] = v;")
        n = 1
        for i in reversed(range(S)):
            _, b0, b1 = self.hb[i]
            dst = "scratch" if src == "fifo" else "fifo"
            L += [f"            for (j = 0; j < {n}; j++) {{   /* interpolator {i} */",
                  f"                {R} u = s->{src}[j];",
                  f"                s->{dst}[2 * j]     = {chain(f'i{i}a', f'hb{i}a', len(b0), 'u')};",
                  f"                s->{dst}[2 * j + 1] = {chain(f'i{i}b', f'hb{i}b', len(b1), 'u')};",
                  "            }"]
            src = dst
            n *= 2
        L += ["        }", "        s->fi = 0;", "    } while (0);", ""]
        if D:
            L += [f"    {R} xd = s->dline[s->di];",
                  "    s->dline[s->di] = x;",
                  "    if (++s->di == @P@_D) s->di = 0;"]
        else:
            L.append(f"    {R} xd = x;")
        L.append(f"    {R} lo = s->fifo[s->fi++];")
        if fixed:
            L.append("    return @p@_out(@p@_sat32((int64_t)xd - lo));")
        else:
            L.append("    return xd - lo;")
        L.append("}")
        return _c_finish(L, prefix)


# ═══════════════════════════════════════════════════════════════════════════
# Step test
# ═══════════════════════════════════════════════════════════════════════════

MAX_SIM = 1 << 16


def step_test(design, fmt='float64', ef=True, amplitude=0.5, n=None):
    """
    Feed a step of ``amplitude`` through the float64 reference and the
    implementation in ``fmt``.

    Returns a dict with x, ref, impl (float arrays), the residual DC offset
    and the error RMS over the last quarter (after settling), in LSB for Q
    formats and in absolute units for float formats, and whether the
    simulation was long enough to settle.
    """
    need = design.settle_samples()
    if n is None:
        n = int(min(MAX_SIM, max(2048, need * 4 // 3 + 256)))
    x = np.full(n, float(amplitude))
    ref = design.simulate(x, 'float64')
    impl = ref if fmt == 'float64' else design.simulate(x, fmt, ef)
    tail = slice(3 * n // 4, n)
    err = impl - ref
    unit = lsb(fmt) if fmt in _FB else 1.0
    return dict(x=x, ref=ref, impl=impl, n=n, settled=need <= 3 * n // 4,
                dc=float(np.mean(impl[tail])) / unit,
                dc_err=float(np.mean(err[tail])) / unit,
                rms=float(np.sqrt(np.mean(err[tail] ** 2))) / unit,
                unit=('LSB' if fmt in _FB else ''))

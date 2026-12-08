"""
fixedpoint.py — implementation model, number formats, allpass sections and
C code helpers for the pyhiir structures that generate C (dcblock, lphp).

Internal module: most names keep a leading underscore on purpose.  The public
part is ``Impl`` (how a filter is implemented), ``as_impl`` and the format
helpers ``quantize`` / ``dequantize`` / ``lsb``.

Allpass sections are tuples of denominator coefficients after the leading 1:

    (c1,)     →  (c1 + z⁻¹) / (1 + c1·z⁻¹)
    (c1, c2)  →  (c2 + c1·z⁻¹ + z⁻²) / (1 + c1·z⁻¹ + c2·z⁻²)

Fixed-point sections (Direct Form I, products expanded):

    1st order   acc = c·x − c·y1                         y = sat(R(acc) + x1)
    2nd order   acc = c2·x − c2·y2 + 2ᵏ·(c1·x1 − c1·y1)    y = sat(R(acc) + x2)

R is the rounding shift.  Coefficient formats (fraction bits) are chosen per
datapath so that the accumulator can never overflow; the only overflow left
is the section output, which saturates:

    datapath   1st order c   2nd order c1   2nd order c2   k
    D32        Q1.31         Q3.29          Q3.29          0
    D32x16     Q1.15         Q2.14          Q1.15          1
    D16        Q1.15         Q3.13          Q3.13          0
"""
from dataclasses import dataclass, asdict
import numpy as np

FORMATS = ('float64', 'float32', 'Q31', 'Q15', 'Q7')
DATAPATHS = ('D32', 'D32x16', 'D16', 'F32', 'F64')
ROUNDINGS = ('ef', 'floor', 'nearest', 'zero')
_FB = {'Q31': 31, 'Q15': 15, 'Q7': 7}
_CTYPE = {'float64': 'double', 'float32': 'float',
          'Q31': 'int32_t', 'Q15': 'int16_t', 'Q7': 'int8_t'}
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
# state bits, coefficient bits, accumulator bits
_DP_BITS = {'D32': (32, 32, 64), 'D32x16': (32, 16, 64), 'D16': (16, 16, 32)}
DATAPATH_TEXT = {
    'D32': '32-bit state × 32-bit coefficients, 64-bit accumulator',
    'D32x16': '32-bit state × 16-bit coefficients (two 16×16 products), 64-bit accumulator',
    'D16': '16-bit state × 16-bit coefficients, 32-bit accumulator',
    'F32': 'single-precision float',
    'F64': 'double-precision float',
}
ROUNDING_TEXT = {
    'ef': 'error feedback (floor, dropped bits kept for the next sample)',
    'floor': 'floor (arithmetic shift)',
    'nearest': 'round to nearest (add half, shift)',
    'zero': 'truncate toward zero (magnitude truncation)',
}


def _check_fmt(fmt):
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")


# ═══════════════════════════════════════════════════════════════════════════
# Implementation model
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Impl:
    """
    How a filter is implemented.

    Args:
        data:      I/O word format: 'Q31', 'Q15', 'Q7', 'float32', 'float64'.
        datapath:  'D32', 'D32x16', 'D16' (integer, for Q data) or 'F32' /
                   'F64' (float, for float data).  Default: D32 for Q data.
        guard:     Guard bits above the full-scale input in the state word
                   (the state is Q(g+1).(W−1−g)), or 'auto' to take them from
                   the worst-case gain analysis.
        rounding:  'ef' (error feedback), 'floor', 'nearest' or 'zero'.
        saturate:  False wraps instead (Python model only, for analysis).
    """
    data: str = 'Q15'
    datapath: str = ''
    guard: object = 0
    rounding: str = 'ef'
    saturate: bool = True

    def __post_init__(self):
        _check_fmt(self.data)
        if self.data in _FB:
            dp = self.datapath or 'D32'
            if dp not in _DP_BITS:
                raise ValueError(f"{self.data} data needs an integer datapath "
                                 f"(D32, D32x16, D16), got {dp!r}")
            if dp == 'D16' and self.data == 'Q31':
                raise ValueError("the D16 datapath takes Q15 or Q7 data")
            if self.rounding not in ROUNDINGS:
                raise ValueError(f"rounding must be one of {ROUNDINGS}")
            g = self.guard
            if g != 'auto':
                g = int(g)
                if not 0 <= g <= _DP_BITS[dp][0] - 8:
                    raise ValueError(f"guard bits must be in 0..{_DP_BITS[dp][0] - 8}")
            object.__setattr__(self, 'guard', g)
        else:
            dp = 'F32' if self.data == 'float32' else 'F64'
            if self.datapath not in ('', dp):
                raise ValueError(f"{self.data} data uses the {dp} datapath")
            object.__setattr__(self, 'guard', 0)
            object.__setattr__(self, 'rounding', 'nearest')
        object.__setattr__(self, 'datapath', dp)
        object.__setattr__(self, 'saturate', bool(self.saturate))

    # ── derived properties ───────────────────────────────────────────────
    @property
    def fixed(self):
        return self.data in _FB

    @property
    def fb(self):
        """Fractional bits of the data words."""
        return _FB[self.data]

    @property
    def W(self):
        """State word bits."""
        return _DP_BITS[self.datapath][0]

    @property
    def C(self):
        """Coefficient word bits."""
        return _DP_BITS[self.datapath][1]

    @property
    def A(self):
        """Accumulator bits."""
        return _DP_BITS[self.datapath][2]

    @property
    def F(self):
        """Fractional bits of the state word."""
        return self.W - 1 - self.guard

    @property
    def ef(self):
        return self.fixed and self.rounding == 'ef'

    @property
    def ctype(self):
        return _CTYPE[self.data]

    def label(self):
        if not self.fixed:
            return self.data
        g = self.guard
        return f"{self.data} · {self.datapath} · {g} guard bit{'s' if g != 1 else ''} · {self.rounding}"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in ('data', 'datapath', 'guard', 'rounding', 'saturate')
                      if k in d})


_IMPL_METHODS = ('simulate', 'simulate_raw', 'simulate_outputs', 'simulate_raw_outputs',
                 'step_test', 'c_code', 'freq_response', 'freq_response_outputs', 'f3db',
                 'peak_gain_db', 'stopband_db', 'describe', 'resolve')


def accept_fmt(fn):
    """Accept the pre-Impl keyword ``fmt=`` for ``impl=`` (deprecated)."""
    import functools
    import warnings

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        if 'fmt' in kw:
            warnings.warn("fmt= is deprecated: pass impl= (a format string or an Impl)",
                          DeprecationWarning, stacklevel=2)
            kw['impl'] = kw.pop('fmt')
        return fn(*args, **kw)
    wrapper._accepts_fmt = True
    return wrapper


def accept_fmt_methods(cls):
    """Class decorator: accept_fmt on every public method taking an impl."""
    for name in _IMPL_METHODS:
        f = getattr(cls, name, None)
        if callable(f) and not getattr(f, '_accepts_fmt', False):
            setattr(cls, name, accept_fmt(f))
    return cls


def as_impl(impl='float64', ef=None):
    """Impl from an Impl, a dict, or a legacy format string (+ ``ef``)."""
    if isinstance(impl, Impl):
        return impl
    if isinstance(impl, dict):
        return Impl.from_dict(impl)
    _check_fmt(impl)
    if impl in _FB:
        return Impl(impl, 'D32', 0, 'ef' if (ef is None or ef) else 'floor')
    return Impl(impl)


# ═══════════════════════════════════════════════════════════════════════════
# Number formats
# ═══════════════════════════════════════════════════════════════════════════

def is_fixed(fmt):
    """True for the Q formats (or a fixed-point Impl)."""
    if isinstance(fmt, Impl):
        return fmt.fixed
    _check_fmt(fmt)
    return fmt in _FB


def _data(fmt):
    return fmt.data if isinstance(fmt, Impl) else fmt


def lsb(fmt):
    """Value of one LSB of a fixed-point data format."""
    return 2.0 ** -_FB[_data(fmt)]


def quantize(x, fmt):
    """Float signal in [−1, 1) → data words of ``fmt`` (round, saturate)."""
    fmt = _data(fmt)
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
    fmt = _data(fmt)
    _check_fmt(fmt)
    if fmt in _FB:
        return np.asarray(xq, dtype=float) * 2.0 ** -_FB[fmt]
    return np.asarray(xq, dtype=float)


def _rounder(fmt):
    """Rounding after every float operation: models C float / double."""
    if _data(fmt) == 'float32':
        f32 = np.float32
        return lambda v: float(f32(v))
    return float


def _rshr_even(v, sh):
    """v / 2^sh rounded half to even (Python int or int64 array)."""
    if sh <= 0:
        return v << -sh if sh else v
    q = v >> sh
    r = v & ((1 << sh) - 1)
    h = 1 << (sh - 1)
    if isinstance(q, np.ndarray):
        return q + ((r > h) | ((r == h) & ((q & 1) == 1))).astype(np.int64)
    if r > h or (r == h and q & 1):
        q += 1
    return q


def _half(v):
    """v / 2 rounded half to even, saturated to int32 (legacy helper)."""
    q = _rshr_even(v, 1)
    return _I32_MAX if q > _I32_MAX else (_I32_MIN if q < _I32_MIN else q)


def _sat32(v):
    return _I32_MAX if v > _I32_MAX else (_I32_MIN if v < _I32_MIN else v)


# ═══════════════════════════════════════════════════════════════════════════
# Coefficients
# ═══════════════════════════════════════════════════════════════════════════

_DP_FRACS = {'D32': ((31,), (29, 29)), 'D32x16': ((15,), (14, 15)),
             'D16': ((15,), (13, 13))}


def _coef_fracs(sec, spec):
    """Fraction bits of each coefficient of a section.  ``spec`` is a
    datapath name or an int number of coefficient bits C (then c and c2 are
    Q1.(C−1) and c1 is Q2.(C−2))."""
    if isinstance(spec, str):
        return _DP_FRACS[spec][len(sec) - 1]
    C = int(spec)
    return (C - 1,) if len(sec) == 1 else (C - 2, C - 1)


def _coef_frac(sec, spec):
    """Accumulator fraction bits of a section (that of c, or c2)."""
    return _coef_fracs(sec, spec)[-1]


def _spec_bits(spec):
    """Coefficient word bits of a datapath name or an int."""
    return _DP_BITS[spec][1] if isinstance(spec, str) else int(spec)


def _q(c, frac, C=32):
    """Coefficient → integer with ``frac`` fractional bits (C-bit range)."""
    v = int(round(float(c) * (1 << frac)))
    lo, hi = -(1 << (C - 1)), (1 << (C - 1)) - 1
    return max(lo, min(hi, v))


def _sec_q(sec, spec):
    """Integer coefficients of a section for a datapath name or bit count."""
    C = _spec_bits(spec)
    return tuple(_q(c, f, C) for c, f in zip(sec, _coef_fracs(sec, spec)))


def _coef_spec(spec):
    """Normalise a coefficient spec: Impl / format string / int (coef bits)
    → 'float64' / 'float32' / a datapath name / an int."""
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        return int(spec)
    if spec is None:
        return 'float64'
    imp = as_impl(spec)
    if imp.fixed:
        return imp.datapath
    return imp.data


def _coef_values(sec, spec='float64'):
    """Coefficient values as an implementation sees them.  ``spec`` is an
    Impl, a format string, or an int number of coefficient bits."""
    spec = _coef_spec(spec)
    if isinstance(spec, int) or spec in _DP_FRACS:
        return tuple(v / (1 << f) for v, f in zip(_sec_q(sec, spec), _coef_fracs(sec, spec)))
    if spec == 'float32':
        return tuple(float(np.float32(c)) for c in sec)
    return tuple(float(c) for c in sec)


def _sec_resp(sec, z1):
    with np.errstate(divide='ignore', invalid='ignore'):
        if len(sec) == 1:
            (c1,) = sec
            return (c1 + z1) / (1 + c1 * z1)
        c1, c2 = sec
        z2 = z1 * z1
        return (c2 + c1 * z1 + z2) / (1 + c1 * z1 + c2 * z2)


def _branch_resp(secs, w, spec='float64'):
    """Response of a chain of sections at normalised frequencies w [rad]."""
    z1 = np.exp(-1j * np.asarray(w, dtype=float))
    h = np.ones_like(z1)
    for sec in secs:
        h = h * _sec_resp(_coef_values(sec, spec), z1)
    return h


def _sec_ba(sec):
    """(b, a) of an allpass section."""
    if len(sec) == 1:
        return np.array([sec[0], 1.0]), np.array([1.0, sec[0]])
    c1, c2 = sec
    return np.array([c2, c1, 1.0]), np.array([1.0, c1, c2])


def _sec_radius(sec):
    if len(sec) == 1:
        return abs(sec[0])
    c1, c2 = sec
    return float(np.max(np.abs(np.roots([1.0, c1, c2]))))


# ═══════════════════════════════════════════════════════════════════════════
# Fixed-point sections (Python ints, or int64 numpy arrays for batches)
# ═══════════════════════════════════════════════════════════════════════════

_MODE = {'floor': 0, 'nearest': 1, 'zero': 2, 'ef': 3}


class _Sat:
    """Saturation (or wrap) to a signed W-bit range, with a counter."""
    __slots__ = ('lo', 'hi', 'W', 'saturate', 'vec', 'count')

    def __init__(self, W, saturate=True, vec=False):
        self.W, self.saturate, self.vec = W, saturate, vec
        self.lo, self.hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
        self.count = 0

    def __call__(self, v):
        lo, hi = self.lo, self.hi
        if self.vec:
            bad = (v > hi) | (v < lo)
            n = int(np.count_nonzero(bad))
            if n:
                self.count += n
                if self.saturate:
                    return np.clip(v, lo, hi)
                return ((v - lo) & ((1 << self.W) - 1)) + lo
            return v
        if v > hi or v < lo:
            self.count += 1
            if self.saturate:
                return hi if v > hi else lo
            return ((v - lo) & ((1 << self.W) - 1)) + lo
        return v


class _AP1Int:
    __slots__ = ('c', 'F', 'mode', 'half', 'mask', 'sat', 'vec', 'x1', 'y1', 'err', 'name')

    def __init__(self, c, F, sat, mode, vec=False, name=''):
        self.c, self.F, self.sat, self.mode, self.vec = c, F, sat, _MODE[mode], vec
        self.half, self.mask = 1 << (F - 1), (1 << F) - 1
        self.name = name
        self.reset(0)

    def reset(self, v=0):
        self.x1 = self.y1 = v
        self.err = 0 * v if self.vec else 0

    def state(self):
        return [self.x1, self.y1, self.err]

    def step(self, x):
        c = self.c
        acc = c * x - c * self.y1
        m = self.mode
        if m == 3:
            acc = acc + self.err
            q = acc >> self.F
            self.err = acc & self.mask
        elif m == 0:
            q = acc >> self.F
        elif m == 1:
            q = (acc + self.half) >> self.F
        elif self.vec:
            q = np.where(acc < 0, -((-acc) >> self.F), acc >> self.F)
        else:
            q = acc >> self.F if acc >= 0 else -((-acc) >> self.F)
        y = self.sat(q + self.x1)
        self.x1 = x
        self.y1 = y
        return y


class _AP2Int:
    __slots__ = ('c1', 'c2', 'k1', 'F', 'mode', 'half', 'mask', 'sat', 'vec',
                 'x1', 'x2', 'y1', 'y2', 'err', 'name')

    def __init__(self, c1, c2, F, sat, mode, vec=False, name='', k1=0):
        self.c1, self.c2, self.F, self.sat, self.mode = c1, c2, F, sat, _MODE[mode]
        self.k1 = k1
        self.vec = vec
        self.half, self.mask = 1 << (F - 1), (1 << F) - 1
        self.name = name
        self.reset(0)

    def reset(self, v=0):
        self.x1 = self.x2 = self.y1 = self.y2 = v
        self.err = 0 * v if self.vec else 0

    def state(self):
        return [self.x1, self.x2, self.y1, self.y2, self.err]

    def step(self, x):
        c1, c2 = self.c1, self.c2
        acc = c2 * x - c2 * self.y2 + ((c1 * self.x1 - c1 * self.y1) << self.k1)
        m = self.mode
        if m == 3:
            acc = acc + self.err
            q = acc >> self.F
            self.err = acc & self.mask
        elif m == 0:
            q = acc >> self.F
        elif m == 1:
            q = (acc + self.half) >> self.F
        elif self.vec:
            q = np.where(acc < 0, -((-acc) >> self.F), acc >> self.F)
        else:
            q = acc >> self.F if acc >= 0 else -((-acc) >> self.F)
        y = self.sat(q + self.x2)
        self.x2 = self.x1
        self.x1 = x
        self.y2 = self.y1
        self.y1 = y
        return y


class _AP1Flt:
    __slots__ = ('c', 'r', 'x1', 'y1', 'name')

    def __init__(self, c, r, name=''):
        self.c, self.r, self.name = r(c), r, name
        self.reset(0.0)

    def reset(self, v=0.0):
        self.x1 = self.y1 = v

    def state(self):
        return [self.x1, self.y1]

    def step(self, x):
        r = self.r
        y = r(r(self.c * r(x - self.y1)) + self.x1)
        self.x1 = x
        self.y1 = y
        return y


class _AP2Flt:
    __slots__ = ('c1', 'c2', 'r', 'x1', 'x2', 'y1', 'y2', 'name')

    def __init__(self, c1, c2, r, name=''):
        self.c1, self.c2, self.r, self.name = r(c1), r(c2), r, name
        self.reset(0.0)

    def reset(self, v=0.0):
        self.x1 = self.x2 = self.y1 = self.y2 = v

    def state(self):
        return [self.x1, self.x2, self.y1, self.y2]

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


def _make_secs(secs, impl, ef=None, vec=False, name='', sat=None):
    """Section objects for ``impl`` (an Impl, or a legacy format + ef)."""
    impl = as_impl(impl, ef)
    out = []
    if impl.fixed:
        if sat is None:
            sat = _Sat(impl.W, impl.saturate, vec)
        dp = impl.datapath
        for k, sec in enumerate(secs):
            q = _sec_q(sec, dp)
            fr = _coef_fracs(sec, dp)
            nm = f"{name}[{k}]"
            if len(sec) == 1:
                out.append(_AP1Int(q[0], fr[0], sat, impl.rounding, vec, nm))
            else:
                out.append(_AP2Int(q[0], q[1], fr[1], sat, impl.rounding, vec, nm,
                                   k1=fr[1] - fr[0]))
    else:
        r = _rounder(impl)
        for k, sec in enumerate(secs):
            nm = f"{name}[{k}]"
            out.append(_AP1Flt(sec[0], r, nm) if len(sec) == 1
                       else _AP2Flt(sec[0], sec[1], r, nm))
    return out


def _run_chain(secs, x):
    for s in secs:
        x = s.step(x)
    return x


class _Conv:
    """Data words ↔ state words, the half sum, and the saturation counters."""

    def __init__(self, impl, vec=False):
        self.impl, self.vec = impl, vec
        self.fixed = impl.fixed
        if impl.fixed:
            self.F, self.fb = impl.F, impl.fb
            self.state_sat = _Sat(impl.W, impl.saturate, vec)
            self.out_sat = _Sat(impl.fb + 1, True, vec)
        else:
            self.r = _rounder(impl)

    def to_state(self, x):
        if not self.fixed:
            return x
        sh = self.F - self.fb
        if sh >= 0:
            return x << sh
        return _rshr_even(x, -sh)

    def out(self, v, e=0):
        """State-domain value v (scaled by 2^e) → data word, rounded half to
        even and saturated."""
        if not self.fixed:
            return self.r(v * 0.5) if e else v
        return self.out_sat(_rshr_even(v, self.F + e - self.fb))

    def half(self, v):
        """(a + b) / 2 in the state domain (decimator outputs)."""
        if not self.fixed:
            r = self.r
            return r(r(v) * 0.5)
        return self.state_sat(_rshr_even(v, 1))

    def steady(self, x0):
        """State value of a constant data input x0 (for init_steady)."""
        return self.to_state(x0)


# ═══════════════════════════════════════════════════════════════════════════
# C code helpers
# ═══════════════════════════════════════════════════════════════════════════

def _flit(v, fmt):
    """C literal for a float coefficient."""
    if _data(fmt) == 'float32':
        s = format(float(np.float32(v)), '.9g')
        suf = 'f'
    else:
        s = format(float(v), '.17g')
        suf = ''
    if not any(ch in s for ch in '.en'):
        s += '.0'
    return s + suf


def _ilit(v, bits):
    """C integer literal of a value that needs ``bits`` bits (16-bit int safe)."""
    v = int(v)
    if bits > 32:
        if v == -(1 << 63):
            return "INT64_MIN"
        return f"INT64_C({v})"
    if bits > 16 or not -32768 <= v <= 32767:
        if v == -(1 << 31):
            return "INT32_MIN"
        return f"INT32_C({v})"
    return str(v)


def _c_types(impl):
    """C type names: state, coefficient, accumulator, wide (state sums)."""
    if not impl.fixed:
        T = impl.ctype
        return T, T, T, T
    return {'D32': ('int32_t', 'int32_t', 'int64_t', 'int64_t'),
            'D32x16': ('int32_t', 'int16_t', 'int64_t', 'int64_t'),
            'D16': ('int16_t', 'int16_t', 'int32_t', 'int32_t')}[impl.datapath]


def _c_round(impl, F, indent="    "):
    """C lines computing q (rounded acc >> F) for impl.rounding."""
    A = 64 if impl.A == 64 else 32
    r = impl.rounding
    if r == 'ef':
        return [f"{indent}acc += s->err;",
                f"{indent}q = acc >> {F};",
                f"{indent}s->err = acc & {_ilit((1 << F) - 1, A)};   /* bits dropped by >> {F} */"]
    if r == 'floor':
        return [f"{indent}q = acc >> {F};"]
    if r == 'nearest':
        return [f"{indent}q = (acc + {_ilit(1 << (F - 1), A)}) >> {F};"]
    return [f"{indent}q = acc < 0 ? -((-acc) >> {F}) : acc >> {F};   /* toward zero */"]


def _c_shift_out(impl, sh, src, T, lo, hi, indent="    "):
    """Lines that round src (wide) right by sh (half to even), saturate and
    return it as T."""
    W = 'int64_t' if impl.A == 64 else 'int32_t'
    bits = 64 if impl.A == 64 else 32
    lo_s, hi_s = _ilit(lo, 32), _ilit(hi, 32)
    if sh > 0:
        return [f"{indent}{W} q = {src} >> {sh}, r = {src} & {_ilit((1 << sh) - 1, bits)};",
                f"{indent}q += (r > {_ilit(1 << (sh - 1), bits)}) | "
                f"((r == {_ilit(1 << (sh - 1), bits)}) & (q & 1));   /* half to even */",
                f"{indent}return ({T})(q > {hi_s} ? {hi_s} : q < {lo_s} ? {lo_s} : q);"]
    if sh < 0:
        return [f"{indent}int64_t q = (int64_t){src} * {_ilit(1 << -sh, 64)};",
                f"{indent}return ({T})(q > {hi_s} ? {hi_s} : q < {lo_s} ? {lo_s} : q);"]
    return [f"{indent}return ({T})({src} > {hi_s} ? {hi_s} : {src} < {lo_s} ? {lo_s} : {src});"]


def _c_common(impl, ef=None, with_ap=True):
    """Includes, number-format helpers and (optionally) allpass sections."""
    impl = as_impl(impl, ef)
    T = impl.ctype
    out = ["#include <stdint.h>", "#include <string.h>", ""]
    if not impl.fixed:
        if with_ap:
            out += _c_float_sections(impl)
        return out
    S, Cc, A, Wd = _c_types(impl)
    W, F, fb, g = impl.W, impl.F, impl.fb, impl.guard
    smin, smax = -(1 << (W - 1)), (1 << (W - 1)) - 1
    out += [
        f"/* Data {impl.data} ({T}).  State words: {S}, Q{g + 1}.{F} ({g} guard bit"
        f"{'s' if g != 1 else ''}).",
        f" * Coefficients: {Cc}; 1st order c Q1.{_DP_FRACS[impl.datapath][0][0]}, 2nd order "
        f"c1 Q{impl.C - _DP_FRACS[impl.datapath][1][0]}.{_DP_FRACS[impl.datapath][1][0]}, "
        f"c2 Q{impl.C - _DP_FRACS[impl.datapath][1][1]}.{_DP_FRACS[impl.datapath][1][1]}.",
        f" * Accumulator: {A}.  Rounding: {ROUNDING_TEXT[impl.rounding]}. */",
        f"typedef {S} @p@_s_t;",
        f"typedef {Cc} @p@_c_t;",
        f"typedef {A} @p@_a_t;",
        "",
    ]
    if impl.datapath != 'D32':
        out += [
            "/* 16 x 16 -> 32-bit signed product.  Define it before including this",
            " * header to use a hardware multiplier (e.g. the RL78 MDU). */",
            "#ifndef @P@_MUL16",
            "#define @P@_MUL16(a, b) ((int32_t)(int16_t)(a) * (int32_t)(int16_t)(b))",
            "#endif",
            "",
        ]
    out += ["/* coefficient x state, exact */"]
    if impl.datapath == 'D32':
        out += ["static inline int64_t @p@_mul(int32_t c, int32_t x) { return (int64_t)c * x; }"]
    elif impl.datapath == 'D32x16':
        out += [
            "static inline int64_t @p@_mul(int16_t c, int32_t x)",
            "{",
            "    /* x = hi * 2^16 + lo, lo = (lo - 2^15) + 2^15: three 16-bit products */",
            "    int16_t hi = (int16_t)(x >> 16);",
            "    int16_t lo = (int16_t)((uint16_t)x ^ 0x8000u);",
            "    return (int64_t)@P@_MUL16(c, hi) * 65536 + @P@_MUL16(c, lo) + (int32_t)c * INT32_C(32768);",
            "}",
        ]
    else:
        out += ["static inline int32_t @p@_mul(int16_t c, int16_t x) { return @P@_MUL16(c, x); }"]
    out += [
        "",
        f"static inline @p@_s_t @p@_sat({Wd} v)",
        "{",
        f"    return (@p@_s_t)(v > {_ilit(smax, W)} ? {_ilit(smax, W)} : "
        f"v < {_ilit(smin, W)} ? {_ilit(smin, W)} : v);",
        "}",
        "",
        "/* (a + b) / 2 in the state domain, half to even */",
        f"static inline @p@_s_t @p@_half({Wd} v)",
        "{",
        f"    {Wd} q = v >> 1;",
        "    q += v & q & 1;",
        "    return @p@_sat(q);",
        "}",
        "",
    ]
    # data -> state
    sh = F - fb
    out += [f"/* {impl.data} data -> state */", f"static inline @p@_s_t @p@_in({T} x)", "{"]
    if sh > 0:
        out += [f"    return (@p@_s_t)(({Wd})x * {_ilit(1 << sh, 64 if impl.A == 64 else 32)});"]
    elif sh == 0:
        out += ["    return (@p@_s_t)x;"]
    else:
        out += [f"    {Wd} v = x;"]
        out += [ln.replace(f"return ({T})", "return (@p@_s_t)")
                for ln in _c_shift_out(impl, -sh, "v", T, smin, smax)]
    out += ["}", ""]
    lo, hi = -(1 << fb), (1 << fb) - 1
    for name, e in (("out", 0), ("out2", 1)):
        what = "state -> data" if e == 0 else "(a +/- b) / 2 -> data"
        out += [f"/* {what}: round half to even, saturate */",
                f"static inline {T} @p@_{name}({Wd} v)", "{"]
        out += _c_shift_out(impl, F + e - fb, "v", T, lo, hi)
        out += ["}", ""]
    if with_ap:
        F1 = _DP_FRACS[impl.datapath][0][0]
        f21, F2 = _DP_FRACS[impl.datapath][1]
        k1 = F2 - f21
        ef_field = " @p@_a_t err;" if impl.ef else ""
        out += [
            "/* 1st-order allpass (c + z^-1)/(1 + c z^-1), DF-I:  y = c*x - c*y1 + x1 */",
            f"typedef struct {{ @p@_s_t x1, y1;{ef_field} }} @p@_ap1_t;",
            "",
            "static inline @p@_s_t @p@_ap1(@p@_ap1_t *s, @p@_c_t c, @p@_s_t x)",
            "{",
            "    @p@_a_t acc = @p@_mul(c, x) - @p@_mul(c, s->y1), q;",
        ]
        out += _c_round(impl, F1)
        out += [
            f"    @p@_s_t y = @p@_sat(({Wd})q + s->x1);",
            "    s->x1 = x;",
            "    s->y1 = y;",
            "    return y;",
            "}",
            "",
            "/* 2nd-order allpass (c2 + c1 z^-1 + z^-2)/(1 + c1 z^-1 + c2 z^-2), DF-I:",
            " *   y = c2*x - c2*y2 + c1*x1 - c1*y1 + x2",
            " * With these coefficient formats the accumulator cannot overflow. */",
            f"typedef struct {{ @p@_s_t x1, x2, y1, y2;{ef_field} }} @p@_ap2_t;",
            "",
            "static inline @p@_s_t @p@_ap2(@p@_ap2_t *s, @p@_c_t c1, @p@_c_t c2, @p@_s_t x)",
            "{",
            "    @p@_a_t acc = @p@_mul(c2, x) - @p@_mul(c2, s->y2)",
            ("                + (@p@_mul(c1, s->x1) - @p@_mul(c1, s->y1)) * 2, q;"
             "   /* c1 has one bit less */" if k1 else
             "                + @p@_mul(c1, s->x1) - @p@_mul(c1, s->y1), q;"),
        ]
        out += _c_round(impl, F2)
        out += [
            f"    @p@_s_t y = @p@_sat(({Wd})q + s->x2);",
            "    s->x2 = s->x1;",
            "    s->x1 = x;",
            "    s->y2 = s->y1;",
            "    s->y1 = y;",
            "    return y;",
            "}",
            "",
            "static inline @p@_s_t @p@_chain(@p@_ap1_t *s, const @p@_c_t *c, uint8_t n, @p@_s_t x)",
            "{",
            "    uint8_t i;",
            "    for (i = 0; i < n; i++)",
            "        x = @p@_ap1(&s[i], c[i], x);",
            "    return x;",
            "}",
            "",
            "static inline void @p@_ap1_steady(@p@_ap1_t *s, @p@_s_t v) "
            "{ memset(s, 0, sizeof *s); s->x1 = s->y1 = v; }",
            "static inline void @p@_ap2_steady(@p@_ap2_t *s, @p@_s_t v) "
            "{ memset(s, 0, sizeof *s); s->x1 = s->x2 = s->y1 = s->y2 = v; }",
            "",
        ]
    return out


def _c_float_sections(impl):
    T = impl.ctype
    return [
        "typedef " + T + " @p@_s_t;",
        "typedef " + T + " @p@_c_t;",
        "",
        "/* 1st-order allpass (c + z^-1)/(1 + c z^-1), DF-I */",
        "typedef struct { @p@_s_t x1, y1; } @p@_ap1_t;",
        "",
        "static inline @p@_s_t @p@_ap1(@p@_ap1_t *s, @p@_c_t c, @p@_s_t x)",
        "{",
        "    @p@_s_t y = c * (x - s->y1) + s->x1;",
        "    s->x1 = x;",
        "    s->y1 = y;",
        "    return y;",
        "}",
        "",
        "/* 2nd-order allpass (c2 + c1 z^-1 + z^-2)/(1 + c1 z^-1 + c2 z^-2), DF-I */",
        "typedef struct { @p@_s_t x1, x2, y1, y2; } @p@_ap2_t;",
        "",
        "static inline @p@_s_t @p@_ap2(@p@_ap2_t *s, @p@_c_t c1, @p@_c_t c2, @p@_s_t x)",
        "{",
        "    @p@_s_t y = c2 * (x - s->y2) + c1 * (s->x1 - s->y1) + s->x2;",
        "    s->x2 = s->x1;",
        "    s->x1 = x;",
        "    s->y2 = s->y1;",
        "    s->y1 = y;",
        "    return y;",
        "}",
        "",
        "static inline @p@_s_t @p@_chain(@p@_ap1_t *s, const @p@_c_t *c, uint8_t n, @p@_s_t x)",
        "{",
        "    uint8_t i;",
        "    for (i = 0; i < n; i++)",
        "        x = @p@_ap1(&s[i], c[i], x);",
        "    return x;",
        "}",
        "",
        "static inline void @p@_ap1_steady(@p@_ap1_t *s, @p@_s_t v) { s->x1 = s->y1 = v; }",
        "static inline void @p@_ap2_steady(@p@_ap2_t *s, @p@_s_t v) "
        "{ s->x1 = s->x2 = s->y1 = s->y2 = v; }",
        "",
    ]


def _c_coef(i, sec, impl):
    """C literal of coefficient i of ``sec`` for ``impl``."""
    if impl.fixed:
        return _ilit(_sec_q(sec, impl.datapath)[i], impl.C)
    return _flit(sec[i], impl)


def _c_sec_call(field, sec, var, impl, ef=None):
    """One allpass section call, e.g.  a = dcb_ap1(&s->p0, c, a);"""
    impl = as_impl(impl, ef)
    if impl.fixed:
        args = ", ".join(f"{_c_coef(i, sec, impl)} /* {c:+.12f} */" for i, c in enumerate(sec))
    else:
        args = ", ".join(_flit(c, impl) for c in sec)
    kind = "ap1" if len(sec) == 1 else "ap2"
    return f"{var} = @p@_{kind}(&s->{field}, {args}, {var});"


def _c_frames(T, n_out=1):
    """Interleaved multi-channel wrapper around @p@_process."""
    if n_out == 1:
        return [
            "/* Interleaved multi-channel processing: s[ch] is the state of channel",
            " * ch; in/out hold nframes frames of nch samples each. */",
            f"static inline void @p@_process_frames(@p@_state_t *s, uint16_t nch,",
            f"                                      const {T} *in, {T} *out, uint16_t nframes)",
            "{",
            "    uint32_t i = 0;",
            "    uint16_t f, ch;",
            "    for (f = 0; f < nframes; f++)",
            "        for (ch = 0; ch < nch; ch++, i++)",
            "            out[i] = @p@_process(&s[ch], in[i]);",
            "}",
        ]
    return [
        "/* Interleaved multi-channel processing: s[ch] is the state of channel",
        " * ch; in/lp/hp hold nframes frames of nch samples each. */",
        f"static inline void @p@_process_frames(@p@_state_t *s, uint16_t nch, const {T} *in,",
        f"                                      {T} *lp, {T} *hp, uint16_t nframes)",
        "{",
        "    uint32_t i = 0;",
        "    uint16_t f, ch;",
        "    for (f = 0; f < nframes; f++)",
        "        for (ch = 0; ch < nch; ch++, i++)",
        "            @p@_process(&s[ch], in[i], &lp[i], &hp[i]);",
        "}",
    ]


def _c_finish(lines, prefix):
    txt = "\n".join(lines) + "\n"
    return txt.replace("@p@", prefix.lower()).replace("@P@", prefix.upper())


def _c_banner(title, body, impl, ef=None, usage=None, source="", extra=None):
    impl = as_impl(impl, ef)
    if usage is None:
        usage = ["static @p@_state_t s;", "@p@_init(&s);            (or @p@_init_steady(&s, x0))",
                 "y = @p@_process(&s, x);"]
    lines = ["/*", f" * {title}", " *"]
    lines += [f" * {b}" if b else " *" for b in body]
    lines += [" *", f" * Implementation: {impl.label()}"]
    if impl.fixed:
        lines += [f" *   data      {impl.data} ({impl.ctype} in/out)",
                  f" *   datapath  {impl.datapath}: {DATAPATH_TEXT[impl.datapath]}",
                  f" *   state     Q{impl.guard + 1}.{impl.F} ({impl.guard} guard bits: "
                  f"inputs up to {2 ** impl.guard}x full scale inside)",
                  f" *   rounding  {ROUNDING_TEXT[impl.rounding]}"]
    else:
        lines += [f" *   data      {impl.data} ({impl.ctype} in/out and state)"]
    if extra:
        lines += [" *"] + [f" * {b}" if b else " *" for b in extra]
    lines += [" *", " * Usage:"]
    lines += [f" *   {u}" for u in usage]
    lines += [" *", f" * Generated by pyhiir — bit-exact with {source}.",
              " * C99; needs a 32-bit or 16-bit int, two's complement and arithmetic",
              " * right shifts of negative values (all mainstream embedded compilers).",
              " */", ""]
    return lines


def _sec_text(k, sec, impl, ef=None):
    impl = as_impl(impl, ef)
    if len(sec) == 1:
        s = f"[{k}] 1st  c = {sec[0]:+.12f}"
    else:
        s = f"[{k}] 2nd  c1 = {sec[0]:+.12f}  c2 = {sec[1]:+.12f}"
    if impl.fixed:
        C, dp = impl.C, impl.datapath
        q = ", ".join(f"{v} (Q{C - f}.{f})" for v, f in zip(_sec_q(sec, dp), _coef_fracs(sec, dp)))
        s += f"   {q}"
    elif impl.data == 'float32':
        s += "   f32: " + ", ".join(_flit(c, impl) for c in sec)
    return s

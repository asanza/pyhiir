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

Implementation (``impl``)
-------------------------
An ``Impl`` (see pyhiir.fixedpoint) or, as before, a format string
('float64', 'float32', 'Q31', 'Q15', 'Q7') plus ``ef``.  For the IIR
structures (allpass, multirate) it sets the data format, the datapath
(D32, D32x16, D16), the guard bits and the rounding.  The shift and
moving-average structures work on the data integers directly; for them
only the data format and (shift) the rounding matter.

Error feedback (rounding 'ef') keeps the bits that a fixed-point product or
shift drops and adds them back on the next sample ("fraction saving").  The
quantisation error then has a zero at DC, so it cannot build up into a DC
offset or a dead band.

Every design offers:
    freq_response(f, impl)           complex response (LTI part)
    simulate(x, impl, init=x0)       bit-exact model of the generated C code
    c_code(impl, prefix)             self-contained C header
    describe(impl)                   text summary

Example::

    from pyhiir.dcblock import DCBAllpass
    from pyhiir.fixedpoint import Impl
    d = DCBAllpass(fs=1000, f_c=0.5, order=3)
    impl = Impl('Q15', 'D32x16', guard='auto', rounding='ef')
    y = d.simulate(x, impl)
    open('dcb.h', 'w').write(d.c_code(impl))
"""

import math
import numpy as np

from .fixedpoint import (                                   # noqa: F401
    FORMATS, Impl, as_impl, _FB, _CTYPE, _I32_MIN, _I32_MAX,
    _check_fmt, is_fixed, lsb, quantize, dequantize, _rounder, _q, _ilit,
    _sat32, _half, _rshr_even, _Conv, _Sat, _coef_frac, _sec_q, _sec_ba,
    _coef_values, _sec_resp, _branch_resp, _make_secs, _run_chain, _sec_radius,
    _AP1Flt, _AP2Flt, accept_fmt, accept_fmt_methods,
    _flit, _c_common, _c_sec_call, _c_finish, _c_banner, _c_frames, _sec_text,
)
from ._pair import _PairStructure, _RND_STATS


# ═══════════════════════════════════════════════════════════════════════════
# Base class
# ═══════════════════════════════════════════════════════════════════════════

class _DCBBase:
    kind = ''
    outputs = ('y',)
    default_prefix = 'dcb'
    has_coefficients = True

    def __init__(self, fs):
        if fs <= 0:
            raise ValueError("fs must be > 0")
        self.fs = float(fs)
        self.latency = 0          # direct-path delay D [samples]

    # ── implementation ───────────────────────────────────────────────────

    def resolve(self, impl='float64', ef=None):
        """Concrete Impl: legacy (fmt, ef) converted, guard='auto' resolved."""
        impl = as_impl(impl, ef)
        if impl.fixed and impl.guard == 'auto':
            from .analysis import auto_guard
            impl = auto_guard(self, impl)
        return impl

    def uses_ef(self, fmt):
        """Whether the rounding choice changes anything for this design."""
        return is_fixed(fmt)

    uses_rounding = uses_ef

    def uses_guard(self, impl):
        """Whether guard bits / datapath change anything for this design."""
        return is_fixed(impl)

    # ── frequency domain ─────────────────────────────────────────────────

    def freq_response(self, f, impl='float64'):
        """Complex frequency response at f [Hz] (LTI part of the structure),
        with the coefficients of ``impl`` (or a number of coefficient bits)."""
        if isinstance(impl, str):
            _check_fmt(impl)
        w = 2.0 * np.pi * np.asarray(f, dtype=float) / self.fs
        return self._resp(w, impl)

    def freq_response_outputs(self, f, impl='float64'):
        return [self.freq_response(f, impl)]

    def f3db(self, impl='float64'):
        """Lowest frequency where |H| reaches −3 dB  [Hz]."""
        from scipy.optimize import brentq
        f = np.geomspace(self.fs * 1e-8, self.fs * 0.4999999, 20000)
        g = np.abs(self.freq_response(f, impl)) ** 2 - 0.5
        idx = np.nonzero(g >= 0)[0]
        if not len(idx):
            return None
        i = int(idx[0])
        if i == 0:
            return float(f[0])
        fn = lambda ff: abs(self.freq_response([ff], impl)[0]) ** 2 - 0.5
        return float(brentq(fn, f[i - 1], f[i], xtol=1e-12 * f[i]))

    def peak_gain_db(self, impl='float64'):
        """Maximum of |H| in dB over (0, fs/2]."""
        f = np.geomspace(self.fs * 1e-6, self.fs * 0.5, 40000)
        return float(20 * np.log10(np.max(np.abs(self.freq_response(f, impl)))))

    # ── time domain ──────────────────────────────────────────────────────

    def simulate(self, x, impl='float64', ef=None, init=None):
        """Run float signal x (in [−1, 1)) through the implementation.
        ``init`` (float) starts from the steady state of that input level."""
        impl = self.resolve(impl, ef)
        xq = quantize(x, impl)
        x0 = None if init is None else quantize([init], impl)[0]
        return dequantize(self.simulate_raw(xq, impl, init=x0), impl)

    def simulate_raw(self, xq, impl='float64', ef=None, init=None, stats=None):
        """Bit-exact run on data words (ints for Q formats).  ``init`` is a
        data word for init_steady; ``stats`` (dict) receives saturation
        counters."""
        impl = self.resolve(impl, ef)
        out = self._run(xq, impl, init, stats)
        if impl.fixed:
            return np.asarray(out, dtype=np.int64)
        return np.asarray(out, dtype=np.float32 if impl.data == 'float32' else float)

    def simulate_outputs(self, x, impl='float64', init=None):
        return [self.simulate(x, impl, init=init)]

    def simulate_raw_outputs(self, xq, impl='float64', init=None, stats=None):
        return [self.simulate_raw(xq, impl, init=init, stats=stats)]

    def settle_samples(self):
        raise NotImplementedError

    def step_test(self, impl='float64', ef=None, amplitude=0.5, n=None):
        return step_test(self, impl, ef, amplitude, n)

    # ── description ──────────────────────────────────────────────────────

    def spec(self):
        """JSON-able description; ``design_from_spec`` rebuilds the design."""
        raise NotImplementedError

    def quantized_copy(self, impl):
        """Copy with the implemented coefficients (no coefficients: self)."""
        return self

    def c_signature(self):
        """(number of outputs, process-call template) for generated harnesses."""
        return 1, "y = @p@_process(&s, x);"


# ═══════════════════════════════════════════════════════════════════════════
# 1. Allpass-based Butterworth high-pass
# ═══════════════════════════════════════════════════════════════════════════

class DCBAllpass(_DCBBase, _PairStructure):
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
    title = 'IIR allpass DC blocker'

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
        self._brA, self._brB = self.pos, self.neg
        self._names = ('A_p', 'A_n')
        self._outs = [('y', 1, -1)]

    def spec(self):
        return dict(type='DCBAllpass', fs=self.fs, f_c=self.f_c, order=self.order)

    def _resp(self, w, impl):
        return self._pair_resp(w, impl)[0]

    def settle_samples(self):
        tau = self.fs / (2 * np.pi * self.f_c * np.sin(np.pi / (2 * self.order)))
        return int(12 * tau) + 16

    def _run(self, xq, impl, init=None, stats=None):
        return self._pair_run(xq, impl, init, stats)[0]

    def analysis_model(self, impl):
        return self._pair_model(impl)

    def coef_sections(self):
        return self._pair_coef_sections()

    @property
    def multiplies(self):
        return sum(len(s) for s in self.pos + self.neg)

    def describe(self, impl='float64', ef=None):
        impl = as_impl(impl, ef)
        lines = [f"IIR allpass DC blocker — Butterworth HP, N={self.order}",
                 f"fs = {self.fs:g} Hz   f_c = {self.f_c:g} Hz  (−3 dB)", "",
                 "H(z) = [ A_p(z) − A_n(z) ] / 2", ""]
        for name, secs in (("A_p", self.pos), ("A_n", self.neg)):
            lines.append(f"{name}(z):" + ("  1  (identity)" if not secs else ""))
            for k, sec in enumerate(secs):
                lines.append("  " + _sec_text(k, sec, impl))
        return lines

    def c_code(self, impl='Q15', ef=None, prefix='dcb', extra=None):
        impl = self.resolve(impl, ef)
        body = [f"Butterworth high-pass, order {self.order}, f_c = {self.f_c:g} Hz "
                f"at fs = {self.fs:g} Hz",
                "H(z) = [A_p(z) - A_n(z)] / 2   (difference of two allpass branches)"]
        return self._pair_c(impl, prefix, "DC blocker — allpass form", body,
                            "DCBAllpass.simulate()", extra)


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
    so a constant input is removed exactly.  The other roundings update
    m += R(y / 2ᵏ) and leave a dead band of up to 2ᵏ LSB.

    Args:
        fs:   Sample rate [Hz].
        f_c:  Wanted −3 dB frequency [Hz]; the nearest k is used.
        k:    Shift (overrides f_c).
    """
    kind = 'shift'
    title = 'Shift-only DC blocker'
    has_coefficients = False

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

    def spec(self):
        return dict(type='DCBShift', fs=self.fs, k=self.k)

    def uses_guard(self, impl):
        return False

    @staticmethod
    def fc_for_k(fs, k):
        """Exact −3 dB frequency of (1 − z⁻¹)/(1 − r·z⁻¹), r = 1 − 2⁻ᵏ."""
        a = 2.0 ** -k
        delta = a * a / (2 * (1 + a))          # 1 − cos(w)
        w = 2 * math.asin(math.sqrt(delta / 2))
        return w * fs / (2 * math.pi)

    def _resp(self, w, impl):
        z1 = np.exp(-1j * w)
        return (1 - z1) / (1 - self.r * z1)

    def settle_samples(self):
        return int(12 * 2 ** self.k) + 16

    def acc_bits(self, impl):
        """Bits of the error-feedback accumulator (incl. sign)."""
        return as_impl(impl).fb + self.k + 2

    def _run(self, xq, impl, init=None, stats=None):
        k = self.k
        xs = np.asarray(xq).tolist()
        out = []
        if impl.fixed:
            fb = impl.fb
            lo, hi = -(1 << fb), (1 << fb) - 1
            clip = 0
            mode = impl.rounding
            if mode == 'ef':
                acc = 0 if init is None else int(init) << k
                for x in xs:
                    y = x - (acc >> k)
                    if y > hi or y < lo:
                        clip += 1
                        y = hi if y > hi else lo
                    acc += y
                    out.append(y)
            else:
                m = 0 if init is None else int(init)
                half = 1 << (k - 1)
                for x in xs:
                    y = x - m
                    if y > hi or y < lo:
                        clip += 1
                        y = hi if y > hi else lo
                    if mode == 'floor':
                        m += y >> k
                    elif mode == 'nearest':
                        m += (y + half) >> k
                    else:
                        m += y >> k if y >= 0 else -((-y) >> k)
                    out.append(y)
            if stats is not None:
                stats['state_sat'] = stats.get('state_sat', 0)
                stats['out_clip'] = stats.get('out_clip', 0) + clip
        else:
            r = _rounder(impl)
            sc = 2.0 ** -k
            m = 0.0 if init is None else float(init)
            for x in xs:
                y = r(x - m)
                m = r(m + y * sc)
                out.append(y)
        return out

    def analysis_model(self, impl):
        impl = as_impl(impl)
        r = self.r
        h = (np.array([1.0, -1.0]), np.array([1.0, -r]))
        m_path = [(2.0 ** -self.k, [(np.array([0.0, 1.0]), np.array([1.0, -r]))])]
        model = dict(nodes=[('m (DC estimate)', m_path)], outputs=[('y', [(1.0, [h])])],
                     qpoints=[], radius=r, time_varying=False)
        if impl.fixed:
            qd = 2.0 ** -impl.fb
            mean, var = _RND_STATS[impl.rounding]
            if impl.rounding == 'ef':
                path = [(1.0, [h])]
            else:
                path = [(-1.0, [(np.array([0.0, 1.0]), np.array([1.0, -r]))])]
            model['qpoints'] = [dict(name='m update', var=var * qd * qd, mean=mean * qd,
                                     paths={'y': path})]
        return model

    def coef_sections(self):
        return []

    @property
    def multiplies(self):
        return 0

    def describe(self, impl='float64', ef=None):
        impl = as_impl(impl, ef)
        lines = [f"Shift-only DC blocker   k = {self.k}   r = 1 − 2⁻ᵏ = {self.r:.12f}",
                 f"fs = {self.fs:g} Hz   f_c = {self.f_c:.6g} Hz  (−3 dB, exact)"]
        if self.f_c_req:
            lines.append(f"requested f_c = {self.f_c_req:g} Hz → nearest k")
        lines += ["", "y = x − m,   m += y·2⁻ᵏ        H(z) = (1 − z⁻¹)/(1 − r·z⁻¹)",
                  f"gain at fs/2 = 2/(1+r) = {20*np.log10(2/(1+self.r)):+.4f} dB"]
        if impl.fixed:
            lines.append(f"error feedback: acc += y, m = acc >> k  ({self.acc_bits(impl)}-bit, "
                         "exact)" if impl.ef else
                         f"m += {impl.rounding}(y / 2^k)  (dead band up to 2^{self.k} LSB)")
        return lines

    def c_code(self, impl='Q15', ef=None, prefix='dcb', extra=None):
        impl = self.resolve(impl, ef)
        T = impl.ctype
        body = [f"First-order, multiplier-free: r = 1 - 2^-{self.k},  "
                f"f_c = {self.f_c:.6g} Hz at fs = {self.fs:g} Hz",
                "y = x - m,  m += y * 2^-k      H(z) = (1 - z^-1)/(1 - r z^-1)"]
        L = _c_banner("DC blocker — shift only", body, impl, source="DCBShift.simulate()",
                      extra=extra)
        L += ["#include <stdint.h>", "#include <string.h>", "",
              f"#define @P@_K  {self.k}", ""]
        if impl.fixed:
            fb = impl.fb
            lo, hi = -(1 << fb), (1 << fb) - 1
            lo_s, hi_s = _ilit(lo, 32), _ilit(hi, 32)
            Y = "int64_t" if fb == 31 else "int32_t"
            if impl.ef:
                A = "int32_t" if self.acc_bits(impl) <= 32 else "int64_t"
                L += [
                    "typedef struct {",
                    f"    {A} acc;   /* DC estimate with K extra fraction bits */",
                    "} @p@_state_t;", "",
                    "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                    "/* State as if the input had been x0 forever: no start-up transient. */",
                    f"static inline void @p@_init_steady(@p@_state_t *s, {T} x0)",
                    f"{{ s->acc = ({A})x0 * {_ilit(1 << self.k, 64 if A == 'int64_t' else 32)}; }}", "",
                    f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                    f"    {Y} y = ({Y})x - ({Y})(s->acc >> @P@_K);",
                    f"    y = y > {hi_s} ? {hi_s} : y < {lo_s} ? {lo_s} : y;",
                    "    s->acc += y;                 /* exact integrator: nothing is lost */",
                    f"    return ({T})y;",
                    "}",
                ]
            else:
                if impl.rounding == 'floor':
                    upd = "    s->m += ({M})(y >> @P@_K);          /* floor: dead band */"
                elif impl.rounding == 'nearest':
                    upd = (f"    s->m += ({{M}})((y + {_ilit(1 << (self.k - 1), 32)}) >> @P@_K);"
                           "   /* nearest: dead band */")
                else:
                    upd = ("    s->m += ({M})(y >= 0 ? y >> @P@_K : -((-y) >> @P@_K));"
                           "   /* toward zero: dead band */")
                M = "int32_t"
                L += [
                    "typedef struct {",
                    f"    {M} m;     /* DC estimate at data precision */",
                    "} @p@_state_t;", "",
                    "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                    "/* State as if the input had been x0 forever: no start-up transient. */",
                    f"static inline void @p@_init_steady(@p@_state_t *s, {T} x0) {{ s->m = x0; }}", "",
                    f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                    f"    {Y} y = ({Y})x - s->m;",
                    f"    y = y > {hi_s} ? {hi_s} : y < {lo_s} ? {lo_s} : y;",
                    upd.replace("{M}", M),
                    f"    return ({T})y;",
                    "}",
                ]
        else:
            L += [
                f"typedef struct {{ {T} m; }} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                "/* State as if the input had been x0 forever: no start-up transient. */",
                f"static inline void @p@_init_steady(@p@_state_t *s, {T} x0) {{ s->m = x0; }}", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                f"    {T} y = x - s->m;",
                f"    s->m += y * {_flit(2.0 ** -self.k, impl)};   /* 2^-K */",
                "    return y;",
                "}",
            ]
        L += [""] + _c_frames(T)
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
    title = 'Moving-average DC blocker'
    has_coefficients = False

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

    def spec(self):
        return dict(type='DCBMovingAverage', fs=self.fs, M=self.M, K=self.K)

    def _resp(self, w, impl):
        s2 = np.sin(w / 2)
        small = np.abs(s2) < 1e-15
        dirich = np.where(small, 1.0,
                          np.sin(self.M * w / 2) / (self.M * np.where(small, 1.0, s2)))
        return np.exp(-1j * w * self.latency) * (1 - dirich ** self.K)

    def settle_samples(self):
        return 2 * self.latency + self.M + 16

    def uses_ef(self, fmt):
        return False                     # fixed point is already exact

    uses_rounding = uses_ef

    def uses_guard(self, impl):
        return False

    @property
    def prime_samples(self):
        """Samples of a constant that bring the filter to its steady state."""
        return self.K * (self.M - 1) + 1

    def acc_bits(self, fmt):
        """Bits needed by M^K·x − sum (incl. sign)."""
        fb = _FB.get(as_impl(fmt).data, 31)
        return fb + 1 + math.ceil(math.log2(self.MK)) + 1

    def _check_bits(self, fmt):
        if self.acc_bits(fmt) > 63:
            raise ValueError(f"M^K = {self.MK} needs {self.acc_bits(fmt)} bits "
                             f"with {as_impl(fmt).data}: reduce M or K (max 63)")

    def _run(self, xq, impl, init=None, stats=None):
        xs = np.asarray(xq)
        if init is not None:
            xs = np.concatenate([np.full(self.prime_samples, init, dtype=xs.dtype), xs])
        out = self._run_plain(xs.tolist(), impl, stats)
        return out[self.prime_samples:] if init is not None else out

    def _run_plain(self, xs, impl, stats):
        M, K, D = self.M, self.K, self.latency
        if impl.fixed:
            self._check_bits(impl)
            fb = impl.fb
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
            clip = 0
            for ei in e.tolist():
                if pow2:
                    y = (ei + (MK >> 1)) >> sh
                elif ei >= 0:
                    y = (ei + MK // 2) // MK
                else:
                    y = -((-ei + MK // 2) // MK)
                if y > hi or y < lo:
                    clip += 1
                    y = hi if y > hi else lo
                out.append(y)
            if stats is not None:
                stats['state_sat'] = stats.get('state_sat', 0)
                stats['out_clip'] = stats.get('out_clip', 0) + clip
            return out
        r = _rounder(impl)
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

    def analysis_model(self, impl):
        impl = as_impl(impl)
        # FIR: y = x[n−D] − (box/M)^K x
        box = np.ones(self.M) / self.M
        h = np.array([1.0])
        for _ in range(self.K):
            h = np.convolve(h, box)
        fir = -h
        fir[self.latency] += 1.0
        ma_path = [(1.0, [(h, np.array([1.0]))])]
        model = dict(nodes=[('moving average', ma_path)],
                     outputs=[('y', [(1.0, [(fir, np.array([1.0]))])])],
                     qpoints=[], radius=0.0, time_varying=False, fir=True)
        if impl.fixed:
            qd = 2.0 ** -impl.fb
            from ._pair import _discrete_var
            s = math.log2(self.MK)
            model['qpoints'] = [dict(name='division by M^K', var=_discrete_var(s) * qd * qd,
                                     mean=0.0, paths={'y': [(1.0, [])]})]
        return model

    def coef_sections(self):
        return []

    @property
    def multiplies(self):
        return 0

    def describe(self, impl='float64', ef=None):
        impl = as_impl(impl, ef)
        lines = [f"Moving-average DC blocker (linear phase)   M = {self.M}   K = {self.K}",
                 f"fs = {self.fs:g} Hz   fs/M = {self.fs/self.M:.6g} Hz  "
                 "(gain exactly 1 at its multiples)",
                 f"delay D = K(M−1)/2 = {self.latency} samples "
                 f"= {1e3*self.latency/self.fs:.4g} ms", "",
                 "y[n] = x[n−D] − MA^K(x)[n]      H = e^(−jωD)·(1 − P(ω)^K)"]
        if impl.fixed:
            lines += [f"integer CIC sums, M^K = {self.MK}, {self.acc_bits(impl)}-bit "
                      "accumulators: exact, constant input → 0"]
        else:
            lines += ["running sums, re-summed every M samples (no drift)"]
        mem = self.latency + self.K * self.M
        lines.append(f"state: {self.latency} delay + {self.K}×{self.M} sum samples "
                     f"({mem} words)")
        return lines

    def c_code(self, impl='Q15', ef=None, prefix='dcb', extra=None):
        impl = self.resolve(impl, ef)
        T = impl.ctype
        M, K, D = self.M, self.K, self.latency
        body = [f"Linear phase: y[n] = x[n-D] - MA_M^K(x)[n],  M = {M}, K = {K}, D = {D}",
                f"fs = {self.fs:g} Hz;  gain exactly 1 at multiples of fs/M = "
                f"{self.fs/M:.6g} Hz"]
        L = _c_banner("DC blocker — moving average", body, impl,
                      source="DCBMovingAverage.simulate()", extra=extra)
        L += ["#include <stdint.h>", "#include <string.h>", "",
              f"#define @P@_M  {M}", f"#define @P@_K  {K}", f"#define @P@_D  {D}", ""]
        prime = [
            "/* State as if the input had been x0 forever: no start-up transient. */",
            f"static inline void @p@_init_steady(@p@_state_t *s, {T} x0)", "{",
            "    uint32_t i;",
            "    @p@_init(s);",
            f"    for (i = 0; i < {_ilit(self.prime_samples, 32)}; i++)   /* K(M-1)+1 samples */",
            "        (void)@p@_process(s, x0);",
            "}", ""]
        if impl.fixed:
            self._check_bits(impl)
            fb = impl.fb
            MK = self.MK
            lo, hi = -(1 << fb), (1 << fb) - 1
            lo_s, hi_s = _ilit(lo, 32), _ilit(hi, 32)
            pow2 = (MK & (MK - 1)) == 0
            wide = self.acc_bits(impl) > 32
            U, S = ("uint64_t", "int64_t") if wide else ("uint32_t", "int32_t")
            bits = 64 if wide else 32
            L += [
                f"#define @P@_MK {_ilit(MK, bits)}   /* M^K */", "",
                "typedef struct {",
                f"    {T} dline[@P@_D];             /* x[n-D] */",
                "    uint16_t di;",
                f"    {U} integ[@P@_K];          /* integrators (wrap-around is harmless) */",
                f"    {U} comb[@P@_K][@P@_M];    /* comb delay lines */",
                "    uint16_t ci;",
                "} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                f"    {U} v = ({U})({S})x;",
                "    uint8_t k;",
                "    for (k = 0; k < @P@_K; k++) {",
                "        s->integ[k] += v;",
                "        v = s->integ[k];",
                "    }",
                "    for (k = 0; k < @P@_K; k++) {",
                f"        {U} old = s->comb[k][s->ci];",
                "        s->comb[k][s->ci] = v;",
                "        v -= old;",
                "    }",
                "    if (++s->ci == @P@_M) s->ci = 0;",
                "",
                f"    {T} xd = s->dline[s->di];",
                "    s->dline[s->di] = x;",
                "    if (++s->di == @P@_D) s->di = 0;",
                "",
                f"    /* M^K * x[n-D] - sum: exact ({self.acc_bits(impl)} bits), and exactly 0",
                "       for a constant input */",
                f"    {S} e = ({S})(({U})(({S})xd * @P@_MK) - v);",
            ]
            if pow2:
                sh = MK.bit_length() - 1
                L.append(f"    {S} y = (e + (@P@_MK >> 1)) >> {sh};")
            else:
                L += ["    /* divide by M^K, rounding half away from zero (M^K is not a",
                      "       power of two: a power-of-two M avoids this division) */",
                      f"    {S} y = e >= 0 ? (e + @P@_MK / 2) / @P@_MK",
                      "                   : -((-e + @P@_MK / 2) / @P@_MK);"]
            L += [f"    y = y > {hi_s} ? {hi_s} : y < {lo_s} ? {lo_s} : y;",
                  f"    return ({T})y;", "}", ""]
        else:
            L += [
                "typedef struct {",
                f"    {T} dline[@P@_D];             /* x[n-D] */",
                "    uint16_t di;",
                f"    {T} buf[@P@_K][@P@_M];        /* moving-average windows */",
                f"    {T} sum[@P@_K];",
                "    uint16_t ci;",
                "} @p@_state_t;", "",
                "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
                f"static inline {T} @p@_process(@p@_state_t *s, {T} x)", "{",
                f"    {T} v = x;",
                "    uint8_t k;",
                "    uint16_t j;",
                "    for (k = 0; k < @P@_K; k++) {",
                f"        {T} old = s->buf[k][s->ci];",
                "        s->buf[k][s->ci] = v;",
                "        s->sum[k] = s->sum[k] + v - old;",
                f"        v = s->sum[k] * {_flit(1.0 / M, impl)};   /* 1/M */",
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
                "}", "",
            ]
        L += prime + _c_frames(T)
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
    title = 'Multirate DC blocker'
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
        self.stages_req = stages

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

    def spec(self):
        return dict(type='DCBMultirate', fs=self.fs, f_c=self.f_c, lp_order=self.lp_order,
                    stages=self.stages, rejection_db=self.rejection_db)

    def _set_lp(self, f_lp):
        from .design import crossover
        self.lp0, self.lp1 = crossover(self.fs_low, f_lp, n=self.lp_order)
        w0 = 2 * np.pi * min(f_lp, self.fs_low / 4) * 1e-4 / self.fs
        self.gd0 = float(-np.angle(self._low_resp(np.array([w0]), 'float64'))[0] / w0)
        self.latency = int(round(self.gd0))

    def _low_resp(self, w, impl):
        w = np.asarray(w, dtype=float)
        L = (_branch_resp(self.lp0, w * 2 ** self.stages, impl)
             + _branch_resp(self.lp1, w * 2 ** self.stages, impl)) / 2
        for i, (_, b0, b1) in enumerate(self.hb):
            wi = w * 2 ** i
            h = (_branch_resp(b0, 2 * wi, impl)
                 + np.exp(-1j * wi) * _branch_resp(b1, 2 * wi, impl)) / 2
            L = L * h * h
        return L

    def _resp(self, w, impl):
        return np.exp(-1j * w * self.latency) - self._low_resp(w, impl)

    def alias_rejection_db(self):
        """Estimated rejection of components aliased into the low band."""
        lp = (_branch_resp(self.lp0, [np.pi / 2]) + _branch_resp(self.lp1, [np.pi / 2])) / 2
        lp_db = -20 * np.log10(abs(lp[0]) + 1e-300)
        return float(min(self.rejection_db, lp_db))

    def settle_samples(self):
        tau = self.fs / (2 * np.pi * self.f_lp * np.sin(np.pi / (2 * self.lp_order)))
        return int(12 * tau) + 2 * self.latency + 2 ** self.stages * 8

    def quantized_copy(self, impl):
        """Shallow copy whose coefficients are the values ``impl`` implements."""
        import copy
        c = copy.copy(self)
        q = lambda secs: [_coef_values(s, impl) for s in secs]
        c.hb = [(coefs, q(b0), q(b1)) for coefs, b0, b1 in self.hb]
        c.lp0, c.lp1 = q(self.lp0), q(self.lp1)
        c.__dict__.pop('_tv_cache', None)
        return c

    def coef_sections(self):
        secs = []
        for _, b0, b1 in self.hb:
            secs += b0 + b1
        return secs + self.lp0 + self.lp1

    @property
    def multiplies(self):
        """Average multiplies per input sample."""
        m = 0.0
        for i, (c, _, _) in enumerate(self.hb):
            m += len(c) / 2 ** (i + 1) * 2          # decimator + interpolator
        m += sum(len(s) for s in self.lp0 + self.lp1) / 2 ** self.stages
        return m

    def _run(self, xq, impl, init=None, stats=None):
        S, D = self.stages, self.latency
        fixed = impl.fixed
        conv = _Conv(impl)
        sat = conv.state_sat if fixed else None
        dec = [(_make_secs(b0, impl, sat=sat), _make_secs(b1, impl, sat=sat))
               for _, b0, b1 in self.hb]
        itp = [(_make_secs(b0, impl, sat=sat), _make_secs(b1, impl, sat=sat))
               for _, b0, b1 in self.hb]
        lp0 = _make_secs(self.lp0, impl, sat=sat)
        lp1 = _make_secs(self.lp1, impl, sat=sat)
        zero = 0 if fixed else 0.0
        if init is not None:
            zero = conv.steady(init)
            for pair in dec + itp + [(lp0, lp1)]:
                for s in pair[0] + pair[1]:
                    s.reset(zero)
        half = conv.half
        ph = [0] * S
        odd = [zero] * S
        dline = [zero] * D
        fifo = [zero] * (1 << S)
        di = fi = 0
        out = []
        for x in np.asarray(xq).tolist():
            xin = conv.to_state(x)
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
                v = half(_run_chain(a0, v) + _run_chain(a1, odd[i]))
            if produced:
                v = half(_run_chain(lp0, v) + _run_chain(lp1, v))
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
            out.append(conv.out(xd - lo) if fixed else conv.r(xd - lo))
        if stats is not None and fixed:
            stats['state_sat'] = stats.get('state_sat', 0) + conv.state_sat.count
            stats['out_clip'] = stats.get('out_clip', 0) + conv.out_sat.count
        return out

    def analysis_model(self, impl):
        """Time-varying: the worst-case gain of every node comes from impulses
        at all 2^S input phases (``tv_gains``)."""
        impl = as_impl(impl)
        nodes, outs, r = self.tv_gains(impl)
        return dict(time_varying=True, node_bounds=nodes, output_bounds=outs, qpoints=[],
                    radius=r)

    def _full_rate_radius(self, impl):
        r = 0.0
        for i, (_, b0, b1) in enumerate(self.hb):
            for sec in b0 + b1:
                r = max(r, _sec_radius(_coef_values(sec, impl)) ** (1 / 2 ** (i + 1)))
        for sec in self.lp0 + self.lp1:
            r = max(r, _sec_radius(_coef_values(sec, impl)) ** (1 / 2 ** self.stages))
        return r

    def tv_gains(self, impl='float64'):
        """Exact worst-case (L1) gains of the periodically time-varying
        structure: lane j of a float64 batch gets an impulse at time j
        (j < 2^S), and |node| is summed per output phase.  Returns
        (nodes, outputs, full-rate pole radius)."""
        from .analysis import impulse_length
        impl = as_impl(impl)
        key = impl.datapath if impl.fixed else impl.data
        cache = self.__dict__.setdefault('_tv_cache', {})
        if key not in cache:
            cache[key] = self._tv_gains(impl, impulse_length)
        return cache[key]

    def _tv_gains(self, impl, impulse_length):
        S, D = self.stages, self.latency
        N = 1 << S
        rad = self._full_rate_radius(impl)
        L = int(min(1 << 17, impulse_length(rad, tol=1e-10) + N + D))
        ident = lambda v: v

        def secs(br):
            return [_AP1Flt(_coef_values(sec, impl)[0], ident) if len(sec) == 1 else
                    _AP2Flt(*_coef_values(sec, impl), ident) for sec in br]

        dec = [(secs(b0), secs(b1)) for _, b0, b1 in self.hb]
        itp = [(secs(b0), secs(b1)) for _, b0, b1 in self.hb]
        lp0, lp1 = secs(self.lp0), secs(self.lp1)
        acc = {}

        def rec(name, t, v):
            a = acc.get(name)
            if a is None:
                a = acc[name] = np.zeros(N)
            a[t % N] += float(np.sum(np.abs(v)))

        def chain(sl, v, name, t):
            for k, sc in enumerate(sl):
                v = sc.step(v)
                rec(f"{name}[{k}]", t, v)
            return v

        zero = np.zeros(N)
        ph = [0] * S
        odd = [zero] * S
        fifo = [zero] * N
        fi = 0
        dline = [zero] * D
        di = 0
        for t in range(L):
            x = np.zeros(N)
            if t < N:
                x[t] = 1.0
            v = x
            produced = True
            for i in range(S):
                if ph[i]:
                    odd[i] = v
                    ph[i] = 0
                    produced = False
                    break
                ph[i] = 1
                a0, a1 = dec[i]
                v = 0.5 * (chain(a0, v, f"decimator {i} a", t) + chain(a1, odd[i], f"decimator {i} b", t))
                rec(f"decimator {i} out", t, v)
            if produced:
                v = 0.5 * (chain(lp0, v, "low-pass a", t) + chain(lp1, v, "low-pass b", t))
                rec("low-pass out", t, v)
                buf = [v]
                for i in reversed(range(S)):
                    a0, a1 = itp[i]
                    nb = []
                    for j, u in enumerate(buf):        # bin = instance in the burst
                        nb.append(chain(a0, u, f"interpolator {i} a", j))
                        nb.append(chain(a1, u, f"interpolator {i} b", j))
                    buf = nb
                fifo = buf
                fi = 0
            lo = fifo[fi]
            fi += 1
            if D:
                xd = dline[di]
                dline[di] = x
                di = di + 1 if di + 1 < D else 0
            else:
                xd = x
            rec("y", t, xd - lo)
        nodes = []
        for name, a in acc.items():
            if name == 'y':
                continue
            nodes.append((name, float(np.max(a))))
        return nodes, [('y', float(np.max(acc['y'])))], rad

    @staticmethod
    def _radius(ba_list):
        r = [float(np.max(np.abs(np.roots(a)))) if len(a) > 1 else 0.0 for _, a in ba_list]
        return max(r) if r else 0.0

    def describe(self, impl='float64', ef=None):
        impl = as_impl(impl, ef)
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
            if impl.fixed:
                lines.append(f"    Q1.{impl.C - 1}: "
                             + ", ".join(str(_sec_q((v,), impl.datapath)[0]) for v in c))
        lines.append("")
        for name, secs in (("LP A0", self.lp0), ("LP A1", self.lp1)):
            lines.append(f"{name}(z):" + ("  1  (identity)" if not secs else ""))
            for k, sec in enumerate(secs):
                lines.append("  " + _sec_text(k, sec, impl))
        lines.append(f"state: {self.latency}-sample delay line + {2**S}-sample FIFO")
        return lines

    def c_code(self, impl='Q15', ef=None, prefix='dcb', extra=None):
        impl = self.resolve(impl, ef)
        T = impl.ctype
        fixed = impl.fixed
        S, D = self.stages, self.latency
        N = 1 << S
        body = [f"x - interp(LP(decim(x))):  {S} half-band stages (/{N}), "
                f"Butterworth LP N = {self.lp_order},",
                f"LP cutoff {self.f_lp:.6g} Hz at fs/{N} = {self.fs_low:.6g} Hz;  "
                f"blocker -3 dB at {self.f_c:g} Hz;  direct-path delay D = {D}",
                "Processing is per sample; every 2^S-th sample also runs the low",
                "rate and the interpolators (burst)."]
        L = _c_banner("DC blocker — multirate", body, impl, source="DCBMultirate.simulate()",
                      extra=extra)
        L += _c_common(impl, with_ap=True)
        L += [f"#define @P@_D     {D}", f"#define @P@_FIFO  {N}", ""]
        for i, (_, b0, b1) in enumerate(self.hb):
            for tag, br in (("a", b0), ("b", b1)):
                if br:
                    vals = ", ".join(_c_coef_lit(sec, impl) for sec in br)
                    L.append(f"static const @p@_c_t @p@_hb{i}{tag}[{len(br)}] = {{ {vals} }};")
        L += ["", "typedef struct {"]
        for i, (_, b0, b1) in enumerate(self.hb):
            f_in = self.fs / 2 ** i
            L.append(f"    /* half-band {i}: {f_in:.6g} <-> {f_in/2:.6g} Hz */")
            for tag, br in (("a", b0), ("b", b1)):
                if br:
                    L.append(f"    @p@_ap1_t d{i}{tag}[{len(br)}], i{i}{tag}[{len(br)}];")
            L.append(f"    @p@_s_t d{i}odd;  uint8_t d{i}ph;")
        L.append("    /* low-pass at the low rate */")
        lp_fields = []
        for tag, secs in (("a", self.lp0), ("b", self.lp1)):
            for k, sec in enumerate(secs):
                lp_fields.append((f"lp{tag}{k}", len(sec)))
                L.append(f"    @p@_ap{len(sec)}_t lp{tag}{k};")
        if D:
            L.append("    @p@_s_t dline[@P@_D];  uint16_t di;")
        L += ["    @p@_s_t fifo[@P@_FIFO], scratch[@P@_FIFO];  uint16_t fi;",
              "} @p@_state_t;", "",
              "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
              "/* State as if the input had been x0 forever: no start-up transient. */",
              f"static inline void @p@_init_steady(@p@_state_t *s, {T} x0)", "{",
              "    @p@_s_t v = @p@_in(x0);" if fixed else "    @p@_s_t v = x0;",
              "    uint16_t j;",
              "    @p@_init(s);"]
        for i, (_, b0, b1) in enumerate(self.hb):
            for tag, br in (("a", b0), ("b", b1)):
                if br:
                    L += [f"    for (j = 0; j < {len(br)}; j++) {{",
                          f"        @p@_ap1_steady(&s->d{i}{tag}[j], v);",
                          f"        @p@_ap1_steady(&s->i{i}{tag}[j], v);",
                          "    }"]
            L.append(f"    s->d{i}odd = v;")
        for f, order in lp_fields:
            L.append(f"    @p@_ap{order}_steady(&s->{f}, v);")
        if D:
            L += ["    for (j = 0; j < @P@_D; j++) s->dline[j] = v;"]
        L += ["    for (j = 0; j < @P@_FIFO; j++) s->fifo[j] = v;", "}", ""]
        L += [f"static inline {T} @p@_process(@p@_state_t *s, {T} xin)", "{"]
        L.append("    @p@_s_t x = @p@_in(xin);" if fixed else "    @p@_s_t x = xin;")
        L += ["    @p@_s_t v = x;", "    do {"]
        Wd = "int32_t" if (fixed and impl.datapath == 'D16') else "int64_t"

        def chain(state, coefs, n, arg):
            return f"@p@_chain(s->{state}, @p@_{coefs}, {n}, {arg})" if n else arg

        def halfsum(a, b):
            return (f"@p@_half(({Wd}){a} + {b})" if fixed
                    else f"({a} + {b}) * {_flit(0.5, impl)}")

        for i, (_, b0, b1) in enumerate(self.hb):
            L += [f"        /* decimator {i} */",
                  f"        if (s->d{i}ph) {{ s->d{i}odd = v; s->d{i}ph = 0; break; }}",
                  f"        s->d{i}ph = 1;",
                  f"        v = {halfsum(chain(f'd{i}a', f'hb{i}a', len(b0), 'v'), chain(f'd{i}b', f'hb{i}b', len(b1), f's->d{i}odd'))};"]
        L += ["        /* low-pass at the low rate */", "        {",
              "            @p@_s_t a = v, b = v;"]
        for tag, var, secs in (("a", "a", self.lp0), ("b", "b", self.lp1)):
            for k, sec in enumerate(secs):
                L.append("            " + _c_sec_call(f"lp{tag}{k}", sec, var, impl))
        L += [f"            v = {halfsum('a', 'b')};", "        }",
              "        /* interpolators: 1 low-rate sample -> FIFO of 2^S samples */",
              "        {",
              "            uint16_t j;"]
        # ping-pong so that the last stage writes into fifo
        bufs = ("fifo", "scratch") if S % 2 == 0 else ("scratch", "fifo")
        src = bufs[0]
        L.append(f"            s->{src}[0] = v;")
        n = 1
        for i in reversed(range(S)):
            _, b0, b1 = self.hb[i]
            dst = "scratch" if src == "fifo" else "fifo"
            L += [f"            for (j = 0; j < {n}; j++) {{   /* interpolator {i} */",
                  f"                @p@_s_t u = s->{src}[j];",
                  f"                s->{dst}[2 * j]     = {chain(f'i{i}a', f'hb{i}a', len(b0), 'u')};",
                  f"                s->{dst}[2 * j + 1] = {chain(f'i{i}b', f'hb{i}b', len(b1), 'u')};",
                  "            }"]
            src = dst
            n *= 2
        L += ["        }", "        s->fi = 0;", "    } while (0);", ""]
        if D:
            L += ["    @p@_s_t xd = s->dline[s->di];",
                  "    s->dline[s->di] = x;",
                  "    if (++s->di == @P@_D) s->di = 0;"]
        else:
            L.append("    @p@_s_t xd = x;")
        L.append("    @p@_s_t lo = s->fifo[s->fi++];")
        if fixed:
            L.append(f"    return @p@_out(({Wd})xd - lo);")
        else:
            L.append("    return xd - lo;")
        L += ["}", ""]
        L += _c_frames(T)
        return _c_finish(L, prefix)


def _c_coef_lit(sec, impl):
    from .fixedpoint import _c_coef
    return _c_coef(0, sec, impl)


# ═══════════════════════════════════════════════════════════════════════════
# Step test and (de)serialisation
# ═══════════════════════════════════════════════════════════════════════════

MAX_SIM = 1 << 16

for _cls in (DCBAllpass, DCBShift, DCBMovingAverage, DCBMultirate):
    accept_fmt_methods(_cls)


@accept_fmt
def step_test(design, impl='float64', ef=None, amplitude=0.5, n=None):
    """
    Feed a step of ``amplitude`` through the float64 reference and the
    implementation ``impl``.

    Returns a dict with x, ref, impl (float arrays), the residual DC offset
    and the error RMS over the last quarter (after settling), in LSB for Q
    formats and in absolute units for float formats, and whether the
    simulation was long enough to settle.
    """
    imp = design.resolve(impl, ef)
    need = design.settle_samples()
    if n is None:
        n = int(min(MAX_SIM, max(2048, need * 4 // 3 + 256)))
    x = np.full(n, float(amplitude))
    ref = design.simulate(x, 'float64')
    out = ref if imp.data == 'float64' else design.simulate(x, imp)
    tail = slice(3 * n // 4, n)
    err = out - ref
    unit = lsb(imp) if imp.fixed else 1.0
    return dict(x=x, ref=ref, impl=out, n=n, settled=need <= 3 * n // 4,
                dc=float(np.mean(out[tail])) / unit,
                dc_err=float(np.mean(err[tail])) / unit,
                rms=float(np.sqrt(np.mean(err[tail] ** 2))) / unit,
                unit=('LSB' if imp.fixed else ''))


def design_from_spec(spec):
    """Rebuild a DC blocker or LP/HP design from its ``spec()`` dict."""
    d = dict(spec)
    t = d.pop('type')
    if t == 'DCBAllpass':
        return DCBAllpass(d['fs'], d['f_c'], d['order'])
    if t == 'DCBShift':
        return DCBShift(d['fs'], k=d['k'])
    if t == 'DCBMovingAverage':
        return DCBMovingAverage(d['fs'], d['M'], d['K'])
    if t == 'DCBMultirate':
        return DCBMultirate(d['fs'], d['f_c'], d['lp_order'], d['stages'], d['rejection_db'])
    if t == 'AllpassLPHP':
        from .lphp import AllpassLPHP
        return AllpassLPHP(d['fs'], d['f_c'], d['order'], d['kind'], d['attenuation_db'])
    raise ValueError(f"unknown design type {t!r}")

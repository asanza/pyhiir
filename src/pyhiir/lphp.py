"""
lphp.py — low-pass / high-pass pairs at any cutoff as two allpass branches.

    LP(z) = [A0(z) + A1(z)] / 2
    HP(z) = [A0(z) − A1(z)] / 2        |LP|² + |HP|² = 1

Odd-order Butterworth and elliptic filters split exactly into two real
allpass branches: sort the analog poles by frequency and give them
alternately to A0 and A1.  Both outputs come from the same two branches for
about N multiplies (a biquad cascade needs about 2.5·N), and |LP|, |HP| ≤ 1
holds whatever the coefficients are rounded to.

Because the pair is power complementary, the LP passband ripple sets the HP
stopband attenuation.  The elliptic design here is therefore *symmetric*:
both outputs reach ``attenuation_db`` in their stopbands, and the passband
ripple follows from it,  Rp = −10·log10(1 − 10^(−A/10)).  At f_c = fs/4 it
is the half-band filter.

Example::

    from pyhiir.lphp import AllpassLPHP
    f = AllpassLPHP(fs=48000, f_c=1000, order=5, kind='ellip', attenuation_db=70)
    impl = Impl('Q15', 'D32', guard='auto', rounding='ef')
    lp, hp = f.simulate(x, impl)
    open('lphp.h', 'w').write(f.c_code(impl))

    g = AllpassLPHP.from_spec(fs=48000, f_pass=900, f_stop=1100, attenuation_db=70)
"""

import math
import numpy as np

from .fixedpoint import (                                   # noqa: F401
    FORMATS, Impl, as_impl, _FB, _CTYPE, _check_fmt, is_fixed, lsb, quantize,
    dequantize, _branch_resp, _sec_text, accept_fmt_methods,
)
from ._pair import _PairStructure

KINDS = ('butter', 'ellip')
_KIND_NAME = {'butter': 'Butterworth', 'ellip': 'Elliptic (symmetric)'}
MAX_SIM = 1 << 16
MAX_ORDER = 41


def _prewarp(f, fs):
    return 2 * fs * math.tan(math.pi * f / fs)


def _unwarp(w, fs):
    return math.atan(w / (2 * fs)) * fs / math.pi


def ripple_for_attenuation(attenuation_db):
    """LP passband ripple [dB] that gives the HP ``attenuation_db``."""
    return float(-10 * np.log10(-np.expm1(-attenuation_db / 10 * np.log(10))))


def _odd_ceil(n):
    n = max(1, int(math.ceil(n - 1e-9)))
    return n if n % 2 else n + 1


class AllpassLPHP(_PairStructure):
    """
    Power-complementary LP/HP pair at any cutoff, from two allpass branches.

    Args:
        fs:              Sample rate [Hz].
        f_c:             −3 dB frequency of both outputs [Hz].
        order:           Odd filter order N (1, 3, 5, …).
        kind:            'butter' or 'ellip'.
        attenuation_db:  Stopband attenuation of both outputs (elliptic);
                         for Butterworth it only sets where the reported
                         band edges are.
    """

    outputs = ('lp', 'hp')
    default_prefix = 'lphp'
    has_coefficients = True
    kind_title = 'LP/HP pair'

    def __init__(self, fs, f_c, order, kind='ellip', attenuation_db=60.0):
        from scipy.signal import buttap, ellipap
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        order = int(order)
        if order < 1 or order % 2 == 0:
            raise ValueError(f"order must be odd (1, 3, 5, …), got {order}: "
                             "even orders do not split into two real allpass branches")
        if not 0 < f_c < fs / 2:
            raise ValueError(f"f_c must be in (0, fs/2) = (0, {fs/2:g}) Hz")
        if attenuation_db <= 3.02:
            raise ValueError("attenuation_db must be > 3 dB")
        self.fs, self.f_c, self.order, self.kind = float(fs), float(f_c), order, kind
        self.attenuation_db = float(attenuation_db)
        self.ripple_db = ripple_for_attenuation(attenuation_db)

        # analog prototype, then its −3 dB point and its band edges
        if kind == 'butter' or order == 1:
            z, p, k = buttap(order)
        else:
            z, p, k = ellipap(order, self.ripple_db, self.attenuation_db)
        z, p = np.asarray(z, complex), np.asarray(p, complex)

        def g2(w):                                   # |H(jw)|²
            s = 1j * w
            return abs(k * np.prod(s - z) / np.prod(s - p)) ** 2

        lin = 10 ** (-self.attenuation_db / 10)
        w3 = self._cross(g2, 0.5)
        w_stop = self._cross(g2, lin)
        w_pass = self._cross(g2, 1 - lin)

        # scale so −3 dB lands on the prewarped f_c, then bilinear per pole
        scale = _prewarp(f_c, fs) / w3
        self.f_pass = _unwarp(w_pass * scale, fs)    # LP passband / HP stopband edge
        self.f_stop = _unwarp(w_stop * scale, fs)    # LP stopband / HP passband edge
        pa = p[p.imag >= -1e-12] * scale
        pa = pa[np.argsort(np.abs(pa.imag))]          # real pole first, then by frequency
        c = 2 * fs
        secs = []
        for q in pa:
            zq = (c + q) / (c - q)
            if abs(q.imag) < 1e-9 * abs(q):
                secs.append((float(-zq.real),))
            else:
                secs.append((float(-2 * zq.real), float(abs(zq) ** 2)))
        b0, b1 = secs[0::2], secs[1::2]
        # HP = (A_p − A_n)/2 with +1 (not −1) at fs/2
        a0 = _branch_resp(b0, [np.pi])[0]
        a1 = _branch_resp(b1, [np.pi])[0]
        self.branch0, self.branch1 = b0, b1
        self.hp_sign = 1 if ((a0 - a1) / 2).real > 0 else -1
        self._brA, self._brB = b0, b1
        self._names = ('A0', 'A1')
        self._outs = [('lp', 1, 1), ('hp', self.hp_sign, -self.hp_sign)]
        self.latency = 0

    @property
    def title(self):
        return f"{_KIND_NAME[self.kind]} LP/HP pair"

    def spec(self):
        return dict(type='AllpassLPHP', fs=self.fs, f_c=self.f_c, order=self.order,
                    kind=self.kind, attenuation_db=self.attenuation_db)

    def resolve(self, impl='float64', ef=None):
        """Concrete Impl: legacy (fmt, ef) converted, guard='auto' resolved."""
        impl = as_impl(impl, ef)
        if impl.fixed and impl.guard == 'auto':
            from .analysis import auto_guard
            impl = auto_guard(self, impl)
        return impl

    def uses_ef(self, fmt):
        return is_fixed(fmt)

    uses_rounding = uses_ef

    def uses_guard(self, impl):
        return is_fixed(impl)

    def analysis_model(self, impl):
        return self._pair_model(impl)

    def coef_sections(self):
        return self._pair_coef_sections()

    def c_signature(self):
        return 2, "@p@_process(&s, x, &lp, &hp);"

    @staticmethod
    def _cross(g2, level):
        """Analog frequency where the decreasing |H|² first falls to level."""
        from scipy.optimize import brentq
        lo, hi = 1e-6, 1.0
        while g2(hi) > level:
            lo, hi = hi, hi * 2
            if hi > 1e9:
                raise ValueError("analog prototype never reaches the level")
        while g2(lo) < level:
            lo /= 2
        return brentq(lambda w: g2(w) - level, lo, hi, xtol=1e-14, rtol=1e-13)

    @classmethod
    def from_spec(cls, fs, f_pass, f_stop, attenuation_db=60.0, kind='ellip'):
        """
        Lowest odd order meeting the band edges.  The LP passes [0, f_pass]
        and rejects [f_stop, fs/2] by ``attenuation_db``; the HP is the
        mirror image.  f_c sits at the centre of the transition band (in
        the prewarped frequency scale).
        """
        if not 0 < f_pass < f_stop < fs / 2:
            raise ValueError("need 0 < f_pass < f_stop < fs/2")
        wp, ws = _prewarp(f_pass, fs), _prewarp(f_stop, fs)
        f_c = _unwarp(math.sqrt(wp * ws), fs)
        if kind == 'butter':
            n = math.log10(10 ** (attenuation_db / 10) - 1) / (2 * math.log10(ws / math.sqrt(wp * ws)))
        else:
            from scipy.signal import ellipord
            n, _ = ellipord(f_pass, f_stop, ripple_for_attenuation(attenuation_db),
                            attenuation_db, fs=fs)
        n = _odd_ceil(n)
        if n > MAX_ORDER:
            raise ValueError(f"needs order {n} (max {MAX_ORDER}): widen the "
                             "transition band" + (" or use the elliptic design"
                                                  if kind == 'butter' else ""))
        for _ in range(4):                       # guard against rounding at the edges
            d = cls(fs, f_c, n, kind, attenuation_db)
            if d.f_pass >= f_pass * (1 - 1e-9) and d.f_stop <= f_stop * (1 + 1e-9):
                return d
            n += 2
        return d

    # ── frequency domain ─────────────────────────────────────────────────

    def freq_response(self, f, impl='float64'):
        """(H_LP, H_HP) at f [Hz], with the coefficients of ``impl`` (an Impl,
        a format, or a number of coefficient bits)."""
        if isinstance(impl, str):
            _check_fmt(impl)
        w = 2 * np.pi * np.asarray(f, dtype=float) / self.fs
        lp, hp = self._pair_resp(w, impl)
        return lp, hp

    def freq_response_outputs(self, f, impl='float64'):
        return list(self.freq_response(f, impl))

    def stopband_db(self, impl='float64', n=8192):
        """Worst stopband gain of (LP, HP) in dB with the coefficients of impl."""
        f_lp = np.linspace(self.f_stop, self.fs / 2, n)
        f_hp = np.linspace(0.0, self.f_pass, n)
        lp = self.freq_response(f_lp, impl)[0]
        hp = self.freq_response(f_hp, impl)[1]
        return (float(20 * np.log10(np.max(np.abs(lp)) + 1e-300)),
                float(20 * np.log10(np.max(np.abs(hp)) + 1e-300)))

    @property
    def multiplies(self):
        return sum(len(s) for s in self.branch0 + self.branch1)

    # ── time domain ──────────────────────────────────────────────────────

    def simulate(self, x, impl='float64', ef=None, init=None):
        """(lp, hp) for a float signal x in [−1, 1), modelling the C code.
        ``init`` (float) starts from the steady state of that input level."""
        impl = self.resolve(impl, ef)
        x0 = None if init is None else quantize([init], impl)[0]
        lp, hp = self.simulate_raw(quantize(x, impl), impl, init=x0)
        return dequantize(lp, impl), dequantize(hp, impl)

    def simulate_raw(self, xq, impl='float64', ef=None, init=None, stats=None):
        """Bit-exact (lp, hp) on data words (ints for the Q formats)."""
        impl = self.resolve(impl, ef)
        lp, hp = self._pair_run(xq, impl, init, stats)
        return lp, hp

    def simulate_outputs(self, x, impl='float64', init=None):
        return list(self.simulate(x, impl, init=init))

    def simulate_raw_outputs(self, xq, impl='float64', init=None, stats=None):
        return list(self.simulate_raw(xq, impl, init=init, stats=stats))

    def settle_samples(self):
        return self._pair_settle()

    def step_test(self, impl='float64', ef=None, amplitude=0.5, n=None):
        """
        Step through the float64 reference and the ``fmt`` implementation.
        Returns x, the LP/HP reference and implementation outputs, and per
        output the mean and RMS error over the last quarter (LSB for the Q
        formats, absolute for float).
        """
        need = self.settle_samples()
        if n is None:
            n = int(min(MAX_SIM, max(2048, need * 4 // 3 + 256)))
        imp = self.resolve(impl, ef)
        x = np.full(n, float(amplitude))
        ref = self.simulate(x, 'float64')
        res = ref if imp.data == 'float64' else self.simulate(x, imp)
        tail = slice(3 * n // 4, n)
        unit = lsb(imp) if imp.fixed else 1.0
        out = dict(x=x, n=n, settled=need <= 3 * n // 4,
                   unit=('LSB' if imp.fixed else ''))
        for name, r, i in (('lp', ref[0], res[0]), ('hp', ref[1], res[1])):
            e = i[tail] - r[tail]
            out[name + '_ref'], out[name + '_impl'] = r, i
            out[name + '_dc_err'] = float(np.mean(e)) / unit
            out[name + '_rms'] = float(np.sqrt(np.mean(e ** 2))) / unit
        return out

    # ── text and C ───────────────────────────────────────────────────────

    def describe(self, impl='float64', ef=None):
        impl = as_impl(impl, ef)
        lines = [f"{_KIND_NAME[self.kind]} LP/HP pair   N = {self.order}   "
                 f"fs = {self.fs:g} Hz",
                 f"f_c = {self.f_c:g} Hz  (−3 dB, both outputs)",
                 f"LP pass / HP stop edge  {self.f_pass:.6g} Hz    "
                 f"LP stop / HP pass edge  {self.f_stop:.6g} Hz",
                 (f"stopband attenuation {self.attenuation_db:g} dB, "
                  f"passband ripple {self.ripple_db:.3g} dB  (both outputs)"
                  if self.kind == 'ellip' else
                  f"edges where each output is {self.attenuation_db:g} dB down "
                  "(monotonic, no ripple)"), "",
                 "H_LP = (A0 + A1) / 2      H_HP = "
                 + ("(A0 − A1) / 2" if self.hp_sign > 0 else "(A1 − A0) / 2"),
                 f"{self.multiplies} multiplies per sample for both outputs", ""]
        for name, secs in (("A0", self.branch0), ("A1", self.branch1)):
            lines.append(f"{name}(z):" + ("  1  (identity)" if not secs else ""))
            for k, sec in enumerate(secs):
                lines.append("  " + _sec_text(k, sec, impl))
        return lines

    def c_code(self, impl='Q15', ef=None, prefix='lphp', extra=None):
        """Self-contained C header computing both outputs."""
        impl = self.resolve(impl, ef)
        body = [f"{_KIND_NAME[self.kind]}, order {self.order}, -3 dB at "
                f"{self.f_c:g} Hz, fs = {self.fs:g} Hz",
                f"stopband {self.attenuation_db:g} dB on both outputs; "
                f"edges {self.f_pass:.6g} / {self.f_stop:.6g} Hz",
                "LP = (A0 + A1)/2,  HP = " + ("(A0 - A1)/2" if self.hp_sign > 0
                                              else "(A1 - A0)/2")
                + "   (power complementary)"]
        return self._pair_c(impl, prefix, "Low-pass / high-pass pair — allpass form", body,
                            "AllpassLPHP.simulate()", extra)


accept_fmt_methods(AllpassLPHP)

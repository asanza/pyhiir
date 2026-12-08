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
    lp, hp = f.simulate(x, fmt='Q31', ef=True)
    open('lphp.h', 'w').write(f.c_code(fmt='Q31'))

    g = AllpassLPHP.from_spec(fs=48000, f_pass=900, f_stop=1100, attenuation_db=70)
"""

import math
import numpy as np

from .fixedpoint import (
    FORMATS, _FB, _CTYPE, _check_fmt, lsb, quantize, dequantize, _rounder,
    _half, _to31, _from31, _branch_resp, _make_secs, _run_chain,
    _flit, _c_common, _c_sec_call, _c_finish, _c_banner, _sec_text,
)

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


class AllpassLPHP:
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

    def _branches(self, w, fmt):
        return _branch_resp(self.branch0, w, fmt), _branch_resp(self.branch1, w, fmt)

    def freq_response(self, f, fmt='float64'):
        """(H_LP, H_HP) at f [Hz], with the coefficients of ``fmt``."""
        _check_fmt(fmt)
        w = 2 * np.pi * np.asarray(f, dtype=float) / self.fs
        a0, a1 = self._branches(w, fmt)
        return (a0 + a1) / 2, self.hp_sign * (a0 - a1) / 2

    def stopband_db(self, fmt='float64', n=8192):
        """Worst stopband gain of (LP, HP) in dB with the coefficients of fmt."""
        f_lp = np.linspace(self.f_stop, self.fs / 2, n)
        f_hp = np.linspace(0.0, self.f_pass, n)
        lp = self.freq_response(f_lp, fmt)[0]
        hp = self.freq_response(f_hp, fmt)[1]
        return (float(20 * np.log10(np.max(np.abs(lp)) + 1e-300)),
                float(20 * np.log10(np.max(np.abs(hp)) + 1e-300)))

    @property
    def multiplies(self):
        return sum(len(s) for s in self.branch0 + self.branch1)

    # ── time domain ──────────────────────────────────────────────────────

    def simulate(self, x, fmt='float64', ef=True):
        """(lp, hp) for a float signal x in [−1, 1), modelling the C code."""
        lp, hp = self.simulate_raw(quantize(x, fmt), fmt, ef)
        return dequantize(lp, fmt), dequantize(hp, fmt)

    def simulate_raw(self, xq, fmt='float64', ef=True):
        """Bit-exact (lp, hp) on data words (ints for the Q formats)."""
        _check_fmt(fmt)
        A0 = _make_secs(self.branch0, fmt, ef)
        A1 = _make_secs(self.branch1, fmt, ef)
        lp, hp = [], []
        if fmt in _FB:
            fb = _FB[fmt]
            for x in np.asarray(xq).tolist():
                v = _to31(x, fb)
                a, b = _run_chain(A0, v), _run_chain(A1, v)
                d = a - b if self.hp_sign > 0 else b - a
                lp.append(_from31(_half(a + b), fb))
                hp.append(_from31(_half(d), fb))
            return np.asarray(lp, np.int64), np.asarray(hp, np.int64)
        r = _rounder(fmt)
        for x in np.asarray(xq).tolist():
            a, b = _run_chain(A0, x), _run_chain(A1, x)
            d = a - b if self.hp_sign > 0 else b - a
            lp.append(r(r(a + b) * 0.5))
            hp.append(r(r(d) * 0.5))
        dt = np.float32 if fmt == 'float32' else float
        return np.asarray(lp, dt), np.asarray(hp, dt)

    def settle_samples(self):
        z = []
        for sec in self.branch0 + self.branch1:
            if len(sec) == 1:
                z.append(abs(sec[0]))
            else:
                z.append(math.sqrt(abs(sec[1])))
        rmax = max(z) if z else 0.0
        tau = 1.0 / max(1e-12, 1.0 - rmax)
        return int(12 * tau) + 64

    def step_test(self, fmt='float64', ef=True, amplitude=0.5, n=None):
        """
        Step through the float64 reference and the ``fmt`` implementation.
        Returns x, the LP/HP reference and implementation outputs, and per
        output the mean and RMS error over the last quarter (LSB for the Q
        formats, absolute for float).
        """
        need = self.settle_samples()
        if n is None:
            n = int(min(MAX_SIM, max(2048, need * 4 // 3 + 256)))
        x = np.full(n, float(amplitude))
        ref = self.simulate(x, 'float64')
        impl = ref if fmt == 'float64' else self.simulate(x, fmt, ef)
        tail = slice(3 * n // 4, n)
        unit = lsb(fmt) if fmt in _FB else 1.0
        out = dict(x=x, n=n, settled=need <= 3 * n // 4,
                   unit=('LSB' if fmt in _FB else ''))
        for name, r, i in (('lp', ref[0], impl[0]), ('hp', ref[1], impl[1])):
            e = i[tail] - r[tail]
            out[name + '_ref'], out[name + '_impl'] = r, i
            out[name + '_dc_err'] = float(np.mean(e)) / unit
            out[name + '_rms'] = float(np.sqrt(np.mean(e ** 2))) / unit
        return out

    # ── text and C ───────────────────────────────────────────────────────

    def describe(self, fmt='float64', ef=True):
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
                lines.append("  " + _sec_text(k, sec, fmt))
        return lines

    def c_code(self, fmt='Q15', ef=True, prefix='lphp'):
        """Self-contained C header computing both outputs."""
        _check_fmt(fmt)
        T = _CTYPE[fmt]
        fixed = fmt in _FB
        body = [f"{_KIND_NAME[self.kind]}, order {self.order}, -3 dB at "
                f"{self.f_c:g} Hz, fs = {self.fs:g} Hz",
                f"stopband {self.attenuation_db:g} dB on both outputs; "
                f"edges {self.f_pass:.6g} / {self.f_stop:.6g} Hz",
                "LP = (A0 + A1)/2,  HP = " + ("(A0 - A1)/2" if self.hp_sign > 0
                                              else "(A1 - A0)/2")
                + "   (power complementary)"]
        L = _c_banner("Low-pass / high-pass pair — allpass form", body, fmt, ef,
                      usage="static @p@_state_t s;  @p@_init(&s);  "
                            "@p@_process(&s, x, &lp, &hp);",
                      source="AllpassLPHP.simulate()")
        L += _c_common(fmt, ef, with_ap=True)
        L += ["typedef struct {"]
        for tag, secs in (("a", self.branch0), ("b", self.branch1)):
            for k, sec in enumerate(secs):
                L.append(f"    @p@_ap{len(sec)}_t {tag}{k};")
        if not self.branch0 and not self.branch1:
            L.append("    int unused;")
        L += ["} @p@_state_t;", "",
              "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
              f"static inline void @p@_process(@p@_state_t *s, {T} xin, {T} *lp, {T} *hp)",
              "{"]
        L.append("    int32_t x = @p@_in(xin);" if fixed else f"    {T} x = xin;")
        R = "int32_t" if fixed else T
        L.append(f"    {R} a = x, b = x;")
        for tag, var, secs in (("a", "a", self.branch0), ("b", "b", self.branch1)):
            for k, sec in enumerate(secs):
                L.append("    " + _c_sec_call(f"{tag}{k}", sec, var, fmt))
        d = "a - b" if self.hp_sign > 0 else "b - a"
        if fixed:
            d64 = "(int64_t)a - b" if self.hp_sign > 0 else "(int64_t)b - a"
            L += ["    *lp = @p@_out(@p@_half((int64_t)a + b));",
                  f"    *hp = @p@_out(@p@_half({d64}));"]
        else:
            L += [f"    *lp = (a + b) * {_flit(0.5, fmt)};",
                  f"    *hp = ({d}) * {_flit(0.5, fmt)};"]
        L.append("}")
        return _c_finish(L, prefix)

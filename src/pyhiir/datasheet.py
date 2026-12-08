"""
datasheet.py — what a filter implementation achieves, as numbers.

    ds = build(design, impl, level=1.0, target='cortex-m4', clock_hz=48e6)
    for sec in ds.sections:
        for r in sec.rows:
            print(sec.title, r.name, r.ideal, r.impl, r.unit, r.cond)

No pass / fail verdicts: the datasheet states what the implementation does,
next to the ideal filter (float64, exact coefficients), with conditions and a
plain explanation of every parameter (``HELP``).  The engineer decides whether
it fits the application.

Only defects no application can accept are flagged (``Datasheet.critical``):

    unstable       a pole on or outside the unit circle after quantisation
    not bit-exact  the C code differs from the analysed model (host, target)
    saturation     internal saturation at the configured input level
    overflow osc.  large-scale oscillation from full-scale states, zero input
    real time      CPU load ≥ 100 % at the configured clock

The terms follow ADC / DAC filter datasheets: passband edge and ripple,
−3 dB / −0.1 dB bandwidths, stopband edge and attenuation, group delay,
SNR / ENOB / SFDR / THD / SINAD, settling time and overshoot.
"""
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .analysis import (node_gains, worst_case_input, _stress_inputs, predict_noise,
                       measure_noise, wordlength_sweep, zero_input_runs, _period, _tau,
                       _sim_cap, terms_freq, _jsonable)
from .fixedpoint import (Impl, as_impl, quantize, lsb, _coef_values, _sec_radius,
                         _DP_FRACS)


class Cancelled(Exception):
    """Raised when progress() asks to stop."""


# ═══════════════════════════════════════════════════════════════════════════
# Result types
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Row:
    key: str
    name: str
    ideal: str
    impl: str
    unit: str = ''
    cond: str = ''
    v: Optional[float] = None        # implemented value (for tests / plots)
    iv: Optional[float] = None       # ideal value
    crit: bool = False               # part of a critical defect

    @property
    def help(self):
        return HELP.get(self.key.split(':')[0], '')


@dataclass
class Section:
    key: str
    title: str
    rows: list = field(default_factory=list)
    intro: str = ''
    table: Optional[dict] = None     # extra table: dict(cols=[...], rows=[[...], ...])


@dataclass
class Critical:
    key: str
    title: str
    text: str


@dataclass
class Datasheet:
    title: str
    spec: dict
    impl: dict
    label: str
    level_db: float
    sections: list
    critical: list
    notes: list
    plots: dict
    comparison: list = field(default_factory=list)
    target: Optional[dict] = None
    runtime_s: float = 0.0
    fs: float = 0.0

    def row(self, key):
        for s in self.sections:
            for r in s.rows:
                if r.key == key:
                    return r
        return None

    def section(self, key):
        return next((s for s in self.sections if s.key == key), None)

    def key_figures(self):
        """The few lines that summarise the datasheet (header comments)."""
        out = []
        for s in self.sections:
            for r in s.rows:
                if r.key.split(':')[0] in _KEY_FIGURES and r.impl not in ('', '—'):
                    out.append(f"{r.name}: {r.impl}{(' ' + r.unit) if r.unit else ''}"
                               + (f"  ({r.cond})" if r.cond and len(r.cond) < 40 else ""))
        return out

    def to_dict(self, with_plots=False):
        d = dict(title=self.title, fs=self.fs, spec=self.spec, impl=self.impl, label=self.label,
                 level_db=self.level_db, runtime_s=self.runtime_s,
                 critical=[c.__dict__ for c in self.critical], notes=list(self.notes),
                 sections=[dict(key=s.key, title=s.title, intro=s.intro, table=s.table,
                                rows=[dict(r.__dict__, help=r.help) for r in s.rows])
                           for s in self.sections],
                 comparison=_jsonable(self.comparison), target=_jsonable(self.target))
        if with_plots:
            d['plots'] = _jsonable(self.plots)
        return d


_KEY_FIGURES = {'f3', 'ripple', 'atten', 'snr', 'enob', 'sfdr', 'dc', 'idle', 'max_internal',
                'max_worst', 'settle_1', 'cycles', 'load'}


# ═══════════════════════════════════════════════════════════════════════════
# How to read every parameter
# ═══════════════════════════════════════════════════════════════════════════

HELP = {
    'pb_edge': "Highest (LP) or lowest (HP) frequency of the passband, where the ripple "
               "specification applies.",
    'ripple': "Peak-to-peak variation of the gain inside the passband. It is the amplitude "
              "distortion a signal in the passband sees.",
    'f3': "Frequency where the gain is 3 dB below the passband (half power): the usual "
          "definition of the cutoff.",
    'flat': "The passband is flat within this tolerance from this frequency on (towards DC "
            "for a low-pass, towards fs/2 for a high-pass). Read the line that matches your "
            "tolerance.",
    'sb_edge': "Frequency where the stopband starts; the attenuation below applies from here on.",
    'atten': "Smallest attenuation inside the stopband: an interferer anywhere in the "
             "stopband is reduced at least this much.",
    'att_at': "Attenuation reached at this frequency. Filters without a defined stopband "
              "edge are specified this way.",
    'rolloff': "Asymptotic slope of the attenuation far from the cutoff.",
    'gain_ref': "Gain where the passband is flattest (DC for a low-pass, fs/2 for a "
                "high-pass). Allpass-based structures keep it exact whatever the "
                "coefficient rounding.",
    'gd_ref': "Delay of a narrowband signal at this frequency, in samples and seconds.",
    'gd_var': "Largest minus smallest group delay inside the passband: the phase "
              "distortion. IIR filters are not linear phase; 0 would be.",
    'unity': "Frequencies passed with a gain of exactly 1 (moving average): a grid "
             "frequency and its harmonics are not changed.",
    'noise_pb': "Quantisation noise power that lands in the passband, relative to a "
                "full-scale sine (0 dBFS). The ideal column is the unavoidable floor: an "
                "exact filter followed by one rounding of the output.",
    'snr': "Signal-to-noise ratio for a full-scale sine in the passband. Lower the signal "
           "by X dB and the SNR drops by X dB.",
    'enob': "Effective number of bits: the SNR expressed as the resolution of an ideal "
            "quantiser, (SNR − 1.76 dB) / 6.02 dB.",
    'noise_sb': "Quantisation noise in the stopband. It sets a floor the stopband "
                "attenuation cannot go below.",
    'atten_eff': "Stopband attenuation actually seen for a full-scale input: the smaller of "
                 "the response's attenuation and the stopband noise floor.",
    'noise_all': "Total output noise over 0 … fs/2, measured bit-exact against the exact "
                 "filter, and as predicted from the noise transfer functions.",
    'dc': "Constant offset the arithmetic adds to the output (floor rounding biases it "
          "downwards; error feedback and round-to-nearest remove it).",
    'sfdr': "Spurious-free dynamic range: carrier to the largest other spectral line, with "
            "a sine in the passband. Shows tones the quantisation creates.",
    'thd': "Total harmonic distortion: power of harmonics 2 … 5 relative to the carrier.",
    'sinad': "Signal to noise-and-distortion: carrier to everything else (except DC).",
    'idle': "Output with zero input, after the filter has been excited: a limit cycle is a "
            "small oscillation that never dies out. 0 means it decays to exactly zero.",
    'deadband': "Largest error left when a constant input is reached from nearby: the "
                "output can stick this far from the right value.",
    'overflow_osc': "Output with zero input after starting from random full-scale states. "
                    "Anything left after the decay time is a large-scale (overflow) "
                    "oscillation.",
    'denormal': "Time for the states to decay into the denormal range after silence "
                "(floating point). Some cores slow down there.",
    'max_internal': "Largest input level that cannot saturate any internal node, for any "
                    "input sequence (worst case = L1 gain). Each guard bit adds 6 dB.",
    'max_sine': "Largest sine level that cannot clip the output (peak gain of the filter).",
    'max_worst': "Largest input level for which no input sequence can clip the output (L1 "
                 "gain of the output). Full-scale steps or square waves come close to it.",
    'sat_level': "Internal saturations found when the worst-case sequence is run at the "
                 "configured input level.",
    'clip_level': "Output samples clipped when the worst-case output sequence is run at "
                  "the configured input level.",
    'settle_1': "Time after a step until the output stays within 1 % of the step size "
                "around its final value.",
    'settle_01': "Same, within 0.1 % of the step size.",
    'settle_lsb': "Same, within 1 LSB of the data format.",
    'overshoot': "Largest excursion beyond the final value after a step, relative to the "
                 "step size (for a high-pass: below zero).",
    'startup': "Largest deviation from the settled output when the filter starts on a "
               "constant input (0.4 of full scale).",
    'latency': "Delay of the direct path of the structure (multirate / moving average).",
    'coef_fmt': "Word length and fixed-point format of the multiplier coefficients.",
    'pole_r': "Largest pole radius: below 1 the filter is stable; the distance to 1 is the "
              "stability margin.",
    'coef_need': "Fewest coefficient bits that keep the response within the stated "
                 "tolerance of the ideal one.",
    'mults': "Multiplications per input sample.",
    'code': "Flash used by the filter function (process) and the helpers it calls.",
    'state': "RAM per channel (the state structure).",
    'cycles': "Average CPU cycles per input sample, estimated from the instructions executed "
              "in an emulator. Confirm on hardware with the generated benchmark.",
    'burst': "Largest single call: the multirate blocker does its low-rate work in bursts.",
    'load': "Average cycles × sample rate / CPU clock.",
    'exact_host': "The generated C, compiled on this computer, reproduces the analysed "
                  "model bit for bit on the self-test vectors.",
    'exact_target': "The same, compiled for the target and run on its instruction set in an "
                    "emulator.",
}

SECTION_INTRO = {
    'response': "Ideal: float64 with exact coefficients. Implemented: the coefficients as "
                "rounded for this implementation.",
    'quant': "Effects of the finite word length of data and states. Noise in dBFS: 0 dBFS "
             "is the power of a full-scale sine.",
    'idle': "Behaviour without signal and with constant signals.",
    'levels': "How large the input may be. Compare them with the largest input of your "
              "application.",
    'time': "Step response (step of 0.5 of full scale) and start-up.",
    'coef': "",
    'target': "Measured on the generated code compiled for the target.",
}


# ═══════════════════════════════════════════════════════════════════════════
# Formatting
# ═══════════════════════════════════════════════════════════════════════════

def _db(x):
    return 20 * math.log10(max(abs(x), 1e-300))


def _g4(v):
    t = f"{v:#.4g}"
    return t[:-1] if t.endswith('.') else t


def fhz(f):
    if f is None or not math.isfinite(f):
        return '—'
    a = abs(f)
    if a >= 1e6:
        return f"{_g4(f / 1e6)} M"
    if a >= 1e3:
        return f"{_g4(f / 1e3)} k"
    return f"{_g4(f)} " if a >= 1e-3 else f"{f:.3g} "


def _bad(v):
    return v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(v))


def fnum(v, nd=2, none='—'):
    if _bad(v):
        return none
    t = f"{v:.{nd}f}"
    return t[1:] if t.startswith('-') and float(t) == 0 else t


def fsig(v, sig=3, none='—'):
    if _bad(v):
        return none
    t = f"{v:.{sig}g}"
    if 'e+' in t:
        t = f"{v:.0f}"
    return t[1:] if t.startswith('-') and float(t) == 0 else t


def ftime(n, fs):
    if n is None:
        return '—'
    t = n / fs
    if t >= 1:
        return f"{t:.3g} s"
    if t >= 1e-3:
        return f"{t * 1e3:.3g} ms"
    return f"{t * 1e6:.3g} µs"


def _hz_row(key, name, fi, fv, fs, cond=''):
    c = cond + ("; " if cond else "") + (f"{fv / fs:.4g}·fs" if fv else "")
    ui = fhz(fi).strip()
    uv = fhz(fv).strip()
    unit = 'Hz'
    for pre in ('k', 'M'):                 # show the SI prefix in the unit column
        if ui.endswith(pre) and uv.endswith(pre):
            ui, uv, unit = ui[:-1].strip(), uv[:-1].strip(), pre + 'Hz'
    return Row(key, name, ui, uv, unit, c, v=fv, iv=fi)


# ═══════════════════════════════════════════════════════════════════════════
# Frequency response
# ═══════════════════════════════════════════════════════════════════════════

def output_kinds(design):
    """[(output name, 'lp' | 'hp')]."""
    if design.outputs == ('lp', 'hp'):
        return [('lp', 'lp'), ('hp', 'hp')]
    return [(o, 'hp') for o in design.outputs]


def _fc(design):
    return getattr(design, 'f_c', None) or design.f3db() or design.fs / 100


def freq_grid(design, n=12000):
    fs = design.fs
    lo = max(fs * 1e-7, _fc(design) / 1e4)
    return np.unique(np.concatenate([np.geomspace(lo, fs / 2, n), np.linspace(lo, fs / 2, n)]))


def responses(design, f, impl):
    return list(zip(design.outputs, design.freq_response_outputs(f, impl)))


def phase_and_delay(h, w, latency=0, floor_db=-60):
    """Unwrapped phase (latency removed) and group delay [samples], blanked
    where the magnitude is below floor_db (near zeros both are noise)."""
    resid = h * np.exp(1j * w * latency)
    ph = np.unwrap(np.angle(resid))
    gd = latency - np.gradient(ph, w)
    mag = np.abs(h)
    low = mag < np.max(mag) * 10 ** (floor_db / 20)
    low = low | np.r_[low[1:], False] | np.r_[False, low[:-1]]
    ph, gd = ph.copy(), gd.copy()
    ph[low] = np.nan
    gd[low] = np.nan
    return ph, gd


def _flat_edge(f, db, tol, kind):
    """LP: highest f with |gain| within tol all the way from DC.  HP: lowest f
    with the gain within tol all the way up to fs/2."""
    bad = np.abs(db) > tol
    if kind == 'lp':
        idx = np.nonzero(bad)[0]
        return float(f[idx[0] - 1]) if len(idx) and idx[0] > 0 else (None if len(idx) else float(f[-1]))
    idx = np.nonzero(bad)[0]
    return float(f[idx[-1] + 1]) if len(idx) and idx[-1] + 1 < len(f) else (None if len(idx) else float(f[0]))


def _cross(f, db, level, kind):
    """Frequency where the gain crosses `level` dB (LP: first from DC; HP:
    last from fs/2), interpolated in log frequency."""
    below = db <= level
    if kind == 'lp':
        idx = np.nonzero(below)[0]
        if not len(idx) or idx[0] == 0:
            return None
        i = idx[0]
        j = i - 1
    else:
        idx = np.nonzero(below)[0]
        if not len(idx) or idx[-1] == len(f) - 1:
            return None
        j = idx[-1]
        i = j + 1
    a, b = db[j], db[i]
    t = 0.0 if a == b else (level - a) / (b - a)
    return float(np.exp(np.log(f[j]) + t * (np.log(f[i]) - np.log(f[j]))))


def _bands(design, name, kind):
    """(passband, stopband) as (f1, f2) pairs, for noise integration."""
    fs = design.fs
    if hasattr(design, 'f_pass') and getattr(design, 'kind', '') == 'ellip':
        lp_pass, lp_stop = (0.0, design.f_pass), (design.f_stop, fs / 2)
        return (lp_pass, lp_stop) if kind == 'lp' else ((design.f_stop, fs / 2), (0.0, design.f_pass))
    if hasattr(design, 'f_pass'):                      # Butterworth LP / HP
        fc = design.f_c
        return (((0.0, fc), (design.f_stop, fs / 2)) if kind == 'lp'
                else ((fc, fs / 2), (0.0, design.f_pass)))
    f3 = design.f3db() or _fc(design)
    return (f3, fs / 2), (0.0, f3 / 10)


def _response_section(design, impl, f, plots):
    fs = design.fs
    w = 2 * np.pi * f / fs
    ideal = dict(responses(design, f, 'float64'))
    got = dict(responses(design, f, impl))
    lat = getattr(design, 'latency', 0) or 0
    ellip = getattr(design, 'kind', '') == 'ellip'
    multi = len(design.outputs) > 1
    rows = []
    pr = dict(f=f, outputs=[], gd=[])
    for name, kind in output_kinds(design):
        sfx = f" — {name.upper()}" if multi else ""
        k = f":{name}"
        hi, hv = ideal[name], got[name]
        di, dv = 20 * np.log10(np.abs(hi) + 1e-300), 20 * np.log10(np.abs(hv) + 1e-300)
        pb, sb = _bands(design, name, kind)
        in_pb = (f >= max(pb[0], f[0])) & (f <= pb[1])
        in_sb = (f >= sb[0]) & (f <= sb[1])
        marks = dict(kind=kind, pb=pb, sb=sb)
        # passband gain at the reference frequency
        ref_i = 0 if kind == 'lp' else -1
        rows.append(Row('gain_ref' + k, f"Passband gain at {'DC' if kind == 'lp' else 'fs/2'}{sfx}",
                        fnum(di[ref_i], 4), fnum(dv[ref_i], 4), 'dB', v=float(dv[ref_i]),
                        iv=float(di[ref_i])))
        if ellip:
            rows.append(_hz_row('pb_edge' + k, f"Passband edge{sfx}", pb[1] if kind == 'lp' else pb[0],
                                pb[1] if kind == 'lp' else pb[0], fs))
            ri = float(np.ptp(di[in_pb])) if in_pb.any() else None
            rv = float(np.ptp(dv[in_pb])) if in_pb.any() else None
            rows.append(Row('ripple' + k, f"Passband ripple{sfx}", fsig(ri, 3), fsig(rv, 3), 'dB',
                            "peak-to-peak, " + ("DC … f_p" if kind == 'lp' else "f_p … fs/2"),
                            v=rv, iv=ri))
            marks['ripple'] = ri
        rows.append(_hz_row('f3' + k, f"−3 dB frequency{sfx}", _cross(f, di, -3.0103, kind),
                            _cross(f, dv, -3.0103, kind), fs))
        if not ellip:
            for tol in (1.0, 0.1, 0.01):
                fi, fv = _flat_edge(f, di, tol, kind), _flat_edge(f, dv, tol, kind)
                where = "DC … f" if kind == 'lp' else "f … fs/2"
                rows.append(_hz_row(f'flat:{tol}{k}', f"Flat within ±{tol:g} dB{sfx}", fi, fv, fs, where))
        if ellip:
            se = sb[0] if kind == 'lp' else sb[1]
            rows.append(_hz_row('sb_edge' + k, f"Stopband edge{sfx}", se, se, fs))
            ai = -float(np.max(di[in_sb])) if in_sb.any() else None
            av = -float(np.max(dv[in_sb])) if in_sb.any() else None
            rows.append(Row('atten' + k, f"Stopband attenuation{sfx}", fnum(ai, 1), fnum(av, 1), 'dB',
                            "minimum over " + ("f_s … fs/2" if kind == 'lp' else "DC … f_s"),
                            v=av, iv=ai))
            marks['atten'] = ai
        elif hasattr(design, 'f_pass'):                # Butterworth LP / HP
            for a in (20, 40, 60, design.attenuation_db):
                fi, fv = _cross(f, di, -a, kind), _cross(f, dv, -a, kind)
                if fi is None and fv is None:
                    continue
                rows.append(_hz_row(f'att_at:{a}{k}', f"Attenuation {a:g} dB at{sfx}", fi, fv, fs))
            ai = -float(np.max(di[in_sb])) if in_sb.any() else None
            av = -float(np.max(dv[in_sb])) if in_sb.any() else None
            rows.append(Row('atten' + k, f"Stopband attenuation{sfx}", fnum(ai, 1), fnum(av, 1), 'dB',
                            "minimum over " + ("f_s … fs/2" if kind == 'lp' else "DC … f_s")
                            + f", f_s = {fhz(sb[0] if kind == 'lp' else sb[1])}Hz", v=av, iv=ai))
            marks['atten'] = ai
        else:                                          # DC blockers
            hi0 = design.freq_response_outputs(np.array([0.0]), 'float64')[0][0]
            hv0 = design.freq_response_outputs(np.array([0.0]), impl)[0][0]
            fz = lambda h: '∞' if abs(h) < 1e-12 else fnum(-_db(h), 1)
            rows.append(Row('att_at:dc' + k, f"Attenuation at DC{sfx}", fz(hi0), fz(hv0), 'dB',
                            "∞: an exact zero at DC" if abs(hv0) < 1e-12 else "",
                            v=-_db(hv0), iv=-_db(hi0)))
            f3 = design.f3db() or _fc(design)
            for div in (10, 100):
                fq = np.array([f3 / div])
                a_i = -_db(design.freq_response_outputs(fq, 'float64')[0][0])
                a_v = -_db(design.freq_response_outputs(fq, impl)[0][0])
                rows.append(Row(f'att_at:{div}{k}', f"Attenuation at f₋₃/{div}{sfx}", fnum(a_i, 1),
                                fnum(a_v, 1), 'dB', f"{fhz(f3 / div)}Hz", v=a_v, iv=a_i))
        order = getattr(design, 'order', None)
        if order and getattr(design, 'kind', '') in ('butter', 'allpass'):
            rows.append(Row('rolloff' + k, f"Roll-off{sfx}", f"{6 * order}", f"{6 * order}",
                            'dB/octave', f"order {order}"))
        if getattr(design, 'kind', '') == 'ma':
            rows.append(Row('unity' + k, f"Unity gain at{sfx}", f"k · {fhz(fs / design.M)}Hz",
                            f"k · {fhz(fs / design.M)}Hz", '', "fs / M and its multiples"))
        # group delay
        _, gi = phase_and_delay(hi, w, 0)
        _, gv = phase_and_delay(hv, w, 0)
        pr['gd'].append((name, gi, gv))
        ref = 0 if kind == 'lp' else -1
        rows.append(Row('gd_ref' + k, f"Group delay at {'DC' if kind == 'lp' else 'fs/2'}{sfx}",
                        fnum(gi[ref], 2), fnum(gv[ref], 2), 'samples',
                        ftime(gv[ref], fs) if np.isfinite(gv[ref]) else '', v=float(gv[ref]),
                        iv=float(gi[ref])))
        sel = in_pb & np.isfinite(gi) & np.isfinite(gv)
        if sel.any():
            vi, vv = float(np.ptp(gi[sel])), float(np.ptp(gv[sel]))
            rows.append(Row('gd_var' + k, f"Group-delay variation in the passband{sfx}",
                            fnum(vi, 2), fnum(vv, 2), 'samples',
                            f"{fhz(pb[0])}Hz … {fhz(pb[1])}Hz", v=vv, iv=vi))
        pr['outputs'].append((name, kind, di, dv, marks))
    if lat:
        rows.append(Row('latency', "Delay of the direct path", str(lat), str(lat), 'samples',
                        ftime(lat, fs)))
    plots['response'] = pr
    return Section('response', "Frequency response", rows, SECTION_INTRO['response'])


# ═══════════════════════════════════════════════════════════════════════════
# Quantisation: noise, DC, spurs
# ═══════════════════════════════════════════════════════════════════════════

_trapz = getattr(np, 'trapezoid', None) or np.trapz


def _pred_band(design, impl, oname, band, model):
    """Predicted noise power of output oname inside band [Hz]."""
    fs = design.fs
    w1, w2 = 2 * np.pi * band[0] / fs, 2 * np.pi * band[1] / fs
    if w2 <= w1:
        return 0.0
    w = np.linspace(w1, w2, 4097)
    p = 0.0
    for qp in model['qpoints']:
        terms = qp['paths'].get(oname)
        if terms:
            p += qp['var'] * float(_trapz(np.abs(terms_freq(terms, w)) ** 2, w)) / np.pi
    return p


def _meas_band(m, band):
    f, psd = np.asarray(m['f']), np.asarray(m['psd'])
    df = f[1] - f[0]
    sel = (f >= band[0]) & (f <= band[1])
    if sel.sum() >= 3:
        return float(_trapz(psd[sel], f[sel]))
    k = int(np.argmin(np.abs(f - 0.5 * (band[0] + band[1]))))
    return float(psd[k] * (band[1] - band[0])) if df > 0 else 0.0


def noise_level(design, impl, gains):
    """Busy white-noise level that cannot clip or saturate."""
    outs = [g['l1'] for g in gains if g['kind'] == 'output'] or [1.0]
    lvl = min(0.5, 0.9 / max(outs))
    if impl.fixed and design.uses_guard(impl):
        nodes = [g['l1'] for g in gains if g['kind'] == 'node'] or [1.0]
        lvl = min(lvl, 0.9 * 2 ** impl.guard / max(nodes))
    return lvl


def sine_test(design, impl, out_index, f_target, level_db=-1.0, band=None):
    """Coherent sine through the implementation: SFDR, THD, SINAD [dB], and
    with band=(f1, f2) the SNR inside that band scaled to a 0 dBFS sine."""
    fs = design.fs
    N = int(2 ** math.ceil(math.log2(max(8192, 12 * fs / max(f_target, 1e-12)))))
    N = min(N, 1 << 16)
    k = int(round(f_target * N / fs)) | 1
    k = max(3, min(k, N // 2 - 1 if (N // 2 - 1) % 2 else N // 2 - 3))
    settle = int(min(design.settle_samples(), 1 << 18))
    n = np.arange(settle + N)
    A = 10 ** (level_db / 20)
    x = A * np.sin(2 * np.pi * k * n / N)
    y = design.simulate_outputs(x, impl)[out_index][-N:]
    P = np.abs(np.fft.rfft(y)) ** 2
    carrier = P[k]
    mask = np.ones(len(P), bool)
    mask[0] = False
    mask[k] = False
    others = P[mask]
    spur_i = int(np.nonzero(mask)[0][np.argmax(others)])
    harm = []
    for h in range(2, 6):
        b = (h * k) % N
        b = N - b if b > N // 2 else b
        if b not in (0, k):
            harm.append(P[b])
    tiny = carrier * 1e-30
    snr_band = None
    if band is not None:
        fb = np.arange(len(P)) * fs / N
        sel = mask & (fb >= band[0]) & (fb <= band[1])
        harm_bins = {(h * k) % N for h in range(2, 6)} | {N - (h * k) % N for h in range(2, 6)}
        sel[[b for b in harm_bins if b < len(P)]] = False
        snr_band = 10 * math.log10(carrier / max(np.sum(P[sel]), tiny)) - level_db
    return dict(snr_band=snr_band, f=k * fs / N, N=N, level_db=level_db,
                sfdr=10 * math.log10(carrier / max(np.max(others), tiny)),
                thd=10 * math.log10(max(sum(harm), tiny) / carrier),
                sinad=10 * math.log10(carrier / max(np.sum(others), tiny)),
                spur_f=spur_i * fs / N,
                spectrum=(np.arange(len(P)) * fs / N, 10 * np.log10(P / carrier + 1e-30)),
                settled=settle >= design.settle_samples())


def _sine_freq(design, name, kind):
    fs = design.fs
    pb, _ = _bands(design, name, kind)
    if kind == 'lp':
        return max(pb[1] / 3, fs * 1e-5)
    return min(math.sqrt(max(pb[0], fs * 1e-5) * fs / 2), fs / 7)


def _quant_section(design, impl, gains, plots):
    fs = design.fs
    model = design.analysis_model(impl)
    tv = bool(model.get('time_varying'))
    pred = predict_noise(design, impl) if impl.fixed and not tv else None
    lvl = noise_level(design, impl, gains)
    meas = measure_noise(design, impl, lvl, n=1 << 15)
    q = lsb(impl) if impl.fixed else None
    multi = len(design.outputs) > 1
    rows = []
    pn = []
    psine = []
    for idx, (name, kind) in enumerate(output_kinds(design)):
        sfx = f" — {name.upper()}" if multi else ""
        k = f":{name}"
        pb, sb = _bands(design, name, kind)
        m = meas[name]
        if pred is not None:
            p_pb = _pred_band(design, impl, name, pb, model)
            p_sb = _pred_band(design, impl, name, sb, model)
            src = "predicted"
        else:
            p_pb, p_sb = _meas_band(m, pb), _meas_band(m, sb)
            src = "measured"
            if not impl.fixed:
                src += f" with white input at {_db(lvl):.0f} dBFS (float noise scales with the signal)"
        floor = (q * q / 12) if impl.fixed else None
        fl_pb = floor * (pb[1] - pb[0]) / (fs / 2) if floor else None
        fl_sb = floor * (sb[1] - sb[0]) / (fs / 2) if floor else None
        dbfs = lambda p: 10 * math.log10(max(p, 1e-300) / 0.5) if p is not None else None
        n_pb, n_sb = dbfs(p_pb), dbfs(p_sb)
        i_pb, i_sb = dbfs(fl_pb) if fl_pb else None, dbfs(fl_sb) if fl_sb else None
        band = lambda b: f"{fhz(b[0])}Hz … {fhz(b[1])}Hz"
        rows.append(Row('noise_pb' + k, f"Noise in the passband{sfx}", fnum(i_pb, 1), fnum(n_pb, 1),
                        'dBFS', f"{band(pb)}, {src}", v=n_pb, iv=i_pb))
        snr_i, snr_v = (-i_pb if i_pb is not None else None), -n_pb
        rows.append(Row('snr' + k, f"SNR, full-scale sine{sfx}", fnum(snr_i, 1), fnum(snr_v, 1), 'dB',
                        "noise in the passband", v=snr_v, iv=snr_i))
        en = lambda s: (s - 1.76) / 6.02 if s is not None else None
        rows.append(Row('enob' + k, f"ENOB{sfx}", fnum(en(snr_i), 1), fnum(en(snr_v), 1), 'bits',
                        v=en(snr_v), iv=en(snr_i)))
        rows.append(Row('noise_sb' + k, f"Noise in the stopband{sfx}", fnum(i_sb, 1), fnum(n_sb, 1),
                        'dBFS', f"{band(sb)}, {src}", v=n_sb, iv=i_sb))
        resp = plots['response']
        att = next((mk.get('atten') for nm, _, _, dv, mk in resp['outputs'] if nm == name), None)
        if att is not None and n_sb is not None:
            dv = next(dv for nm, _, _, dv, _ in resp['outputs'] if nm == name)
            in_sb = (resp['f'] >= sb[0]) & (resp['f'] <= sb[1])
            att_v = -float(np.max(dv[in_sb])) if in_sb.any() else att
            eff = min(att_v, -n_sb)
            rows.append(Row('atten_eff' + k, f"Effective stopband attenuation{sfx}", fnum(att, 1),
                            fnum(eff, 1), 'dB', "full-scale input; limited by the stopband noise"
                            if -n_sb < att_v else "full-scale input", v=eff, iv=att))
        meas_all = dbfs(m['var'])
        cond = f"white input at {20 * math.log10(lvl):.0f} dBFS"
        if pred is not None:
            cond += f"; predicted {dbfs(pred[name]['var']):.1f} dBFS"
        rows.append(Row('noise_all' + k, f"Noise, full band, measured{sfx}",
                        fnum(dbfs(floor), 1) if floor else '—', fnum(meas_all, 1), 'dBFS', cond,
                        v=meas_all))
        if impl.fixed:
            dc_v = m['mean'] / q
            rows.append(Row('dc' + k, f"Residual DC offset{sfx}", "0", fsig(dc_v, 2), 'LSB',
                            (f"predicted {fsig(pred[name]['mean'] / q, 2)} LSB" if pred else ""),
                            v=dc_v))
        else:
            rows.append(Row('dc' + k, f"Residual DC offset{sfx}", "0", fsig(m['mean'], 2), 'FS', v=m['mean']))
        # sine test
        ft = _sine_freq(design, name, kind)
        st_v = sine_test(design, impl, idx, ft)
        st_i = sine_test(design, 'float64', idx, ft)
        cap = lambda v: '> 200' if v > 200 else fnum(v, 1)
        c = f"{fhz(st_v['f'])}Hz sine at −1 dBFS, {st_v['N']}-point FFT"
        rows.append(Row('sfdr' + k, f"SFDR{sfx}", cap(st_i['sfdr']), cap(st_v['sfdr']), 'dBc', c,
                        v=st_v['sfdr'], iv=st_i['sfdr']))
        rows.append(Row('thd' + k, f"THD{sfx}", fnum(max(st_i['thd'], -200), 1),
                        fnum(st_v['thd'], 1), 'dBc', "harmonics 2 … 5", v=st_v['thd'], iv=st_i['thd']))
        rows.append(Row('sinad' + k, f"SINAD{sfx}", cap(st_i['sinad']), fnum(st_v['sinad'], 1), 'dB',
                        v=st_v['sinad'], iv=st_i['sinad']))
        pn.append(dict(name=name, f=m['f'], psd=m['psd'],
                       pf=pred[name]['f'] if pred else None, ppsd=pred[name]['psd'] if pred else None,
                       floor=(floor / (fs / 2)) if floor else None, pb=pb, sb=sb))
        psine.append(dict(name=name, f=st_v['spectrum'][0], db=st_v['spectrum'][1],
                          carrier=st_v['f'], spur=st_v['spur_f'], sfdr=st_v['sfdr']))
        if pred is not None:
            top = sorted(pred[name]['parts'], key=lambda t: -t[1])[:3]
            tot = pred[name]['var']
            if top and tot > 0:
                plots.setdefault('noise_sources', {})[name] = [(nm, v / tot) for nm, v in top]
    plots['noise'] = pn
    plots['sine'] = psine
    intro = SECTION_INTRO['quant']
    if impl.fixed:
        intro += f" 1 LSB = 2^−{impl.fb} of full scale."
    return Section('quant', "Quantisation", rows, intro), meas


# ═══════════════════════════════════════════════════════════════════════════
# Idle behaviour
# ═══════════════════════════════════════════════════════════════════════════

def _idle(design, impl, rng):
    """dict(amp, period, n_cyc, slow, overflow, trace, steps) per output, or
    None when the run would exceed the budget."""
    tau = _tau(design)
    steps = int(10 * tau) + 512
    if steps > _sim_cap(design):
        return None, steps
    res = []
    fs_out = 2 ** impl.fb
    if hasattr(design, '_brA'):
        small, mid = 64.0, 2.0 ** (impl.F - impl.fb + 6)
        full = 0.9 * 2.0 ** (impl.W - 1)
        amps = [small] * 112 + [mid] * 112 + [full] * 32
        outs = zero_input_runs(design, impl, amps, steps, rng)
        for name, y in zip(design.outputs, outs):
            amp = np.max(np.abs(y), axis=0)
            lc = [j for j in range(224) if amp[j] > 0 and _period(y[:, j]) is not None]
            slow = sum(1 for j in range(224) if amp[j] > 0) - len(lc)
            worst = max(lc, key=lambda j: amp[j]) if lc else None
            ov = int(np.max(amp[224:]))
            res.append(dict(name=name, amp=int(amp[worst]) if worst is not None else 0,
                            period=_period(y[:, worst]) if worst is not None else None,
                            n_cyc=len(lc), trials=224, slow=slow, overflow=ov,
                            overflow_rel=ov / fs_out,
                            trace=y[:, worst] if worst is not None else None))
        return res, steps
    # other structures: bursts of noise (small and full scale), then silence
    q = 2.0 ** -impl.fb
    xs = []
    n_tr = 6
    for i in range(n_tr):
        a = 64 * q if i < n_tr - 2 else 0.95
        xs.append(rng.uniform(-a, a, 64))
        xs.append(np.zeros(steps))
    y = design.simulate_raw_outputs(quantize(np.concatenate(xs), impl), impl)
    for name, yo in zip(design.outputs, y):
        pos, amp, per, trace, n_cyc, slow, ov = 0, 0, None, None, 0, 0, 0
        for i in range(n_tr):
            pos += 64 + steps
            tail = yo[pos - 160:pos]
            a = int(np.max(np.abs(tail)))
            if i >= n_tr - 2:
                ov = max(ov, a)
                continue
            if a:
                p = _period(tail)
                if p is None:
                    slow += 1
                    continue
                n_cyc += 1
                if a > amp:
                    amp, per, trace = a, p, tail.copy()
        res.append(dict(name=name, amp=amp, period=per, n_cyc=n_cyc, trials=n_tr - 2, slow=slow,
                        overflow=ov, overflow_rel=ov / fs_out, trace=trace))
    return res, steps


def _dead_band(design, impl, steps):
    q = 2.0 ** -impl.fb
    dead = 0.0
    for lv in np.linspace(-0.9, 0.9, 7):
        x = np.full(steps, lv)
        ref = design.simulate_outputs(x, 'float64', init=lv + 64 * q)
        got = design.simulate_outputs(x, impl, init=lv + 64 * q)
        for r, g in zip(ref, got):
            dead = max(dead, float(np.max(np.abs(g[-64:] - r[-64:]))) / q)
    return dead


def _idle_section(design, impl, plots, rng):
    rows = []
    fs = design.fs
    multi = len(design.outputs) > 1
    plots['idle'] = []
    if not impl.fixed:
        model = design.analysis_model(impl)
        r = model.get('radius', 0.0)
        if r and r < 1:
            tiny = 1.17549435e-38 if impl.data == 'float32' else 2.2250738585072014e-308
            n = math.log(tiny) / math.log(r)
            rows.append(Row('denormal', "Time to reach denormals after silence", '—', ftime(n, fs),
                            '', f"{n:.3g} samples"))
        rows.append(Row('idle', "Idle oscillation", "0", "0", '', "floating point: states decay"))
        return Section('idle', "Idle and constant signals", rows, SECTION_INTRO['idle']), None
    model = design.analysis_model(impl)
    if model.get('fir'):
        rows.append(Row('idle', "Idle oscillation", "0", "0", 'LSB',
                        "FIR with exact integer sums: none possible", v=0))
        rows.append(Row('deadband', "Dead band", "0", "0", 'LSB', "exact", v=0))
        return Section('idle', "Idle and constant signals", rows, SECTION_INTRO['idle']), None
    res, steps = _idle(design, impl, rng)
    if res is None:
        rows.append(Row('idle', "Idle oscillation", "0", "not simulated", 'LSB',
                        f"decay ≈ {steps} samples exceeds the simulation budget"))
        return Section('idle', "Idle and constant signals", rows, SECTION_INTRO['idle']), None
    for r in res:
        sfx = f" — {r['name'].upper()}" if multi else ""
        k = f":{r['name']}"
        if r['amp']:
            cond = f"period {r['period']}; {r['n_cyc']} of {r['trials']} trials"
        elif r['slow']:
            cond = f"{r['slow']} of {r['trials']} trials still decaying after {steps} samples"
        else:
            cond = f"all {r['trials']} trials decay to exactly 0"
        rows.append(Row('idle' + k, f"Idle oscillation (limit cycle){sfx}", "0", f"±{r['amp']}",
                        'LSB', cond, v=r['amp'], iv=0))
        rows.append(Row('overflow_osc' + k, f"Left after full-scale states{sfx}", "0",
                        f"±{r['overflow']}", 'LSB',
                        f"{_db(max(r['overflow_rel'], 1e-12)):.0f} dBFS after {steps} samples"
                        if r['overflow'] else f"after {steps} samples", v=r['overflow'], iv=0))
        plots['idle'].append(dict(name=r['name'], trace=r['trace'], amp=r['amp'], period=r['period']))
    dead = _dead_band(design, impl, steps)
    rows.append(Row('deadband', "Dead band (constant input)", "0", fsig(dead, 2), 'LSB',
                    "7 levels, approached from 64 LSB away", v=dead, iv=0))
    return Section('idle', "Idle and constant signals", rows, SECTION_INTRO['idle']), res


# ═══════════════════════════════════════════════════════════════════════════
# Levels
# ═══════════════════════════════════════════════════════════════════════════

def _levels_section(design, impl, gains, level, plots):
    rows = []
    nodes = [g for g in gains if g['kind'] == 'node']
    outs = [g for g in gains if g['kind'] == 'output']
    lo1 = max([g['l1'] for g in outs] or [1.0])
    hinf = [g['hinf'] for g in outs if g['hinf'] is not None]
    sat = clip = None
    plots['levels'] = dict(level_db=_db(level), rows=[])
    if impl.fixed and design.uses_guard(impl) and nodes:
        worst = max(nodes, key=lambda g: g['l1'])
        cap = 2.0 ** impl.guard
        mx = _db(cap / worst['l1'])
        rows.append(Row('max_internal', "Max input, no internal saturation", '—', fnum(mx, 1), 'dBFS',
                        f"any sequence; {impl.guard} guard bits; worst node {worst['name']} "
                        f"(L1 gain {worst['l1']:.2f})", v=mx))
        for g in gains:
            plots['levels']['rows'].append((g['name'], g['kind'],
                                            _db((cap if g['kind'] == 'node' else 1.0) / g['l1'])))
    elif impl.fixed:
        rows.append(Row('max_internal', "Max input, no internal saturation", '—', "0.0", 'dBFS',
                        "integer structure sized for full scale", v=0.0))
        for g in outs:
            plots['levels']['rows'].append((g['name'], 'output', _db(1.0 / g['l1'])))
    else:
        rows.append(Row('max_internal', "Max input, no internal saturation", '—', "no limit", '',
                        "floating point"))
    hinf = [h for h in hinf if math.isfinite(h)]
    if hinf:
        ms = _db(1 / max(hinf))
        rows.append(Row('max_sine', "Max sine input, no output clipping", fnum(min(ms, 0.0), 1),
                        fnum(min(ms, 0.0), 1), 'dBFS', f"peak gain {fsig(max(hinf), 5)}",
                        v=min(ms, 0.0)))
    mw = _db(1 / lo1)
    rows.append(Row('max_worst', "Max input, no output clipping (any sequence)", fnum(min(mw, 0), 1),
                    fnum(min(mw, 0), 1), 'dBFS', f"output L1 gain {lo1:.2f}", v=min(mw, 0)))
    if impl.fixed:
        level_q = level * (1 - 2.0 ** -20)
        model = design.analysis_model(impl)
        sat = clip = 0
        if model.get('time_varying'):
            n = max(1024, min(1 << 13, 4 * 2 ** getattr(design, 'stages', 0)))
            for _, x in _stress_inputs(design, n):
                st = {}
                design.simulate_raw_outputs(quantize(x * level_q, impl), impl, stats=st)
                sat += st.get('state_sat', 0)
                clip += st.get('out_clip', 0)
            what = "stress signals (steps, square waves)"
        else:
            for which in ('node', 'output'):
                x = worst_case_input(design, impl, which=which, level=level_q)
                if x is None:
                    continue
                st = {}
                design.simulate_raw_outputs(quantize(x, impl), impl, stats=st)
                sat += st.get('state_sat', 0)
                if which == 'output':
                    clip += st.get('out_clip', 0)
            what = "worst-case sequences"
        rows.append(Row('sat_level', "Internal saturations at the input level", '—', str(sat), '',
                        f"{what} at {_db(level):+.1f} dBFS", v=sat))
        rows.append(Row('clip_level', "Output clips at the input level", '—', str(clip), 'samples',
                        f"{what} at {_db(level):+.1f} dBFS", v=clip))
    return Section('levels', "Input levels", rows, SECTION_INTRO['levels']), sat


# ═══════════════════════════════════════════════════════════════════════════
# Time domain
# ═══════════════════════════════════════════════════════════════════════════

def _settle(y, final, tol):
    bad = np.nonzero(np.abs(y - final) > tol)[0]
    return 0 if not len(bad) else int(bad[-1] + 1)


def _time_section(design, impl, plots):
    fs = design.fs
    settle = design.settle_samples()
    n = int(min(1 << 18, max(2048, 2 * settle + 512)))
    step = 0.5
    x = np.full(n, step)
    got = design.simulate_outputs(x, impl)
    ref = design.simulate_outputs(x, 'float64')
    rows = []
    multi = len(design.outputs) > 1
    ps = dict(t=np.arange(n) / fs, x=x, outputs=[])
    for (name, kind), y, r in zip(output_kinds(design), got, ref):
        sfx = f" — {name.upper()}" if multi else ""
        k = f":{name}"
        tols = [('settle_1', "Settling time to 1 %", 0.01 * step),
                ('settle_01', "Settling time to 0.1 %", 0.001 * step)]
        if impl.fixed:
            tols.append(('settle_lsb', "Settling time to 1 LSB", lsb(impl)))
        marks = {}
        for key, nm, tol in tols:
            ti, tv = _settle(r, r[-1], tol), _settle(y, y[-1], tol)
            ok_i, ok_v = ti < n - 64, tv < n - 64
            fmt = lambda t, ok: ftime(t, fs) if ok else f"> {ftime(n, fs)}"
            rows.append(Row(key + k, nm + sfx, fmt(ti, ok_i), fmt(tv, ok_v), '',
                            f"{tv} samples" if ok_v else "not settled in the simulation",
                            v=tv / fs if ok_v else None, iv=ti / fs if ok_i else None))
            marks[key] = tv if ok_v else None

        def over(o):
            final = o[-1]
            sgn = 1.0 if final - o[0] >= 0 else -1.0
            return max(0.0, float(np.max(sgn * (o - final)))) / step * 100

        oi, ov = over(r), over(y)
        rows.append(Row('overshoot' + k, f"Overshoot{sfx}", fnum(oi, 2), fnum(ov, 2), '%',
                        "of the step", v=ov, iv=oi))
        ps['outputs'].append(dict(name=name, ideal=r, impl=y, marks=marks))
    plots['step'] = ps
    # start-up on a constant input, with and without init_steady
    x0 = 0.4
    xs = np.full(n, x0)
    cold = design.simulate_outputs(xs, impl)
    warm = design.simulate_outputs(xs, impl, init=x0)
    refw = design.simulate_outputs(xs, 'float64', init=x0)
    refc = design.simulate_outputs(xs, 'float64')
    pu = dict(t=np.arange(n) / fs, outputs=[])
    for (name, _), c, w_, r, rc in zip(output_kinds(design), cold, warm, refw, refc):
        sfx = f" — {name.upper()}" if multi else ""
        dc, dw = float(np.max(np.abs(c - r))) * 100, float(np.max(np.abs(w_ - r))) * 100
        di = float(np.max(np.abs(rc - r))) * 100
        rows.append(Row('startup:init:' + name, f"Start-up deviation, init(){sfx}", fnum(di, 3),
                        fnum(dc, 3), '% FS', f"constant input {x0}", v=dc, iv=di))
        rows.append(Row('startup:steady:' + name, f"Start-up deviation, init_steady(x0){sfx}",
                        "0", fsig(dw, 2), '% FS', f"constant input {x0}", v=dw))
        pu['outputs'].append(dict(name=name, cold=c, warm=w_, ref=r))
    plots['startup'] = pu
    return Section('time', "Time domain", rows, SECTION_INTRO['time'])


# ═══════════════════════════════════════════════════════════════════════════
# Coefficients
# ═══════════════════════════════════════════════════════════════════════════

def coef_format(design, impl):
    """(word length text, format text)."""
    if not design.has_coefficients or not design.coef_sections():
        return "none", "shifts and exact sums"
    if not impl.fixed:
        return impl.data, ""
    (f1,), (fa, fb) = _DP_FRACS[impl.datapath]
    C = impl.C
    kinds = {len(s) for s in design.coef_sections()}
    parts = []
    if 1 in kinds:
        parts.append(f"Q{C - f1}.{f1} (1st order)")
    if 2 in kinds:
        parts.append(f"Q{C - fa}.{fa} / Q{C - fb}.{fb} (2nd order c1 / c2)")
    return str(C), ", ".join(parts)


def coef_table(design, impl):
    """Every multiplier coefficient: ideal, stored word, stored value, error.
    None for structures without coefficients."""
    from .fixedpoint import _sec_q, _coef_fracs
    secs = design.coef_sections() if design.has_coefficients else []
    if not secs:
        return None
    rows = []
    for i, sec in enumerate(secs):
        names = ('c',) if len(sec) == 1 else ('c1', 'c2')
        vals = _coef_values(sec, impl)
        ints = _sec_q(sec, impl.datapath) if impl.fixed else None
        fracs = _coef_fracs(sec, impl.datapath) if impl.fixed else None
        r_v = _sec_radius(vals)
        for j, (nm, c, v) in enumerate(zip(names, sec, vals)):
            if impl.fixed:
                word, fmt = str(ints[j]), f"Q{impl.C - fracs[j]}.{fracs[j]}"
            else:
                word, fmt = '—', impl.data
            rows.append([str(i + 1) if j == 0 else '', f"{len(sec)}" if j == 0 else '', nm,
                         f"{float(c):+.12f}", word, fmt, f"{float(v):+.12f}",
                         f"{float(v) - float(c):+.2e}",
                         f"{r_v:.9f}" if j == 0 else ''])
    return dict(cols=["Section", "Order", "Coef.", "Ideal", "Stored word", "Format",
                      "Stored value", "Error", "Pole radius"], rows=rows)


def _coef_section(design, impl, plots):
    word, fmt = coef_format(design, impl)
    rows = [Row('coef_fmt', "Coefficient word length", "float64", word,
                'bits' if word.isdigit() else '', fmt)]
    secs = design.coef_sections() if design.has_coefficients else []
    radius = None
    if secs:
        ri = max(_sec_radius(_coef_values(s, 'float64')) for s in secs)
        rv = max(_sec_radius(_coef_values(s, impl)) for s in secs)
        radius = rv
        rows.append(Row('pole_r', "Largest pole radius", f"{ri:.9f}", f"{rv:.9f}", '',
                        f"margin 1 − r = {1 - rv:.3g}", v=rv, iv=ri))
        bits, wl, best = wordlength_sweep(design)
        crit = ("stopband within 1 dB, gain at f_c within 0.1 dB" if hasattr(design, 'stopband_db')
                else "−3 dB point within 1 %")
        rows.append(Row('coef_need', "Coefficient bits for a near-ideal response", '—',
                        str(best) if best else "> 32", 'bits', crit, v=best))
        plots['wordlength'] = dict(rows=wl, have=impl.C if impl.fixed else None, best=best)
    m = getattr(design, 'multiplies', None)
    if m is not None:
        rows.append(Row('mults', "Multiplications per sample", str(m), str(m), ''))
    sec = Section('coef', "Coefficients", rows, SECTION_INTRO['coef'], coef_table(design, impl))
    return sec, radius


# ═══════════════════════════════════════════════════════════════════════════
# Target and bit-exactness
# ═══════════════════════════════════════════════════════════════════════════

def host_bit_exact(design, impl):
    """True / False, or None without a host C compiler."""
    import shutil
    from .ctest import run_host, test_vectors
    if shutil.which('gcc') is None and shutil.which('cc') is None:
        return None
    cc = 'gcc' if shutil.which('gcc') else 'cc'
    xq = np.concatenate([v for _, v in test_vectors(design, impl, 256)])
    got = run_host(design, impl, xq, cc=cc)
    ref = design.simulate_raw_outputs(xq, impl)
    for g, r in zip(got, ref):
        if impl.fixed:
            if not np.array_equal(np.asarray(g, np.int64), np.asarray(r, np.int64)):
                return False
        else:
            dt = np.float32 if impl.data == 'float32' else np.float64
            if not np.array_equal(np.asarray(g, dt), np.asarray(r, dt)):
                return False
    return True


def _target_section(cost, exact_host):
    rows = []
    if exact_host is not None:
        rows.append(Row('exact_host', "Bit-exact, host C compiler", '—',
                        "yes" if exact_host else "NO", '', "self-test vectors", v=float(exact_host)))
    if not cost:
        return Section('target', "Target", rows, SECTION_INTRO['target']) if rows else None
    t = cost.get('target', '')
    if not cost.get('available'):
        rows.append(Row('code', f"{t}", '—', "not measured", '', cost.get('reason', '')))
        return Section('target', f"Target — {t}", rows, SECTION_INTRO['target'])
    rows.append(Row('code', "Code size", '—', str(cost['code_bytes'] + cost.get('helper_bytes', 0)),
                    'bytes', f"process {cost['code_bytes']} + helpers {cost.get('helper_bytes', 0)}"
                    + (" (" + ", ".join(cost['helpers']) + ")" if cost.get('helpers') else ""),
                    v=cost['code_bytes']))
    if cost.get('const_bytes'):
        rows.append(Row('tables', "Constant tables", '—', str(cost['const_bytes']), 'bytes'))
    rows.append(Row('state', "State RAM per channel", '—', str(cost['state_bytes']), 'bytes',
                    v=cost['state_bytes']))
    if 'cycles_avg' in cost:
        rows.append(Row('cycles', "Cycles per sample", '—', f"{cost['cycles_avg']:.0f}", 'cycles',
                        "average, estimated", v=cost['cycles_avg']))
        if cost['cycles_max'] > 1.2 * cost['cycles_avg']:
            rows.append(Row('burst', "Longest call", '—', str(cost['cycles_max']), 'cycles',
                            "multirate burst", v=cost['cycles_max']))
        if 'load' in cost:
            rows.append(Row('load', "CPU load", '—', f"{100 * cost['load']:.2f}", '%',
                            f"at {cost.get('clock_hz', 0) / 1e6:g} MHz", v=100 * cost['load']))
    elif cost.get('cycles_error'):
        rows.append(Row('cycles', "Cycles per sample", '—', "not measured", '', cost['cycles_error']))
    if cost.get('bit_exact') is not None:
        rows.append(Row('exact_target', "Bit-exact on the target", '—',
                        "yes" if cost['bit_exact'] else "NO", '', "emulator, self-test vectors",
                        v=float(cost['bit_exact'])))
    return Section('target', f"Target — {t}", rows, SECTION_INTRO['target'])


# ═══════════════════════════════════════════════════════════════════════════
# Advice
# ═══════════════════════════════════════════════════════════════════════════

def _advice(design, impl, ds, meas, idle_res, comparison, cost):
    n = []
    r = lambda k: ds.row(k) or next((x for s in ds.sections for x in s.rows
                                     if x.key.startswith(k + ':')), None)
    if impl.fixed and design.uses_guard(impl):
        n.append(f"{impl.guard} guard bits: each guard bit adds 6 dB of input headroom and "
                 "raises the noise floor by 6 dB.")
        src = ds.plots.get('noise_sources')
        if src:
            for name, parts in src.items():
                parts = [(nm, v) for nm, v in parts if v >= 0.01]
                if len(parts) == 1 and parts[0][0] == 'output rounding':
                    n.append(f"{name.upper()}: the noise is that of the output rounding alone; "
                             "the internal precision adds nothing measurable.")
                elif parts:
                    n.append(f"Main noise sources ({name.upper()}): " +
                             ", ".join(f"{nm} {100 * v:.0f} %" for nm, v in parts) + ".")
    dc = r('dc')
    dead = ds.row('deadband')
    if impl.fixed and impl.rounding in ('floor',) and design.uses_rounding(impl) and (
            (dc and dc.v is not None and abs(dc.v) >= 0.5) or (dead and dead.v and dead.v >= 1.5)):
        n.append("Floor rounding biases the output and leaves a dead band; error feedback "
                 "removes both at the cost of one addition per section.")
    idle = r('idle')
    if idle and idle.v:
        n.append("A limit cycle of a few LSB is harmless for most measurements but audible in "
                 "quiet audio and visible on displays; error feedback or a wider datapath "
                 "usually removes it.")
    mw, ms = ds.row('max_worst'), ds.row('max_sine')
    if mw and mw.v is not None and mw.v < -0.5:
        n.append(f"Sines up to {ms.impl if ms else '0.0'} dBFS never clip the output, but "
                 f"inputs above {mw.impl} dBFS can, for adversarial sequences such as "
                 "full-scale steps; clipping is saturating (no wrap-around).")
    if comparison:
        cur = next((c for c in comparison if c.get('current')), None)
        for c in comparison:
            if c is cur or cur is None or c.get('snr') is None or cur.get('snr') is None:
                continue
            if c['snr'] > cur['snr'] + 3:
                cyc = ""
                if c.get('cycles') and cur.get('cycles'):
                    cyc = f" at {c['cycles'] / cur['cycles']:.1f}× the cycles"
                n.append(f"{c['label']} gives {c['snr'] - cur['snr']:+.0f} dB passband SNR "
                         f"(full-scale sine){cyc}.")
                break
    if not impl.fixed and impl.data == 'float64':
        n.append("float64 is emulated in software on Cortex-M4F/M33F and RL78: slow.")
    if not impl.fixed:
        n.append("Floating point: if the core slows down on denormals, set flush-to-zero "
                 "(FPSCR.FZ on Cortex-M) or add a tiny offset.")
    if cost and cost.get('available'):
        n += [f"{cost['target']}: {x}" for x in cost.get('notes', [])]
    return n


# ═══════════════════════════════════════════════════════════════════════════
# Comparison of implementations
# ═══════════════════════════════════════════════════════════════════════════

def candidates(design, impl, level=1.0):
    impl = as_impl(impl)
    data = impl.data if impl.fixed else 'Q15'
    rnd = impl.rounding if impl.fixed else 'ef'
    out = []
    for dp in ('D16', 'D32x16', 'D32'):
        if dp == 'D16' and data == 'Q31':
            continue
        out.append(Impl(data, dp, 'auto', rnd))
    out += [Impl('float32'), Impl('float64')]
    return out


def compare(design, impl, level=1.0, target=None, clock_hz=None, progress=None, base=0.0, span=1.0):
    """Key figures for every candidate implementation."""
    from .analysis import auto_guard
    cur = design.resolve(auto_guard(design, impl, level) if (as_impl(impl).fixed and
                                                              as_impl(impl).guard == 'auto')
                         else impl)
    rows = []
    cands = candidates(design, cur, level)
    for i, c in enumerate(cands):
        if progress and progress(base + span * i / len(cands), f"Comparison: {c.label()}"):
            raise Cancelled()
        imp = design.resolve(auto_guard(design, c, level)) if c.fixed else c
        same = imp.to_dict() == cur.to_dict() or (
            imp.fixed and cur.fixed and imp.datapath == cur.datapath and imp.rounding == cur.rounding
            and imp.data == cur.data)
        row = dict(label=imp.label(), impl=imp.to_dict(), current=bool(same))
        secs = design.coef_sections() if design.has_coefficients else []
        r = max([_sec_radius(_coef_values(s, imp)) for s in secs] or [0.0])
        row['stable'] = r < 1
        if not row['stable']:
            rows.append(row)
            continue
        gains = node_gains(design, imp)
        f = freq_grid(design, 3000)
        resp = {}
        sec = _response_section(design, imp, f, resp)
        a = next((x for x in sec.rows if x.key.startswith('atten:')), None)
        f3 = next((x for x in sec.rows if x.key.startswith('f3:')), None)
        row['atten'] = a.v if a else None
        row['f3'] = f3.v if f3 else None
        name, kind = output_kinds(design)[-1]
        pb, _ = _bands(design, name, kind)
        st = sine_test(design, imp, len(design.outputs) - 1, _sine_freq(design, name, kind),
                       band=pb)
        row['snr'] = st['snr_band']
        row['sfdr'] = st['sfdr']
        row['sinad'] = st['sinad']
        if imp.fixed and design.uses_guard(imp):
            nodes = [g['l1'] for g in gains if g['kind'] == 'node'] or [1.0]
            row['max_internal'] = _db(2 ** imp.guard / max(nodes))
        if target:
            from .targets import cost as target_cost
            try:
                tc = target_cost(design, imp, target, clock_hz=clock_hz)
                if tc.get('available'):
                    row.update(code=tc['code_bytes'] + tc.get('helper_bytes', 0),
                               state=tc['state_bytes'], cycles=tc.get('cycles_avg'),
                               load=tc.get('load'))
            except Exception as e:                    # pragma: no cover
                row['cost_error'] = str(e)
        rows.append(row)
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def build(design, impl, level=1.0, target=None, clock_hz=None, progress=None,
          with_compare=True, check_c=True, seed=11):
    """The datasheet of design implemented as impl, for inputs up to `level`
    (1.0 = full scale).  progress(fraction, text) may return True to cancel."""
    t0 = time.perf_counter()

    def step(frac, text):
        if progress and progress(frac, text):
            raise Cancelled()

    imp = as_impl(impl)
    if imp.fixed and imp.guard == 'auto':
        from .analysis import auto_guard
        imp = auto_guard(design, imp, level)
    imp = design.resolve(imp)
    rng = np.random.default_rng(seed)
    plots = {}
    title = design.title() if callable(getattr(design, 'title', None)) else design.title
    ds = Datasheet(title=title, spec=design.spec(), impl=imp.to_dict(), label=imp.label(),
                   level_db=_db(level), sections=[], critical=[], notes=[], plots=plots,
                   fs=float(design.fs))
    step(0.02, "Frequency response")
    f = freq_grid(design)
    ds.sections.append(_response_section(design, imp, f, plots))
    step(0.1, "Coefficients")
    csec, radius = _coef_section(design, imp, plots)
    unstable = radius is not None and radius >= 1
    meas = idle_res = sat = None
    if unstable:
        for key, title in (('quant', "Quantisation"), ('idle', "Idle and constant signals"),
                           ('levels', "Input levels"), ('time', "Time domain")):
            ds.sections.append(Section(key, title, [], "Not measured: the implementation is "
                                       "unstable, any figure would be meaningless."))
    else:
        gains = node_gains(design, imp)
        step(0.15, "Quantisation noise and spurs")
        qsec, meas = _quant_section(design, imp, gains, plots)
        ds.sections.append(qsec)
        step(0.35, "Idle behaviour")
        isec, idle_res = _idle_section(design, imp, plots, rng)
        ds.sections.append(isec)
        step(0.45, "Input levels")
        lsec, sat = _levels_section(design, imp, gains, level, plots)
        ds.sections.append(lsec)
        step(0.5, "Time domain")
        ds.sections.append(_time_section(design, imp, plots))
    ds.sections.append(csec)
    exact = None
    if check_c:
        step(0.6, "Bit-exactness of the C code (host)")
        try:
            exact = host_bit_exact(design, imp)
        except Exception:                             # pragma: no cover
            exact = False
    cost = None
    if target:
        from .targets import cost as target_cost, verify, toolchain, get_target
        t = get_target(target)
        step(0.65, f"Target {t.name}: compile, size, cycles")
        cost = target_cost(design, imp, target, clock_hz=clock_hz)
        cost['clock_hz'] = clock_hz or 0
        tc = toolchain(target)
        if cost.get('available') and tc and tc['emu']:
            step(0.72, f"Target {t.name}: bit-exact run in the emulator")
            try:
                cost['bit_exact'] = verify(design, imp, target, n=64)['ok']
            except Exception as e:                    # pragma: no cover
                cost['verify_error'] = str(e)
    tsec = _target_section(cost, exact)
    if tsec:
        ds.sections.append(tsec)
    ds.target = cost
    if with_compare:
        ds.comparison = compare(design, imp, level, target if (cost and cost.get('available'))
                                else None, clock_hz, progress, 0.75, 0.24)
        plots['comparison'] = ds.comparison
    # ── critical defects ──────────────────────────────────────────────
    crit = ds.critical
    if radius is not None and radius >= 1:
        crit.append(Critical('unstable', "Unstable",
                             f"With the rounded coefficients a pole lies at radius {radius:.9f} "
                             "(≥ 1): the output grows or rings forever. Use more coefficient "
                             "bits (a wider datapath) or a higher cutoff."))
    if exact is False:
        crit.append(Critical('exact_host', "C code not bit-exact (host)",
                             "The generated C compiled on this computer does not reproduce the "
                             "analysed model. The datasheet does not describe that code."))
    if cost and cost.get('bit_exact') is False:
        crit.append(Critical('exact_target', f"C code not bit-exact on {cost['target']}",
                             "The generated C compiled for the target does not reproduce the "
                             "analysed model in the emulator."))
    if sat:
        crit.append(Critical('saturation', "Internal saturation at the configured input level",
                             f"{sat} internal saturations with inputs up to {_db(level):+.1f} dBFS. "
                             "Saturated states corrupt the following output and can start "
                             "large oscillations. Add guard bits (or 'auto'), or lower the "
                             "input level."))
    if idle_res:
        big = [r for r in idle_res if r['overflow_rel'] >= 1 / 8]
        if big:
            crit.append(Critical('overflow_osc', "Large-scale oscillation",
                                 f"From full-scale states with zero input the output keeps "
                                 f"oscillating at {_db(big[0]['overflow_rel']):.0f} dBFS: an "
                                 "overflow oscillation."))
    if cost and cost.get('load') is not None and cost['load'] >= 1.0:
        crit.append(Critical('realtime', "Cannot run in real time",
                             f"{100 * cost['load']:.0f} % CPU load at {cost['clock_hz'] / 1e6:g} MHz "
                             f"for fs = {design.fs:g} Hz (estimated cycles)."))
    rowkeys = dict(unstable=('pole_r',), exact_host=('exact_host',),
                   exact_target=('exact_target',), saturation=('sat_level',),
                   overflow_osc=('overflow_osc',), realtime=('load',))
    for c in crit:
        for sec in ds.sections:
            for r in sec.rows:
                if r.key.split(':')[0] in rowkeys.get(c.key, ()):
                    r.crit = True
    if unstable:
        ok = [c['label'] for c in ds.comparison if c.get('stable')]
        ds.notes = ([f"Stable alternatives: {', '.join(ok)} (see the comparison)."] if ok else [])
    else:
        ds.notes = _advice(design, imp, ds, meas, idle_res, ds.comparison, cost)
    ds.runtime_s = time.perf_counter() - t0
    step(1.0, "done")
    return ds

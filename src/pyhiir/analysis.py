"""
analysis.py — robustness analysis of a designed filter and its implementation.

    a = analyze(design, impl, level=1.0)
    for c in a.checks:
        print(c.verdict, c.title, '—', c.summary)

Checks (each with a verdict 'ok' / 'warn' / 'fail' / 'info', one sentence,
details and plot data):

    coefficients   stability and response with the quantised coefficients
    headroom       worst-case (L1), sine-peak (H∞) and RMS (L2) gain of every
                   internal node and output → guard bits needed vs present
    worst case     the worst-case input sequence run bit-exact: saturations
    noise          quantisation noise and DC offset, predicted from the noise
                   transfer functions and measured against float64
    limit cycles   zero input from random states, constant inputs
    word length    coefficient bits sweep: the fewest bits that meet the spec
    transients     settling to 1 LSB, start-up with and without init_steady
    float          float-specific notes (float formats only)

Linear models come from ``design.analysis_model(impl)``: every node, output
and quantisation point is a sum of filter terms (gain, [(b, a), ...]) from
the input.  The multirate blocker is periodically time-varying: its node
gains come from impulses at every input phase, and its noise is measured
only.
"""
import math
import time
from dataclasses import dataclass, field, asdict, replace

import numpy as np
from scipy.signal import lfilter, welch

from .fixedpoint import as_impl, quantize, dequantize, lsb, _coef_values, _sec_radius

VERDICTS = ('ok', 'warn', 'fail', 'info')
MAX_IMPULSE = 1 << 20          # longest impulse response evaluated
MAX_SIM = 1 << 16              # longest bit-exact simulation per check
MAX_SIM_TV = 1 << 14           # ... for the (slow) time-varying structure


def _sim_cap(design):
    tv = hasattr(design, 'tv_gains')
    return MAX_SIM_TV if tv else MAX_SIM


def _tau(design):
    """Slowest time constant [samples] (settle_samples is about 12 τ)."""
    return max(1.0, design.settle_samples() / 12)


# ═══════════════════════════════════════════════════════════════════════════
# Filter-term arithmetic
# ═══════════════════════════════════════════════════════════════════════════

def impulse_length(radius, tol=1e-13, minimum=256):
    """Samples until a response with this pole radius decays below tol."""
    if radius <= 0:
        return minimum
    if radius >= 1:
        return MAX_IMPULSE
    n = int(math.ceil(math.log(tol) / math.log(radius))) + 64
    return int(min(MAX_IMPULSE, max(minimum, n)))


def terms_impulse(terms, n):
    """Impulse response (n samples) of a sum of cascades."""
    out = np.zeros(n)
    for gain, cascade in terms:
        v = np.zeros(n)
        v[0] = gain
        for b, a in cascade:
            v = lfilter(b, a, v)
        out += v
    return out


def terms_freq(terms, w):
    """Frequency response at w [rad/sample] of a sum of cascades."""
    z1 = np.exp(-1j * np.asarray(w, dtype=float))
    out = np.zeros_like(z1)
    with np.errstate(divide='ignore', invalid='ignore'):
        for gain, cascade in terms:
            h = np.full_like(z1, gain)
            for b, a in cascade:
                h = h * np.polyval(np.asarray(b)[::-1], z1) / np.polyval(np.asarray(a)[::-1], z1)
            out += h
    return out


def terms_l1(terms, radius):
    return float(np.sum(np.abs(terms_impulse(terms, impulse_length(radius)))))


# ═══════════════════════════════════════════════════════════════════════════
# Result types
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Check:
    key: str
    title: str
    verdict: str
    summary: str
    details: list = field(default_factory=list)
    data: dict = field(default_factory=dict)


@dataclass
class Analysis:
    design: dict
    impl: dict
    level: float
    checks: list
    runtime_s: float = 0.0

    def check(self, key):
        for c in self.checks:
            if c.key == key:
                return c
        return None

    @property
    def verdict(self):
        vs = [c.verdict for c in self.checks]
        for v in ('fail', 'warn'):
            if v in vs:
                return v
        return 'ok'

    def summary_lines(self):
        mark = {'ok': 'OK  ', 'warn': 'WARN', 'fail': 'FAIL', 'info': 'info'}
        return [f"{mark[c.verdict]}  {c.title}: {c.summary}" for c in self.checks]

    def to_dict(self, with_data=True):
        d = dict(design=self.design, impl=self.impl, level=self.level,
                 runtime_s=self.runtime_s, verdict=self.verdict, checks=[])
        for c in self.checks:
            cd = dict(key=c.key, title=c.title, verdict=c.verdict, summary=c.summary,
                      details=list(c.details))
            if with_data:
                cd['data'] = _jsonable(c.data)
            d['checks'].append(cd)
        return d


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        if np.iscomplexobj(v):
            v = np.abs(v)
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _worst(*vs):
    order = {'fail': 3, 'warn': 2, 'ok': 1, 'info': 0}
    return max(vs, key=lambda v: order[v])


# ═══════════════════════════════════════════════════════════════════════════
# 1. Node gains, guard bits, worst-case input
# ═══════════════════════════════════════════════════════════════════════════

def node_gains(design, impl):
    """Per internal node and output: dict(name, kind, l1, hinf, l2).  For the
    time-varying multirate blocker only l1 is given."""
    impl = as_impl(impl)
    model = design.analysis_model(impl)
    rows = []
    if model.get('time_varying'):
        for name, b in model['node_bounds']:
            rows.append(dict(name=name, kind='node', l1=float(b), hinf=None, l2=None))
        for name, b in model['output_bounds']:
            rows.append(dict(name=name, kind='output', l1=float(b), hinf=None, l2=None))
        return rows
    n = impulse_length(model['radius'])
    w = np.linspace(0, np.pi, 4097)
    for kind, items in (('node', model['nodes']), ('output', model['outputs'])):
        for name, terms in items:
            h = terms_impulse(terms, n)
            H = terms_freq(terms, w)
            rows.append(dict(name=name, kind=kind, l1=float(np.sum(np.abs(h))),
                             hinf=float(np.max(np.abs(H))), l2=float(np.sqrt(np.sum(h * h)))))
    return rows


def guard_needed(gains, level=1.0, F=31):
    """Guard bits so that no internal node can saturate for |x| ≤ level."""
    nodes = [g['l1'] for g in gains if g['kind'] == 'node']
    if not nodes:
        return 0
    worst = max(nodes) * level * (1 + 2.0 ** -(max(F, 12) - 10))
    return max(0, int(math.ceil(math.log2(worst)))) if worst > 1 else 0


def auto_guard(design, impl, level=1.0):
    """impl with guard='auto' replaced by the guard bits the analysis needs."""
    impl = as_impl(impl)
    if not impl.fixed or not design.uses_guard(impl):
        return replace(impl, guard=0)
    probe = replace(impl, guard=0)
    g = guard_needed(node_gains(design, probe), level, probe.F)
    return replace(impl, guard=min(g, impl.W - 8))


def _worst_sequence(terms, n_max, radius):
    n = min(impulse_length(radius), n_max)
    h = terms_impulse(terms, n)
    s = np.sign(h[::-1])
    s[s == 0] = 1.0
    return s


def worst_case_input(design, impl, n=None, which='node', level=1.0):
    """Input sequence (floats, |x| = level) that drives the worst internal node
    (or output) to its worst-case (L1) value at the last sample.  None for
    time-varying structures."""
    impl = as_impl(impl)
    model = design.analysis_model(replace(impl, guard=0) if impl.fixed else impl)
    if model.get('time_varying'):
        return None
    items = model['nodes'] if which == 'node' else model['outputs']
    if not items:
        return None
    r = model['radius']
    N = impulse_length(r)
    best = max(items, key=lambda it: np.sum(np.abs(terms_impulse(it[1], N))))
    seq = _worst_sequence(best[1], MAX_SIM, r) * level * (1 - 2.0 ** -20)
    if n is not None:
        seq = seq[-n:] if len(seq) >= n else np.concatenate([np.zeros(n - len(seq)), seq])
    return seq


def _check_headroom(design, impl, level, gains):
    if not impl.fixed:
        rows = gains
        worst = max([g['l1'] for g in rows if g['kind'] == 'node'] or [1.0])
        return Check('headroom', 'Headroom', 'info',
                     f"floating point: no overflow (worst-case internal gain {worst:.2f})",
                     data=dict(gains=gains, guard=0, need=0))
    if not design.uses_guard(impl):
        outs = [g for g in gains if g['kind'] == 'output']
        lw = max([g['l1'] for g in outs] or [1.0])
        verdict = 'ok'
        return Check('headroom', 'Headroom', verdict,
                     "integer structure sized for full scale; no guard bits needed",
                     details=[f"output worst-case gain {lw:.2f} (clipping at the output "
                              "only)"], data=dict(gains=gains, guard=0, need=0))
    need = guard_needed(gains, level, impl.F)
    have = impl.guard
    nodes = [g for g in gains if g['kind'] == 'node']
    worst = max(nodes, key=lambda g: g['l1']) if nodes else None
    details = [f"input level {20 * math.log10(level):+.1f} dBFS"]
    if worst:
        details.append(f"worst internal node {worst['name']}: worst-case gain "
                       f"{worst['l1']:.3f}" + (f", sine peak {worst['hinf']:.3f}"
                                               if worst['hinf'] is not None else ""))
    if design.analysis_model(impl).get('time_varying'):
        details.append("time-varying structure: worst-case gains over all input phases")
    if have >= need:
        v, s = 'ok', f"needs {need} guard bit{'s' if need != 1 else ''}, has {have}"
    else:
        v, s = 'fail', (f"needs {need} guard bit{'s' if need != 1 else ''}, has {have}: "
                        "internal saturation is possible")
    if have > need + 1:
        details.append(f"{have - need} more guard bits than needed: each costs 6 dB of "
                       "noise floor")
    return Check('headroom', 'Headroom', v, s, details,
                 data=dict(gains=gains, guard=have, need=need, level=level))


def _stress_inputs(design, n):
    t = np.arange(n)
    out = [('±full scale alternating', np.where(t % 2 == 0, 1.0, -1.0)),
           ('full-scale step', np.where(t < n // 2, -1.0, 1.0))]
    for div in (4, 8, 16, 64):
        if n // div >= 4:
            out.append((f'square wave fs/{div}', np.where((t // (div // 2)) % 2 == 0, 1.0, -1.0)))
    if hasattr(design, 'fs_low'):
        p = max(2, int(round(design.fs / design.fs_low)) * 2)
        out.append(('square wave near fs_low/4', np.where((t // p) % 2 == 0, 1.0, -1.0)))
    return out


def _check_worst_case(design, impl, level):
    if not impl.fixed:
        return Check('worstcase', 'Worst-case input', 'info',
                     "floating point: saturation does not apply")
    model = design.analysis_model(impl)
    details = []
    data = {}
    level_q = level * (1 - 2.0 ** -20)
    if model.get('time_varying'):
        n = max(1024, min(MAX_SIM_TV // 6, 4 * 2 ** getattr(design, 'stages', 0)))
        sat = clip = 0
        for name, x in _stress_inputs(design, n):
            st = {}
            design.simulate_raw_outputs(quantize(x * level_q, impl), impl, stats=st)
            sat += st.get('state_sat', 0)
            clip += st.get('out_clip', 0)
            details.append(f"{name}: {st.get('state_sat', 0)} saturations, "
                           f"{st.get('out_clip', 0)} output clips")
        what = "stress signals"
    else:
        x = worst_case_input(design, impl, which='node', level=level_q)
        st = {}
        if x is not None:
            design.simulate_raw_outputs(quantize(x, impl), impl, stats=st)
        sat = st.get('state_sat', 0)
        details.append(f"worst internal node sequence ({0 if x is None else len(x)} samples): "
                       f"{sat} saturations")
        clip = 0
        xo = worst_case_input(design, impl, which='output', level=level_q)
        if xo is not None:
            st2 = {}
            outs = design.simulate_raw_outputs(quantize(xo, impl), impl, stats=st2)
            clip = st2.get('out_clip', 0)
            sat += st2.get('state_sat', 0)
            details.append(f"worst output sequence ({len(xo)} samples): "
                           f"{st2.get('state_sat', 0)} saturations, {clip} output clips")
            data['peak_out'] = [float(np.max(np.abs(dequantize(o, impl)))) for o in outs]
        what = "worst-case sequences"
    gains = [g for g in node_gains(design, impl) if g['kind'] == 'output']
    lo = max([g['l1'] for g in gains] or [1.0])
    if sat:
        v, s = 'fail', f"{sat} internal saturations with {what}: add guard bits"
    elif clip:
        safe = 20 * math.log10(1 / lo) if lo > 1 else 0.0
        v, s = 'warn', (f"no internal saturation; outputs clip on {what} "
                        f"(worst-case output gain {lo:.2f}: inputs ≤ {safe:+.1f} dBFS never clip)")
    else:
        v, s = 'ok', f"no saturation and no output clipping with {what}"
    data.update(internal=int(sat), clip=int(clip), out_l1=lo)
    return Check('worstcase', 'Worst-case input', v, s, details, data)


# ═══════════════════════════════════════════════════════════════════════════
# 2. Quantisation noise
# ═══════════════════════════════════════════════════════════════════════════

def predict_noise(design, impl, nfreq=512):
    """Per output: predicted noise variance, DC offset and one-sided PSD
    from the quantisation points of the linear model (None if time-varying)."""
    impl = as_impl(impl)
    model = design.analysis_model(impl)
    if model.get('time_varying') or not impl.fixed:
        return None
    n = impulse_length(model['radius'])
    w = np.linspace(0, np.pi, nfreq)
    f = w * design.fs / (2 * np.pi)
    res = {}
    for oname, _ in model['outputs']:
        var = 0.0
        mean = 0.0
        psd = np.zeros(nfreq)
        parts = []
        for qp in model['qpoints']:
            terms = qp['paths'].get(oname)
            if not terms:
                continue
            g = terms_impulse(terms, n)
            vq = qp['var'] * float(np.sum(g * g))
            dc = terms_freq(terms, [0.0])[0].real if qp['mean'] else 0.0
            var += vq
            mean += qp['mean'] * dc
            psd += qp['var'] * np.abs(terms_freq(terms, w)) ** 2 * 2 / design.fs
            parts.append((qp['name'], vq))
        res[oname] = dict(var=var, mean=mean, psd=psd, f=f, parts=parts)
    return res


def measure_noise(design, impl, level=0.5, n=None, seed=7):
    """Bit-exact output − float64 reference for a white-noise input at the
    largest level that cannot clip.  Per output: mean, variance, PSD."""
    impl = as_impl(impl)
    cap = _sim_cap(design)
    settle = min(design.settle_samples(), cap)
    if n is None:
        n = 16384 if cap == MAX_SIM else 8192
    rng = np.random.default_rng(seed)
    x = rng.uniform(-level, level, settle + n)
    xq = quantize(x, impl)
    # reference: exact arithmetic with the implemented coefficients, so the
    # coefficient error (see the coefficient check) is not counted as noise
    ref = design.quantized_copy(impl).simulate_raw_outputs(dequantize(xq, impl), 'float64')
    out = design.simulate_raw_outputs(xq, impl)
    res = {}
    for name, r, o in zip(design.outputs, ref, out):
        e = dequantize(o, impl)[settle:] - r[settle:]
        f, p = welch(e - np.mean(e), fs=design.fs, nperseg=min(1024, n // 4))
        res[name] = dict(mean=float(np.mean(e)), var=float(np.var(e)), psd=p, f=f)
    return res


def _check_noise(design, impl, level, gains):
    outs = [g for g in gains if g['kind'] == 'output']
    lo = max([g['l1'] for g in outs] or [1.0])
    if design.uses_guard(impl) and impl.fixed:
        lvl = min(0.5, 0.9 / lo, 0.9 * 2 ** impl.guard / max(
            [g['l1'] for g in gains if g['kind'] == 'node'] or [1.0]))
    else:
        lvl = min(0.5, 0.9 / lo)
    meas = measure_noise(design, impl, lvl)
    if not impl.fixed:
        details, worst_v = [], 0.0
        for name, m in meas.items():
            sd = math.sqrt(m['var'])
            details.append(f"{name}: error rms {sd:.3g} ({20 * math.log10(sd + 1e-300):.1f} dBFS),"
                           f" mean {m['mean']:+.3g}")
            worst_v = max(worst_v, sd, abs(m['mean']))
        v = 'info'
        s = f"{impl.data}: error vs float64 ≤ {worst_v:.3g} ({20 * math.log10(worst_v + 1e-300):.0f} dBFS)"
        if impl.data == 'float32' and worst_v > 2 ** -15:
            v = 'warn'
            s += ": worse than Q15 — consider Q31 with error feedback"
        return Check('noise', 'Noise', v, s, details,
                     data=dict(measured=meas, predicted=None, level=lvl))
    pred = predict_noise(design, impl)
    q = lsb(impl)
    details = []
    verdict = 'ok'
    worst_bits = 0.0
    worst_dc = 0.0
    agree = True
    for name, m in meas.items():
        sd_m = math.sqrt(m['var']) / q
        line = f"{name}: measured {sd_m:.3f} LSB rms, DC {m['mean'] / q:+.3f} LSB"
        if pred is not None:
            p = pred[name]
            sd_p = math.sqrt(p['var']) / q
            diff = 10 * math.log10((m['var'] + 1e-300) / (p['var'] + 1e-300))
            line += f"; predicted {sd_p:.3f} LSB rms, DC {p['mean'] / q:+.3f} LSB ({diff:+.2f} dB)"
            if abs(diff) > 1.5:
                agree = False
            worst_dc = max(worst_dc, abs(p['mean']) / q)
        worst_dc = max(worst_dc, abs(m['mean']) / q)
        bits = 0.5 * math.log2(max(m['var'], 1e-300) / (q * q / 12))
        worst_bits = max(worst_bits, bits)
        snr = 10 * math.log10(0.5 / max(m['var'], 1e-300))
        enob = (snr - 1.76) / 6.02
        line += f";  SNR(full-scale sine) {snr:.1f} dB, {enob:.1f} effective bits"
        details.append(line)
    if pred is not None:
        for name, p in pred.items():
            top = sorted(p['parts'], key=lambda t: -t[1])[:3]
            if top and p['var'] > 0:
                details.append(f"{name}: main sources " + ", ".join(
                    f"{nm} {100 * v / p['var']:.0f}%" for nm, v in top))
    if worst_bits > 2:
        verdict = 'fail'
    elif worst_bits > 0.5:
        verdict = 'warn'
    if worst_dc >= 2:
        verdict = _worst(verdict, 'fail')
    elif worst_dc >= 0.5:
        verdict = _worst(verdict, 'warn')
    s = (f"noise {2 ** worst_bits:.2f}× the {impl.data} rounding noise "
         f"({worst_bits:+.2f} bits), DC offset ≤ {worst_dc:.2g} LSB")
    if worst_dc >= 0.5 and impl.rounding != 'ef' and design.uses_rounding(impl):
        s += ": use error feedback"
    elif worst_bits > 0.5 and impl.fixed and design.uses_guard(impl):
        s += ": use a wider datapath or fewer guard bits"
    if pred is not None:
        details.append("prediction " + ("agrees with the measurement within ±1.5 dB" if agree
                                         else "differs from the measurement by more than 1.5 dB "
                                         "(non-busy signal or nonlinear effects)"))
    else:
        details.append("time-varying structure: measured only")
    return Check('noise', 'Noise', verdict, s, details,
                 data=dict(measured=meas, predicted=pred, level=lvl, agree=agree,
                           bits_lost=worst_bits, dc_lsb=worst_dc))


# ═══════════════════════════════════════════════════════════════════════════
# 3. Coefficients and word length
# ═══════════════════════════════════════════════════════════════════════════

def _response_metrics(design, spec):
    """Metrics of the response with coefficient spec (Impl / format / bits)."""
    m = {}
    if hasattr(design, 'stopband_db'):
        s_lp, s_hp = design.stopband_db(spec, n=2048)
        m['stopband_db'] = max(s_lp, s_hp)
        f = np.array([design.f_c])
        lp, hp = design.freq_response(f, spec)
        m['fc_gain_db'] = float(20 * np.log10(abs(lp[0]) + 1e-300))
    else:
        f3 = design.f3db(spec)
        m['f3db'] = f3
    return m


def _check_coefficients(design, impl):
    secs = design.coef_sections()
    if not design.has_coefficients or not secs:
        return Check('coefficients', 'Coefficients', 'ok',
                     "no multiplier coefficients: the response is exact")
    vals = [_coef_values(s, impl) for s in secs]
    radius = [_sec_radius(v) for v in vals]
    stable = all(r < 1 for r in radius)
    margin = 1 - max(radius)
    details = [f"largest pole radius {max(radius):.9f}  (margin {margin:.3g})"]
    ref = _response_metrics(design, 'float64')
    got = _response_metrics(design, impl)
    v = 'ok' if stable else 'fail'
    if 'stopband_db' in ref:
        loss = got['stopband_db'] - ref['stopband_db']
        details.append(f"stopband {got['stopband_db']:.2f} dB (ideal {ref['stopband_db']:.2f} dB)")
        details.append(f"gain at f_c {got['fc_gain_db']:.4f} dB (ideal −3.0103 dB)")
        if loss > 1:
            v = _worst(v, 'warn')
        s = f"stable, stopband {got['stopband_db']:.1f} dB ({loss:+.2f} dB vs ideal)"
    else:
        f_ref, f_got = ref['f3db'], got['f3db']
        err = (f_got / f_ref - 1) * 100 if f_ref and f_got else float('nan')
        details.append(f"−3 dB at {f_got:.6g} Hz (ideal {f_ref:.6g} Hz, {err:+.3g} %)")
        if not math.isfinite(err) or abs(err) > 1:
            v = _worst(v, 'warn')
        s = f"stable, −3 dB point {err:+.2g} % from ideal"
    if not stable:
        s = "UNSTABLE with the quantised coefficients"
    details.append("allpass sections: |H| at DC and fs/2 is exact whatever the rounding")
    return Check('coefficients', 'Coefficients', v, s, details,
                 data=dict(radius=max(radius), margin=margin))


def wordlength_sweep(design, bits=range(8, 33)):
    """Response metrics vs coefficient bits.  Returns (bits, rows, minimum
    bits meeting the spec or None)."""
    ref = _response_metrics(design, 'float64')
    rows = []
    best = None
    for C in bits:
        m = _response_metrics(design, int(C))
        if 'stopband_db' in ref:
            ok = (m['stopband_db'] <= ref['stopband_db'] + 1.0
                  and abs(m['fc_gain_db'] + 3.0103) < 0.1)
        else:
            ok = (m['f3db'] is not None and ref['f3db'] is not None
                  and abs(m['f3db'] / ref['f3db'] - 1) < 0.01)
        m['ok'] = ok
        m['bits'] = int(C)
        rows.append(m)
    for r in reversed(rows):
        if r['ok']:
            best = r['bits']
        else:
            break
    return list(bits), rows, best


def _check_wordlength(design, impl):
    if not design.has_coefficients or not design.coef_sections():
        return Check('wordlength', 'Coefficient word length', 'ok',
                     "no multiplier coefficients")
    bits, rows, best = wordlength_sweep(design)
    crit = ("stopband within 1 dB of ideal and f_c gain within 0.1 dB"
            if hasattr(design, 'stopband_db') else "−3 dB point within 1 %")
    if not impl.fixed:
        return Check('wordlength', 'Coefficient word length', 'info',
                     f"fixed point would need ≥ {best} coefficient bits" if best else
                     "even 32-bit coefficients miss the spec",
                     [f"criterion: {crit}"], data=dict(rows=rows, best=best, have=None))
    have = impl.C
    m = _response_metrics(design, impl)
    ref = _response_metrics(design, 'float64')
    if 'stopband_db' in ref:
        meets = (m['stopband_db'] <= ref['stopband_db'] + 1.0
                 and abs(m['fc_gain_db'] + 3.0103) < 0.1)
    else:
        meets = (m['f3db'] is not None and ref['f3db'] is not None
                 and abs(m['f3db'] / ref['f3db'] - 1) < 0.01)
    need = f"needs about {best} bits" if best else "32 bits are not enough"
    if meets:
        v, s = 'ok', f"{have}-bit coefficients ({impl.datapath}) meet the spec; {need}"
    else:
        v, s = 'fail', (f"{have}-bit coefficients ({impl.datapath}) miss the spec ({need}): "
                        "use the D32 datapath")
    details = [f"criterion: {crit}",
               "sweep convention: c and c2 Q1.(C−1), c1 Q2.(C−2); D32 uses Q3.29 for "
               "2nd-order sections and D16 Q3.13, which cost 2 bits each"]
    return Check('wordlength', 'Coefficient word length', v, s, details,
                 data=dict(rows=rows, best=best, have=have, meets=meets))


# ═══════════════════════════════════════════════════════════════════════════
# 4. Limit cycles
# ═══════════════════════════════════════════════════════════════════════════

def _period(y, maxp=64):
    """Smallest period p of the tail of y (1-D), or None."""
    n = len(y)
    if n < 2 * maxp:
        return None
    tail = y[-maxp:]
    for p in range(1, maxp + 1):
        if np.array_equal(tail, y[-maxp - p:-p]):
            return p
    return None


def _zero_input_pair(design, impl, trials, steps, rng):
    """Zero input from random section states, all trials as one batch.  Half
    the trials start near the state LSB (granular cycles), half at about 64
    output LSB."""
    from .fixedpoint import _Conv, _make_secs, _run_chain
    conv = _Conv(impl, vec=True)
    A = _make_secs(design._brA, impl, vec=True, sat=conv.state_sat)
    B = _make_secs(design._brB, impl, vec=True, sat=conv.state_sat)
    small = trials // 2
    big = 2.0 ** (impl.F - impl.fb + 6)
    for s in A + B:
        amp = np.concatenate([np.full(small, 64.0), np.full(trials - small, big)])
        for attr in ('x1', 'x2', 'y1', 'y2'):
            if hasattr(s, attr):
                setattr(s, attr, np.round(rng.uniform(-1, 1, trials) * amp).astype(np.int64))
        s.err = np.zeros(trials, np.int64)
    zero = np.zeros(trials, np.int64)
    tail = 160
    hist = [[] for _ in design._outs]
    for t in range(steps):
        a, b = _run_chain(A, zero), _run_chain(B, zero)
        if t >= steps - tail:
            for h, (_, sA, sB) in zip(hist, design._outs):
                h.append(conv.out((a if sA > 0 else -a) + (b if sB > 0 else -b), 1))
    return [np.stack(h, axis=0) for h in hist]       # (tail, trials) per output


def _check_limit_cycles(design, impl, trials=256, seed=11):
    if not impl.fixed:
        return Check('limitcycles', 'Limit cycles', 'info',
                     "floating point: states decay toward zero (see the float notes)")
    model = design.analysis_model(impl)
    if model.get('fir'):
        return Check('limitcycles', 'Limit cycles', 'ok',
                     "FIR structure with exact integer sums: no limit cycles possible")
    rng = np.random.default_rng(seed)
    tau = _tau(design)
    cap = _sim_cap(design)
    need = int(10 * tau) + 512                # 64 LSB decay well below 1 LSB
    if need > cap:
        return Check('limitcycles', 'Limit cycles', 'info',
                     f"not searched: the slowest decay (τ ≈ {tau:.0f} samples) is longer than "
                     f"the {cap}-sample simulation budget",
                     ["use pyhiir.analysis.analyze(..., checks=('limitcycles',)) with a "
                      "larger MAX_SIM, or test on the target with the self-test vectors"])
    steps = need
    details = []
    worst_amp, worst_p, n_bad, n_slow = 0, None, 0, 0
    q = 2.0 ** -impl.fb
    if hasattr(design, '_brA'):
        outs = _zero_input_pair(design, impl, trials, steps, rng)
        for name, y in zip(design.outputs, outs):
            amp = np.max(np.abs(y), axis=0)
            nz = np.nonzero(amp > 0)[0]
            cyc = [k for k in nz if _period(y[:, k]) is not None]
            slow = len(nz) - len(cyc)
            n_bad = max(n_bad, len(cyc))
            n_slow = max(n_slow, slow)
            if cyc:
                k = int(max(cyc, key=lambda j: amp[j]))
                p = _period(y[:, k])
                if amp[k] > worst_amp:
                    worst_amp, worst_p = int(amp[k]), p
                details.append(f"{name}: {len(cyc)}/{trials} trials end in a limit cycle, "
                               f"worst ±{int(amp[k])} LSB, period {p}")
            elif not slow:
                details.append(f"{name}: all {trials} trials decay to exactly 0")
            if slow:
                details.append(f"{name}: {slow}/{trials} trials still decaying after "
                               f"{steps} samples (not periodic)")
        zero_what = f"zero input from {trials} random states"
    else:
        # generic: small noise bursts (±64 LSB) followed by silence
        n_tr = 8
        x = []
        for _ in range(n_tr):
            x.append(rng.uniform(-64, 64, 64) * q)
            x.append(np.zeros(steps))
        y = design.simulate_raw_outputs(quantize(np.concatenate(x), impl), impl)
        for name, yo in zip(design.outputs, y):
            pos = 0
            bad = 0
            amp_o = 0
            for _ in range(n_tr):
                pos += 64 + steps
                tail = yo[pos - 128:pos]
                a = int(np.max(np.abs(tail)))
                if a:
                    p = _period(yo[pos - 256:pos])
                    if p is None:
                        n_slow += 1
                        continue
                    bad += 1
                    if a > amp_o:
                        amp_o = a
                        if a > worst_amp:
                            worst_amp, worst_p = a, p
            n_bad = max(n_bad, bad)
            details.append(f"{name}: {bad}/{n_tr} bursts leave a residual of ±{amp_o} LSB"
                           if bad else f"{name}: all {n_tr} bursts decay to exactly 0")
        zero_what = f"silence after {n_tr} noise bursts"
    # constant inputs, approached from 64 LSB away: the dead band
    levels = np.linspace(-0.9, 0.9, 7)
    dead = 0.0
    for lv in levels:
        x = np.full(steps, lv)
        ref = design.simulate_outputs(x, 'float64', init=lv + 64 * q)
        got = design.simulate_outputs(x, impl, init=lv + 64 * q)
        for r, g in zip(ref, got):
            dead = max(dead, float(np.max(np.abs(g[-64:] - r[-64:]))) / q)
    details.append(f"constant inputs ({len(levels)} levels, approached from 64 LSB away): "
                   f"final error ≤ {dead:.3g} LSB")
    if worst_amp == 0 and dead < 1.5 and n_slow:
        v, s = 'info', (f"no limit cycle found, but {n_slow} trials were still decaying at the "
                        "end of the simulation")
    elif worst_amp == 0 and dead < 1.5:
        v, s = 'ok', f"none: {zero_what} decays to 0; constant inputs settle within {dead:.2g} LSB"
    elif worst_amp <= 1 and dead < 1.5:
        v, s = 'warn', (f"±1 LSB granular limit cycle"
                        + (f" (period {worst_p})" if worst_p else "") + f" in {n_bad} trials")
    else:
        v = 'fail'
        parts = []
        if worst_amp:
            parts.append(f"limit cycle up to ±{worst_amp} LSB" + (f" (period {worst_p})" if worst_p else ""))
        if dead >= 1.5:
            parts.append(f"dead band up to {dead:.3g} LSB for constant inputs")
        s = "; ".join(parts)
        if impl.rounding != 'ef' and design.uses_rounding(impl):
            s += ": try error feedback"
    if impl.rounding == 'zero':
        details.append("toward-zero rounding suppresses most granular oscillations; "
                       "the DF-I allpass gives no formal guarantee")
    return Check('limitcycles', 'Limit cycles', v, s, details,
                 data=dict(amp=worst_amp, period=worst_p, dead=dead))


# ═══════════════════════════════════════════════════════════════════════════
# 5. Transients
# ═══════════════════════════════════════════════════════════════════════════

def fmt_time(n, fs):
    """Samples → readable duration."""
    t = n / fs
    if t >= 1:
        return f"{t:.3g} s"
    if t >= 1e-3:
        return f"{t * 1e3:.3g} ms"
    return f"{t * 1e6:.3g} µs"


def _settle_time(y, final, tol):
    bad = np.nonzero(np.abs(y - final) > tol)[0]
    return 0 if not len(bad) else int(bad[-1] + 1)


def _check_transients(design, impl):
    settle = design.settle_samples()
    n = int(min(_sim_cap(design), max(2048, settle + 512)))
    tol = lsb(impl) if impl.fixed else 1e-6
    x = np.full(n, 0.5)
    outs = design.simulate_outputs(x, impl)
    ref = design.simulate_outputs(x, 'float64')
    details = []
    worst = 0
    for name, o, r in zip(design.outputs, outs, ref):
        tN = _settle_time(o, r[-1], tol)
        if tN >= n - 64:
            tN = None
            worst = None
            details.append(f"{name}: a 0.5 step has not settled after the simulated {n} samples "
                           f"(τ ≈ {_tau(design):.0f} samples)")
            continue
        if worst is not None:
            worst = max(worst, tN)
        details.append(f"{name}: a 0.5 step settles to within {'1 LSB' if impl.fixed else '1e-6'} "
                       f"after {tN} samples ({fmt_time(tN, design.fs)})")
    # start-up with a sensor offset, with and without init_steady
    off = 0.4
    t = np.arange(n)
    xs = off + 0.1 * np.sin(2 * np.pi * t * min(0.25, 20 * max(1e-9, _fc(design)) / design.fs))
    cold = design.simulate_outputs(xs, impl)
    warm = design.simulate_outputs(xs, impl, init=off)
    refw = design.simulate_outputs(xs, 'float64', init=off)
    k = 0
    d_cold = float(np.max(np.abs(cold[k] - refw[k])))
    d_warm = float(np.max(np.abs(warm[k] - refw[k])))
    details.append(f"start-up on a {off} offset: transient up to {d_cold:.3g} from init(), "
                   f"{d_warm:.3g} from init_steady(x0)")
    if hasattr(design, 'latency') and design.latency:
        details.append(f"delay of the direct path: {design.latency} samples")
    if worst is None:
        s = (f"settles in about {12 * _tau(design):.0f} samples "
             f"({fmt_time(12 * _tau(design), design.fs)}, estimated); "
             "init_steady removes the start-up transient")
    else:
        s = (f"settles in {worst} samples ({fmt_time(worst, design.fs)}); "
             f"init_steady removes the start-up transient")
    return Check('transients', 'Transients', 'info', s, details,
                 data=dict(t=np.arange(n), x=xs, cold=cold[k], warm=warm[k], settle=worst))


def _fc(design):
    return getattr(design, 'f_c', None) or design.fs / 100


# ═══════════════════════════════════════════════════════════════════════════
# 6. Float notes
# ═══════════════════════════════════════════════════════════════════════════

def _check_float(design, impl):
    model = design.analysis_model(impl)
    r = model.get('radius', 0.0)
    details = []
    if r > 0:
        n32 = math.log(1.17549435e-38) / math.log(r) if r < 1 else float('inf')
        n64 = math.log(2.2250738585072014e-308) / math.log(r) if r < 1 else float('inf')
        n = n32 if impl.data == 'float32' else n64
        details.append(f"after silence, states reach the denormal range in ~{n:.3g} samples "
                       f"({fmt_time(n, design.fs)})")
        details.append("Cortex-M4F handles denormals at full speed; on cores that trap or "
                       "slow down, set flush-to-zero (FPSCR.FZ) or add a tiny DC dither")
    else:
        details.append("FIR / shift structure: no recursive decay into denormals")
    if impl.data == 'float64':
        details.append("float64 on Cortex-M4F/M33F is software emulation (slow): "
                       "prefer float32 or Q31")
    return Check('float', 'Float notes', 'info',
                 "denormals and float precision (see details)", details)


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

CHECKS = ('coefficients', 'headroom', 'worstcase', 'noise', 'limitcycles',
          'wordlength', 'transients', 'float')


def analyze(design, impl, level=1.0, checks=CHECKS, progress=None, trials=256):
    """Run the robustness checks.  ``level`` is the largest input magnitude
    (1.0 = full scale).  ``progress(i, n, title)`` is called before each
    check and may return True to cancel."""
    t0 = time.perf_counter()
    imp = as_impl(impl)
    if imp.fixed and imp.guard == 'auto':
        imp = auto_guard(design, imp, level)
    gains = node_gains(design, imp)
    todo = [c for c in checks if c != 'float' or not imp.fixed]
    out = []
    for i, key in enumerate(todo):
        if progress and progress(i, len(todo), key):
            break
        if key == 'coefficients':
            out.append(_check_coefficients(design, imp))
        elif key == 'headroom':
            out.append(_check_headroom(design, imp, level, gains))
        elif key == 'worstcase':
            out.append(_check_worst_case(design, imp, level))
        elif key == 'noise':
            out.append(_check_noise(design, imp, level, gains))
        elif key == 'limitcycles':
            out.append(_check_limit_cycles(design, imp, trials))
        elif key == 'wordlength':
            out.append(_check_wordlength(design, imp))
        elif key == 'transients':
            out.append(_check_transients(design, imp))
        elif key == 'float':
            out.append(_check_float(design, imp))
    return Analysis(design=design.spec(), impl=imp.to_dict(), level=level, checks=out,
                    runtime_s=time.perf_counter() - t0)

"""
analysis.py — measurement primitives for the datasheet (pyhiir.datasheet).

    node_gains / guard_needed / auto_guard   worst-case (L1), sine-peak (H∞)
                                             and RMS (L2) gains of every node
    worst_case_input                         the sequence that reaches the L1 gain
    predict_noise / measure_noise            quantisation noise: from the noise
                                             transfer functions, and bit-exact
    wordlength_sweep                         response vs coefficient bits
    zero_input_runs                          idle behaviour from given states

Linear models come from ``design.analysis_model(impl)``: every node, output
and quantisation point is a sum of filter terms (gain, [(b, a), ...]) from
the input.  The multirate blocker is periodically time-varying: its node
gains come from impulses at every input phase, and its noise is measured
only.
"""
import math
from dataclasses import replace

import numpy as np
from scipy.signal import lfilter, welch

from .fixedpoint import as_impl, quantize, dequantize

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


# ═══════════════════════════════════════════════════════════════════════════
# 4. Idle behaviour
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


def zero_input_runs(design, impl, amps, steps, rng, tail=160):
    """Zero input from random section states, one batch.  amps: one state
    amplitude (in state LSB) per trial.  Returns per output the last ``tail``
    output words, shape (tail, trials).  Two-branch structures only."""
    from .fixedpoint import _Conv, _make_secs, _run_chain
    amps = np.asarray(amps, float)
    trials = len(amps)
    conv = _Conv(impl, vec=True)
    A = _make_secs(design._brA, impl, vec=True, sat=conv.state_sat)
    B = _make_secs(design._brB, impl, vec=True, sat=conv.state_sat)
    for s in A + B:
        for attr in ('x1', 'x2', 'y1', 'y2'):
            if hasattr(s, attr):
                setattr(s, attr, np.round(rng.uniform(-1, 1, trials) * amps).astype(np.int64))
        s.err = np.zeros(trials, np.int64)
    zero = np.zeros(trials, np.int64)
    hist = [[] for _ in design._outs]
    for t in range(steps):
        a, b = _run_chain(A, zero), _run_chain(B, zero)
        if t >= steps - tail:
            for h, (_, sA, sB) in zip(hist, design._outs):
                h.append(conv.out((a if sA > 0 else -a) + (b if sB > 0 else -b), 1))
    return [np.stack(h, axis=0) for h in hist]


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


def _fc(design):
    return getattr(design, 'f_c', None) or design.fs / 100



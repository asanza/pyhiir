"""
dsplots.py — the datasheet's figures, drawn with matplotlib into a Figure.
Shared by the GUI (Qt canvas) and the PDF report (SVG).

    for key, title in available(ds):
        fig = Figure(figsize=(6.7, 2.6))
        draw(key, fig, ds)

Every function reads only ``ds.plots`` (filled by datasheet.build) and
``ds.fs``.  Colours: the implemented response is the series colour (LP /
single output blue, HP orange); the ideal response is grey and dashed;
red is used for nothing but the critical items.
"""
import numpy as np

INK = '#191919'
INK2 = '#666666'
GRID = '#e6e6e6'
IDEAL = '#8c8c8c'
SERIES = ['#257de0', '#f47230', '#00b894', '#6a4ce2']
BAND_PASS = '#257de0'
BAND_STOP = '#8c8c8c'
CRITICAL = '#c62828'


def robust_ylim(v, lo=1, hi=99, pad=0.15):
    """y-limits from the percentiles of v (ignores spikes and NaN)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return -1.0, 1.0
    a, b = np.percentile(v, [lo, hi])
    if b - a < 1e-9:
        a, b = a - 0.5, b + 0.5
    d = (b - a) * pad
    return a - d, b + d


def _style(ax, xlabel=None, ylabel=None, logx=False):
    if logx:
        ax.set_xscale('log')
    ax.grid(True, which='major', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#999999')
        ax.spines[s].set_linewidth(0.7)
    ax.tick_params(colors=INK2, labelsize=7.5, width=0.6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK2)


def _legend(ax, **kw):
    h, l = ax.get_legend_handles_labels()
    if len(h) > 1:
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, **kw)


def _fscale(fs):
    """(divisor, unit) for a frequency axis up to fs/2."""
    top = fs / 2
    if top >= 2e6:
        return 1e6, 'MHz'
    if top >= 2e3:
        return 1e3, 'kHz'
    return 1.0, 'Hz'


def _tscale(tmax):
    if tmax >= 2:
        return 1.0, 's'
    if tmax >= 2e-3:
        return 1e3, 'ms'
    return 1e6, 'µs'


def _color(i):
    return SERIES[i % len(SERIES)]


def _many(ds):
    return len(ds.plots.get('response', {}).get('outputs', [])) > 1


# ═══════════════════════════════════════════════════════════════════════════
# Frequency response
# ═══════════════════════════════════════════════════════════════════════════

def magnitude(fig, ds):
    pr = ds.plots.get('response')
    if not pr:
        return False
    k, unit = _fscale(ds.fs)
    f = np.asarray(pr['f']) / k
    ax = fig.add_subplot(111)
    deepest = 0.0
    many = _many(ds)
    for i, (name, kind, di, dv, marks) in enumerate(pr['outputs']):
        di, dv = np.asarray(di), np.asarray(dv)
        lab = name.upper() if many else 'implemented'
        ax.plot(f, di, color=IDEAL, lw=1.0, ls=(0, (4, 2)), label='ideal' if i == 0 else None)
        ax.plot(f, dv, color=_color(i), lw=1.5, label=lab)
        # tolerance scheme: stopband limit and passband limit as lines
        att = marks.get('atten')
        rip = marks.get('ripple')
        sty = dict(color=_color(i), lw=0.9, alpha=0.6, solid_capstyle='butt')
        if att:
            deepest = max(deepest, att)
            s0, s1 = marks['sb']
            s0 = max(s0, f[0] * k)
            edge = s0 if kind == 'lp' else s1
            ax.plot([s0 / k, s1 / k], [-att, -att], **sty)
            ax.plot([edge / k, edge / k], [-att, 6], **sty)
        if rip is not None:
            p0, p1 = marks['pb']
            p0 = max(p0, f[0] * k)
            edge = p1 if kind == 'lp' else p0
            ax.plot([p0 / k, p1 / k], [-max(rip, 0.0)] * 2, **sty)
            ax.plot([edge / k, edge / k], [-max(rip, 0.0), -400], **sty)
    bottom = -max(80.0, deepest + 25)
    ax.set_ylim(bottom, 6)
    ax.set_xlim(f[0], f[-1])
    _style(ax, f'frequency [{unit}]', 'gain [dB]', logx=True)
    _legend(ax, loc='lower left' if pr['outputs'][0][1] == 'hp' else 'lower right')
    return True


def passband(fig, ds):
    """Passband detail: the ripple / flatness at a readable scale, one panel
    per output, linear frequency."""
    pr = ds.plots.get('response')
    if not pr:
        return False
    k, unit = _fscale(ds.fs)
    f = np.asarray(pr['f'])
    outs = pr['outputs']
    axes = fig.subplots(1, len(outs), squeeze=False)[0]
    many = len(outs) > 1
    for i, (ax, (name, kind, di, dv, marks)) in enumerate(zip(axes, outs)):
        di, dv = np.asarray(di), np.asarray(dv)
        p0, p1 = marks['pb']
        ext = 1.3 if marks.get('ripple') is not None else 3.0
        if kind == 'lp':
            a, b = 0.0, min(p1 * ext, ds.fs / 2)
        else:
            a, b = max(0.0, ds.fs / 2 - (ds.fs / 2 - p0) * ext), ds.fs / 2
        if kind == 'hp' and not many and p0 < ds.fs * 1e-3:
            a, b = 0.0, min(p0 * 40, ds.fs / 2)         # DC blocker: the low end matters
        sel = (f >= a) & (f <= b)
        inpb = (f >= p0) & (f <= p1)
        worst = max([float(np.max(np.abs(x[inpb]))) for x in (di, dv) if inpb.any()] or [0.0])
        ax.plot(f[sel] / k, di[sel], color=IDEAL, lw=1.0, ls=(0, (4, 2)), label='ideal')
        ax.plot(f[sel] / k, dv[sel], color=_color(i), lw=1.5,
                label=name.upper() if many else 'implemented')
        ax.axvline((p1 if kind == 'lp' else p0) / k, color=INK2, lw=0.6, ls=':')
        span = max(4 * worst, 0.02)
        ax.set_ylim(-span, span / 3)
        ax.set_xlim(a / k, b / k)
        _style(ax, f'frequency [{unit}]', 'gain [dB]' if i == 0 else None)
        ax.ticklabel_format(axis='y', useOffset=False)
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc='lower left')
    return True


def group_delay(fig, ds):
    pr = ds.plots.get('response')
    if not pr or not pr.get('gd'):
        return False
    k, unit = _fscale(ds.fs)
    f = np.asarray(pr['f']) / k
    ax = fig.add_subplot(111)
    many = _many(ds)
    allv = []
    for i, (name, gi, gv) in enumerate(pr['gd']):
        gi, gv = np.asarray(gi, float), np.asarray(gv, float)
        ax.plot(f, gi, color=IDEAL, lw=1.0, ls=(0, (4, 2)), label='ideal' if i == 0 else None)
        ax.plot(f, gv, color=_color(i), lw=1.5, label=name.upper() if many else 'implemented')
        allv += [gi, gv]
    ax.set_ylim(*robust_ylim(np.concatenate(allv), 0.5, 99.5))
    ax.set_xlim(f[0], f[-1])
    us = 1e6 / ds.fs
    _style(ax, f'frequency [{unit}]',
           f'group delay [samples]\n1 sample = {us:.3g} µs' if us < 1000 else
           f'group delay [samples]\n1 sample = {us / 1000:.3g} ms', logx=True)
    _legend(ax, loc='upper right')
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Time domain
# ═══════════════════════════════════════════════════════════════════════════

def _decimate(t, *ys, n=4000):
    step = max(1, len(t) // n)
    return (t[::step],) + tuple(np.asarray(y)[::step] for y in ys)


def step(fig, ds):
    ps = ds.plots.get('step')
    if not ps:
        return False
    t = np.asarray(ps['t'])
    end = 0
    for o in ps['outputs']:
        m = [v for v in o['marks'].values() if v]
        end = max(end, int(1.5 * max(m)) if m else len(t))
    end = min(len(t), max(end, 32))
    tk, tu = _tscale(t[end - 1])
    ax = fig.add_subplot(111)
    many = len(ps['outputs']) > 1
    ax.plot(t[:end] * tk, np.asarray(ps['x'])[:end], color='#bbbbbb', lw=0.9, label='input')
    for i, o in enumerate(ps['outputs']):
        tt, yi, yv = _decimate(t[:end], o['ideal'][:end], o['impl'][:end])
        ax.plot(tt * tk, yi, color=IDEAL, lw=1.0, ls=(0, (4, 2)), label='ideal' if i == 0 else None)
        ax.plot(tt * tk, yv, color=_color(i), lw=1.5, label=o['name'].upper() if many else 'implemented')
        s1 = o['marks'].get('settle_1')
        if s1:
            ax.axvline(s1 / ds.fs * tk, color=_color(i), lw=0.7, ls=':')
    _style(ax, f'time [{tu}]', 'output [FS]')
    ax.set_xlim(0, t[end - 1] * tk)
    _legend(ax, loc='best')
    return True


def idle(fig, ds):
    rows = [r for r in ds.plots.get('idle') or [] if r.get('trace') is not None and r['amp']]
    if not rows:
        return False
    ax = fig.add_subplot(111)
    for i, r in enumerate(rows):
        y = np.asarray(r['trace'])
        ax.step(np.arange(len(y)), y, where='post', color=_color(i), lw=1.2,
                label=f"{r['name'].upper()}: ±{r['amp']} LSB, period {r['period']}")
    _style(ax, 'samples (end of the zero-input run)', 'output [LSB]')
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc='upper right')
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Quantisation
# ═══════════════════════════════════════════════════════════════════════════

def noise(fig, ds):
    pn = ds.plots.get('noise')
    if not pn:
        return False
    k, unit = _fscale(ds.fs)
    axes = fig.subplots(len(pn), 1, squeeze=False)[:, 0]
    for i, (ax, n) in enumerate(zip(axes, pn)):
        f = np.asarray(n['f'])
        psd = np.asarray(n['psd'])
        sel = f > 0
        db = lambda p: 10 * np.log10(np.maximum(np.asarray(p, float), 1e-300) / 0.5)
        ax.axvspan(max(n['pb'][0], f[sel][0]) / k, n['pb'][1] / k, color=BAND_PASS, alpha=0.07, lw=0)
        ax.axvspan(max(n['sb'][0], f[sel][0]) / k, n['sb'][1] / k, color=BAND_STOP, alpha=0.12, lw=0)
        ax.plot(f[sel] / k, db(psd[sel]), color=_color(i), lw=1.0, label='measured')
        vals = [db(psd[sel])]
        if n.get('ppsd') is not None:
            pf = np.asarray(n['pf'])
            ps = pf > 0
            ax.plot(pf[ps] / k, db(np.asarray(n['ppsd'])[ps]), color=INK, lw=0.9, ls=(0, (4, 2)),
                    label='predicted')
        if n.get('floor'):
            ax.axhline(float(db(n['floor'])), color=IDEAL, lw=0.8, ls=':', label='one rounding (ideal)')
        v = np.concatenate(vals)
        lo, hi = robust_ylim(v, 1, 99.9, 0.3)
        if n.get('floor'):
            lo = min(lo, float(db(n['floor'])) - 10)
        ax.set_ylim(lo, hi)
        _style(ax, f'frequency [{unit}]' if ax is axes[-1] else None,
               ('noise [dBFS/Hz]' + (f"\n{n['name'].upper()}" if len(pn) > 1 else '')), logx=True)
        ax.set_xlim(f[sel][0] / k, f[-1] / k)
        if i == 0:
            _legend(ax, loc='lower left', ncol=3)
    return True


def spectrum(fig, ds):
    ps = ds.plots.get('sine')
    if not ps:
        return False
    k, unit = _fscale(ds.fs)
    axes = fig.subplots(len(ps), 1, squeeze=False)[:, 0]
    for i, (ax, s) in enumerate(zip(axes, ps)):
        f = np.asarray(s['f'])
        db = np.asarray(s['db'])
        sel = f > 0
        ax.plot(f[sel] / k, db[sel], color=_color(i), lw=0.8)
        floor = float(np.percentile(db[sel], 5))
        sp = s['spur']
        j = int(np.argmin(np.abs(f - sp)))
        ax.plot([sp / k], [db[j]], 'o', ms=4, mfc='none', mec=INK, mew=0.8)
        ax.annotate(f"SFDR {s['sfdr']:.1f} dB" if s['sfdr'] < 200 else "SFDR > 200 dB",
                    (sp / k, db[j]), xytext=(6, 6), textcoords='offset points', fontsize=7,
                    color=INK)
        ax.set_ylim(max(floor - 10, -220), 8)
        _style(ax, f'frequency [{unit}]' if ax is axes[-1] else None,
               'dBc' + (f"\n{s['name'].upper()}" if len(ps) > 1 else ''), logx=True)
        ax.set_xlim(f[sel][0] / k, f[-1] / k)
    return True


def levels(fig, ds):
    pl = ds.plots.get('levels')
    if not pl or not pl.get('rows'):
        return False
    rows = sorted(pl['rows'], key=lambda r: r[2])[:16]
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))[::-1]
    lo = min(r[2] for r in rows)
    base = min(lo - 3, pl['level_db'] - 3)
    for yi, (name, kind, v) in zip(y, rows):
        c = SERIES[0] if kind == 'node' else SERIES[1]
        ax.barh(yi, v - base, left=base, height=0.62, color=c, lw=0)
    for kind, c, lab in (('node', SERIES[0], 'internal node (guard bits)'),
                         ('output', SERIES[1], 'output (full scale)')):
        if any(r[1] == kind for r in rows):
            ax.barh([], [], color=c, label=lab)
    ax.axvline(pl['level_db'], color=INK, lw=1.0, ls=(0, (4, 2)), label='configured input level')
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlim(base, max(max(r[2] for r in rows), pl['level_db']) + 3)
    _style(ax, 'largest input that cannot overflow, any sequence [dBFS]')
    ax.grid(False, axis='y')
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc='lower left',
              bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Coefficients and comparison
# ═══════════════════════════════════════════════════════════════════════════

def wordlength(fig, ds):
    pw = ds.plots.get('wordlength')
    if not pw:
        return False
    rows = pw['rows']
    bits = [r['bits'] for r in rows]
    ax = fig.add_subplot(111)
    if 'stopband_db' in rows[0]:
        v = [-r['stopband_db'] for r in rows]
        ax.plot(bits, v, 'o-', color=SERIES[0], lw=1.5, ms=3.5)
        _style(ax, 'coefficient bits', 'stopband attenuation [dB]')
    else:
        v = [abs(r['f3db'] / rows[-1]['f3db'] - 1) * 100 if r['f3db'] else np.nan for r in rows]
        ax.semilogy(bits, np.maximum(v, 1e-6), 'o-', color=SERIES[0], lw=1.5, ms=3.5)
        ax.axhline(1.0, color=IDEAL, lw=0.8, ls=':')
        _style(ax, 'coefficient bits', '−3 dB point error [%]')
    if pw.get('have'):
        ax.axvline(pw['have'], color=INK, lw=1.0, ls=(0, (4, 2)))
        ax.annotate(f"this implementation: {pw['have']} bits", (pw['have'], 0.04),
                    xycoords=('data', 'axes fraction'), xytext=(4, 0),
                    textcoords='offset points', fontsize=7, color=INK, va='bottom')
    return True


def _short(r):
    imp = r.get('impl') or {}
    if imp.get('data', '').startswith('float'):
        return imp['data']
    return f"{imp.get('data', '')} {imp.get('datapath', '')}".strip() or r['label']


def comparison(fig, ds):
    rows = [r for r in ds.comparison or [] if r.get('stable') and r.get('snr') is not None]
    if len(rows) < 2:
        return False
    ax = fig.add_subplot(111)
    have_cyc = all(r.get('cycles') for r in rows)
    if have_cyc:
        for j, r in enumerate(sorted(rows, key=lambda r: r['cycles'])):
            cur = r.get('current')
            ax.plot(r['cycles'], min(r['snr'], 200), 'o', ms=8 if cur else 6,
                    color=SERIES[0], mec=INK if cur else 'white', mew=1.4 if cur else 0.8)
            ax.annotate(_short(r) + ("  (this)" if cur else ""), (r['cycles'], min(r['snr'], 200)),
                        xytext=(7, 4 if j % 2 == 0 else -10), textcoords='offset points',
                        fontsize=7, color=INK)
        ax.set_xscale('log')
        _style(ax, 'cycles per sample (estimated)', 'passband SNR [dB]')
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0 / 1.2, x1 * 2.5)
    else:
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows):
            ax.barh(yi, min(r['snr'], 200), height=0.6,
                    color=SERIES[0] if r.get('current') else '#9fc3ee', lw=0)
            ax.text(min(r['snr'], 200) + 1, yi, f"{r['snr']:.0f} dB", va='center', fontsize=7,
                    color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([_short(r) + ("  (this)" if r.get('current') else "") for r in rows],
                           fontsize=7)
        ax.grid(False, axis='y')
        _style(ax, 'passband SNR, full-scale sine [dB]')
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════

PLOTS = [
    ('magnitude', "Magnitude response", magnitude, 2.7),
    ('passband', "Passband detail", passband, 2.3),
    ('group_delay', "Group delay", group_delay, 2.3),
    ('step', "Step response", step, 2.3),
    ('noise', "Quantisation noise spectrum", noise, 2.4),
    ('spectrum', "Output spectrum, full-scale sine", spectrum, 2.4),
    ('idle', "Idle oscillation", idle, 2.0),
    ('levels', "Input headroom per node", levels, 2.6),
    ('wordlength', "Response vs coefficient bits", wordlength, 2.2),
    ('comparison', "Implementations compared", comparison, 2.4),
]

_BY_KEY = {k: (t, fn, h) for k, t, fn, h in PLOTS}

CAPTIONS = {
    'magnitude': "Grey dashed: ideal filter. Solid: implemented (rounded coefficients). "
                 "Thin lines: the tolerance scheme (passband edge and stopband limit).",
    'passband': "The passband at a scale where ripple and droop are visible; the dotted "
                "line is the passband edge.",
    'group_delay': "Delay of a narrowband signal versus frequency.",
    'step': "Step of 0.5 of full scale; dotted line: settled to within 1 %.",
    'noise': "Spectral density of the output error (implementation minus exact filter), "
             "white-noise input. Blue band: passband; grey band: stopband.",
    'spectrum': "Output spectrum for a −1 dBFS sine in the passband, relative to the "
                "carrier. The circle marks the largest spur.",
    'idle': "The worst idle oscillation found (zero input after excitation).",
    'levels': "Largest input that cannot overflow each node, for any input sequence. "
              "Bars to the left of the dashed line can overflow at the configured level.",
    'wordlength': "How the response follows the coefficient word length.",
    'comparison': "The same filter with other datapaths; passband SNR for a full-scale sine.",
}


def height(key, ds):
    """Suggested figure height [inch] at 6.7 inch width."""
    h = _BY_KEY[key][2]
    n = len(ds.plots.get('noise') or [])
    if key in ('noise', 'spectrum') and n > 1:
        h = 1.6 * n + 0.6
    if key == 'levels':
        rows = len((ds.plots.get('levels') or {}).get('rows', []))
        h = max(1.6, min(16, rows) * 0.2 + 0.8)
    return h


def can_draw(key, ds):
    from matplotlib.figure import Figure
    try:
        return bool(_BY_KEY[key][1](Figure(), ds))
    except Exception:                                  # pragma: no cover
        return False


def available(ds):
    """[(key, title)] of the figures this datasheet can draw."""
    return [(k, t) for k, t, _, _ in PLOTS if can_draw(k, ds)]


def draw(key, fig, ds):
    """Draw figure `key` into a matplotlib Figure.  False if not applicable."""
    ok = _BY_KEY[key][1](fig, ds)
    if ok:
        fig.set_facecolor('white')
    return ok

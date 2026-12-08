"""
report.py — what leaves pyhiir: project files, the C package and the PDF report.

    Project            design spec + implementation choices (+ target, input
                       level, clock); saved as .pyhiir.json
    design_hash(...)   hash of the generated filter code: the same project
                       always gives the same hash
    export_package     xx.h, xx_test.c, xx_bench.c, README.txt, xx.pyhiir.json
    report_pdf         archive report (matplotlib PdfPages, no new dependency);
                       the project JSON is embedded in the PDF metadata, so
                       load_project() reads it back from the PDF
    PLOTS              check key → plot function(ax, check, design), shared
                       by the GUI and the report
"""
import base64
import datetime
import hashlib
import json
import os
import re
import textwrap
from dataclasses import dataclass, field

import numpy as np

from .fixedpoint import Impl, as_impl, DATAPATH_TEXT, ROUNDING_TEXT


def _version():
    try:
        from importlib.metadata import version
        return version('pyhiir')
    except Exception:                                   # pragma: no cover
        return 'dev'


VERSION = _version()
PROJECT_FORMAT = 1


# ═══════════════════════════════════════════════════════════════════════════
# Project
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Project:
    spec: dict                              # design.spec()
    impl: dict = field(default_factory=lambda: Impl('Q15', 'D32', 'auto', 'ef').to_dict())
    target: str = 'cortex-m4'
    level_db: float = 0.0                   # largest input, dBFS
    clock_hz: float = 48e6
    init_steady: bool = False
    prefix: str = ''

    @classmethod
    def from_design(cls, design, impl, **kw):
        return cls(spec=design.spec(), impl=as_impl(impl).to_dict(), **kw)

    def design(self):
        from .dcblock import design_from_spec
        return design_from_spec(self.spec)

    @property
    def level(self):
        return float(10 ** (self.level_db / 20))

    def resolved(self, design=None):
        """Concrete Impl; 'auto' guard bits for the project's input level."""
        design = design or self.design()
        imp = Impl.from_dict(self.impl)
        if imp.fixed and imp.guard == 'auto':
            from .analysis import auto_guard
            imp = auto_guard(design, imp, self.level)
        return design.resolve(imp)

    def c_prefix(self, design=None):
        return self.prefix or (design or self.design()).default_prefix

    def to_dict(self):
        design = self.design()
        imp = self.resolved(design)
        return dict(pyhiir=VERSION, format=PROJECT_FORMAT, design=dict(self.spec),
                    impl=dict(self.impl), resolved_impl=imp.to_dict(), target=self.target,
                    input_level_dbfs=self.level_db, clock_hz=self.clock_hz,
                    init_steady=self.init_steady, prefix=self.c_prefix(design),
                    hash=design_hash(design, imp, self.c_prefix(design)))

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d):
        if d.get('format', 1) > PROJECT_FORMAT:
            raise ValueError("project written by a newer pyhiir")
        return cls(spec=dict(d['design']), impl=dict(d['impl']),
                   target=d.get('target', 'cortex-m4'),
                   level_db=float(d.get('input_level_dbfs', 0.0)),
                   clock_hz=float(d.get('clock_hz', 48e6)),
                   init_steady=bool(d.get('init_steady', False)),
                   prefix=d.get('prefix', ''))

    def save(self, path):
        with open(path, 'w') as fh:
            fh.write(self.to_json() + "\n")


_PDF_MARK = b'PYHIIR1:'


def load_project(path):
    """Project from a .pyhiir.json file or from a pyhiir PDF report."""
    with open(path, 'rb') as fh:
        raw = fh.read()
    if raw.startswith(b'%PDF'):
        m = re.search(re.escape(_PDF_MARK) + rb'([A-Za-z0-9+/=]+)', raw)
        if not m:
            raise ValueError("this PDF carries no pyhiir design")
        return Project.from_dict(json.loads(base64.b64decode(m.group(1))))
    return Project.from_dict(json.loads(raw.decode('utf-8')))


def design_hash(design, impl, prefix=None):
    """First 16 hex digits of the SHA-256 of the generated filter code."""
    impl = design.resolve(impl)
    code = design.c_code(impl, prefix=prefix or design.default_prefix)
    return hashlib.sha256(code.encode('utf-8')).hexdigest()[:16]


# ═══════════════════════════════════════════════════════════════════════════
# C package
# ═══════════════════════════════════════════════════════════════════════════

def _design_title(design):
    t = getattr(design, 'title', None)
    t = t() if callable(t) else t
    return t or type(design).__name__


def _spec_lines(spec):
    return [f"{k} = {v}" for k, v in spec.items() if k != 'type']


def _cost_lines(c):
    if not c or not c.get('available'):
        return [f"{c.get('target', '?')}: {c.get('reason', 'not measured')}"] if c else []
    s = (f"{c['target']}: code {c['code_bytes']} B"
         + (f" + helpers {c['helper_bytes']} B" if c.get('helper_bytes') else "")
         + (f", tables {c['const_bytes']} B" if c.get('const_bytes') else "")
         + f", state {c['state_bytes']} B per channel")
    out = [s]
    if 'cycles_avg' in c:
        t = f"  about {c['cycles_avg']:.0f} cycles per sample (burst max {c['cycles_max']})"
        if 'load' in c:
            t += f", {100 * c['load']:.2f} % CPU at the given clock"
        out.append(t)
    return out


def header_extra(project, design, impl, analysis=None, cost=None):
    """Lines for the header comment: provenance, analysis summary, cost."""
    h = design_hash(design, impl, project.c_prefix(design))
    lines = [f"pyhiir {VERSION}, design hash {h}",
             f"Specification: {_design_title(design)}, " + ", ".join(_spec_lines(project.spec))]
    if analysis is not None:
        lines += ["", f"Analysis for inputs up to {project.level_db:+.1f} dBFS "
                      f"(verdict: {analysis.verdict.upper()}):"]
        lines += ["  " + s for s in analysis.summary_lines()]
    if cost:
        lines += ["", "Target cost (estimate):"] + ["  " + s for s in _cost_lines(cost)]
    return [w for ln in lines for w in (textwrap.wrap(ln, 76, subsequent_indent='      ')
                                        if ln else [""])]


def _target_block(project, impl, prefix):
    from .targets import get_target
    try:
        t = get_target(project.target)
    except ValueError:
        return []
    if not (t.mul16 and impl.fixed and impl.datapath != 'D32'):
        return []
    P = prefix.upper()
    return [f"/* {t.name}: one hardware 16 x 16 product (LLVM for RL78 intrinsic).",
            f" * Define {P}_MUL16 yourself before including this header to override. */",
            f"#if defined(__RL78__) && defined(__clang__) && !defined({P}_MUL16)",
            f"#define {P}_MUL16(a, b) {t.mul16}",
            "#endif", ""]


def package_header(project, analysis=None, cost=None, design=None):
    design = design or project.design()
    imp = project.resolved(design)
    prefix = project.c_prefix(design)
    code = design.c_code(imp, prefix=prefix,
                         extra=header_extra(project, design, imp, analysis, cost))
    block = _target_block(project, imp, prefix)
    if block:
        i = code.index('*/\n') + 3
        code = code[:i] + "\n" + "\n".join(block) + code[i:]
    return code


_README = """\
{title} — generated by pyhiir {version}
{rule}

Design hash {hash}  (hash of the filter code; "Load design" reproduces it)
Implementation: {impl}

Files
  {p}.h          the filter: state type, init, init_steady, process,
                 process_frames (multi-channel, interleaved)
  {p}_test.c     int {p}_selftest(void): bit-exact expected outputs from
                 pyhiir; returns the number of mismatching samples
  {p}_bench.c    cycles per sample (DWT on Cortex-M3/M4/M7/M33, SysTick on
                 Cortex-M0/M0+, or your own PYHIIR_BENCH_NOW timer)
  {p}.pyhiir.json  the design, for "Load design" in pyhiir

Use
  #include "{p}.h"
  static {p}_state_t s;            one state per channel
  {p}_init(&s);                    or {p}_init_steady(&s, x0) to start
                                   settled on a constant input x0
{use}

Notes
  * process() only touches its own state: one state per channel, and the
    same filter may run in several ISRs on different states.
  * Inputs up to {level:+.1f} dBFS were analysed{guard}.
  * Saturation: section outputs saturate; accumulators cannot overflow.
  * Bring-up: build {p}_test.c into the firmware once and check that
    {p}_selftest() returns 0 with the compiler and options of the product.
{target}
Analysis
{analysis}
"""


def readme_text(project, analysis=None, cost=None, design=None):
    design = design or project.design()
    imp = project.resolved(design)
    p = project.c_prefix(design)
    n_out, _ = design.c_signature()
    T = imp.ctype
    use = (f"  y = {p}_process(&s, x);         one sample in, one out" if n_out == 1 else
           f"  {p}_process(&s, x, &lp, &hp);   one sample in, both outputs")
    use += f"\n  {p}_process_frames(states, nch, in, out..., nframes)   interleaved"
    guard = (f" with {imp.guard} guard\n    bits; larger inputs can saturate internally" if imp.fixed else "")
    tgt = ""
    if cost:
        notes = [n.replace('XX_', f'{p.upper()}_') for n in cost.get('notes', [])]
        tgt = ("\nTarget\n" + "\n".join("  " + s for s in _cost_lines(cost))
               + "".join("\n" + textwrap.fill(n, 76, initial_indent='  * ',
                                               subsequent_indent='    ') for n in notes) + "\n")
    ana = ("\n".join(textwrap.fill(s, 76, initial_indent='  ', subsequent_indent='        ')
                      for s in analysis.summary_lines()) if analysis is not None
           else "  (not run)")
    title = f"{_design_title(design)} ({p}.h)"
    return _README.format(title=title, version=VERSION, rule="=" * len(title + VERSION + " — generated by pyhiir "),
                          hash=design_hash(design, imp, p), impl=imp.label() + f" ({T})",
                          p=p, use=use, level=project.level_db, guard=guard, target=tgt,
                          analysis=ana)


def export_package(project, folder, analysis=None, cost=None, test_len=256):
    """Write the C package into folder; returns the list of paths."""
    from .ctest import selftest_c, bench_c
    design = project.design()
    imp = project.resolved(design)
    p = project.c_prefix(design)
    os.makedirs(folder, exist_ok=True)
    files = {
        f"{p}.h": package_header(project, analysis, cost, design),
        f"{p}_test.c": selftest_c(design, imp, prefix=p, n=test_len),
        f"{p}_bench.c": bench_c(design, imp, prefix=p),
        "README.txt": readme_text(project, analysis, cost, design),
        f"{p}.pyhiir.json": project.to_json() + "\n",
    }
    out = []
    for name, text in files.items():
        path = os.path.join(folder, name)
        with open(path, 'w', newline='\n') as fh:
            fh.write(text)
        out.append(path)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Plots shared by the GUI and the report
# ═══════════════════════════════════════════════════════════════════════════

PALETTE = dict(a='#3b82c4', b='#e07b39', ok='#3a9a4a', warn='#d9a400', fail='#cc3b3b',
               muted='#888888', info='#7a6fc0')
VERDICT_COLOR = {'ok': PALETTE['ok'], 'warn': PALETTE['warn'], 'fail': PALETTE['fail'],
                 'info': PALETTE['info']}


def plot_headroom(ax, check, design=None, impl=None):
    g = check.data.get('gains') or []
    if not g:
        return False
    level = check.data.get('level', 1.0) or 1.0
    names = [r['name'] for r in g]
    vals = [r['l1'] * level for r in g]
    cols = [PALETTE['a'] if r['kind'] == 'node' else PALETTE['b'] for r in g]
    y = np.arange(len(g))
    ax.barh(y, vals, color=cols)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    guard = check.data.get('guard')
    if guard is not None and check.data.get('need') is not None:
        ax.axvline(2 ** guard, color=PALETTE['fail'], ls='--', lw=1.2,
                   label=f"node limit: {guard} guard bits (×{2 ** guard})")
    ax.axvline(1.0, color=PALETTE['muted'], ls=':', lw=1.0, label="full scale (outputs clip)")
    ax.set_xlabel("worst-case peak (L1 gain × input level)")
    ax.set_title("Node gains: blue internal nodes, orange outputs", fontsize=10)
    ax.legend(fontsize=8, loc='lower right')
    return True


def plot_noise(ax, check, design=None, impl=None):
    meas, pred = check.data.get('measured'), check.data.get('predicted')
    if not meas:
        return False
    cols = [PALETTE['a'], PALETTE['b'], PALETTE['ok'], PALETTE['info']]
    for k, (name, m) in enumerate(meas.items()):
        if 'psd' not in m:
            continue
        f, psd = np.asarray(m['f']), np.asarray(m['psd'])
        ok = f > 0
        ax.semilogx(f[ok], 10 * np.log10(psd[ok] + 1e-300), color=cols[k % 4], lw=0.8,
                    alpha=0.8, label=f"{name} measured")
        if pred and name in pred and pred[name].get('psd') is not None:
            pf, pp = np.asarray(pred[name]['f']), np.asarray(pred[name]['psd'])
            ok = pf > 0
            ax.semilogx(pf[ok], 10 * np.log10(pp[ok] + 1e-300), color=cols[k % 4], lw=1.8,
                        ls='--', label=f"{name} predicted")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Noise PSD [dB re 1/Hz, full scale = 1]")
    ax.set_title("Output quantisation noise", fontsize=10)
    ax.legend(fontsize=8)
    return True


def plot_wordlength(ax, check, design=None, impl=None):
    rows = check.data.get('rows') or []
    if not rows:
        return False
    metric = next((k for k in rows[0] if k not in ('bits', 'ok')
                   and isinstance(rows[0][k], (int, float))), None)
    if metric is None:
        return False
    bits = np.array([r['bits'] for r in rows])
    vals = np.array([r[metric] if r[metric] is not None else np.nan for r in rows], float)
    ax.plot(bits, vals, color=PALETTE['a'], lw=1.2)
    okm = np.array([bool(r.get('ok')) for r in rows])
    ax.scatter(bits[okm], vals[okm], color=PALETTE['ok'], s=14, zorder=3, label="meets the spec")
    ax.scatter(bits[~okm], vals[~okm], color=PALETTE['fail'], s=14, zorder=3, label="misses")
    if check.data.get('best'):
        ax.axvline(check.data['best'], color=PALETTE['ok'], ls=':', lw=1.0,
                   label=f"needed ≈ {check.data['best']} bits")
    if check.data.get('have'):
        ax.axvline(check.data['have'], color=PALETTE['muted'], ls='--', lw=1.0,
                   label=f"datapath: {check.data['have']} bits")
    ax.set_xlabel("coefficient bits")
    ax.set_ylabel(metric.replace('_', ' '))
    ax.set_title("Coefficient word-length sweep", fontsize=10)
    ax.legend(fontsize=8)
    return True


def plot_transients(ax, check, design=None, impl=None):
    d = check.data
    if 'cold' not in d:
        return False
    t = np.asarray(d['t'])
    fs = getattr(design, 'fs', None)
    tt = t / fs if fs else t
    ax.plot(tt, np.asarray(d['x']), color=PALETTE['muted'], lw=0.5, alpha=0.35, zorder=0,
            label="input")
    ax.plot(tt, np.asarray(d['cold']), color=PALETTE['b'], lw=1.2, label="init()")
    ax.plot(tt, np.asarray(d['warm']), color=PALETTE['a'], lw=1.2, label="init_steady(x0)")
    if d.get('settle'):
        ax.axvline(d['settle'] / fs if fs else d['settle'], color=PALETTE['ok'], ls=':',
                   lw=1.0, label="settled")
    ax.set_xlabel("Time [s]" if fs else "samples")
    ax.set_title("Start-up on a constant input", fontsize=10)
    ax.legend(fontsize=8)
    return True


def plot_coefficients(ax, check, design=None, impl=None):
    """Magnitude with ideal and implemented (quantised) coefficients."""
    if design is None or impl is None:
        return False
    fs = design.fs
    fc = getattr(design, 'f_c', None) or (design.f3db() if hasattr(design, 'f3db') else None) \
        or fs / 100
    f = np.geomspace(max(fs * 1e-6, fc / 1000), fs / 2, 4096)
    cols = [PALETTE['a'], PALETTE['b']]
    lows = []
    for cimp, lbl, ls, lw in (('float64', 'ideal', '-', 1.8), (impl, 'implemented', '--', 1.1)):
        for k, (name, h) in enumerate(responses(design, f, cimp)):
            db = 20 * np.log10(np.abs(h) + 1e-12)
            lows.append(np.percentile(db, 2))
            ax.semilogx(f, db, color=cols[k % 2], ls=ls, lw=lw, label=f"{name} {lbl}")
    att = getattr(design, 'attenuation_db', None)
    ax.set_ylim(-(att + 30) if att else max(-160, min(lows) - 10), 5)
    ax.set_xlim(f[0], f[-1])
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Magnitude [dB]")
    ax.set_title("Coefficients: ideal vs implemented", fontsize=10)
    ax.legend(fontsize=8)
    return True


PLOTS = {'coefficients': plot_coefficients, 'headroom': plot_headroom, 'noise': plot_noise, 'wordlength': plot_wordlength,
         'transients': plot_transients}


def phase_and_delay(h, w, latency=0, floor_db=-60):
    """Unwrapped phase (latency removed) and group delay, blanked where the
    magnitude is below floor_db: near the stopband zeros both are noise."""
    resid = h * np.exp(1j * w * latency)
    ph = np.unwrap(np.angle(resid))
    gd = latency - np.gradient(ph, w)
    mag = np.abs(h)
    low = mag < np.max(mag) * 10 ** (floor_db / 20)
    # the gradient straddles one sample on each side of a blanked region
    low = low | np.r_[low[1:], False] | np.r_[False, low[:-1]]
    ph, gd = ph.copy(), gd.copy()
    ph[low] = np.nan
    gd[low] = np.nan
    return ph, gd


def robust_ylim(v, lo=1, hi=99, pad=0.15):
    """y-limits from percentiles: isolated spikes (near zeros) do not set
    the scale."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return -1, 1
    a, b = np.percentile(v, lo), np.percentile(v, hi)
    a, b = min(a, np.min(v[v >= a])), max(b, np.max(v[v <= b]))
    span = max(b - a, 1e-9 + 1e-3 * abs(b))
    return a - pad * span, b + pad * span


def responses(design, f, impl):
    """[(output name, complex response)] at frequencies f."""
    hs = design.freq_response_outputs(f, impl)
    return list(zip(design.outputs, hs))


# ═══════════════════════════════════════════════════════════════════════════
# PDF report
# ═══════════════════════════════════════════════════════════════════════════

_A4 = (8.27, 11.69)
_TOP, _BOTTOM = 0.92, 0.055


def _line_step(size):
    return size * 1.45 / 72 / _A4[1]


def _per_page(size):
    return int((_TOP - _BOTTOM) / _line_step(size))


def _page(title=None):
    from matplotlib.figure import Figure
    fig = Figure(figsize=_A4)
    if title:
        fig.text(0.07, 0.955, title, fontsize=15, weight='bold')
    return fig


def _footer(fig, project_hash, page):
    fig.text(0.07, 0.025, f"pyhiir {VERSION} · design {project_hash}", fontsize=7, color='#777777')
    fig.text(0.93, 0.025, str(page), fontsize=7, color='#777777', ha='right')


def _text_block(fig, lines, top=_TOP, size=9, mono=False, x=0.07, step=None):
    step = step or _line_step(size)
    y = top
    for ln in lines:
        if isinstance(ln, tuple):
            ln, kw = ln
        else:
            kw = {}
        fig.text(x, y, ln, fontsize=kw.pop('size', size), family='monospace' if mono else None,
                 va='top', **kw)
        y -= step
    return y


def _wrap(lines, width):
    out = []
    for ln in lines:
        out += textwrap.wrap(ln, width, subsequent_indent='    ', replace_whitespace=False,
                             drop_whitespace=False) or [""]
    return out


def report_pdf(project, path, analysis=None, costs=(), include_code=True, progress=None):
    """Write the archive report.  costs: target.cost() dicts (first = the
    selected target).  Returns path."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    design = project.design()
    imp = project.resolved(design)
    prefix = project.c_prefix(design)
    h = design_hash(design, imp, prefix)
    pj = project.to_dict()
    blob = base64.b64encode(json.dumps(pj, separators=(',', ':')).encode()).decode()
    now = datetime.datetime.now()
    title = _design_title(design)
    meta = {'Title': f"pyhiir report — {title}", 'Author': 'pyhiir', 'Creator': f'pyhiir {VERSION}',
            'Subject': f"{title}, {imp.label()}, design hash {h}",
            'Keywords': f"pyhiir design {_PDF_MARK.decode()}{blob}",
            'CreationDate': now.astimezone()}
    page = [0]

    def emit(pdf, fig):
        page[0] += 1
        _footer(fig, h, page[0])
        pdf.savefig(fig)

    def step(msg):
        if progress:
            progress(msg)

    with matplotlib.style.context('default'), PdfPages(path, metadata=meta) as pdf:
        # 1. cover
        step("cover")
        fig = _page()
        fig.text(0.07, 0.86, "Filter design report", fontsize=24, weight='bold')
        fig.text(0.07, 0.82, title, fontsize=16)
        lines = [f"Implementation   {imp.label()}",
                 f"Target           {project.target}",
                 f"Prefix           {prefix}_*",
                 f"Design hash      {h}",
                 f"Date             {now:%Y-%m-%d %H:%M}",
                 f"pyhiir           {VERSION}"]
        y = _text_block(fig, lines, top=0.77, size=10, mono=True)
        if analysis is not None:
            v = analysis.verdict
            fig.text(0.07, y - 0.03, f"Verdict: {v.upper()}", fontsize=18, weight='bold',
                     color=VERDICT_COLOR[v])
            y -= 0.08
            for c in analysis.checks:
                fig.text(0.07, y, "●", color=VERDICT_COLOR[c.verdict], fontsize=11, va='top')
                for k, ln in enumerate(textwrap.wrap(f"{c.title}: {c.summary}", 92)):
                    fig.text(0.10, y, ln, fontsize=8.5, va='top')
                    y -= 0.019
                y -= 0.006
        else:
            fig.text(0.07, y - 0.03, "Robustness analysis not run.", fontsize=12)
        emit(pdf, fig)

        # 2. specification and implementation
        step("specification")
        fig = _page("Specification and implementation")
        lines = [("Design", dict(weight='bold', size=11)), f"  {title}"]
        lines += [f"  {s}" for s in _spec_lines(project.spec)]
        lines += ["", ("Implementation", dict(weight='bold', size=11))]
        if imp.fixed:
            lines += [f"  data        {imp.data} ({imp.ctype} in / out)",
                      f"  datapath    {imp.datapath}: {DATAPATH_TEXT[imp.datapath]}",
                      f"  state       Q{imp.guard + 1}.{imp.F}, {imp.guard} guard bits"
                      + (" (chosen automatically)" if project.impl.get('guard') == 'auto' else ""),
                      f"  rounding    {ROUNDING_TEXT[imp.rounding]}",
                      f"  saturation  {'section outputs saturate' if imp.saturate else 'none'}"]
        else:
            lines += [f"  data        {imp.data} ({imp.ctype}) for data, state and coefficients"]
        lines += ["", ("Operating conditions", dict(weight='bold', size=11)),
                  f"  input level up to {project.level_db:+.1f} dBFS",
                  f"  target {project.target}, clock {project.clock_hz / 1e6:g} MHz",
                  f"  start-up: {'init_steady(x0)' if project.init_steady else 'init()'}"]
        _text_block(fig, lines, top=0.91, size=9.5)
        emit(pdf, fig)

        # 3. structure and coefficients
        step("structure")
        desc = _wrap(design.describe(imp), 100)
        n = _per_page(7)
        for k in range(0, max(1, len(desc)), n):
            fig = _page("Structure and coefficients" + (" (cont.)" if k else ""))
            _text_block(fig, desc[k:k + n], size=7, mono=True)
            emit(pdf, fig)

        # 4. frequency response
        step("frequency response")
        fig = _page("Frequency response")
        fs = design.fs
        f3 = design.f3db() if hasattr(design, 'f3db') else None
        fc = getattr(design, 'f_c', None) or f3 or fs / 100
        f = np.geomspace(max(fs * 1e-6, fc / 1000), fs / 2, 8192)
        w = 2 * np.pi * f / fs
        axs = fig.subplots(3, 1)
        fig.subplots_adjust(top=0.92, bottom=0.07, hspace=0.38, left=0.12, right=0.95)
        cols = [PALETTE['a'], PALETTE['b']]
        sets = [('float64', 'ideal', '-', 1.8)]
        if imp.data != 'float64':
            sets.append((imp, 'implemented', '--', 1.1))
        lat = getattr(design, 'latency', 0) or 0
        gds = []
        for cimp, lbl, ls, lw in sets:
            for k, (name, hh) in enumerate(responses(design, f, cimp)):
                ph, gd = phase_and_delay(hh, w, lat)
                axs[0].semilogx(f, 20 * np.log10(np.abs(hh) + 1e-12), color=cols[k % 2], ls=ls,
                                lw=lw, label=f"{name} {lbl}")
                axs[1].semilogx(f, np.degrees(ph), color=cols[k % 2], ls=ls, lw=lw)
                axs[2].semilogx(f, gd, color=cols[k % 2], ls=ls, lw=lw)
                gds.append(gd)
        att = getattr(design, 'attenuation_db', None)
        axs[0].set_ylim(-(att + 30) if att else max(-160, axs[0].get_ylim()[0]), 5)
        for ax, yl in zip(axs, ("Magnitude [dB]",
                                "Phase [°]" + (f", {lat}-sample delay removed" if lat else ""),
                                "Group delay [samples]")):
            ax.set_ylabel(yl, fontsize=9)
            ax.grid(True, which='both', alpha=0.3)
            ax.set_xlim(f[0], f[-1])
            if f3:
                ax.axvline(f3, color=PALETTE['muted'], ls=':', lw=0.8)
        axs[2].set_ylim(*robust_ylim(np.concatenate(gds)))
        axs[2].set_xlabel("Frequency [Hz]")
        axs[0].legend(fontsize=8)
        emit(pdf, fig)

        # 5. robustness
        if analysis is not None:
            step("robustness")
            fig = _page("Robustness analysis")
            y = _text_block(fig, [f"Inputs up to {project.level_db:+.1f} dBFS; "
                                  f"analysis time {analysis.runtime_s:.1f} s."], top=0.92, size=9)
            for c in analysis.checks:
                if y < 0.1:
                    emit(pdf, fig)
                    fig = _page("Robustness analysis (cont.)")
                    y = 0.92
                fig.text(0.07, y, f"{c.verdict.upper():4s}", color=VERDICT_COLOR[c.verdict],
                         fontsize=9.5, weight='bold', va='top', family='monospace')
                fig.text(0.15, y, c.title, fontsize=10, weight='bold', va='top')
                y -= 0.022
                body = _wrap([c.summary] + [f"· {d}" for d in c.details], 105)
                y = _text_block(fig, body, top=y, size=8, x=0.15) - 0.012
            emit(pdf, fig)
            plotted = [c for c in analysis.checks if c.key in PLOTS]
            for k in range(0, len(plotted), 2):
                fig = _page("Robustness plots")
                pair = plotted[k:k + 2]
                axs = fig.subplots(2, 1)
                fig.subplots_adjust(top=0.9, bottom=0.08, hspace=0.35, left=0.18, right=0.95)
                for ax, c in zip(axs, pair):
                    if not PLOTS[c.key](ax, c, design, imp):
                        ax.set_axis_off()
                        ax.text(0.5, 0.5, f"{c.title}: no plot", ha='center', transform=ax.transAxes)
                    ax.grid(True, alpha=0.3)
                for ax in axs[len(pair):]:
                    ax.set_axis_off()
                emit(pdf, fig)

        # 6. target cost
        costs = [c for c in costs if c]
        if costs:
            step("target cost")
            fig = _page("Target cost")
            hdr = f"{'target':14s} {'code':>7s} {'helpers':>8s} {'tables':>7s} {'state':>6s} " \
                  f"{'cycles':>8s} {'burst':>7s} {'load':>8s} {'bit-exact':>10s}"
            lines = [hdr, "-" * len(hdr)]
            notes = []
            for c in costs:
                if not c.get('available'):
                    lines.append(f"{c.get('target', '?'):14s} {c.get('reason', '')}")
                    continue
                be = c.get('bit_exact')
                cyc = (f"{c['cycles_avg']:>8.0f} {c['cycles_max']:>7d}" if 'cycles_avg' in c
                       else f"{'—':>8s} {'—':>7s}")
                load = f"{100 * c['load']:>7.2f}%" if 'load' in c else f"{'—':>8s}"
                exact = '—' if be is None else ('yes' if be else 'NO')
                lines.append(f"{c['target']:14s} {c['code_bytes']:>7d} "
                             f"{c.get('helper_bytes', 0):>8d} {c['const_bytes']:>7d} "
                             f"{c['state_bytes']:>6d} {cyc} {load} {exact:>10s}")
                if c.get('helpers'):
                    notes.append(f"{c['target']}: runtime helpers " + ", ".join(c['helpers']))
                notes += [f"{c['target']}: {n}" for n in c.get('notes', [])]
            lines += ["", "bytes; state per channel; cycles per sample (average, and the largest",
                      "single call for the multirate blocker); load at the project clock.",
                      "Cycles: executed instruction stream in an emulator × per-core cycle",
                      "tables (no wait states, no bus contention).  Confirm on hardware with",
                      f"{prefix}_bench.c.", ""]
            lines += _wrap(notes, 95)
            _text_block(fig, lines, top=0.91, size=7.8, mono=True)
            emit(pdf, fig)

        # 7. C listing
        if include_code:
            step("C listing")
            from .ctest import test_vectors
            vecs = test_vectors(design, imp)
            code = package_header(project, analysis, costs[0] if costs else None, design)
            code_lines = _wrap(code.splitlines(), 110)
            intro = [f"{prefix}.h — {len(code.splitlines())} lines.  Self-test {prefix}_test.c: "
                     f"{len(vecs)} vectors ({', '.join(n for n, _ in vecs)}), "
                     f"{sum(len(v) for _, v in vecs)} samples, bit-exact expected outputs.", ""]
            all_lines = intro + code_lines
            n = _per_page(6.4)
            for k in range(0, len(all_lines), n):
                fig = _page("C code" + (" (cont.)" if k else ""))
                _text_block(fig, all_lines[k:k + n], size=6.4, mono=True)
                emit(pdf, fig)

        # 8. appendix: project JSON
        step("appendix")
        js = _wrap(json.dumps(pj, indent=2).splitlines(), 110)
        n = _per_page(7)
        for k in range(0, len(js), n):
            fig = _page("Appendix — design file (.pyhiir.json)")
            _text_block(fig, js[k:k + n], size=7, mono=True)
            emit(pdf, fig)
    return path

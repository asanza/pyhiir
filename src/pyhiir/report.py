"""
report.py — what leaves pyhiir: project files, the C package and the PDF report.

    Project            design spec + implementation choices (+ target, input
                       level, clock); saved as .pyhiir.json
    design_hash(...)   hash of the generated filter code: the same project
                       always gives the same hash
    export_package     xx.h, xx_test.c, xx_bench.c, README.txt, xx.pyhiir.json
    report_pdf         the datasheet as a PDF (Typst); the project JSON is
                       attached to the PDF and carried in its metadata, so
                       load_project() reads it back from the PDF
"""
import base64
import datetime
import hashlib
import json
import os
import re
import textwrap
from dataclasses import dataclass, field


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


def summary_lines(datasheet):
    """Critical defects, then the key figures of a datasheet."""
    out = [f"CRITICAL: {c.title}" for c in datasheet.critical]
    return out + datasheet.key_figures()


def header_extra(project, design, impl, datasheet=None, cost=None):
    """Lines for the header comment: provenance, datasheet summary, cost."""
    h = design_hash(design, impl, project.c_prefix(design))
    lines = [f"pyhiir {VERSION}, design hash {h}",
             f"Specification: {_design_title(design)}, " + ", ".join(_spec_lines(project.spec))]
    if datasheet is not None:
        lines += ["", f"Datasheet for inputs up to {project.level_db:+.1f} dBFS "
                      "(full datasheet: Report PDF):"]
        lines += ["  " + s for s in summary_lines(datasheet)]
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


def package_header(project, datasheet=None, cost=None, design=None):
    design = design or project.design()
    imp = project.resolved(design)
    prefix = project.c_prefix(design)
    code = design.c_code(imp, prefix=prefix,
                         extra=header_extra(project, design, imp, datasheet, cost))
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
  * The datasheet assumes inputs up to {level:+.1f} dBFS{guard}.
  * Saturation: section outputs saturate; accumulators cannot overflow.
  * Bring-up: build {p}_test.c into the firmware once and check that
    {p}_selftest() returns 0 with the compiler and options of the product.
{target}
Datasheet summary
{analysis}
"""


def readme_text(project, datasheet=None, cost=None, design=None):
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
                      for s in summary_lines(datasheet)) if datasheet is not None
           else "  (not computed)")
    title = f"{_design_title(design)} ({p}.h)"
    return _README.format(title=title, version=VERSION, rule="=" * len(title + VERSION + " — generated by pyhiir "),
                          hash=design_hash(design, imp, p), impl=imp.label() + f" ({T})",
                          p=p, use=use, level=project.level_db, guard=guard, target=tgt,
                          analysis=ana)


def export_package(project, folder, datasheet=None, cost=None, test_len=256):
    """Write the C package into folder; returns the list of paths."""
    from .ctest import selftest_c, bench_c
    design = project.design()
    imp = project.resolved(design)
    p = project.c_prefix(design)
    os.makedirs(folder, exist_ok=True)
    files = {
        f"{p}.h": package_header(project, datasheet, cost, design),
        f"{p}_test.c": selftest_c(design, imp, prefix=p, n=test_len),
        f"{p}_bench.c": bench_c(design, imp, prefix=p),
        "README.txt": readme_text(project, datasheet, cost, design),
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
# Datasheet PDF (Typst)
# ═══════════════════════════════════════════════════════════════════════════

TEMPLATE = os.path.join(os.path.dirname(__file__), 'templates', 'datasheet.typ')

SPEC_LABELS = {
    'fs': ("Sample rate", 'Hz'), 'f_c': ("Cutoff f_c", 'Hz'), 'order': ("Order", ''),
    'kind': ("Response", ''), 'attenuation_db': ("Design attenuation", 'dB'),
    'k': ("Shift k", ''), 'M': ("Length M", 'samples'), 'K': ("Cascade K", ''),
    'lp_order': ("Low-pass order", ''), 'stages': ("Decimation stages", ''),
    'rejection_db': ("Design rejection", 'dB'),
}
KIND_TEXT = {'ellip': 'elliptic (symmetric)', 'butter': 'Butterworth'}

# figures placed after each section; 'front' is page 1
FIGURES = {'front': ('magnitude',), 'response': ('passband', 'group_delay'),
           'quant': ('noise', 'spectrum'), 'idle': ('idle',), 'levels': ('levels',),
           'time': ('step',), 'coef': ('wordlength',), 'comparison': ('comparison',)}

KEY_ROWS = ('ripple', 'f3', 'atten', 'gd_ref', 'snr', 'enob', 'sfdr', 'idle', 'max_internal',
            'max_worst', 'settle_1', 'code', 'state', 'cycles', 'load', 'exact_target')

GLOSSARY_NAME = {'flat': "Flat within ±x dB", 'att_at': "Attenuation at …",
                 'gain_ref': "Passband gain", 'gd_ref': "Group delay",
                 'startup': "Start-up deviation", 'noise_all': "Noise, full band"}

METHOD = [
    "Ideal: float64 arithmetic with the exact coefficients. Implemented: the bit-exact model "
    "of the generated C code (rounded coefficients, data format, datapath, rounding, "
    "saturation).",
    "Noise: predicted from the noise transfer functions (every rounding point a white source "
    "of q²/12) and measured as implementation minus an exact filter with the same rounded "
    "coefficients, white input at the largest level that cannot clip, 32768 samples after "
    "settling. Band powers are integrated over the passband and the stopband.",
    "SFDR, THD, SINAD: a coherent −1 dBFS sine in the passband, rectangular window, FFT of "
    "the settled output.",
    "Idle behaviour: zero input from random states (small, medium and 90 % of full scale) "
    "for ten time constants; a periodic residual is an idle oscillation (limit cycle). "
    "Dead band: constant inputs approached from 64 LSB away.",
    "Levels: worst-case (L1) and peak (H∞) gains from the input to every node and output; "
    "the worst-case sequences are run bit-exact at the configured input level.",
    "Target: compiled with the target toolchain at -O2 and run in an emulator (QEMU for "
    "Cortex-M, the GDB simulator for RL78). Cycles come from the executed instructions and "
    "a per-instruction cycle table: no wait states, no cache or bus effects.",
    "Marked in red are only defects no application can accept: instability with the "
    "rounded coefficients, C code that is not bit-exact, internal saturation at the "
    "configured input level, large-scale oscillation (≥ −18 dBFS from full-scale states) "
    "and a CPU load of 100 % or more.",
]

CRITICAL_SCOPE = ("Checked: stability with the rounded coefficients, bit-exact C code, internal "
                  "saturation at the configured input level, large-scale oscillation and the "
                  "real-time load.")


def _minus(t):
    """ASCII hyphen-minus before a digit → typographic minus."""
    return re.sub(r'(?<![\w.])-(?=[\d.])', '−', str(t)) if t else (t or '')


def _hz_plain(f):
    for div, u in ((1e6, 'MHz'), (1e3, 'kHz'), (1.0, 'Hz')):
        if abs(f) >= div or div == 1.0:
            return f"{f / div:.6g} {u}"


def _fmt_spec(key, v):
    lab, unit = SPEC_LABELS.get(key, (key, ''))
    if key == 'kind':
        return lab, KIND_TEXT.get(v, str(v))
    if unit == 'Hz':
        return lab, _hz_plain(float(v))
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return lab, f"{v} {unit}".strip()


def _impl_rows(project, design, impl, ds):
    from .targets import get_target
    rows = [("Data", f"{impl.data} ({impl.ctype})" if impl.fixed else f"{impl.data}")]
    if impl.fixed:
        rows += [("Datapath", f"{impl.datapath}: {DATAPATH_TEXT.get(impl.datapath, '')}"),
                 ("Guard bits", f"{impl.guard}" + (" (auto, for the input level)"
                                                     if Impl.from_dict(project.impl).guard == 'auto'
                                                     else "")),
                 ("Rounding", ROUNDING_TEXT.get(impl.rounding, impl.rounding)),
                 ("Overflow", "saturating section outputs; accumulators cannot overflow")]
    rows.append(("Input level", f"up to {_minus(f'{project.level_db:+.1f}')} dBFS"))
    try:
        t = get_target(project.target)
        rows.append(("Target", f"{t.name} at {project.clock_hz / 1e6:g} MHz"))
    except (ValueError, KeyError):
        rows.append(("Target", "none"))
    rows.append(("Start", "init_steady(x0)" if project.init_steady else "init()"))
    rows.append(("C prefix", project.c_prefix(design)))
    return [list(r) for r in rows]


def _row_dict(r):
    return dict(key=r.key, name=r.name, ideal=_minus(r.ideal), impl=_minus(r.impl), unit=r.unit,
                cond=_minus(r.cond), crit=bool(r.crit))


def _key_rows(ds):
    out = []
    for k in KEY_ROWS:
        for s in ds.sections:
            for r in s.rows:
                if r.key.split(':')[0] == k and r.impl not in ('', '—'):
                    out.append(dict(name=r.name, value=_minus(r.impl), unit=r.unit,
                                    cond=_minus(r.cond), crit=bool(r.crit)))
    return out


def _glossary(ds):
    from .datasheet import HELP
    seen, out = set(), []
    for s in ds.sections:
        for r in s.rows:
            base = r.key.split(':')[0]
            if base in seen or base not in HELP:
                continue
            seen.add(base)
            name = GLOSSARY_NAME.get(base, r.name.split(' — ')[0])
            out.append([name, HELP[base]])
    return out


def _comparison(ds):
    rows = ds.comparison or []
    if not rows:
        return [], []
    has_att = any(r.get('atten') is not None for r in rows)
    cols = [["Implementation", ""], ["Stopband", "dB"] if has_att else ["−3 dB", "Hz"],
            ["SNR", "dB"], ["SFDR", "dBc"], ["Headroom", "dBFS"]]
    has_cost = any(r.get('cycles') for r in rows)
    if has_cost:
        cols += [["Code", "bytes"], ["State", "bytes"], ["Cycles", "/sample"], ["Load", "%"]]
    f = lambda v, nd=1: '—' if v is None else _minus(f"{v:.{nd}f}")
    out = []
    for r in rows:
        if not r.get('stable', True):
            cells = [r['label'], "unstable"] + ["—"] * (len(cols) - 2)
        else:
            from .datasheet import fhz
            cells = [r['label'],
                     f(r.get('atten')) if has_att else (fhz(r['f3']).strip() if r.get('f3') else '—'),
                     '> 150' if (r.get('snr') or 0) > 150 else f(r.get('snr')),
                     '> 150' if (r.get('sfdr') or 0) > 150 else f(r.get('sfdr')),
                     f(r.get('max_internal'))]
            if has_cost:
                cells += [str(r.get('code', '—')), str(r.get('state', '—')),
                          f(r.get('cycles'), 0), f(100 * r['load'], 2) if r.get('load') is not None
                          else '—']
        out.append(dict(cells=cells, current=bool(r.get('current'))))
    return cols, out


def _save_figures(ds, folder):
    """Every applicable figure as SVG; returns {key: dict(file, title, caption)}."""
    import matplotlib
    import matplotlib.style
    from matplotlib.figure import Figure
    from . import dsplots
    out = {}
    # Matplotlib's default (light) style, whatever the caller set: the GUI
    # applies a dark theme globally, which must not reach the document.
    with matplotlib.rc_context():
        matplotlib.style.use('default')
        matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'svg.hashsalt': 'pyhiir',
                                    'svg.fonttype': 'path'})
        for key, title, _, _ in dsplots.PLOTS:
            fig = Figure(figsize=(6.7, dsplots.height(key, ds)))
            if not dsplots.draw(key, fig, ds):
                continue
            fig.tight_layout(pad=0.4)
            name = f"fig-{key}.svg"
            fig.savefig(os.path.join(folder, name), format='svg', metadata={'Date': None},
                        facecolor='white', edgecolor='white', transparent=False)
            out[key] = dict(file=name, title=title, caption=dsplots.CAPTIONS.get(key, ''))
    return out


def report_data(project, ds, design=None, include_code=True, figures=None):
    """The JSON the Typst template reads."""
    none_table = dict(cols=[], rows=[])
    design = design or project.design()
    imp = project.resolved(design)
    prefix = project.c_prefix(design)
    figures = figures or {}
    pick = lambda sec: [figures[k] for k in FIGURES.get(sec, ()) if k in figures]
    spec_rows = [list(_fmt_spec(k, v)) for k, v in project.spec.items() if k != 'type']
    pj = project.to_json()
    cols, comp = _comparison(ds)
    multi = len(design.outputs) > 1
    sp = project.spec
    parts = [f"fs = {_hz_plain(float(sp['fs']))}"]
    if sp.get('f_c'):
        parts.append(f"f_c = {_hz_plain(float(sp['f_c']))}")
    parts.append(("outputs " + " and ".join(o.upper() for o in design.outputs)) if multi
                 else "one output")
    sub = " · ".join(parts) + "  —  " + imp.label()
    return dict(
        version=VERSION, date=datetime.date.today().isoformat(),
        hash=design_hash(design, imp, prefix),
        title=ds.title, subtitle=sub, impl_label=imp.label(),
        marker=_PDF_MARK.decode() + base64.b64encode(pj.encode()).decode(),
        spec_rows=spec_rows, impl_rows=_impl_rows(project, design, imp, ds),
        critical=[dict(title=c.title, text=_minus(c.text)) for c in ds.critical],
        critical_scope=CRITICAL_SCOPE,
        key_rows=_key_rows(ds),
        front_figures=pick('front'),
        sections=[dict(key=s.key, title=s.title, intro=s.intro,
                       rows=[_row_dict(r) for r in s.rows], figures=pick(s.key),
                       table=dict(cols=s.table['cols'],
                                  rows=[[_minus(c) for c in r] for r in s.table['rows']])
                       if s.table else none_table)
                  for s in ds.sections],
        comparison=comp, comparison_cols=cols, comparison_figures=pick('comparison'),
        comparison_intro=("The same filter and rounding with other datapaths and data formats; "
                          "guard bits chosen for the input level. SNR: passband, full-scale "
                          "sine. Headroom: largest input with no internal saturation."),
        notes=[_minus(n) for n in ds.notes],
        reading_intro=("Every value is measured on the implementation, next to the ideal "
                       "filter. Nothing is judged against a requirement: compare the figures "
                       "with what the application needs."),
        glossary=_glossary(ds), method=METHOD,
        code=package_header(project, ds, ds.target, design) if include_code else "",
        code_name=f"{prefix}.h",
        project_file=f"{prefix}.pyhiir.json",
    )


def _typst():
    try:
        import typst
    except ImportError as e:                          # pragma: no cover
        raise RuntimeError("the PDF datasheet needs the 'typst' package: pip install typst") from e
    return typst


def font_dir():
    import matplotlib
    return os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf')


def report_pdf(project, path, datasheet=None, include_code=True, progress=None):
    """Write the datasheet of project as a PDF.  datasheet: a
    pyhiir.datasheet.Datasheet (computed when None).  progress(fraction, text)
    may return True to cancel."""
    import tempfile
    import shutil
    typst = _typst()
    design = project.design()
    if datasheet is None:
        from .datasheet import build
        imp = project.resolved(design)
        prog = (lambda f, t: progress(0.85 * f, t)) if progress else None
        datasheet = build(design, imp, level=project.level, target=project.target or None,
                          clock_hz=project.clock_hz, progress=prog)
    if progress and progress(0.87, "Figures"):
        from .datasheet import Cancelled
        raise Cancelled()
    with tempfile.TemporaryDirectory(prefix='pyhiir_pdf_') as d:
        figs = _save_figures(datasheet, d)
        data = report_data(project, datasheet, design, include_code, figs)
        with open(os.path.join(d, 'data.json'), 'w', encoding='utf-8') as fh:
            json.dump(data, fh, ensure_ascii=False)
        with open(os.path.join(d, data['project_file']), 'w', encoding='utf-8') as fh:
            fh.write(project.to_json() + "\n")
        shutil.copy(TEMPLATE, os.path.join(d, 'datasheet.typ'))
        if progress and progress(0.95, "Typesetting"):
            from .datasheet import Cancelled
            raise Cancelled()
        pdf = typst.compile(os.path.join(d, 'datasheet.typ'), root=d,
                            font_paths=[font_dir()], ignore_system_fonts=True,
                            sys_inputs={'data': 'data.json'})
    with open(path, 'wb') as fh:
        fh.write(pdf)
    return path

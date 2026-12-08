"""
_pair.py — the two-branch allpass structure shared by DCBAllpass and
AllpassLPHP:

    a = A(x),  b = B(x),   out_k = (sA_k·a + sB_k·b) / 2      (sA, sB = ±1)

Simulation (bit-exact, scalar or batched), steady-state initialisation,
C generation and the linear model used by pyhiir.analysis.
"""
import math
import numpy as np

from .fixedpoint import (
    as_impl, _make_secs, _run_chain, _Conv, _branch_resp, _coef_values, _sec_ba,
    _coef_frac, _c_common, _c_sec_call, _c_banner, _c_finish, _c_frames, _flit,
    _sec_radius,
)

_RND_STATS = {             # rounding error of a shift: (mean, variance) in LSB
    'floor': (-0.5, 1 / 12),
    'nearest': (0.0, 1 / 12),
    'zero': (0.0, 1 / 3),
    'ef': (0.0, 1 / 12),   # shaped by (1 − z⁻¹)
}


def _discrete_var(s):
    """Variance [LSB²] of rounding a value with s extra bits, half to even."""
    if s <= 0:
        return 0.0
    return 1 / 12 + 1 / (6 * 4 ** s)


class _PairStructure:
    """Mixin.  The subclass sets self._brA, self._brB (section lists) and
    self._outs = [(name, sA, sB), ...]."""

    # ── frequency domain ─────────────────────────────────────────────────

    def _pair_resp(self, w, spec='float64'):
        a = _branch_resp(self._brA, w, spec)
        b = _branch_resp(self._brB, w, spec)
        return [(sA * a + sB * b) / 2 for _, sA, sB in self._outs]

    def _pair_radius(self, spec='float64'):
        r = [_sec_radius(_coef_values(s, spec)) for s in self._brA + self._brB]
        return max(r) if r else 0.0

    @property
    def sections(self):
        """[(name, section)] of every allpass section."""
        return ([(f"{self._names[0]}[{k}]", s) for k, s in enumerate(self._brA)]
                + [(f"{self._names[1]}[{k}]", s) for k, s in enumerate(self._brB)])

    # ── time domain ──────────────────────────────────────────────────────

    def _pair_run(self, xq, impl, init=None, stats=None, vec=False):
        """Bit-exact outputs (list of arrays) for data words xq.  With vec,
        xq has shape (n, batch) and runs as int64 numpy arrays."""
        impl = as_impl(impl)
        conv = _Conv(impl, vec)
        sat = conv.state_sat if impl.fixed else None
        A = _make_secs(self._brA, impl, vec=vec, name=self._names[0], sat=sat)
        B = _make_secs(self._brB, impl, vec=vec, name=self._names[1], sat=sat)
        if init is not None:
            v0 = conv.steady(init)
            for s in A + B:
                s.reset(v0)
        outs = [[] for _ in self._outs]
        signs = [(sA, sB) for _, sA, sB in self._outs]
        if impl.fixed:
            xs = xq if vec else np.asarray(xq).tolist()
            for x in xs:
                v = conv.to_state(x)
                a, b = _run_chain(A, v), _run_chain(B, v)
                for o, (sA, sB) in zip(outs, signs):
                    o.append(conv.out((a if sA > 0 else -a) + (b if sB > 0 else -b), 1))
            res = [np.asarray(o, np.int64) for o in outs]
        else:
            r = conv.r
            for x in np.asarray(xq).tolist():
                a, b = _run_chain(A, x), _run_chain(B, x)
                for o, (sA, sB) in zip(outs, signs):
                    s = (a - b if sB < 0 else a + b) if sA > 0 else b - a
                    o.append(r(r(s) * 0.5))
            dt = np.float32 if impl.data == 'float32' else float
            res = [np.asarray(o, dt) for o in outs]
        if stats is not None and impl.fixed:
            stats['state_sat'] = stats.get('state_sat', 0) + conv.state_sat.count
            stats['out_clip'] = stats.get('out_clip', 0) + conv.out_sat.count
        return res

    def _pair_settle(self):
        r = self._pair_radius()
        return int(12 / max(1e-12, 1.0 - r)) + 64

    # ── C code ───────────────────────────────────────────────────────────

    def _pair_c(self, impl, prefix, title, body, source, extra=None):
        impl = as_impl(impl)
        T = impl.ctype
        fixed = impl.fixed
        two = len(self._outs) == 2
        if two:
            usage = ["static @p@_state_t s;",
                     "@p@_init(&s);            (or @p@_init_steady(&s, x0))",
                     "@p@_process(&s, x, &lp, &hp);"]
        else:
            usage = None
        L = _c_banner(title, body, impl, usage=usage, source=source, extra=extra)
        L += _c_common(impl, with_ap=True)
        L += ["typedef struct {"]
        fields = []
        for tag, secs in (("a", self._brA), ("b", self._brB)):
            for k, sec in enumerate(secs):
                fields.append((f"{tag}{k}", len(sec)))
                L.append(f"    @p@_ap{len(sec)}_t {tag}{k};")
        if not fields:
            L.append("    uint8_t unused;")
        L += ["} @p@_state_t;", "",
              "static inline void @p@_init(@p@_state_t *s) { memset(s, 0, sizeof *s); }", "",
              "/* State as if the input had been x0 forever: no start-up transient. */",
              f"static inline void @p@_init_steady(@p@_state_t *s, {T} x0)", "{",
              "    @p@_s_t v = @p@_in(x0);" if fixed else "    @p@_s_t v = x0;"]
        if not fields:
            L.append("    (void)v;")
        L.append("    @p@_init(s);")
        for f, order in fields:
            L.append(f"    @p@_ap{order}_steady(&s->{f}, v);")
        L += ["}", ""]
        if two:
            L += [f"static inline void @p@_process(@p@_state_t *s, {T} xin, {T} *lp, {T} *hp)", "{"]
        else:
            L += [f"static inline {T} @p@_process(@p@_state_t *s, {T} xin)", "{"]
        L.append("    @p@_s_t x = @p@_in(xin);" if fixed else "    @p@_s_t x = xin;")
        L.append("    @p@_s_t a = x, b = x;")
        for tag, var, secs in (("a", "a", self._brA), ("b", "b", self._brB)):
            for k, sec in enumerate(secs):
                L.append("    " + _c_sec_call(f"{tag}{k}", sec, var, impl))
        Wd = "int32_t" if (fixed and impl.datapath == 'D16') else "int64_t"
        exprs = []
        for name, sA, sB in self._outs:
            if fixed:
                first = f"({Wd})a" if sA > 0 else f"({Wd})b"
                op = ("-" if sB < 0 else "+") if sA > 0 else "-"
                second = "b" if sA > 0 else "a"
                exprs.append((name, f"@p@_out2({first} {op} {second})"))
            else:
                s = ("a - b" if sB < 0 else "a + b") if sA > 0 else "b - a"
                exprs.append((name, f"({s}) * {_flit(0.5, impl)}"))
        if two:
            for name, e in exprs:
                L.append(f"    *{name} = {e};")
        else:
            L.append(f"    return {exprs[0][1]};")
        L += ["}", ""]
        L += _c_frames(T, 2 if two else 1)
        return _c_finish(L, prefix)

    def quantized_copy(self, impl):
        """Shallow copy whose coefficients are the values ``impl`` implements
        (float64 simulation of it = exact arithmetic, implemented coefficients)."""
        import copy
        c = copy.copy(self)
        c._brA = [_coef_values(s, impl) for s in self._brA]
        c._brB = [_coef_values(s, impl) for s in self._brB]
        return c

    # ── linear model for the analysis ────────────────────────────────────

    def _pair_model(self, impl):
        """Nodes, outputs and quantisation points as sums of filter terms
        (gain, [(b, a), ...]) from the input (state domain, FS input = 1)."""
        impl = as_impl(impl)
        ba = {}
        for tag, secs in (("A", self._brA), ("B", self._brB)):
            ba[tag] = [_sec_ba(_coef_values(s, impl)) for s in secs]
        names = dict(zip("AB", self._names))
        nodes = []
        for tag in "AB":
            for k in range(len(ba[tag])):
                nodes.append((f"{names[tag]}[{k}]", [(1.0, ba[tag][:k + 1])]))
        outputs = []
        for name, sA, sB in self._outs:
            outputs.append((name, [(sA / 2, ba["A"]), (sB / 2, ba["B"])]))
        qpoints = []
        if impl.fixed:
            qs = 2.0 ** -impl.F
            mean, var = _RND_STATS[impl.rounding]
            for tag in "AB":
                for k, (b, a) in enumerate(ba[tag]):
                    shape = [1.0, -1.0] if impl.rounding == 'ef' else [1.0]
                    tail = ba[tag][k + 1:]
                    paths = {}
                    for name, sA, sB in self._outs:
                        s = sA if tag == "A" else sB
                        paths[name] = [(s / 2, [(np.array(shape), a)] + tail)]
                    qpoints.append(dict(name=f"{names[tag]}[{k}]", var=var * qs * qs,
                                        mean=mean * qs, paths=paths))
            qd = 2.0 ** -impl.fb
            s_out = impl.F + 1 - impl.fb
            qpoints.append(dict(name="output rounding", var=_discrete_var(s_out) * qd * qd,
                                mean=0.0, paths={n: [(1.0, [])] for n, _, _ in self._outs}))
            if impl.F < impl.fb:
                qpoints.append(dict(name="input rounding",
                                    var=_discrete_var(impl.fb - impl.F) * qs * qs, mean=0.0,
                                    paths={n: p for n, p in outputs}))
        return dict(nodes=nodes, outputs=outputs, qpoints=qpoints,
                    radius=self._pair_radius(impl), time_varying=False)

    def _pair_coef_resp(self, f, C):
        """Responses with C-bit coefficients (for the word-length sweep)."""
        w = 2 * np.pi * np.asarray(f, dtype=float) / self.fs
        return self._pair_resp(w, int(C))

    def _pair_coef_sections(self):
        return [s for s in self._brA + self._brB]

"""
ctest.py — C harnesses for the generated filters.

    run_host(design, impl, xq)       compile with the host C compiler and run
                                     (bit-exactness checks)
    selftest_c(design, impl, ...)    xx_test.c: input vectors and the expected
                                     bit-exact outputs, for the target
    bench_c(design, impl, ...)       xx_bench.c: cycle count of xx_process()
    test_vectors(design, impl)       the vectors used by selftest_c
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np

from .fixedpoint import as_impl, quantize, _FB

NP_DTYPE = {'float64': np.float64, 'float32': np.float32,
            'Q31': np.int32, 'Q15': np.int16, 'Q7': np.int8}
HOST_FLAGS = ['-std=c99', '-O2', '-Wall', '-Wextra', '-Werror', '-Wconversion',
              '-ffp-contract=off']


def host_main(design, impl, prefix):
    """main.c: reads data words from stdin, writes the outputs interleaved.
    argv[1] (optional): a data word for init_steady."""
    impl = as_impl(impl)
    T = impl.ctype
    n_out, _ = design.c_signature()
    conv = "strtod(argv[1], 0)" if not impl.fixed else "strtol(argv[1], 0, 10)"
    L = ['#include <stdio.h>', '#include <stdlib.h>', f'#include "{prefix}.h"',
         f'static {prefix}_state_t s;',
         'int main(int argc, char **argv) {',
         f'    {T} x, y[2];',
         f'    if (argc > 1) {prefix}_init_steady(&s, ({T}){conv});',
         f'    else {prefix}_init(&s);',
         '    while (fread(&x, sizeof x, 1, stdin) == 1) {']
    if n_out == 1:
        L.append(f'        y[0] = {prefix}_process(&s, x);')
    else:
        L.append(f'        {prefix}_process(&s, x, &y[0], &y[1]);')
    L += [f'        fwrite(y, sizeof x, {n_out}, stdout);', '    }', '    return 0;', '}', '']
    return "\n".join(L)


def run_host(design, impl, xq, init=None, cc='gcc', flags=None, workdir=None, code=None):
    """Compile the generated header with the host compiler and run it on the
    data words xq.  Returns a list of output arrays (data words)."""
    impl = design.resolve(impl)
    prefix = design.default_prefix
    own = workdir is None
    d = tempfile.mkdtemp(prefix='pyhiir_c_') if own else workdir
    try:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'{prefix}.h'), 'w') as fh:
            fh.write(code if code is not None else design.c_code(impl, prefix=prefix))
        with open(os.path.join(d, 'main.c'), 'w') as fh:
            fh.write(host_main(design, impl, prefix))
        exe = os.path.join(d, 'a.out')
        r = subprocess.run([cc] + (flags or HOST_FLAGS) + ['-o', exe, os.path.join(d, 'main.c')],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"C compile failed:\n{r.stderr}")
        dt = NP_DTYPE[impl.data]
        args = [exe] + ([] if init is None else [repr(init.item() if hasattr(init, 'item') else init)])
        out = subprocess.run(args, input=np.asarray(xq).astype(dt).tobytes(),
                             capture_output=True, check=True).stdout
        y = np.frombuffer(out, dtype=dt)
        n_out = design.c_signature()[0]
        return [y[k::n_out] for k in range(n_out)]
    finally:
        if own:
            shutil.rmtree(d, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════
# Self-test vectors for the target
# ═══════════════════════════════════════════════════════════════════════════

def test_vectors(design, impl, n=256, seed=12345):
    """Named input vectors (data words) for the on-target self-test:
    a full-scale step, noise, the worst-case sequence of the analysis (when
    available) and a clipping square wave."""
    impl = design.resolve(impl)
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    vecs = []
    step = np.where(t < n // 4, 0.0, 0.999)
    step[3 * n // 4:] = -1.0
    vecs.append(('step', step))
    vecs.append(('noise', np.clip(0.25 * rng.standard_normal(n), -1, 0.999)))
    try:
        from .analysis import worst_case_input
        wc = worst_case_input(design, impl, n)
        if wc is not None:
            vecs.append(('worst case', wc))
    except Exception:                                    # pragma: no cover
        pass
    sq = np.where((t // 16) % 2 == 0, 0.999, -1.0)
    vecs.append(('square', sq))
    return [(name, quantize(v, impl)) for name, v in vecs]


def _c_array(T, name, vals, impl, per_line=8):
    if impl.fixed:
        items = [str(int(v)) if -32768 <= int(v) <= 32767 else
                 (f"INT32_C({int(v)})" if int(v) != -(1 << 31) else "INT32_MIN")
                 for v in vals]
    else:
        fmt = '.9g' if impl.data == 'float32' else '.17g'
        suf = 'f' if impl.data == 'float32' else ''
        items = []
        for v in vals:
            s = format(float(v), fmt)
            if not any(ch in s for ch in '.en'):
                s += '.0'
            items.append(s + suf)
    lines = [f"static const {T} {name}[{len(vals)}] = {{"]
    for i in range(0, len(items), per_line):
        lines.append("    " + ", ".join(items[i:i + per_line]) + ",")
    lines.append("};")
    return lines


def selftest_c(design, impl, prefix=None, n=256, header=None):
    """xx_test.c: runs every vector from init(), compares with the expected
    outputs bit for bit, returns the number of mismatches."""
    impl = design.resolve(impl)
    prefix = prefix or design.default_prefix
    header = header or f"{prefix}.h"
    T = impl.ctype
    n_out, _ = design.c_signature()
    vecs = test_vectors(design, impl, n)
    L = ["/*", f" * Self-test for {header}: bit-exact expected outputs from pyhiir.",
         f" * {impl.label()}",
         " *", f" *   int {prefix}_selftest(void)   returns the number of mismatching samples",
         " *", " * Vectors: " + ", ".join(nm for nm, _ in vecs)
         + f"  ({n} samples each, from {prefix}_init()).",
         " * Define PYHIIR_SELFTEST_MAIN to build it as a host program.", " */",
         "#include <stdint.h>", f'#include "{header}"', ""]
    names = []
    for k, (nm, xq) in enumerate(vecs):
        outs = design.simulate_raw_outputs(xq, impl)
        L += _c_array(T, f"{prefix}_tv{k}_in", xq, impl)
        for j, o in enumerate(outs):
            L += _c_array(T, f"{prefix}_tv{k}_out{j}", o, impl)
        names.append(k)
        L.append("")
    L += [f"int {prefix}_selftest(void)", "{",
          f"    static {prefix}_state_t s;", f"    {T} y[2];",
          "    uint16_t i;", "    int bad = 0;"]
    for k in names:
        L += [f"    {prefix}_init(&s);", f"    for (i = 0; i < {n}; i++) {{"]
        if n_out == 1:
            L += [f"        y[0] = {prefix}_process(&s, {prefix}_tv{k}_in[i]);",
                  f"        if (y[0] != {prefix}_tv{k}_out0[i]) bad++;"]
        else:
            L += [f"        {prefix}_process(&s, {prefix}_tv{k}_in[i], &y[0], &y[1]);",
                  f"        if (y[0] != {prefix}_tv{k}_out0[i]) bad++;",
                  f"        if (y[1] != {prefix}_tv{k}_out1[i]) bad++;"]
        L.append("    }")
    L += ["    return bad;", "}", "",
          "#ifdef PYHIIR_SELFTEST_MAIN", "#include <stdio.h>",
          "int main(void)", "{",
          f"    int bad = {prefix}_selftest();",
          f'    printf("{prefix}_selftest: %d mismatches\\n", bad);',
          "    return bad != 0;", "}", "#endif", ""]
    return "\n".join(L)


# ═══════════════════════════════════════════════════════════════════════════
# On-target benchmark
# ═══════════════════════════════════════════════════════════════════════════

def bench_c(design, impl, prefix=None, header=None, n=None):
    """xx_bench.c: average cycles per sample of xx_process(), measured with
    DWT->CYCCNT (Cortex-M3/M4/M7/M33), SysTick (Cortex-M0/M0+) or a
    user-supplied timer (RL78 TAU, ...).  Over 2^S samples for the multirate
    blocker, so that the bursts are averaged in."""
    impl = design.resolve(impl)
    prefix = prefix or design.default_prefix
    header = header or f"{prefix}.h"
    T = impl.ctype
    n_out, _ = design.c_signature()
    if n is None:
        n = max(64, 2 ** getattr(design, 'stages', 0))
    x0 = "1000" if impl.fixed else "0.01"
    call = (f"acc ^= (uint32_t){prefix}_process(&s, x);" if n_out == 1 else
            f"{prefix}_process(&s, x, &lp, &hp); acc ^= (uint32_t)lp ^ (uint32_t)hp;")
    L = ["/*", f" * Cycle benchmark for {header}.",
         " *", f" *   uint32_t {prefix}_bench(void)   average cycles per sample "
         f"over {n} samples",
         " *", " * Pick the timer with one define:",
         " *   PYHIIR_BENCH_DWT      Cortex-M3/M4/M7/M33: DWT->CYCCNT",
         " *   PYHIIR_BENCH_SYSTICK  Cortex-M0/M0+: SysTick (24-bit, counts down;",
         " *                         keep one run under 2^24 cycles)",
         " *   otherwise             define PYHIIR_BENCH_NOW() yourself, returning a",
         " *                         cycle count as uint32_t (RL78: a TAU channel",
         " *                         clocked from fCLK).", " */",
         "#include <stdint.h>", f'#include "{header}"', "",
         "#if defined(PYHIIR_BENCH_DWT)",
         "#define DEMCR      (*(volatile uint32_t *)0xE000EDFCu)",
         "#define DWT_CTRL   (*(volatile uint32_t *)0xE0001000u)",
         "#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)",
         "static void bench_start(void) { DEMCR |= 1u << 24; DWT_CYCCNT = 0; DWT_CTRL |= 1u; }",
         "#define PYHIIR_BENCH_NOW() DWT_CYCCNT",
         "#elif defined(PYHIIR_BENCH_SYSTICK)",
         "#define SYST_CSR (*(volatile uint32_t *)0xE000E010u)",
         "#define SYST_RVR (*(volatile uint32_t *)0xE000E014u)",
         "#define SYST_CVR (*(volatile uint32_t *)0xE000E018u)",
         "static void bench_start(void) { SYST_RVR = 0xFFFFFFu; SYST_CVR = 0; SYST_CSR = 5u; }",
         "#define PYHIIR_BENCH_NOW() (0xFFFFFFu - SYST_CVR)",
         "#else",
         "#ifndef PYHIIR_BENCH_NOW",
         "#error define PYHIIR_BENCH_DWT, PYHIIR_BENCH_SYSTICK or PYHIIR_BENCH_NOW()",
         "#endif",
         "static void bench_start(void) { }",
         "#endif", "",
         f"volatile uint32_t {prefix}_bench_sink;", "",
         f"uint32_t {prefix}_bench(void)", "{",
         f"    static {prefix}_state_t s;",
         f"    {T} x = ({T}){x0};" + ("" if n_out == 1 else f"  {T} lp, hp;"),
         "    uint32_t t0, t1, t2, acc = 0;", "    uint16_t i;",
         f"    {prefix}_init(&s);", "    bench_start();",
         "    t0 = PYHIIR_BENCH_NOW();",
         "    t1 = PYHIIR_BENCH_NOW();              /* timer read overhead */",
         f"    for (i = 0; i < {n}; i++) {{",
         f"        {call}",
         "        x = (" + T + ")-x;",
         "    }",
         "    t2 = PYHIIR_BENCH_NOW();",
         f"    {prefix}_bench_sink = acc;",
         f"    return ((t2 - t1) - (t1 - t0)) / {n}u;", "}", ""]
    return "\n".join(L)

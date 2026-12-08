"""
targets.py — what a generated filter costs on a microcontroller.

Targets
-------
    cortex-m0plus   Cortex-M0+ (1-cycle multiplier)      arm-none-eabi-gcc
    cortex-m4       Cortex-M4, fixed point                arm-none-eabi-gcc
    cortex-m33      Cortex-M33, fixed point               arm-none-eabi-gcc
    cortex-m4f      Cortex-M4F, single-precision FPU      arm-none-eabi-gcc
    rl78-g13        RL78/G13 (S2 core, MDU multiplier)    LLVM for Renesas RL78

For each target:

    cost(design, impl, target)    code / constant / state bytes, cycles per
                                  sample (average and worst burst), CPU load
    verify(design, impl, target)  run the self-test vectors on the target's
                                  instruction set (QEMU / RL78 GDB simulator)
                                  and compare with the Python model

Cycle counts are estimates: the generated code runs in an emulator, the
executed instruction stream is recorded (QEMU exec trace, GDB stepping on
the RL78 simulator) and each instruction is charged from a per-core cycle
table (no wait states, no bus contention, no interrupts).  Confirm them on
hardware with the generated xx_bench.c.

Toolchains are found on PATH, in /opt/arm/*/bin, ~/toolchains/*/bin, or
from the environment: PYHIIR_ARM_GCC (path of arm-none-eabi-gcc),
PYHIIR_RL78_CLANG (path of the RL78 clang).
"""
import glob
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .fixedpoint import as_impl, quantize

# ═══════════════════════════════════════════════════════════════════════════
# Target profiles
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Target:
    key: str
    name: str
    family: str                     # 'arm' or 'rl78'
    cflags: tuple
    default_impl: dict
    cycles: str                     # cycle table key
    qemu_machine: str = ''
    memory: tuple = ()              # (flash origin, flash len, ram origin, ram len)
    notes: tuple = field(default_factory=tuple)
    mul16: str = ''                 # definition of XX_MUL16(a, b), if any


TARGETS = {
    'cortex-m0plus': Target(
        'cortex-m0plus', 'Cortex-M0+', 'arm',
        ('-mcpu=cortex-m0plus', '-mthumb', '-mfloat-abi=soft'),
        dict(data='Q15', datapath='D32x16', guard='auto', rounding='ef'), 'm0p',
        'microbit', ('0x00000000', '256K', '0x20000000', '16K'),
        ("1-cycle multiplier (MULS); no 64-bit multiply: D32 calls __aeabi_lmul",
         "QEMU emulates it as a Cortex-M0 (same ARMv6-M instruction set)")),
    'cortex-m4': Target(
        'cortex-m4', 'Cortex-M4', 'arm',
        ('-mcpu=cortex-m4', '-mthumb', '-mfloat-abi=soft'),
        dict(data='Q15', datapath='D32', guard='auto', rounding='ef'), 'm4',
        'mps2-an386', ('0x00000000', '4M', '0x20000000', '4M'),
        ("SMULL / SMLAL: 32x32 -> 64 in 1 cycle",)),
    'cortex-m33': Target(
        'cortex-m33', 'Cortex-M33', 'arm',
        ('-mcpu=cortex-m33', '-mthumb', '-mfloat-abi=soft'),
        dict(data='Q15', datapath='D32', guard='auto', rounding='ef'), 'm33',
        'mps2-an505', ('0x10000000', '2M', '0x10200000', '2M'),
        ("SMULL / SMLAL: 32x32 -> 64",)),
    'cortex-m4f': Target(
        'cortex-m4f', 'Cortex-M4F', 'arm',
        ('-mcpu=cortex-m4', '-mthumb', '-mfpu=fpv4-sp-d16', '-mfloat-abi=hard'),
        dict(data='float32'), 'm4',
        'mps2-an386', ('0x00000000', '4M', '0x20000000', '4M'),
        ("single-precision FPU; double is emulated in software",
         "build with -ffp-contract=off: fused multiply-add changes the rounding")),
    'rl78-g13': Target(
        'rl78-g13', 'RL78/G13', 'rl78',
        ('-mcpu=S2',),
        dict(data='Q15', datapath='D16', guard='auto', rounding='ef'), 'rl78',
        notes=("S2 core: 16x16 and 32x32 multiplies run in the MDU peripheral via "
               "__mulsi3 (interrupts are disabled around it)",
               "D32x16 / D16: XX_MUL16 is the compiler's __mulsi() intrinsic (one MDU "
               "16x16 product); define it before including the header",
               "16-bit int; double is 32-bit unless built with -m64bit-doubles"),
        mul16='__mulsi((int)(a), (int)(b))'),
}

TARGET_KEYS = tuple(TARGETS)


def get_target(key):
    if isinstance(key, Target):
        return key
    try:
        return TARGETS[key]
    except KeyError:
        raise ValueError(f"unknown target {key!r}; one of {TARGET_KEYS}") from None


# ═══════════════════════════════════════════════════════════════════════════
# Toolchains
# ═══════════════════════════════════════════════════════════════════════════

def _which(names, extra_globs=()):
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    for g in extra_globs:
        for p in sorted(glob.glob(os.path.expanduser(g)), reverse=True):
            if os.access(p, os.X_OK):
                return p
    return None


def toolchain(target):
    """dict(cc, objdump, nm, size, emu) for the target, or None if the
    compiler is missing.  emu is None when no emulator is found."""
    t = get_target(target)
    if t.family == 'arm':
        cc = os.environ.get('PYHIIR_ARM_GCC') or _which(
            ['arm-none-eabi-gcc'], ['/opt/arm/*/bin/arm-none-eabi-gcc',
                                    '~/toolchains/*/bin/arm-none-eabi-gcc'])
        if not cc:
            return None
        d = os.path.dirname(cc)
        tool = lambda n: os.path.join(d, f"arm-none-eabi-{n}")
        return dict(cc=cc, objdump=tool('objdump'), nm=tool('nm'), size=tool('size'),
                    emu=_which(['qemu-system-arm']))
    cc = os.environ.get('PYHIIR_RL78_CLANG') or _which(
        [], ['~/toolchains/*rl78*/bin/clang', '/opt/*rl78*/bin/clang'])
    if not cc:
        return None
    d = os.path.dirname(cc)
    gdb = os.path.join(d, 'rl78-elf-gdb')
    return dict(cc=cc, objdump=os.path.join(d, 'llvm-objdump'), nm=os.path.join(d, 'llvm-nm'),
                size=os.path.join(d, 'llvm-size'),
                emu=gdb if os.access(gdb, os.X_OK) else None)


def available_targets():
    """Targets whose compiler is installed."""
    return [k for k in TARGET_KEYS if toolchain(k)]


def target_defines(target, impl, prefix):
    """Lines to put before #include "xx.h" on this target."""
    t = get_target(target)
    if t.mul16 and impl.fixed and impl.datapath != 'D32':
        return [f"#define {prefix.upper()}_MUL16(a, b) {t.mul16}"]
    return []


def _cflags(target, impl):
    t = get_target(target)
    f = list(t.cflags) + ['-O2', '-std=c99', '-ffp-contract=off']
    if t.family == 'arm':
        f += ['-ffunction-sections']
    else:
        f += ['--target=rl78']
        if impl.data == 'float64':
            f += ['-m64bit-doubles']
    return f


# ═══════════════════════════════════════════════════════════════════════════
# Harness
# ═══════════════════════════════════════════════════════════════════════════

_ARM_STARTUP = r"""
#include <stdint.h>
extern int main(void);
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
static int sh_call(int op, void *arg)
{
    register int r0 __asm__("r0") = op;
    register void *r1 __asm__("r1") = arg;
    __asm__ volatile ("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}
void pyhiir_puts(const char *s) { sh_call(0x04, (void *)s); }
static void sh_exit(int code)
{
    uint32_t a[2] = {0x20026u, (uint32_t)code};
    sh_call(0x20, a);
    sh_call(0x18, (void *)0x20026u);
    for (;;) { }
}
void *memset(void *d, int c, unsigned n)
{
    unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
void *memcpy(void *d, const void *s, unsigned n)
{
    unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}
void Reset_Handler(void)
{
    uint32_t *s = &_sidata, *d = &_sdata;
    while (d < &_edata) *d++ = *s++;
    for (d = &_sbss; d < &_ebss; ) *d++ = 0;
#ifdef __ARM_FP
    *(volatile uint32_t *)0xE000ED88u |= 0xFu << 20;
    __asm__ volatile ("dsb\n isb");
#endif
    sh_exit(main());
}
void Fault_Handler(void) { pyhiir_puts("FAULT\n"); sh_exit(99); }
__attribute__((section(".vectors"), used)) const void *pyhiir_vectors[16] = {
    &_estack, Reset_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler,
    Fault_Handler, 0, 0, 0, 0, Fault_Handler, Fault_Handler, 0, Fault_Handler, Fault_Handler };
"""

_ARM_LD = """MEMORY {{ FLASH (rx) : ORIGIN = {0}, LENGTH = {1}  RAM (rwx) : ORIGIN = {2}, LENGTH = {3} }}
SECTIONS {{
  .text : {{ KEEP(*(.vectors)) *(.text*) *(.rodata*) . = ALIGN(4); }} > FLASH
  _sidata = LOADADDR(.data);
  .data : {{ _sdata = .; *(.data*) . = ALIGN(4); _edata = .; }} > RAM AT > FLASH
  .bss (NOLOAD) : {{ _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; }} > RAM
  _estack = ORIGIN(RAM) + LENGTH(RAM);
}}
"""

_RL78_IO = r"""
#include <unistd.h>
void pyhiir_puts(const char *s) { const char *e = s; while (*e) e++; write(1, s, (unsigned)(e - s)); }
"""


def _harness(design, impl, prefix, xq, defines=()):
    """main.c for the target: runs xq through run1() (one sample per call)
    and prints every output word as hex."""
    T = impl.ctype
    n_out, _ = design.c_signature()
    from .ctest import _c_array
    words = 2 if impl.data == 'float64' else 1
    L = ['#include <stdint.h>', '#include <string.h>', *defines, f'#include "{prefix}.h"',
         'void pyhiir_puts(const char *s);', '']
    L += _c_array(T, 'pyhiir_in', xq, impl)
    L += ['', f'static {prefix}_state_t pyhiir_s;', '',
          '__attribute__((noinline)) void pyhiir_run1(' + f'{prefix}_state_t *s, const {T} *x, {T} *y)',
          '{']
    if n_out == 1:
        L.append(f'    y[0] = {prefix}_process(s, *x);')
    else:
        L.append(f'    {prefix}_process(s, *x, &y[0], &y[1]);')
    L += ['}', '',
          'static void pyhiir_hex(uint32_t v)', '{',
          '    char b[10];', '    int i;',
          '    for (i = 7; i >= 0; i--) { b[i] = "0123456789abcdef"[v & 15u]; v >>= 4; }',
          "    b[8] = ' ';", '    b[9] = 0;', '    pyhiir_puts(b);', '}', '',
          f'static void pyhiir_emit({T} v)', '{']
    if impl.fixed:
        L.append('    pyhiir_hex((uint32_t)(int32_t)v);')
    else:
        L += [f'    uint32_t w[{words}];', '    memcpy(w, &v, sizeof v);']
        L += [f'    pyhiir_hex(w[{k}]);' for k in range(words)]
    L += ['}', '',
          'int main(void)', '{',
          f'    {T} y[2];', '    uint16_t i;',
          '    pyhiir_puts("BEGIN\\n");',
          f'    {prefix}_init(&pyhiir_s);',
          f'    for (i = 0; i < {len(xq)}; i++) {{',
          '        pyhiir_run1(&pyhiir_s, &pyhiir_in[i], y);']
    L += [f'        pyhiir_emit(y[{k}]);' for k in range(n_out)]
    L += ['    }', '    pyhiir_puts("\\nEND\\n");', '    return 0;', '}', '']
    return "\n".join(L)


def _wrapper(design, impl, prefix, defines=()):
    """object for the size report: the process function, not inlined, plus a
    probe of sizeof(state)."""
    T = impl.ctype
    n_out, _ = design.c_signature()
    L = ['#include <stdint.h>', *defines, f'#include "{prefix}.h"',
         f'char pyhiir_state_size[sizeof({prefix}_state_t)] = {{1}};']
    if n_out == 1:
        L += [f'{T} pyhiir_process({prefix}_state_t *s, {T} x);',
              f'{T} pyhiir_process({prefix}_state_t *s, {T} x) {{ return {prefix}_process(s, x); }}']
    else:
        L += [f'void pyhiir_process({prefix}_state_t *s, {T} x, {T} *lp, {T} *hp);',
              f'void pyhiir_process({prefix}_state_t *s, {T} x, {T} *lp, {T} *hp) '
              f'{{ {prefix}_process(s, x, lp, hp); }}']
    return "\n".join(L) + "\n"


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} … failed:\n{r.stderr[-3000:]}")
    return r.stdout


@dataclass
class Build:
    target: Target
    impl: object
    workdir: str
    elf: str = ''
    code_bytes: int = 0
    const_bytes: int = 0
    state_bytes: int = 0
    helpers: dict = field(default_factory=dict)       # runtime helper → bytes
    warnings: str = ''


def build(design, impl, target, workdir=None, xq=None, prefix=None):
    """Compile the generated header for the target.  Returns a Build with the
    code size (process function and static helpers), constant tables, state
    size and the runtime library helpers it calls.  With xq, also links the
    emulator harness (Build.elf)."""
    t = get_target(target)
    impl = design.resolve(impl)
    tc = toolchain(t)
    if tc is None:
        raise RuntimeError(f"no compiler for {t.name}")
    prefix = prefix or design.default_prefix
    d = workdir or tempfile.mkdtemp(prefix=f'pyhiir_{t.key}_')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f'{prefix}.h'), 'w') as fh:
        fh.write(design.c_code(impl, prefix=prefix))
    with open(os.path.join(d, 'wrap.c'), 'w') as fh:
        fh.write(_wrapper(design, impl, prefix, target_defines(t, impl, prefix)))
    flags = _cflags(t, impl)
    warn = ['-Wall', '-Wextra', '-Wconversion']
    obj = os.path.join(d, 'wrap.o')
    r = subprocess.run([tc['cc']] + flags + warn + ['-c', '-o', obj, os.path.join(d, 'wrap.c')],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"compile failed for {t.name}:\n{r.stderr[-3000:]}")
    b = Build(t, impl, d, warnings=r.stderr)
    for line in _run([tc['nm'], '--print-size', '--size-sort', obj]).splitlines():
        parts = line.split()
        if len(parts) == 4:
            size, kind, name = int(parts[1], 16), parts[2].lower(), parts[3]
            if name.lstrip('_') == 'pyhiir_state_size':
                b.state_bytes = size
            elif kind == 't':
                b.code_bytes += size
            elif kind == 'r':
                b.const_bytes += size
    undef = [ln.split()[-1] for ln in _run([tc['nm'], '-u', obj]).splitlines() if ln.strip()]
    if xq is not None:
        b.elf = _link(design, impl, t, tc, d, prefix, xq)
        sizes = {}
        for line in _run([tc['nm'], '--print-size', b.elf]).splitlines():
            parts = line.split()
            if len(parts) == 4:
                sizes[parts[3]] = int(parts[1], 16)
        b.helpers = {u: sizes.get(u, 0) for u in undef if u not in ('memset', '_memset')}
    else:
        b.helpers = {u: 0 for u in undef if u not in ('memset', '_memset')}
    return b


def _link(design, impl, t, tc, d, prefix, xq):
    with open(os.path.join(d, 'main.c'), 'w') as fh:
        fh.write(_harness(design, impl, prefix, xq, target_defines(t, impl, prefix)))
    elf = os.path.join(d, 'test.elf')
    flags = _cflags(t, impl)
    if t.family == 'arm':
        with open(os.path.join(d, 'startup.c'), 'w') as fh:
            fh.write(_ARM_STARTUP)
        with open(os.path.join(d, 'link.ld'), 'w') as fh:
            fh.write(_ARM_LD.format(*t.memory))
        _run([tc['cc']] + flags + ['-ffreestanding', '-nostartfiles', '-T',
                                    os.path.join(d, 'link.ld'), '-o', elf,
                                    os.path.join(d, 'startup.c'), os.path.join(d, 'main.c'),
                                    '-lgcc'])
    else:
        with open(os.path.join(d, 'io.c'), 'w') as fh:
            fh.write(_RL78_IO)
        _run([tc['cc']] + flags + ['-fsim', '-o', elf, os.path.join(d, 'main.c'),
                                    os.path.join(d, 'io.c')])
    return elf


# ═══════════════════════════════════════════════════════════════════════════
# Emulation
# ═══════════════════════════════════════════════════════════════════════════

def _emulate(b, tc, trace=False, n_trace=None):
    """Run Build.elf.  Returns (stdout text, list of executed PCs or None)."""
    t = b.target
    if t.family == 'arm':
        shout = os.path.join(b.workdir, 'semihost.txt')
        cmd = [tc['emu'], '-M', t.qemu_machine, '-display', 'none', '-monitor', 'none',
               '-serial', 'none', '-chardev', f'file,id=sh,path={shout}',
               '-semihosting-config', 'enable=on,target=native,chardev=sh', '-kernel', b.elf]
        log = None
        if trace:
            log = os.path.join(b.workdir, 'exec.log')
            cmd += ['-accel', 'tcg,one-insn-per-tb=on', '-d', 'exec,nochain', '-D', log]
        subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        with open(shout) as fh:
            out = fh.read()
        pcs = None
        if trace:
            pcs = []
            rx = re.compile(r'Trace \d+: 0x[0-9a-f]+ \[[0-9a-f]+/([0-9a-f]+)/')
            with open(log) as fh:
                for line in fh:
                    m = rx.match(line)
                    if m:
                        pcs.append(int(m.group(1), 16))
        return out, pcs
    # RL78: GDB simulator
    if not trace:
        cmd = [tc['emu'], '--batch', '-ex', 'target sim', '-ex', 'load', '-ex', 'run', b.elf]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout
        return out, None
    run1, rets = _call_site(b, tc)
    stop = ' && '.join(f'$pc != 0x{r:x}' for r in rets)
    script = os.path.join(b.workdir, 'trace.gdb')
    with open(script, 'w') as fh:
        fh.write("target sim\nload\n"
                 f"break *0x{run1:x}\nrun\nset $k = 0\n"
                 f"while $k < {n_trace}\n"
                 f"  if $pc == 0x{run1:x}\n"
                 f"    while {stop}\n      printf \"PC %x\\n\", $pc\n      stepi\n    end\n"
                 "    printf \"PC %x\\n\", $pc\n    set $k = $k + 1\n  end\n"
                 "  continue\nend\n")
    # (the simulator also stops in the I/O routines: only stops at run1 count)
    out = subprocess.run([tc['emu'], '--batch', '-x', script, b.elf], capture_output=True,
                         text=True, timeout=900).stdout
    # the program's own output can share a line with GDB's
    pcs = [int(m, 16) for m in re.findall(r'PC ([0-9a-f]+)$', out, re.M)]
    return out, pcs


def _parse_words(text, impl, n_out, n):
    i = text.find('\nEND')
    body = text[:i] if i >= 0 else text
    j = body.find('BEGIN\n')
    body = body[j + 6:] if j >= 0 else body
    toks = re.findall(r'\b[0-9a-f]{8}\b', body)
    words = np.array([int(x, 16) for x in toks], dtype=np.uint64)
    if impl.fixed:
        vals = words.astype(np.uint32).view(np.int32).astype(np.int64)
    elif impl.data == 'float32':
        vals = words.astype(np.uint32).view(np.float32)
    else:
        lo = words[0::2].astype(np.uint64)
        hi = words[1::2].astype(np.uint64)
        vals = (lo | (hi << np.uint64(32))).view(np.float64)
    vals = vals[:n * n_out]
    return [vals[k::n_out] for k in range(n_out)]


def verify(design, impl, target, n=256, workdir=None):
    """Run the self-test vectors on the target's instruction set (emulator)
    and compare with the Python model.  Returns dict(ok, mismatches, n)."""
    from .ctest import test_vectors
    t = get_target(target)
    impl = design.resolve(impl)
    tc = toolchain(t)
    if tc is None or tc['emu'] is None:
        raise RuntimeError(f"no compiler or emulator for {t.name}")
    xq = np.concatenate([v for _, v in test_vectors(design, impl, n)])
    b = build(design, impl, t, workdir, xq=xq)
    out, _ = _emulate(b, tc)
    n_out, _ = design.c_signature()
    got = _parse_words(out, impl, n_out, len(xq))
    ref = design.simulate_raw_outputs(xq, impl)
    bad = 0
    for g, r in zip(got, ref):
        if len(g) != len(r):
            bad += abs(len(r) - len(g))
            m = min(len(g), len(r))
            g, r = g[:m], r[:m]
        if impl.fixed:
            bad += int(np.sum(np.asarray(g, np.int64) != np.asarray(r, np.int64)))
        else:
            dt, ut = ((np.float32, np.uint32) if impl.data == 'float32'
                      else (np.float64, np.uint64))
            bad += int(np.sum(np.asarray(g, dt).view(ut) != np.asarray(r, dt).view(ut)))
    if workdir is None:
        shutil.rmtree(b.workdir, ignore_errors=True)
    return dict(ok=bad == 0, mismatches=bad, n=len(xq) * n_out, target=t.name)


# ═══════════════════════════════════════════════════════════════════════════
# Cycle tables
# ═══════════════════════════════════════════════════════════════════════════

def _reglist_n(ops):
    m = re.search(r'\{([^}]*)\}', ops)
    if not m:
        return 1
    n = 0
    for part in m.group(1).split(','):
        part = part.strip()
        if '-' in part:
            a, c = part.split('-')
            n += int(re.sub(r'\D', '', c) or 0) - int(re.sub(r'\D', '', a) or 0) + 1
        elif part:
            n += 1
    return max(1, n)


def _arm_cycles(core, mn, ops, taken, prev_mem):
    """Cycles of one Thumb instruction (approximate, from the ARM TRMs)."""
    mn = mn.lower().split('.')[0]
    base = re.sub(r'(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)$', '', mn) \
        if mn.startswith('b') and len(mn) > 1 and mn not in ('bl', 'blx', 'bx', 'bic', 'bics',
                                                              'bkpt', 'bfi', 'bfc') else mn
    m0 = core == 'm0p'
    P = 1 if m0 else (2 if core == 'm4' else 1)    # pipeline refill
    if base in ('b',) or mn in ('cbz', 'cbnz'):
        return (1 + P) if taken else 1
    if mn == 'bl':
        return 3 if m0 else 1 + P
    if mn in ('bx', 'blx'):
        return 2 if m0 else 1 + P
    if mn in ('push', 'stmia', 'stm', 'stmdb', 'vpush', 'vstmia', 'vstmdb'):
        return 1 + _reglist_n(ops)
    if mn in ('pop', 'ldmia', 'ldm', 'ldmdb', 'vpop', 'vldmia', 'vldmdb'):
        n = 1 + _reglist_n(ops)
        if 'pc' in ops:
            n += 2 if m0 else P
        return n
    if mn.startswith('ldrd') or mn.startswith('strd'):
        return 3
    if mn.startswith('ldr') or mn.startswith('str') or mn in ('vldr', 'vstr'):
        if m0:
            return 2
        return 1 if prev_mem else 2
    if mn in ('muls', 'mul', 'mla', 'mls'):
        return 1
    if mn in ('smull', 'umull', 'smlal', 'umlal'):
        return 1
    if mn in ('sdiv', 'udiv'):
        return 7
    if mn.startswith('v'):
        if mn in ('vdiv',):
            return 14
        if mn in ('vsqrt',):
            return 14
        if mn in ('vmla', 'vmls', 'vfma', 'vfms', 'vnmla', 'vnmls', 'vfnma', 'vfnms'):
            return 3
        if mn == 'vmov' and ops.count(',') >= 2:
            return 2
        return 1
    return 1


_MEM_RX = re.compile(r'^(ldr|str|vldr|vstr|ldm|stm|push|pop)')


def _rl78_cycles(mn, ops, taken):
    """Cycles of one RL78 S2 instruction (approximate, RL78 software manual)."""
    mn = mn.lower()
    if mn in ('call', 'callt'):
        return 3 if mn == 'call' else 5
    if mn in ('ret', 'reti', 'retb'):
        return 6
    if mn == 'br':
        return 3
    if mn in ('bc', 'bnc', 'bz', 'bnz', 'bh', 'bnh', 'bt', 'bf', 'btclr'):
        return 4 if taken else 2
    if mn.startswith('sk'):
        return 1
    if mn in ('push', 'pop'):
        return 1
    if mn == 'halt' or mn == 'stop':
        return 1
    c = 1
    if 'es:' in ops:
        c += 1                        # far access
    return c


def _disasm(b, tc):
    """pc → (mnemonic, operands, size) from objdump."""
    out = _run([tc['objdump'], '-d', b.elf])
    table = {}
    rx = re.compile(r'^\s*([0-9a-f]+):\s*(.*)$')
    for line in out.splitlines():
        m = rx.match(line)
        if not m or '\t' not in m.group(2):
            continue
        parts = m.group(2).split('\t')
        hexes = parts[0].split()
        if not hexes or not all(re.fullmatch(r'[0-9a-f]{2,8}', h) for h in hexes):
            continue
        nbytes = sum(len(h) for h in hexes) // 2
        instr = ' '.join(p.strip() for p in parts[1:]).strip()
        mn, _, ops = instr.partition(' ')
        ops = ops.split(';')[0].split('@')[0].strip()
        table[int(m.group(1), 16)] = (mn, ops, nbytes)
    return table


def _symbols(b, tc):
    syms = {}
    for line in _run([tc['nm'], b.elf]).splitlines():
        parts = line.split()
        if len(parts) == 3:
            syms[parts[2].lstrip('_') if b.target.family == 'rl78' else parts[2]] = int(parts[0], 16)
    return syms


def _call_site(b, tc):
    """(entry of pyhiir_run1, return addresses of its calls; the compiler may
    duplicate the call when it rotates the loop)."""
    syms = _symbols(b, tc)
    run1 = syms['pyhiir_run1'] & ~1
    dis = _disasm(b, tc)
    rets = [pc + size for pc, (mn, ops, size) in sorted(dis.items())
            if mn.lower() in ('bl', 'call') and ('pyhiir_run1' in ops or f"{run1:x}" in ops)]
    if not rets:
        raise RuntimeError("call of pyhiir_run1 not found")
    return run1, rets


def _segments(pcs, run1, rets):
    """Split the executed PCs into one list per call of pyhiir_run1."""
    rets = set(rets)
    segs, cur = [], None
    for pc in pcs:
        if cur is None:
            if pc == run1:
                cur = [pc]
            continue
        if pc in rets:
            segs.append(cur)
            cur = None
            continue
        cur.append(pc)
    return segs


def _segment_cycles(seg, dis, core, family):
    total = 0
    prev_mem = False
    for i, pc in enumerate(seg):
        mn, ops, size = dis.get(pc, ('nop', '', 2))
        nxt = seg[i + 1] if i + 1 < len(seg) else None
        taken = nxt is not None and nxt != pc + size
        if family == 'arm':
            total += _arm_cycles(core, mn, ops, taken, prev_mem)
            prev_mem = bool(_MEM_RX.match(mn.lower()))
        else:
            total += _rl78_cycles(mn, ops, taken)
    return total


def cycles(design, impl, target, n=None, workdir=None):
    """Estimated cycles per call of xx_process() on the target, from the
    executed instruction stream: dict(avg, max, min, instructions)."""
    t = get_target(target)
    impl = design.resolve(impl)
    tc = toolchain(t)
    if tc is None or tc['emu'] is None:
        raise RuntimeError(f"no compiler or emulator for {t.name}")
    N = 1 << getattr(design, 'stages', 0)
    if n is None:
        n = max(16, min(4 * N, 1024))
    rng = np.random.default_rng(5)
    xq = quantize(np.clip(0.3 * rng.standard_normal(n), -1, 0.999), impl)
    b = build(design, impl, t, workdir, xq=xq)
    run1, rets = _call_site(b, tc)
    _, pcs = _emulate(b, tc, trace=True, n_trace=n)
    dis = _disasm(b, tc)
    segs = _segments(pcs, run1, rets)
    cyc = [_segment_cycles(s, dis, t.cycles, t.family) for s in segs]
    ins = [len(s) for s in segs]
    if workdir is None:
        shutil.rmtree(b.workdir, ignore_errors=True)
    if not cyc:
        raise RuntimeError("no calls traced")
    skip = min(len(cyc) - 1, N)            # skip the first burst (start-up)
    c = np.array(cyc[skip:] if len(cyc) > skip + N else cyc)
    return dict(avg=float(np.mean(c)), max=int(np.max(c)), min=int(np.min(c)),
                instructions=float(np.mean(ins)), calls=len(cyc))


# ═══════════════════════════════════════════════════════════════════════════
# Cost summary
# ═══════════════════════════════════════════════════════════════════════════

def cost(design, impl=None, target='cortex-m4', clock_hz=None, with_cycles=True):
    """Code, constant and state bytes, runtime helpers and (estimated)
    cycles per sample on the target; CPU load at clock_hz."""
    t = get_target(target)
    impl = design.resolve(impl if impl is not None else t.default_impl)
    tc = toolchain(t)
    if tc is None:
        return dict(target=t.name, available=False,
                    reason=f"compiler for {t.name} not found")
    res = dict(target=t.name, key=t.key, available=True, impl=impl.to_dict(),
               notes=list(t.notes))
    with tempfile.TemporaryDirectory(prefix='pyhiir_cost_') as d:
        xq = quantize(np.zeros(8), impl)
        b = build(design, impl, t, d, xq=xq)
        res.update(code_bytes=b.code_bytes, const_bytes=b.const_bytes,
                   state_bytes=b.state_bytes, helpers=b.helpers,
                   helper_bytes=sum(b.helpers.values()))
        if b.warnings.strip():
            res['warnings'] = b.warnings.strip()
        if with_cycles and tc['emu']:
            try:
                c = cycles(design, impl, t, workdir=os.path.join(d, 'cyc'))
                res.update(cycles_avg=c['avg'], cycles_max=c['max'],
                           instructions=c['instructions'],
                           method="executed instruction stream × cycle table (estimate)")
                if clock_hz:
                    res['load'] = c['avg'] * design.fs / clock_hz
                    res['load_burst_us'] = c['max'] / clock_hz * 1e6
            except Exception as e:                       # pragma: no cover
                res['cycles_error'] = str(e)
        elif with_cycles:
            res['cycles_error'] = "no emulator found (qemu-system-arm / rl78-elf-gdb)"
    return res

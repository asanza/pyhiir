# Plan — embedded robustness, target support and PDF report

Goal: an embedded developer designs a DC blocker or an LP/HP pair, sees
whether the chosen implementation can overflow, how much noise and DC offset
it adds, whether it can oscillate, and what it costs on their MCU.  They get
C code they can drop in, test vectors they can run on the board, and a PDF
report to archive with the design.

Targets: **Cortex-M0+** (1-cycle multiplier), **Cortex-M4 / M33** (fixed
point), **Cortex-M4F** (float32), **RL78/G13** (S2 core) with **LLVM for
RL78**.  Generated code supports **multiple channels**.  Report: **one PDF
per filter**.

Scope: the two code-generating designers, `dcblock` (4 structures) and
`lphp`.  The half-band / decimator chain could use the same machinery later.

---

## 0. Starting point and known problems

- Fixed point today: data Q7/Q15/Q31, internal Q31 **without guard bits**,
  coefficients Q31 / Q2.30, 64-bit products, floor rounding with optional
  error feedback (EF), saturation at section outputs.
- Measured worst-case node gains: 4–5.3 internal, up to 4 at the HP output.
  A full-scale adversarial input saturates internal nodes.
- `ap2` relies on the accumulator result staying under 4 (|y − x2| < 4).
  An internal gain of 5 breaks that: the sum wraps around **before** the
  output saturates, giving a wrong-sign output.  Guard bits (phase A) fix it.
- The generated C assumes a 32-bit `int` in places (`int i`, `1 << 15`).
  RL78 has a 16-bit `int`.
- Uncommitted: the LP/HP work on branch `dc-blocker`.

---

## Phase A — Implementation model (foundation)

One configuration object replaces the `(fmt, ef)` pair throughout:

```python
@dataclass(frozen=True)
class Impl:
    data:      'float64' | 'float32' | 'Q31' | 'Q15' | 'Q7'   # I/O words
    datapath:  'D32' | 'D32x16' | 'D16' | 'F32' | 'F64'
    guard:     int | 'auto'      # integer bits above the sign in the state word
    rounding:  'floor' | 'nearest' | 'zero' | 'ef'
    saturate:  bool = True       # False = wrap, for demonstrating overflow
```

Datapaths (state word × coefficient word → accumulator):

| datapath | state | coef | product / acc | meant for |
|---|---|---|---|---|
| D32    | 32 | 32 (Q31 / Q2.30) | 64 | M4/M33 (`SMULL`/`SMLAL`) |
| D32x16 | 32 | 16 (Q15 / Q2.14) | 48 via two 16×16 | M0+, RL78 with 32-bit state |
| D16    | 16 | 16               | 32 | RL78 `MACH`, cheapest M0+ |
| F32    | float | float         | —  | M4F |
| F64    | double | double       | —  | reference / host |

Exact arithmetic, the same on every datapath:
- Products are taken **expanded**, without forming x − y1 first:
  `c·x − c·y1` (1st order), `c2·x + c1·x1 + x2·1 − c1·y1 − c2·y2` (2nd
  order).  Every multiplier operand is a state or coefficient word, so M4
  uses `SMULL`/`SMLAL`, and 16×16 → 32 maps to a 16-bit MAC.
- Coefficients: 1st order Q1.(C−1); **2nd order Q3.(C−3)**.  With these
  formats the accumulator (64-bit for D32 / D32x16, 32-bit for D16) can never
  hold an out-of-range final value; partial sums are taken modulo 2ᴺ
  (unsigned casts in C), which is exact.  The only overflow left is the
  section output, which saturates and is counted.  This removes the `ap2` wrap
  bug.
- D32x16 on M0+: the 16×32 product is split as `c·xh·2¹⁶ + c·xl` (two
  `MULS`), exact; no `__aeabi_lmul`.
- The Python model computes the exact integer formula; each C datapath
  computes the same value with native operations.

Rounding modes at each product:
- `floor` — arithmetic shift (cheapest; −½ LSB bias).
- `nearest` — add half, then shift.
- `zero` — magnitude truncation (toward zero).  It often suppresses
  zero-input oscillations, but our DF-I allpass is not a wave digital
  structure, so there is no guarantee: the limit-cycle search decides.
- `ef` — floor, and keep the dropped bits for the next sample (what we have);
  zero DC offset.

Guard bits g: the state is Q(g+1).(W−1−g).  Input conversion shifts g bits
less, output conversion shifts back with rounding and saturation.  `auto`
takes g from the worst-case gain analysis (phase B).

Work:
1. `fixedpoint.py` → a parameterised arithmetic engine: section classes take
   (W, C, g, coef frac, rounding, saturate), count saturations per node, and
   expose **probe hooks**.  Probe hooks record every node value and add an
   injection at any quantisation point; phase B builds on them.
2. A float64 "graph" model of every structure: named nodes (section
   outputs, accumulators, branch sums, outputs) and named quantisation
   points.  Multirate included (time-varying: probes are per phase).
3. C generator per datapath and rounding, from the same description:
   - D32x16 written so M0+ and RL78 compilers emit two 16×16 multiplies
     (split the state into hi/lo halves), not a 64-bit library call;
   - D16 with a 32-bit accumulator, written to map to RL78 `MACH`;
   - 16-bit-`int`-safe throughout: `INT32_C`/`UINT32_C` literals, no `int`
     loop counters over large ranges, explicit casts;
   - C99 that also builds with Renesas CC-RL (no VLAs, no GNU extensions).
4. `init_steady(s, x0)` for every structure: the state as if the input had
   been x0 forever.  It avoids the start-up transient of a sensor with a large
   offset.
   - allpass sections: all states = x0;
   - shift: acc = x0·2ᵏ;
   - moving average: fill the delay line and running sums;
   - multirate: all allpass states, the FIFO and the delay line = x0.
5. Multi-channel API in every header:
   `xx_process_frames(xx_state_t *s, uint16_t nch, const T *in, T *out,
   uint16_t nframes)` for interleaved data, with one state per channel.
   LP/HP takes two output buffers.
6. API: `simulate(x, impl)`, `c_code(impl, prefix)`, `freq_response(f, impl)`.
   Keep `fmt=` / `ef=` as keyword shims for one release.

Acceptance:
- Bit-exact C ↔ Python on the host for every datapath × rounding × data
  format (a sampled matrix).
- With guard bits from `auto`, the worst-case input gives **0
  saturations**.
- With g = 0, the `ap2` wrap case is detected as a saturation, not a wrong
  sign.

## Phase B — Analysis engine (`pyhiir/analysis.py`)

`analyze(design, impl) -> Analysis` (dataclass, JSON-serialisable).  Each
check returns its data, a verdict (ok / warn / fail) and one sentence.

1. **Ranges / overflow**
   - Impulse response from the input to every node, computed on the float64
     graph and run until it has decayed (length from the pole radius).
   - Per node, three gains: worst case (L1 — the guarantee), sine peak
     (H∞ — typical signals), RMS (L2 — noise).
   - Guard bits needed = ⌈log₂(worst-case gain)⌉ − (bits already free).
     Optional user setting "maximum input level" (e.g. −6 dBFS) relaxes it.
   - **Worst-case proof:** build the input x[n] = sign(h[N−n]) for the
     worst node and run it bit-exact with saturation counters.  The verdict
     needs 0 saturations.
   - Output range: step overshoot (float64), and the full-scale step peak
     at both outputs.
2. **Quantisation noise**
   - Model each quantisation point as variance q²/12 with mean −q/2 for
     floor, 0 for nearest, signal-dependent for zero, and a zero at DC for
     EF.
   - The noise transfer function to each output comes from impulse injection
     on the graph.  Predicted output noise PSD, total noise in dBFS, effective
     bits, predicted DC offset.
   - **Measured:** white-noise and multitone inputs (at the safe level from
     B1), error = bit-exact − float64, Welch PSD, plotted over the
     prediction.  The verdict needs agreement within ±1.5 dB, and flags the
     noise floor against the data LSB.
3. **Coefficient quantisation**
   - Stability: quantised section conditions (|c| < 1; c2 < 1 and
     |c1| < 1 + c2) and pole radius margin 1 − max|p|.
   - Response deviation: f_c shift, passband error, stopband attenuation
     loss, DC/Nyquist gain (structurally exact for these structures).
   - **Word-length sweep** 8…32 coefficient bits: attenuation, f_c error
     and margin vs bits, with the minimum that still meets the spec.  This
     answers "is D32x16 / D16 good enough?".
4. **Limit cycles**
   - Zero input: run from many random states (default 2 000) until the output
     is periodic or exactly 0; report the worst amplitude and period.
   - Constant input: sweep DC levels and report dead-band offsets (the
     shift-without-EF case).  The linear noise model does not hold here,
     so this result is measured only.
   - FIR structures (moving average): no limit cycles by construction;
     reported as such.
   - Overflow oscillations: start from large states with saturation on and
     off.
5. **Transients**
   - Settling time to 1 LSB for a step, plus the start-up transient with and
     without `init_steady`.
   - With the guard bits in place nothing inside clips, so recovery after a
     full-scale input is the same as settling; reported once.
6. **Float-specific**
   - float32 noise and offset at low f_c/fs (the 1.5e-3 case).
   - Whether states can decay into denormals (time until |state| < FLT_MIN).
     Informational: check whether the core's FPU handles denormals at full
     speed; otherwise set flush-to-zero or add a tiny DC dither.
   - Noise prediction: analytic for the allpass structures, the shift
     blocker with EF, and the moving average; measured only for the
     multirate blocker (time-varying).

Acceptance:
- Predicted vs measured noise within ±1.5 dB on a test set of designs.
- The L1 sequence reaches the bound (float64, within 1e-9).
- The limit-cycle search finds the known shift/no-EF dead band, and finds
  nothing for `zero` rounding on allpass structures.
- Runtime: under 3 s per design for the default settings, measured on this
  machine.

## Phase C — Targets and cost

Target profiles (`pyhiir/targets.py`): toolchain, flags, default datapath,
cycle tables, helper-call costs.

| target | toolchain here | flags | default datapath | notes |
|---|---|---|---|---|
| M0+  | arm-none-eabi-gcc 14.2 | `-mcpu=cortex-m0plus -O2` | D32x16 | 1-cycle vs 32-cycle multiplier option; no 64-bit multiply |
| M4   | arm-none-eabi-gcc | `-mcpu=cortex-m4 -O2` | D32 | `SMULL`/`SMLAL` 1 cycle |
| M33  | arm-none-eabi-gcc | `-mcpu=cortex-m33 -O2` | D32 | |
| M4F  | arm-none-eabi-gcc | `-mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard` | F32 | warn on F64 (software doubles) |
| RL78/G13 | LLVM rl78 clang 17 | `-mcpu=RL78_S2 -O2` | D16, D32x16 | 16-bit `int` |

RL78/G13 findings:
- LLVM turns even a 16×16 → 32 multiply into a call to the 32×32 library
  routine `__COM_lmul`.  There is no `-mmul=g13` option, and the S2 core has
  no MAC instruction.
- The G13 multiply/divide/MAC unit (MDU) is an SFR **peripheral**.  Plan:
  - generate a `@P@_MUL16(a, b)` / `@P@_MAC16` macro layer: portable C by
    default, plus a G13 MDU version (opt-in `#define`);
  - document that the MDU is shared state: save/restore it or don't use it
    from ISRs and the main loop at the same time.
  The library routine has the same concern; the integration notes cover it.

Work:
1. Compile the generated `process()` for the target; take code size from
   `llvm-size`/`arm-none-eabi-size`, RAM from the state struct, and
   coefficient bytes.
2. **Cycle estimate:** disassemble, walk the straight-line code (loops have
   fixed counts) with per-instruction cycle tables, and add known costs of
   runtime helpers (`__aeabi_lmul`, RL78 `__mulsi3`, …).  Shown as an
   estimate and labelled as such.  Multirate: average and worst-case
   (burst) sample.
3. **Validation where possible:**
   - Run the generated code in `qemu-system-arm` (mps2-an386 = M4,
     mps2-an505 = M33, microbit = M0) and check bit-exactness on the real
     ISA.  QEMU gives no cycles, but its TCG plugins (`libexeclog`) give the
     executed instruction stream, so the per-instruction cycle tables are
     applied to the real executed path rather than a static walk.  A local
     QEMU build with the plugins exists in ~/Repositories/qemu, but it does
     not start (missing `libsndio`).  Fall back to the static walk if the
     plugins can't be loaded into the system QEMU.
   - The RL78 GDB simulator (`rl78-elf-gdb`, `target sim`) is available:
     bit-exactness on RL78, and cycle counts if the simulator reports them.
4. **On-board benchmark:** a generated `xx_bench.c` that times `process()`
   with DWT CYCCNT (M4/M33), SysTick (M0+) or a TAU timer (RL78), so the
   developer can confirm the estimate on hardware.
5. CPU load = cycles/sample × fs / f_clk, from a user-entered clock.

Acceptance: all designs build warning-free (`-Wall -Wextra -Wconversion`)
for all five targets; QEMU runs are bit-exact on M0/M4/M33; cycle estimates
are reproducible and documented with their method.

## Phase D — GUI

- **Implementation group** (DC Blocker and LP/HP tabs):
  - target (sets a default datapath), data format, datapath, guard bits
    (auto / 0…6), rounding mode;
  - input level (dBFS) and MCU clock (MHz);
  - "use init_steady" checkbox.
- **Robustness tab** (right side, next to Step Response):
  - a traffic-light summary, one line per check (stability, headroom,
    worst-case input, noise floor and effective bits, DC offset, limit
    cycles, coefficient word length, settling, cycles / CPU load / flash /
    RAM);
  - each line expands into its plot: node-gain bars with the guard-bit line,
    noise PSD predicted vs measured, coefficient word-length sweep, limit
    cycle trace, start-up with and without init.
- Analysis runs in a worker thread (`QThread`) with progress and cancel.
  "Design" stays fast; "Analyze" runs the full set, which "Export" needs.
- **Save / Load design** (`.pyhiir.json`): spec, implementation choices and
  pyhiir version.  It is the same JSON that goes into the PDF.

## Phase E — Deliverables

1. **C package** per design, written by "Export C…" into a folder:
   - `xx.h` — the filter, with a header comment giving the spec, the
     implementation choices, the analysis summary, the pyhiir version and a
     design hash;
   - `xx_test.c` — `int xx_selftest(void)` with input vectors (step, noise,
     worst-case sequence, full-scale clip) and the expected bit-exact
     outputs; returns the number of mismatches; sized for small flash, with
     the vector length configurable;
   - `xx_bench.c` — the cycle benchmark from C4;
   - `README.txt` — how to integrate, call order, headroom assumptions, ISR
     notes (state is per-channel, `process` is reentrant per state).
2. **PDF report** ("Export report…"), written with matplotlib `PdfPages` (no
   new dependency):
   1. cover: design name, date, pyhiir version, design hash, verdict summary;
   2. specification and implementation table;
   3. structure: equations, sections, float and quantised coefficients;
   4. frequency response (ideal vs quantised), phase, group delay;
   5. robustness: each check with its plot and verdict;
   6. target cost table for the selected target (optionally all five);
   7. full C listing (paginated, monospace) and the self-test summary;
   8. appendix: design JSON (also stored in the PDF metadata so a report can
      be reloaded with "Load design").

Acceptance: the PDF opens in standard viewers, contains every section, and
"Load design" from its JSON reproduces identical C (same hash).

## Phase F — Documentation and release

- README: implementation model, robustness tab, targets, export package, PDF
  report; new screenshots (and refresh the older four).
- CHANGELOG / release notes:
  - API changes: `Impl` replaces `fmt`/`ef` (shims kept for one release);
  - removal of `first_order`, `FirstOrder*` and `add_lp1`/`add_hp1`.
- Tests:
  - host bit-exact matrix;
  - analysis validation;
  - cross-compile per target (skipped when the toolchain is missing);
  - optional QEMU / RL78-sim job;
  - PDF smoke test.
  Keep CI wheels green on Windows/macOS: the toolchain-dependent tests skip.

---

## Order and size

| phase | depends on | rough size |
|---|---|---|
| A implementation model + C generator | — | large (core refactor) |
| B analysis engine | A | large |
| C targets and cost | A | medium |
| E1 C package (test vectors, bench) | A, C | small |
| D GUI | B, C | medium |
| E2 PDF report | B, C, D | medium |
| F docs / release | all | small |

B and C can proceed in parallel once A is in.  Each phase ends with its tests
green and a commit.

## Decisions (2026-12-08)

- RL78: **G13 (S2 core)** with **LLVM for RL78**.
- M0+: **1-cycle multiplier**.
- **Multi-channel** API: yes (interleaved frames, one state per channel).
- Report: **one PDF per filter**.

## Implementation notes (2026-12-08)

All phases are implemented. Deviations from the plan:

- **RL78 MDU.** The plan had a hand-written MDU register macro, opt-in and
  unverified. `XX_MUL16` is instead the compiler's `__mulsi()` intrinsic: one
  signed 16×16 MDU product. It is verified bit-exact in the RL78 GDB
  simulator, and the compiler handles the shared-MDU protection.
  - The exported header defines it only under
    `__RL78__ && __clang__`, unless the user has already defined `XX_MUL16`.
  - On the DC blocker (D16) it takes the cycles from 847 to 709 per sample.
- **Cycle estimates.**
  - The executed instruction stream is recorded: QEMU `-d exec` with one
    instruction per block for ARM, GDB single-stepping on the RL78
    simulator.
  - Each instruction is charged from a per-core cycle table.
  - These are estimates, with no wait states and no bus contention. The
    report and the README say so, and `xx_bench.c` measures on hardware.
- **QEMU machines.**
  - mps2-an386 (M4 / M4F), mps2-an505 (M33), microbit (emulates an M0;
    ARMv6-M like the M0+).
  - The self-test vectors run through semihosting.

## Datasheet (replaces the verdicts)

The OK / WARN / FAIL verdicts were dropped: a threshold without the
application's requirements misleads. `pyhiir.datasheet.build()` states what
the implementation does, next to the ideal filter, in datasheet terms
(tolerance scheme, −3 dB, flatness bands, SNR / ENOB / SFDR / THD / SINAD,
settling, overshoot, headroom), with a definition of every parameter. Only
five defects are marked critical: instability, C code that is not bit-exact,
internal saturation at the configured level, large-scale oscillation, and a
CPU load ≥ 100 %. The PDF is typeset with Typst
(`src/pyhiir/templates/datasheet.typ`), the figures come from
`pyhiir.dsplots`, shared with the GUI.

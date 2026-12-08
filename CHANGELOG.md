# Changelog

## Unreleased

### Added

- **LP / HP designer** (`pyhiir.lphp.AllpassLPHP`, GUI tab "LP / HP"): an
  odd-order Butterworth or symmetric elliptic low-pass / high-pass pair at any
  cutoff, built from two allpass branches. Design by order + f_c, or by band
  edges.
- **DC blockers** (`pyhiir.dcblock`, GUI tab "DC Blocker"), in four
  structures:
  - IIR allpass;
  - shift-only;
  - moving average;
  - multirate.
- **Implementation model** (`pyhiir.fixedpoint.Impl`): a data format, a
  datapath, guard bits (or `'auto'`) and a rounding mode.
  - Data: Q31 / Q15 / Q7 / float32 / float64.
  - Datapath: D32, D32x16 or D16.
  - Rounding: error feedback, floor, nearest or toward zero.

  The coefficient formats are chosen per datapath, so the accumulator cannot
  overflow. The generated C is bit-exact with the Python model. It also:
  - works with a 16-bit `int`;
  - has `init_steady(x0)` and `process_frames()` (interleaved multi-channel);
  - has a `XX_MUL16` hook for a hardware multiplier.
- **Datasheet** (`pyhiir.datasheet.build`): what an implementation achieves,
  next to the ideal filter, in the terms of an ADC / DAC filter datasheet.
  No pass / fail verdicts; each parameter has a definition.
  - Response: passband edge and ripple, −3 dB frequency, flatness bands,
    stopband attenuation, roll-off, group delay.
  - Quantisation: passband / stopband noise, SNR, ENOB, effective stopband
    attenuation, residual DC, SFDR, THD, SINAD.
  - Idle behaviour, input levels, settling and overshoot, coefficients.
  - Target size, cycles and load.
  - A comparison of D16 / D32x16 / D32 / float32 / float64.

  Only defects no application can accept are flagged as critical:
  instability, C code that is not bit-exact, internal saturation at the input
  level, large-scale oscillation, and a CPU load of 100 % or more.
- **Measurement primitives** (`pyhiir.analysis`): node gains and guard bits,
  worst-case inputs, noise prediction and measurement, word-length sweep.
- **Targets** (`pyhiir.targets`): Cortex-M0+, M4, M33, M4F
  (arm-none-eabi-gcc) and RL78/G13 (LLVM for RL78). For each target:
  - code / table / state size;
  - a bit-exact run in QEMU or in the RL78 GDB simulator;
  - cycles per sample estimated from the executed instructions, and the CPU
    load.

  On RL78, `XX_MUL16` uses the `__mulsi()` MDU intrinsic.
- **Exports** (`pyhiir.report`):
  - project files (`.pyhiir.json`) with a design hash;
  - the C package: `xx.h`, `xx_test.c` (self-test), `xx_bench.c`,
    `README.txt`;
  - the datasheet as a PDF, typeset with Typst. The design is attached to
    the PDF, so "Load design" accepts it.
- **GUI**:
  - Implementation group (target, data, datapath, guard bits, rounding,
    input level, clock, `init_steady`);
  - Datasheet, Datasheet plots and Coefficients tabs, with a background
    worker and cancel;
  - Export C… and Report PDF… buttons;
  - a File menu (load / save design, exports).

### Changed

- New dependency: `typst` (the PDF datasheet), a self-contained wheel of
  about 34 MB.

- The `fmt` / `ef` arguments become `impl`. It takes a format string, as
  before, or an `Impl`. `fmt='Q15'` and `ef=` still work for this release,
  with a `DeprecationWarning` for `fmt=`.
- Second-order sections in D32 use Q3.29 coefficients (previously Q2.30),
  which removes an accumulator wrap.

### Removed

- `design.first_order`, `design.first_order_bs`,
  `allpass.FirstOrderLP` / `FirstOrderHP` / `FirstOrderBS` and
  `DecimatorChain.add_lp1` / `add_hp1`:
  - `first_order()` placed the cutoff at fs/2 − f_pass;
  - its n > 1 design was not a low-pass.

  Use `AllpassLPHP(fs, f_c, order=1, kind='butter')` instead.

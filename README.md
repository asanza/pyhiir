# pyhiir
use hiir (https://github.com/unevens/hiir) library in python 

HIIR is a DSP (digital signal processing) library in C++ which allows:
 - Changing the sampling rate of a signal by a factor of 2
 - Obtaining two signals with a pi/2 phase difference (Hilbert Transform)

 Pyhiir offers wrappers for the hiir methods in python, plus a desktop tool
 (`pyalfd`) for designing and inspecting polyphase allpass filters interactively.

 For the LP / HP pairs and the DC blockers, pyhiir also takes you to
 embedded C you can trust:
 - fixed-point code that matches the Python model bit for bit;
 - a datasheet of what the implementation achieves: response, noise, SFDR,
   idle oscillation, input headroom, settling, coefficients;
 - size and cycle estimates for Cortex-M0+, M4, M33, M4F and RL78/G13;
 - a C package with a self-test;
 - the datasheet as a PDF for the design archive.

## Installation

```
pip install pyhiir
```

Pre-built wheels are available for Windows (x64, ARM64), macOS (Intel, Apple
Silicon) and Linux (x86_64, aarch64), for any Python 3.9 or newer.

## Filter Designer GUI

Start the designer with:

```
pyalfd
```

If the command is not found (pip's `Scripts`/`bin` folder is not on your
`PATH`), use `python -m pyhiir.ui.app` instead (on Windows: `py -m pyhiir.ui.app`).

The window has a design panel on the left and the results on the right:
magnitude, phase and group-delay plots (with zoom, pan and save-to-image from
the toolbar), and a **Coefficients** panel with the designed allpass
coefficients, each section's transfer function, and the combined `b`/`a`
polynomials, ready to copy into your own code.

### Half-Band

Design a two-path polyphase half-band filter, the building block of a ÷2
decimator or ×2 interpolator:

- **LowPass / HighPass**: set the sample rate and the pass-band edge `f_pass`
  (the stop-band edge defaults to the symmetric `fs/2 − f_pass`, or can be set
  explicitly).
- **Hilbert (90° splitter)**: set `f_low`; the two outputs stay 90° apart over
  `[f_low, fs/2 − f_low]`.
- Choose a **fixed order** (number of allpass sections) or let it be computed
  from a target **stop-band attenuation**.
- Optionally overlay the responses of the two allpass branches (X / Y).

![Half-band low-pass design](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_halfband.png)

![Hilbert phase splitter, phase view](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_hilbert.png)

### Decimator Chain

Build a multi-stage decimator by stacking ÷2 low-pass stages, each with its
own `f_pass` and order at that stage's sample rate. A **Quarter-Band Null**
stage (a structural null at exactly fs/4, without decimation) can be inserted
for clean ÷4 decimation. The plot shows every stage and the overall cascade
referred to the input sample rate, with the output Nyquist frequency marked;
the Coefficients panel lists every stage.

![Three-stage decimator, 48 kHz to 6 kHz](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_chain.png)

### Crossover

Design a Butterworth low-pass / high-pass crossover of odd order N (slopes of
6·N dB/octave) at any frequency `f_c`. It is built from two allpass branches
`A0(z)` and `A1(z)` (first- and second-order sections):

- `H_LP = (A0 + A1) / 2`, `H_HP = (A0 − A1) / 2`
- both outputs are exactly −3 dB at `f_c`, `|H_LP|² + |H_HP|² = 1` at every
  frequency, and `H_LP + H_HP = A0` is allpass, so the bands sum back flat.

Plot the LP and HP outputs, the allpass branches, and the power sum. The same
design is available from Python:

```python
from pyhiir.design import crossover
from pyhiir.allpass import CrossoverPair

b0, b1 = crossover(fs=48000, f_c=2000, n=3)   # allpass sections of A0, A1
pair = CrossoverPair(b0, b1, f_c=2000)
low, high = pair.apply(x)                      # split a signal x into two bands
```

![Butterworth crossover at 2 kHz, N=3](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_crossover.png)

### AP Explorer

Experiment with allpass structures: build two branches `Ax(z)` and `Ay(z)`
from first-order `(b + z⁻¹)/(1 + b·z⁻¹)` and second-order
`(c + z⁻²)/(1 + c·z⁻²)` sections with coefficients of your choice, then
combine them as a sum or difference (optionally with a `z⁻ᵏ` delay on `Ay`),
a cascade, or `Ax` alone, and inspect the magnitude, phase and group delay.

![Allpass explorer, group delay view](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_explorer.png)

### LP / HP

A low-pass and a high-pass at **any cutoff**, from the same two allpass
branches:

    H_LP = (A0 + A1) / 2      H_HP = (A0 − A1) / 2      |H_LP|² + |H_HP|² = 1

Odd-order **Butterworth** and **elliptic** filters split exactly into two
real allpass branches. You get both outputs for about N multiplies (a biquad
cascade needs about 2.5·N), and |H| ≤ 1 holds whatever the coefficients are
rounded to.

Because the pair is power complementary, the LP passband ripple fixes the HP
stopband attenuation. The elliptic design is therefore *symmetric*: you give
one attenuation and both outputs reach it, and the passband ripple follows
from it. At f_c = fs/4 it is exactly the half-band filter.

Design by **order + f_c** (−3 dB of both outputs), or by **band edges**
(f_pass, f_stop, attenuation), which picks the lowest odd order. The
implementation choices, the step-response check, the **Robustness** tab and
the exports work as described under
[Implementation, robustness and export](#implementation-robustness-and-export).
The generated `lphp_process(&s, x, &lp, &hp)` returns both outputs.

![Elliptic LP/HP pair, N=5, 1 kHz at 48 kHz, 70 dB](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_lphp.png)

![Butterworth N=5 at 20 Hz in Q31: step responses and fixed-point error](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_lphp_step.png)

### DC Blocker

Design a DC-removal filter for sensor, biomedical or grid-measurement
signals, check how it behaves in fixed point, and export it as C code.
Four structures:

- **IIR allpass (Butterworth HP, odd N)** — `H = (A_p − A_n)/2`, the
  difference of two allpass branches. N = 1 is the classic blocker
  `(1+r)/2 · (1 − z⁻¹)/(1 − r·z⁻¹)`, with the −3 dB point exactly at f_c and
  unity gain at fs/2. Higher N gives 6·N dB/octave.
- **Shift-only** — `y = x − m`, `m += y·2⁻ᵏ`. No multiplier; the cutoff is
  set by the shift k.
- **Moving average (linear phase)** — `y[n] = x[n−D] − MA_M^K(x)[n]`. Exactly
  linear phase, and exactly unity gain at multiples of fs/M: with
  M = fs/f_grid the grid frequency and all its harmonics pass unchanged.
- **Multirate** — the DC is estimated at fs/2ˢ (half-band decimators, a
  Butterworth low-pass, half-band interpolators) and subtracted from the
  input delayed by D samples. This makes very low cutoffs cheap and well
  conditioned. Because the input is delayed, the output moves before the
  delayed step arrives.

With fixed-point data, **error feedback** keeps the bits that each product
drops and adds them back on the next sample. The rounding error then cannot
build up into a DC offset or a dead band. The second screenshot shows what
happens without it. The fixed-point moving average is exact (integer sums), so
it removes a constant input completely without error feedback.

The **Step Response** tab compares the chosen implementation with an ideal
float64 run. It reports the residual DC offset and the error RMS (in LSB).
The Coefficients panel shows the quantised coefficients and the generated C
header. The header has no dependencies (`dcb_init` / `dcb_process`), and its
output matches the Python simulation bit for bit.

![Allpass DC blocker, N=3, Q31: the quantised coefficients keep the zero at DC](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_dcblocker.png)

![Shift-only blocker in Q15 without error feedback: stuck in a 255 LSB dead band](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_dcblocker_step.png)

### Implementation, robustness and export

The LP / HP and DC Blocker tabs share an **Implementation** group:

| setting | choices |
|---|---|
| Target | Cortex-M0+, Cortex-M4, Cortex-M33, Cortex-M4F, RL78/G13, or generic C. It sets a sensible default for the settings below. |
| Data | `Q15`, `Q31`, `Q7` (`int16_t` / `int32_t` / `int8_t` samples), `float32`, `float64` |
| Datapath | **D32**: 32-bit state × 32-bit coefficients, 64-bit accumulator (Cortex-M3 and up)<br>**D32x16**: 32-bit state × 16-bit coefficients as three 16×16 products (Cortex-M0+)<br>**D16**: 16-bit state × 16-bit coefficients, 32-bit accumulator (RL78, small MCUs) |
| Guard bits | bits above full scale inside the filter: *auto* takes what the input level needs |
| Rounding | error feedback, floor, round to nearest, toward zero |
| Input level, CPU clock | the largest input (for auto guard bits and the saturation test) and the clock for the CPU load |
| init_steady | start settled on the first input (no start-up transient) |

The coefficient formats are chosen per datapath so that the accumulator can
never overflow. Only section outputs saturate.

**Datasheet** measures the implementation in the background and shows it
next to the ideal filter (float64, exact coefficients), in the terms of an
ADC / DAC filter datasheet. Nothing is judged against a requirement: the
numbers are there to compare with what the application needs, and every
parameter has a one-line definition (hover it in the table, or read the
"How to read" page of the PDF).

| section | figures |
|---|---|
| Frequency response | passband edge and ripple, −3 dB frequency, flat to ±1 / ±0.1 / ±0.01 dB, stopband edge and attenuation (or the attenuation at fixed points for DC blockers), roll-off, group delay and its variation |
| Quantisation | passband and stopband noise (dBFS), SNR for a full-scale sine, ENOB, effective stopband attenuation, residual DC, SFDR, THD, SINAD |
| Idle and constant signals | limit-cycle amplitude and period, what is left after full-scale states, dead band |
| Input levels | the largest input with no internal saturation, and with no output clipping (sine, any sequence); saturations and clips at the configured level |
| Time domain | settling to 1 %, 0.1 % and 1 LSB, overshoot, start-up with `init()` and `init_steady()` |
| Coefficients | word length and Q formats, pole radius, the bits a near-ideal response needs, every coefficient value |
| Target | code / state bytes, cycles per sample, CPU load, bit-exact on the host and on the target |
| Implementations compared | the same filter on D16 / D32x16 / D32 / float32 / float64: SNR, SFDR, headroom, bytes, cycles |

Only defects that no application can accept are marked in red:

- the filter is unstable with the rounded coefficients;
- the C code is not bit-exact with the model (host or target);
- internal saturation at the configured input level;
- a large-scale oscillation (≥ −18 dBFS) after full-scale states;
- a CPU load of 100 % or more.

The result is spread over three tabs: **Datasheet** (the tables, the
critical items and application notes), **Datasheet plots** (magnitude with
the tolerance scheme, passband detail, group delay, step response, noise
spectrum, output spectrum, idle oscillation, headroom per node, the
comparison) and **Coefficients** (formats, every stored coefficient word and
the word-length sweep).

For the target figures pyhiir:

- compiles the generated code with the target's compiler;
- reports code, table and state bytes and the runtime helpers;
- runs the self-test vectors on the target's instruction set (QEMU for
  Cortex-M, the GDB simulator for RL78) to check that the code is bit-exact;
- estimates cycles per sample and CPU load from the executed instruction
  stream. Confirm the cycles on hardware with the generated benchmark.

The target checks need `arm-none-eabi-gcc` and `qemu-system-arm`, or LLVM for
Renesas RL78. They are found on `PATH`, in `/opt/arm/*/bin` or
`~/toolchains/*/bin`, or through `PYHIIR_ARM_GCC` / `PYHIIR_RL78_CLANG`.
Without them the rest of the datasheet is still computed.

![Datasheet tab: an elliptic LP/HP pair in Q15 with the D32 datapath](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_datasheet.png)

**Export C…** writes a package into a folder:

| file | contents |
|---|---|
| `xx.h` | the filter, as header-only C99 that works with a 16- or 32-bit `int`. Its header comment holds the spec, the implementation, the datasheet's key figures, the target cost and a design hash. |
| `xx_test.c` | `int xx_selftest(void)`: step, noise, worst-case and clipping vectors with the bit-exact expected outputs. It returns the number of mismatches. Build it once into the firmware. |
| `xx_bench.c` | cycles per sample on the target (DWT, SysTick or your own timer) |
| `README.txt` | integration notes: call order, headroom, one state per channel |
| `xx.pyhiir.json` | the design, for **File → Load design** |

The header has a few entry points:

- `xx_init()`;
- `xx_init_steady(&s, x0)`;
- `xx_process()`;
- `xx_process_frames()` for interleaved multi-channel data.

**Report PDF…** writes the datasheet of one filter as a PDF, typeset with
[Typst](https://typst.app):

- title, specification, implementation, the critical box and the key figures;
- every section as a table (ideal, implemented, unit, conditions), each
  followed by its figures;
- the implementations compared;
- application notes, the definition of every parameter and how it was
  measured;
- the generated header.

The design JSON is attached to the PDF, so **File → Load design** opens a
report and reproduces the same C code (same design hash).
**File → Save design** writes the `.pyhiir.json` on its own.

![PDF datasheet: first page, tables and figures](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_report.png)

## Library Usage Examples

### LP / HP pair

```python
from pyhiir.lphp import AllpassLPHP
from pyhiir.fixedpoint import Impl

f = AllpassLPHP(fs=48000, f_c=1000, order=5, kind='ellip', attenuation_db=70)
g = AllpassLPHP.from_spec(fs=48000, f_pass=900, f_stop=1100,
                          attenuation_db=70, kind='ellip')   # lowest odd order
imp = f.resolve(Impl('Q15', 'D32', guard='auto', rounding='ef'))
lp, hp = f.simulate(x, imp)                                  # bit-exact model of the C code
with open('lphp.h', 'w') as fh:
    fh.write(f.c_code(imp))
```

### DC Blocker

```python
import numpy as np
from pyhiir.dcblock import DCBAllpass, DCBMovingAverage

fs = 1000
d = DCBAllpass(fs, f_c=0.5, order=3)        # Butterworth HP via two allpass branches
print(d.f3db())                             # ≈ 0.5

x = 0.3 + 0.2 * np.sin(2 * np.pi * 10 * np.arange(4000) / fs)
y = d.simulate(x, 'Q15')                    # bit-exact model of the C code

with open('dcb.h', 'w') as fh:
    fh.write(d.c_code('Q15'))

# Grid measurement at fs = 3200 Hz: M = fs / 50 passes 50 Hz and its harmonics
g = DCBMovingAverage(3200, M=64, K=2)
print(abs(g.freq_response([50, 100, 150])))  # [1. 1. 1.]
```

A format string such as `'Q15'` means the D32 datapath with error feedback, as
before. `Impl(...)` chooses everything explicitly.

### Datasheet, targets and reports

```python
from pyhiir.dcblock import DCBAllpass
from pyhiir.fixedpoint import Impl
from pyhiir.datasheet import build
from pyhiir.report import Project, export_package, report_pdf

d = DCBAllpass(1000, f_c=0.5, order=3)
p = Project.from_design(d, Impl('Q15', 'D32', 'auto', 'ef'),
                        target='cortex-m0plus', level_db=-6, clock_hz=48e6)
imp = p.resolved()                          # guard bits for inputs up to -6 dBFS

ds = build(d, imp, level=p.level, target=p.target, clock_hz=p.clock_hz)
for c in ds.critical:                       # only the unacceptable defects
    print("CRITICAL", c.title)
for sec in ds.sections:
    for r in sec.rows:
        print(f"{r.name:45s} {r.ideal:>10s} {r.impl:>10s} {r.unit:8s} {r.cond}")
print("\n".join(ds.key_figures()))         # the summary in the C header

export_package(p, 'out/', ds, ds.target)    # dcb.h, dcb_test.c, dcb_bench.c, README.txt
report_pdf(p, 'dcb_datasheet.pdf', ds)      # the datasheet as a PDF
```

`build(..., target=None)` skips the target figures; the size and cycle
figures need the toolchain (see above). `pyhiir.targets.cost()` and
`pyhiir.targets.verify()` give them directly.

### Hilbert Transformer
```python
from pyhiir.hiir import hiir
from pyhiir.allpass import Hilbert
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

if __name__=='__main__':
    h = hiir()

    # compute filter coeficients for 40db attenuation 
    # and transition band of 10% of the sampling frequency
    c = h.compute_coefs(40, .1)

    # create a hilbert transformer with allpass chains
    h = Hilbert(c)

    fi, fq = h.get_transfer_function()
    wi, hi = signal.freqz(fi.b, fi.a, fs=2)
    wq, hq = signal.freqz(fq.b, fq.a, fs=2)

    # Plot the frequency response
    plt.plot(wi, (np.angle(hi)), color='r')
    plt.plot(wq, (np.angle(hq)), color='g')
    
    # plt.plot(wi, (np.angle(hi) - np.angle(hq)), color='y')

    plt.ylabel('Phase [rad]', color='r')
    plt.xlabel('Frequency')
    plt.tick_params('y', colors='r')
    plt.show()
    
    plt.plot(wi, np.abs(hi), color='r')
    plt.plot(wq, np.abs(hq), color='g')
    plt.xlabel('Frequency')
    plt.ylabel('Magnitude [db]')
    plt.ylim(0.95, 1.05)
    plt.show()
```
![Filter Response](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/hilphas.png)
![Filter Response](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/hilamp.png)


### Decimator Filter:

```python
from pyhiir.hiir import hiir
from pyhiir.allpass import LowPass
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

if __name__=='__main__':
    h = hiir()

    # compute filter coeficients for 120db attenuation 
    # and transition band of 1% of the sampling frequency
    c = h.compute_coefs(120, .01)

    # create an half-band low pass filter with allpass chains
    f = LowPass(c)

    # Now get the filter transfer function for plotting
    ff = f.get_transfer_function()
    w, h = signal.freqz(ff.b, ff.a)
    plt.grid(True)
    plt.xlabel("Normalized frequency")
    plt.ylabel("Amplitude [dB]")
    plt.plot(w / np.pi, 20 * np.log10(abs(h)), 'b')
    plt.show()
```
![Filter Response](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/filter1.png)


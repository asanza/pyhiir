# pyhiir
use hiir (https://github.com/unevens/hiir) library in python 

HIIR is a DSP (digital signal processing) library in C++ which allows:
 - Changing the sampling rate of a signal by a factor of 2
 - Obtaining two signals with a pi/2 phase difference (Hilbert Transform)

 Pyhiir offers wrappers for the hiir methods in python, plus a desktop tool
 (`pyalfd`) for designing and inspecting polyphase allpass filters interactively.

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
(f_pass, f_stop, attenuation), which picks the lowest odd order. The number
formats, error feedback, step-response check and **Save C…** work as in the
DC Blocker tab below. The generated `lphp_process(&s, x, &lp, &hp)` returns
both outputs.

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

**Implementation** selects the number format: `Q15`, `Q31`, `Q7`
(`int16_t`/`int32_t`/`int8_t` data), `float32` or `float64`. The IIR
structures compute internally in Q31 with 64-bit products. Their coefficients
are Q31 for first-order sections and Q2.30 for second-order sections.
**Error feedback** keeps the bits that each fixed-point product drops and adds
them back on the next sample. The rounding error then cannot build up into a
DC offset or a dead band. The fixed-point moving average is exact (integer
sums), so it removes a constant input completely without error feedback.

The **Step Response** tab compares the chosen implementation with an ideal
float64 run. It reports the residual DC offset and the error RMS (in LSB).
The Coefficients panel shows the quantised coefficients and the generated C
header, and **Save C…** writes it to a file. The header has no dependencies
(`dcb_init` / `dcb_process`), and its output matches the Python simulation
bit for bit.

![Allpass DC blocker, N=3, Q31: the quantised coefficients keep the zero at DC](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_dcblocker.png)

![Shift-only blocker in Q15 without error feedback: stuck in a 255 LSB dead band](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_dcblocker_step.png)

## Library Usage Examples

### LP / HP pair

```python
from pyhiir.lphp import AllpassLPHP

f = AllpassLPHP(fs=48000, f_c=1000, order=5, kind='ellip', attenuation_db=70)
g = AllpassLPHP.from_spec(fs=48000, f_pass=900, f_stop=1100,
                          attenuation_db=70, kind='ellip')   # lowest odd order
lp, hp = f.simulate(x, fmt='Q31', ef=True)                   # bit-exact model of the C code
with open('lphp.h', 'w') as fh:
    fh.write(f.c_code(fmt='Q31'))
```

### DC Blocker

```python
import numpy as np
from pyhiir.dcblock import DCBAllpass, DCBMovingAverage

fs = 1000
d = DCBAllpass(fs, f_c=0.5, order=3)        # Butterworth HP via two allpass branches
print(d.f3db())                             # ≈ 0.5

x = 0.3 + 0.2 * np.sin(2 * np.pi * 10 * np.arange(4000) / fs)
y = d.simulate(x, fmt='Q15', ef=True)       # bit-exact model of the C code

with open('dcb.h', 'w') as fh:
    fh.write(d.c_code(fmt='Q15', ef=True))

# Grid measurement at fs = 3200 Hz: M = fs / 50 passes 50 Hz and its harmonics
g = DCBMovingAverage(3200, M=64, K=2)
print(abs(g.freq_response([50, 100, 150])))  # [1. 1. 1.]
```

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


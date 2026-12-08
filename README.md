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

Design a power-complementary low-pass / high-pass pair at an arbitrary
crossover frequency `f_c`, built from a chain of N first-order allpass
sections `A(z)`:

- `H_LP = (1 + A) / 2`, `H_HP = (1 − A) / 2`
- both outputs are exactly −3 dB at `f_c`, and `|H_LP|² + |H_HP|² = 1` at every
  frequency.

Plot the LP and HP outputs, the allpass branch, and the power sum.

![Crossover at 2 kHz](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_crossover.png)

### AP Explorer

Experiment with allpass structures: build two branches `Ax(z)` and `Ay(z)`
from first-order `(b + z⁻¹)/(1 + b·z⁻¹)` and second-order
`(c + z⁻²)/(1 + c·z⁻²)` sections with coefficients of your choice, then
combine them as a sum or difference (optionally with a `z⁻ᵏ` delay on `Ay`),
a cascade, or `Ax` alone, and inspect the magnitude, phase and group delay.

![Allpass explorer, group delay view](https://raw.githubusercontent.com/asanza/pyhiir/main/doc/ui_explorer.png)

## Library Usage Examples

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


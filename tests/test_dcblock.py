#!/usr/bin/env python3
"""Tests for pyhiir.dcblock: responses, fixed-point behaviour, and generated
C code that must match the Python model bit for bit."""

import os
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.signal import butter, sosfreqz

from pyhiir.dcblock import (DCBAllpass, DCBShift, DCBMovingAverage, DCBMultirate,
                            FORMATS, quantize, step_test)

_NP_DTYPE = {'float64': np.float64, 'float32': np.float32,
             'Q31': np.int32, 'Q15': np.int16, 'Q7': np.int8}


def _designs():
    return [
        DCBAllpass(1000, 0.5, order=1),
        DCBAllpass(1000, 0.5, order=3),
        DCBShift(1000, k=6),
        DCBMovingAverage(1000, 20, K=2),
        DCBMovingAverage(1000, 21, K=3),
        DCBMovingAverage(1024, 16, K=2),      # M^K power of two: shift path
        DCBMultirate(1000, 2.0, lp_order=3),
    ]


def _test_signal(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 0.3 + 0.25 * np.sin(2 * np.pi * 0.05 * t) + 0.05 * rng.standard_normal(n)
    x[n // 2:] -= 0.5                                  # a step
    return np.clip(x, -0.95, 0.95)


class TestResponses(unittest.TestCase):

    def test_allpass_matches_butterworth(self):
        f = np.geomspace(0.01, 499, 400)
        for n in (1, 3, 5, 7):
            d = DCBAllpass(1000, 0.5, order=n)
            _, h = sosfreqz(butter(n, 0.5, 'high', fs=1000, output='sos'),
                            worN=f, fs=1000)
            np.testing.assert_allclose(d.freq_response(f), h, atol=1e-9)
            self.assertAlmostEqual(d.f3db(), 0.5, places=6)
            self.assertAlmostEqual(abs(d.freq_response([500])[0]), 1.0, places=12)

    def test_allpass_needs_odd_order(self):
        with self.assertRaises(ValueError):
            DCBAllpass(1000, 1, order=2)

    def test_shift_cutoff(self):
        d = DCBShift(1000, k=8)
        self.assertAlmostEqual(d.f3db(), d.f_c, places=8)
        self.assertEqual(DCBShift(1000, f_c=d.f_c).k, 8)

    def test_ma_linear_phase_and_grid_harmonics(self):
        d = DCBMovingAverage(3200, 64, K=2)            # fs/M = 50 Hz
        f = np.array([50, 100, 150, 1000])
        h = d.freq_response(f)
        np.testing.assert_allclose(np.abs(h), 1.0, atol=1e-12)
        f = np.linspace(1, 1500, 300)
        resid = d.freq_response(f) * np.exp(2j * np.pi * f / 3200 * d.latency)
        np.testing.assert_allclose(resid.imag, 0, atol=1e-12)
        self.assertTrue(np.all(resid.real >= -1e-12))
        with self.assertRaises(ValueError):
            DCBMovingAverage(3200, 64, K=1)            # D not integer

    def test_multirate_cutoff_and_dc(self):
        d = DCBMultirate(1000, 0.5, lp_order=3)
        self.assertGreaterEqual(d.stages, 1)
        self.assertAlmostEqual(d.f3db() / 0.5, 1.0, places=3)
        self.assertLess(abs(d.freq_response([1e-6])[0]), 1e-6)
        self.assertGreaterEqual(d.alias_rejection_db(), 79.9)


class TestFixedPoint(unittest.TestCase):

    def test_constant_removed_exactly(self):
        # structures whose fixed-point form removes a constant exactly
        for d in (DCBShift(1000, k=5), DCBMovingAverage(1000, 20, K=2)):
            for fmt in ('Q7', 'Q15', 'Q31'):
                y = d.simulate_raw(quantize(np.full(4000, 0.4), fmt), fmt, ef=True)
                self.assertTrue(np.all(y[-500:] == 0), (type(d).__name__, fmt))

    def test_error_feedback_reduces_offset(self):
        for d in (DCBAllpass(1000, 0.5, order=1), DCBShift(1000, k=8)):
            off = abs(step_test(d, 'Q31', ef=False)['dc_err'])
            on = abs(step_test(d, 'Q31', ef=True)['dc_err'])
            self.assertLess(on * 10, off, type(d).__name__)

    def test_shift_dead_band_without_ef(self):
        d = DCBShift(1000, k=8)
        r = step_test(d, 'Q15', ef=False)
        self.assertGreater(abs(r['dc']), 10)            # stuck in the dead band
        self.assertEqual(step_test(d, 'Q15', ef=True)['dc'], 0)


@unittest.skipIf(shutil.which('gcc') is None, "gcc not available")
class TestGeneratedC(unittest.TestCase):
    """Compile the generated header and compare with simulate_raw()."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='dcb_test_')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run_c(self, code, fmt, xq, tag):
        d = os.path.join(self.tmp, tag)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'dcb.h'), 'w') as fh:
            fh.write(code)
        T = {'float64': 'double', 'float32': 'float', 'Q31': 'int32_t',
             'Q15': 'int16_t', 'Q7': 'int8_t'}[fmt]
        with open(os.path.join(d, 'main.c'), 'w') as fh:
            fh.write(
                '#include <stdio.h>\n#include "dcb.h"\n'
                'static dcb_state_t s;\n'
                'int main(void) {\n'
                f'    {T} x, y;\n'
                '    dcb_init(&s);\n'
                '    while (fread(&x, sizeof x, 1, stdin) == 1) {\n'
                '        y = dcb_process(&s, x);\n'
                '        fwrite(&y, sizeof y, 1, stdout);\n'
                '    }\n'
                '    return 0;\n'
                '}\n')
        exe = os.path.join(d, 'a.out')
        cc = subprocess.run(
            ['gcc', '-std=c99', '-O2', '-Wall', '-Wextra', '-Werror',
             '-ffp-contract=off', '-o', exe, os.path.join(d, 'main.c')],
            capture_output=True, text=True)
        self.assertEqual(cc.returncode, 0, cc.stderr)
        dt = _NP_DTYPE[fmt]
        out = subprocess.run([exe], input=np.asarray(xq).astype(dt).tobytes(),
                             capture_output=True, check=True).stdout
        return np.frombuffer(out, dtype=dt)

    def test_bit_exact(self):
        x = _test_signal()
        for i, d in enumerate(_designs()):
            for fmt in FORMATS:
                efs = (False, True) if d.uses_ef(fmt) else (True,)
                for ef in efs:
                    with self.subTest(design=type(d).__name__, i=i, fmt=fmt, ef=ef):
                        xq = quantize(x, fmt)
                        py = d.simulate_raw(xq, fmt, ef)
                        c = self._run_c(d.c_code(fmt, ef), fmt, xq,
                                        f'{i}_{fmt}_{int(ef)}')
                        np.testing.assert_array_equal(
                            c, py.astype(_NP_DTYPE[fmt]))


if __name__ == '__main__':
    unittest.main()

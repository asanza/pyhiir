#!/usr/bin/env python3
"""Tests for pyhiir.lphp: allpass-form Butterworth / elliptic LP-HP pairs."""

import os
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.signal import butter, sosfreqz

from pyhiir.design import halfband
from pyhiir.fixedpoint import FORMATS, quantize
from pyhiir.lphp import AllpassLPHP

_NP_DTYPE = {'float64': np.float64, 'float32': np.float32,
             'Q31': np.int32, 'Q15': np.int16, 'Q7': np.int8}


class TestDesign(unittest.TestCase):

    def test_butterworth_matches_scipy(self):
        f = np.linspace(0.01, 499.9, 2000)
        for fc in (2.0, 137.0, 250.0, 430.0):
            for n in (1, 3, 5, 7):
                d = AllpassLPHP(1000, fc, n, 'butter')
                lp, hp = d.freq_response(f)
                _, h_lp = sosfreqz(butter(n, fc, fs=1000, output='sos'), worN=f, fs=1000)
                _, h_hp = sosfreqz(butter(n, fc, 'high', fs=1000, output='sos'), worN=f, fs=1000)
                np.testing.assert_allclose(lp, h_lp, atol=1e-10)
                np.testing.assert_allclose(hp, h_hp, atol=1e-10)

    def test_pair_properties(self):
        f = np.linspace(0, 500, 3001)
        for kind in ('butter', 'ellip'):
            for fc in (3.0, 137.0, 400.0):
                for n in (1, 3, 5, 9):
                    with self.subTest(kind=kind, fc=fc, n=n):
                        d = AllpassLPHP(1000, fc, n, kind, attenuation_db=70)
                        lp, hp = d.freq_response(f)
                        np.testing.assert_allclose(abs(lp) ** 2 + abs(hp) ** 2, 1, atol=1e-11)
                        lpc, hpc = d.freq_response([fc])
                        self.assertAlmostEqual(abs(lpc[0]) ** 2, 0.5, places=9)
                        self.assertAlmostEqual(lp[0].real, 1.0, places=9)     # DC
                        self.assertAlmostEqual(hp[-1].real, 1.0, places=9)    # fs/2
                        s_lp, s_hp = d.stopband_db()
                        self.assertLessEqual(s_lp, -70 + 1e-6)
                        self.assertLessEqual(s_hp, -70 + 1e-6)

    def test_quarter_rate_ellip_is_hiir_halfband(self):
        d = AllpassLPHP(1000, 250, 7, 'ellip', attenuation_db=70)
        c2 = sorted(s[1] for s in d.branch0 + d.branch1 if len(s) == 2)
        ref = np.sort(halfband(1000, d.f_pass, order=3, f_stop=d.f_stop))
        np.testing.assert_allclose(c2, ref, atol=1e-8)

    def test_from_spec_meets_edges(self):
        for kind in ('butter', 'ellip'):
            d = AllpassLPHP.from_spec(48000, 900, 1300, 60, kind)
            self.assertEqual(d.order % 2, 1)
            self.assertGreaterEqual(d.f_pass, 900 * (1 - 1e-9))
            self.assertLessEqual(d.f_stop, 1300 * (1 + 1e-9))
            smaller = AllpassLPHP(48000, d.f_c, d.order - 2, kind, 60) if d.order > 1 else None
            if smaller is not None:   # minimal odd order
                self.assertTrue(smaller.f_pass < 900 or smaller.f_stop > 1300)

    def test_even_order_rejected(self):
        with self.assertRaises(ValueError):
            AllpassLPHP(1000, 100, 4)


class TestFixedPoint(unittest.TestCase):

    def test_error_feedback_helps_at_low_cutoff(self):
        d = AllpassLPHP(1000, 2.0, 5, 'ellip', 60)
        off = d.step_test('Q31', ef=False)
        on = d.step_test('Q31', ef=True)
        self.assertTrue(on['settled'])
        self.assertLess(abs(on['hp_dc_err']) * 10, abs(off['hp_dc_err']))


@unittest.skipIf(shutil.which('gcc') is None, "gcc not available")
class TestGeneratedC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='lphp_test_')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run_c(self, code, fmt, xq, tag):
        d = os.path.join(self.tmp, tag)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'lphp.h'), 'w') as fh:
            fh.write(code)
        T = {'float64': 'double', 'float32': 'float', 'Q31': 'int32_t',
             'Q15': 'int16_t', 'Q7': 'int8_t'}[fmt]
        with open(os.path.join(d, 'main.c'), 'w') as fh:
            fh.write(
                '#include <stdio.h>\n#include "lphp.h"\n'
                'static lphp_state_t s;\n'
                'int main(void) {\n'
                f'    {T} x, lp, hp;\n'
                '    lphp_init(&s);\n'
                '    while (fread(&x, sizeof x, 1, stdin) == 1) {\n'
                '        lphp_process(&s, x, &lp, &hp);\n'
                '        fwrite(&lp, sizeof lp, 1, stdout);\n'
                '        fwrite(&hp, sizeof hp, 1, stdout);\n'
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
        y = np.frombuffer(out, dtype=dt)
        return y[0::2], y[1::2]

    def test_bit_exact(self):
        rng = np.random.default_rng(3)
        n = 3000
        t = np.arange(n)
        x = 0.2 + 0.3 * np.sin(2 * np.pi * 0.07 * t) + 0.1 * rng.standard_normal(n)
        x = np.clip(x, -0.95, 0.95)
        designs = [AllpassLPHP(1000, 40, 1, 'butter'),
                   AllpassLPHP(1000, 40, 5, 'butter'),
                   AllpassLPHP(1000, 120, 7, 'ellip', 70),
                   AllpassLPHP(1000, 3, 3, 'ellip', 60)]
        for i, d in enumerate(designs):
            for fmt in FORMATS:
                for ef in ((False, True) if fmt.startswith('Q') else (True,)):
                    with self.subTest(i=i, fmt=fmt, ef=ef):
                        xq = quantize(x, fmt)
                        lp, hp = d.simulate_raw(xq, fmt, ef)
                        c_lp, c_hp = self._run_c(d.c_code(fmt, ef), fmt, xq,
                                                 f'{i}_{fmt}_{int(ef)}')
                        np.testing.assert_array_equal(c_lp, lp.astype(_NP_DTYPE[fmt]))
                        np.testing.assert_array_equal(c_hp, hp.astype(_NP_DTYPE[fmt]))


if __name__ == '__main__':
    unittest.main()

#!/usr/bin/env python3
"""Tests for pyhiir.lphp: allpass-form Butterworth / elliptic LP-HP pairs."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.signal import butter, sosfreqz

from pyhiir.design import halfband
from pyhiir.fixedpoint import quantize
from pyhiir.lphp import AllpassLPHP
from pyhiir.ctest import run_host, NP_DTYPE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _impls import impl_matrix  # noqa: E402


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
            for imp in impl_matrix():
                with self.subTest(i=i, impl=imp.label()):
                    xq = quantize(x, imp)
                    lp, hp = d.simulate_raw(xq, imp)
                    c_lp, c_hp = run_host(d, imp, xq)
                    np.testing.assert_array_equal(c_lp, lp.astype(NP_DTYPE[imp.data]))
                    np.testing.assert_array_equal(c_hp, hp.astype(NP_DTYPE[imp.data]))
                    x0 = quantize([-0.4], imp)[0]
                    lp, hp = d.simulate_raw(xq[:500], imp, init=x0)
                    c_lp, c_hp = run_host(d, imp, xq[:500], init=x0)
                    np.testing.assert_array_equal(c_lp, lp.astype(NP_DTYPE[imp.data]))
                    np.testing.assert_array_equal(c_hp, hp.astype(NP_DTYPE[imp.data]))


if __name__ == '__main__':
    unittest.main()

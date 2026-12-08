#!/usr/bin/env python3
"""Tests for pyhiir.datasheet: figures against the design, the critical
items, and the figures for every design type."""

import json
import math
import shutil
import unittest
from unittest import mock

from pyhiir.datasheet import build, sine_test
from pyhiir.dcblock import DCBAllpass, DCBShift, DCBMovingAverage, DCBMultirate
from pyhiir.fixedpoint import Impl
from pyhiir.lphp import AllpassLPHP


def _row(ds, key):
    r = ds.row(key)
    assert r is not None, key
    return r


class TestFigures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ell = AllpassLPHP(48000, 1000, 5, 'ellip', 70)
        cls.ds = build(cls.ell, Impl('Q15', 'D32', 'auto', 'ef'))

    def test_response_matches_spec(self):
        ds = self.ds
        for out in ('lp', 'hp'):
            att = _row(ds, f'atten:{out}')
            self.assertAlmostEqual(att.iv, 70.0, delta=0.5)
            self.assertLess(abs(att.v - att.iv), 1.0)
            f3 = _row(ds, f'f3:{out}')
            self.assertAlmostEqual(f3.iv, 1000.0, delta=2.0)
            self.assertLess(_row(ds, f'ripple:{out}').v, 1e-3)
        self.assertEqual(ds.critical, [])

    def test_noise_figures_consistent(self):
        ds = self.ds
        for out in ('lp', 'hp'):
            n, snr, enob = (_row(ds, f'{k}:{out}') for k in ('noise_pb', 'snr', 'enob'))
            self.assertAlmostEqual(snr.v, -n.v, places=6)
            self.assertAlmostEqual(enob.v, (snr.v - 1.76) / 6.02, places=6)
            # error feedback with D32: only the output rounding is left
            self.assertLess(abs(n.v - n.iv), 0.5)
            self.assertLess(abs(_row(ds, f'dc:{out}').v), 0.1)

    def test_levels(self):
        ds = self.ds
        self.assertGreaterEqual(_row(ds, 'max_internal').v, 0.0)       # auto guard bits
        self.assertEqual(_row(ds, 'sat_level').v, 0)
        self.assertAlmostEqual(_row(ds, 'max_sine').v, 0.0, places=3)  # power complementary

    def test_serialisable(self):
        json.dumps(self.ds.to_dict(with_plots=True))
        self.assertTrue(self.ds.key_figures())

    @unittest.skipIf(shutil.which('gcc') is None, "gcc not available")
    def test_host_bit_exact_row(self):
        self.assertEqual(_row(self.ds, 'exact_host').impl, 'yes')

    def test_sine_test_float64_is_clean(self):
        st = sine_test(self.ell, 'float64', 0, 300.0)
        self.assertGreater(st['sfdr'], 140)


class TestCritical(unittest.TestCase):

    def test_unstable(self):
        ds = build(DCBAllpass(1000, 0.5, 3), Impl('Q15', 'D16', 'auto', 'floor'))
        self.assertEqual([c.key for c in ds.critical], ['unstable'])
        self.assertTrue(_row(ds, 'pole_r').crit)
        self.assertEqual(ds.section('quant').rows, [])                # nothing measured
        stable = [c['label'] for c in ds.comparison if c['stable']]
        self.assertTrue(any('D32' in s for s in stable))
        self.assertIn('Stable alternatives', ds.notes[0])

    def test_internal_saturation(self):
        ds = build(DCBAllpass(1000, 0.5, 3), Impl('Q31', 'D32', 0, 'floor'), with_compare=False,
                   check_c=False)
        self.assertIn('saturation', [c.key for c in ds.critical])
        self.assertGreater(_row(ds, 'sat_level').v, 0)
        self.assertTrue(_row(ds, 'sat_level').crit)

    def test_level_removes_saturation(self):
        d = DCBAllpass(1000, 0.5, 3)
        imp = Impl('Q31', 'D32', 0, 'floor')
        lim = _row(build(d, imp, with_compare=False, check_c=False), 'max_internal').v
        ds = build(d, imp, level=10 ** ((lim - 0.5) / 20), with_compare=False, check_c=False)
        self.assertNotIn('saturation', [c.key for c in ds.critical])

    def test_real_time(self):
        fake = dict(target='Fake', available=True, code_bytes=100, const_bytes=0, state_bytes=8,
                    helper_bytes=0, helpers={}, cycles_avg=2000.0, cycles_max=2000,
                    load=2.0, notes=[])
        with mock.patch('pyhiir.targets.cost', return_value=dict(fake)), \
                mock.patch('pyhiir.targets.toolchain', return_value=None):
            ds = build(DCBShift(1000, k=6), Impl('Q15', 'D32', 'auto', 'ef'),
                       target='cortex-m4', clock_hz=1e6, with_compare=False, check_c=False)
        self.assertEqual([c.key for c in ds.critical], ['realtime'])
        self.assertTrue(_row(ds, 'load').crit)


class TestIdle(unittest.TestCase):

    def _idle(self, d, imp):
        ds = build(d, imp, with_compare=False, check_c=False)
        idle = max(r.v for s in ds.sections for r in s.rows if r.key.startswith('idle'))
        return idle, _row(ds, 'deadband').v

    def test_shift_blocker(self):
        idle, dead = self._idle(DCBShift(1000, k=8), Impl('Q15', 'D32', 0, 'floor'))
        self.assertTrue(idle > 0 or dead >= 1.5)
        idle, dead = self._idle(DCBShift(1000, k=8), Impl('Q15', 'D32', 0, 'ef'))
        self.assertEqual(idle, 0)
        self.assertLess(dead, 1.5)

    def test_quiet_designs(self):
        for d, imp in ((AllpassLPHP(48000, 20, 5, 'butter', 70), Impl('Q15', 'D32', 'auto', 'zero')),
                       (DCBMovingAverage(1000, 20, 2), Impl('Q15'))):
            with self.subTest(design=type(d).__name__):
                idle, _ = self._idle(d, imp)
                self.assertEqual(idle, 0)


class TestAllDesigns(unittest.TestCase):

    def test_every_design_and_format(self):
        designs = [AllpassLPHP(48000, 1000, 5, 'ellip', 70), AllpassLPHP(1000, 50, 3, 'butter'),
                   DCBAllpass(1000, 5, 3), DCBShift(1000, k=6), DCBMovingAverage(1000, 9, 2),
                   DCBMultirate(1000, 2.0, 3)]
        for d in designs:
            for imp in (Impl('Q15', 'D16', 'auto', 'nearest'), Impl('Q31', 'D32', 'auto', 'ef'),
                        Impl('float32')):
                with self.subTest(design=type(d).__name__, impl=imp.label()):
                    ds = build(d, imp, with_compare=False, check_c=False)
                    f3 = [r for s in ds.sections for r in s.rows if r.key.startswith('f3')]
                    self.assertTrue(f3 and all(r.v and math.isfinite(r.v) for r in f3))
                    for s in ds.sections:
                        for r in s.rows:
                            self.assertNotIn('nan', r.impl + r.ideal)
                            self.assertTrue(r.help, r.key)


if __name__ == '__main__':
    unittest.main()

#!/usr/bin/env python3
"""Tests for pyhiir.analysis: node gains, guard bits, worst-case input,
noise prediction vs measurement, limit cycles."""

import shutil
import unittest

import numpy as np

from pyhiir.analysis import (analyze, node_gains, auto_guard, worst_case_input,
                             predict_noise, measure_noise, terms_impulse, impulse_length)
from pyhiir.dcblock import DCBAllpass, DCBShift, DCBMovingAverage, DCBMultirate
from pyhiir.fixedpoint import Impl, quantize, dequantize
from pyhiir.lphp import AllpassLPHP
from pyhiir.ctest import run_host


class TestGains(unittest.TestCase):

    def test_worst_case_sequence_reaches_l1(self):
        """x = sign(h reversed) drives the node to exactly its L1 norm."""
        d = AllpassLPHP(48000, 1000, 5, 'ellip', 70)
        model = d.analysis_model('float64')
        n = impulse_length(model['radius'])
        for name, terms in model['nodes'] + model['outputs']:
            h = terms_impulse(terms, n)
            x = np.sign(h[::-1])
            x[x == 0] = 1
            peak = float(np.dot(h, x[::-1]))
            self.assertAlmostEqual(peak, float(np.sum(np.abs(h))), delta=1e-9)

    def test_float_model_matches_simulation(self):
        """The linear model's output impulse response equals the float64 run."""
        for d in (DCBAllpass(1000, 5, 3), AllpassLPHP(1000, 40, 5, 'butter'),
                  DCBShift(1000, k=4), DCBMovingAverage(1000, 9, 2)):
            model = d.analysis_model('float64')
            x = np.zeros(400)
            x[0] = 1.0
            sims = d.simulate_outputs(x, 'float64')
            for (name, terms), y in zip(model['outputs'], sims):
                np.testing.assert_allclose(terms_impulse(terms, 400), y, atol=1e-12,
                                           err_msg=f"{type(d).__name__} {name}")

    def test_multirate_gain_matches_brute_force(self):
        d = DCBMultirate(1000, 2.0, 3)
        N = 1 << d.stages
        L = 4000
        R = np.array([d.simulate_raw(np.eye(1, L + N, j)[0], 'float64') for j in range(N)])
        brute = max(sum(np.abs(R[j, p::N]).sum() for j in range(N)) for p in range(N))
        _, outs, _ = d.tv_gains('float64')
        self.assertAlmostEqual(outs[0][1], brute, places=5)

    def test_auto_guard_prevents_saturation(self):
        for d in (AllpassLPHP(48000, 1000, 5, 'ellip', 70), DCBAllpass(1000, 0.5, 3)):
            for dp in ('D32', 'D32x16', 'D16'):
                imp = auto_guard(d, Impl('Q15', dp, 'auto', 'ef'))
                self.assertGreater(imp.guard, 0)
                x = worst_case_input(d, imp, which='node')
                st = {}
                d.simulate_raw_outputs(quantize(x, imp), imp, stats=st)
                self.assertEqual(st['state_sat'], 0, (type(d).__name__, dp))

    @unittest.skipIf(shutil.which('gcc') is None, "gcc not available")
    def test_no_guard_saturates_without_wrapping(self):
        """Without guard bits the worst-case input saturates internal nodes.
        The C accumulators must not wrap: C still equals the Python model,
        whose integers are unbounded."""
        for d in (AllpassLPHP(48000, 1000, 5, 'ellip', 70), DCBAllpass(1000, 5, 3)):
            for dp in ('D32', 'D32x16', 'D16'):
                for rnd in ('ef', 'zero'):
                    imp = Impl('Q15', dp, 0, rnd)
                    x = quantize(worst_case_input(d, imp, which='node'), imp)
                    x = np.concatenate([x, np.minimum(-x, 32767), x])
                    st = {}
                    py = d.simulate_raw_outputs(x, imp, stats=st)
                    self.assertGreater(st['state_sat'], 0)
                    for a, b in zip(run_host(d, imp, x), py):
                        np.testing.assert_array_equal(a, b.astype(a.dtype))


class TestNoise(unittest.TestCase):

    def test_prediction_matches_measurement(self):
        cases = [(AllpassLPHP(48000, 1000, 5, 'ellip', 70), Impl('Q15', 'D16', 2, 'floor')),
                 (AllpassLPHP(48000, 1000, 5, 'ellip', 70), Impl('Q15', 'D16', 2, 'ef')),
                 (AllpassLPHP(1000, 50, 3, 'butter'), Impl('Q15', 'D16', 1, 'zero')),
                 (DCBAllpass(1000, 20, 3), Impl('Q15', 'D16', 2, 'nearest')),
                 (DCBShift(1000, k=4), Impl('Q15', 'D32', 0, 'ef')),
                 (DCBShift(1000, k=4), Impl('Q15', 'D32', 0, 'floor')),
                 (DCBMovingAverage(1000, 9, 2), Impl('Q15'))]
        for d, imp in cases:
            pred = predict_noise(d, imp)
            meas = measure_noise(d, imp, level=0.2)
            for name in d.outputs:
                with self.subTest(design=type(d).__name__, impl=imp.label(), out=name):
                    diff = 10 * np.log10(meas[name]['var'] / pred[name]['var'])
                    self.assertLess(abs(diff), 1.5)

    def test_floor_offset_predicted(self):
        """Floor rounding without EF: the predicted DC offset is the measured one."""
        d = DCBAllpass(1000, 5, 1)
        imp = Impl('Q15', 'D16', 0, 'floor')
        p = predict_noise(d, imp)['y']['mean']
        m = measure_noise(d, imp, level=0.2)['y']['mean']
        self.assertAlmostEqual(m / p, 1.0, delta=0.1)


class TestChecks(unittest.TestCase):

    def test_limit_cycles(self):
        a = analyze(DCBShift(1000, k=8), Impl('Q15', 'D32', 0, 'floor'), checks=('limitcycles',))
        self.assertEqual(a.checks[0].verdict, 'fail')
        a = analyze(DCBShift(1000, k=8), Impl('Q15', 'D32', 0, 'ef'), checks=('limitcycles',))
        self.assertEqual(a.checks[0].verdict, 'ok')
        a = analyze(AllpassLPHP(48000, 20, 5, 'butter', 70), Impl('Q15', 'D32', 'auto', 'zero'),
                    checks=('limitcycles',))
        self.assertEqual(a.checks[0].verdict, 'ok')
        a = analyze(DCBMovingAverage(1000, 20, 2), Impl('Q15'), checks=('limitcycles',))
        self.assertEqual(a.checks[0].verdict, 'ok')

    def test_full_analysis_verdicts(self):
        good = analyze(AllpassLPHP(48000, 1000, 5, 'ellip', 70), Impl('Q15', 'D32', 'auto', 'ef'))
        self.assertIn(good.verdict, ('ok', 'warn'))
        self.assertEqual(good.check('headroom').verdict, 'ok')
        self.assertEqual(good.check('noise').verdict, 'ok')
        bad = analyze(DCBAllpass(1000, 0.5, 3), Impl('Q31', 'D32', 0, 'floor'))
        for key in ('headroom', 'worstcase', 'noise', 'limitcycles'):
            self.assertEqual(bad.check(key).verdict, 'fail', key)
        short = analyze(DCBAllpass(1000, 0.5, 3), Impl('Q15', 'D32x16', 'auto', 'ef'))
        self.assertEqual(short.check('wordlength').verdict, 'fail')
        d = short.to_dict()
        import json
        json.dumps(d)                                   # serialisable

    def test_gains_table(self):
        g = node_gains(AllpassLPHP(48000, 1000, 5, 'ellip', 70), 'float64')
        outs = {r['name']: r for r in g if r['kind'] == 'output'}
        self.assertAlmostEqual(outs['lp']['hinf'], 1.0, places=6)    # power complementary
        self.assertAlmostEqual(outs['hp']['hinf'], 1.0, places=6)
        self.assertGreater(outs['hp']['l1'], 1.0)


if __name__ == '__main__':
    unittest.main()

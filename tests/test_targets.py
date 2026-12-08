#!/usr/bin/env python3
"""Cross-compiled generated code on the targets' instruction sets (QEMU,
RL78 GDB simulator): bit-exact against the Python model, sizes and cycle
estimates.  Each target is skipped when its toolchain is not installed."""

import unittest

from pyhiir import targets as T
from pyhiir.dcblock import DCBAllpass, DCBMultirate, DCBShift
from pyhiir.fixedpoint import Impl
from pyhiir.lphp import AllpassLPHP


def _have(key, emu=True):
    tc = T.toolchain(key)
    return tc is not None and (not emu or tc['emu'] is not None)


class TestTargets(unittest.TestCase):

    def test_bit_exact_on_targets(self):
        designs = [DCBAllpass(1000, 5, 3), DCBShift(1000, k=6), DCBMultirate(1000, 2.0, 3),
                   AllpassLPHP(48000, 1000, 5, 'ellip', 70)]
        impls = [Impl('Q15', 'D32', 'auto', 'ef'), Impl('Q15', 'D32x16', 'auto', 'nearest'),
                 Impl('Q15', 'D16', 'auto', 'floor'), Impl('Q31', 'D32', 'auto', 'zero'),
                 Impl('float32')]
        ran = 0
        for key in T.TARGET_KEYS:
            if not _have(key):
                continue
            for d in designs:
                for imp in impls:
                    with self.subTest(target=key, design=type(d).__name__, impl=imp.label()):
                        v = T.verify(d, imp, key, n=32)
                        self.assertTrue(v['ok'], v)
                        ran += 1
        if not ran:
            self.skipTest("no cross toolchain / emulator found")

    def test_cost_report(self):
        d = AllpassLPHP(48000, 1000, 5, 'ellip', 70)
        ran = 0
        for key in T.TARGET_KEYS:
            if not _have(key):
                continue
            with self.subTest(target=key):
                c = T.cost(d, None, key, clock_hz=32e6)
                self.assertTrue(c['available'])
                self.assertGreater(c['code_bytes'], 50)
                self.assertGreater(c['state_bytes'], 0)
                self.assertGreater(c['cycles_avg'], 10)
                self.assertGreaterEqual(c['cycles_max'], c['cycles_avg'])
                self.assertAlmostEqual(c['load'], c['cycles_avg'] * 48000 / 32e6)
                ran += 1
        if not ran:
            self.skipTest("no cross toolchain / emulator found")

    def test_multirate_burst(self):
        """The decimator's work comes in bursts: max cycles well above average."""
        key = next((k for k in ('cortex-m4', 'cortex-m0plus') if _have(k)), None)
        if key is None:
            self.skipTest("no ARM toolchain / QEMU")
        c = T.cycles(DCBMultirate(1000, 2.0, 3), Impl('Q15', 'D16', 'auto', 'ef'), key)
        self.assertGreater(c['max'], 1.5 * c['avg'])

    def test_missing_target(self):
        with self.assertRaises(ValueError):
            T.get_target('pdp11')


if __name__ == '__main__':
    unittest.main()

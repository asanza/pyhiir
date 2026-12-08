#!/usr/bin/env python3
"""Project files, C package and PDF report."""

import os
import shutil
import subprocess
import tempfile
import unittest

from pyhiir.datasheet import build
from pyhiir.dcblock import DCBAllpass, DCBMovingAverage, DCBMultirate, DCBShift
from pyhiir.fixedpoint import Impl
from pyhiir.lphp import AllpassLPHP
from pyhiir.report import Project, load_project, design_hash, export_package, report_pdf

DESIGNS = [AllpassLPHP(48000, 1000, 5, 'ellip', 70), DCBAllpass(1000, 5, 3),
           DCBShift(1000, k=6), DCBMovingAverage(1000, 9, 2), DCBMultirate(1000, 2.0, 3)]


class TestProject(unittest.TestCase):

    def test_json_round_trip_reproduces_code(self):
        with tempfile.TemporaryDirectory() as d:
            for des in DESIGNS:
                for imp in (Impl('Q15', 'D16', 'auto', 'nearest'), Impl('float32')):
                    with self.subTest(design=type(des).__name__, impl=imp.label()):
                        p = Project.from_design(des, imp, target='rl78-g13', level_db=-6)
                        path = os.path.join(d, 'x.pyhiir.json')
                        p.save(path)
                        q = load_project(path)
                        self.assertEqual(q.to_dict(), p.to_dict())
                        a = p.design().c_code(p.resolved())
                        b = q.design().c_code(q.resolved())
                        self.assertEqual(a, b)

    def test_level_sets_auto_guard(self):
        des = DESIGNS[0]
        g0 = Project.from_design(des, Impl('Q15', 'D32', 'auto', 'ef')).resolved().guard
        g1 = Project.from_design(des, Impl('Q15', 'D32', 'auto', 'ef'),
                                 level_db=-20).resolved().guard
        self.assertLess(g1, g0)

    def test_legacy_fmt_keyword(self):
        """fmt= / ef= from before Impl still work (deprecated)."""
        import numpy as np
        x = np.linspace(-0.5, 0.5, 300)
        for des in DESIGNS:
            with self.subTest(design=type(des).__name__), \
                    self.assertWarns(DeprecationWarning):
                old = des.c_code(fmt='Q15', ef=True)
            self.assertEqual(old, des.c_code('Q15'))
            with self.assertWarns(DeprecationWarning):
                a = des.simulate(x, fmt='Q15', ef=False)
            b = des.simulate(x, Impl('Q15', 'D32', 0, 'floor'))
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_hash_changes_with_design(self):
        a = design_hash(DCBAllpass(1000, 5, 3), Impl('Q15', 'D32', 2, 'ef'))
        b = design_hash(DCBAllpass(1000, 5.1, 3), Impl('Q15', 'D32', 2, 'ef'))
        c = design_hash(DCBAllpass(1000, 5, 3), Impl('Q15', 'D32', 2, 'floor'))
        self.assertEqual(len({a, b, c}), 3)


class TestPackage(unittest.TestCase):

    @unittest.skipIf(shutil.which('gcc') is None, "gcc not available")
    def test_package_selftest_passes_on_host(self):
        for des in (DESIGNS[0], DESIGNS[4]):
            for target in ('cortex-m4', 'rl78-g13'):
                with self.subTest(design=type(des).__name__, target=target), \
                        tempfile.TemporaryDirectory() as d:
                    p = Project.from_design(des, Impl('Q15', 'D16', 'auto', 'ef'), target=target)
                    ds = build(des, p.resolved(), level=p.level, with_compare=False,
                               check_c=False)
                    files = export_package(p, d, ds)
                    self.assertEqual(len(files), 5)
                    pre = p.c_prefix()
                    exe = os.path.join(d, 'st')
                    r = subprocess.run(['gcc', '-std=c99', '-O2', '-Wall', '-Wextra',
                                        '-Wconversion', '-pedantic', '-Werror',
                                        '-DPYHIIR_SELFTEST_MAIN', '-o', exe,
                                        os.path.join(d, f'{pre}_test.c')],
                                       capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    r = subprocess.run([exe], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout)
                    with open(os.path.join(d, f'{pre}.h')) as fh:
                        head = fh.read(4000)
                    self.assertIn(design_hash(des, p.resolved(), pre), head)
                    self.assertIn('Datasheet for inputs up to', head)
                    self.assertIn('SNR, full-scale sine', head)
                    self.assertEqual('MUL16(a, b) __mulsi' in head, target == 'rl78-g13')


try:
    import typst                                        # noqa: F401
    HAVE_TYPST = True
except ImportError:                                     # pragma: no cover
    HAVE_TYPST = False


@unittest.skipUnless(HAVE_TYPST, "typst not installed")
class TestReport(unittest.TestCase):

    def test_pdf_smoke_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            for des, imp in ((DESIGNS[0], Impl('Q15', 'D32', 'auto', 'ef')),
                             (DESIGNS[4], Impl('float32'))):
                with self.subTest(design=type(des).__name__):
                    p = Project.from_design(des, imp, level_db=-3)
                    ds = build(des, p.resolved(), level=p.level, check_c=False)
                    ds.target = dict(target='Cortex-M4', available=True, code_bytes=100,
                                     const_bytes=0, state_bytes=40, helper_bytes=0,
                                     cycles_avg=99.0, cycles_max=120, load=0.01,
                                     bit_exact=True, notes=[])
                    path = os.path.join(d, 'r.pdf')
                    report_pdf(p, path, ds)
                    with open(path, 'rb') as fh:
                        raw = fh.read()
                    self.assertTrue(raw.startswith(b'%PDF'))
                    self.assertIn(b'pyhiir.json', raw)             # the attached design
                    q = load_project(path)
                    self.assertEqual(q.to_dict()['hash'], p.to_dict()['hash'])

    def test_figures_ignore_a_dark_theme(self):
        """The GUI sets a dark matplotlib theme globally; the PDF figures
        must stay light."""
        import glob
        import matplotlib
        from pyhiir.report import _save_figures
        dark = '#1e1e1e'
        ds = build(DESIGNS[1], Impl('Q15', 'D32', 'auto', 'ef'), with_compare=False,
                   check_c=False)
        with tempfile.TemporaryDirectory() as d, \
                matplotlib.rc_context({'axes.facecolor': dark, 'figure.facecolor': dark,
                                       'savefig.facecolor': dark}):
            figs = _save_figures(ds, d)
            self.assertIn('magnitude', figs)
            for path in glob.glob(os.path.join(d, '*.svg')):
                with open(path) as fh:
                    self.assertNotIn(dark, fh.read().lower(), path)
            self.assertEqual(matplotlib.rcParams['axes.facecolor'], dark)   # restored

    def test_pdf_computes_the_datasheet(self):
        with tempfile.TemporaryDirectory() as d:
            p = Project.from_design(DESIGNS[2], Impl('Q15'), target='')
            steps = []
            report_pdf(p, os.path.join(d, 'r.pdf'), progress=lambda f, t: steps.append(f))
            self.assertEqual(load_project(os.path.join(d, 'r.pdf')).spec, p.spec)
            self.assertEqual(steps, sorted(steps))


if __name__ == '__main__':
    unittest.main()

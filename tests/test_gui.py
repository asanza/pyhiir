#!/usr/bin/env python3
"""GUI smoke test (offscreen): design, build the datasheet in the worker
thread, show the datasheet tab, save and load a design."""

import os
import tempfile
import time
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PySide6.QtWidgets import QApplication, QFileDialog
    from pyhiir.ui.app import MainWindow
    HAVE_QT = True
except Exception:                                       # pragma: no cover
    HAVE_QT = False


@unittest.skipUnless(HAVE_QT, "PySide6 not available")
class TestGui(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _wait(self, cond, timeout=120):
        t0 = time.time()
        while not cond() and time.time() - t0 < timeout:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(cond(), "timed out")

    def test_design_analyze_save_load(self):
        win = MainWindow()
        p = win.lphp_panel
        p.impl_box.cb_target.setCurrentIndex(p.impl_box.cb_target.findData(''))   # no target
        p._design()
        self.assertIn(p, win._last)
        p.action.emit('analyze')
        self._wait(lambda: win._worker is not None and win._worker.isFinished()
                   and len(win._cache) == 1)
        self.app.processEvents()
        pp = win.plot_panel
        rv = pp.sheet
        self.assertIn('Frequency response', rv.text.toPlainText())
        self.assertNotIn('Largest pole radius', rv.text.toPlainText())   # own tab
        for i in (pp._sheet_idx, pp._dsplot_idx, pp._coef_idx):
            self.assertTrue(pp.tabs.isTabVisible(i))
        self.assertGreaterEqual(rv.plots.cb_plot.count(), 7)
        for i in range(rv.plots.cb_plot.count()):
            rv.plots.cb_plot.setCurrentIndex(i)         # every figure draws
        coefs = rv.coefs.text.toPlainText()
        self.assertIn('Largest pole radius', coefs)
        self.assertIn('Stored word', coefs)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'x.pyhiir.json')
            orig_save, orig_open = QFileDialog.getSaveFileName, QFileDialog.getOpenFileName
            try:
                QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (path, ''))
                QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (path, ''))
                win.left_tabs.setCurrentWidget(p)
                win._save_design()
                win2 = MainWindow()
                win2._load_design()
            finally:
                QFileDialog.getSaveFileName, QFileDialog.getOpenFileName = orig_save, orig_open
            self.assertEqual(win2._last[win2.lphp_panel]['code'], win._last[p]['code'])

    def test_dc_blocker_types(self):
        win = MainWindow()
        d = win.dcb_panel
        for idx in range(4):
            d.cb_type.setCurrentIndex(idx)
            for data in ('Q15', 'float32'):
                d.impl_box.cb_data.setCurrentText(data)
                d._design()
                r = win._last[d]
                self.assertEqual(r['impl'].data, data)


if __name__ == '__main__':
    unittest.main()

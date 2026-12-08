#!/usr/bin/env python3
"""GUI smoke test (offscreen): design, analyze in the worker thread, show
the robustness tab, save and load a design."""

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
        rv = win.plot_panel.robust
        self.assertGreaterEqual(rv.list.count(), 7)
        for row in range(rv.list.count()):
            rv.list.setCurrentRow(row)                  # every check draws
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

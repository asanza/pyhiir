#!/usr/bin/env python3
"""pyhiir — Polyphase IIR Filter Designer  (PySide6)

Run from repo root:
    python pyhiir_ui.py
    python -m src.pyhiir.ui.app
"""

import sys, os, json
import numpy as np
from scipy.signal import freqz, group_delay as sp_gd

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter, QVBoxLayout, QHBoxLayout,
    QFormLayout, QGroupBox, QLabel, QDoubleSpinBox, QSpinBox, QComboBox,
    QPushButton, QTabWidget, QTextEdit, QListWidget, QSizePolicy, QCheckBox,
    QStatusBar, QScrollArea, QFileDialog, QMessageBox, QProgressBar, QTextBrowser,
)
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QFont, QGuiApplication, QAction

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

# ── imports: relative (package) or absolute (script) ─────────────────────
try:
    from ..allpass import (LowPass, HighPass, Hilbert, QuarterBandBS,
                           CrossoverPair, AllpassBranches)
    from ..design  import halfband, hilbert, crossover as _crossover_design
    from ..chain   import DecimatorChain
    from ..lphp    import AllpassLPHP
    from ..dcblock import (DCBAllpass, DCBShift, DCBMovingAverage, DCBMultirate,
                           step_test as _dcb_step_test, lsb as _dcb_lsb)
    from .style    import (STYLE, MPL_RC, apply_dark_palette,
        PANEL, BORDER, ACCENT, GREEN, RED, ORANGE, PURPLE,
        TEXT, MUTED, C_COMBINED, C_BRANCH_X, C_BRANCH_Y, C_PHASE, C_GD)
    from ..allpass import ascii_tf as _ascii_tf
    from ..fixedpoint import Impl, DATAPATH_TEXT, ROUNDING_TEXT
    from ..datasheet import build as build_datasheet, Cancelled, phase_and_delay
    from .. import dsplots
    from ..dsplots import robust_ylim
    from ..targets import TARGETS
    from ..report import Project, load_project, design_hash, export_package, report_pdf
except ImportError:
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from src.pyhiir.allpass import (LowPass, HighPass, Hilbert, QuarterBandBS,
                                    CrossoverPair, AllpassBranches)
    from src.pyhiir.design  import halfband, hilbert, crossover as _crossover_design
    from src.pyhiir.chain   import DecimatorChain
    from src.pyhiir.lphp    import AllpassLPHP
    from src.pyhiir.dcblock import (DCBAllpass, DCBShift, DCBMovingAverage, DCBMultirate,
                                    step_test as _dcb_step_test, lsb as _dcb_lsb)
    from src.pyhiir.ui.style import (STYLE, MPL_RC, apply_dark_palette,
        PANEL, BORDER, ACCENT, GREEN, RED, ORANGE, PURPLE,
        TEXT, MUTED, C_COMBINED, C_BRANCH_X, C_BRANCH_Y, C_PHASE, C_GD)
    from src.pyhiir.allpass import ascii_tf as _ascii_tf
    from src.pyhiir.fixedpoint import Impl, DATAPATH_TEXT, ROUNDING_TEXT
    from src.pyhiir.datasheet import build as build_datasheet, Cancelled, phase_and_delay
    from src.pyhiir import dsplots
    from src.pyhiir.dsplots import robust_ylim
    from src.pyhiir.targets import TARGETS
    from src.pyhiir.report import (Project, load_project, design_hash, export_package,
                                   report_pdf)

import matplotlib
matplotlib.rcParams.update(MPL_RC)


# ═══════════════════════════════════════════════════════════════════════════
# Canvas
# ═══════════════════════════════════════════════════════════════════════════

class Canvas(FigureCanvasQTAgg):
    def __init__(self, nrows=1, figsize=(8, 3.8)):
        fig = Figure(figsize=figsize, facecolor=PANEL)
        super().__init__(fig)
        self.fig = fig
        self.axs = fig.subplots(nrows, 1, squeeze=False)[:, 0]
        for ax in self.axs:
            ax.set_facecolor("#1e1e1e")
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER)
            ax.tick_params(colors=MUTED)
        fig.tight_layout(pad=1.8)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def clear(self):
        for ax in self.axs:
            ax.cla()
            ax.set_facecolor("#1e1e1e")
            ax.grid(True, color=BORDER, linestyle="--", alpha=0.5)


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — Half-Band / Polyphase  (LP, HP, Hilbert, QuarterBandBS)
# ═══════════════════════════════════════════════════════════════════════════

class SingleFilterPanel(QWidget):
    designed = Signal(object, float)   # (filter_obj, fs)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        grp = QGroupBox("Filter Parameters")
        form = QFormLayout(grp)
        form.setSpacing(8)

        self.cb_type = QComboBox()
        self.cb_type.addItems([
            "LowPass  (half-band)",
            "HighPass (half-band)",
            "Hilbert  (90° splitter)",
        ])
        self.cb_type.currentIndexChanged.connect(self._type_changed)
        form.addRow("Type:", self.cb_type)

        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e9); self.sp_fs.setValue(1500); self.sp_fs.setSuffix(" Hz")
        form.addRow("Fs:", self.sp_fs)

        # f_pass for LP/HP; relabelled f_low (lower 90° band edge) for Hilbert
        self.sp_fpass = QDoubleSpinBox()
        self.sp_fpass.setRange(0.01, 1e8); self.sp_fpass.setValue(300)
        self.sp_fpass.setSuffix(" Hz")
        self.lbl_fpass = QLabel("f_pass:")
        form.addRow(self.lbl_fpass, self.sp_fpass)

        self.sp_fstop = QDoubleSpinBox()
        self.sp_fstop.setRange(0, 1e8); self.sp_fstop.setValue(0)
        self.sp_fstop.setSuffix(" Hz"); self.sp_fstop.setSpecialValueText("auto")
        self.lbl_fstop = QLabel("f_stop:")
        form.addRow(self.lbl_fstop, self.sp_fstop)

        # BS note
        self.bs_note = QLabel("Auto quarter-band: blocks [fs/8, fs/4].\nNot tunable — fixed by decimation tree.")
        self.bs_note.setStyleSheet("color: gray; font-size: 10px;")
        self.bs_note.setWordWrap(True)
        self.bs_note.setVisible(False)
        form.addRow(self.bs_note)

        self.cb_ordermode = QComboBox()
        self.cb_ordermode.addItems(["Fixed order", "Auto (attenuation)"])
        self.cb_ordermode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("Order mode:", self.cb_ordermode)

        self.sp_order = QSpinBox()
        self.sp_order.setRange(1, 32); self.sp_order.setValue(4)
        self.lbl_order = QLabel("Order:")
        form.addRow(self.lbl_order, self.sp_order)

        self.sp_atten = QDoubleSpinBox()
        self.sp_atten.setRange(10, 200); self.sp_atten.setValue(60)
        self.sp_atten.setSuffix(" dB")
        self.lbl_atten = QLabel("Attenuation:")
        form.addRow(self.lbl_atten, self.sp_atten)
        self.sp_atten.setVisible(False); self.lbl_atten.setVisible(False)

        lay.addWidget(grp)

        grp2 = QGroupBox("Plot options")
        olay = QVBoxLayout(grp2)
        self.chk_branches = QCheckBox("Show branches (X / Y)")
        self.chk_branches.setChecked(True)
        olay.addWidget(self.chk_branches)
        lay.addWidget(grp2)

        btn = QPushButton("⚡  Design Filter")
        btn.clicked.connect(self._design)
        lay.addWidget(btn)
        lay.addStretch()

    def _mode_changed(self, idx):
        self.sp_order.setVisible(idx == 0)
        self.lbl_order.setVisible(idx == 0)
        self.sp_atten.setVisible(idx == 1)
        self.lbl_atten.setVisible(idx == 1)

    def _type_changed(self, idx):
        is_hilbert = (idx == 2)
        # Hilbert: the f_pass field becomes the lower edge of the 90° band.
        self.lbl_fpass.setText("f_low (90° band):" if is_hilbert else "f_pass:")
        self.sp_fpass.setToolTip(
            "90° phase split holds on [f_low, fs/2 − f_low]" if is_hilbert else "")
        self.sp_fstop.setVisible(not is_hilbert)
        self.lbl_fstop.setVisible(not is_hilbert)
        self.bs_note.setVisible(False)  # no BS in this tab anymore

    def _design(self):
        fs     = self.sp_fs.value()
        f_pass = self.sp_fpass.value()
        f_stop = self.sp_fstop.value() or None
        idx    = self.cb_type.currentIndex()
        fixed  = self.cb_ordermode.currentIndex() == 0
        size   = (dict(order=self.sp_order.value()) if fixed
                  else dict(attenuation_db=self.sp_atten.value()))
        try:
            if idx == 2:
                coefs = hilbert(fs, f_pass, **size)
            else:
                coefs = halfband(fs, f_pass, f_stop=f_stop, **size)
            filt = [LowPass, HighPass, Hilbert][idx](coefs)
            self.designed.emit(filt, fs)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Design error", str(e))


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — Decimator Chain
# ═══════════════════════════════════════════════════════════════════════════

class ChainPanel(QWidget):
    designed = Signal(object)   # DecimatorChain

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        grp_fs = QGroupBox("Input sample rate")
        fl = QFormLayout(grp_fs)
        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e9); self.sp_fs.setValue(1500); self.sp_fs.setSuffix(" Hz")
        fl.addRow("Fs:", self.sp_fs)
        lay.addWidget(grp_fs)

        grp_add = QGroupBox("Add stage")
        al = QFormLayout(grp_add)

        # f_pass explanation
        fpass_note = QLabel(
            "Passband edge [Hz]. Must be < fs_stage / 4.\n"
            "Stopband: fs_stage/2 − f_pass  (half-band symmetric)."
        )
        fpass_note.setStyleSheet("color: gray; font-size: 10px;")
        fpass_note.setWordWrap(True)
        al.addRow(fpass_note)

        self.sp_fpass = QDoubleSpinBox()
        self.sp_fpass.setRange(0.01, 1e8); self.sp_fpass.setValue(300); self.sp_fpass.setSuffix(" Hz")
        al.addRow("f_pass:", self.sp_fpass)

        self.sp_order = QSpinBox()
        self.sp_order.setRange(1, 32); self.sp_order.setValue(4)
        al.addRow("Order:", self.sp_order)

        # ── LP decimation button ───────────────────────────────────────────
        btn_lp = QPushButton("＋ LP  (÷2)")
        btn_lp.clicked.connect(lambda: self._add("LP"))
        al.addRow(btn_lp)

        # ── Quarter-band null ───────────────────────────────────────────
        bs_note = QLabel(
            "Structural null at exactly fs/4.\n"
            "Insert before two LP stages for clean ÷4 decimation.\n"
            "Does not decimate."
        )
        bs_note.setStyleSheet("color: gray; font-size: 10px;")
        bs_note.setWordWrap(True)
        al.addRow(bs_note)
        btn_bs = QPushButton("＋ Quarter-Band Null  (no decimation)")
        btn_bs.clicked.connect(lambda: self._add("BS"))
        al.addRow(btn_bs)

        lay.addWidget(grp_add)

        grp_stages = QGroupBox("Stages")
        sl = QVBoxLayout(grp_stages)
        self.lst = QListWidget()
        self.lst.setMinimumHeight(120)
        sl.addWidget(self.lst)
        btn_rm = QPushButton("Remove selected"); btn_rm.setObjectName("danger")
        btn_rm.clicked.connect(self._remove)
        btn_cl = QPushButton("Clear all"); btn_cl.setObjectName("danger")
        btn_cl.clicked.connect(self._clear)
        sl.addWidget(btn_rm); sl.addWidget(btn_cl)
        lay.addWidget(grp_stages)

        btn_des = QPushButton("⚡  Build Chain")
        btn_des.clicked.connect(self._design)
        lay.addWidget(btn_des)
        lay.addStretch()

        self._stages = []   # list of (type, f_pass_low, f_pass_high, order)

    def _current_fs(self):
        fs = self.sp_fs.value()
        for s in self._stages:
            if s[0] != "BS":   # BS does not decimate
                fs /= 2
        return fs

    def _add(self, ftype):
        in_fs  = self._current_fs()
        order  = self.sp_order.value()
        if ftype == "BS":
            self._stages.append((ftype, None, None, order))
            self.lst.addItem(
                f"Stage {len(self._stages)-1}: Null@{in_fs/4:.1f}Hz  "
                f"{in_fs:.1f} Hz  (no decimation)  order={order}"
            )
        else:  # LP
            out_fs = in_fs / 2
            fp_lo  = self.sp_fpass.value()
            self._stages.append(("LP", fp_lo, None, order))
            self.lst.addItem(
                f"Stage {len(self._stages)-1}: LP  "
                f"{in_fs:.1f}→{out_fs:.1f} Hz  f_pass={fp_lo:.1f}  order={order}"
            )

    def _remove(self):
        row = self.lst.currentRow()
        if row >= 0:
            self._stages.pop(row)
            self.lst.takeItem(row)
            self._refresh_labels()

    def _clear(self):
        self._stages.clear()
        self.lst.clear()

    def _refresh_labels(self):
        self.lst.clear()
        fs = self.sp_fs.value()
        dec = 1
        for i, entry in enumerate(self._stages):
            ft, fp_lo, _fp_hi, order = entry
            in_fs = fs / dec
            if ft == "BS":
                self.lst.addItem(
                    f"Stage {i}: Null@{in_fs/4:.1f}Hz  "
                    f"{in_fs:.1f} Hz  (no decimation)  order={order}"
                )
            else:  # LP
                out_fs = in_fs / 2; dec *= 2
                self.lst.addItem(
                    f"Stage {i}: LP  {in_fs:.1f}→{out_fs:.1f} Hz  "
                    f"f_pass={fp_lo:.1f}  order={order}"
                )

    def _design(self):
        if not self._stages:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "No stages", "Add at least one stage.")
            return
        try:
            chain = DecimatorChain(fs=self.sp_fs.value())
            for ft, fp_lo, _fp_hi, order in self._stages:
                if ft == "LP":
                    chain.add_lp(fp_lo, order=order)
                elif ft == "BS":
                    chain.add_quarterband_bs(order=order)
            self.designed.emit(chain)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Design error", str(e))


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — Crossover  (power-complementary LP/HP at arbitrary fc)
# ═══════════════════════════════════════════════════════════════════════════

class CrossoverPanel(QWidget):
    designed = Signal(object, float)   # (CrossoverPair, fs)

    def __init__(self):
        super().__init__()
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner  = QWidget()
        lay    = QVBoxLayout(inner); lay.setSpacing(10)
        sl = QVBoxLayout(self); sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(scroll); scroll.setWidget(inner)

        grp = QGroupBox("Crossover Parameters")
        form = QFormLayout(grp); form.setSpacing(8)

        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e9); self.sp_fs.setValue(1500); self.sp_fs.setSuffix(" Hz")
        form.addRow("Fs:", self.sp_fs)

        self.sp_fc = QDoubleSpinBox()
        self.sp_fc.setRange(0.01, 1e8); self.sp_fc.setValue(375); self.sp_fc.setSuffix(" Hz")
        form.addRow("f_c  (crossover):", self.sp_fc)

        self.sp_n = QSpinBox()
        self.sp_n.setRange(1, 15); self.sp_n.setSingleStep(2); self.sp_n.setValue(3)
        self.sp_n.setToolTip("Butterworth order (odd): slopes of 6·N dB/octave")
        form.addRow("Order N (odd):", self.sp_n)

        note = QLabel(
            "Butterworth, odd order N  (6·N dB/oct)\n"
            "H_LP = (A0 + A1) / 2    H_HP = (A0 − A1) / 2\n"
            "|H_LP|² + |H_HP|² = 1  (exact, everywhere)\n"
            "Both at −3 dB exactly at f_c."
        )
        note.setStyleSheet("color: gray; font-size: 10px;")
        note.setWordWrap(True)
        form.addRow(note)
        lay.addWidget(grp)

        grp2 = QGroupBox("Display")
        dl = QVBoxLayout(grp2)
        self.chk_lp = QCheckBox("Show LP"); self.chk_lp.setChecked(True)
        self.chk_hp = QCheckBox("Show HP"); self.chk_hp.setChecked(True)
        self.chk_ap = QCheckBox("Show allpass branches A0 / A1")
        self.chk_ps = QCheckBox("Show power sum  |H_LP|² + |H_HP|²")
        for w in (self.chk_lp, self.chk_hp, self.chk_ap, self.chk_ps):
            dl.addWidget(w)
        lay.addWidget(grp2)

        btn = QPushButton("⚡  Design Crossover")
        btn.clicked.connect(self._design)
        lay.addWidget(btn)
        lay.addStretch()

    def _design(self):
        fs  = self.sp_fs.value()
        f_c = self.sp_fc.value()
        n   = self.sp_n.value()
        if n % 2 == 0:              # typed an even value: use the next odd order
            n += 1
            self.sp_n.setValue(n)
        try:
            b0, b1 = _crossover_design(fs, f_c, n=n)
            pair   = CrossoverPair(b0, b1, f_c=f_c)
            self.designed.emit(pair, fs)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Design error", str(e))


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — Allpass Explorer  (two arbitrary chains + combinator)
# ═══════════════════════════════════════════════════════════════════════════

_AP_MODES = [
    ("(Ax + Ay) / 2  — sum",              "sum"),
    ("(Ax − Ay) / 2  — difference",  "diff"),
    ("(Ax + z⁻ᵏ\xb7Ay) / 2  — LP-style", "sum_delay"),
    ("(Ax − z⁻ᵏ\xb7Ay) / 2  — HP-style", "diff_delay"),
    ("Ax \xb7 Ay  — cascade (allpass)",   "cascade"),
    ("Ax only  — phase / GD",             "x_only"),
]


class _BranchBox(QGroupBox):
    """Reusable group box for one allpass branch."""

    def __init__(self, title):
        super().__init__(title)
        lay = QVBoxLayout(self)

        form = QFormLayout(); form.setSpacing(6)

        self.cb_order = QComboBox()
        self.cb_order.addItems([
            "1st    (b + z⁻\xb9) / (1 + b\xb7z⁻\xb9)",
            "2nd    (c + z⁻\xb2) / (1 + c\xb7z⁻\xb2)",
        ])
        form.addRow("Section:", self.cb_order)

        self.lbl_coef = QLabel("Coef b:")
        self.sp_coef  = QDoubleSpinBox()
        self.sp_coef.setRange(-0.9999, 0.9999)
        self.sp_coef.setValue(0.3)
        self.sp_coef.setSingleStep(0.05)
        self.sp_coef.setDecimals(4)
        form.addRow(self.lbl_coef, self.sp_coef)
        self.cb_order.currentIndexChanged.connect(
            lambda i: self.lbl_coef.setText("Coef c:" if i == 1 else "Coef b:")
        )

        btn_add = QPushButton("+ Add section")
        btn_add.clicked.connect(self._add)
        form.addRow(btn_add)
        lay.addLayout(form)

        self.lst = QListWidget()
        self.lst.setMaximumHeight(88)
        lay.addWidget(self.lst)

        btn_row = QWidget()
        bl = QHBoxLayout(btn_row); bl.setContentsMargins(0, 0, 0, 0)
        btn_rm = QPushButton("Remove"); btn_rm.setObjectName("danger")
        btn_rm.clicked.connect(self._remove)
        btn_cl = QPushButton("Clear all"); btn_cl.setObjectName("danger")
        btn_cl.clicked.connect(self._clear)
        bl.addWidget(btn_rm); bl.addWidget(btn_cl)
        lay.addWidget(btn_row)

        self._sections = []   # list of (order, coef)

    def _add(self):
        order = self.cb_order.currentIndex() + 1
        coef  = self.sp_coef.value()
        self._sections.append((order, coef))
        tag = "b" if order == 1 else "c"
        self.lst.addItem(f"{'1st' if order == 1 else '2nd'}  {tag}={coef:+.4f}")

    def _remove(self):
        row = self.lst.currentRow()
        if row >= 0:
            self._sections.pop(row)
            self.lst.takeItem(row)

    def _clear(self):
        self._sections.clear()
        self.lst.clear()

    def sections(self):
        return list(self._sections)


class AllpassExplorerPanel(QWidget):
    designed = Signal(object, float)   # (AllpassBranches, fs)

    def __init__(self):
        super().__init__()
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner  = QWidget()
        lay    = QVBoxLayout(inner); lay.setSpacing(6)
        sl = QVBoxLayout(self); sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(scroll); scroll.setWidget(inner)

        grp_fs = QGroupBox("Sample rate")
        fl = QFormLayout(grp_fs)
        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e9); self.sp_fs.setValue(1500); self.sp_fs.setSuffix(" Hz")
        fl.addRow("Fs:", self.sp_fs)
        lay.addWidget(grp_fs)

        self.branch_x = _BranchBox("Branch X  —  Ax(z)")
        self.branch_y = _BranchBox("Branch Y  —  Ay(z)")
        lay.addWidget(self.branch_x)
        lay.addWidget(self.branch_y)

        grp_c = QGroupBox("Combination")
        cl = QFormLayout(grp_c); cl.setSpacing(8)

        self.cb_mode = QComboBox()
        for label, _ in _AP_MODES:
            self.cb_mode.addItem(label)
        self.cb_mode.setCurrentIndex(2)
        self.cb_mode.currentIndexChanged.connect(self._mode_changed)
        cl.addRow("Mode:", self.cb_mode)

        self.lbl_k = QLabel("Delay k:")
        self.sp_k  = QSpinBox()
        self.sp_k.setRange(0, 64); self.sp_k.setValue(1)
        cl.addRow(self.lbl_k, self.sp_k)
        lay.addWidget(grp_c)

        grp_d = QGroupBox("Display")
        dl = QVBoxLayout(grp_d)
        self.chk_ax = QCheckBox("Show Ax branch"); self.chk_ax.setChecked(True)
        self.chk_ay = QCheckBox("Show Ay branch"); self.chk_ay.setChecked(True)
        dl.addWidget(self.chk_ax); dl.addWidget(self.chk_ay)
        lay.addWidget(grp_d)

        btn = QPushButton("⚡  Plot")
        btn.clicked.connect(self._plot)
        sl.addWidget(btn)   # outside the scroll area, always visible
        lay.addStretch()

        self._mode_changed(2)

    def _mode_changed(self, idx):
        mode = _AP_MODES[idx][1]
        delay_vis = mode in ('sum_delay', 'diff_delay')
        self.sp_k.setVisible(delay_vis)
        self.lbl_k.setVisible(delay_vis)
        y_vis = (mode != 'x_only')
        self.branch_y.setVisible(y_vis)
        self.chk_ay.setVisible(y_vis)

    def _plot(self):
        fs   = self.sp_fs.value()
        mode = _AP_MODES[self.cb_mode.currentIndex()][1]
        k    = self.sp_k.value()
        try:
            branches = AllpassBranches(
                self.branch_x.sections(),
                self.branch_y.sections(),
                mode=mode, k=k,
            )
            self.designed.emit(branches, fs)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Error", str(e))


# ═══════════════════════════════════════════════════════════════════════════
# Implementation choices, datasheet view, background work
# ═══════════════════════════════════════════════════════════════════════════

_DATA = ["Q15", "Q31", "Q7", "float32", "float64"]
_DATAPATH_NAMES = [("D32", "D32 · 32×32 → 64"), ("D32x16", "D32x16 · 32-bit state, 16-bit coefs"),
                   ("D16", "D16 · 16×16 → 32")]
_ROUND_NAMES = [("ef", "Error feedback"), ("floor", "Floor"), ("nearest", "Nearest"),
                ("zero", "Toward zero")]
_TARGET_CLOCK = {'cortex-m0plus': 48, 'cortex-m4': 80, 'cortex-m33': 100, 'cortex-m4f': 80,
                 'rl78-g13': 32}


class ImplBox(QGroupBox):
    """Target, number format, datapath, guard bits, rounding, input level,
    clock and start-up: the implementation half of a project."""
    changed = Signal()

    def __init__(self):
        super().__init__("Implementation")
        f = QFormLayout(self); f.setSpacing(8)
        self._form = f
        self.cb_target = QComboBox()
        self.cb_target.addItem("Generic C (no target)", "")
        for k, t in TARGETS.items():
            self.cb_target.addItem(t.name, k)
        self.cb_target.setToolTip("Sets a sensible default datapath, and the target used for "
                                  "size / cycle estimates and the report")
        f.addRow("Target:", self.cb_target)
        self.cb_data = QComboBox(); self.cb_data.addItems(_DATA)
        self.cb_data.setToolTip("Data type of input / output samples")
        f.addRow("Data:", self.cb_data)
        self.cb_dp = QComboBox()
        for k, txt in _DATAPATH_NAMES:
            self.cb_dp.addItem(txt, k)
        f.addRow("Datapath:", self.cb_dp)
        self.cb_guard = QComboBox()
        self.cb_guard.addItem("auto (for the input level)", "auto")
        for g in range(0, 9):
            self.cb_guard.addItem(str(g), g)
        self.cb_guard.setToolTip("Bits above full scale inside the filter: internal nodes can "
                                 "reach several times the input level")
        f.addRow("Guard bits:", self.cb_guard)
        self.cb_round = QComboBox()
        for k, txt in _ROUND_NAMES:
            self.cb_round.addItem(txt, k)
        self.cb_round.setToolTip("\n".join(f"{k}: {ROUNDING_TEXT[k]}" for k, _ in _ROUND_NAMES))
        f.addRow("Rounding:", self.cb_round)
        self.sp_level = QDoubleSpinBox()
        self.sp_level.setRange(-60, 0); self.sp_level.setDecimals(1); self.sp_level.setSuffix(" dBFS")
        self.sp_level.setToolTip("Largest input magnitude: sets auto guard bits and the "
                                 "datasheet's saturation test")
        f.addRow("Input level:", self.sp_level)
        self.sp_clock = QDoubleSpinBox()
        self.sp_clock.setRange(0.1, 2000); self.sp_clock.setDecimals(1); self.sp_clock.setSuffix(" MHz")
        f.addRow("CPU clock:", self.sp_clock)
        self.chk_steady = QCheckBox("Start with init_steady(x0) (no start-up transient)")
        f.addRow(self.chk_steady)
        self.lbl = QLabel("")
        self.lbl.setStyleSheet("color: gray; font-size: 10px;")
        self.lbl.setWordWrap(True)
        f.addRow(self.lbl)
        self.cb_target.currentIndexChanged.connect(self._target_changed)
        self.cb_data.currentIndexChanged.connect(self._update)
        self.cb_dp.currentIndexChanged.connect(self._update)
        for w in (self.cb_guard, self.cb_round):
            w.currentIndexChanged.connect(self._update)
        self.cb_target.setCurrentIndex(self.cb_target.findData('cortex-m4'))
        self._update()

    @staticmethod
    def _select(cb, value):
        i = cb.findData(value)
        if i < 0:
            i = cb.findText(str(value))
        if i >= 0:
            cb.setCurrentIndex(i)

    def _target_changed(self, *_):
        key = self.cb_target.currentData()
        if key:
            t = TARGETS[key]
            imp = t.default_impl
            self.cb_data.setCurrentText(imp['data'])
            if 'datapath' in imp:
                self._select(self.cb_dp, imp['datapath'])
            if 'rounding' in imp:
                self._select(self.cb_round, imp['rounding'])
            self.sp_clock.setValue(_TARGET_CLOCK.get(key, 48))
        self._update()

    def _update(self, *_):
        data = self.cb_data.currentText()
        fixed = data.startswith("Q")
        for w in (self.cb_dp, self.cb_guard, self.cb_round):
            self._form.setRowVisible(w, fixed)
        # D16 holds 16-bit states: not for Q31 data
        model = self.cb_dp.model()
        model.item(2).setEnabled(data != "Q31")
        if data == "Q31" and self.cb_dp.currentData() == "D16":
            self.cb_dp.setCurrentIndex(0)
        try:
            self.lbl.setText(DATAPATH_TEXT[self.impl().datapath] if fixed else
                             "float: data, state and coefficients in "
                             + ("single" if data == "float32" else "double") + " precision")
        except Exception as e:                       # pragma: no cover
            self.lbl.setText(str(e))
        self.changed.emit()

    def impl(self):
        data = self.cb_data.currentText()
        if not data.startswith("Q"):
            return Impl(data)
        return Impl(data, self.cb_dp.currentData(), self.cb_guard.currentData(),
                    self.cb_round.currentData())

    def project_fields(self):
        return dict(target=self.cb_target.currentData() or '', level_db=self.sp_level.value(),
                    clock_hz=self.sp_clock.value() * 1e6, init_steady=self.chk_steady.isChecked())

    def set_project(self, p):
        self.blockSignals(True)
        self._select(self.cb_target, p.target or "")
        imp = p.impl
        self.cb_data.setCurrentText(imp['data'])
        if imp['data'].startswith("Q"):
            self._select(self.cb_dp, imp['datapath'])
            self._select(self.cb_guard, imp['guard'])
            self._select(self.cb_round, imp['rounding'])
        self.sp_level.setValue(p.level_db)
        self.sp_clock.setValue(p.clock_hz / 1e6)
        self.chk_steady.setChecked(p.init_steady)
        self.blockSignals(False)
        self._update()


def _action_buttons(panel, design_text):
    """Design / Datasheet on top, Export C / Report below; returns the widget."""
    box = QWidget()
    g = QVBoxLayout(box); g.setContentsMargins(0, 0, 0, 0); g.setSpacing(4)
    row1, row2 = QHBoxLayout(), QHBoxLayout()
    btn = QPushButton(design_text)
    btn.clicked.connect(panel._design)
    panel.btn_analyze = QPushButton("Datasheet")
    panel.btn_analyze.setToolTip("What the implementation achieves: response, noise, idle "
                                 "behaviour, levels, timing, size and cycles on the target")
    panel.btn_export = QPushButton("Export C…")
    panel.btn_export.setToolTip("Folder with xx.h, xx_test.c, xx_bench.c, README.txt, "
                                "xx.pyhiir.json")
    panel.btn_report = QPushButton("Report PDF…")
    for name, b in (('analyze', panel.btn_analyze), ('export', panel.btn_export),
                    ('report', panel.btn_report)):
        b.setEnabled(False)
        b.clicked.connect(lambda _=False, n=name: panel.action.emit(n))
    row1.addWidget(btn, stretch=2); row1.addWidget(panel.btn_analyze, stretch=1)
    row2.addWidget(panel.btn_export); row2.addWidget(panel.btn_report)
    g.addLayout(row1); g.addLayout(row2)
    return box


def _design_result(d, impl_box):
    """Step test and C code for the panel's design and implementation."""
    project = Project.from_design(d, impl_box.impl(), **impl_box.project_fields())
    imp = project.resolved(d)
    res = d.step_test(imp)
    return dict(design=d, impl=imp, project=project, fmt=imp.data, ef=imp.ef,
                label=imp.label(), res=res, code=d.c_code(imp))


class Worker(QThread):
    """Runs fn(progress) off the GUI thread.  progress(fraction, text) returns
    True when the user cancelled."""
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self.cancelled = False

    def _progress(self, frac, text):
        self.progress.emit(float(frac), str(text))
        return self.cancelled

    def run(self):
        try:
            res = self._fn(self._progress)
        except _Cancelled:
            self.failed.emit("cancelled")
            return
        except Exception as e:                       # pragma: no cover
            import traceback
            self.failed.emit(f"{e}\n\n{traceback.format_exc(limit=4)}")
            return
        self.done.emit(res)


_Cancelled = Cancelled


def run_datasheet(project, progress):
    """The datasheet of the project (with size, cycles and the bit-exact run
    on the project's target)."""
    d = project.design()
    imp = project.resolved(d)
    ds = build_datasheet(d, imp, level=project.level, target=project.target or None,
                         clock_hz=project.clock_hz, progress=progress)
    return dict(datasheet=ds, cost=ds.target, hash=design_hash(d, imp, project.c_prefix(d)))


_SHEET_CSS = ("body{font-family:sans-serif;font-size:12px;color:#191919;background:#ffffff}"
           "h2{color:#1d4f91;font-size:14px;margin:12px 0 2px 0;border-bottom:1px solid #1d4f91}"
           ".intro{color:#5f6368;font-size:11px}"
           "th{background:#e6ebf2;text-align:left;padding:2px 6px}"
           "td{padding:2px 6px;border-bottom:1px solid #e3e5e8}"
           ".num{text-align:right}.dim{color:#5f6368}.cond{color:#5f6368;font-size:11px}"
           ".crit{color:#c62828;font-weight:bold;background:#fdecea}")


def _rows_html(rows):
    from html import escape as e
    out = ["<table width='100%' cellspacing='0'><tr><th>Parameter</th>"
           "<th class='num'>Ideal</th><th class='num'>Implemented</th><th>Unit</th>"
           "<th>Conditions</th></tr>"]
    for r in rows:
        cls = " class='crit'" if r.crit else ""
        out.append(f"<tr{cls}><td title='{e(r.help)}'>{e(r.name)}</td>"
                   f"<td class='num dim'>{e(r.ideal)}</td>"
                   f"<td class='num'><b>{e(r.impl)}</b></td><td class='dim'>{e(r.unit)}</td>"
                   f"<td class='cond'>{e(r.cond)}</td></tr>")
    out.append("</table>")
    return "".join(out)


def datasheet_html(ds, project, h, skip=('coef',)):
    """The datasheet as HTML for QTextBrowser (light, like the PDF)."""
    from html import escape as e
    out = [f"<html><head><style>{_SHEET_CSS}</style></head><body>"]
    out.append(f"<div style='font-size:16px;font-weight:bold'>{e(ds.title)}</div>"
               f"<div class='dim'>{e(ds.label)} · inputs up to {project.level_db:+.1f} dBFS · "
               f"design {e(h)} · {ds.runtime_s:.1f} s</div>")
    if ds.critical:
        out.append("<table width='100%' cellspacing='0' style='margin-top:8px'>"
                   "<tr><td class='crit' style='border-left:4px solid #c62828;padding:6px'>"
                   "Critical — not usable as implemented<br>")
        for c in ds.critical:
            out.append(f"<span style='font-weight:bold'>{e(c.title)}:</span> "
                       f"<span style='font-weight:normal'>{e(c.text)}</span><br>")
        out.append("</td></tr></table>")
    else:
        out.append("<p style='background:#f4f6f9;padding:6px'><b>No critical defect found.</b> "
                   "<span class='dim'>Checked: stability, bit-exact C code, internal saturation "
                   "at the input level, large-scale oscillation, real-time load.</span></p>")
    for sec in ds.sections:
        if sec.key in skip:
            continue
        out.append(f"<h2>{e(sec.title)}</h2>")
        if sec.intro:
            out.append(f"<div class='intro'>{e(sec.intro)}</div>")
        if sec.rows:
            out.append(_rows_html(sec.rows))
    if ds.comparison:
        out.append("<h2>Implementations compared</h2><table width='100%' cellspacing='0'>"
                   "<tr><th>Implementation</th><th class='num'>SNR [dB]</th>"
                   "<th class='num'>SFDR [dBc]</th><th class='num'>Cycles</th>"
                   "<th class='num'>Load [%]</th></tr>")
        f = lambda v, nd=1: '—' if v is None else f"{v:.{nd}f}"
        for c in ds.comparison:
            b = ("<b>", "</b>") if c.get('current') else ("", "")
            if not c.get('stable', True):
                out.append(f"<tr><td>{b[0]}{e(c['label'])}{b[1]}</td><td colspan='4' "
                           "class='dim'>unstable</td></tr>")
                continue
            out.append(f"<tr><td>{b[0]}{e(c['label'])}{b[1]}</td>"
                       f"<td class='num'>{f(c.get('snr'))}</td><td class='num'>{f(c.get('sfdr'))}</td>"
                       f"<td class='num'>{f(c.get('cycles'), 0)}</td>"
                       f"<td class='num'>{f(100 * c['load'], 2) if c.get('load') is not None else '—'}"
                       "</td></tr>")
        out.append("</table>")
    if ds.notes:
        out.append("<h2>Application notes</h2><ul>" +
                   "".join(f"<li>{e(n)}</li>" for n in ds.notes) + "</ul>")
    out.append("<p class='intro'>Hover a parameter for its definition. Figures: the "
               "Datasheet plots tab. Coefficients: their own tab. Report PDF… writes all of it "
               "as one document.</p></body></html>")
    return "".join(out)


def coefficients_html(ds):
    from html import escape as e
    sec = ds.section('coef')
    out = [f"<html><head><style>{_SHEET_CSS}</style></head><body>",
           f"<div style='font-size:15px;font-weight:bold'>Coefficients — {e(ds.label)}</div>"]
    if sec is None:
        return "".join(out) + "</body></html>"
    out.append(_rows_html(sec.rows))
    t = sec.table
    if t:
        out.append("<h2>Values</h2><div class='intro'>Ideal: the designed coefficient. Stored "
                   "word: the integer in the C code, in the given Q format. Error: stored value "
                   "minus ideal.</div><table width='100%' cellspacing='0'><tr>"
                   + "".join(f"<th{'' if i < 3 else ' class=num'}>{e(c)}</th>"
                             for i, c in enumerate(t['cols'])) + "</tr>")
        for r in t['rows']:
            out.append("<tr>" + "".join(
                f"<td{'' if i < 3 else ' class=num'} style='font-family:monospace'>{e(c)}</td>"
                for i, c in enumerate(r)) + "</tr>")
        out.append("</table>")
    else:
        out.append("<p class='dim'>This structure has no multiplier coefficients: shifts "
                   "and exact sums only.</p>")
    return "".join(out) + "</body></html>"


def _figure_canvas():
    fig = Figure(figsize=(6, 3.6), facecolor='white')
    cv = FigureCanvasQTAgg(fig)
    cv.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    return fig, cv


def _draw_figure(fig, cv, key, ds):
    fig.clf()
    drawn = False
    if ds is not None and key:
        with matplotlib.rc_context({'axes.facecolor': 'white', 'text.color': dsplots.INK,
                                    'axes.labelcolor': dsplots.INK2}):
            drawn = dsplots.draw(key, fig, ds)
        try:
            fig.tight_layout(pad=0.8)
        except Exception:                           # pragma: no cover
            pass
    cv.draw()
    return drawn


class DatasheetPlots(QWidget):
    """The datasheet's figures, one at a time."""
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self); v.setContentsMargins(4, 4, 4, 4)
        self.cb_plot = QComboBox()
        self.cb_plot.currentIndexChanged.connect(self._show)
        self.fig, self.cv = _figure_canvas()
        self.tb = NavigationToolbar2QT(self.cv, self)
        self.caption = QLabel(""); self.caption.setWordWrap(True)
        self.caption.setStyleSheet(f"color: {MUTED};")
        top = QHBoxLayout(); top.addWidget(QLabel("Figure:")); top.addWidget(self.cb_plot, 1)
        top.addWidget(self.tb)
        v.addLayout(top); v.addWidget(self.cv, stretch=1); v.addWidget(self.caption)
        self._ds = None

    def clear(self):
        self._ds = None
        self.cb_plot.clear(); self.caption.clear()
        self.fig.clf(); self.cv.draw()

    def show_datasheet(self, ds):
        self._ds = ds
        self.cb_plot.blockSignals(True)
        self.cb_plot.clear()
        for key, title in dsplots.available(ds):
            if key != 'wordlength':                 # in the Coefficients tab
                self.cb_plot.addItem(title, key)
        self.cb_plot.blockSignals(False)
        self.cb_plot.setCurrentIndex(0)
        self._show(0)

    def _show(self, idx):
        if self._ds is None or idx < 0:
            return
        key = self.cb_plot.itemData(idx)
        _draw_figure(self.fig, self.cv, key, self._ds)
        self.caption.setText(dsplots.CAPTIONS.get(key, ''))


class CoefficientsView(QWidget):
    """Coefficient format, pole radius, word length and every value."""
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self); v.setContentsMargins(4, 4, 4, 4)
        split = QSplitter(Qt.Vertical)
        self.text = QTextBrowser()
        self.text.setStyleSheet("QTextBrowser { background: #ffffff; color: #191919; }")
        self.fig, self.cv = _figure_canvas()
        split.addWidget(self.text); split.addWidget(self.cv)
        split.setStretchFactor(0, 3); split.setStretchFactor(1, 2)
        split.setSizes([520, 300])
        v.addWidget(split)

    def clear(self):
        self.text.clear(); self.fig.clf(); self.cv.draw()

    def show_datasheet(self, ds):
        self.text.setHtml(coefficients_html(ds))
        if not _draw_figure(self.fig, self.cv, 'wordlength', ds):
            self.cv.draw()


class DatasheetView(QWidget):
    """The datasheet tables; its figures and coefficients live in the
    companion views (self.plots, self.coefs), shown as separate tabs."""
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self); v.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        self.lbl = QLabel("Design a filter, then press Datasheet.")
        self.lbl.setStyleSheet("font-size: 13px; font-weight: 600;")
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.bar.setVisible(False)
        self.btn_cancel = QPushButton("Cancel"); self.btn_cancel.setVisible(False)
        top.addWidget(self.lbl, stretch=1); top.addWidget(self.bar, stretch=1)
        top.addWidget(self.btn_cancel)
        v.addLayout(top)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        self.text.setStyleSheet("QTextBrowser { background: #ffffff; color: #191919; }")
        v.addWidget(self.text, stretch=1)
        self.plots = DatasheetPlots()
        self.coefs = CoefficientsView()
        self._ds = None

    def clear(self, msg="No datasheet yet: press Datasheet."):
        self._ds = None
        self.lbl.setText(msg); self.lbl.setStyleSheet("font-size: 13px; font-weight: 600;")
        self.text.clear(); self.plots.clear(); self.coefs.clear()

    def busy(self, on, frac=0.0, text=""):
        self.bar.setVisible(on); self.btn_cancel.setVisible(on)
        if on:
            self.bar.setValue(int(1000 * frac)); self.bar.setFormat(text)
            self.bar.setTextVisible(True)

    def show_result(self, design, impl, res, project):
        ds = res['datasheet']
        self._ds = ds
        n = len(ds.critical)
        self.lbl.setText((f"{n} critical defect{'s' if n != 1 else ''}" if n else
                          "Datasheet") + f"   ·   {ds.label}   ·   design {res['hash']}")
        self.lbl.setStyleSheet("font-size: 13px; font-weight: 700;"
                               + (f" color: {RED};" if n else ""))
        self.text.setHtml(datasheet_html(ds, project, res['hash']))
        self.plots.show_datasheet(ds)
        self.coefs.show_datasheet(ds)


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — DC Blocker
# ═══════════════════════════════════════════════════════════════════════════

_DCB_TYPES = [
    "IIR allpass  (Butterworth HP, odd N)",
    "Shift-only  (r = 1 − 2⁻ᵏ, no multiplier)",
    "Moving average  (linear phase)",
    "Multirate  (decimate · LP · interpolate)",
]


class DCBlockerPanel(QWidget):
    designed = Signal(object)   # dict: design, impl, project, fmt, ef, res, code, log_x
    action = Signal(str)        # 'analyze' / 'export' / 'report'

    def __init__(self):
        super().__init__()
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner  = QWidget()
        lay    = QVBoxLayout(inner); lay.setSpacing(10)
        sl = QVBoxLayout(self); sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(scroll); scroll.setWidget(inner)
        self._code = ""

        grp = QGroupBox("DC Blocker")
        form = QFormLayout(grp); form.setSpacing(8)
        self._form = form

        self.cb_type = QComboBox()
        self.cb_type.addItems(_DCB_TYPES)
        form.addRow("Structure:", self.cb_type)

        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e9); self.sp_fs.setValue(1000); self.sp_fs.setSuffix(" Hz")
        form.addRow("Fs:", self.sp_fs)

        self.sp_fc = QDoubleSpinBox()
        self.sp_fc.setDecimals(4)
        self.sp_fc.setRange(0.0001, 1e8); self.sp_fc.setValue(0.5); self.sp_fc.setSuffix(" Hz")
        self.sp_fc.setToolTip("−3 dB frequency of the blocker")
        form.addRow("f_c (−3 dB):", self.sp_fc)

        # allpass / multirate LP: odd order
        self.sp_order = QSpinBox()
        self.sp_order.setRange(1, 15); self.sp_order.setSingleStep(2); self.sp_order.setValue(1)
        self.sp_order.setToolTip("Odd Butterworth order N: 6·N dB/octave")
        form.addRow("Order N (odd):", self.sp_order)

        # shift-only
        self.sp_k = QSpinBox()
        self.sp_k.setRange(0, 30); self.sp_k.setValue(0)
        self.sp_k.setSpecialValueText("auto (from f_c)")
        form.addRow("Shift k:", self.sp_k)

        # moving average
        self.sp_M = QSpinBox()
        self.sp_M.setRange(2, 1 << 20); self.sp_M.setValue(20)
        self.sp_M.setToolTip("Average length. M = fs / f_grid passes the grid "
                             "frequency and all harmonics with gain exactly 1.")
        form.addRow("Length M:", self.sp_M)
        self.sp_K = QSpinBox()
        self.sp_K.setRange(1, 4); self.sp_K.setValue(2)
        self.sp_K.setToolTip("Cascaded averages. K(M−1) must be even.")
        form.addRow("Cascade K:", self.sp_K)

        # multirate
        self.sp_stages = QSpinBox()
        self.sp_stages.setRange(0, DCBMultirate.MAX_STAGES); self.sp_stages.setValue(0)
        self.sp_stages.setSpecialValueText("auto")
        self.sp_stages.setToolTip("Number of ↓2 half-band stages S (decimation 2^S)")
        form.addRow("Stages S:", self.sp_stages)
        self.sp_rej = QDoubleSpinBox()
        self.sp_rej.setRange(20, 160); self.sp_rej.setValue(80); self.sp_rej.setSuffix(" dB")
        self.sp_rej.setToolTip("Half-band attenuation, and alias target for auto S")
        form.addRow("Alias rejection:", self.sp_rej)

        self.lbl_info = QLabel("")
        self.lbl_info.setStyleSheet("color: gray; font-size: 10px;")
        self.lbl_info.setWordWrap(True)
        form.addRow(self.lbl_info)
        lay.addWidget(grp)

        self.impl_box = ImplBox()
        lay.addWidget(self.impl_box)

        grp3 = QGroupBox("Display")
        dl = QVBoxLayout(grp3)
        self.chk_log = QCheckBox("Log frequency axis"); self.chk_log.setChecked(True)
        dl.addWidget(self.chk_log)
        lay.addWidget(grp3)
        lay.addStretch()

        sl.addWidget(_action_buttons(self, "⚡  Design DC Blocker"))   # always visible

        self.cb_type.currentIndexChanged.connect(self._type_changed)
        for w in (self.sp_fs, self.sp_fc, self.sp_k, self.sp_M, self.sp_K):
            w.valueChanged.connect(self._update_info)
        self._type_changed(0)

    def _set_row(self, widget, visible):
        self._form.setRowVisible(widget, visible)

    def _type_changed(self, idx):
        self._set_row(self.sp_fc, idx in (0, 1, 3))
        self._set_row(self.sp_order, idx in (0, 3))
        self._set_row(self.sp_k, idx == 1)
        self._set_row(self.sp_M, idx == 2)
        self._set_row(self.sp_K, idx == 2)
        self._set_row(self.sp_stages, idx == 3)
        self._set_row(self.sp_rej, idx == 3)
        if idx == 3 and self.sp_order.value() == 1:
            self.sp_order.setValue(3)          # N=1 cannot reject aliases well
        self._update_info()

    def _update_info(self, *_):
        idx, fs = self.cb_type.currentIndex(), self.sp_fs.value()
        txt = ""
        if idx == 1:
            k = self.sp_k.value()
            if not k:
                try:
                    k = DCBShift(fs, f_c=self.sp_fc.value()).k
                except ValueError:
                    k = 0
            if k:
                txt = (f"k = {k}  →  f_c = {DCBShift.fc_for_k(fs, k):.6g} Hz,  "
                       f"time constant 2^k = {2**k} samples")
        elif idx == 2:
            M, K = self.sp_M.value(), self.sp_K.value()
            txt = f"fs/M = {fs/M:.6g} Hz  (gain exactly 1 at its multiples)"
            if (K * (M - 1)) % 2:
                txt += "\nK(M−1) is odd: use an even K or an odd M"
            else:
                D = K * (M - 1) // 2
                f3 = DCBMovingAverage(fs, M, K).f3db()
                txt += (f"\n−3 dB ≈ {f3:.4g} Hz,  delay D = {D} samples "
                        f"= {1e3*D/fs:.4g} ms")
        elif idx == 0:
            txt = "N = 1 is the classic blocker (1+r)/2·(1−z⁻¹)/(1−r·z⁻¹)"
        self.lbl_info.setText(txt)
        self.lbl_info.setVisible(bool(txt))

    def _make_design(self):
        idx, fs, fc = self.cb_type.currentIndex(), self.sp_fs.value(), self.sp_fc.value()
        n = self.sp_order.value()
        if n % 2 == 0:
            n += 1
            self.sp_order.setValue(n)
        if idx == 0:
            return DCBAllpass(fs, fc, order=n)
        if idx == 1:
            k = self.sp_k.value() or None
            return DCBShift(fs, f_c=None if k else fc, k=k)
        if idx == 2:
            return DCBMovingAverage(fs, self.sp_M.value(), K=self.sp_K.value())
        return DCBMultirate(fs, fc, lp_order=n, stages=self.sp_stages.value() or None,
                            rejection_db=self.sp_rej.value())

    def _design(self):
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            d = self._make_design()
            r = _design_result(d, self.impl_box)
        except Exception as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Design error", str(e))
            return
        QGuiApplication.restoreOverrideCursor()
        for b in (self.btn_analyze, self.btn_export, self.btn_report):
            b.setEnabled(True)
        r['log_x'] = self.chk_log.isChecked()
        self.designed.emit(r)

    def set_project(self, p):
        """Fill the form from a project and design it."""
        sp = p.spec
        idx = ['DCBAllpass', 'DCBShift', 'DCBMovingAverage', 'DCBMultirate'].index(sp['type'])
        self.cb_type.setCurrentIndex(idx)
        self.sp_fs.setValue(sp['fs'])
        if 'f_c' in sp and sp['f_c']:
            self.sp_fc.setValue(sp['f_c'])
        if idx == 0:
            self.sp_order.setValue(sp['order'])
        elif idx == 1:
            self.sp_k.setValue(sp['k'])
        elif idx == 2:
            self.sp_M.setValue(sp['M']); self.sp_K.setValue(sp['K'])
        else:
            self.sp_order.setValue(sp['lp_order']); self.sp_stages.setValue(sp['stages'])
            self.sp_rej.setValue(sp['rejection_db'])
        self.impl_box.set_project(p)
        self._design()


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — LP / HP pair at any cutoff
# ═══════════════════════════════════════════════════════════════════════════

_LPHP_KINDS = [("Elliptic  (symmetric)", "ellip"), ("Butterworth", "butter")]


class LPHPPanel(QWidget):
    designed = Signal(object)   # dict: design, impl, project, fmt, ef, res, code, show_*, log_x
    action = Signal(str)

    def __init__(self):
        super().__init__()
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner  = QWidget()
        lay    = QVBoxLayout(inner); lay.setSpacing(10)
        sl = QVBoxLayout(self); sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(scroll); scroll.setWidget(inner)
        self._code = ""

        grp = QGroupBox("Low-pass / High-pass")
        form = QFormLayout(grp); form.setSpacing(8)
        self._form = form

        self.cb_kind = QComboBox()
        self.cb_kind.addItems([k for k, _ in _LPHP_KINDS])
        form.addRow("Approximation:", self.cb_kind)

        self.cb_mode = QComboBox()
        self.cb_mode.addItems(["Order + f_c", "Band edges (auto order)"])
        form.addRow("Design by:", self.cb_mode)

        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e9); self.sp_fs.setValue(48000); self.sp_fs.setSuffix(" Hz")
        form.addRow("Fs:", self.sp_fs)

        self.sp_fc = QDoubleSpinBox()
        self.sp_fc.setDecimals(4)
        self.sp_fc.setRange(0.0001, 1e8); self.sp_fc.setValue(1000); self.sp_fc.setSuffix(" Hz")
        self.sp_fc.setToolTip("−3 dB frequency of both outputs")
        form.addRow("f_c (−3 dB):", self.sp_fc)

        self.sp_n = QSpinBox()
        self.sp_n.setRange(1, 41); self.sp_n.setSingleStep(2); self.sp_n.setValue(5)
        self.sp_n.setToolTip("Odd order: even orders do not split into two real allpass branches")
        form.addRow("Order N (odd):", self.sp_n)

        self.sp_fpass = QDoubleSpinBox()
        self.sp_fpass.setDecimals(4)
        self.sp_fpass.setRange(0.0001, 1e8); self.sp_fpass.setValue(900); self.sp_fpass.setSuffix(" Hz")
        self.sp_fpass.setToolTip("LP passband edge = HP stopband edge")
        form.addRow("f_pass (LP):", self.sp_fpass)

        self.sp_fstop = QDoubleSpinBox()
        self.sp_fstop.setDecimals(4)
        self.sp_fstop.setRange(0.0001, 1e8); self.sp_fstop.setValue(1100); self.sp_fstop.setSuffix(" Hz")
        self.sp_fstop.setToolTip("LP stopband edge = HP passband edge")
        form.addRow("f_stop (LP):", self.sp_fstop)

        self.sp_att = QDoubleSpinBox()
        self.sp_att.setRange(10, 200); self.sp_att.setValue(70); self.sp_att.setSuffix(" dB")
        self.sp_att.setToolTip("Stopband attenuation of both outputs")
        form.addRow("Attenuation:", self.sp_att)

        note = QLabel("H_LP = (A0 + A1)/2,  H_HP = (A0 − A1)/2,  |H_LP|² + |H_HP|² = 1.\n"
                      "Both outputs reach the attenuation; the passband ripple "
                      "follows from it.")
        note.setStyleSheet("color: gray; font-size: 10px;")
        note.setWordWrap(True)
        form.addRow(note)
        lay.addWidget(grp)

        self.impl_box = ImplBox()
        lay.addWidget(self.impl_box)

        grp3 = QGroupBox("Display")
        dl = QVBoxLayout(grp3)
        self.chk_lp = QCheckBox("Show LP"); self.chk_lp.setChecked(True)
        self.chk_hp = QCheckBox("Show HP"); self.chk_hp.setChecked(True)
        self.chk_ps = QCheckBox("Show power sum  |H_LP|² + |H_HP|²")
        self.chk_log = QCheckBox("Log frequency axis")
        for w in (self.chk_lp, self.chk_hp, self.chk_ps, self.chk_log):
            dl.addWidget(w)
        lay.addWidget(grp3)
        lay.addStretch()

        sl.addWidget(_action_buttons(self, "⚡  Design LP / HP"))

        self.cb_mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed(0)

    def _mode_changed(self, idx):
        by_order = idx == 0
        for w in (self.sp_fc, self.sp_n):
            self._form.setRowVisible(w, by_order)
        for w in (self.sp_fpass, self.sp_fstop):
            self._form.setRowVisible(w, not by_order)

    def _design(self):
        kind = _LPHP_KINDS[self.cb_kind.currentIndex()][1]
        fs, att = self.sp_fs.value(), self.sp_att.value()
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if self.cb_mode.currentIndex() == 0:
                n = self.sp_n.value()
                if n % 2 == 0:
                    n += 1
                    self.sp_n.setValue(n)
                d = AllpassLPHP(fs, self.sp_fc.value(), n, kind, att)
            else:
                d = AllpassLPHP.from_spec(fs, self.sp_fpass.value(), self.sp_fstop.value(),
                                          att, kind)
            r = _design_result(d, self.impl_box)
        except Exception as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Design error", str(e))
            return
        QGuiApplication.restoreOverrideCursor()
        for b in (self.btn_analyze, self.btn_export, self.btn_report):
            b.setEnabled(True)
        r.update(show_lp=self.chk_lp.isChecked(), show_hp=self.chk_hp.isChecked(),
                 show_ps=self.chk_ps.isChecked(), log_x=self.chk_log.isChecked())
        self.designed.emit(r)

    def set_project(self, p):
        sp = p.spec
        self.cb_kind.setCurrentIndex([k for _, k in _LPHP_KINDS].index(sp['kind']))
        self.cb_mode.setCurrentIndex(0)
        self.sp_fs.setValue(sp['fs'])
        self.sp_fc.setValue(sp['f_c'])
        self.sp_n.setValue(sp['order'])
        self.sp_att.setValue(sp['attenuation_db'])
        self.impl_box.set_project(p)
        self._design()


# ═══════════════════════════════════════════════════════════════════════════
# Right top — Plot panel
# ═══════════════════════════════════════════════════════════════════════════

class PlotPanel(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)

        # Magnitude tab
        self.cv_mag = Canvas(nrows=1)
        self.tb_mag = NavigationToolbar2QT(self.cv_mag, self)
        w1 = QWidget(); v1 = QVBoxLayout(w1); v1.addWidget(self.tb_mag); v1.addWidget(self.cv_mag)
        self.tabs.addTab(w1, "Magnitude")

        # Phase tab
        self.cv_ph = Canvas(nrows=1)
        self.tb_ph = NavigationToolbar2QT(self.cv_ph, self)
        w2 = QWidget(); v2 = QVBoxLayout(w2); v2.addWidget(self.tb_ph); v2.addWidget(self.cv_ph)
        self.tabs.addTab(w2, "Phase")

        # Group delay tab
        self.cv_gd = Canvas(nrows=1)
        self.tb_gd = NavigationToolbar2QT(self.cv_gd, self)
        w3 = QWidget(); v3 = QVBoxLayout(w3); v3.addWidget(self.tb_gd); v3.addWidget(self.cv_gd)
        self.tabs.addTab(w3, "Group Delay")

        # Step response tab (DC blocker only)
        self.cv_step = Canvas(nrows=2, figsize=(8, 5))
        self.tb_step = NavigationToolbar2QT(self.cv_step, self)
        w4 = QWidget(); v4 = QVBoxLayout(w4); v4.addWidget(self.tb_step); v4.addWidget(self.cv_step)
        self._step_idx = self.tabs.addTab(w4, "Step Response")
        self.tabs.setTabVisible(self._step_idx, False)

        # Datasheet tab (DC blocker, LP / HP)
        self.sheet = DatasheetView()
        self._sheet_idx = self.tabs.addTab(self.sheet, "Datasheet")
        self._dsplot_idx = self.tabs.addTab(self.sheet.plots, "Datasheet plots")
        self._coef_idx = self.tabs.addTab(self.sheet.coefs, "Coefficients")
        for i in (self._sheet_idx, self._dsplot_idx, self._coef_idx):
            self.tabs.setTabVisible(i, False)

    def _show_step(self, visible):
        self.tabs.setTabVisible(self._step_idx, visible)
        for i in (self._sheet_idx, self._dsplot_idx, self._coef_idx):
            self.tabs.setTabVisible(i, visible)

    def _freqz(self, b, a, fs, n=8192):
        w, h = freqz(b, a, worN=n)
        return w * fs / (2 * np.pi), h

    @staticmethod
    def _mag_ylim(ax, top=5):
        """Lower y-limit from plotted data, ignoring numerical noise at zeros."""
        mins = []
        for line in ax.get_lines():
            yd = np.asarray(line.get_ydata(), dtype=float)
            yd = yd[np.isfinite(yd) & (yd > -200)]
            if len(yd):
                mins.append(float(yd.min()))
        if not mins:
            return -80, top
        floor = np.floor((min(mins) - 10) / 10) * 10   # round down, add margin
        floor = float(np.clip(floor, -200, -20))
        return floor, top

    def plot_single(self, filt, fs, show_branches=True):
        """Plot LowPass, HighPass, or Hilbert."""
        self._show_step(False)
        self.cv_mag.clear(); self.cv_ph.clear(); self.cv_gd.clear()
        ax_m = self.cv_mag.axs[0]
        ax_p = self.cv_ph.axs[0]
        ax_g = self.cv_gd.axs[0]

        is_hilbert     = isinstance(filt, Hilbert)
        is_qbs         = isinstance(filt, QuarterBandBS)

        if is_hilbert:
            fi, fq = filt.get_transfer_function()
            pairs = [(fi, "I branch", C_COMBINED), (fq, "Q branch", C_BRANCH_Y)]
        elif is_qbs:
            tf = filt.get_transfer_function()
            pairs = [(tf, "Combined (BS)", C_COMBINED)]
            if show_branches:
                tf_lp = filt._lp.get_transfer_function()
                tf_hp = filt._hp.get_transfer_function()
                pairs += [(tf_lp, "LP narrow (≈fs/8)", C_BRANCH_X),
                          (tf_hp, "HP wide (≈fs/4)", C_BRANCH_Y)]
        else:
            tf  = filt.get_transfer_function()
            pairs = [(tf, "Combined", C_COMBINED)]
            if show_branches:
                pairs += [
                    (filt.bi.get_transfer_function(), "Branch X", C_BRANCH_X),
                    (filt.by.get_transfer_function(), "Branch Y", C_BRANCH_Y),
                ]

        for f_obj, lbl, col in pairs:
            freqs, h = self._freqz(f_obj.b, f_obj.a, fs)
            mag_db   = 20 * np.log10(np.abs(h) + 1e-12)
            lw = 2.0 if "Combined" in lbl or "branch" in lbl else 1.2
            ls = "-" if "Combined" in lbl or "branch" in lbl else "--"
            ax_m.plot(freqs, mag_db, color=col, lw=lw, ls=ls, label=lbl)
            ax_p.plot(freqs, np.degrees(np.unwrap(np.angle(h))), color=col, lw=lw, ls=ls, label=lbl)
            _, gd = sp_gd((f_obj.b, f_obj.a), w=8192)
            gd_f  = np.linspace(0, fs / 2, 8192)
            ax_g.plot(gd_f, gd, color=col, lw=lw, ls=ls, label=lbl)

        title = f"{type(filt).__name__}   fs={fs:.0f} Hz"
        for ax, ylabel in [(ax_m, "Magnitude [dB]"), (ax_p, "Phase [°]"), (ax_g, "Group delay [samples]")]:
            ax.set_title(title, pad=6)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel(ylabel)
            if ax.get_legend_handles_labels()[1]:
                ax.legend()
            ax.set_xlim(0, fs / 2)
        ax_m.set_ylim(*self._mag_ylim(ax_m))

        for cv in (self.cv_mag, self.cv_ph, self.cv_gd):
            cv.fig.tight_layout(pad=1.8)
            cv.draw()

    def plot_crossover(self, pair, fs, show_lp=True, show_hp=True,
                       show_allpass=False, show_power_sum=False):
        """Plot CrossoverPair: LP, HP, optional A(z) branch and power sum."""
        self._show_step(False)
        self.cv_mag.clear(); self.cv_ph.clear(); self.cv_gd.clear()
        ax_m = self.cv_mag.axs[0]
        ax_p = self.cv_ph.axs[0]
        ax_g = self.cv_gd.axs[0]

        lp_tf, hp_tf = pair.get_transfer_functions()
        a0_tf, a1_tf = pair.get_branch_tfs()
        fc_str = f"  fc={pair.f_c:.1f} Hz" if pair.f_c else ""
        title  = f"Butterworth crossover{fc_str}  N={pair.order}  fs={fs:.0f} Hz"

        specs = []
        if show_lp:
            specs.append((lp_tf, "LP", C_BRANCH_X, 2.0, "-"))
        if show_hp:
            specs.append((hp_tf, "HP", C_BRANCH_Y, 2.0, "-"))
        if show_allpass:
            specs.append((a0_tf, "A0(z)", ORANGE, 1.2, "--"))
            if pair.branch1:
                specs.append((a1_tf, "A1(z)", PURPLE, 1.2, "--"))

        for tf, lbl, col, lw, ls in specs:
            freqs, h = self._freqz(tf.b, tf.a, fs)
            ax_m.plot(freqs, 20*np.log10(np.abs(h)+1e-12),
                      color=col, lw=lw, ls=ls, label=lbl)
            ax_p.plot(freqs, np.degrees(np.unwrap(np.angle(h))),
                      color=col, lw=lw, ls=ls, label=lbl)
            _, gd = sp_gd((tf.b, tf.a), w=8192)
            gd_f  = np.linspace(0, fs/2, 8192)
            ax_g.plot(gd_f, gd, color=col, lw=lw, ls=ls, label=lbl)

        if show_power_sum and show_lp and show_hp:
            freqs, h_lp = self._freqz(lp_tf.b, lp_tf.a, fs)
            _,     h_hp = self._freqz(hp_tf.b, hp_tf.a, fs)
            ps_db = 10*np.log10(np.abs(h_lp)**2 + np.abs(h_hp)**2 + 1e-30)
            ax_m.plot(freqs, ps_db, color=GREEN, lw=1.2, ls=':', label="|LP|²+|HP|²")

        if pair.f_c:
            for ax in (ax_m, ax_p, ax_g):
                ax.axvline(pair.f_c, color=ACCENT, ls=':', lw=1.0, alpha=0.6,
                           label=f"fc={pair.f_c:.1f} Hz")

        for ax, ylabel in [
            (ax_m, "Magnitude [dB]"),
            (ax_p, "Phase [\xb0]"),
            (ax_g, "Group delay [samples]"),
        ]:
            ax.set_title(title, pad=6)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel(ylabel)
            if ax.get_legend_handles_labels()[1]:
                ax.legend(fontsize=9)
            ax.set_xlim(0, fs/2)
        ax_m.set_ylim(*self._mag_ylim(ax_m))

        for cv in (self.cv_mag, self.cv_ph, self.cv_gd):
            cv.fig.tight_layout(pad=1.8); cv.draw()

    def plot_explorer(self, branches, fs, show_x=True, show_y=True):
        """Plot AllpassBranches: combined + optional branch overlays."""
        self._show_step(False)
        self.cv_mag.clear(); self.cv_ph.clear(); self.cv_gd.clear()
        ax_m = self.cv_mag.axs[0]
        ax_p = self.cv_ph.axs[0]
        ax_g = self.cv_gd.axs[0]

        tf    = branches.get_transfer_function()
        k_str = f"  k={branches.k}" if branches.mode in ('sum_delay', 'diff_delay') else ""
        title = f"AP Explorer  [{branches.mode}{k_str}]  fs={fs:.0f} Hz"

        freqs, h = self._freqz(tf.b, tf.a, fs)
        gd_f     = np.linspace(0, fs/2, 8192)
        _, gd    = sp_gd((tf.b, tf.a), w=8192)

        ax_m.plot(freqs, 20*np.log10(np.abs(h)+1e-12),
                  color=C_COMBINED, lw=2.0, label="Combined")
        ax_p.plot(freqs, np.degrees(np.unwrap(np.angle(h))),
                  color=C_COMBINED, lw=2.0, label="Combined")
        ax_g.plot(gd_f, gd, color=C_GD, lw=2.0, label="Combined GD")

        branch_specs = []
        if show_x and branches.x_sections:
            branch_specs.append((branches.get_allpass_x(), "Ax", C_BRANCH_X))
        if show_y and branches.y_sections and branches.mode != 'x_only':
            branch_specs.append((branches.get_allpass_y(), "Ay", C_BRANCH_Y))

        for btf, lbl, col in branch_specs:
            freqs_b, h_b = self._freqz(btf.b, btf.a, fs)
            _, gd_b = sp_gd((btf.b, btf.a), w=8192)
            ax_m.plot(freqs_b, 20*np.log10(np.abs(h_b)+1e-12),
                      color=col, lw=1.2, ls='--', label=f"{lbl} |H|")
            ax_p.plot(freqs_b, np.degrees(np.unwrap(np.angle(h_b))),
                      color=col, lw=1.2, ls='--', label=f"{lbl} phase")
            ax_g.plot(gd_f, gd_b, color=col, lw=1.2, ls='--', label=f"{lbl} GD")

        for ax, ylabel in [
            (ax_m, "Magnitude [dB]"),
            (ax_p, "Phase [\xb0]"),
            (ax_g, "Group delay [samples]"),
        ]:
            ax.set_title(title, pad=6)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel(ylabel)
            if ax.get_legend_handles_labels()[1]:
                ax.legend(fontsize=9)
            ax.set_xlim(0, fs/2)
        ax_m.set_ylim(*self._mag_ylim(ax_m))

        for cv in (self.cv_mag, self.cv_ph, self.cv_gd):
            cv.fig.tight_layout(pad=1.8); cv.draw()

    def plot_chain(self, chain):
        """Plot cascade magnitude, phase, and group delay."""
        self._show_step(False)
        self.cv_mag.clear(); self.cv_ph.clear(); self.cv_gd.clear()
        ax_m = self.cv_mag.axs[0]
        ax_p = self.cv_ph.axs[0]
        ax_g = self.cv_gd.axs[0]

        colors = [ACCENT, GREEN, ORANGE, PURPLE, RED]
        n_pts  = 8192
        common = np.linspace(0, chain.fs / 2, n_pts)
        cascade_db = np.zeros(n_pts)
        cascade_ph = np.zeros(n_pts)   # accumulated unwrapped phase [rad]
        cascade_gd = np.zeros(n_pts)   # accumulated group delay [input samples]

        title = (f"DecimatorChain  {chain.fs:.0f}→{chain.output_fs:.0f} Hz  "
                 f"\xd7{chain.fs / chain.output_fs:g} decimation")

        for i, stage in enumerate(chain.stages):
            col   = colors[i % len(colors)]
            tf    = stage.get_transfer_function()
            valid = common <= stage.output_fs
            w_s   = 2 * np.pi * common[valid] / stage.input_fs
            _, h  = freqz(tf.b, tf.a, worN=w_s)
            cascade_db[valid] += 20 * np.log10(np.abs(h) + 1e-12)
            cascade_ph[valid] += np.unwrap(np.angle(h))
            # GD in stage's own samples × 2^i converts to input samples
            _, gd_i = sp_gd((tf.b, tf.a), w=w_s)
            cascade_gd[valid] += gd_i * (2 ** i)
            ax_m.plot(
                common[valid], 20 * np.log10(np.abs(h) + 1e-12),
                "--", color=col, lw=1.2, alpha=0.7,
                label=f"Stage {i} {stage.filter_type} "
                      f"{stage.input_fs:.0f}→{stage.output_fs:.0f} Hz"
            )

        # ── Magnitude ──────────────────────────────────────────────────
        ax_m.plot(common, cascade_db, color=C_COMBINED, lw=2.2, label="Cascade")
        ax_m.axvline(chain.output_fs, color=ORANGE, ls=":", lw=1.2,
                     label=f"out Nyquist {chain.output_fs:.1f} Hz")
        ax_m.set_title(title, color=TEXT, pad=6)
        ax_m.set_xlabel("Frequency [Hz]", color=TEXT)
        ax_m.set_ylabel("Magnitude [dB]", color=TEXT)
        ax_m.set_ylim(*self._mag_ylim(ax_m))
        ax_m.set_xlim(0, chain.fs / 2)
        if ax_m.get_legend_handles_labels()[1]:
            ax_m.legend(fontsize=9)

        # ── Phase ───────────────────────────────────────────────────────
        out_mask = common <= chain.output_fs
        f_out    = common[out_mask]
        ph_out   = np.unwrap(cascade_ph[out_mask])
        ax_p.plot(f_out, np.degrees(ph_out), color=C_PHASE, lw=2.0)
        ax_p.axvline(chain.output_fs, color=ORANGE, ls=":", lw=1.2,
                     label=f"out Nyquist {chain.output_fs:.1f} Hz")
        ax_p.set_title(title, color=TEXT, pad=6)
        ax_p.set_xlabel("Frequency [Hz]", color=TEXT)
        ax_p.set_ylabel("Phase [\xb0]", color=TEXT)
        ax_p.set_xlim(0, chain.fs / 2)
        ax_p.legend(fontsize=9)

        # ── Group delay (in input samples) ──────────────────────────────
        ax_g.plot(f_out, cascade_gd[out_mask], color=C_GD, lw=2.0)
        ax_g.axvline(chain.output_fs, color=ORANGE, ls=":", lw=1.2,
                     label=f"out Nyquist {chain.output_fs:.1f} Hz")
        ax_g.set_title(title, color=TEXT, pad=6)
        ax_g.set_xlabel("Frequency [Hz]", color=TEXT)
        ax_g.set_ylabel("Group delay [input samples]", color=TEXT)
        ax_g.set_xlim(0, chain.fs / 2)
        ax_g.legend(fontsize=9)

        for cv in (self.cv_mag, self.cv_ph, self.cv_gd):
            cv.fig.tight_layout(pad=1.8)
            cv.draw()

    def plot_lphp(self, r):
        """Plot an AllpassLPHP pair: LP/HP (ideal + quantised) and step responses."""
        d, fmt, ef, res, imp = r['design'], r['fmt'], r['ef'], r['res'], r['impl']
        fs = d.fs
        self._show_step(True)
        self.cv_mag.clear(); self.cv_ph.clear(); self.cv_gd.clear()
        ax_m, ax_p, ax_g = self.cv_mag.axs[0], self.cv_ph.axs[0], self.cv_gd.axs[0]
        if r['log_x']:
            f = np.geomspace(max(fs * 1e-6, d.f_c / 1000), fs / 2, 16384)
        else:
            f = np.linspace(0, fs / 2, 16384)
        w = 2 * np.pi * f / fs

        sets = [('float64', '', 2.0, '-')]
        if fmt != 'float64':
            sets.append((imp, f" {imp.datapath if imp.fixed else fmt}", 1.2, '--'))
        gds = []
        for cfmt, suffix, lw, ls in sets:
            lp, hp = d.freq_response(f, cfmt)
            for show, h, lbl, col in ((r['show_lp'], lp, "LP", C_BRANCH_X),
                                      (r['show_hp'], hp, "HP", C_BRANCH_Y)):
                if not show:
                    continue
                ph, gd = phase_and_delay(h, w)
                gds.append(gd)
                ax_m.plot(f, 20 * np.log10(np.abs(h) + 1e-12), color=col, lw=lw, ls=ls,
                          label=lbl + suffix)
                ax_p.plot(f, np.degrees(ph), color=col, lw=lw, ls=ls, label=lbl + suffix)
                ax_g.plot(f, gd, color=col, lw=lw, ls=ls, label=lbl + suffix)
            if r['show_ps'] and not suffix:
                ax_m.plot(f, 10 * np.log10(np.abs(lp) ** 2 + np.abs(hp) ** 2 + 1e-30),
                          color=GREEN, lw=1.2, ls=':', label="|LP|²+|HP|²")
        for ax in (ax_m, ax_p, ax_g):
            ax.axvline(d.f_c, color=ACCENT, ls=':', lw=1.0, label=f"f_c {d.f_c:.4g} Hz")
        for edge in (d.f_pass, d.f_stop):
            ax_m.axvline(edge, color=MUTED, ls='--', lw=0.8)
        ax_m.axhline(-d.attenuation_db, color=MUTED, ls='--', lw=0.8)

        kname = "Elliptic" if d.kind == 'ellip' else "Butterworth"
        title = f"{kname} LP/HP  N={d.order}  f_c={d.f_c:.4g} Hz  fs={fs:g} Hz"
        for ax, ylabel in [(ax_m, "Magnitude [dB]"), (ax_p, "Phase [°]"),
                           (ax_g, "Group delay [samples]")]:
            ax.set_title(title, pad=6)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel(ylabel)
            if r['log_x']:
                ax.set_xscale('log')
            ax.set_xlim(f[0], f[-1])
            ax.legend(fontsize=9)
        ax_m.set_ylim(max(-200, -d.attenuation_db - 30), 5)
        if gds:
            ax_g.set_ylim(*robust_ylim(np.concatenate(gds)))

        self.cv_step.clear()
        ax_s, ax_e = self.cv_step.axs
        t = np.arange(res['n']) / fs
        unit = res['unit']
        ax_s.plot(t, res['x'], color=MUTED, lw=1.0, ls='--', label="input step")
        err_txt = []
        for key, lbl, col in (('lp', "LP", C_BRANCH_X), ('hp', "HP", C_BRANCH_Y)):
            ax_s.plot(t, res[key + '_ref'], color=col, lw=1.8, label=f"{lbl} ideal")
            if fmt != 'float64':
                ax_s.plot(t, res[key + '_impl'], color=col, lw=1.0, ls='--',
                          label=f"{lbl} {r['label']}")
            e = res[key + '_impl'] - res[key + '_ref']
            ax_e.plot(t, e / (_dcb_lsb(fmt) if unit else 1.0), color=col, lw=1.0, label=lbl)
            err_txt.append(f"{lbl} DC {res[key + '_dc_err']:+.3g} RMS {res[key + '_rms']:.3g}")
        ax_s.set_title(f"{title}   — step of {res['x'][0]:g}", pad=6)
        ax_s.set_ylabel("Output")
        ax_s.legend(fontsize=9)
        ax_e.axvspan(t[3 * res['n'] // 4], t[-1], color=MUTED, alpha=0.15)
        ax_e.set_title(f"Implementation − ideal, last quarter{' [' + unit + ']' if unit else ''}:  "
                       + "  ·  ".join(err_txt), pad=6, fontsize=10)
        ax_e.set_ylabel(f"Error [{unit or 'abs'}]")
        ax_e.set_xlabel("Time [s]")
        ax_e.legend(fontsize=9)
        for ax in (ax_s, ax_e):
            ax.set_xlim(t[0], t[-1])

        for cv in (self.cv_mag, self.cv_ph, self.cv_gd, self.cv_step):
            cv.fig.tight_layout(pad=1.8)
            cv.draw()

    def plot_dcblocker(self, r):
        """Plot a DC blocker: response (ideal + quantised) and step response."""
        d, fmt, ef, res, log_x = r['design'], r['fmt'], r['ef'], r['res'], r['log_x']
        imp = r['impl']
        fs, D = d.fs, d.latency
        self._show_step(True)
        self.cv_mag.clear(); self.cv_ph.clear(); self.cv_gd.clear()
        ax_m, ax_p, ax_g = self.cv_mag.axs[0], self.cv_ph.axs[0], self.cv_gd.axs[0]

        f3 = d.f3db() or fs * 1e-3
        if log_x:
            f = np.geomspace(max(fs * 1e-7, f3 / 1000), fs / 2, 16384)
        else:
            f = np.linspace(fs / 2 / 16384, fs / 2, 16384)
        w = 2 * np.pi * f / fs

        curves = [('float64', "Ideal", C_COMBINED, 2.0, '-')]
        if fmt != 'float64' and d.kind in ('allpass', 'multirate'):   # quantised coefs
            curves.append((imp, f"{imp.datapath if imp.fixed else fmt} coefficients",
                           ORANGE, 1.3, '--'))
        gds = []
        for cfmt, lbl, col, lw, ls in curves:
            h = d.freq_response(f, cfmt)
            ph, gd = phase_and_delay(h, w, D)            # D-sample delay removed
            gds.append(gd)
            ax_m.plot(f, 20 * np.log10(np.abs(h) + 1e-12), color=col, lw=lw, ls=ls, label=lbl)
            ax_p.plot(f, np.degrees(ph), color=col, lw=lw, ls=ls, label=lbl)
            ax_g.plot(f, gd, color=col, lw=lw, ls=ls, label=lbl)
        for ax in (ax_m, ax_p, ax_g):
            ax.axvline(f3, color=GREEN, ls=':', lw=1.0, label=f"−3 dB  {f3:.4g} Hz")

        name = {'allpass': f"Allpass Butterworth HP  N={getattr(d, 'order', '')}",
                'shift': f"Shift-only  k={getattr(d, 'k', '')}",
                'ma': f"Moving average  M={getattr(d, 'M', '')} K={getattr(d, 'K', '')}",
                'multirate': f"Multirate  ÷{2 ** getattr(d, 'stages', 0)}  "
                             f"N={getattr(d, 'lp_order', '')}"}[d.kind]
        title = f"DC blocker — {name}   fs={fs:g} Hz"
        ph_lbl = f"Phase, {D}-sample delay removed [°]" if D else "Phase [°]"
        for ax, ylabel in [(ax_m, "Magnitude [dB]"), (ax_p, ph_lbl),
                           (ax_g, "Group delay [samples]")]:
            ax.set_title(title, pad=6)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel(ylabel)
            if log_x:
                ax.set_xscale('log')
            ax.set_xlim(f[0], f[-1])
            ax.legend(fontsize=9)
        ax_m.set_ylim(*self._mag_ylim(ax_m))
        ax_g.set_ylim(*robust_ylim(np.concatenate(gds)))

        # ── step response ─────────────────────────────────────────────
        self.cv_step.clear()
        ax_s, ax_e = self.cv_step.axs
        t = np.arange(res['n']) / fs
        ax_s.plot(t, res['x'], color=MUTED, lw=1.0, ls='--', label="input step")
        ax_s.plot(t, res['ref'], color=C_COMBINED, lw=1.8, label="ideal (float64)")
        if fmt != 'float64':
            ax_s.plot(t, res['impl'], color=ORANGE, lw=1.0, ls='--', label=r['label'])
        ax_s.set_title(f"{title}   — step of {res['x'][0]:g}", pad=6)
        ax_s.set_ylabel("Output")
        ax_s.legend(fontsize=9)
        err = res['impl'] - res['ref']
        unit = res['unit']
        if unit:
            err = err / _dcb_lsb(fmt)
        ax_e.plot(t, err, color=RED, lw=1.0)
        ax_e.axvspan(t[3 * res['n'] // 4], t[-1], color=MUTED, alpha=0.15,
                     label="measured: last quarter")
        ax_e.set_title(f"Implementation − ideal:  DC {res['dc_err']:+.4g} {unit}   "
                       f"RMS {res['rms']:.4g} {unit}"
                       + ("" if res['settled'] else "   (not settled: raise f_c)"),
                       pad=6)
        ax_e.set_ylabel(f"Error [{unit or 'abs'}]")
        ax_e.set_xlabel("Time [s]")
        ax_e.legend(fontsize=9)
        for ax in (ax_s, ax_e):
            ax.set_xlim(t[0], t[-1])

        for cv in (self.cv_mag, self.cv_ph, self.cv_gd, self.cv_step):
            cv.fig.tight_layout(pad=1.8)
            cv.draw()


# ═══════════════════════════════════════════════════════════════════════════
# Right bottom — Coefficient display
# ═══════════════════════════════════════════════════════════════════════════

class CoefPanel(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lbl = QLabel("Coefficients")
        lbl.setStyleSheet(f"color:{ACCENT}; font-weight:700; font-size:13px;")
        lay.addWidget(lbl)
        self.txt = QTextEdit()
        self.txt.setReadOnly(True)
        lay.addWidget(self.txt)

    def _arr(self, a):
        return np.array2string(np.asarray(a, dtype=float), precision=10,
                               separator=", ", max_line_width=72)

    def show_single(self, filt, fs):
        is_qbs         = isinstance(filt, QuarterBandBS)
        is_hilbert     = isinstance(filt, Hilbert)

        if is_qbs:
            # ── QuarterBandBS  H_LP(z²) ──────────────────────────────
            lines  = [f"QuarterBandBS   H_LP(z\u00b2)   fs={fs:.1f} Hz", "",
                      f"Stopband  \u2248 [{fs/8:.1f}\u2013{3*fs/8:.1f}] Hz  (Q2 + Q3)",
                      f"Passband: [0\u2013{fs/8:.1f}] \u222a [{3*fs/8:.1f}\u2013{fs/2:.1f}] Hz  (Q1 + Q4)",
                      f"Null:       exactly {fs/4:.1f} Hz  (\u2212\u221e dB)",
                      f"-3 dB:      {fs/8:.1f} Hz  and  {3*fs/8:.1f} Hz  (halfband identity)",
                      "",
                      "H_BS(z) = H_LP(z\u00b2)   \u2190 z\u2192z\u00b2 halves the LP cutoff,",
                      "                       making the response symmetric around fs/4",
                      ""]
            lines += ["# Underlying LP stage (half-band at fs/4):"]
            lines += [_ascii_tf(filt._lp, fs=fs), ""]
            lines += ["# " + "\u2500" * 55]
            lines += [f"coefs = {self._arr(filt.coefs)}", ""]
            tf = filt.get_transfer_function()
            lines += ["# H_BS = H_LP(z\u00b2)  combined b/a:",
                      f"b = {self._arr(tf.b)}", f"a = {self._arr(tf.a)}"]
        else:
            # ── ASCII TF (polyphase, 2nd-order sections) ─────────────
            lines = [_ascii_tf(filt, fs=fs), ""]
            lines += ["# " + "\u2500" * 55]
            lines += [f"branch_x_coefs = {self._arr(filt.branch_x_coefs)}"]
            lines += [f"branch_y_coefs = {self._arr(filt.branch_y_coefs)}", ""]
            if is_hilbert:
                fi, fq = filt.get_transfer_function()
                lines += ["# I-branch",
                          f"b_i = {self._arr(fi.b)}", f"a_i = {self._arr(fi.a)}", "",
                          "# Q-branch",
                          f"b_q = {self._arr(fq.b)}", f"a_q = {self._arr(fq.a)}"]
            else:
                tf = filt.get_transfer_function()
                lines += ["# Combined", f"b = {self._arr(tf.b)}", f"a = {self._arr(tf.a)}"]

        self.txt.setPlainText("\n".join(lines))

    @staticmethod
    def _ap_section_str(sec):
        """ASCII form of one allpass section given its denominator tail."""
        def term(c, z):                       # " + 0.5·z⁻¹" / " − 0.5·z⁻¹"
            return f" {'−' if c < 0 else '+'} {abs(c):.8f}{z}"
        if len(sec) == 1:
            (c1,) = sec
            return f"({c1:.8f} + z⁻¹) / (1{term(c1, '·z⁻¹')})"
        c1, c2 = sec
        return (f"({c2:.8f}{term(c1, '·z⁻¹')} + z⁻²) / "
                f"(1{term(c1, '·z⁻¹')}{term(c2, '·z⁻²')})")

    def show_crossover(self, pair, fs):
        lp_tf, hp_tf = pair.get_transfer_functions()
        lines = [
            f"Butterworth crossover   N={pair.order}   fs={fs:.1f} Hz",
            (f"f_c = {pair.f_c:.4f} Hz" if pair.f_c else ""),
            "",
            "H_LP(z) = [A0(z) + A1(z)] / 2",
            "H_HP(z) = [A0(z) − A1(z)] / 2",
            "|H_LP|² + |H_HP|² = 1  (exact, everywhere)",
            "",
        ]
        for name, branch in (("A0", pair.branch0), ("A1", pair.branch1)):
            lines.append(f"Branch {name}(z) = ∏ Hᵢ(z):")
            if not branch:
                lines.append("  (empty — A1 = 1)")
            for k, sec in enumerate(branch):
                lines.append(f"  H{k}: {self._ap_section_str(sec)}")
            lines.append("")
        lines += [
            "# Sections as denominator coefficients after the leading 1",
            f"branch0 = {[list(sec) for sec in pair.branch0]}",
            f"branch1 = {[list(sec) for sec in pair.branch1]}",
            "",
            "# LP",
            f"b_LP = {self._arr(lp_tf.b)}",
            f"a_LP = {self._arr(lp_tf.a)}",
            "",
            "# HP",
            f"b_HP = {self._arr(hp_tf.b)}",
            f"a_HP = {self._arr(hp_tf.a)}",
        ]
        self.txt.setPlainText("\n".join(lines))

    def show_explorer(self, branches, fs):
        tf    = branches.get_transfer_function()
        lines = [
            f"AllpassBranches   mode={branches.mode}   fs={fs:.1f} Hz",
        ]
        if branches.mode in ('sum_delay', 'diff_delay'):
            lines.append(f"delay k = {branches.k}")
        lines.append("")

        for bname, secs in [("Branch X", branches.x_sections),
                             ("Branch Y", branches.y_sections)]:
            lines.append(f"{bname}  ({len(secs)} section(s)):")
            for i, (order, coef) in enumerate(secs):
                tag  = "b" if order == 1 else "c"
                lbl  = "1st" if order == 1 else "2nd"
                zstr = "z⁻¹" if order == 1 else "z⁻²"
                lines.append(
                    f"  [{i}] {lbl}  ({coef:.8f} + {zstr}) / "
                    f"(1 + {coef:.8f}·{zstr})"
                )
            if not secs:
                lines.append("  (empty — identity)")
            lines.append("")

        lines += [
            "# Combined transfer function",
            f"b = {self._arr(tf.b)}",
            f"a = {self._arr(tf.a)}",
        ]
        self.txt.setPlainText("\n".join(lines))

    def show_lphp(self, r):
        d, fmt, res, imp = r['design'], r['fmt'], r['res'], r['impl']
        unit = res['unit']
        s_lp, s_hp = d.stopband_db(imp)
        lines = d.describe(imp)
        lines += ["",
                  f"# {r['label']}",
                  f"stopband with implemented coefficients:  LP {s_lp:.2f} dB   HP {s_hp:.2f} dB",
                  f"step test ({res['n']} samples, last quarter):",
                  f"  LP  DC vs ideal {res['lp_dc_err']:+.4g} {unit}   RMS {res['lp_rms']:.4g} {unit}",
                  f"  HP  DC vs ideal {res['hp_dc_err']:+.4g} {unit}   RMS {res['hp_rms']:.4g} {unit}",
                  ("" if res['settled'] else "  (not settled: the simulation is capped)"),
                  "",
                  "# " + "\u2500" * 55,
                  "# C code (Export C… writes it with its self-test and benchmark)",
                  "# " + "\u2500" * 55,
                  r['code']]
        self.txt.setPlainText("\n".join(lines))

    def show_dcblocker(self, r):
        d, fmt, res, imp = r['design'], r['fmt'], r['res'], r['impl']
        unit = res['unit']
        lines = d.describe(imp)
        f3 = d.f3db(imp)
        lines += ["",
                  f"# {r['label']}",
                  f"−3 dB = {f3:.6g} Hz" if f3 else "",
                  f"peak gain = {d.peak_gain_db(imp):+.4f} dB",
                  f"step test ({res['n']} samples, measured on the last quarter):",
                  f"  residual DC     {res['dc']:+.4g} {unit}",
                  f"  DC vs ideal     {res['dc_err']:+.4g} {unit}",
                  f"  error RMS       {res['rms']:.4g} {unit}",
                  ("" if res['settled'] else "  (not settled: the simulation is capped)"),
                  "",
                  "# " + "\u2500" * 55,
                  "# C code (Export C… writes it with its self-test and benchmark)",
                  "# " + "\u2500" * 55,
                  r['code']]
        self.txt.setPlainText("\n".join(lines))

    def show_chain(self, chain):
        sep = "\u2500" * 58
        hdr = (f"DecimatorChain  {chain.fs:.1f} Hz \u2192 {chain.output_fs:.1f} Hz  "
               f"\u00d7{int(chain.fs / chain.output_fs)} decimation  "
               f"{len(chain.stages)} stage(s)")
        lines = [hdr, sep, ""]
        for s in chain.stages:
            tf = s.get_transfer_function()
            lines += [f"Stage {s.stage_idx}: {s.filter_type}  "
                      f"{s.input_fs:.1f} \u2192 {s.output_fs:.1f} Hz  "
                      f"f_pass={s.f_pass:.2f} Hz", ""]
            lines += [_ascii_tf(s._filter, fs=s.input_fs), "",
                      f"  branch_x_{s.stage_idx} = {self._arr(s.branch_x_coefs)}",
                      f"  branch_y_{s.stage_idx} = {self._arr(s.branch_y_coefs)}"]
            lines += [f"  b_{s.stage_idx} = {self._arr(tf.b)}",
                      f"  a_{s.stage_idx} = {self._arr(tf.a)}",
                      sep, ""]
        self.txt.setPlainText("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("pyhiir — Polyphase IIR Filter Designer")
        self.resize(1280, 780)

        # ── status bar ────────────────────────────────────────────────────
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready — design a filter or build a chain.")

        # ── left tab widget (Single / Chain) ──────────────────────────────
        self.left_tabs = QTabWidget()

        self.single_panel    = SingleFilterPanel()
        self.chain_panel     = ChainPanel()
        self.crossover_panel = CrossoverPanel()
        self.explorer_panel  = AllpassExplorerPanel()
        self.dcb_panel       = DCBlockerPanel()
        self.lphp_panel      = LPHPPanel()
        self.left_tabs.addTab(self.single_panel,    "Half-Band")
        self.left_tabs.addTab(self.chain_panel,     "Decimator Chain")
        self.left_tabs.addTab(self.crossover_panel, "Crossover")
        self.left_tabs.addTab(self.explorer_panel,  "AP Explorer")
        self.left_tabs.addTab(self.lphp_panel,      "LP / HP")
        self.left_tabs.addTab(self.dcb_panel,       "DC Blocker")

        self.single_panel.designed.connect(self._on_single)
        self.chain_panel.designed.connect(self._on_chain)
        self.crossover_panel.designed.connect(self._on_crossover)
        self.explorer_panel.designed.connect(self._on_explorer)
        self.dcb_panel.designed.connect(self._on_dcblocker)
        self.lphp_panel.designed.connect(self._on_lphp)
        self._last = {}            # panel → last design result
        self._cache = {}           # project key → datasheet result
        self._worker = None
        for panel in (self.dcb_panel, self.lphp_panel):
            panel.action.connect(lambda name, p=panel: self._action(p, name))

        # ── right area ────────────────────────────────────────────────────
        self.plot_panel = PlotPanel()
        self.coef_panel = CoefPanel()
        self.coef_panel.setFixedHeight(220)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)
        rl.addWidget(self.plot_panel, stretch=1)
        rl.addWidget(self.coef_panel)

        # ── left panel: title label + tabs ────────────────────────────────
        left_container = QWidget()
        left_container.setMinimumWidth(540)   # fits all six tab labels; resizable
        lc_lay = QVBoxLayout(left_container)
        lc_lay.setContentsMargins(0, 0, 0, 0)
        lc_lay.setSpacing(2)
        title_lbl = QLabel("pyhiir  ·  Filter Designer")
        title_lbl.setStyleSheet("font-size:13px; font-weight:700; padding:5px 8px;")
        title_lbl.setAlignment(Qt.AlignCenter)
        lc_lay.addWidget(title_lbl)
        lc_lay.addWidget(self.left_tabs)

        # ── splitter ──────────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_container)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        self.plot_panel.sheet.btn_cancel.clicked.connect(self._cancel)
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("&Load design…", self._load_design, "Ctrl+O"),
                                ("&Save design…", self._save_design, "Ctrl+S"),
                                (None, None, None),
                                ("Export &C package…", lambda: self._action(None, 'export'), "Ctrl+E"),
                                ("Export &report (PDF)…", lambda: self._action(None, 'report'), "Ctrl+P"),
                                (None, None, None),
                                ("&Quit", self.close, "Ctrl+Q")):
            if text is None:
                m.addSeparator()
                continue
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)

    # ── design files, analysis, export ────────────────────────────────────
    def _current_panel(self):
        w = self.left_tabs.currentWidget()
        return w if w in (self.dcb_panel, self.lphp_panel) else None

    @staticmethod
    def _key(project):
        return json.dumps(project.to_dict(), sort_keys=True)

    def _show_cached(self, r):
        res = self._cache.get(self._key(r['project']))
        if res:
            self.plot_panel.sheet.show_result(r['design'], r['impl'], res, r['project'])
        else:
            self.plot_panel.sheet.clear()

    def _action(self, panel, name):
        panel = panel or self._current_panel()
        r = self._last.get(panel)
        if r is None:
            QMessageBox.information(self, "pyhiir", "Design a DC blocker or an LP / HP pair first.")
            return
        if name == 'analyze':
            self._ensure_datasheet(r, None, force=True)
        elif name == 'export':
            self._ensure_datasheet(r, lambda res: self._export(r, res))
        elif name == 'report':
            self._ensure_datasheet(r, lambda res: self._report(r, res))

    def _start(self, fn, on_done, title):
        if self._worker is not None and self._worker.isRunning():
            self.status.showMessage("Busy: wait for the running job or cancel it.")
            return False
        view = self.plot_panel.sheet
        self.plot_panel.tabs.setCurrentIndex(self.plot_panel._sheet_idx)
        view.busy(True, 0.0, title)
        w = Worker(fn, self)
        w.progress.connect(lambda f, t: view.busy(True, f, t))

        def finished(res):
            view.busy(False)
            on_done(res)

        def failed(msg):
            view.busy(False)
            if msg == "cancelled":
                self.status.showMessage("Cancelled.")
            else:
                QMessageBox.critical(self, "pyhiir", msg)

        w.done.connect(finished)
        w.failed.connect(failed)
        self._worker = w
        w.start()
        return True

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancelled = True

    def _ensure_datasheet(self, r, then, force=False):
        key = self._key(r['project'])
        if key in self._cache and not force:
            self.plot_panel.sheet.show_result(r['design'], r['impl'], self._cache[key],
                                               r['project'])
            then(self._cache[key])
            return

        def done(res):
            self._cache[key] = res
            self.plot_panel.sheet.show_result(r['design'], r['impl'], res, r['project'])
            ds = res['datasheet']
            self.status.showMessage(f"Datasheet in {ds.runtime_s:.1f} s"
                                    + (f"; {len(ds.critical)} critical" if ds.critical else "")
                                    + (f"; target {res['cost']['target']}" if res['cost'] else ""))
            if then:
                then(res)

        self._start(lambda prog: run_datasheet(r['project'], prog), done, "Datasheet…")

    def _export(self, r, res):
        prj = r['project']
        folder = QFileDialog.getExistingDirectory(self, "Export the C package into…")
        if not folder:
            return
        try:
            files = export_package(prj, folder, res['datasheet'], res['cost'])
        except Exception as e:
            QMessageBox.critical(self, "Export", str(e))
            return
        self.status.showMessage(f"Wrote {len(files)} files to {folder}")

    def _report(self, r, res):
        prj = r['project']
        name = f"{prj.c_prefix(r['design'])}_report.pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Save report", name, "PDF (*.pdf)")
        if not path:
            return
        self._start(lambda prog: report_pdf(prj, path, res['datasheet'], progress=prog),
                    lambda p: self.status.showMessage(f"Report written: {p}"), "Report…")

    def _save_design(self):
        panel = self._current_panel()
        r = self._last.get(panel)
        if r is None:
            QMessageBox.information(self, "pyhiir", "Design a DC blocker or an LP / HP pair first.")
            return
        prj = r['project']
        path, _ = QFileDialog.getSaveFileName(self, "Save design",
                                              f"{prj.c_prefix(r['design'])}.pyhiir.json",
                                              "pyhiir design (*.pyhiir.json *.json)")
        if path:
            prj.save(path)
            self.status.showMessage(f"Saved {path}")

    def _load_design(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load design", "",
                                              "pyhiir design or report (*.json *.pdf);;All files (*)")
        if not path:
            return
        try:
            prj = load_project(path)
            panel = self.lphp_panel if prj.spec['type'] == 'AllpassLPHP' else self.dcb_panel
            self.left_tabs.setCurrentWidget(panel)
            panel.set_project(prj)
        except Exception as e:
            QMessageBox.critical(self, "Load design", str(e))
            return
        r = self._last.get(panel)
        h = r and design_hash(r['design'], r['impl'], prj.c_prefix(r['design']))
        self.status.showMessage(f"Loaded {os.path.basename(path)}: design hash {h}")

    def _add_header(self):
        pass  # title is now a label above the tab widget

    def _on_single(self, filt, fs):
        """Handler for Half-Band tab."""
        show_br = self.single_panel.chk_branches.isChecked()
        self.plot_panel.plot_single(filt, fs, show_branches=show_br)
        self.coef_panel.show_single(filt, fs)
        if isinstance(filt, QuarterBandBS):
            msg = (f"QuarterBandBS  H_LP(z\u00b2)  fs={fs:.0f} Hz  "
                   f"stopband\u2248[{fs/8:.1f}\u2013{3*fs/8:.1f}] Hz  "
                   f"order={len(filt.coefs)}")
        else:
            msg = (f"{type(filt).__name__}  fs={fs:.0f} Hz  "
                   f"order={len(filt.coefs)}  "
                   f"X={np.round(filt.branch_x_coefs, 6).tolist()}  "
                   f"Y={np.round(filt.branch_y_coefs, 6).tolist()}")
        self.status.showMessage(msg)

    def _on_chain(self, chain):
        self.plot_panel.plot_chain(chain)
        self.coef_panel.show_chain(chain)
        self.status.showMessage(
            f"Chain: {chain.fs:.0f}→{chain.output_fs:.0f} Hz  "
            f"×{chain.fs / chain.output_fs:g} decimation  "
            f"{len(chain.stages)} stage(s)"
        )

    def _on_crossover(self, pair, fs):
        p = self.crossover_panel
        self.plot_panel.plot_crossover(
            pair, fs,
            show_lp=p.chk_lp.isChecked(),
            show_hp=p.chk_hp.isChecked(),
            show_allpass=p.chk_ap.isChecked(),
            show_power_sum=p.chk_ps.isChecked(),
        )
        self.coef_panel.show_crossover(pair, fs)
        self.status.showMessage(
            f"Butterworth crossover  fc={pair.f_c:.1f} Hz  N={pair.order}  "
            f"A0: {len(pair.branch0)} section(s)  A1: {len(pair.branch1)} section(s)"
        )

    def _on_lphp(self, r):
        self._last[self.lphp_panel] = r
        self.plot_panel.plot_lphp(r)
        self.coef_panel.show_lphp(r)
        self._show_cached(r)
        d, res = r['design'], r['res']
        unit = res['unit']
        self.status.showMessage(
            f"LP/HP {d.kind}  N={d.order}  f_c={d.f_c:.4g} Hz  fs={d.fs:g} Hz  "
            f"edges {d.f_pass:.4g}/{d.f_stop:.4g} Hz  {d.multiplies} mult  "
            f"{r['label']}  HP DC {res['hp_dc_err']:+.3g} {unit}")

    def _on_dcblocker(self, r):
        self._last[self.dcb_panel] = r
        self.plot_panel.plot_dcblocker(r)
        self.coef_panel.show_dcblocker(r)
        self._show_cached(r)
        d, res = r['design'], r['res']
        unit = res['unit']
        self.status.showMessage(
            f"DC blocker ({d.kind})  fs={d.fs:g} Hz  −3 dB={d.f3db() or 0:.4g} Hz  "
            f"delay D={d.latency}  {r['label']}  "
            f"residual DC {res['dc_err']:+.3g} {unit}  RMS {res['rms']:.3g} {unit}")

    def _on_explorer(self, branches, fs):
        p = self.explorer_panel
        self.plot_panel.plot_explorer(
            branches, fs,
            show_x=p.chk_ax.isChecked(),
            show_y=p.chk_ay.isChecked(),
        )
        self.coef_panel.show_explorer(branches, fs)
        nx = len(branches.x_sections)
        ny = len(branches.y_sections)
        self.status.showMessage(
            f"AP Explorer  mode={branches.mode}  "
            f"Bx={nx} section(s)  By={ny} section(s)  fs={fs:.0f} Hz"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    apply_dark_palette(app)       # Qt Fusion dark theme
    app.setStyleSheet(STYLE)      # minimal override (mono font for QTextEdit)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

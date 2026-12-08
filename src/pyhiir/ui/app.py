#!/usr/bin/env python3
"""pyhiir — Polyphase IIR Filter Designer  (PySide6)

Run from repo root:
    python pyhiir_ui.py
    python -m src.pyhiir.ui.app
"""

import sys, os
import numpy as np
from scipy.signal import freqz, group_delay as sp_gd

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter, QVBoxLayout, QHBoxLayout,
    QFormLayout, QGroupBox, QLabel, QDoubleSpinBox, QSpinBox, QComboBox,
    QPushButton, QTabWidget, QTextEdit, QListWidget, QSizePolicy, QCheckBox,
    QStatusBar, QScrollArea, QFileDialog, QMessageBox,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QGuiApplication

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
# Left panel — DC Blocker
# ═══════════════════════════════════════════════════════════════════════════

_DCB_TYPES = [
    "IIR allpass  (Butterworth HP, odd N)",
    "Shift-only  (r = 1 − 2⁻ᵏ, no multiplier)",
    "Moving average  (linear phase)",
    "Multirate  (decimate · LP · interpolate)",
]
_DCB_FORMATS = ["Q15", "Q31", "Q7", "float32", "float64"]


class DCBlockerPanel(QWidget):
    designed = Signal(object)   # dict: design, fmt, ef, res, code, log_x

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

        grp2 = QGroupBox("Implementation")
        f2 = QFormLayout(grp2); f2.setSpacing(8)
        self.cb_fmt = QComboBox()
        self.cb_fmt.addItems(_DCB_FORMATS)
        f2.addRow("Format:", self.cb_fmt)
        self.chk_ef = QCheckBox("Error feedback (keep dropped bits)")
        self.chk_ef.setChecked(True)
        f2.addRow(self.chk_ef)
        note = QLabel("Q7/Q15/Q31: data in/out.  IIR structures compute in Q31 "
                      "with 64-bit products; coefficients Q31 (1st order) or "
                      "Q2.30 (2nd order).  Shift and moving average work on the "
                      "data integers.")
        note.setStyleSheet("color: gray; font-size: 10px;")
        note.setWordWrap(True)
        f2.addRow(note)
        lay.addWidget(grp2)

        grp3 = QGroupBox("Display")
        dl = QVBoxLayout(grp3)
        self.chk_log = QCheckBox("Log frequency axis"); self.chk_log.setChecked(True)
        dl.addWidget(self.chk_log)
        lay.addWidget(grp3)
        lay.addStretch()

        btns = QWidget()
        bl = QHBoxLayout(btns); bl.setContentsMargins(0, 0, 0, 0)
        btn = QPushButton("⚡  Design DC Blocker")
        btn.clicked.connect(self._design)
        self.btn_save = QPushButton("Save C…")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        bl.addWidget(btn, stretch=1); bl.addWidget(self.btn_save)
        sl.addWidget(btns)   # outside the scroll area, always visible

        self.cb_type.currentIndexChanged.connect(self._type_changed)
        self.cb_fmt.currentIndexChanged.connect(self._update_ef)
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
        self._update_ef()
        self._update_info()

    def _update_ef(self, *_):
        fixed = self.cb_fmt.currentText().startswith("Q")
        self.chk_ef.setEnabled(fixed and self.cb_type.currentIndex() != 2)
        self.chk_ef.setToolTip(
            "" if self.chk_ef.isEnabled() else
            "Only for fixed-point IIR / shift structures "
            "(the moving average is exact in fixed point)")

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
        fmt = self.cb_fmt.currentText()
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            d  = self._make_design()
            ef = self.chk_ef.isChecked() and d.uses_ef(fmt)
            res  = _dcb_step_test(d, fmt, ef)
            code = d.c_code(fmt, ef)
        except Exception as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Design error", str(e))
            return
        QGuiApplication.restoreOverrideCursor()
        self._code = code
        self.btn_save.setEnabled(True)
        self.designed.emit(dict(design=d, fmt=fmt, ef=ef, res=res, code=code,
                                log_x=self.chk_log.isChecked()))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save C header", "dcb.h",
                                              "C header (*.h);;All files (*)")
        if path:
            with open(path, "w") as fh:
                fh.write(self._code)


# ═══════════════════════════════════════════════════════════════════════════
# Left panel — LP / HP pair at any cutoff
# ═══════════════════════════════════════════════════════════════════════════

_LPHP_KINDS = [("Elliptic  (symmetric)", "ellip"), ("Butterworth", "butter")]


class LPHPPanel(QWidget):
    designed = Signal(object)   # dict: design, fmt, ef, res, code, show_*, log_x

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

        grp2 = QGroupBox("Implementation")
        f2 = QFormLayout(grp2); f2.setSpacing(8)
        self.cb_fmt = QComboBox()
        self.cb_fmt.addItems(_DCB_FORMATS)
        f2.addRow("Format:", self.cb_fmt)
        self.chk_ef = QCheckBox("Error feedback (keep dropped bits)")
        self.chk_ef.setChecked(True)
        f2.addRow(self.chk_ef)
        lay.addWidget(grp2)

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

        btns = QWidget()
        bl = QHBoxLayout(btns); bl.setContentsMargins(0, 0, 0, 0)
        btn = QPushButton("⚡  Design LP / HP")
        btn.clicked.connect(self._design)
        self.btn_save = QPushButton("Save C…")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        bl.addWidget(btn, stretch=1); bl.addWidget(self.btn_save)
        sl.addWidget(btns)

        self.cb_mode.currentIndexChanged.connect(self._mode_changed)
        self.cb_fmt.currentIndexChanged.connect(
            lambda *_: self.chk_ef.setEnabled(self.cb_fmt.currentText().startswith("Q")))
        self._mode_changed(0)

    def _mode_changed(self, idx):
        by_order = idx == 0
        for w in (self.sp_fc, self.sp_n):
            self._form.setRowVisible(w, by_order)
        for w in (self.sp_fpass, self.sp_fstop):
            self._form.setRowVisible(w, not by_order)

    def _design(self):
        fmt  = self.cb_fmt.currentText()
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
            ef   = self.chk_ef.isChecked() and fmt.startswith("Q")
            res  = d.step_test(fmt, ef)
            code = d.c_code(fmt, ef)
        except Exception as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Design error", str(e))
            return
        QGuiApplication.restoreOverrideCursor()
        self._code = code
        self.btn_save.setEnabled(True)
        self.designed.emit(dict(design=d, fmt=fmt, ef=ef, res=res, code=code,
                                show_lp=self.chk_lp.isChecked(),
                                show_hp=self.chk_hp.isChecked(),
                                show_ps=self.chk_ps.isChecked(),
                                log_x=self.chk_log.isChecked()))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save C header", "lphp.h",
                                              "C header (*.h);;All files (*)")
        if path:
            with open(path, "w") as fh:
                fh.write(self._code)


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

    def _show_step(self, visible):
        self.tabs.setTabVisible(self._step_idx, visible)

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
        d, fmt, ef, res = r['design'], r['fmt'], r['ef'], r['res']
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
            sets.append((fmt, f" {fmt}", 1.2, '--'))
        for cfmt, suffix, lw, ls in sets:
            lp, hp = d.freq_response(f, cfmt)
            for show, h, lbl, col in ((r['show_lp'], lp, "LP", C_BRANCH_X),
                                      (r['show_hp'], hp, "HP", C_BRANCH_Y)):
                if not show:
                    continue
                ph = np.unwrap(np.angle(h))
                ax_m.plot(f, 20 * np.log10(np.abs(h) + 1e-12), color=col, lw=lw, ls=ls,
                          label=lbl + suffix)
                ax_p.plot(f, np.degrees(ph), color=col, lw=lw, ls=ls, label=lbl + suffix)
                ax_g.plot(f, -np.gradient(ph, w), color=col, lw=lw, ls=ls, label=lbl + suffix)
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
                          label=f"{lbl} {fmt}{' + EF' if ef else ''}")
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
            curves.append((fmt, f"{fmt} coefficients", ORANGE, 1.3, '--'))
        for cfmt, lbl, col, lw, ls in curves:
            h = d.freq_response(f, cfmt)
            resid = h * np.exp(1j * w * D)               # remove the D-sample delay
            ph = np.unwrap(np.angle(resid))
            gd = D - np.gradient(ph, w)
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

        # ── step response ─────────────────────────────────────────────
        self.cv_step.clear()
        ax_s, ax_e = self.cv_step.axs
        t = np.arange(res['n']) / fs
        ax_s.plot(t, res['x'], color=MUTED, lw=1.0, ls='--', label="input step")
        ax_s.plot(t, res['ref'], color=C_COMBINED, lw=1.8, label="ideal (float64)")
        if fmt != 'float64':
            ax_s.plot(t, res['impl'], color=ORANGE, lw=1.0, ls='--',
                      label=f"{fmt}{' + EF' if ef else ''}")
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
        d, fmt, ef, res = r['design'], r['fmt'], r['ef'], r['res']
        unit = res['unit']
        s_lp, s_hp = d.stopband_db(fmt)
        lines = d.describe(fmt, ef)
        lines += ["",
                  f"# {fmt}" + (f"  error feedback {'on' if ef else 'off'}"
                                if fmt.startswith('Q') else ""),
                  f"stopband with {fmt} coefficients:  LP {s_lp:.2f} dB   HP {s_hp:.2f} dB",
                  f"step test ({res['n']} samples, last quarter):",
                  f"  LP  DC vs ideal {res['lp_dc_err']:+.4g} {unit}   RMS {res['lp_rms']:.4g} {unit}",
                  f"  HP  DC vs ideal {res['hp_dc_err']:+.4g} {unit}   RMS {res['hp_rms']:.4g} {unit}",
                  ("" if res['settled'] else "  (not settled: the simulation is capped)"),
                  "",
                  "# " + "\u2500" * 55,
                  "# C code (Save C… in the LP / HP tab)",
                  "# " + "\u2500" * 55,
                  r['code']]
        self.txt.setPlainText("\n".join(lines))

    def show_dcblocker(self, r):
        d, fmt, ef, res = r['design'], r['fmt'], r['ef'], r['res']
        unit = res['unit']
        lines = d.describe(fmt, ef)
        f3 = d.f3db(fmt)
        lines += ["",
                  f"# {fmt}" + (f"  error feedback {'on' if ef else 'off'}"
                                if d.uses_ef(fmt) else ""),
                  f"−3 dB = {f3:.6g} Hz" if f3 else "",
                  f"peak gain = {d.peak_gain_db(fmt):+.4f} dB",
                  f"step test ({res['n']} samples, measured on the last quarter):",
                  f"  residual DC     {res['dc']:+.4g} {unit}",
                  f"  DC vs ideal     {res['dc_err']:+.4g} {unit}",
                  f"  error RMS       {res['rms']:.4g} {unit}",
                  ("" if res['settled'] else "  (not settled: the simulation is capped)"),
                  "",
                  "# " + "\u2500" * 55,
                  "# C code (Save C… in the DC Blocker tab)",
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
        self.plot_panel.plot_lphp(r)
        self.coef_panel.show_lphp(r)
        d, res = r['design'], r['res']
        unit = res['unit']
        ef = f"  EF {'on' if r['ef'] else 'off'}" if r['fmt'].startswith('Q') else ""
        self.status.showMessage(
            f"LP/HP {d.kind}  N={d.order}  f_c={d.f_c:.4g} Hz  fs={d.fs:g} Hz  "
            f"edges {d.f_pass:.4g}/{d.f_stop:.4g} Hz  {d.multiplies} mult  "
            f"{r['fmt']}{ef}  HP DC {res['hp_dc_err']:+.3g} {unit}")

    def _on_dcblocker(self, r):
        self.plot_panel.plot_dcblocker(r)
        self.coef_panel.show_dcblocker(r)
        d, res = r['design'], r['res']
        unit = res['unit']
        ef = f"  EF {'on' if r['ef'] else 'off'}" if d.uses_ef(r['fmt']) else ""
        self.status.showMessage(
            f"DC blocker ({d.kind})  fs={d.fs:g} Hz  −3 dB={d.f3db() or 0:.4g} Hz  "
            f"delay D={d.latency}  {r['fmt']}{ef}  "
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

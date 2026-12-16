"""BNC Coaxial Cable Quality Test System — PyQt6 Desktop GUI."""
from __future__ import annotations

import math
import os
import sys
import traceback
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PyQt6.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .drivers import VisaDevice, normalize_resource
from .instruments import Bench, discover_instruments
from .report import default_report_path, generate_pdf_report
from .suite import CableTestSuite, MetricResult, TestReportData
from .ui_theme import APP_QSS, WheelGuard

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ICON_PATH = PROJECT_ROOT / "assets" / "app_icon.ico"
REPORTS_DIR = DATA_DIR / "reports"


class MplCanvas(FigureCanvasQTAgg):
    """Dark-theme Matplotlib canvas widget."""

    def __init__(self, width=5.6, height=4.0, dpi=105):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor="#232830")
        self.ax = self.fig.add_subplot(111)
        self._style_ax(self.ax)
        super().__init__(self.fig)

    @staticmethod
    def _style_ax(ax):
        ax.set_facecolor("#1B2028")
        ax.tick_params(colors="#B4BECC", labelsize=8.5)
        ax.xaxis.label.set_color("#D5E1EF")
        ax.yaxis.label.set_color("#D5E1EF")
        ax.title.set_color("#E5EAF1")
        for sp in ax.spines.values():
            sp.set_color("#4B5665")
        ax.grid(True, color="#323A46", alpha=0.7, linestyle="--", linewidth=0.6)


class ScanWorker(QThread):
    finished_scan = pyqtSignal(list, str, str)

    def __init__(self, saved_lan: list[str], parent=None):
        super().__init__(parent)
        self.saved_lan = saved_lan

    def run(self):
        items = VisaDevice.list_devices_with_info(include_lan=True, saved_resources=self.saved_lan)
        osc, gen = "", ""
        for res, idn in items:
            up = res.upper()
            idn_up = (idn or "").upper()
            if "0X0643" in up or "DG8" in up or "DG8" in idn_up:
                gen = gen or res
            elif up.startswith("TCPIP") and (not idn or "DS2" in idn_up or "MSO2" in idn_up or "RIGOL" in idn_up):
                osc = osc or res
            elif "0X04B0" in up:
                osc = osc or res
        self.finished_scan.emit(items, osc, gen)


class TestWorker(QThread):
    progress = pyqtSignal(int, int, str)
    metric_ready = pyqtSignal(object)
    wave_ready = pyqtSignal(str, object, object)
    log_line = pyqtSignal(str)
    completed = pyqtSignal(object, str)   # (TestReportData, pdf_path)
    failed = pyqtSignal(str)

    def __init__(
        self,
        osc_res: str,
        gen_res: str,
        gen_channel: int,
        scope_channel: int,
        serial_number: str,
        cable_spec: str,
        operator: str,
        notes: str,
        quick: bool,
        reports_dir: Path,
        parent=None,
    ):
        super().__init__(parent)
        self.osc_res = osc_res
        self.gen_res = gen_res
        self.gen_channel = gen_channel
        self.scope_channel = scope_channel
        self.serial_number = serial_number
        self.cable_spec = cable_spec
        self.operator = operator
        self.notes = notes
        self.quick = quick
        self.reports_dir = reports_dir
        self._abort = False

    def request_abort(self):
        self._abort = True

    def run(self):
        bench = Bench(
            gen_channel=self.gen_channel,
            scope_channel=self.scope_channel,
            log=lambda m: self.log_line.emit(m),
            abort_check=lambda: self._abort,
        )
        try:
            self.log_line.emit(f"Connecting oscilloscope: {self.osc_res}")
            self.log_line.emit(f"Connecting signal generator: {self.gen_res}")
            bench.connect(self.osc_res, self.gen_res)
            self.log_line.emit(f"Connected -> OSC: {bench.osc_idn}")
            self.log_line.emit(f"Connected -> GEN: {bench.gen_idn}")

            suite = CableTestSuite(
                bench,
                on_progress=lambda c, t, title: self.progress.emit(c, t, title),
                on_metric=lambda m: self.metric_ready.emit(m),
                on_wave=lambda title, t, v: self.wave_ready.emit(title, t, v),
                on_log=lambda msg: self.log_line.emit(msg),
            )
            report = suite.run(
                serial_number=self.serial_number,
                cable_spec=self.cable_spec,
                operator=self.operator,
                notes=self.notes,
                quick=self.quick,
            )
            pdf_path = default_report_path(report, self.reports_dir)
            generate_pdf_report(report, pdf_path)
            self.log_line.emit(f"PDF report generated: {pdf_path}")
            self.completed.emit(report, str(pdf_path))
        except Exception as e:
            self.log_line.emit(f"ERROR: {e}")
            self.log_line.emit(traceback.format_exc())
            self.failed.emit(str(e))
        finally:
            try:
                bench.disconnect()
            except Exception:
                pass


class BncTestWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BNC Cable Quality Test System — Rigol DG822 (CH2) → DS2302A (CH1)")
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.resize(1460, 880)

        self._settings = QSettings("BncCableTester", "BncCableTester")
        self._scan_worker: ScanWorker | None = None
        self._test_worker: TestWorker | None = None
        self._last_report: TestReportData | None = None
        self._last_pdf_path: str = ""

        self._build_ui()
        self._load_saved_resources()
        self._scan_devices()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        self.setCentralWidget(central)

        # 1. Top Instrument & Cable Metadata Bar
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        # Instrument Connections Box
        self.dev_box = QGroupBox("Instrument Connections (DG822 CH2 → DS2302A CH1)")
        dev_grid = QGridLayout(self.dev_box)
        dev_grid.setSpacing(6)

        dev_grid.addWidget(QLabel("Signal Generator (USB):"), 0, 0)
        self.cmb_gen = QComboBox()
        self.cmb_gen.setEditable(True)
        self.cmb_gen.setMinimumWidth(260)
        dev_grid.addWidget(self.cmb_gen, 0, 1)

        dev_grid.addWidget(QLabel("Channel:"), 0, 2)
        self.cmb_gen_ch = QComboBox()
        self.cmb_gen_ch.addItem("CH1", 1)
        self.cmb_gen_ch.addItem("CH2", 2)
        self.cmb_gen_ch.setCurrentIndex(1)
        self.cmb_gen_ch.setMinimumWidth(68)
        self.cmb_gen_ch.currentIndexChanged.connect(self._on_channel_changed)
        dev_grid.addWidget(self.cmb_gen_ch, 0, 3)

        dev_grid.addWidget(QLabel("Oscilloscope (LAN/IP):"), 1, 0)
        self.cmb_osc = QComboBox()
        self.cmb_osc.setEditable(True)
        self.cmb_osc.setMinimumWidth(260)
        dev_grid.addWidget(self.cmb_osc, 1, 1)

        dev_grid.addWidget(QLabel("Channel:"), 1, 2)
        self.cmb_osc_ch = QComboBox()
        self.cmb_osc_ch.addItem("CH1", 1)
        self.cmb_osc_ch.addItem("CH2", 2)
        self.cmb_osc_ch.setCurrentIndex(0)
        self.cmb_osc_ch.setMinimumWidth(68)
        self.cmb_osc_ch.currentIndexChanged.connect(self._on_channel_changed)
        dev_grid.addWidget(self.cmb_osc_ch, 1, 3)

        self.btn_scan = QPushButton("🔄 Scan Devices")
        self.btn_scan.clicked.connect(self._scan_devices)
        dev_grid.addWidget(self.btn_scan, 0, 4, 2, 1)

        top_row.addWidget(self.dev_box, 5)

        # Cable Info & Test Profile Box
        info_box = QGroupBox("Cable Information & Test Profile")
        info_grid = QGridLayout(info_box)
        info_grid.setSpacing(6)

        info_grid.addWidget(QLabel("Cable Serial No:"), 0, 0)
        self.ed_serial = QLineEdit()
        self.ed_serial.setPlaceholderText("Optional (e.g. BNC-75-0001)")
        self.ed_serial.setMinimumWidth(160)
        info_grid.addWidget(self.ed_serial, 0, 1)

        info_grid.addWidget(QLabel("Cable Spec:"), 0, 2)
        self.ed_spec = QLineEdit("75 Ω BNC Patch Cable (1.5–5 m)")
        info_grid.addWidget(self.ed_spec, 0, 3)

        info_grid.addWidget(QLabel("Operator:"), 1, 0)
        self.ed_operator = QLineEdit()
        self.ed_operator.setPlaceholderText("Optional")
        info_grid.addWidget(self.ed_operator, 1, 1)

        info_grid.addWidget(QLabel("Test Profile:"), 1, 2)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Full Test Suite (12 Steps, ~110 s)", "Quick Verification (5 Steps, ~28 s)"])
        info_grid.addWidget(self.cmb_mode, 1, 3)

        info_grid.addWidget(QLabel("Notes:"), 2, 0)
        self.ed_notes = QLineEdit()
        self.ed_notes.setPlaceholderText("Connector / physical inspection notes (optional)")
        info_grid.addWidget(self.ed_notes, 2, 1, 1, 3)

        top_row.addWidget(info_box, 6)

        # Action Buttons
        act_box = QGroupBox("Actions")
        act_lay = QVBoxLayout(act_box)
        act_lay.setSpacing(6)

        row_btn1 = QHBoxLayout()
        self.btn_start = QPushButton("▶ START TEST")
        self.btn_start.setObjectName("btn_run")
        self.btn_start.setMinimumHeight(34)
        self.btn_start.clicked.connect(self._start_test)
        row_btn1.addWidget(self.btn_start)

        self.btn_stop = QPushButton("⏹ STOP")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_test)
        row_btn1.addWidget(self.btn_stop)
        act_lay.addLayout(row_btn1)

        row_btn2 = QHBoxLayout()
        self.btn_pdf = QPushButton("📄 Save PDF Report")
        self.btn_pdf.setEnabled(False)
        self.btn_pdf.clicked.connect(self._save_pdf_as)
        row_btn2.addWidget(self.btn_pdf)

        self.btn_open_pdf = QPushButton("📂 Open Report")
        self.btn_open_pdf.setEnabled(False)
        self.btn_open_pdf.clicked.connect(self._open_last_pdf)
        row_btn2.addWidget(self.btn_open_pdf)

        self.btn_open_dir = QPushButton("📁 Folder")
        self.btn_open_dir.clicked.connect(self._open_reports_dir)
        row_btn2.addWidget(self.btn_open_dir)
        act_lay.addLayout(row_btn2)

        top_row.addWidget(act_box, 3)
        root.addLayout(top_row)

        # 2. Verdict Banner & Progress Bar
        status_row = QHBoxLayout()
        status_row.setSpacing(10)

        self.lbl_verdict = QLabel("READY — Verify channel selection and press 'START TEST'")
        self.lbl_verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_verdict.setMinimumHeight(44)
        self._set_verdict_style("idle")
        status_row.addWidget(self.lbl_verdict, 3)

        prog_wrap = QVBoxLayout()
        self.lbl_step = QLabel("Status: Idle")
        self.lbl_step.setStyleSheet("color: #B4BECC; font-weight: 600;")
        prog_wrap.addWidget(self.lbl_step)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setMinimumHeight(18)
        self.progress.setStyleSheet(
            "QProgressBar { background: #232830; border: 1px solid #4B5665; border-radius: 5px; text-align: center; color: #E5EAF1; }"
            "QProgressBar::chunk { background-color: #69A9F5; border-radius: 4px; }"
        )
        prog_wrap.addWidget(self.progress)
        status_row.addLayout(prog_wrap, 2)
        root.addLayout(status_row)

        # 3. Main Splitter: Left (Table + Summary), Right (Plots + Log)
        split = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)

        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["Test Group", "Parameter", "Measured", "Limit", "Status", "Notes"])
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.verticalHeader().setVisible(False)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        left_lay.addWidget(self.tbl, 4)

        sum_box = QGroupBox("Test Summary & PDF Report")
        sum_lay = QVBoxLayout(sum_box)
        self.txt_summary = QPlainTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setMaximumHeight(130)
        sum_lay.addWidget(self.txt_summary)
        left_lay.addWidget(sum_box, 1)

        split.addWidget(left_w)

        # Right Panel (Tabbed Plots)
        self.plot_tabs = QTabWidget()
        self.canvas_live = MplCanvas()
        self.canvas_freq = MplCanvas()
        self.canvas_tdr = MplCanvas()
        self.canvas_eye = MplCanvas()
        self.canvas_noise = MplCanvas()
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)

        self.plot_tabs.addTab(self.canvas_live, "Live Waveform")
        self.plot_tabs.addTab(self.canvas_freq, "Frequency Response")
        self.plot_tabs.addTab(self.canvas_tdr, "TDR & Edge")
        self.plot_tabs.addTab(self.canvas_eye, "PRBS Eye")
        self.plot_tabs.addTab(self.canvas_noise, "Noise & Linearity")
        self.plot_tabs.addTab(self.txt_log, "Test Log")

        split.addWidget(self.plot_tabs)
        split.setSizes([770, 670])
        root.addWidget(split, 1)

    def _set_verdict_style(self, mode: str):
        styles = {
            "idle": "background-color: #343B45; border: 2px solid #4B5665; border-radius: 8px; color: #D5E1EF; font-size: 12pt; font-weight: 700; padding: 6px;",
            "running": "background-color: #21364E; border: 2px solid #69A9F5; border-radius: 8px; color: #E5EAF1; font-size: 12pt; font-weight: 700; padding: 6px;",
            "pass": "background-color: #163B29; border: 2px solid #45B881; border-radius: 8px; color: #6FF0AF; font-size: 13pt; font-weight: 800; padding: 6px;",
            "fail": "background-color: #4A1C21; border: 2px solid #E56B70; border-radius: 8px; color: #FF9EA3; font-size: 13pt; font-weight: 800; padding: 6px;",
        }
        self.lbl_verdict.setStyleSheet(styles.get(mode, styles["idle"]))

    # ------------------------------------------------------------------
    # Instrument Discovery
    # ------------------------------------------------------------------
    def _saved_lan_list(self) -> list[str]:
        raw = self._settings.value("visa/saved_lan", [])
        if isinstance(raw, str):
            raw = [raw] if raw else []
        out = []
        for r in raw or []:
            n = normalize_resource(str(r))
            if n and n not in out:
                out.append(n)
        return out

    def _load_saved_resources(self):
        for r in self._saved_lan_list():
            if self.cmb_osc.findText(r) < 0:
                self.cmb_osc.addItem(r)
        saved_gen_ch = int(self._settings.value("bench/gen_ch", 2))
        saved_osc_ch = int(self._settings.value("bench/osc_ch", 1))
        idx_g = self.cmb_gen_ch.findData(saved_gen_ch)
        idx_o = self.cmb_osc_ch.findData(saved_osc_ch)
        if idx_g >= 0:
            self.cmb_gen_ch.setCurrentIndex(idx_g)
        if idx_o >= 0:
            self.cmb_osc_ch.setCurrentIndex(idx_o)
        self._on_channel_changed()

    def _on_channel_changed(self):
        gen_ch = int(self.cmb_gen_ch.currentData() or 2)
        osc_ch = int(self.cmb_osc_ch.currentData() or 1)
        self.dev_box.setTitle(f"Instrument Connections (DG822 CH{gen_ch} → DS2302A CH{osc_ch})")
        self.setWindowTitle(f"BNC Cable Quality Test System — Rigol DG822 (CH{gen_ch}) → DS2302A (CH{osc_ch})")
        self._settings.setValue("bench/gen_ch", gen_ch)
        self._settings.setValue("bench/osc_ch", osc_ch)

    def _scan_devices(self):
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self.btn_scan.setEnabled(False)
        self._append_log("Scanning USB and LAN instruments...")
        self._scan_worker = ScanWorker(self._saved_lan_list(), self)
        self._scan_worker.finished_scan.connect(self._on_scan_done)
        self._scan_worker.start()

    def _on_scan_done(self, items: list, osc_best: str, gen_best: str):
        self.btn_scan.setEnabled(True)
        cur_gen = self.cmb_gen.currentText().strip()
        cur_osc = self.cmb_osc.currentText().strip()

        for res, _idn in items:
            up = res.upper()
            if up.startswith("TCPIP"):
                if self.cmb_osc.findText(res) < 0:
                    self.cmb_osc.addItem(res)
            else:
                if self.cmb_gen.findText(res) < 0:
                    self.cmb_gen.addItem(res)

        if gen_best and not cur_gen:
            self.cmb_gen.setCurrentText(gen_best)
        elif gen_best and self.cmb_gen.findText(gen_best) >= 0 and not cur_gen:
            self.cmb_gen.setCurrentText(gen_best)
        if osc_best and not cur_osc:
            self.cmb_osc.setCurrentText(osc_best)

        self._append_log(f"Scan finished -> DG822: {gen_best or 'not found'} | DS2302A: {osc_best or 'not found'}")

    # ------------------------------------------------------------------
    # Start / Stop Test
    # ------------------------------------------------------------------
    def _start_test(self):
        serial = self.ed_serial.text().strip() or "Not specified"
        gen_ch = int(self.cmb_gen_ch.currentData() or 2)
        osc_ch = int(self.cmb_osc_ch.currentData() or 1)

        osc_res = normalize_resource(self.cmb_osc.currentText())
        gen_res = normalize_resource(self.cmb_gen.currentText())
        if not osc_res or not gen_res:
            QMessageBox.warning(self, "Instrument Selection", "Please select both Rigol DG822 (USB) and Rigol DS2302A (LAN) addresses.")
            return

        # Persist LAN resource address
        if osc_res.upper().startswith("TCPIP"):
            saved = self._saved_lan_list()
            if osc_res not in saved:
                saved.insert(0, osc_res)
                self._settings.setValue("visa/saved_lan", saved[:10])

        self._last_report = None
        self._last_pdf_path = ""
        self.tbl.setRowCount(0)
        self.txt_summary.clear()
        self.txt_log.clear()
        self.progress.setValue(0)

        self.btn_start.setEnabled(False)
        self.btn_scan.setEnabled(False)
        self.cmb_gen_ch.setEnabled(False)
        self.cmb_osc_ch.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_pdf.setEnabled(False)
        self.btn_open_pdf.setEnabled(False)
        self._set_verdict_style("running")
        sn_lbl = f" — S/N: {serial}" if serial != "Not specified" else ""
        self.lbl_verdict.setText(f"TEST RUNNING (CH{gen_ch} → CH{osc_ch}){sn_lbl}")

        quick = self.cmb_mode.currentIndex() == 1
        self._test_worker = TestWorker(
            osc_res=osc_res,
            gen_res=gen_res,
            gen_channel=gen_ch,
            scope_channel=osc_ch,
            serial_number=serial,
            cable_spec=self.ed_spec.text().strip(),
            operator=self.ed_operator.text().strip(),
            notes=self.ed_notes.text().strip(),
            quick=quick,
            reports_dir=REPORTS_DIR,
            parent=self,
        )
        self._test_worker.progress.connect(self._on_progress)
        self._test_worker.metric_ready.connect(self._on_metric)
        self._test_worker.wave_ready.connect(self._on_wave)
        self._test_worker.log_line.connect(self._append_log)
        self._test_worker.completed.connect(self._on_completed)
        self._test_worker.failed.connect(self._on_failed)
        self._test_worker.start()

    def _stop_test(self):
        if self._test_worker is not None and self._test_worker.isRunning():
            self._test_worker.request_abort()
            self.lbl_step.setText("Status: Stopping...")
            self.btn_stop.setEnabled(False)

    # ------------------------------------------------------------------
    # Live Update Slots
    # ------------------------------------------------------------------
    def _append_log(self, line: str):
        self.txt_log.appendPlainText(line)

    def _on_progress(self, cur: int, total: int, title: str):
        pct = int(round(cur / max(1, total) * 100))
        self.progress.setValue(pct)
        self.lbl_step.setText(f"Step {min(cur + 1, total)}/{total}: {title}")
        if cur < total:
            self.lbl_verdict.setText(f"TEST RUNNING — {title}")

    def _on_metric(self, m: MetricResult):
        row = self.tbl.rowCount()
        self.tbl.insertRow(row)

        val_u = f"{m.value_text} {m.unit}".strip()
        items = [
            QTableWidgetItem(m.group),
            QTableWidgetItem(m.name),
            QTableWidgetItem(val_u),
            QTableWidgetItem(m.limit_text),
            QTableWidgetItem(m.status_tr),
            QTableWidgetItem(m.comment),
        ]
        items[2].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        items[4].setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        bold_font = QFont()
        bold_font.setBold(True)
        items[2].setFont(bold_font)
        items[4].setFont(bold_font)

        if m.status == "PASS":
            items[4].setBackground(QColor("#173D2B"))
            items[4].setForeground(QColor("#6FF0AF"))
        elif m.status == "FAIL":
            items[4].setBackground(QColor("#4E1E24"))
            items[4].setForeground(QColor("#FF9EA3"))
        else:
            items[4].setBackground(QColor("#223850"))
            items[4].setForeground(QColor("#8EC5FF"))

        for col, it in enumerate(items):
            self.tbl.setItem(row, col, it)
        self.tbl.scrollToBottom()

    def _on_wave(self, title: str, t: np.ndarray, v: np.ndarray):
        ax = self.canvas_live.ax
        ax.clear()
        MplCanvas._style_ax(ax)
        span = float(t[-1] - t[0]) if len(t) > 1 else 1.0
        if span < 1e-6:
            xs, unit = t * 1e9, "ns"
        elif span < 1e-3:
            xs, unit = t * 1e6, "µs"
        else:
            xs, unit = t * 1e3, "ms"
        ax.plot(xs, v, lw=1.3, color="#69A9F5")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"Time ({unit})")
        ax.set_ylabel("Voltage (V)")
        self.canvas_live.fig.tight_layout()
        self.canvas_live.draw_idle()

    def _render_report_plots(self, report: TestReportData):
        pd = report.plots_data or {}

        # 1. Frequency Response
        ax = self.canvas_freq.ax
        ax.clear()
        MplCanvas._style_ax(ax)
        f50 = pd.get("freq_50") or []
        fhz = pd.get("freq_hz") or []
        if f50:
            ax.semilogx([r[0] for r in f50], [r[2] for r in f50], "o-", lw=1.8, ms=4.5, color="#69A9F5", label="50 Ω Gain (dB)")
        if fhz:
            ax.semilogx([r[0] for r in fhz], [r[2] for r in fhz], "s--", lw=1.6, ms=4.5, color="#F39C12", label="High-Z Gain (dB)")
        ax.axhline(0.0, color="#8899AA", lw=0.8, ls=":")
        ax.axhline(-3.0, color="#E56B70", lw=0.8, ls="--", label="-3 dB Limit")
        ax.set_title("Broadband Frequency Response (100 Hz – 25 MHz)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Gain (dB)")
        if f50 or fhz:
            ax.legend(facecolor="#2B313A", edgecolor="#4B5665", labelcolor="#E5EAF1", fontsize=8)
        self.canvas_freq.fig.tight_layout()
        self.canvas_freq.draw_idle()

        # 2. TDR Step Response
        ax = self.canvas_tdr.ax
        ax.clear()
        MplCanvas._style_ax(ax)
        s50 = pd.get("step_50")
        shz = pd.get("step_hz")
        if s50:
            ax.plot(s50[0] * 1e9, s50[1], lw=1.6, color="#69A9F5", label="50 Ω Step")
        if shz:
            ax.plot(shz[0] * 1e9, shz[1], lw=1.5, color="#F39C12", label="High-Z Step")
        ax.set_title("TDR-Style Fast Step & Reflection Response", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Voltage (V)")
        if s50 or shz:
            ax.legend(facecolor="#2B313A", edgecolor="#4B5665", labelcolor="#E5EAF1", fontsize=8)
        self.canvas_tdr.fig.tight_layout()
        self.canvas_tdr.draw_idle()

        # 3. PRBS Eye Diagram
        ax = self.canvas_eye.ax
        ax.clear()
        MplCanvas._style_ax(ax)
        eye = pd.get("eye_5") or pd.get("eye_15") or {}
        ft, fv = eye.get("fold_t"), eye.get("fold_v")
        if ft is not None and fv is not None:
            ax.scatter(ft, fv, s=3.0, alpha=0.45, color="#45B881", edgecolors="none")
            eh = eye.get("eye_height_pct", float("nan"))
            ew = eye.get("eye_width_pct", float("nan"))
            ax.set_title(f"PRBS-7 Eye Diagram (H={eh:.1f}%, W={ew:.1f}%)", fontsize=10, fontweight="bold")
        else:
            ax.set_title("PRBS-7 Eye Diagram", fontsize=10, fontweight="bold")
        ax.set_xlabel("Unit Interval (UI)")
        ax.set_ylabel("Voltage (V)")
        ax.set_xlim(0.0, 1.0)
        self.canvas_eye.fig.tight_layout()
        self.canvas_eye.draw_idle()

        # 4. Noise FFT Spectrum & Linearity
        ax = self.canvas_noise.ax
        ax.clear()
        MplCanvas._style_ax(ax)
        nhz = pd.get("noise_hz") or {}
        n50 = pd.get("noise_50") or {}
        if nhz.get("freqs") is not None and len(nhz["freqs"]) > 2:
            ax.semilogx(nhz["freqs"][1:], nhz["spec"][1:] * 1000.0, lw=1.0, color="#C39BD3", label="High-Z Noise (mV)")
        if n50.get("freqs") is not None and len(n50["freqs"]) > 2:
            ax.semilogx(n50["freqs"][1:], n50["spec"][1:] * 1000.0, lw=1.0, color="#69A9F5", label="50 Ω Noise (mV)")
        ax.set_title("Shielding & Noise FFT Spectrum", fontsize=10, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Amplitude (mV)")
        if nhz or n50:
            ax.legend(facecolor="#2B313A", edgecolor="#4B5665", labelcolor="#E5EAF1", fontsize=8)
        self.canvas_noise.fig.tight_layout()
        self.canvas_noise.draw_idle()

    def _on_completed(self, report: TestReportData, pdf_path: str):
        self._last_report = report
        self._last_pdf_path = pdf_path

        self.btn_start.setEnabled(True)
        self.btn_scan.setEnabled(True)
        self.cmb_gen_ch.setEnabled(True)
        self.cmb_osc_ch.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_pdf.setEnabled(True)
        self.btn_open_pdf.setEnabled(True)
        self.progress.setValue(100)
        self.lbl_step.setText(f"Completed ({report.duration_s:.1f} s)")

        sn_txt = f" — {report.serial_number}" if report.serial_number and report.serial_number != "Not specified" else ""
        if report.overall_pass:
            self._set_verdict_style("pass")
            self.lbl_verdict.setText(
                f"✔ PASS{sn_txt}  |  "
                f"{report.passed_count} Passed, {report.failed_count} Failed"
            )
        else:
            self._set_verdict_style("fail")
            self.lbl_verdict.setText(
                f"✘ FAIL{sn_txt}  |  "
                f"{report.passed_count} Passed, {report.failed_count} Failed"
            )

        lines = list(report.summary_comments)
        lines.append(f"PDF Report: {pdf_path}")
        self.txt_summary.setPlainText("\n".join(lines))
        self._render_report_plots(report)
        self.plot_tabs.setCurrentIndex(1)

    def _on_failed(self, err: str):
        self.btn_start.setEnabled(True)
        self.btn_scan.setEnabled(True)
        self.cmb_gen_ch.setEnabled(True)
        self.cmb_osc_ch.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._set_verdict_style("fail")
        self.lbl_verdict.setText(f"✘ TEST ABORTED / FAILED: {err}")
        self.lbl_step.setText("Status: Error / Stopped")

    # ------------------------------------------------------------------
    # PDF Actions
    # ------------------------------------------------------------------
    def _save_pdf_as(self):
        if self._last_report is None:
            return
        suggested = str(default_report_path(self._last_report, REPORTS_DIR))
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF Report", suggested, "PDF Files (*.pdf)")
        if not path:
            return
        generate_pdf_report(self._last_report, path)
        self._last_pdf_path = path
        self.btn_open_pdf.setEnabled(True)
        QMessageBox.information(self, "PDF Saved", f"Report saved:\n{path}")

    def _open_last_pdf(self):
        if self._last_pdf_path and Path(self._last_pdf_path).exists():
            os.startfile(self._last_pdf_path)

    def _open_reports_dir(self):
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(REPORTS_DIR))

    def closeEvent(self, event):
        if self._test_worker is not None and self._test_worker.isRunning():
            self._test_worker.request_abort()
            self._test_worker.wait(5000)
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.wait(3000)
        super().closeEvent(event)


def run():
    app = QApplication(sys.argv)
    app._wheel_guard = WheelGuard(app)
    app.installEventFilter(app._wheel_guard)
    app.setStyleSheet(APP_QSS)
    win = BncTestWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run()

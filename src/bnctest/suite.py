"""Comprehensive BNC coaxial cable test suite and pass/fail evaluation engine.

Rigol DG822 (CH2) -> [DUT 75 ohm BNC Cable] -> Rigol DS2302A (CH1).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from .analysis import (
    NAN,
    am_envelope_metrics,
    db,
    duty_cycle,
    edge_metrics,
    eye_analysis,
    noise_stats,
    ramp_linearity,
    sine_fit,
    step_plateaus,
    top_base,
)
from .instruments import Bench


@dataclass
class MetricResult:
    group: str
    key: str
    name: str
    value: float
    unit: str
    limit_text: str
    status: str         # "PASS" | "FAIL" | "INFO"
    comment: str = ""

    @property
    def status_tr(self) -> str:
        return {"PASS": "PASS", "FAIL": "FAIL", "INFO": "INFO"}.get(self.status, self.status)

    @property
    def value_text(self) -> str:
        if self.value is None or (isinstance(self.value, float) and math.isnan(self.value)):
            return "—"
        if abs(self.value) >= 1000:
            return f"{self.value:.1f}"
        if abs(self.value) >= 10:
            return f"{self.value:.2f}"
        if abs(self.value) >= 0.1:
            return f"{self.value:.3f}"
        return f"{self.value:.4f}"


@dataclass
class TestReportData:
    serial_number: str
    cable_spec: str = "75 Ω BNC Patch Cable"
    operator: str = ""
    notes: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    duration_s: float = 0.0
    osc_idn: str = ""
    gen_idn: str = ""
    gen_channel: int = 2
    scope_channel: int = 1
    mode_name: str = "Full Test Suite"
    overall_pass: bool = False
    passed_count: int = 0
    failed_count: int = 0
    info_count: int = 0
    metrics: list[MetricResult] = field(default_factory=list)
    summary_comments: list[str] = field(default_factory=list)
    plots_data: dict = field(default_factory=dict)


def _check_range(val: float, lo: float | None = None, hi: float | None = None) -> str:
    if val is None or math.isnan(val):
        return "FAIL"
    if lo is not None and val < lo:
        return "FAIL"
    if hi is not None and val > hi:
        return "FAIL"
    return "PASS"


def _fmt_freq(hz: float) -> str:
    if hz >= 1e6:
        return f"{hz / 1e6:g} MHz"
    if hz >= 1e3:
        return f"{hz / 1e3:g} kHz"
    return f"{hz:g} Hz"


class CableTestSuite:
    """12-step automated BNC cable quality characterization engine."""

    STEPS_FULL = [
        ("dc", "1. DC Continuity & Loop Resistance"),
        ("sine_50", "2. Broadband Sine Sweep (50 Ω)"),
        ("sine_hz", "3. Impedance & Resonance Sweep (High-Z)"),
        ("amp", "4. Amplitude Linearity & Dynamic Range"),
        ("offset", "5. DC Offset + AC Superposition"),
        ("square", "6. Square Wave & Edge Integrity"),
        ("tdr", "7. TDR Step Reflection & Impedance"),
        ("pulse", "8. Pulse & Multi Duty-Cycle"),
        ("ramp", "9. Triangle / Ramp Linearity"),
        ("prbs", "10. PRBS-7 Eye Diagram & Jitter"),
        ("mod_arb", "11. AM Modulation & Sinc Multitone"),
        ("noise", "12. Shielding & Noise Immunity"),
    ]

    STEPS_QUICK = [
        ("dc", "1. DC Continuity & Loop Resistance"),
        ("sine_50", "2. Broadband Sine Sweep (50 Ω)"),
        ("square", "3. Square Wave & Edge Integrity"),
        ("prbs", "4. PRBS-7 Eye Diagram & Jitter"),
        ("noise", "5. Shielding & Noise Immunity"),
    ]

    def __init__(
        self,
        bench: Bench,
        on_progress: Callable[[int, int, str], None] | None = None,
        on_metric: Callable[[MetricResult], None] | None = None,
        on_wave: Callable[[str, np.ndarray, np.ndarray], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ):
        self.bench = bench
        self.on_progress = on_progress or (lambda cur, tot, title: None)
        self.on_metric = on_metric or (lambda m: None)
        self.on_wave = on_wave or (lambda title, t, v: None)
        self.on_log = on_log or (lambda msg: None)

    def _emit(self, report: TestReportData, metric: MetricResult):
        report.metrics.append(metric)
        self.on_metric(metric)

    def _capture_wave(self, title: str, *args, **kwargs):
        cap = self.bench.capture(*args, **kwargs)
        self.on_wave(title, cap.t, cap.v)
        return cap

    def _capture_periodic_wave(self, title: str, *args, **kwargs):
        cap = self.bench.capture_periodic(*args, **kwargs)
        self.on_wave(title, cap.t, cap.v)
        return cap

    def run(
        self,
        serial_number: str,
        cable_spec: str = "75 Ω BNC Patch Cable",
        operator: str = "",
        notes: str = "",
        quick: bool = False,
    ) -> TestReportData:
        t0 = time.perf_counter()
        steps = self.STEPS_QUICK if quick else self.STEPS_FULL
        report = TestReportData(
            serial_number=serial_number.strip(),
            cable_spec=cable_spec.strip() or "75 Ω BNC Patch Cable",
            operator=operator.strip(),
            notes=notes.strip(),
            osc_idn=self.bench.osc_idn,
            gen_idn=self.bench.gen_idn,
            gen_channel=self.bench.gen_ch,
            scope_channel=self.bench.scope_ch,
            mode_name="Quick Verification" if quick else "Full Test Suite",
            plots_data={
                "freq_50": [],
                "freq_hz": [],
                "amp_sweep": [],
            },
        )

        self.bench.save_state()
        try:
            self.bench.prepare_scope()
            total = len(steps)
            for idx, (step_id, title) in enumerate(steps, start=1):
                self.bench.check_abort()
                self.on_progress(idx - 1, total, title)
                self.on_log(f"--- {title} ---")
                getattr(self, f"_step_{step_id}")(report, quick=quick)
            self.on_progress(total, total, "Completed")
        finally:
            self.bench.restore_state()

        report.duration_s = time.perf_counter() - t0
        report.passed_count = sum(1 for m in report.metrics if m.status == "PASS")
        report.failed_count = sum(1 for m in report.metrics if m.status == "FAIL")
        report.info_count = sum(1 for m in report.metrics if m.status == "INFO")
        report.overall_pass = (report.failed_count == 0 and report.passed_count > 0)
        report.summary_comments = self._build_summary(report)
        return report

    # ------------------------------------------------------------------
    # 1. DC Continuity & Loop Resistance
    # ------------------------------------------------------------------
    def _step_dc(self, report: TestReportData, quick: bool = False):
        g = "1. DC Continuity"
        b = self.bench

        # High-Z mode
        b.set_termination("hz")
        b.gen_wave("DC", offset=0.0)
        b.gen_output(True)
        v0_hz = b.measure_dc(0.0)
        b.gen_wave("DC", offset=2.0)
        vp2_hz = b.measure_dc(2.0)
        b.gen_wave("DC", offset=-2.0)
        vm2_hz = b.measure_dc(-2.0)
        b.gen_output(False)

        gain_hz = vp2_hz / 2.0
        sym_err_mv = abs(abs(vp2_hz) - abs(vm2_hz)) * 1000.0
        self._emit(report, MetricResult(
            g, "dc_zero_hz", "Zero Offset (High-Z)", v0_hz * 1000.0, "mV",
            "±40.0 mV", _check_range(v0_hz * 1000.0, -40.0, 40.0),
            "No spurious DC leakage when unloaded." if abs(v0_hz) <= 0.040 else "Excessive zero offset or leakage.",
        ))
        self._emit(report, MetricResult(
            g, "dc_gain_hz", "DC Transfer Ratio (+2 V, High-Z)", gain_hz, "ratio",
            "0.950 .. 1.030", _check_range(gain_hz, 0.95, 1.03),
            "Center conductor continuity is intact." if 0.95 <= gain_hz <= 1.03 else "Possible open circuit or excessive series loss!",
        ))
        self._emit(report, MetricResult(
            g, "dc_sym_hz", "Polarity Symmetry (+2V / -2V)", sym_err_mv, "mV",
            "≤ 40.0 mV", _check_range(sym_err_mv, 0.0, 40.0),
            "Positive/negative DC polarity symmetry is nominal.",
        ))

        # 50 ohm mode
        b.set_termination("50")
        b.gen_wave("DC", offset=2.0)
        b.gen_output(True)
        vp2_50 = b.measure_dc(2.0)
        b.gen_wave("DC", offset=-2.0)
        vm2_50 = b.measure_dc(-2.0)
        b.gen_output(False)

        ratio_50 = (abs(vp2_50) + abs(vm2_50)) / 4.0
        # 50 ohm source + 50 ohm load: V_meas/V_set = 100 / (100 + R_loop)
        # Normalized by High-Z gain to remove instrument calibration offset
        rel_ratio = ratio_50 / max(0.5, (abs(vp2_hz) + abs(vm2_hz)) / 4.0)
        r_loop = max(0.0, 100.0 * (1.0 / max(0.2, rel_ratio) - 1.0))

        self._emit(report, MetricResult(
            g, "dc_ratio_50", "DC Transfer Ratio (±2 V, 50 Ω)", ratio_50, "ratio",
            "0.900 .. 1.030", _check_range(ratio_50, 0.90, 1.03),
            "DC conduction under 50 Ω termination is healthy." if ratio_50 >= 0.90 else "Voltage drop caused by high contact/cable resistance!",
        ))
        self._emit(report, MetricResult(
            g, "r_loop", "Estimated Cable Loop Resistance", r_loop, "Ω",
            "≤ 6.00 Ω", _check_range(r_loop, 0.0, 6.0),
            f"Normal loop resistance for 75 Ω patch cable (~{r_loop:.2f} Ω)." if r_loop <= 6.0 else "High resistance — loose BNC connector or damaged conductor!",
        ))
        self.on_log(f"DC: HiZ=+2V->{vp2_hz:.3f}V, 50Ω=+2V->{vp2_50:.3f}V, R_loop≈{r_loop:.2f}Ω")

    # ------------------------------------------------------------------
    # 2. Broadband Sine Frequency Sweep (50 ohm)
    # ------------------------------------------------------------------
    def _step_sine_50(self, report: TestReportData, quick: bool = False):
        g = "2. Frequency Response (50 Ω)"
        b = self.bench
        b.set_termination("50")
        freqs = (
            [1e3, 100e3, 1e6, 5e6, 10e6, 20e6, 25e6]
            if quick else
            [100.0, 1e3, 10e3, 50e3, 100e3, 250e3, 500e3, 1e6, 2e6, 5e6, 8e6, 10e6, 12e6, 15e6, 20e6, 25e6]
        )
        rows = []
        vpp_set = 2.0
        for f in freqs:
            b.gen_wave("SIN", freq=f, vpp=vpp_set, offset=0.0)
            b.gen_output(True)
            cap = self._capture_periodic_wave(f"Sine 50 Ω — {_fmt_freq(f)}", f, vpp_set, periods=6.0, trig_level=0.15)
            fit = sine_fit(cap.t, cap.v, f, nharm=5)
            g_db = db(fit["vpp"] / vpp_set)
            thd_pct = fit["thd"] * 100.0 if not math.isnan(fit["thd"]) else NAN
            rows.append((f, fit["vpp"], g_db, thd_pct))
            self.on_log(f"  50Ω {_fmt_freq(f):>8}: Vpp={fit['vpp']:.3f}V ({g_db:+.2f} dB) THD={thd_pct:.2f}%")
        b.gen_output(False)
        report.plots_data["freq_50"] = rows

        by_f = {f: (v, gd, th) for f, v, gd, th in rows}
        gain_100 = by_f[100.0][1] if 100.0 in by_f else NAN
        gain_1k = by_f[1e3][1]
        gain_1m = by_f[1e6][1]
        gain_10m = by_f[10e6][1]
        gain_25m = by_f[25e6][1]
        dbs = [gd for _, _, gd, _ in rows]
        flatness = max(dbs) - min(dbs)
        max_thd = max(th for _, _, _, th in rows if not math.isnan(th))

        if 100.0 in by_f:
            self._emit(report, MetricResult(
                g, "il_100_50", "Low-Frequency Gain @ 100 Hz (50 Ω)", gain_100, "dB",
                "-1.00 .. +0.50 dB", _check_range(gain_100, -1.0, 0.5),
                "Lossless low-frequency (100 Hz) signal transmission.",
            ))
        self._emit(report, MetricResult(
            g, "il_1k_50", "Insertion Gain @ 1 kHz (50 Ω)", gain_1k, "dB",
            "-1.00 .. +0.50 dB", _check_range(gain_1k, -1.0, 0.5),
            "Low-frequency reference gain is nominal.",
        ))
        self._emit(report, MetricResult(
            g, "il_1m_50", "Insertion Gain @ 1 MHz (50 Ω)", gain_1m, "dB",
            "≥ -3.50 dB", _check_range(gain_1m, -3.5, 1.0),
            "1 MHz skin-effect insertion loss is within tolerance." if gain_1m >= -3.5 else "Excessive attenuation at 1 MHz!",
        ))
        self._emit(report, MetricResult(
            g, "il_10m_50", "Insertion Gain @ 10 MHz (50 Ω)", gain_10m, "dB",
            "≥ -4.50 dB", _check_range(gain_10m, -4.5, 1.0),
            "10 MHz RF transmission is healthy." if gain_10m >= -4.5 else "High cable loss at 10 MHz!",
        ))
        self._emit(report, MetricResult(
            g, "il_25m_50", "Insertion Gain @ 25 MHz (50 Ω)", gain_25m, "dB",
            "≥ -5.00 dB", _check_range(gain_25m, -5.0, 1.0),
            "25 MHz upper-band attenuation is acceptable." if gain_25m >= -5.0 else "Excessive high-frequency loss at 25 MHz!",
        ))
        self._emit(report, MetricResult(
            g, "flat_50", "In-Band Amplitude Flatness (100Hz–25MHz)", flatness, "dB",
            "≤ 4.50 dB", _check_range(flatness, 0.0, 4.5),
            "Frequency response is smooth and stable." if flatness <= 4.5 else "Excessive in-band ripple or attenuation roll-off!",
        ))
        self._emit(report, MetricResult(
            g, "thd_max_50", "Max Harmonic Distortion (THD, 50 Ω)", max_thd, "%",
            "≤ 2.50 %", _check_range(max_thd, 0.0, 2.5),
            "Cable behaves linearly (no non-linear contacts)." if max_thd <= 2.5 else "High THD — risk of oxidized or loose contact!",
        ))

    # ------------------------------------------------------------------
    # 3. Impedance & Resonance Sweep (High-Z)
    # ------------------------------------------------------------------
    def _step_sine_hz(self, report: TestReportData, quick: bool = False):
        g = "3. Impedance & Resonance (High-Z)"
        b = self.bench
        b.set_termination("hz")
        freqs = [1e3, 100e3, 1e6, 3e6, 5e6, 7e6, 10e6, 12e6, 15e6, 20e6, 25e6]
        rows = []
        vpp_set = 2.0
        for f in freqs:
            b.gen_wave("SIN", freq=f, vpp=vpp_set, offset=0.0)
            b.gen_output(True)
            cap = self._capture_periodic_wave(f"Sine High-Z — {_fmt_freq(f)}", f, vpp_set * 1.3, periods=6.0, trig_level=0.15)
            fit = sine_fit(cap.t, cap.v, f, nharm=5)
            g_db = db(fit["vpp"] / vpp_set)
            thd_pct = fit["thd"] * 100.0 if not math.isnan(fit["thd"]) else NAN
            rows.append((f, fit["vpp"], g_db, thd_pct))
            self.on_log(f"  HiZ {_fmt_freq(f):>8}: Vpp={fit['vpp']:.3f}V ({g_db:+.2f} dB)")
        b.gen_output(False)
        report.plots_data["freq_hz"] = rows

        by_f = {f: (v, gd, th) for f, v, gd, th in rows}
        gain_1k = by_f[1e3][1]
        peak_db = max(gd for f, _, gd, _ in rows if 1e6 <= f <= 10e6)
        peak_f = max((r for r in rows if 1e6 <= r[0] <= 10e6), key=lambda x: x[2])[0]
        gain_25m = by_f[25e6][1]

        self._emit(report, MetricResult(
            g, "il_1k_hz", "Reference Gain @ 1 kHz (High-Z)", gain_1k, "dB",
            "-0.50 .. +0.50 dB", _check_range(gain_1k, -0.5, 0.5),
            "Full amplitude transfer into High-Z input.",
        ))
        self._emit(report, MetricResult(
            g, "res_peak_hz", f"Standing-Wave Resonance Peak ({_fmt_freq(peak_f)})", peak_db, "dB",
            "≤ +3.50 dB", _check_range(peak_db, -1.0, 3.5),
            f"Consistent with open-terminated line behavior (λ/4 peak near {_fmt_freq(peak_f)}).",
        ))
        self._emit(report, MetricResult(
            g, "il_25m_hz", "Upper-Band Transfer @ 25 MHz (High-Z)", gain_25m, "dB",
            "≥ -6.00 dB", _check_range(gain_25m, -6.0, 3.0),
            "Capacitive loading in High-Z mode is within normal range.",
        ))

    # ------------------------------------------------------------------
    # 4. Amplitude Linearity & Dynamic Range
    # ------------------------------------------------------------------
    def _step_amp(self, report: TestReportData, quick: bool = False):
        g = "4. Amplitude Linearity"
        b = self.bench
        b.set_termination("50")
        levels = [5.0, 2.0, 1.0, 0.5, 0.2, 0.05]
        rows = []
        for vpp in levels:
            b.gen_wave("SIN", freq=100e3, vpp=vpp, offset=0.0)
            b.gen_output(True)
            cap = self._capture_periodic_wave(f"Amplitude {vpp:g} Vpp (50 Ω)", 100e3, vpp, periods=6.0, trig_level=0.12 * vpp)
            fit = sine_fit(cap.t, cap.v, 100e3, nharm=5)
            thd_pct = fit["thd"] * 100.0 if not math.isnan(fit["thd"]) else NAN
            rows.append([vpp, fit["vpp"], thd_pct])
        # Re-measure once if a range/relay switch produced an outlier
        ratios = [r[1] / r[0] for r in rows if r[0] > 0]
        med_r = float(np.median(ratios)) if ratios else 1.0
        for row in rows:
            vpp = row[0]
            if med_r > 0 and abs((row[1] / vpp) - med_r) / med_r > 0.15:
                b.gen_wave("SIN", freq=100e3, vpp=vpp, offset=0.0)
                time.sleep(0.20)
                cap = self._capture_periodic_wave(f"Amplitude {vpp:g} Vpp (Verify)", 100e3, vpp, periods=6.0, trig_level=0.12 * vpp)
                fit = sine_fit(cap.t, cap.v, 100e3, nharm=5)
                row[1] = fit["vpp"]
                row[2] = fit["thd"] * 100.0 if not math.isnan(fit["thd"]) else NAN
        b.gen_output(False)
        rows = [tuple(r) for r in rows]
        rows.sort(key=lambda r: r[0])
        report.plots_data["amp_sweep"] = rows

        xs = np.array([r[0] for r in rows])
        ys = np.array([r[1] for r in rows])
        slope = float(np.sum(xs * ys) / np.sum(xs ** 2))
        errs = np.abs(ys - slope * xs) / (slope * xs) * 100.0
        max_lin_err = float(np.max(errs))
        low_ratio = rows[0][1] / rows[0][0]
        low_thd = rows[0][2]

        # High amplitude 8 Vpp (Hi-Z)
        b.set_termination("hz")
        b.gen_wave("SIN", freq=100e3, vpp=8.0, offset=0.0)
        b.gen_output(True)
        cap_hi = self._capture_periodic_wave("High Amplitude 8 Vpp (High-Z)", 100e3, 8.0, periods=6.0, trig_level=0.5)
        fit_hi = sine_fit(cap_hi.t, cap_hi.v, 100e3, nharm=5)
        b.gen_output(False)
        hi_thd = fit_hi["thd"] * 100.0 if not math.isnan(fit_hi["thd"]) else NAN

        self._emit(report, MetricResult(
            g, "amp_lin_err", "Amplitude Linearity Error (50mV–5V)", max_lin_err, "%",
            "≤ 5.00 %", _check_range(max_lin_err, 0.0, 5.0),
            "Linear transmission across the full dynamic range." if max_lin_err <= 5.0 else "Amplitude-dependent non-linear behavior!",
        ))
        self._emit(report, MetricResult(
            g, "amp_50mv_ratio", "Low-Level Preservation (50 mVpp)", low_ratio, "ratio",
            "0.800 .. 1.100", _check_range(low_ratio, 0.80, 1.10),
            "50 mVpp low-amplitude signal transferred without distortion.",
        ))
        self._emit(report, MetricResult(
            g, "amp_50mv_thd", "Low-Level THD (50 mVpp)", low_thd, "%",
            "≤ 4.00 %", _check_range(low_thd, 0.0, 4.0),
            "Low noise and distortion at small signal levels.",
        ))
        self._emit(report, MetricResult(
            g, "amp_8v_thd", "High-Level THD (8 Vpp, High-Z)", hi_thd, "%",
            "≤ 2.00 %", _check_range(hi_thd, 0.0, 2.0),
            "Dielectric and contacts remain linear at high voltage.",
        ))

    # ------------------------------------------------------------------
    # 5. DC Offset + AC Superposition
    # ------------------------------------------------------------------
    def _step_offset(self, report: TestReportData, quick: bool = False):
        g = "5. DC Offset + AC"
        b = self.bench
        b.set_termination("50")
        ac_ratios = []
        off_errs = []
        for off in (1.5, -1.5):
            b.gen_wave("SIN", freq=100e3, vpp=1.0, offset=off)
            b.gen_output(True)
            cap = self._capture_periodic_wave(f"AC+DC Offset ({off:+.1f} V, 50 Ω)", 100e3, 1.0, periods=6.0, offset=off, trig_level=off)
            fit = sine_fit(cap.t, cap.v, 100e3, nharm=3)
            ac_ratios.append(fit["vpp"] / 1.0)
            off_errs.append(abs(fit["offset"] - off) * 1000.0)
        b.gen_output(False)

        max_off_err = max(off_errs)
        min_ac_ratio = min(ac_ratios)
        self._emit(report, MetricResult(
            g, "offs_err_50", "DC Offset Tracking Error (±1.5 V, 50 Ω)", max_off_err, "mV",
            "≤ 150.0 mV", _check_range(max_off_err, 0.0, 150.0),
            "DC bias component transferred accurately with AC signal.",
        ))
        self._emit(report, MetricResult(
            g, "offs_ac_ratio", "AC Amplitude Preservation under Offset", min_ac_ratio, "ratio",
            "≥ 0.850", _check_range(min_ac_ratio, 0.85, 1.15),
            "AC amplitude remains stable under DC bias.",
        ))

    # ------------------------------------------------------------------
    # 6. Square Wave & Edge Integrity
    # ------------------------------------------------------------------
    def _step_square(self, report: TestReportData, quick: bool = False):
        g = "6. Square Wave & Edges"
        b = self.bench

        # 1 kHz, 200 kHz, 5 MHz in 50 ohm mode
        b.set_termination("50")
        b.gen_wave("SQU", freq=1e3, vpp=2.0, offset=1.0)
        b.gen_output(True)
        cap_1k = self._capture_periodic_wave("Square 1 kHz (50 Ω)", 1e3, 2.0, periods=3.0, offset=1.0, trig_level=1.0)
        dc_1k = duty_cycle(cap_1k.t, cap_1k.v)

        b.gen_wave("SQU", freq=200e3, vpp=2.0, offset=1.0)
        cap_200k = self._capture_periodic_wave("Square 200 kHz (50 Ω)", 200e3, 2.0, periods=3.0, offset=1.0, trig_level=1.0)
        dc_200k = duty_cycle(cap_200k.t, cap_200k.v)

        # Rising and falling edges (10 ns/div, SING trigger + NORM 50 ps/pt)
        vdiv_e = b.autorange_vdiv(2.2, 1.0)
        cap_rise = self._capture_wave("Rising Edge 200 kHz (50 Ω)", tdiv=10e-9, vdiv=vdiv_e, offset=-1.0, trig_level=1.0, trig_slope="POS", trig_sweep="SING")
        em_r = edge_metrics(cap_rise.t, cap_rise.v, rising=True)

        cap_fall = self._capture_wave("Falling Edge 200 kHz (50 Ω)", tdiv=10e-9, vdiv=vdiv_e, offset=-1.0, trig_level=1.0, trig_slope="NEG", trig_sweep="SING")
        em_f = edge_metrics(cap_fall.t, cap_fall.v, rising=False)
        if math.isnan(em_f["rise"]):
            cap_fall = self._capture_wave("Falling Edge 200 kHz (Verify)", tdiv=20e-9, vdiv=vdiv_e, offset=-1.0, trig_level=1.0, trig_slope="NEG", trig_sweep="SING")
            em_f = edge_metrics(cap_fall.t, cap_fall.v, rising=False)

        # 5 MHz square
        b.gen_wave("SQU", freq=5e6, vpp=2.0, offset=1.0)
        cap_5m = self._capture_periodic_wave("Square 5 MHz (50 Ω)", 5e6, 2.0, periods=5.0, offset=1.0, trig_level=1.0)
        b5m, t5m = top_base(cap_5m.v)
        vpp_5m = t5m - b5m
        b.gen_output(False)

        tr_ns = em_r["rise"] * 1e9
        tf_ns = em_f["rise"] * 1e9
        over_pct = em_r["overshoot_pct"]

        self._emit(report, MetricResult(
            g, "sq_duty_1k", "Square Duty Cycle (1 kHz)", dc_1k["duty_pct"], "%",
            "47.0 .. 53.0 %", _check_range(dc_1k["duty_pct"], 47.0, 53.0),
            "Low-frequency square-wave symmetry preserved.",
        ))
        self._emit(report, MetricResult(
            g, "sq_tr_50", "Rise Time tr (10–90%, 50 Ω)", tr_ns, "ns",
            "≤ 18.0 ns", _check_range(tr_ns, 1.0, 18.0),
            "Fast edge transition preserved." if tr_ns <= 18.0 else "Edge slowdown — excessive capacitive load or degraded cable!",
        ))
        self._emit(report, MetricResult(
            g, "sq_tf_50", "Fall Time tf (90–10%, 50 Ω)", tf_ns, "ns",
            "≤ 18.0 ns", _check_range(tf_ns, 1.0, 18.0),
            "Falling edge transition is fast and symmetrical.",
        ))
        self._emit(report, MetricResult(
            g, "sq_over_50", "Edge Overshoot (50 Ω)", over_pct, "%",
            "≤ 20.0 %", _check_range(over_pct, 0.0, 20.0),
            "Acceptable overshoot — no excessive reflection peaking.",
        ))
        self._emit(report, MetricResult(
            g, "sq_5m_vpp", "5 MHz Square Amplitude", vpp_5m, "Vpp",
            "≥ 1.20 Vpp", _check_range(vpp_5m, 1.20, 2.50),
            "5 MHz square-wave signal level is sufficient.",
        ))

    # ------------------------------------------------------------------
    # 7. TDR-Style Step Reflection & Impedance
    # ------------------------------------------------------------------
    def _step_tdr(self, report: TestReportData, quick: bool = False):
        g = "7. TDR Reflection & Impedance"
        b = self.bench

        # 50 ohm step (20 ns/div + 1 us/div skin-effect tail)
        b.set_termination("50")
        b.gen_wave("SQU", freq=200e3, vpp=2.0, offset=1.0)
        b.gen_output(True)
        vdiv_50 = b.autorange_vdiv(2.2, 1.0)
        cap_s50 = self._capture_wave("TDR Step 50 Ω (20 ns/div)", tdiv=20e-9, vdiv=vdiv_50, offset=-1.0, trig_level=1.0, trig_slope="POS", trig_sweep="SING")
        cap_tail50 = self._capture_wave("Skin-Effect Tail 50 Ω (1 us/div)", tdiv=1e-6, vdiv=vdiv_50, offset=-1.0, trig_level=1.0, trig_slope="POS", trig_sweep="SING")
        em50 = edge_metrics(cap_s50.t, cap_s50.v, rising=True)
        sp50 = step_plateaus(cap_s50.t, cap_s50.v, em50)
        b.gen_output(False)

        # High-Z step (20 ns/div — open-end reflection profile)
        b.set_termination("hz")
        b.gen_wave("SQU", freq=200e3, vpp=2.0, offset=1.0)
        b.gen_output(True)
        vdiv_hz = b.autorange_vdiv(2.6, 1.0)
        cap_shz = self._capture_wave("TDR Step High-Z (20 ns/div)", tdiv=20e-9, vdiv=vdiv_hz, offset=-1.0, trig_level=1.0, trig_slope="POS", trig_sweep="SING")
        emhz = edge_metrics(cap_shz.t, cap_shz.v, rising=True)
        sphz = step_plateaus(cap_shz.t, cap_shz.v, emhz)
        b.gen_output(False)

        report.plots_data["step_50"] = (cap_s50.t, cap_s50.v)
        report.plots_data["step_hz"] = (cap_shz.t, cap_shz.v)
        report.plots_data["step_slow_50"] = (cap_tail50.t, cap_tail50.v)

        ripple_50 = sp50["ripple_pct"]
        v1_50 = sp50["v1"]
        vf_50 = sp50["vfinal"]
        step_ratio_50 = (v1_50 / vf_50) if (not math.isnan(v1_50) and not math.isnan(vf_50) and abs(vf_50) > 0.1) else NAN

        self._emit(report, MetricResult(
            g, "tdr_ripple_50", "Post-Step Reflection Ripple (50 Ω)", ripple_50, "%",
            "≤ 25.0 %", _check_range(ripple_50, 0.0, 25.0),
            "Clean step response along the cable (no mid-span break or splice reflection)." if ripple_50 <= 25.0 else "High step ripple — impedance discontinuity inside cable!",
        ))
        self._emit(report, MetricResult(
            g, "tdr_v1_vf", "First Plateau / Final Level Ratio (50 Ω)", step_ratio_50, "ratio",
            "Info (0.70–1.05)", "INFO",
            f"75 Ω line + skin-effect characteristic (V1={v1_50:.3f}V -> Vf={vf_50:.3f}V).",
        ))
        rtt_hz = sphz["round_trip"] * 1e9 if not math.isnan(sphz["round_trip"]) else NAN
        self._emit(report, MetricResult(
            g, "tdr_rtt_hz", "Step Transit/Reflection Time (High-Z)", rtt_hz, "ns",
            "Info", "INFO",
            "Round-trip propagation delay and source-reflection settling time.",
        ))

    # ------------------------------------------------------------------
    # 8. Pulse & Multi Duty-Cycle
    # ------------------------------------------------------------------
    def _step_pulse(self, report: TestReportData, quick: bool = False):
        g = "8. Pulse Timing"
        b = self.bench
        b.set_termination("50")
        for target in (20.0, 80.0):
            b.gen.apply_waveform(b.gen_ch, "PULS", 500e3, 2.0, 1.0, 0.0)
            time.sleep(0.05)
            b.gen.set_pulse(b.gen_ch, duty_pct=target, lead_s=8e-9, trail_s=8e-9, hold="DCYC")
            b.gen.set_frequency(b.gen_ch, 500e3)
            b.gen_output(True)
            cap = self._capture_periodic_wave(f"Pulse 500 kHz {target:.0f}%", 500e3, 2.0, periods=4.0, offset=1.0, trig_level=1.0)
            dc = duty_cycle(cap.t, cap.v)
            err = abs(dc["duty_pct"] - target) if not math.isnan(dc["duty_pct"]) else NAN
            self._emit(report, MetricResult(
                g, f"pulse_{int(target)}", f"Pulse Duty Measurement (Target {target:.0f}%)", dc["duty_pct"], "%",
                f"{target - 2.5:.1f} .. {target + 2.5:.1f} %",
                _check_range(err, 0.0, 2.5),
                f"Width={dc['width']*1e9:.1f} ns, no pulse asymmetry." if not math.isnan(dc["width"]) else "Failed to measure pulse!",
            ))
        b.gen_output(False)

    # ------------------------------------------------------------------
    # 9. Triangle / Ramp Linearity
    # ------------------------------------------------------------------
    def _step_ramp(self, report: TestReportData, quick: bool = False):
        g = "9. Ramp Linearity"
        b = self.bench
        b.set_termination("50")
        for f, lim in ((50e3, 3.5), (500e3, 5.0)):
            b.gen_wave("RAMP", freq=f, vpp=2.0, offset=0.0)
            time.sleep(0.05)
            b.gen.set_ramp_symmetry(b.gen_ch, 50.0)
            b.gen_output(True)
            cap = self._capture_periodic_wave(f"Ramp {_fmt_freq(f)}", f, 2.0, periods=5.0, trig_level=0.15)
            rl = ramp_linearity(cap.t, cap.v, f)
            if f == 50e3:
                report.plots_data["ramp_wave"] = (cap.t, cap.v)
            self._emit(report, MetricResult(
                g, f"ramp_lin_{int(f)}", f"Ramp Linearity Error ({_fmt_freq(f)})", rl["lin_err_pct"], "%",
                f"≤ {lim:.1f} %", _check_range(rl["lin_err_pct"], 0.0, lim),
                "Low slope distortion from phase/group delay.",
            ))
            if f == 50e3:
                self._emit(report, MetricResult(
                    g, "ramp_sym_50k", "Ramp Symmetry (50 kHz)", rl["sym_pct"], "%",
                    "46.0 .. 54.0 %", _check_range(rl["sym_pct"], 46.0, 54.0),
                    "Rising/falling edge symmetry preserved.",
                ))
        b.gen_output(False)

    # ------------------------------------------------------------------
    # 10. PRBS-7 Eye Diagram & Jitter
    # ------------------------------------------------------------------
    def _step_prbs(self, report: TestReportData, quick: bool = False):
        g = "10. PRBS Eye Diagram"
        b = self.bench
        b.set_termination("50")
        rates = [5e6] if quick else [5e6, 15e6]
        for br in rates:
            b.gen.set_prbs(b.gen_ch, bitrate=br, pn_type="PN7")
            b.gen.set_amplitude(b.gen_ch, 2.0)
            b.gen.set_offset(b.gen_ch, 1.0)
            b.gen_output(True)
            # 1 GSa/s RAW deep memory (14000 pts = 14 us = 70 bits @5Mbps, 210 bits @15Mbps)
            cap = self._capture_wave(
                f"PRBS-7 {br/1e6:g} Mbps",
                tdiv=1e-6, vdiv=0.5, offset=-1.0, trig_level=1.0,
                raw=True, max_points=14000,
            )
            eye = eye_analysis(cap.t, cap.v, br)
            report.plots_data[f"eye_{int(br/1e6)}"] = eye
            tag = f"{int(br/1e6)}m"
            h_lim = 55.0 if br <= 5e6 else 45.0
            w_lim = 60.0 if br <= 5e6 else 50.0
            self._emit(report, MetricResult(
                g, f"eye_h_{tag}", f"Eye Height ({br/1e6:g} Mbps)", eye["eye_height_pct"], "%",
                f"≥ {h_lim:.0f} %", _check_range(eye["eye_height_pct"], h_lim, 120.0),
                f"Wide vertical eye opening ({eye['n_bits']} bits analyzed).",
            ))
            self._emit(report, MetricResult(
                g, f"eye_w_{tag}", f"Eye Width ({br/1e6:g} Mbps)", eye["eye_width_pct"], "%",
                f"≥ {w_lim:.0f} %", _check_range(eye["eye_width_pct"], w_lim, 100.0),
                f"Adequate timing/ISI margin (jitter={eye['jitter_pp_ps']:.0f} ps).",
            ))
            if br <= 5e6:
                self._emit(report, MetricResult(
                    g, f"eye_jit_{tag}", f"Edge Jitter p-p ({br/1e6:g} Mbps)", eye["jitter_pp_ps"], "ps",
                    "≤ 35000 ps", _check_range(eye["jitter_pp_ps"], 0.0, 35000.0),
                    "Low timing jitter under 1 GSa/s sampling.",
                ))
        b.gen_output(False)

    # ------------------------------------------------------------------
    # 11. AM Modulation & Sinc Multitone
    # ------------------------------------------------------------------
    def _step_mod_arb(self, report: TestReportData, quick: bool = False):
        g = "11. Modulation & Sinc"
        b = self.bench
        b.set_termination("50")

        # AM 50%: 1 MHz carrier, 10 kHz modulation
        b.gen_wave("SIN", freq=1e6, vpp=2.0, offset=0.0)
        b.gen.config_am(b.gen_ch, True, "INT", "SIN", 10e3, 50.0)
        b.gen_output(True)
        cap_am = self._capture_wave("AM 50% (1 MHz / 10 kHz)", tdiv=20e-6, vdiv=0.5, offset=0.0, trig_level=0.35, raw=True, max_points=14000)
        b.gen.config_am(b.gen_ch, False)
        b.gen_output(False)
        am = am_envelope_metrics(cap_am.t, cap_am.v, 1e6, 10e3)
        report.plots_data["am_wave"] = (cap_am.t, cap_am.v)

        self._emit(report, MetricResult(
            g, "am_depth", "AM Envelope Depth (Target 50%)", am["depth_pct"], "%",
            "38.0 .. 62.0 %", _check_range(am["depth_pct"], 38.0, 62.0),
            "Modulation envelope transmitted without distortion.",
        ))

        # SINC multitone pulse (500 kHz, 2 Vpp)
        b.gen.select_arb_builtin(b.gen_ch, "SINC")
        b.gen.set_frequency(b.gen_ch, 500e3)
        b.gen.set_amplitude(b.gen_ch, 2.0)
        b.gen.set_offset(b.gen_ch, 0.0)
        b.gen_output(True)
        cap_sinc = self._capture_periodic_wave("SINC Multitone (500 kHz)", 500e3, 2.0, periods=3.0, trig_level=0.4)
        b.gen_output(False)
        report.plots_data["sinc_wave"] = (cap_sinc.t, cap_sinc.v)
        sinc_vpp = float(np.max(cap_sinc.v) - np.min(cap_sinc.v))
        self._emit(report, MetricResult(
            g, "sinc_vpp", "SINC Pulse Amplitude (500 kHz)", sinc_vpp, "Vpp",
            "≥ 1.25 Vpp", _check_range(sinc_vpp, 1.25, 2.50),
            "Multi-frequency pulse peak preserved.",
        ))

    # ------------------------------------------------------------------
    # 12. Shielding & Noise Immunity
    # ------------------------------------------------------------------
    def _step_noise(self, report: TestReportData, quick: bool = False):
        g = "12. Shielding & Noise"
        b = self.bench

        b.set_termination("50")
        b.gen_wave("DC", offset=0.0)
        b.gen_output(True)
        cap_n50 = self._capture_wave("Noise Floor (50 Ω)", tdiv=1e-3, vdiv=0.005, offset=0.0, trig_level=0.0, raw=True, max_points=14000, force_trig=True)
        ns50 = noise_stats(cap_n50.t, cap_n50.v)
        b.gen_output(False)

        b.set_termination("hz")
        b.gen_wave("DC", offset=0.0)
        b.gen_output(True)
        cap_nhz = self._capture_wave("Noise Floor (High-Z)", tdiv=1e-3, vdiv=0.005, offset=0.0, trig_level=0.0, raw=True, max_points=14000, force_trig=True)
        nshz = noise_stats(cap_nhz.t, cap_nhz.v)
        b.gen_output(False)

        report.plots_data["noise_50"] = ns50
        report.plots_data["noise_hz"] = nshz

        rms50 = ns50["rms"] * 1000.0
        rmshz = nshz["rms"] * 1000.0
        humhz = nshz["hum_amp"] * 1000.0

        self._emit(report, MetricResult(
            g, "noise_rms_50", "AC Noise RMS (50 Ω)", rms50, "mV",
            "≤ 2.00 mV", _check_range(rms50, 0.0, 2.0),
            "Clean noise floor in 50 Ω mode.",
        ))
        self._emit(report, MetricResult(
            g, "noise_rms_hz", "AC Noise RMS (High-Z)", rmshz, "mV",
            "≤ 4.00 mV", _check_range(rmshz, 0.0, 4.0),
            "Outer braid shield blocks EMI coupling effectively." if rmshz <= 4.0 else "High noise — broken shield or poor ground contact!",
        ))
        self._emit(report, MetricResult(
            g, "noise_hum_hz", "50/100 Hz Mains Coupling Peak (High-Z)", humhz, "mV",
            "≤ 2.50 mV", _check_range(humhz, 0.0, 2.5),
            "No mains frequency hum leakage — shield ground is solid." if humhz <= 2.5 else "Strong 50 Hz hum — BNC shield ground contact may be open!",
        ))

    # ------------------------------------------------------------------
    # Summary Comments
    # ------------------------------------------------------------------
    @staticmethod
    def _build_summary(report: TestReportData) -> list[str]:
        comments = []
        by_key = {m.key: m for m in report.metrics}
        if report.overall_pass:
            comments.append(
                f"RESULT PASS: All {report.passed_count} test parameters are within the defined quality limits."
            )
        else:
            fails = [m.name for m in report.metrics if m.status == "FAIL"]
            comments.append(
                f"RESULT FAIL: {report.failed_count} parameter(s) exceeded limits ({', '.join(fails[:5])}{'...' if len(fails) > 5 else ''})."
            )
        if "r_loop" in by_key and not math.isnan(by_key["r_loop"].value):
            comments.append(f"DC Loop Resistance: {by_key['r_loop'].value:.2f} Ω ({by_key['r_loop'].comment})")
        if "il_25m_50" in by_key and not math.isnan(by_key["il_25m_50"].value):
            comments.append(f"Broadband Attenuation: {by_key.get('il_1m_50', by_key['il_25m_50']).value:+.2f} dB at 1 MHz, {by_key['il_25m_50'].value:+.2f} dB at 25 MHz (50 Ω).")
        if "sq_tr_50" in by_key and not math.isnan(by_key["sq_tr_50"].value):
            comments.append(f"Pulse/Edge Response: Rise {by_key['sq_tr_50'].value:.2f} ns, Overshoot {by_key['sq_over_50'].value:.1f}%.")
        if "eye_h_5m" in by_key and not math.isnan(by_key["eye_h_5m"].value):
            comments.append(f"Digital Data (5 Mbps PRBS-7): Eye height {by_key['eye_h_5m'].value:.1f}%, width {by_key['eye_w_5m'].value:.1f}%.")
        if "noise_rms_hz" in by_key and not math.isnan(by_key["noise_rms_hz"].value):
            comments.append(f"Shielding Integrity: High-Z noise {by_key['noise_rms_hz'].value:.2f} mVrms, 50 Hz peak {by_key['noise_hum_hz'].value:.2f} mV.")
        return comments

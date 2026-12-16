import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bnctest.analysis import (
    am_envelope_metrics,
    duty_cycle,
    edge_metrics,
    eye_analysis,
    noise_stats,
    ramp_linearity,
    sine_fit,
    step_plateaus,
)
from bnctest.instruments import Bench
from bnctest.report import default_report_path, generate_pdf_report
from bnctest.suite import MetricResult, TestReportData


class TestAnalysis(unittest.TestCase):
    def test_sine_fit_and_thd(self):
        t = np.linspace(0.0, 5e-3, 1400, endpoint=False)
        v = 1.0 * np.sin(2 * np.pi * 1000.0 * t + 0.3) + 0.02 * np.sin(2 * np.pi * 3000.0 * t) + 0.25
        res = sine_fit(t, v, 1000.0, nharm=5)
        self.assertAlmostEqual(res["vpp"], 2.0, places=3)
        self.assertAlmostEqual(res["offset"], 0.25, places=3)
        self.assertAlmostEqual(res["thd"], 0.02, places=3)

    def test_edge_metrics_rising_and_falling(self):
        t = np.linspace(-40e-9, 100e-9, 1400)
        # tanh transition: tr_10_90 = 2.197 * tau
        tau = 4e-9 / 2.197224577
        vr = 1.0 + np.tanh(t / tau)
        er = edge_metrics(t, vr, rising=True)
        self.assertAlmostEqual(er["rise"] * 1e9, 4.0, delta=0.25)

        vf = 1.0 - np.tanh(t / tau)
        ef = edge_metrics(t, vf, rising=False)
        self.assertAlmostEqual(ef["rise"] * 1e9, 4.0, delta=0.25)

    def test_duty_cycle(self):
        t = np.linspace(0.0, 10e-6, 2000, endpoint=False)
        ph = (t * 500e3) % 1.0
        v = np.where(ph < 0.20, 2.0, 0.0)
        dc = duty_cycle(t, v)
        self.assertAlmostEqual(dc["duty_pct"], 20.0, delta=0.3)
        self.assertAlmostEqual(dc["freq"], 500e3, delta=2000.0)

    def test_ramp_linearity(self):
        t = np.linspace(0.0, 80e-6, 1400, endpoint=False)
        ph = (t * 50e3) % 1.0
        v = np.where(ph < 0.5, -1.0 + 4.0 * ph, 3.0 - 4.0 * ph)
        rl = ramp_linearity(t, v, 50e3)
        self.assertLess(rl["lin_err_pct"], 1.0)
        self.assertAlmostEqual(rl["sym_pct"], 50.0, delta=1.5)

        # Partial window fallback when only falling->rising transition is captured
        t_part = np.linspace(6e-6, 30e-6, 500, endpoint=False)
        ph_p = (t_part * 50e3) % 1.0
        v_part = np.where(ph_p < 0.5, -1.0 + 4.0 * ph_p, 3.0 - 4.0 * ph_p)
        rl_p = ramp_linearity(t_part, v_part, 50e3)
        self.assertFalse(math.isnan(rl_p["sym_pct"]))
        self.assertAlmostEqual(rl_p["sym_pct"], 50.0, delta=1.5)

    def test_eye_analysis(self):
        br = 5e6
        ui = 1.0 / br
        dt = 1e-9
        t = np.arange(0, 14000) * dt
        rng = np.random.default_rng(42)
        bits = rng.integers(0, 2, size=int(t[-1] / ui) + 5)
        idx = np.clip((t / ui).astype(int), 0, len(bits) - 1)
        # Light edge filter
        v_ideal = bits[idx] * 2.0
        kernel = np.ones(5) / 5.0
        v = np.convolve(v_ideal, kernel, mode="same")
        eye = eye_analysis(t, v, br)
        self.assertGreater(eye["eye_height_pct"], 85.0)
        self.assertGreater(eye["eye_width_pct"], 85.0)

    def test_am_envelope(self):
        t = np.linspace(0.0, 280e-6, 14000, endpoint=False)
        v = (1.0 + 0.5 * np.sin(2 * np.pi * 10e3 * t)) * np.sin(2 * np.pi * 1e6 * t)
        am = am_envelope_metrics(t, v, 1e6, 10e3)
        self.assertAlmostEqual(am["depth_pct"], 50.0, delta=2.0)

    def test_noise_stats(self):
        t = np.linspace(0.0, 14e-3, 14000, endpoint=False)
        v = 0.001 * np.sin(2 * np.pi * 50.0 * t)
        ns = noise_stats(t, v)
        self.assertAlmostEqual(ns["hum_amp"], 0.001, delta=0.0003)

    def test_step_plateaus(self):
        t = np.linspace(-20e-9, 120e-9, 1400)
        v = np.zeros_like(t)
        v[(t >= 0) & (t < 40e-9)] = 1.5
        v[t >= 40e-9] = 2.0
        em = edge_metrics(t, v, rising=True)
        sp = step_plateaus(t, v, em)
        self.assertAlmostEqual(sp["v1"], 1.5, delta=0.05)
        self.assertAlmostEqual(sp["vfinal"], 2.0, delta=0.05)
        self.assertAlmostEqual(sp["round_trip"] * 1e9, 40.0, delta=4.0)


class TestPdfReport(unittest.TestCase):
    def test_generate_pdf(self):
        rep = TestReportData(
            serial_number="BNC-TEST-001",
            operator="Engineer",
            notes="Unicode symbol test: Ohm Ω ± ≥ ≤",
            osc_idn="RIGOL TECHNOLOGIES,DS2302A,DS2D223902078,00.03.06",
            gen_idn="Rigol Technologies,DG822,DG8A242802630,00.02.06.00.01",
            overall_pass=True,
            passed_count=2,
            failed_count=0,
            metrics=[
                MetricResult("1. DC", "r_loop", "Cable Loop Resistance", 1.88, "Ω", "≤ 6.00 Ω", "PASS", "Healthy"),
                MetricResult("2. Frequency", "il_25m", "25 MHz Attenuation", -2.75, "dB", "≥ -5.00 dB", "PASS", "Nominal"),
            ],
            summary_comments=["RESULT PASS: All parameters are within limits."],
            plots_data={
                "freq_50": [(1e3, 1.96, -0.17, 0.1), (1e6, 1.59, -1.98, 0.2), (25e6, 1.46, -2.76, 0.4)],
                "freq_hz": [(1e3, 2.00, 0.0, 0.1), (7e6, 2.40, 1.59, 0.2), (25e6, 1.73, -1.25, 0.3)],
            },
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "test_report.pdf"
            generate_pdf_report(rep, out)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 10000)

    def test_optional_serial_and_channels(self):
        rep = TestReportData(serial_number="Not specified", gen_channel=1, scope_channel=2)
        with tempfile.TemporaryDirectory() as td:
            p = default_report_path(rep, Path(td))
            self.assertRegex(p.name, r"^BNC_Test_\d{8}_\d{6}\.pdf$")
            generate_pdf_report(rep, p)
            self.assertTrue(p.exists())
        b = Bench(gen_channel=1, scope_channel=2)
        self.assertEqual(b.gen_ch, 1)
        self.assertEqual(b.scope_ch, 2)


if __name__ == "__main__":
    unittest.main()

# BNC Coaxial Cable Quality Test System (`BNC-Coaxial-Cable-Tester`)

A **PyQt6** automated test and **PDF reporting** application that uses a **Rigol DG822** (USB) function/arbitrary waveform generator and a **Rigol DS2302A** (Ethernet / LAN) oscilloscope to thoroughly characterize **75 Ω BNC coaxial patch cables** across electrical, time-domain, frequency-domain, digital eye-diagram, and EMI shielding metrics.

---

## Test Bench Setup

```text
┌─────────────────────────┐     75 Ω BNC Patch Cable (DUT)     ┌─────────────────────────┐
│  Rigol DG822 (USB)      │ ═════════════════════════════════► │  Rigol DS2302A (LAN)    │
│  Channel 2 (CH2) Output │        Coaxial Test Path           │  Channel 1 (CH1) Input  │
└─────────────────────────┘                                    └─────────────────────────┘
```

- **Signal Generator:** Rigol DG822 — controlled via USB/USBTMC (`CH1` or `CH2` selectable in the UI, default `CH2`).
- **Oscilloscope:** Rigol DS2302A — controlled via Ethernet (VXI-11 / TCPIP) (`CH1` or `CH2` selectable in the UI, default `CH1`).
- **Automatic Termination Switching:** Switches both oscilloscope input impedance (`50 Ω` ↔ `1 MΩ High-Z`) and generator load (`50` ↔ `INF`) automatically per test group.

---

## Key Features

- **One-Click Setup & Launch:** `start.bat` automatically creates `.venv`, installs dependencies, and launches the desktop GUI.
- **Automatic Instrument Discovery & Channel Selection:** Scans USBTMC (`DG822`) and LAN/ARP + saved IPs (`DS2302A`); lets you choose the active generator (`CH1`/`CH2`) and oscilloscope (`CH1`/`CH2`) channels directly from the UI.
- **Optional Cable Serial No & Traceability:** Cable serial number, cable specification, operator, and inspection notes can be entered optionally (when omitted, PDF reports are timestamped automatically).
- **Live PASS / FAIL Evaluation:** Updates the measurement table row by row during execution and finishes with a clear **✔ PASS** / **✘ FAIL** verdict banner and engineering summary.
- **Interactive Plots:** Real-time tabbed visualizations for live waveform captures, broadband frequency response (`50 Ω` & `High-Z`), TDR step reflection profile, PRBS-7 eye diagram, and shielding noise FFT spectrum.
- **Automated A4 PDF Reports:** Generates an A4 engineering PDF report under `data/reports/` upon test completion (summary verdict, metadata table, full metric breakdown, and high-resolution 4-panel plots).

---

## Live Operation Screenshots

### Application GUI (Completed Test & Summary View)

![GUI Overview](docs/images/gui_overview.png)

### Oscilloscope Screen Capture (Rigol DS2302A — 200 kHz Square Wave, 50 Ω)

![Oscilloscope Screen](docs/images/oscilloscope_screen.png)

---

## Covered 12 Test Groups (Full Test Suite)

| # | Test Group | Test Stimulus | Measured Metrics |
|---|---|---|---|
| **1** | **DC Continuity & Loop Resistance** | `0 V`, `+2 V`, `-2 V` DC under High-Z and `50 Ω` | Zero offset, DC transfer ratio, polarity symmetry, estimated loop resistance $R_{\text{loop}}$ ($\Omega$) |
| **2** | **Broadband Sine Sweep (`50 Ω`)** | 16 frequencies from `100 Hz – 25 MHz`, `2 Vpp` sine | Insertion gain at `100 Hz / 1 kHz / 1 MHz / 10 MHz / 25 MHz` (dB), in-band flatness (dB), max THD (%) |
| **3** | **Impedance & Resonance (`High-Z`)** | 11 frequencies from `1 kHz – 25 MHz`, `2 Vpp` sine | $\lambda/4$ standing-wave resonance peak (dB), upper-band transfer at `25 MHz` |
| **4** | **Amplitude Linearity** | `100 kHz` sine: `50 mVpp – 5 Vpp` (`50 Ω`) & `8 Vpp` (`High-Z`) | Linearity error (%), low-level (`50 mVpp`) preservation & THD, high-voltage THD |
| **5** | **DC Offset + AC Superposition** | `100 kHz` `1 Vpp` sine + `±1.5 V` DC bias (`50 Ω`) | DC offset tracking error (mV) and AC amplitude preservation ratio |
| **6** | **Square Wave & Edge Integrity** | `1 kHz`, `200 kHz`, `5 MHz` square wave (`0..2 V`) | Duty cycle (%), rise time $t_r$ (ns), fall time $t_f$ (ns), overshoot (%), `5 MHz` amplitude |
| **7** | **TDR Step Reflection & Impedance** | `200 kHz` fast step (`50 Ω` & `High-Z`, `20 ns/div` & `1 µs/div`) | Post-step reflection ripple (%), $V_1/V_{\text{final}}$ ratio, transit/reflection time |
| **8** | **Pulse Timing** | `500 kHz` pulse at `20%` and `80%` duty (`8 ns` edges) | Measured duty cycle (%) and pulse width accuracy (ns) |
| **9** | **Triangle / Ramp Linearity** | `50 kHz` and `500 kHz` ramp (`50%` symmetry) | RMS ramp linearity error (%) and edge symmetry (%) |
| **10** | **PRBS-7 Eye Diagram & Jitter** | `5 Mbps` and `15 Mbps` `PN7` PRBS (`RAW` 14k pts @ 1 GSa/s) | Clock recovery, eye height (%), eye width (%), peak-to-peak jitter (ps) |
| **11** | **AM Modulation & Sinc Multitone** | `50%` AM (`1 MHz` / `10 kHz`) and `500 kHz` `SINC` | AM envelope depth (%) and `SINC` peak-to-peak amplitude |
| **12** | **Shielding & Noise Immunity** | `0 V` DC under `50 Ω` & `High-Z` (`5 mV/div`, `RAW` 14k) | AC noise RMS (mV), `50/100 Hz` mains coupling peak in FFT spectrum (shield ground check) |

> **Quick Verification Profile:** A `5-step (~28 s)` profile is also available for fast production screening.

---

## Sample Test Plots & Benchmark Data

The plots and measurements below come from a full 12-step hardware validation run (`111.1 s`, **PASS — 42 Passed, 0 Failed, 2 Info**) on the **Rigol DG822 (`CH2`) → 75 Ω BNC Patch Cable → Rigol DS2302A (`CH1`)** setup:

![Sample Test Plots](docs/images/sample_test_plots.png)

### Key Measured Parameters (`BNC-75-001`)

| Test Group | Parameter | Measured | Limit / Expected | Status |
|---|---|---|---|---|
| **1. DC Continuity** | Zero Offset (High-Z) | `0.880 mV` | `±40.0 mV` | **PASS** |
| **1. DC Continuity** | DC Transfer Ratio (`+2 V`, High-Z) | `0.988 ratio` | `0.950 .. 1.030` | **PASS** |
| **1. DC Continuity** | DC Transfer Ratio (`±2 V`, `50 Ω`) | `0.993 ratio` | `0.900 .. 1.030` | **PASS** |
| **1. DC Continuity** | Estimated Cable Loop Resistance ($R_{\text{loop}}$) | `0.0482 Ω` | `≤ 6.00 Ω` | **PASS** |
| **2. Frequency Response (`50 Ω`)** | Insertion Gain @ `100 Hz` / `1 kHz` | `+0.0014 dB` / `-0.0064 dB` | `-1.00 .. +0.50 dB` | **PASS** |
| **2. Frequency Response (`50 Ω`)** | Insertion Gain @ `1 MHz` / `10 MHz` / `25 MHz` | `+0.060 dB` / `-0.107 dB` / `-0.385 dB` | `≥ -5.00 dB` (`25 MHz`) | **PASS** |
| **2. Frequency Response (`50 Ω`)** | In-Band Amplitude Flatness (`100 Hz – 25 MHz`) | `0.528 dB` | `≤ 4.50 dB` | **PASS** |
| **2. Frequency Response (`50 Ω`)** | Max Harmonic Distortion (THD) | `0.330 %` | `≤ 2.50 %` | **PASS** |
| **3. Impedance & Resonance (`High-Z`)** | Standing-Wave Resonance Peak (`10 MHz`) | `+0.712 dB` | `≤ +3.50 dB` | **PASS** |
| **4. Amplitude Linearity** | Linearity Error (`50 mVpp – 5 Vpp`) | `1.814 %` | `≤ 5.00 %` | **PASS** |
| **4. Amplitude Linearity** | High-Level THD (`8 Vpp`, High-Z) | `0.206 %` | `≤ 2.00 %` | **PASS** |
| **5. DC Offset + AC** | DC Offset Tracking Error (`±1.5 V`, `50 Ω`) | `29.89 mV` | `≤ 150.0 mV` | **PASS** |
| **6. Square Wave & Edges** | Rise / Fall Time ($t_r$ / $t_f$) | `7.800 ns` / `7.800 ns` | `≤ 18.0 ns` | **PASS** |
| **6. Square Wave & Edges** | Edge Overshoot (`50 Ω`) | `2.000 %` | `≤ 20.0 %` | **PASS** |
| **7. TDR Reflection** | Post-Step Reflection Ripple (`50 Ω`) | `10.01 %` | `≤ 25.0 %` | **PASS** |
| **7. TDR Reflection** | First Plateau / Final Level Ratio | `0.936 ratio` | `Info (0.70–1.05)` | **INFO** |
| **8. Pulse Timing** | Duty Measurement (`500 kHz`, `20%` / `80%`) | `19.99 %` / `80.00 %` | `±2.5 %` | **PASS** |
| **9. Ramp Linearity** | `50 kHz` Ramp Linearity Error / Symmetry | `0.891 %` / `50.12 %` | `≤ 3.5 %` / `46..54 %` | **PASS** |
| **10. PRBS Eye Diagram** | `5 Mbps` Eye Height / Width | `99.00 %` / `99.87 %` | `≥ 55 %` / `≥ 60 %` | **PASS** |
| **10. PRBS Eye Diagram** | `5 Mbps` Edge Jitter (p-p) | `256.91 ps` | `≤ 35000 ps` | **PASS** |
| **10. PRBS Eye Diagram** | `15 Mbps` Eye Height / Width | `98.00 %` / `99.72 %` | `≥ 45 %` / `≥ 50 %` | **PASS** |
| **11. Modulation & Sinc** | AM Depth (`50%`) / `SINC` Amplitude | `48.45 %` / `1.980 Vpp` | `38..62 %` / `≥ 1.25 Vpp` | **PASS** |
| **12. Shielding & Noise** | AC Noise RMS (`50 Ω` / High-Z) | `0.133 mV` / `0.162 mV` | `≤ 2.00 mV` / `≤ 4.00 mV` | **PASS** |
| **12. Shielding & Noise** | `50/100 Hz` Mains Coupling Peak | `0.0335 mV` | `≤ 2.50 mV` | **PASS** |

### Sample Frequency Sweep Data (`2 Vpp` Sine)

| Frequency | `50 Ω` Measured (`Vpp`) | `50 Ω` Gain (`dB`) | `50 Ω` THD (`%`) | `High-Z` Measured (`Vpp`) | `High-Z` Gain (`dB`) |
|---|---|---|---|---|---|
| `100 Hz` | `2.000 V` | `+0.00 dB` | `0.09 %` | — | — |
| `1 kHz` | `1.999 V` | `-0.01 dB` | `0.17 %` | `1.999 V` | `-0.01 dB` |
| `100 kHz` | `2.033 V` | `+0.14 dB` | `0.14 %` | `2.028 V` | `+0.12 dB` |
| `1 MHz` | `2.014 V` | `+0.06 dB` | `0.14 %` | `2.032 V` | `+0.14 dB` |
| `5 MHz` | `1.997 V` | `-0.01 dB` | `0.26 %` | `2.064 V` | `+0.28 dB` |
| `10 MHz` | `1.975 V` | `-0.11 dB` | `0.23 %` | `2.171 V` | `+0.71 dB` |
| `15 MHz` | `1.953 V` | `-0.21 dB` | `0.24 %` | `2.325 V` | `+1.31 dB` |
| `20 MHz` | `1.933 V` | `-0.30 dB` | `0.25 %` | `2.473 V` | `+1.84 dB` |
| `25 MHz` | `1.913 V` | `-0.38 dB` | `0.26 %` | `2.532 V` | `+2.05 dB` |

---

## Installation & Usage

### Requirements
- Windows 10 / 11 + Python 3.11+
- NI-VISA (for USBTMC and TCPIP/VXI-11 instrument communication)
- Python packages ([`requirements.txt`](requirements.txt)): `PyQt6`, `pyvisa`, `numpy`, `pillow`, `matplotlib`, `reportlab`

### Launching
- **Launch the GUI (recommended):**
  ```bat
  start.bat
  ```
- **Launch with console logs:**
  ```bat
  start.bat --console
  ```
- **Create `.venv` and install dependencies only:**
  ```bat
  start.bat --setup-only
  ```
- **Rebuild `.venv` from scratch:**
  ```bat
  start.bat --reinstall
  ```

---

## Repository Layout

```text
bnc-kablo-tester/
├── start.bat                   # Virtual environment (.venv) setup and GUI launcher
├── requirements.txt            # Python dependencies
├── README.md
├── assets/
│   └── app_icon.ico            # Application icon
├── docs/
│   └── images/                 # Live GUI, oscilloscope screen, and sample plot images
├── data/
│   └── reports/                # Generated A4 PDF test reports
├── src/
│   └── bnctest/
│       ├── __init__.py
│       ├── app.py              # PyQt6 GUI (BncTestWindow)
│       ├── instruments.py      # Bench abstraction (discovery, termination, NORM/RAW capture)
│       ├── analysis.py         # Pure-NumPy signal processing and metric extraction
│       ├── suite.py            # 12-step test suite and PASS/FAIL evaluation engine
│       ├── report.py           # ReportLab + Matplotlib A4 PDF report generator
│       ├── ui_theme.py         # Dark QSS theme and WheelGuard filter
│       └── drivers/            # Rigol DG822 and Rigol DS2302A VISA/SCPI drivers
│           ├── __init__.py
│           ├── visa_device.py
│           ├── oscilloscope.py
│           ├── rigol_ds2000a.py
│           └── rigol_dg822.py
└── tests/
    └── test_bnctest.py         # Analysis and PDF generation unit tests
```

---

## Unit Tests

To verify signal analysis functions and PDF report generation without hardware attached:

```powershell
.\.venv\Scripts\python.exe -m unittest tests\test_bnctest.py -v
```

---

## Support / Donate

Enjoying this project? Instead of buying me a coffee, please consider supporting LÖSEV (Foundation for Children with Leukemia) with a donation.

- [Donate to LÖSEV (English)](https://www.losev.org.tr/v6/en)
- [Donate to LÖSEV (Direct Page — TR)](https://www.losev.org.tr/bagis)

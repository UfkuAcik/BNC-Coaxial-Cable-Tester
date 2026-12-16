import math
import re
import time

import numpy as np

from .visa_device import VisaDevice, parse_ieee_block

_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

# Waveform grid pixel area inside Rigol DS2302A (800x480 BMP)
SCREEN_GEOMETRY = (800.0, 480.0, 56.0, 35.0, 700.0, 400.0)
GRID_PX_W = 699.0  # CAX / CBX: 0..699 (700 px = 14 div, 50 px/div)
GRID_PX_H = 399.0  # CAY / CBY: 0..399 (400 px = 8 div, 50 px/div)

DS2000A_TIME_DIVS = [
    "1ns", "2ns", "5ns", "10ns", "20ns", "50ns",
    "100ns", "200ns", "500ns",
    "1us", "2us", "5us", "10us", "20us", "50us",
    "100us", "200us", "500us",
    "1ms", "2ms", "5ms", "10ms", "20ms", "50ms",
    "100ms", "200ms", "500ms",
    "1s", "2s", "5s", "10s", "20s", "50s",
    "100s", "200s", "500s", "1000s",
]

DS2000A_VOLT_DIVS = [
    "500uV", "1mV", "2mV", "5mV", "10mV", "20mV", "50mV",
    "100mV", "200mV", "500mV",
    "1V", "2V", "5V", "10V", "20V", "50V", "100V",
]

DS2000A_COUPLINGS = ["DC", "AC", "GND"]
DS2000A_PROBES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
DS2000A_BWLS = ["OFF", "20M", "100M"]
DS2000A_IMPS = {"1 MΩ": "OMEG", "50 Ω": "FIFT"}
DS2000A_UNITS = ["VOLT", "WATT", "AMP", "UNKN"]

DS2000A_ACQ_TYPES = ["NORM", "AVER", "PEAK", "HRES"]
DS2000A_AVERS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
DS2000A_MDEPS = ["AUTO", "14000", "140000", "1400000", "14000000", "56000000",
                 "7000", "70000", "700000", "7000000", "28000000"]

DS2000A_TRIG_MODES = [
    "EDGE", "PULS", "SLOP", "VID", "PATT", "RUNT", "WIND",
    "NEDG", "SHOL", "DEL", "TIM", "DUR", "RS232", "IIC", "SPI", "CAN",
]
DS2000A_TRIG_SWE = ["AUTO", "NORM", "SING"]
DS2000A_TRIG_COUP = ["DC", "AC", "LFR", "HFR"]

DS2000A_PERSISTENCE = ["MIN", "0.1", "0.2", "0.5", "1", "2", "5", "INF"]
DS2000A_FFT_WINDOWS = ["RECT", "BLAC", "HANN", "HAMM", "FLAT", "TRI"]
DS2000A_MATH_MODES = ["OFF", "ADD", "SUBT", "MULT", "DIV", "FFT", "LOG", "ADV"]
DS2000A_BUS_MODES = ["PAR", "RS232", "IIC", "SPI", "CAN"]
DS2000A_BUS_FORMATS = ["HEX", "ASC", "DEC", "BIN", "LINE"]
DS2000A_REF_COLORS = ["GRAY", "GREE", "LBLU", "MAG", "ORAN"]

# (scpi_code, label, unit, two_channel)
DS2000A_MEASURE_DEFS = [
    ("FREQ", "Frequency", "Hz", False),
    ("PER", "Period", "s", False),
    ("VPP", "Vpp (Peak-Peak)", "V", False),
    ("VMAX", "Vmax", "V", False),
    ("VMIN", "Vmin", "V", False),
    ("VAVG", "Vavg (Mean)", "V", False),
    ("VRMS", "Vrms", "V", False),
    ("VTOP", "Vtop (High Level)", "V", False),
    ("VBAS", "Vbase (Base Level)", "V", False),
    ("VAMP", "Vamp (Amplitude)", "V", False),
    ("OVER", "Overshoot (%)", "%", False),
    ("PRES", "Preshoot (%)", "%", False),
    ("RTIM", "Rise Time", "s", False),
    ("FTIM", "Fall Time", "s", False),
    ("PWID", "+Pulse Width", "s", False),
    ("NWID", "-Pulse Width", "s", False),
    ("PDUT", "+Duty Cycle (%)", "%", False),
    ("NDUT", "-Duty Cycle (%)", "%", False),
    ("MAR", "Area", "Vs", False),
    ("MPAR", "Period Area", "Vs", False),
    ("RDEL", "Rising Delay (CH1->CH2)", "s", True),
    ("FDEL", "Falling Delay (CH1->CH2)", "s", True),
    ("RPH", "Rising Phase (CH1->CH2)", "°", True),
    ("FPH", "Falling Phase (CH1->CH2)", "°", True),
]

_MEASURE_ALIASES = {
    "PKPK": "VPP",
    "MAX": "VMAX",
    "MIN": "VMIN",
    "RMS": "VRMS",
}

_UNIT_MULTS = {
    "f": 1e-15, "p": 1e-12, "n": 1e-9,
    "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
    "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9,
}

_MATH_NODE_MAP = {
    "ADD": "ADD",
    "SUBT": "SUB",
    "SUB": "SUB",
    "MULT": "MULT",
    "MUL": "MULT",
    "DIV": "DIV",
    "LOG": "LOG",
    "FFT": "FFT",
    "ADV": "ADV",
}


def parse_eng_value(token: str) -> float:
    """'500uV' -> 5e-4, '1.000000e-03' -> 0.001, '9.9e37' -> nan."""
    if token is None:
        return float("nan")
    t = str(token).strip()
    if not t:
        return float("nan")
    m = _NUM_RE.match(t)
    if not m:
        return float("nan")
    v = float(m.group(0))
    if abs(v) >= 1e35:  # Rigol invalid measurement sentinel (9.9e37)
        return float("nan")
    rest = t[m.end():].strip().lower()
    if rest:
        if rest.startswith("meg"):
            v *= 1e6
        elif rest[0] in _UNIT_MULTS:
            v *= _UNIT_MULTS[rest[0]]
        elif rest[0] == "m" and not rest.startswith("ms") and not rest.startswith("mv"):
            v *= 1e-3
    return v


def _fmt_num(val: float) -> str:
    return f"{float(val):.6g}"


def _ch_name(ch) -> str:
    if isinstance(ch, int):
        return f"CHAN{ch}"
    s = str(ch).strip().upper()
    if s in ("1", "2"):
        return f"CHAN{s}"
    if s in ("CH1", "CH2"):
        return f"CHAN{s[-1]}"
    return s


class RigolDS2000ADriver:
    """Rigol DS2000A / MSO2000A (DS2302A) full SCPI driver.

    All commands verified on live Rigol DS2302A (FW 00.03.06):
    - Cursors are pixel-based (:CURS:MAN:CAX/CBX 0..699, CAY/CBY 0..399).
    - Measurements use direct sub-nodes (:MEAS:<ITEM>? CHAN<n>).
    - Math subsystem is under :CALC, Decode subsystem under :BUS1 / :BUS2.
    - Mask stop-on-fail is :MASK:SOO, waveform record interval is :FUNC:WREC:INT.
    """

    CURSOR_KEYS = {"X1": "CAX", "X2": "CBX", "Y1": "CAY", "Y2": "CBY"}
    _LEGACY_KEY_MAP = {
        "TDIF": "CAX", "TREF": "CBX", "VDIF": "CAY", "VREF": "CBY",
        "X1": "CAX", "X2": "CBX", "Y1": "CAY", "Y2": "CBY",
        "CAX": "CAX", "CBX": "CBX", "CAY": "CAY", "CBY": "CBY",
    }

    def __init__(self, dev: VisaDevice):
        self.dev = dev
        self.channel_count = 2
        self.screen_geometry = SCREEN_GEOMETRY
        self.supports_live_run_monitor = True
        self._wav_fast_ready = False

    # ------------------------------------------------------------------
    # Standard Oscilloscope Interface (OscTab / CursorMonitor compatible)
    # ------------------------------------------------------------------
    def set_time_div(self, tdiv: str):
        val = parse_eng_value(tdiv)
        if math.isnan(val):
            raise ValueError(f"Invalid Time/div: {tdiv!r}")
        self.dev.write(f":TIM:MAIN:SCAL {_fmt_num(val)}")

    def get_tdiv(self) -> float:
        v = parse_eng_value(self.dev.query(":TIM:MAIN:SCAL?"))
        if math.isnan(v):
            raise ValueError("Time/div read failed")
        return v

    def set_vdiv(self, channel: int, vdiv: str):
        val = parse_eng_value(vdiv)
        if math.isnan(val):
            raise ValueError(f"Invalid V/div: {vdiv!r}")
        self.dev.write(f":CHAN{channel}:SCAL {_fmt_num(val)}")

    def get_vdiv(self, channel: int) -> float:
        v = parse_eng_value(self.dev.query(f":CHAN{channel}:SCAL?"))
        if math.isnan(v):
            raise ValueError(f"Failed to read CH{channel} V/div")
        return v

    def set_offset(self, channel: int, offset: float):
        self.dev.write(f":CHAN{channel}:OFFS {_fmt_num(offset)}")

    def get_ofst(self, channel: int) -> float:
        v = parse_eng_value(self.dev.query(f":CHAN{channel}:OFFS?"))
        if math.isnan(v):
            raise ValueError(f"Failed to read CH{channel} offset")
        return v

    def set_coupling(self, channel: int, coupling: str):
        cmap = {"D1M": "DC", "A1M": "AC", "DC": "DC", "AC": "AC", "GND": "GND"}
        c = cmap.get(coupling.strip().upper(), coupling.strip().upper())
        self.dev.write(f":CHAN{channel}:COUP {c}")

    def set_channel(self, channel: int, on: bool):
        self.dev.write(f":CHAN{channel}:DISP {'ON' if on else 'OFF'}")

    def set_trigger(self, channel: int, level: float, slope: str, edge_source="SR"):
        smap = {"POS": "POS", "NEG": "NEG", "RFAL": "RFAL"}
        sl = smap.get(slope.strip().upper(), "POS")
        with self.dev._lock:
            self.dev.write(":TRIG:MODE EDGE")
            self.dev.write(f":TRIG:EDG:SOUR {_ch_name(channel)}")
            self.dev.write(f":TRIG:EDG:SLOP {sl}")
            self.dev.write(f":TRIG:EDG:LEV {_fmt_num(level)}")

    def set_trigger_mode(self, mode: str):
        m = (mode or "").strip().upper()
        with self.dev._lock:
            if m == "STOP":
                self.dev.write(":STOP")
            elif m == "SINGLE":
                self.dev.write(":SING")
            elif m == "NORM":
                self.dev.write(":TRIG:SWE NORM")
                self.dev.write(":RUN")
            elif m == "AUTO":
                self.dev.write(":TRIG:SWE AUTO")
                self.dev.write(":RUN")
            elif m == "RUN":
                self.dev.write(":RUN")
            else:
                self.dev.write(f":TRIG:SWE {m}")

    def get_trigger_mode(self) -> str:
        resp = self.dev.query(":TRIG:STAT?").strip().upper()
        if not resp:
            raise ValueError("Empty :TRIG:STAT? response")
        if "STOP" in resp:
            return "STOP"
        if "WAIT" in resp or "RUN" in resp or "AUTO" in resp or "TD" in resp:
            swe = self.dev.query(":TRIG:SWE?").strip().upper()
            if swe == "SING" and "WAIT" in resp:
                return "SINGLE"
            return "RUN"
        return "RUN"

    def get_trigger_status(self) -> str:
        return self.dev.query(":TRIG:STAT?").strip().upper()

    def arm(self):
        self.dev.write(":SING")

    def set_default(self):
        self._wav_fast_ready = False
        self.dev.write("*RST")

    def measure(self, channel: int, item: str) -> float:
        code = _MEASURE_ALIASES.get(item.strip().upper(), item.strip().upper())
        if code in ("RDEL", "FDEL", "RPH", "FPH"):
            other = 2 if channel == 1 else 1
            resp = self.dev.query(f":MEAS:{code}? CHAN{channel},CHAN{other}")
        else:
            resp = self.dev.query(f":MEAS:{code}? CHAN{channel}")
        return parse_eng_value(resp)

    def measure_many(self, channel: int, items) -> dict:
        out = {}
        with self.dev._lock:
            for item in items:
                out[item] = self.measure(channel, item)
        return out

    # ------------------------------------------------------------------
    # Cursors (div 0..14 / 0..8 <-> Rigol pixels 0..699 / 0..399)
    # ------------------------------------------------------------------
    def _resolve_cursor_key(self, key: str) -> str:
        k = (key or "").strip().upper()
        if k not in self._LEGACY_KEY_MAP:
            raise ValueError(f"Unknown cursor key: {key!r}")
        return self._LEGACY_KEY_MAP[k]

    def set_cursor_mode(self, mode: str):
        mmap = {"MANUAL": "MAN", "MAN": "MAN", "TRACK": "TRAC", "TRAC": "TRAC",
                "OFF": "OFF", "AUTO": "AUTO", "XY": "XY"}
        m = mmap.get((mode or "").strip().upper(), mode.strip().upper())
        self.dev.write(f":CURS:MODE {m}")

    def get_cursor_mode(self) -> str:
        return self.dev.query(":CURS:MODE?").strip().upper()

    def set_cursor_type(self, ctype: str):
        t = (ctype or "").strip().upper()
        if t == "X":
            with self.dev._lock:
                self.dev.write(":CURS:MODE MAN")
                self.dev.write(":CURS:MAN:TYPE TIME")
        elif t == "Y":
            with self.dev._lock:
                self.dev.write(":CURS:MODE MAN")
                self.dev.write(":CURS:MAN:TYPE AMPL")
        elif t in ("X-Y", "XY"):
            self.dev.write(":CURS:MODE MAN")
        elif t in ("TIME", "AMPL"):
            with self.dev._lock:
                self.dev.write(":CURS:MODE MAN")
                self.dev.write(f":CURS:MAN:TYPE {t}")

    def set_cursor_source(self, source: str):
        self.dev.write(f":CURS:MAN:SOUR {_ch_name(source)}")

    def set_cursor_units(self, tunit: str = None, vunit: str = None):
        with self.dev._lock:
            if tunit:
                self.dev.write(f":CURS:MAN:TUN {tunit.strip().upper()}")
            if vunit:
                self.dev.write(f":CURS:MAN:VUN {vunit.strip().upper()}")

    def set_track_sources(self, s1: str, s2: str):
        with self.dev._lock:
            self.dev.write(f":CURS:TRAC:SOUR1 {_ch_name(s1)}")
            self.dev.write(f":CURS:TRAC:SOUR2 {_ch_name(s2)}")

    def set_cursor_pixel(self, key: str, px: int):
        rkey = self._resolve_cursor_key(key)
        hi = int(GRID_PX_W) if rkey in ("CAX", "CBX") else int(GRID_PX_H)
        clamped = max(0, min(hi, int(round(px))))
        mode = self.get_cursor_mode()
        if mode == "TRAC" and rkey in ("CAX", "CBX"):
            self.dev.write(f":CURS:TRAC:{rkey} {clamped}")
        else:
            if mode == "OFF":
                self.dev.write(":CURS:MODE MAN")
            self.dev.write(f":CURS:MAN:{rkey} {clamped}")

    def get_cursor_pixel(self, key: str) -> int:
        rkey = self._resolve_cursor_key(key)
        resp = self.dev.query(f":CURS:MAN:{rkey}?")
        v = parse_eng_value(resp)
        if math.isnan(v):
            raise ValueError(f"Failed to read cursor pixel ({rkey}): {resp!r}")
        return int(round(v))

    def get_cursor_pos(self, channel: int, key: str) -> float:
        rkey = self._resolve_cursor_key(key)
        px = self.get_cursor_pixel(rkey)
        if rkey in ("CAX", "CBX"):
            return px / GRID_PX_W * 14.0
        return px / GRID_PX_H * 8.0

    def set_cursor_pos(self, channel: int, key: str, pos: float):
        rkey = self._resolve_cursor_key(key)
        if rkey in ("CAX", "CBX"):
            px = int(round(max(0.0, min(14.0, pos)) / 14.0 * GRID_PX_W))
        else:
            px = int(round(max(0.0, min(8.0, pos)) / 8.0 * GRID_PX_H))
        with self.dev._lock:
            mode = self.get_cursor_mode()
            if mode == "OFF":
                self.dev.write(":CURS:MODE MAN")
            elif mode == "TRAC" and rkey in ("CAX", "CBX"):
                self.dev.write(f":CURS:TRAC:{rkey} {px}")
                return
            self.dev.write(f":CURS:MAN:{rkey} {px}")

    def set_cursor_pair(self, channel: int, key_a: str, pos_a: float,
                        key_b: str, pos_b: float):
        with self.dev._lock:
            self.set_cursor_pos(channel, key_a, pos_a)
            self.set_cursor_pos(channel, key_b, pos_b)

    def restore_active_cursor(self, channel: int, cursor: str):
        # On DS2302A selecting TYPE TIME/AMPL updates the active cursor pair
        if cursor.upper().startswith("X"):
            self.dev.write(":CURS:MAN:TYPE TIME")
        else:
            self.dev.write(":CURS:MAN:TYPE AMPL")

    def nudge_cursor(self, channel: int, cursor: str, direction: int, steps: int = 1) -> float:
        rkey = self._resolve_cursor_key(cursor)
        is_x = rkey in ("CAX", "CBX")
        max_div = 14.0 if is_x else 8.0
        n = max(1, abs(int(steps)))
        with self.dev._lock:
            pos = self.get_cursor_pos(channel, rkey)
            new_pos = max(0.0, min(max_div, pos + direction * 0.1 * n))
            self.set_cursor_pos(channel, rkey, new_pos)
        return new_pos

    def read_cursor_values(self, channel: int) -> dict:
        with self.dev._lock:
            mode = self.get_cursor_mode()
            if mode == "TRAC":
                ax = parse_eng_value(self.dev.query(":CURS:TRAC:AXV?"))
                bx = parse_eng_value(self.dev.query(":CURS:TRAC:BXV?"))
                ay = parse_eng_value(self.dev.query(":CURS:TRAC:AYV?"))
                by = parse_eng_value(self.dev.query(":CURS:TRAC:BYV?"))
                dx = parse_eng_value(self.dev.query(":CURS:TRAC:XDEL?"))
                ixd = parse_eng_value(self.dev.query(":CURS:TRAC:IXD?"))
                dy = parse_eng_value(self.dev.query(":CURS:TRAC:YDEL?"))
                cax = parse_eng_value(self.dev.query(":CURS:TRAC:CAX?"))
                cbx = parse_eng_value(self.dev.query(":CURS:TRAC:CBX?"))
                cay = parse_eng_value(self.dev.query(":CURS:MAN:CAY?"))
                cby = parse_eng_value(self.dev.query(":CURS:MAN:CBY?"))
            else:
                ax = parse_eng_value(self.dev.query(":CURS:MAN:AXV?"))
                bx = parse_eng_value(self.dev.query(":CURS:MAN:BXV?"))
                ay = parse_eng_value(self.dev.query(":CURS:MAN:AYV?"))
                by = parse_eng_value(self.dev.query(":CURS:MAN:BYV?"))
                dx = parse_eng_value(self.dev.query(":CURS:MAN:XDEL?"))
                ixd = parse_eng_value(self.dev.query(":CURS:MAN:IXD?"))
                dy = parse_eng_value(self.dev.query(":CURS:MAN:YDEL?"))
                cax = parse_eng_value(self.dev.query(":CURS:MAN:CAX?"))
                cbx = parse_eng_value(self.dev.query(":CURS:MAN:CBX?"))
                cay = parse_eng_value(self.dev.query(":CURS:MAN:CAY?"))
                cby = parse_eng_value(self.dev.query(":CURS:MAN:CBY?"))
        return {
            "mode": mode,
            "x1": ax, "x2": bx, "dt": dx, "inv_dt": ixd,
            "y1": ay, "y2": by, "dv": dy,
            "cax": cax, "cbx": cbx, "cay": cay, "cby": cby,
        }

    # ------------------------------------------------------------------
    # Screenshot and Fast / Deep-Memory Waveform Capture
    # ------------------------------------------------------------------
    def screenshot(self) -> bytes:
        img = self.dev.query_ieee_block(":DISP:DATA?", timeout=10000)
        if not img:
            img = self.dev.query_ieee_block(":DISPLAY:DATA?", timeout=10000)
        if img and not (img.startswith(b"BM") or img.startswith(b"\x89PNG")):
            for marker in (b"BM", b"\x89PNG"):
                idx = img.find(marker)
                if idx != -1:
                    img = img[idx:]
                    break
        if not img or not (img.startswith(b"BM") or img.startswith(b"\x89PNG")):
            raise ValueError(f"Expected BMP/PNG image data not received (length={len(img)})")
        return img

    def _read_norm_channel(self, channel: int):
        """Quickly reads single-channel NORM/BYTE waveform under lock."""
        if not self._wav_fast_ready:
            self.dev.write(":WAV:MODE NORM")
            self.dev.write(":WAV:FORM BYTE")
            self._wav_fast_ready = True
        self.dev.write(f":WAV:SOUR CHAN{channel}")
        pre_str = self.dev.query(":WAV:PRE?")
        parts = [float(x) for x in pre_str.split(",") if x.strip()]
        if len(parts) < 10:
            raise ValueError(f"Incomplete :WAV:PRE? response: {pre_str!r}")
        _, _, pts, _, xinc, xorig, xref, yinc, yorig, yref = parts[:10]

        raw_block = self.dev.query_binary(":WAV:DATA?", timeout=5000)
        payload = parse_ieee_block(raw_block)
        if not payload:
            raise ValueError(f"CH{channel} waveform data returned empty")

        arr = np.frombuffer(payload, dtype=np.uint8).astype(np.float64)
        volts = (arr - yref - yorig) * yinc
        t = xorig + (np.arange(len(arr), dtype=np.float64) - xref) * xinc
        vdiv = yinc * 25.0
        ofst = yorig * yinc
        tdiv = (pts * xinc) / 14.0 if pts > 0 else xinc * 100.0
        toff = xorig + (pts * xinc) / 2.0
        return t, volts, vdiv, ofst, tdiv, toff

    def get_waveform(self, channel: int):
        """Returns (t[s], v[V], vdiv, ofst)."""
        with self.dev._lock:
            self._wav_fast_ready = False
            t, volts, vdiv, ofst, _tdiv, _toff = self._read_norm_channel(channel)
        return t, volts, vdiv, ofst

    def get_live_frame(self, channels=(1, 2), include_cursors: bool = True) -> dict:
        """Reads all enabled channels, trigger, and cursor info for live monitoring."""
        frame = {
            "channels": {},
            "tdiv": float("nan"),
            "toff": 0.0,
            "trig_status": "",
            "trig_level": float("nan"),
            "trig_source": "",
            "cursors": None,
            "timestamp": time.perf_counter(),
        }
        with self.dev._lock:
            frame["trig_status"] = self.dev.query(":TRIG:STAT?").strip().upper()
            frame["trig_source"] = self.dev.query(":TRIG:EDG:SOUR?").strip().upper()
            frame["trig_level"] = parse_eng_value(self.dev.query(":TRIG:EDG:LEV?"))

            for ch in channels:
                disp = self.dev.query(f":CHAN{ch}:DISP?").strip()
                if disp not in ("1", "ON"):
                    continue
                try:
                    t, v, vdiv, ofst, tdiv, toff = self._read_norm_channel(ch)
                    frame["channels"][ch] = {
                        "t": t, "v": v, "vdiv": vdiv, "ofst": ofst,
                    }
                    if math.isnan(frame["tdiv"]):
                        frame["tdiv"] = tdiv
                        frame["toff"] = toff
                except Exception:
                    pass

            if math.isnan(frame["tdiv"]):
                frame["tdiv"] = parse_eng_value(self.dev.query(":TIM:MAIN:SCAL?"))
                toff = parse_eng_value(self.dev.query(":TIM:MAIN:OFFS?"))
                frame["toff"] = 0.0 if math.isnan(toff) else toff

            if include_cursors:
                mode = self.get_cursor_mode()
                if mode == "TRAC":
                    cax = parse_eng_value(self.dev.query(":CURS:TRAC:CAX?"))
                    cbx = parse_eng_value(self.dev.query(":CURS:TRAC:CBX?"))
                    cay = parse_eng_value(self.dev.query(":CURS:MAN:CAY?"))
                    cby = parse_eng_value(self.dev.query(":CURS:MAN:CBY?"))
                    axv = parse_eng_value(self.dev.query(":CURS:TRAC:AXV?"))
                    bxv = parse_eng_value(self.dev.query(":CURS:TRAC:BXV?"))
                    ayv = parse_eng_value(self.dev.query(":CURS:TRAC:AYV?"))
                    byv = parse_eng_value(self.dev.query(":CURS:TRAC:BYV?"))
                    dx = parse_eng_value(self.dev.query(":CURS:TRAC:XDEL?"))
                    ixd = parse_eng_value(self.dev.query(":CURS:TRAC:IXD?"))
                    dy = parse_eng_value(self.dev.query(":CURS:TRAC:YDEL?"))
                elif mode != "OFF":
                    cax = parse_eng_value(self.dev.query(":CURS:MAN:CAX?"))
                    cbx = parse_eng_value(self.dev.query(":CURS:MAN:CBX?"))
                    cay = parse_eng_value(self.dev.query(":CURS:MAN:CAY?"))
                    cby = parse_eng_value(self.dev.query(":CURS:MAN:CBY?"))
                    axv = parse_eng_value(self.dev.query(":CURS:MAN:AXV?"))
                    bxv = parse_eng_value(self.dev.query(":CURS:MAN:BXV?"))
                    ayv = parse_eng_value(self.dev.query(":CURS:MAN:AYV?"))
                    byv = parse_eng_value(self.dev.query(":CURS:MAN:BYV?"))
                    dx = parse_eng_value(self.dev.query(":CURS:MAN:XDEL?"))
                    ixd = parse_eng_value(self.dev.query(":CURS:MAN:IXD?"))
                    dy = parse_eng_value(self.dev.query(":CURS:MAN:YDEL?"))
                else:
                    cax = cbx = cay = cby = float("nan")
                    axv = bxv = ayv = byv = dx = ixd = dy = float("nan")

                frame["cursors"] = {
                    "mode": mode,
                    "type": self.dev.query(":CURS:MAN:TYPE?").strip().upper(),
                    "cax": cax, "cbx": cbx, "cay": cay, "cby": cby,
                    "x1": axv, "x2": bxv, "dt": dx, "inv_dt": ixd,
                    "y1": ayv, "y2": byv, "dv": dy,
                }
        return frame

    def get_deep_waveform(self, channel: int, max_points: int = None):
        """Reads deep memory (RAW) in chunks when STOPped; falls back to NORM while RUNning."""
        with self.dev._lock:
            self._wav_fast_ready = False
            status = self.get_trigger_status()
            if "STOP" not in status:
                t, volts, _vdiv, _ofst, _tdiv, _toff = self._read_norm_channel(channel)
                self._wav_fast_ready = False
                return t, volts

            self.dev.write(f":WAV:SOUR CHAN{channel}")
            self.dev.write(":WAV:MODE RAW")
            self.dev.write(":WAV:FORM BYTE")
            pre_str = self.dev.query(":WAV:PRE?")
            parts = [float(x) for x in pre_str.split(",") if x.strip()]
            if len(parts) < 10:
                raise ValueError(f"Incomplete :WAV:PRE? response: {pre_str!r}")
            _, _, total_pts, _, xinc, xorig, xref, yinc, yorig, yref = parts[:10]
            total_pts = int(total_pts)
            if max_points is not None:
                total_pts = min(total_pts, int(max_points))
            if total_pts <= 0:
                raise ValueError("Deep memory point count is 0")

            chunk_size = 250000
            bufs = []
            start = 1
            while start <= total_pts:
                stop = min(total_pts, start + chunk_size - 1)
                self.dev.write(f":WAV:STAR {start}")
                self.dev.write(f":WAV:STOP {stop}")
                block = parse_ieee_block(self.dev.query_binary(":WAV:DATA?", timeout=10000))
                if not block:
                    break
                bufs.append(np.frombuffer(block, dtype=np.uint8))
                start = stop + 1

            # Restore normal mode settings
            self.dev.write(":WAV:MODE NORM")
            self.dev.write(":WAV:STAR 1")
            self.dev.write(":WAV:STOP 1400")
            self._wav_fast_ready = True

        if not bufs:
            raise ValueError("Failed to read deep memory data")
        raw = np.concatenate(bufs).astype(np.float64)
        volts = (raw - yref - yorig) * yinc
        t = xorig + (np.arange(len(raw), dtype=np.float64) - xref) * xinc
        return t, volts

    # ------------------------------------------------------------------
    # Run / Timebase / Advanced Channel Settings
    # ------------------------------------------------------------------
    def run(self):
        self.dev.write(":RUN")

    def stop(self):
        self.dev.write(":STOP")

    def single(self):
        self.dev.write(":SING")

    def force_trigger(self):
        self.dev.write(":TFOR")

    def autoscale(self):
        self._wav_fast_ready = False
        self.dev.write(":AUT")

    def set_time_offset(self, offset: float):
        self.dev.write(f":TIM:MAIN:OFFS {_fmt_num(offset)}")

    def get_time_offset(self) -> float:
        return parse_eng_value(self.dev.query(":TIM:MAIN:OFFS?"))

    def set_time_mode(self, mode: str):
        self.dev.write(f":TIM:MODE {mode.strip().upper()}")

    def get_time_mode(self) -> str:
        return self.dev.query(":TIM:MODE?").strip().upper()

    def set_delayed_sweep(self, enabled: bool, scale: str = None, offset: float = None):
        with self.dev._lock:
            self.dev.write(f":TIM:DEL:ENAB {'ON' if enabled else 'OFF'}")
            if scale is not None:
                val = parse_eng_value(scale)
                if not math.isnan(val):
                    self.dev.write(f":TIM:DEL:SCAL {_fmt_num(val)}")
            if offset is not None:
                self.dev.write(f":TIM:DEL:OFFS {_fmt_num(offset)}")

    def get_delayed_sweep(self) -> dict:
        with self.dev._lock:
            en = self.dev.query(":TIM:DEL:ENAB?").strip() in ("1", "ON")
            sc = parse_eng_value(self.dev.query(":TIM:DEL:SCAL?"))
            of = parse_eng_value(self.dev.query(":TIM:DEL:OFFS?"))
        return {"enabled": en, "scale": sc, "offset": of}

    def get_channel(self, channel: int) -> bool:
        return self.dev.query(f":CHAN{channel}:DISP?").strip() in ("1", "ON")

    def get_coupling(self, channel: int) -> str:
        return self.dev.query(f":CHAN{channel}:COUP?").strip().upper()

    def set_bwl(self, channel: int, bwl: str):
        self.dev.write(f":CHAN{channel}:BWL {bwl.strip().upper()}")

    def get_bwl(self, channel: int) -> str:
        return self.dev.query(f":CHAN{channel}:BWL?").strip().upper()

    def set_probe(self, channel: int, probe: float):
        self.dev.write(f":CHAN{channel}:PROB {_fmt_num(probe)}")

    def get_probe(self, channel: int) -> float:
        return parse_eng_value(self.dev.query(f":CHAN{channel}:PROB?"))

    def set_impedance(self, channel: int, imp: str):
        imap = {"1M": "OMEG", "1 MΩ": "OMEG", "OMEG": "OMEG", "50": "FIFT", "50 Ω": "FIFT", "FIFT": "FIFT"}
        val = imap.get(imp.strip(), imp.strip().upper())
        self.dev.write(f":CHAN{channel}:IMP {val}")

    def get_impedance(self, channel: int) -> str:
        return self.dev.query(f":CHAN{channel}:IMP?").strip().upper()

    def set_invert(self, channel: int, on: bool):
        self.dev.write(f":CHAN{channel}:INV {'ON' if on else 'OFF'}")

    def get_invert(self, channel: int) -> bool:
        return self.dev.query(f":CHAN{channel}:INV?").strip() in ("1", "ON")

    def set_unit(self, channel: int, unit: str):
        self.dev.write(f":CHAN{channel}:UNIT {unit.strip().upper()}")

    def get_unit(self, channel: int) -> str:
        return self.dev.query(f":CHAN{channel}:UNIT?").strip().upper()

    def set_vernier(self, channel: int, on: bool):
        self.dev.write(f":CHAN{channel}:VERN {'ON' if on else 'OFF'}")

    def get_vernier(self, channel: int) -> bool:
        return self.dev.query(f":CHAN{channel}:VERN?").strip() in ("1", "ON")

    def set_tcal(self, channel: int, sec: float):
        self.dev.write(f":CHAN{channel}:TCAL {_fmt_num(sec)}")

    def get_tcal(self, channel: int) -> float:
        return parse_eng_value(self.dev.query(f":CHAN{channel}:TCAL?"))

    # ------------------------------------------------------------------
    # Advanced Trigger Settings
    # ------------------------------------------------------------------
    def set_trigger_type(self, tmode: str):
        self.dev.write(f":TRIG:MODE {tmode.strip().upper()}")

    def get_trigger_type(self) -> str:
        return self.dev.query(":TRIG:MODE?").strip().upper()

    def set_trigger_sweep(self, sweep: str):
        self.dev.write(f":TRIG:SWE {sweep.strip().upper()}")

    def get_trigger_sweep(self) -> str:
        return self.dev.query(":TRIG:SWE?").strip().upper()

    def set_trigger_coupling(self, coup: str):
        self.dev.write(f":TRIG:COUP {coup.strip().upper()}")

    def get_trigger_coupling(self) -> str:
        return self.dev.query(":TRIG:COUP?").strip().upper()

    def set_trigger_holdoff(self, sec: float):
        self.dev.write(f":TRIG:HOLD {_fmt_num(sec)}")

    def get_trigger_holdoff(self) -> float:
        return parse_eng_value(self.dev.query(":TRIG:HOLD?"))

    def set_trigger_noise_reject(self, on: bool):
        self.dev.write(f":TRIG:NREJ {'ON' if on else 'OFF'}")

    def get_trigger_noise_reject(self) -> bool:
        return self.dev.query(":TRIG:NREJ?").strip() in ("1", "ON")

    def set_trigger_edge(self, source: str, slope: str, level: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE EDGE")
            self.dev.write(f":TRIG:EDG:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:EDG:SLOP {slope.strip().upper()}")
            self.dev.write(f":TRIG:EDG:LEV {_fmt_num(level)}")

    def set_trigger_pulse(self, source: str, when: str, width: float, level: float,
                          uwidth: float = None, lwidth: float = None):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE PULS")
            self.dev.write(f":TRIG:PULS:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:PULS:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:PULS:WIDT {_fmt_num(width)}")
            if uwidth is not None:
                self.dev.write(f":TRIG:PULS:UWID {_fmt_num(uwidth)}")
            if lwidth is not None:
                self.dev.write(f":TRIG:PULS:LWID {_fmt_num(lwidth)}")
            self.dev.write(f":TRIG:PULS:LEV {_fmt_num(level)}")

    def set_trigger_slope(self, source: str, when: str, time_s: float,
                          alev: float, blev: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE SLOP")
            self.dev.write(f":TRIG:SLOP:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:SLOP:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:SLOP:TIME {_fmt_num(time_s)}")
            self.dev.write(f":TRIG:SLOP:ALEV {_fmt_num(alev)}")
            self.dev.write(f":TRIG:SLOP:BLEV {_fmt_num(blev)}")

    def set_trigger_runt(self, source: str, pol: str, when: str,
                         alev: float, blev: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE RUNT")
            self.dev.write(f":TRIG:RUNT:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:RUNT:POL {pol.strip().upper()}")
            self.dev.write(f":TRIG:RUNT:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:RUNT:ALEV {_fmt_num(alev)}")
            self.dev.write(f":TRIG:RUNT:BLEV {_fmt_num(blev)}")

    def set_trigger_window(self, source: str, slope: str, pos: str,
                           alev: float, blev: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE WIND")
            self.dev.write(f":TRIG:WIND:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:WIND:SLOP {slope.strip().upper()}")
            self.dev.write(f":TRIG:WIND:POS {pos.strip().upper()}")
            self.dev.write(f":TRIG:WIND:ALEV {_fmt_num(alev)}")
            self.dev.write(f":TRIG:WIND:BLEV {_fmt_num(blev)}")

    def set_trigger_video(self, source: str, standard: str, polarity: str,
                          mode: str = "ALIN", line: int = 1):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE VID")
            self.dev.write(f":TRIG:VID:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:VID:STAN {standard.strip().upper()}")
            self.dev.write(f":TRIG:VID:POL {polarity.strip().upper()}")
            self.dev.write(f":TRIG:VID:MODE {mode.strip().upper()}")
            if mode.strip().upper() == "LINE":
                self.dev.write(f":TRIG:VID:LINE {int(line)}")

    def set_trigger_pattern(self, pattern: str):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE PATT")
            self.dev.write(f":TRIG:PATT:PATT {pattern.strip().upper()}")

    def set_trigger_nedge(self, source: str, slope: str, idle: float, edge_count: int, level: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE NEDG")
            self.dev.write(f":TRIG:NEDG:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:NEDG:SLOP {slope.strip().upper()}")
            self.dev.write(f":TRIG:NEDG:IDLE {_fmt_num(idle)}")
            self.dev.write(f":TRIG:NEDG:EDGE {int(edge_count)}")
            self.dev.write(f":TRIG:NEDG:LEV {_fmt_num(level)}")

    def set_trigger_shold(self, dsrc: str, csrc: str, slope: str, pattern: str,
                          stype: str, setup_t: float, hold_t: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE SHOL")
            self.dev.write(f":TRIG:SHOL:DSRC {_ch_name(dsrc)}")
            self.dev.write(f":TRIG:SHOL:CSRC {_ch_name(csrc)}")
            self.dev.write(f":TRIG:SHOL:SLOP {slope.strip().upper()}")
            self.dev.write(f":TRIG:SHOL:PATT {pattern.strip().upper()}")
            self.dev.write(f":TRIG:SHOL:TYPE {stype.strip().upper()}")
            self.dev.write(f":TRIG:SHOL:STIM {_fmt_num(setup_t)}")
            self.dev.write(f":TRIG:SHOL:HTIM {_fmt_num(hold_t)}")

    def set_trigger_delay(self, sa: str, slopa: str, sb: str, slopb: str,
                          dtype: str, tupp: float, tlow: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE DEL")
            self.dev.write(f":TRIG:DEL:SA {_ch_name(sa)}")
            self.dev.write(f":TRIG:DEL:SLOPA {slopa.strip().upper()}")
            self.dev.write(f":TRIG:DEL:SB {_ch_name(sb)}")
            self.dev.write(f":TRIG:DEL:SLOPB {slopb.strip().upper()}")
            self.dev.write(f":TRIG:DEL:TYPE {dtype.strip().upper()}")
            self.dev.write(f":TRIG:DEL:TUPP {_fmt_num(tupp)}")
            self.dev.write(f":TRIG:DEL:TLOW {_fmt_num(tlow)}")

    def set_trigger_timeout(self, source: str, slope: str, time_s: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE TIM")
            self.dev.write(f":TRIG:TIM:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:TIM:SLOP {slope.strip().upper()}")
            self.dev.write(f":TRIG:TIM:TIME {_fmt_num(time_s)}")

    def set_trigger_rs232(self, source: str, when: str, baud: int, width: int,
                          parity: str, stop: str, data: int, level: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE RS232")
            self.dev.write(f":TRIG:RS232:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:RS232:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:RS232:BAUD {int(baud)}")
            self.dev.write(f":TRIG:RS232:WIDT {int(width)}")
            self.dev.write(f":TRIG:RS232:PAR {parity.strip().upper()}")
            self.dev.write(f":TRIG:RS232:STOP {stop}")
            self.dev.write(f":TRIG:RS232:DATA {int(data)}")
            self.dev.write(f":TRIG:RS232:LEV {_fmt_num(level)}")

    def set_trigger_iic(self, scl: str, sda: str, when: str, awid: int = 7,
                        addr: int = 1, direction: str = "READ", data: int = 0):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE IIC")
            self.dev.write(f":TRIG:IIC:SCL {_ch_name(scl)}")
            self.dev.write(f":TRIG:IIC:SDA {_ch_name(sda)}")
            self.dev.write(f":TRIG:IIC:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:IIC:AWID {int(awid)}")
            self.dev.write(f":TRIG:IIC:ADDR {int(addr)}")
            self.dev.write(f":TRIG:IIC:DIR {direction.strip().upper()}")
            self.dev.write(f":TRIG:IIC:DATA {int(data)}")

    def set_trigger_spi(self, scl: str, sda: str, when: str, slope: str,
                        timeout_s: float, width: int, data: int):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE SPI")
            self.dev.write(f":TRIG:SPI:SCL {_ch_name(scl)}")
            self.dev.write(f":TRIG:SPI:SDA {_ch_name(sda)}")
            self.dev.write(f":TRIG:SPI:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:SPI:SLOP {slope.strip().upper()}")
            self.dev.write(f":TRIG:SPI:TIM {_fmt_num(timeout_s)}")
            self.dev.write(f":TRIG:SPI:WIDT {int(width)}")
            self.dev.write(f":TRIG:SPI:DATA {int(data)}")

    def set_trigger_can(self, source: str, when: str, baud: int, stype: str, level: float):
        with self.dev._lock:
            self.dev.write(":TRIG:MODE CAN")
            self.dev.write(f":TRIG:CAN:SOUR {_ch_name(source)}")
            self.dev.write(f":TRIG:CAN:WHEN {when.strip().upper()}")
            self.dev.write(f":TRIG:CAN:BAUD {int(baud)}")
            self.dev.write(f":TRIG:CAN:STYP {stype.strip().upper()}")
            self.dev.write(f":TRIG:CAN:LEV {_fmt_num(level)}")

    # ------------------------------------------------------------------
    # Acquire (Sampling & Memory Depth)
    # ------------------------------------------------------------------
    def set_acq_type(self, acq_type: str):
        self.dev.write(f":ACQ:TYPE {acq_type.strip().upper()}")

    def get_acq_type(self) -> str:
        return self.dev.query(":ACQ:TYPE?").strip().upper()

    def set_acq_averages(self, count: int):
        self.dev.write(f":ACQ:AVER {int(count)}")

    def get_acq_averages(self) -> int:
        v = parse_eng_value(self.dev.query(":ACQ:AVER?"))
        return int(v) if not math.isnan(v) else 2

    def set_acq_mdep(self, mdep: str):
        self.dev.write(f":ACQ:MDEP {str(mdep).strip().upper()}")

    def get_acq_mdep(self) -> str:
        return self.dev.query(":ACQ:MDEP?").strip().upper()

    def get_sample_rate(self) -> float:
        return parse_eng_value(self.dev.query(":ACQ:SRAT?"))

    # ------------------------------------------------------------------
    # Measurement Extras / Frequency Counter / Statistics
    # ------------------------------------------------------------------
    def set_counter_source(self, source: str):
        s = source.strip().upper()
        self.dev.write(f":MEAS:COUN:SOUR {s if s == 'OFF' else _ch_name(s)}")

    def get_counter_source(self) -> str:
        return self.dev.query(":MEAS:COUN:SOUR?").strip().upper()

    def read_counter(self) -> float:
        return parse_eng_value(self.dev.query(":MEAS:COUN:VAL?"))

    def set_meas_stat_display(self, on: bool):
        self.dev.write(f":MEAS:STAT:DISP {'ON' if on else 'OFF'}")

    def set_meas_stat_mode(self, mode: str):
        self.dev.write(f":MEAS:STAT:MODE {mode.strip().upper()}")

    def reset_meas_stat(self):
        self.dev.write(":MEAS:STAT:RES")

    def set_meas_all_display(self, on: bool, source: str = None):
        with self.dev._lock:
            if source:
                self.dev.write(f":MEAS:SOUR {_ch_name(source)}")
            self.dev.write(f":MEAS:ADIS {'ON' if on else 'OFF'}")

    def add_screen_measurement(self, item: str, channel: int):
        code = _MEASURE_ALIASES.get(item.strip().upper(), item.strip().upper())
        if code in ("RDEL", "FDEL", "RPH", "FPH"):
            other = 2 if channel == 1 else 1
            self.dev.write(f":MEAS:{code} CHAN{channel},CHAN{other}")
        else:
            self.dev.write(f":MEAS:{code} CHAN{channel}")

    def clear_measurements(self, item: str = "ALL"):
        self.dev.write(f":MEAS:CLE {item.strip().upper()}")

    def set_meas_thresholds(self, max_pct: int = 90, mid_pct: int = 50, min_pct: int = 10):
        with self.dev._lock:
            self.dev.write(f":MEAS:SET:MAX {int(max_pct)}")
            self.dev.write(f":MEAS:SET:MID {int(mid_pct)}")
            self.dev.write(f":MEAS:SET:MIN {int(min_pct)}")

    # ------------------------------------------------------------------
    # Display (:DISPlay)
    # ------------------------------------------------------------------
    def clear_display(self):
        self.dev.write(":DISP:CLE")

    def set_disp_type(self, dtype: str):
        self.dev.write(f":DISP:TYPE {dtype.strip().upper()}")

    def set_persistence(self, grad_time: str):
        self.dev.write(f":DISP:GRAD:TIME {grad_time.strip().upper()}")

    def set_waveform_brightness(self, pct: int):
        self.dev.write(f":DISP:WBR {max(0, min(100, int(pct)))}")

    def set_grid(self, grid: str):
        self.dev.write(f":DISP:GRID {grid.strip().upper()}")

    def set_grid_brightness(self, pct: int):
        self.dev.write(f":DISP:GBR {max(0, min(100, int(pct)))}")

    # ------------------------------------------------------------------
    # Math & FFT (:CALCulate)
    # ------------------------------------------------------------------
    def set_math_mode(self, mode: str):
        self.dev.write(f":CALC:MODE {mode.strip().upper()}")

    def get_math_mode(self) -> str:
        return self.dev.query(":CALC:MODE?").strip().upper()

    def config_math_operator(self, mode: str, s1: str = "CHAN1", s2: str = "CHAN2",
                             vscale: float = None, voffset: float = None,
                             logic_op: str = None):
        m = mode.strip().upper()
        node = _MATH_NODE_MAP.get(m, m)
        with self.dev._lock:
            self.dev.write(f":CALC:MODE {m}")
            if node in ("ADD", "SUB", "MULT", "DIV", "LOG"):
                self.dev.write(f":CALC:{node}:SA {_ch_name(s1)}")
                self.dev.write(f":CALC:{node}:SB {_ch_name(s2)}")
            if node == "LOG" and logic_op:
                self.dev.write(f":CALC:LOG:OPER {logic_op.strip().upper()}")
            if node in ("ADD", "SUB", "MULT", "DIV"):
                if vscale is not None:
                    self.dev.write(f":CALC:{node}:VSC {_fmt_num(vscale)}")
                if voffset is not None:
                    self.dev.write(f":CALC:{node}:VOFF {_fmt_num(voffset)}")

    def set_math_expression(self, expr: str, vscale: float = None, voffset: float = None):
        with self.dev._lock:
            self.dev.write(":CALC:MODE ADV")
            clean = expr.strip().replace('"', "")
            self.dev.write(f':CALC:ADV:EXPR "{clean}"')
            if vscale is not None:
                self.dev.write(f":CALC:ADV:VSC {_fmt_num(vscale)}")
            if voffset is not None:
                self.dev.write(f":CALC:ADV:VOFF {_fmt_num(voffset)}")

    def set_fft(self, source: str = "CHAN1", window: str = "RECT", split: bool = True,
                vscale: float = None, voffset: float = None,
                hcenter: float = None, hscale: int = None, enable: bool = True):
        with self.dev._lock:
            if enable:
                self.dev.write(":CALC:MODE FFT")
            self.dev.write(f":CALC:FFT:SOUR {_ch_name(source)}")
            self.dev.write(f":CALC:FFT:WIND {window.strip().upper()}")
            self.dev.write(f":CALC:FFT:SPL {'ON' if split else 'OFF'}")
            if vscale is not None:
                self.dev.write(f":CALC:FFT:VSC {_fmt_num(vscale)}")
            if voffset is not None:
                self.dev.write(f":CALC:FFT:VOFF {_fmt_num(voffset)}")
            if hcenter is not None:
                self.dev.write(f":CALC:FFT:HCEN {_fmt_num(hcenter)}")
            if hscale is not None:
                self.dev.write(f":CALC:FFT:HSC {int(hscale)}")

    def get_fft(self) -> dict:
        with self.dev._lock:
            return {
                "mode": self.get_math_mode(),
                "source": self.dev.query(":CALC:FFT:SOUR?").strip().upper(),
                "window": self.dev.query(":CALC:FFT:WIND?").strip().upper(),
                "split": self.dev.query(":CALC:FFT:SPL?").strip() in ("1", "ON"),
                "vscale": parse_eng_value(self.dev.query(":CALC:FFT:VSC?")),
                "voffset": parse_eng_value(self.dev.query(":CALC:FFT:VOFF?")),
                "hscale": parse_eng_value(self.dev.query(":CALC:FFT:HSC?")),
                "hcenter": parse_eng_value(self.dev.query(":CALC:FFT:HCEN?")),
            }

    # ------------------------------------------------------------------
    # Protocol Decode (:BUS1 / :BUS2)
    # ------------------------------------------------------------------
    def set_bus_display(self, bus: int, on: bool):
        self.dev.write(f":BUS{bus}:DISP {'ON' if on else 'OFF'}")

    def set_bus_mode(self, bus: int, mode: str):
        self.dev.write(f":BUS{bus}:MODE {mode.strip().upper()}")

    def set_bus_format(self, bus: int, fmt: str):
        self.dev.write(f":BUS{bus}:FORM {fmt.strip().upper()}")

    def set_bus_event_table(self, bus: int, on: bool):
        self.dev.write(f":BUS{bus}:EVEN {'ON' if on else 'OFF'}")

    def config_bus_rs232(self, bus: int, tx: str = "CHAN1", rx: str = "OFF",
                         baud: int = 9600, dbit: int = 8, sbit: str = "1",
                         parity: str = "NONE", pol: str = "NEG", endian: str = "LSB"):
        with self.dev._lock:
            self.dev.write(f":BUS{bus}:MODE RS232")
            self.dev.write(f":BUS{bus}:RS232:TX {tx if tx == 'OFF' else _ch_name(tx)}")
            self.dev.write(f":BUS{bus}:RS232:RX {rx if rx == 'OFF' else _ch_name(rx)}")
            self.dev.write(f":BUS{bus}:RS232:BAUD {int(baud)}")
            self.dev.write(f":BUS{bus}:RS232:DBIT {int(dbit)}")
            self.dev.write(f":BUS{bus}:RS232:SBIT {sbit}")
            self.dev.write(f":BUS{bus}:RS232:PAR {parity.strip().upper()}")
            self.dev.write(f":BUS{bus}:RS232:POL {pol.strip().upper()}")
            self.dev.write(f":BUS{bus}:RS232:END {endian.strip().upper()}")

    def config_bus_i2c(self, bus: int, sclk: str = "CHAN1", sda: str = "CHAN2",
                       sclk_thr: float = None, sda_thr: float = None):
        with self.dev._lock:
            self.dev.write(f":BUS{bus}:MODE IIC")
            self.dev.write(f":BUS{bus}:IIC:SCLK:SOUR {_ch_name(sclk)}")
            self.dev.write(f":BUS{bus}:IIC:SDA:SOUR {_ch_name(sda)}")
            if sclk_thr is not None:
                self.dev.write(f":BUS{bus}:IIC:SCLK:THR {_fmt_num(sclk_thr)}")
            if sda_thr is not None:
                self.dev.write(f":BUS{bus}:IIC:SDA:THR {_fmt_num(sda_thr)}")

    def config_bus_spi(self, bus: int, sclk: str = "CHAN1", sda: str = "CHAN2",
                       ss: str = "OFF", slope: str = "POS", sda_pol: str = "HIGH",
                       ss_pol: str = "LOW", dbit: int = 8, endian: str = "MSB"):
        with self.dev._lock:
            self.dev.write(f":BUS{bus}:MODE SPI")
            self.dev.write(f":BUS{bus}:SPI:SCLK:SOUR {_ch_name(sclk)}")
            self.dev.write(f":BUS{bus}:SPI:SDA:SOUR {_ch_name(sda)}")
            self.dev.write(f":BUS{bus}:SPI:SS:SOUR {ss if ss == 'OFF' else _ch_name(ss)}")
            self.dev.write(f":BUS{bus}:SPI:SCLK:SLOP {slope.strip().upper()}")
            self.dev.write(f":BUS{bus}:SPI:SDA:POL {sda_pol.strip().upper()}")
            self.dev.write(f":BUS{bus}:SPI:SS:POL {ss_pol.strip().upper()}")
            self.dev.write(f":BUS{bus}:SPI:DBIT {int(dbit)}")
            self.dev.write(f":BUS{bus}:SPI:END {endian.strip().upper()}")

    def config_bus_can(self, bus: int, source: str = "CHAN1", baud: int = 500000):
        with self.dev._lock:
            self.dev.write(f":BUS{bus}:MODE CAN")
            self.dev.write(f":BUS{bus}:CAN:SOUR {_ch_name(source)}")
            self.dev.write(f":BUS{bus}:CAN:BAUD {int(baud)}")

    def get_bus_state(self, bus: int) -> dict:
        with self.dev._lock:
            return {
                "disp": self.dev.query(f":BUS{bus}:DISP?").strip() in ("1", "ON"),
                "mode": self.dev.query(f":BUS{bus}:MODE?").strip().upper(),
                "format": self.dev.query(f":BUS{bus}:FORM?").strip().upper(),
                "event_table": self.dev.query(f":BUS{bus}:EVEN?").strip() in ("1", "ON"),
            }

    # ------------------------------------------------------------------
    # Reference Waveforms (:REF)
    # ------------------------------------------------------------------
    def set_ref_display(self, on: bool):
        self.dev.write(f":REF:DISP {'ON' if on else 'OFF'}")

    def set_ref_current(self, ref_name: str):
        self.dev.write(f":REF:CURR {ref_name.strip().upper()}")

    def set_ref_source(self, source: str):
        self.dev.write(f":REF:SOUR {_ch_name(source)}")

    def save_ref(self, ref_name: str = None, source: str = None):
        with self.dev._lock:
            if ref_name:
                self.dev.write(f":REF:CURR {ref_name.strip().upper()}")
            if source:
                self.dev.write(f":REF:SOUR {_ch_name(source)}")
            self.dev.write(":REF:SAVE")

    def set_ref_scale_offset(self, vscale: float = None, voffset: float = None):
        with self.dev._lock:
            if vscale is not None:
                self.dev.write(f":REF:VSC {_fmt_num(vscale)}")
            if voffset is not None:
                self.dev.write(f":REF:VOFF {_fmt_num(voffset)}")

    def set_ref_color(self, color: str):
        self.dev.write(f":REF:COL {color.strip().upper()}")

    def reset_ref(self):
        self.dev.write(":REF:RES")

    # ------------------------------------------------------------------
    # Pass / Fail Mask Test (:MASK)
    # ------------------------------------------------------------------
    def set_mask_enable(self, on: bool):
        self.dev.write(f":MASK:ENAB {'ON' if on else 'OFF'}")

    def set_mask_source(self, source: str):
        self.dev.write(f":MASK:SOUR {_ch_name(source)}")

    def set_mask_tolerance(self, x_div: float, y_div: float):
        with self.dev._lock:
            self.dev.write(f":MASK:X {_fmt_num(x_div)}")
            self.dev.write(f":MASK:Y {_fmt_num(y_div)}")

    def create_mask(self):
        self.dev.write(":MASK:CRE")

    def set_mask_operate(self, op: str):
        self.dev.write(f":MASK:OPER {op.strip().upper()}")  # RUN / STOP

    def reset_mask(self):
        self.dev.write(":MASK:RES")

    def set_mask_stop_on_fail(self, on: bool):
        self.dev.write(f":MASK:SOO {'ON' if on else 'OFF'}")

    def read_mask_stats(self) -> dict:
        with self.dev._lock:
            return {
                "enabled": self.dev.query(":MASK:ENAB?").strip() in ("1", "ON"),
                "source": self.dev.query(":MASK:SOUR?").strip().upper(),
                "oper": self.dev.query(":MASK:OPER?").strip().upper(),
                "pass": int(parse_eng_value(self.dev.query(":MASK:PASS?")) or 0),
                "fail": int(parse_eng_value(self.dev.query(":MASK:FAIL?")) or 0),
                "total": int(parse_eng_value(self.dev.query(":MASK:TOT?")) or 0),
                "x": parse_eng_value(self.dev.query(":MASK:X?")),
                "y": parse_eng_value(self.dev.query(":MASK:Y?")),
                "stop_on_fail": self.dev.query(":MASK:SOO?").strip() in ("1", "ON"),
            }

    # ------------------------------------------------------------------
    # Waveform Record / Replay (:FUNCtion:WRECord / WREPlay)
    # ------------------------------------------------------------------
    def set_wrec_mode(self, mode: str):
        self.dev.write(f":FUNC:WRM {mode.strip().upper()}")  # OFF / REC / PLAY

    def config_wrec(self, fend: int = None, interval: float = None):
        with self.dev._lock:
            if fend is not None:
                self.dev.write(f":FUNC:WREC:FEND {int(fend)}")
            if interval is not None:
                self.dev.write(f":FUNC:WREC:INT {_fmt_num(interval)}")

    def operate_wrec(self, op: str):
        self.dev.write(f":FUNC:WREC:OPER {op.strip().upper()}")  # RUN / STOP

    def get_wrec_status(self) -> dict:
        with self.dev._lock:
            return {
                "mode": self.dev.query(":FUNC:WRM?").strip().upper(),
                "fend": int(parse_eng_value(self.dev.query(":FUNC:WREC:FEND?")) or 1),
                "fmax": int(parse_eng_value(self.dev.query(":FUNC:WREC:FMAX?")) or 1),
                "interval": parse_eng_value(self.dev.query(":FUNC:WREC:INT?")),
                "oper": self.dev.query(":FUNC:WREC:OPER?").strip().upper(),
            }

    def config_wrep(self, fstart: int = None, fend: int = None,
                    fcur: int = None, interval: float = None):
        with self.dev._lock:
            if fstart is not None:
                self.dev.write(f":FUNC:WREP:FSTART {int(fstart)}")
            if fend is not None:
                self.dev.write(f":FUNC:WREP:FEND {int(fend)}")
            if fcur is not None:
                self.dev.write(f":FUNC:WREP:FCUR {int(fcur)}")
            if interval is not None:
                self.dev.write(f":FUNC:WREP:INT {_fmt_num(interval)}")

    def operate_wrep(self, op: str):
        self.dev.write(f":FUNC:WREP:OPER {op.strip().upper()}")  # PLAY / PAUS / STOP

    def get_wrep_status(self) -> dict:
        with self.dev._lock:
            return {
                "fstart": int(parse_eng_value(self.dev.query(":FUNC:WREP:FSTART?")) or 1),
                "fend": int(parse_eng_value(self.dev.query(":FUNC:WREP:FEND?")) or 1),
                "fmax": int(parse_eng_value(self.dev.query(":FUNC:WREP:FMAX?")) or 1),
                "fcur": int(parse_eng_value(self.dev.query(":FUNC:WREP:FCUR?")) or 1),
                "interval": parse_eng_value(self.dev.query(":FUNC:WREP:INT?")),
                "oper": self.dev.query(":FUNC:WREP:OPER?").strip().upper(),
            }

    # ------------------------------------------------------------------
    # System & LAN & Full State Synchronization
    # ------------------------------------------------------------------
    def set_beeper(self, on: bool):
        self.dev.write(f":SYST:BEEP {'ON' if on else 'OFF'}")

    def set_power_on(self, mode: str):
        self.dev.write(f":SYST:PON {mode.strip().upper()}")  # DEF / LAST

    def get_system_error(self) -> str:
        return self.dev.query(":SYST:ERR?").strip()

    def clear_status(self):
        self.dev.write("*CLS")

    def wait_opc(self) -> str:
        return self.dev.query("*OPC?").strip()

    def get_version(self) -> str:
        return self.dev.query(":SYST:VERS?").strip()

    def get_wav_params(self) -> dict:
        with self.dev._lock:
            return {
                "xinc": parse_eng_value(self.dev.query(":WAV:XINC?")),
                "xorig": parse_eng_value(self.dev.query(":WAV:XOR?")),
                "xref": parse_eng_value(self.dev.query(":WAV:XREF?")),
                "yinc": parse_eng_value(self.dev.query(":WAV:YINC?")),
                "yorig": parse_eng_value(self.dev.query(":WAV:YOR?")),
                "yref": parse_eng_value(self.dev.query(":WAV:YREF?")),
            }

    def save_setup_bytes(self) -> bytes:
        return self.dev.query_ieee_block(":SYST:SET?", timeout=10000)

    def load_setup_bytes(self, payload: bytes):
        if not payload:
            raise ValueError("Empty setup data")
        hdr = f"#{len(str(len(payload)))}{len(payload)}".encode("ascii")
        with self.dev._lock:
            if self.dev.instr is None:
                raise ConnectionError("Device not connected")
            self.dev.instr.write_raw(b":SYST:SET " + hdr + payload)

    def set_lan_dhcp(self, on: bool):
        with self.dev._lock:
            self.dev.write(f":LAN:DHCP {'ON' if on else 'OFF'}")
            self.dev.write(":LAN:APPL")

    def set_lan_manual(self, ip: str, mask: str, gateway: str, dns: str = ""):
        with self.dev._lock:
            self.dev.write(":LAN:DHCP OFF")
            self.dev.write(":LAN:MAN ON")
            self.dev.write(f":LAN:IPAD {ip.strip()}")
            self.dev.write(f":LAN:SMAS {mask.strip()}")
            self.dev.write(f":LAN:GAT {gateway.strip()}")
            if dns.strip():
                self.dev.write(f":LAN:DNS {dns.strip()}")
            self.dev.write(":LAN:APPL")

    def get_lan_info(self) -> dict:
        with self.dev._lock:
            return {
                "ip": self.dev.query(":LAN:IPAD?").strip(),
                "mask": self.dev.query(":LAN:SMAS?").strip(),
                "gateway": self.dev.query(":LAN:GAT?").strip(),
                "dns": self.dev.query(":LAN:DNS?").strip(),
                "mac": self.dev.query(":LAN:MAC?").strip(),
                "visa": self.dev.query(":LAN:VISA?").strip(),
                "dhcp": self.dev.query(":LAN:DHCP?").strip() in ("1", "ON"),
                "manual": self.dev.query(":LAN:MAN?").strip() in ("1", "ON"),
                "beeper": self.dev.query(":SYST:BEEP?").strip() in ("1", "ON"),
                "pon": self.dev.query(":SYST:PON?").strip().upper(),
                "error": self.get_system_error(),
            }

    def read_full_state(self, active_channel: int = 1) -> dict:
        """Reads all instrument settings in one batch on connect or sync."""
        with self.dev._lock:
            ch = active_channel if active_channel in (1, 2) else 1
            state = {
                "tdiv": parse_eng_value(self.dev.query(":TIM:MAIN:SCAL?")),
                "toff": parse_eng_value(self.dev.query(":TIM:MAIN:OFFS?")),
                "time_mode": self.get_time_mode(),
                "delayed": self.get_delayed_sweep(),
                "trig_stat": self.get_trigger_status(),
                "trig_mode": self.get_trigger_type(),
                "trig_sweep": self.get_trigger_sweep(),
                "trig_coup": self.get_trigger_coupling(),
                "trig_hold": self.get_trigger_holdoff(),
                "trig_nrej": self.get_trigger_noise_reject(),
                "trig_source": self.dev.query(":TRIG:EDG:SOUR?").strip().upper(),
                "trig_slope": self.dev.query(":TRIG:EDG:SLOP?").strip().upper(),
                "trig_level": parse_eng_value(self.dev.query(":TRIG:EDG:LEV?")),
                "ch": {
                    "disp": self.get_channel(ch),
                    "vdiv": parse_eng_value(self.dev.query(f":CHAN{ch}:SCAL?")),
                    "offset": parse_eng_value(self.dev.query(f":CHAN{ch}:OFFS?")),
                    "coupling": self.get_coupling(ch),
                    "bwl": self.get_bwl(ch),
                    "probe": self.get_probe(ch),
                    "imp": self.get_impedance(ch),
                    "invert": self.get_invert(ch),
                    "unit": self.get_unit(ch),
                    "vernier": self.get_vernier(ch),
                    "tcal": self.get_tcal(ch),
                },
                "acq": {
                    "type": self.get_acq_type(),
                    "aver": self.get_acq_averages(),
                    "mdep": self.get_acq_mdep(),
                    "srat": self.get_sample_rate(),
                },
                "disp": {
                    "type": self.dev.query(":DISP:TYPE?").strip().upper(),
                    "grad": self.dev.query(":DISP:GRAD:TIME?").strip().upper(),
                    "wbr": int(parse_eng_value(self.dev.query(":DISP:WBR?")) or 50),
                    "grid": self.dev.query(":DISP:GRID?").strip().upper(),
                    "gbr": int(parse_eng_value(self.dev.query(":DISP:GBR?")) or 50),
                },
                "cursor": {
                    "mode": self.get_cursor_mode(),
                    "type": self.dev.query(":CURS:MAN:TYPE?").strip().upper(),
                    "source": self.dev.query(":CURS:MAN:SOUR?").strip().upper(),
                },
                "counter_source": self.get_counter_source(),
                "math_mode": self.get_math_mode(),
                "beeper": self.dev.query(":SYST:BEEP?").strip() in ("1", "ON"),
                "pon": self.dev.query(":SYST:PON?").strip().upper(),
            }
        return state

import math
import struct

from .visa_device import VisaDevice


def _to_float(s: str) -> float:
    try:
        return float((s or "").strip())
    except ValueError:
        return float("nan")


class SignalGenerator(VisaDevice):
    """Rigol DG822 (2-channel, 25 MHz) Function / Arbitrary Waveform Generator SCPI driver."""

    SHAPES = ["SIN", "SQU", "RAMP", "PULS", "NOIS", "DC", "PRBS", "USER", "HARM"]
    UNITS = ["VPP", "VRMS", "DBM"]
    MOD_TYPES = ["AM", "FM", "PM", "ASK", "FSK", "PSK", "PWM", "SUM"]
    MOD_SHAPES = ["SIN", "SQU", "TRI", "NRAM", "NOIS", "ARB"]
    BUILTIN_ARBS = [
        "SINC", "EXPRISE", "EXPFALL", "GAUSS", "CARDIAC",
        "LORENTZ", "HAVERSINE", "STAIRUP", "STAIRDN", "TRAPEZIA",
    ]

    # ---- Output Controls ----
    def set_output(self, channel: int, on: bool):
        self.write(f":OUTP{channel} {'ON' if on else 'OFF'}")

    def get_output(self, channel: int) -> bool:
        return self.query(f":OUTP{channel}?").strip().upper() in ("1", "ON")

    def set_all_outputs(self, on: bool):
        with self._lock:
            self.set_output(1, on)
            self.set_output(2, on)

    def set_load(self, channel: int, load):
        """50, 'INF', or resistance in ohms (1..10000)."""
        s = str(load).strip().upper()
        self.write(f":OUTP{channel}:LOAD {s}")

    def get_load(self, channel: int) -> str:
        raw = self.query(f":OUTP{channel}:LOAD?").strip()
        if not raw:
            return ""
        val = _to_float(raw)
        if not math.isnan(val):
            if val >= 1e9:
                return "INF"
            if abs(val - round(val)) < 1e-6:
                return str(int(round(val)))
        return raw

    def set_polarity(self, channel: int, pol: str):
        self.write(f":OUTP{channel}:POL {pol.strip().upper()}")  # NORM / INV

    def get_polarity(self, channel: int) -> str:
        raw = self.query(f":OUTP{channel}:POL?").strip().upper()
        if raw.startswith("NORM"):
            return "NORM"
        if raw.startswith("INV"):
            return "INV"
        return raw

    def set_sync(self, channel: int, on: bool):
        self.write(f":OUTP{channel}:SYNC {'ON' if on else 'OFF'}")

    def get_sync(self, channel: int) -> bool:
        return self.query(f":OUTP{channel}:SYNC?").strip().upper() in ("1", "ON")

    def set_sync_polarity(self, channel: int, pol: str):
        self.write(f":OUTP{channel}:SYNC:POL {pol.strip().upper()}")  # POS / NEG

    # ---- Standard Waveforms ----
    def apply_waveform(self, channel: int, shape: str, freq: float,
                       amp: float, offset: float = 0.0, phase: float = 0.0):
        sh = shape.strip().upper()
        if sh == "DC":
            self.write(f":SOUR{channel}:APPL:DC 1,1,{offset:.6g}")
        elif sh == "NOIS":
            self.write(f":SOUR{channel}:APPL:NOIS {amp:.6g},{offset:.6g}")
        else:
            self.write(f":SOUR{channel}:APPL:{sh} {freq:.9g},{amp:.6g},{offset:.6g},{phase:.4g}")

    def set_function(self, channel: int, shape: str):
        self.write(f":SOUR{channel}:FUNC {shape.strip().upper()}")

    def get_function(self, channel: int) -> str:
        return self.query(f":SOUR{channel}:FUNC?").strip().upper()

    def set_frequency(self, channel: int, freq_hz: float):
        self.write(f":SOUR{channel}:FREQ {freq_hz:.9g}")

    def get_frequency(self, channel: int) -> float:
        return _to_float(self.query(f":SOUR{channel}:FREQ?"))

    def set_amplitude(self, channel: int, amp: float):
        self.write(f":SOUR{channel}:VOLT {amp:.6g}")

    def get_amplitude(self, channel: int) -> float:
        return _to_float(self.query(f":SOUR{channel}:VOLT?"))

    def set_voltage_unit(self, channel: int, unit: str):
        self.write(f":SOUR{channel}:VOLT:UNIT {unit.strip().upper()}")  # VPP / VRMS / DBM

    def get_voltage_unit(self, channel: int) -> str:
        return self.query(f":SOUR{channel}:VOLT:UNIT?").strip().upper()

    def set_offset(self, channel: int, offset_v: float):
        self.write(f":SOUR{channel}:VOLT:OFFS {offset_v:.6g}")

    def get_offset(self, channel: int) -> float:
        return _to_float(self.query(f":SOUR{channel}:VOLT:OFFS?"))

    def set_high_low(self, channel: int, high_v: float, low_v: float):
        with self._lock:
            self.write(f":SOUR{channel}:VOLT:HIGH {high_v:.6g}")
            self.write(f":SOUR{channel}:VOLT:LOW {low_v:.6g}")

    def set_phase(self, channel: int, deg: float):
        self.write(f":SOUR{channel}:PHAS {deg:.4g}")

    def get_phase(self, channel: int) -> float:
        return _to_float(self.query(f":SOUR{channel}:PHAS?"))

    def align_phase(self):
        self.write(":SOUR1:PHAS:SYNC")

    def set_square_duty(self, channel: int, duty_pct: float):
        self.write(f":SOUR{channel}:FUNC:SQU:DCYC {duty_pct:.4g}")

    def set_ramp_symmetry(self, channel: int, sym_pct: float):
        self.write(f":SOUR{channel}:FUNC:RAMP:SYMM {sym_pct:.4g}")

    def set_pulse(self, channel: int, width_s: float = None, duty_pct: float = None,
                  lead_s: float = None, trail_s: float = None, hold: str = None):
        with self._lock:
            if hold:
                self.write(f":SOUR{channel}:FUNC:PULS:HOLD {hold.strip().upper()}")  # WIDT / DCYC
            if width_s is not None:
                self.write(f":SOUR{channel}:FUNC:PULS:WIDT {width_s:.9g}")
            if duty_pct is not None:
                self.write(f":SOUR{channel}:FUNC:PULS:DCYC {duty_pct:.4g}")
            if lead_s is not None:
                self.write(f":SOUR{channel}:FUNC:PULS:TRAN:LEAD {lead_s:.9g}")
            if trail_s is not None:
                self.write(f":SOUR{channel}:FUNC:PULS:TRAN:TRA {trail_s:.9g}")

    def set_prbs(self, channel: int, bitrate: float, pn_type: str = "PN7"):
        with self._lock:
            self.write(f":SOUR{channel}:FUNC PRBS")
            self.write(f":SOUR{channel}:FUNC:PRBS:BRAT {bitrate:.9g}")
            self.write(f":SOUR{channel}:FUNC:PRBS:DATA {pn_type.strip().upper()}")

    # ---- Modulation (AM, FM, PM, ASK, FSK, PSK, PWM, SUM) ----
    def set_mod_state(self, channel: int, on: bool):
        self.write(f":SOUR{channel}:MOD:STAT {'ON' if on else 'OFF'}")

    def _config_analog_mod(self, channel: int, mode: str, enabled: bool,
                           source: str, func: str = None, mod_freq: float = None):
        if not enabled:
            self.write(f":SOUR{channel}:{mode}:STAT OFF")
            return False
        self.write(f":SOUR{channel}:{mode}:STAT ON")
        src = source.strip().upper()
        self.write(f":SOUR{channel}:{mode}:SOUR {src}")
        if src == "INT":
            if func is not None:
                self.write(f":SOUR{channel}:{mode}:INT:FUNC {func.strip().upper()}")
            if mod_freq is not None:
                self.write(f":SOUR{channel}:{mode}:INT:FREQ {mod_freq:.9g}")
        return True

    def config_am(self, channel: int, enabled: bool, source: str = "INT",
                  func: str = "SIN", mod_freq: float = 100.0, depth_pct: float = 100.0):
        with self._lock:
            if self._config_analog_mod(channel, "AM", enabled, source, func, mod_freq):
                self.write(f":SOUR{channel}:AM:DEPT {depth_pct:.4g}")

    def config_fm(self, channel: int, enabled: bool, source: str = "INT",
                  func: str = "SIN", mod_freq: float = 100.0, dev_hz: float = 1000.0):
        with self._lock:
            if self._config_analog_mod(channel, "FM", enabled, source, func, mod_freq):
                self.write(f":SOUR{channel}:FM:DEV {dev_hz:.9g}")

    def config_pm(self, channel: int, enabled: bool, source: str = "INT",
                  func: str = "SIN", mod_freq: float = 100.0, dev_deg: float = 90.0):
        with self._lock:
            if self._config_analog_mod(channel, "PM", enabled, source, func, mod_freq):
                self.write(f":SOUR{channel}:PM:DEV {dev_deg:.4g}")

    def config_ask(self, channel: int, enabled: bool, source: str = "INT",
                   rate_hz: float = 100.0, amp: float = 0.5):
        with self._lock:
            if not enabled:
                self.write(f":SOUR{channel}:ASK:STAT OFF")
                return
            self.write(f":SOUR{channel}:ASK:STAT ON")
            self.write(f":SOUR{channel}:ASK:SOUR {source.strip().upper()}")
            self.write(f":SOUR{channel}:ASK:INT:RATE {rate_hz:.9g}")
            self.write(f":SOUR{channel}:ASK:AMPL {amp:.6g}")

    def config_fsk(self, channel: int, enabled: bool, source: str = "INT",
                   rate_hz: float = 100.0, hop_freq_hz: float = 2000.0):
        with self._lock:
            if not enabled:
                self.write(f":SOUR{channel}:FSK:STAT OFF")
                return
            self.write(f":SOUR{channel}:FSK:STAT ON")
            self.write(f":SOUR{channel}:FSK:SOUR {source.strip().upper()}")
            self.write(f":SOUR{channel}:FSK:INT:RATE {rate_hz:.9g}")
            self.write(f":SOUR{channel}:FSK:FREQ {hop_freq_hz:.9g}")

    def config_psk(self, channel: int, enabled: bool, source: str = "INT",
                   rate_hz: float = 100.0, phase_deg: float = 180.0):
        with self._lock:
            if not enabled:
                self.write(f":SOUR{channel}:PSK:STAT OFF")
                return
            self.write(f":SOUR{channel}:PSK:STAT ON")
            self.write(f":SOUR{channel}:PSK:SOUR {source.strip().upper()}")
            self.write(f":SOUR{channel}:PSK:INT:RATE {rate_hz:.9g}")
            self.write(f":SOUR{channel}:PSK:PHAS {phase_deg:.4g}")

    def config_pwm(self, channel: int, enabled: bool, source: str = "INT",
                   func: str = "SIN", mod_freq: float = 100.0, dev_pct: float = 10.0):
        with self._lock:
            if self._config_analog_mod(channel, "PWM", enabled, source, func, mod_freq):
                self.write(f":SOUR{channel}:PWM:DEV:DCYC {dev_pct:.4g}")

    def config_sum(self, channel: int, enabled: bool, source: str = "INT",
                   func: str = "SIN", mod_freq: float = 100.0, ampl_pct: float = 50.0):
        with self._lock:
            if not enabled:
                self.write(f":SOUR{channel}:SUM:STAT OFF")
                return
            self.write(f":SOUR{channel}:SUM:STAT ON")
            self.write(f":SOUR{channel}:SUM:INT:FUNC {func.strip().upper()}")
            self.write(f":SOUR{channel}:SUM:INT:FREQ {mod_freq:.9g}")
            self.write(f":SOUR{channel}:SUM:AMPL {ampl_pct:.4g}")

    # ---- Sweep, Burst, Harmonics ----
    def config_sweep(self, channel: int, enabled: bool, spacing: str = "LIN",
                     start_hz: float = 100.0, stop_hz: float = 10000.0,
                     time_s: float = 1.0, hold_start: float = 0.0,
                     hold_stop: float = 0.0, return_s: float = 0.0,
                     trig_src: str = "INT"):
        with self._lock:
            if not enabled:
                self.write(f":SOUR{channel}:SWE:STAT OFF")
                return
            self.write(f":SOUR{channel}:SWE:STAT ON")
            self.write(f":SOUR{channel}:SWE:SPAC {spacing.strip().upper()}")
            self.write(f":SOUR{channel}:FREQ:STAR {start_hz:.9g}")
            self.write(f":SOUR{channel}:FREQ:STOP {stop_hz:.9g}")
            self.write(f":SOUR{channel}:SWE:TIME {time_s:.6g}")
            self.write(f":SOUR{channel}:SWE:HTIM:STAR {hold_start:.6g}")
            self.write(f":SOUR{channel}:SWE:HTIM:STOP {hold_stop:.6g}")
            self.write(f":SOUR{channel}:SWE:RTIM {return_s:.6g}")
            self.write(f":SOUR{channel}:SWE:TRIG:SOUR {trig_src.strip().upper()}")

    def config_burst(self, channel: int, enabled: bool, mode: str = "TRIG",
                     ncycles: int = 5, period_s: float = 0.01,
                     phase_deg: float = 0.0, delay_s: float = 0.0,
                     trig_src: str = "INT", trig_slope: str = "POS"):
        up_mode = mode.strip().upper()
        bmode = "TRIG" if up_mode in ("NCYC", "TRIG", "TRIGGERED") else up_mode
        trg = trig_src.strip().upper()
        with self._lock:
            if not enabled:
                self.write(f":SOUR{channel}:BURS:STAT OFF")
                return
            self.write(f":SOUR{channel}:BURS:STAT ON")
            self.write(f":SOUR{channel}:BURS:MODE {bmode}")
            self.write(f":SOUR{channel}:BURS:NCYC {int(ncycles)}")
            self.write(f":SOUR{channel}:BURS:INT:PER {period_s:.9g}")
            self.write(f":SOUR{channel}:BURS:PHAS {phase_deg:.4g}")
            self.write(f":SOUR{channel}:BURS:TDEL {delay_s:.9g}")
            cur_trg = self.query(f":SOUR{channel}:BURS:TRIG:SOUR?").strip().upper()
            if cur_trg != trg:
                self.write(f":SOUR{channel}:BURS:TRIG:SOUR {trg}")
            self.write(f":SOUR{channel}:BURS:TRIG:SLOP {trig_slope.strip().upper()}")

    def config_harmonics(self, channel: int, enabled: bool, htype: str = "ALL",
                         order: int = 2, amp: float = 0.5, phase_deg: float = 0.0):
        with self._lock:
            if enabled:
                self.write(f":SOUR{channel}:FUNC HARM")
                self.write(f":SOUR{channel}:HARM:TYP {htype.strip().upper()}")
                self.write(f":SOUR{channel}:HARM:ORDE {int(order)}")
                self.write(f":SOUR{channel}:HARM:AMPL {int(order)},{amp:.6g}")
                self.write(f":SOUR{channel}:HARM:PHAS {int(order)},{phase_deg:.4g}")
            else:
                self.write(f":SOUR{channel}:FUNC SIN")

    # ---- Arbitrary (ARB) Waveform Upload ----
    def upload_arb_points(self, channel: int, values, name: str = "VOLATILE"):
        """Uploads normalized (-1.0 .. +1.0) points to DG822 as an IEEE 488.2 DAC16 binary block."""
        pts = [float(v) for v in values]
        if not pts:
            raise ValueError("ARB data array is empty")
        peak = max(abs(x) for x in pts)
        if peak > 1.0:
            pts = [x / peak for x in pts]
        dac_vals = [
            -32768 if x <= -1.0 else int(round(min(1.0, x) * 32767))
            for x in pts
        ]
        payload = struct.pack("<" + "h" * len(dac_vals), *dac_vals)
        hdr = f"#{len(str(len(payload)))}{len(payload)}".encode("ascii")
        prefix = f":SOUR{channel}:DATA:DAC16 {name},END,".encode("ascii")
        with self._lock:
            self.write(f":SOUR{channel}:FUNC USER")
            self.write_raw(prefix + hdr + payload)

    def select_arb_builtin(self, channel: int, name: str):
        self.write(f":SOUR{channel}:FUNC {name.strip().upper()}")

    # ---- Channel Coupling & Copy ----
    def config_coupling(self, enabled: bool, base: str = "CH1",
                        freq_on: bool = False, freq_dev: float = 0.0,
                        ampl_on: bool = False, ampl_dev: float = 0.0,
                        phas_on: bool = False, phas_dev: float = 0.0):
        with self._lock:
            if not enabled:
                self.write(":COUP:FREQ:STAT OFF")
                self.write(":COUP:AMPL:STAT OFF")
                self.write(":COUP:PHAS:STAT OFF")
                return
            self.write(f":COUP:FREQ:STAT {'ON' if freq_on else 'OFF'}")
            if freq_on:
                self.write(f":COUP:FREQ:DEV {freq_dev:.9g}")
            self.write(f":COUP:AMPL:STAT {'ON' if ampl_on else 'OFF'}")
            if ampl_on:
                self.write(f":COUP:AMPL:DEV {ampl_dev:.6g}")
            self.write(f":COUP:PHAS:STAT {'ON' if phas_on else 'OFF'}")
            if phas_on:
                self.write(f":COUP:PHAS:DEV {phas_dev:.4g}")

    def copy_channel(self, src: int, dst: int):
        """Copies base waveform and I/O parameters (excluding output state) from src to dst channel."""
        with self._lock:
            st = self.read_channel_state(src)
            if st.get("unit"):
                self.set_voltage_unit(dst, st["unit"])
            freq = st.get("freq", 1000.0)
            amp = st.get("amp", 1.0)
            offs = st.get("offset", 0.0)
            phas = st.get("phase", 0.0)
            if math.isnan(freq):
                freq = 1000.0
            if math.isnan(amp):
                amp = 1.0
            if math.isnan(offs):
                offs = 0.0
            if math.isnan(phas):
                phas = 0.0
            self.apply_waveform(dst, st.get("shape") or "SIN", freq, amp, offs, phas)
            if st.get("load"):
                self.set_load(dst, st["load"])
            if st.get("pol"):
                self.set_polarity(dst, st["pol"])

    # ---- Frequency Counter ----
    def set_counter_state(self, on: bool):
        self.write(f":COUN {'ON' if on else 'OFF'}")

    def get_counter_state(self) -> bool:
        return self.query(":COUN?").strip().upper() in ("1", "ON")

    def config_counter(self, coupling: str = "AC", hfr: bool = False,
                       level: float = 0.0, sens_pct="LOW"):
        if isinstance(sens_pct, str):
            up = sens_pct.strip().upper()
            lvl = up if up in ("LOW", "MIDDLE", "HIGH") else "LOW"
        else:
            val = float(sens_pct)
            lvl = "LOW" if val < 33 else ("MIDDLE" if val < 67 else "HIGH")
        with self._lock:
            self.write(f":COUN:COUP {coupling.strip().upper()}")
            self.write(f":COUN:HF {'ON' if hfr else 'OFF'}")
            self.write(f":COUN:LEVE {level:.4g}")
            self.write(f":COUN:SENS {lvl}")

    def read_counter(self) -> dict:
        resp = self.query(":COUN:MEAS?")
        parts = [_to_float(p) for p in resp.split(",") if p.strip()]
        while len(parts) < 5:
            parts.append(float("nan"))
        return {
            "freq": parts[0],
            "period": parts[1],
            "duty": parts[2],
            "pos_width": parts[3],
            "neg_width": parts[4],
        }

    # ---- Trigger & Sistem ----
    def trigger(self, channel: int = 1):
        self.write(f":TRIG{channel}")

    def reset(self):
        self.write("*RST")

    def clear_status(self):
        self.write("*CLS")

    def set_beeper(self, on: bool):
        self.write(f":SYST:BEEP:STAT {'ON' if on else 'OFF'}")

    def set_ref_clock(self, source: str):
        self.write(f":SYST:ROSC:SOUR {source.strip().upper()}")  # INT / EXT

    def get_system_error(self) -> str:
        return self.query(":SYST:ERR?")

    def read_channel_state(self, channel: int) -> dict:
        with self._lock:
            return {
                "on": self.get_output(channel),
                "load": self.get_load(channel),
                "pol": self.get_polarity(channel),
                "sync": self.get_sync(channel),
                "shape": self.get_function(channel),
                "freq": self.get_frequency(channel),
                "amp": self.get_amplitude(channel),
                "unit": self.get_voltage_unit(channel),
                "offset": self.get_offset(channel),
                "phase": self.get_phase(channel),
            }

    def read_full_state(self) -> dict:
        with self._lock:
            return {
                "ch1": self.read_channel_state(1),
                "ch2": self.read_channel_state(2),
                "counter_on": self.get_counter_state(),
            }


RigolDG822 = SignalGenerator

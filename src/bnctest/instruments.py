"""Test bench abstraction layer: oscilloscope + signal generator control.

Uses `bnctest.drivers` (VisaDevice/Oscilloscope/SignalGenerator).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .drivers import Oscilloscope, SignalGenerator, VisaDevice, parse_ieee_block

SEQ_125 = [1.0, 2.0, 5.0]
SCOPE_MAX_RAW_CHUNK = 250000


class TestAborted(Exception):
    """Test aborted by user."""


class BenchError(Exception):
    """Instrument communication or configuration error."""


def snap_125(x: float, up: bool = True) -> float:
    """Rounds x to the nearest step in the 1-2-5 sequence (up or down)."""
    if x <= 0 or math.isnan(x):
        return 1.0
    exp = math.floor(math.log10(x))
    base = 10.0 ** exp
    cands = [m * base for m in (1, 2, 5, 10)]
    if up:
        for c in cands:
            if c >= x * 0.9999:
                return c
        return cands[-1]
    best = cands[0]
    for c in cands:
        if c <= x * 1.0001:
            best = c
    return best


@dataclass
class Capture:
    t: np.ndarray
    v: np.ndarray
    dt: float
    tdiv: float
    vdiv: float
    clipped: bool = False

    @property
    def n(self) -> int:
        return len(self.t)


@dataclass
class ScopeState:
    chan: dict = field(default_factory=dict)
    tdiv: float = 1e-3
    toff: float = 0.0
    acq_type: str = "NORM"
    mdep: str = "AUTO"
    trig_sweep: str = "AUTO"


class Bench:
    """Oscilloscope (Rigol DS2000A) + signal generator (Rigol DG822) test bench."""

    def __init__(self, gen_channel: int = 2, scope_channel: int = 1, log=None, abort_check=None):
        self.gen_ch = gen_channel
        self.scope_ch = scope_channel
        self.osc = Oscilloscope()
        self.gen = SignalGenerator()
        self._log = log or (lambda msg: None)
        self._abort_check = abort_check or (lambda: False)
        self.termination = None        # "50" | "hz"
        self._saved_scope: ScopeState | None = None
        self._saved_gen: dict | None = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def log(self, msg: str):
        self._log(msg)

    def check_abort(self):
        if self._abort_check():
            raise TestAborted("Test aborted by user")

    def connect(self, osc_resource: str, gen_resource: str):
        if not self.osc.connect(osc_resource):
            raise BenchError(f"Failed to connect to oscilloscope: {self.osc.last_error or osc_resource}")
        if not self.osc.is_rigol_ds2000a:
            raise BenchError(f"Unsupported oscilloscope model: {self.osc.idn}")
        if not self.gen.connect(gen_resource):
            self.osc.disconnect()
            raise BenchError(f"Failed to connect to signal generator: {self.gen.last_error or gen_resource}")

    def disconnect(self):
        try:
            if self.gen.is_connected:
                try:
                    self.gen.set_output(self.gen_ch, False)
                except Exception:
                    pass
            self.gen.disconnect()
        finally:
            self.osc.disconnect()

    @property
    def connected(self) -> bool:
        return self.osc.is_connected and self.gen.is_connected

    @property
    def osc_idn(self) -> str:
        return self.osc.idn

    @property
    def gen_idn(self) -> str:
        return self.gen.idn

    # ------------------------------------------------------------------
    # State save / restore
    # ------------------------------------------------------------------
    def save_state(self):
        o = self.osc
        st = ScopeState()
        for ch in (1, 2):
            try:
                st.chan[ch] = {
                    "disp": o.query(f":CHAN{ch}:DISP?").strip() in ("1", "ON"),
                    "scal": o.query(f":CHAN{ch}:SCAL?"),
                    "offs": o.query(f":CHAN{ch}:OFFS?"),
                    "coup": o.query(f":CHAN{ch}:COUP?"),
                    "imp": o.query(f":CHAN{ch}:IMP?"),
                    "bwl": o.query(f":CHAN{ch}:BWL?"),
                }
            except Exception:
                pass
        st.tdiv = float(o.query(":TIM:MAIN:SCAL?") or 1e-3)
        st.toff = float(o.query(":TIM:MAIN:OFFS?") or 0.0)
        st.acq_type = o.query(":ACQ:TYPE?") or "NORM"
        st.mdep = o.query(":ACQ:MDEP?") or "AUTO"
        st.trig_sweep = o.query(":TRIG:SWE?") or "AUTO"
        self._saved_scope = st
        try:
            self._saved_gen = self.gen.read_channel_state(self.gen_ch)
        except Exception:
            self._saved_gen = None

    def restore_state(self):
        """Restores instruments to a safe idle state at test completion (generator output OFF)."""
        try:
            self.gen.set_output(self.gen_ch, False)
        except Exception:
            pass
        st = self._saved_scope
        o = self.osc
        try:
            if st is not None:
                o.write(":STOP")
                o.write(f":ACQ:TYPE {st.acq_type}")
                o.write(f":ACQ:MDEP {st.mdep}")
                for ch, c in st.chan.items():
                    o.write(f":CHAN{ch}:IMP {c['imp']}")
                    o.write(f":CHAN{ch}:COUP {c['coup']}")
                    o.write(f":CHAN{ch}:SCAL {c['scal']}")
                    o.write(f":CHAN{ch}:OFFS {c['offs']}")
                    o.write(f":CHAN{ch}:BWL {c['bwl']}")
                    o.write(f":CHAN{ch}:DISP {'ON' if c['disp'] else 'OFF'}")
                o.write(f":TIM:MAIN:SCAL {st.tdiv:.6e}")
                o.write(f":TIM:MAIN:OFFS {st.toff:.6e}")
                o.write(f":TRIG:SWE {st.trig_sweep}")
            o.write(":RUN")
        except Exception:
            pass
        gs = self._saved_gen
        if gs:
            try:
                self.gen.set_load(self.gen_ch, gs.get("load") or "INF")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def prepare_scope(self):
        """Configures the oscilloscope base acquisition state (single channel, 14k depth)."""
        o = self.osc
        sc = self.scope_ch
        o.write(":STOP")
        for ch in (1, 2):
            if ch != sc:
                o.write(f":CHAN{ch}:DISP OFF")
        o.write(f":CHAN{sc}:DISP ON")
        o.write(f":CHAN{sc}:COUP DC")
        o.write(f":CHAN{sc}:BWL OFF")
        o.write(f":CHAN{sc}:PROB 1")
        o.write(f":CHAN{sc}:INV OFF")
        o.write(":ACQ:TYPE NORM")
        o.write(":TRIG:MODE EDGE")
        o.write(f":TRIG:EDG:SOUR CHAN{sc}")
        o.write(":TRIG:SWE AUTO")
        o.write(":TRIG:COUP DC")
        o.write(":TIM:MAIN:OFFS 0")
        o.write(":TIM:MODE MAIN")
        o.write(":CURS:MODE OFF")
        o.write(":RUN")
        time.sleep(0.08)
        o.write(":ACQ:MDEP 14000")
        self.gen.set_voltage_unit(self.gen_ch, "VPP")

    def set_termination(self, mode: str):
        """'50' -> scope 50 ohm + generator load 50 ohm; 'hz' -> 1 Mohm + High-Z."""
        if mode == self.termination:
            return
        self.gen.set_output(self.gen_ch, False)
        if mode == "50":
            self.osc.write(f":CHAN{self.scope_ch}:IMP FIFT")
            self.gen.set_load(self.gen_ch, 50)
        else:
            self.osc.write(f":CHAN{self.scope_ch}:IMP OMEG")
            self.gen.set_load(self.gen_ch, "INF")
        self.termination = mode
        time.sleep(0.35)

    def gen_output(self, on: bool):
        self.gen.set_output(self.gen_ch, on)
        if on:
            time.sleep(0.18)

    def gen_wave(self, shape: str, freq: float = 1000.0, vpp: float = 1.0,
                 offset: float = 0.0, phase: float = 0.0):
        sh = shape.upper()
        g = self.gen
        ch = self.gen_ch
        if sh == "DC":
            g.apply_waveform(ch, "DC", 1000.0, 1.0, offset)
        else:
            g.apply_waveform(ch, sh, freq, vpp, offset, phase)

    def gen_check_error(self) -> str:
        try:
            return self.gen.get_system_error()
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Acquisition
    # ------------------------------------------------------------------
    def _wait_ms(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            self.check_abort()
            time.sleep(min(0.05, max(0.0, end - time.time())))

    def autorange_vdiv(self, vpp_expected: float, offset: float = 0.0, headroom: float = 1.0) -> float:
        """Selects an appropriate V/div for expected Vpp (capped at 1 V/div in 50 ohm mode)."""
        vmax = 1.0 if self.termination == "50" else 10.0
        need = max(abs(offset) + vpp_expected * 0.5 * headroom, 1e-3)
        vdiv = snap_125(need / 3.2)       # peaks stay within +-3.2 divisions
        vdiv = max(0.002, min(vdiv, vmax))
        return vdiv

    def _ensure_run(self):
        """Rigol DS2302A can occasionally ignore the first :RUN after :WAV:DATA?; polls until active."""
        o = self.osc
        for _ in range(8):
            o.write(":RUN")
            time.sleep(0.08)
            st = o.query(":TRIG:STAT?").strip().upper()
            if st and "STOP" not in st:
                return
        o.write(":TRIG:SWE AUTO")
        time.sleep(0.05)
        o.write(":RUN")
        time.sleep(0.10)

    def _ensure_stop(self):
        """Safely stops Rigol DS2302A acquisition before reading :WAV:PRE? / :WAV:DATA?."""
        o = self.osc
        for _ in range(6):
            o.write(":STOP")
            time.sleep(0.05)
            st = o.query(":TRIG:STAT?").strip().upper()
            if "STOP" in st:
                return

    def capture(self, tdiv: float, vdiv: float, offset: float = 0.0,
                trig_level: float = 0.0, trig_slope: str = "POS",
                mdep: str = "14000", settle: float = 0.45, trig_sweep: str = "AUTO",
                raw: bool = False, max_points: int = 140000,
                force_trig: bool = False) -> Capture:
        """Captures a single frame: configures vertical/horizontal, waits to settle, and arms SING trigger."""
        self.check_abort()
        o = self.osc
        sc = self.scope_ch
        tdiv = snap_125(tdiv, up=True) if tdiv > 0 else 1e-6
        self._ensure_run()
        o.write(f":CHAN{sc}:SCAL {vdiv:.6g}")
        o.write(f":CHAN{sc}:OFFS {offset:.6g}")
        o.write(f":TIM:MAIN:SCAL {tdiv:.6e}")
        o.write(f":TRIG:EDG:SOUR CHAN{sc}")
        o.write(f":TRIG:EDG:SLOP {trig_slope}")
        o.write(f":TRIG:EDG:LEV {trig_level:.6g}")
        if mdep:
            o.write(f":ACQ:MDEP {mdep}")

        frame_dur = 14.0 * tdiv
        use_single = (not force_trig) and (trig_sweep.upper() in ("SING", "NORM", "AUTO"))
        if force_trig:
            # Wait for fresh frames in AUTO mode, then safely STOP instead of :TFOR
            # so :WAV:PRE? and :WAV:DATA? always belong to the same acquisition frame.
            o.write(":TRIG:SWE AUTO")
            self._ensure_run()
            wait_s = max(settle, 0.55) + min(1.5, 3.5 * frame_dur)
            self._wait_ms(wait_s)
            self._ensure_stop()
            time.sleep(0.05)
        elif use_single:
            # Wait for generator/relays to settle, then arm a fresh single trigger to flush stale buffer
            self._wait_ms(max(settle, 0.40))
            o.write(":SING")
            deadline = time.time() + max(0.75, 2.5 * frame_dur + 0.45)
            while time.time() < deadline:
                self.check_abort()
                if "STOP" in o.query(":TRIG:STAT?").strip().upper():
                    break
                time.sleep(0.025)
            else:
                if trig_sweep.upper() != "NORM":
                    o.write(":TFOR")
                    self._wait_ms(max(0.12, min(0.5, frame_dur + 0.06)))
                o.write(":STOP")
                time.sleep(0.08)

        o.write(f":WAV:SOUR CHAN{sc}")
        o.write(f":WAV:MODE {'RAW' if raw else 'NORM'}")
        o.write(":WAV:FORM BYTE")
        if not raw:
            # Short settle in NORM mode and force 1400 screen points
            pre = []
            for _ in range(5):
                o.write(":WAV:STAR 1")
                o.write(":WAV:STOP 1400")
                pre = [float(x) for x in o.query(":WAV:PRE?").split(",") if x.strip()]
                if len(pre) >= 10 and int(pre[2]) >= 1400:
                    break
                time.sleep(0.06)
        else:
            pre = [float(x) for x in o.query(":WAV:PRE?").split(",") if x.strip()]
        if len(pre) < 10 or int(pre[2]) <= 0:
            self._ensure_run()
            o.write(":TFOR")
            self._wait_ms(max(0.25, min(0.8, frame_dur + 0.1)))
            if raw or use_single:
                o.write(":STOP")
                time.sleep(0.10)
            pre = [float(x) for x in o.query(":WAV:PRE?").split(",") if x.strip()]
        if len(pre) < 10 or int(pre[2]) <= 0:
            raise BenchError("Oscilloscope produced zero waveform points")

        total_pts = int(pre[2])
        xinc = pre[4]
        yinc, yorig, yref = pre[7], pre[8], pre[9]
        if raw:
            npts = min(total_pts, int(max_points))
            chunk = 50000
            bufs = []
            start = 1
            while start <= npts:
                stop = min(npts, start + chunk - 1)
                o.write(f":WAV:STAR {start}")
                o.write(f":WAV:STOP {stop}")
                blk = parse_ieee_block(o.query_binary(":WAV:DATA?", timeout=10000))
                if not blk:
                    time.sleep(0.08)
                    blk = parse_ieee_block(o.query_binary(":WAV:DATA?", timeout=10000))
                if not blk:
                    break
                bufs.append(np.frombuffer(blk, dtype=np.uint8))
                start = stop + 1
            o.write(":WAV:MODE NORM")
            o.write(":WAV:STAR 1")
            o.write(":WAV:STOP 1400")
        else:
            bufs = []
            expected_pts = 1400
            for attempt in range(5):
                if attempt > 0:
                    o.write(":WAV:STAR 1")
                    o.write(":WAV:STOP 1400")
                    time.sleep(0.08)
                blk = parse_ieee_block(o.query_binary(":WAV:DATA?", timeout=10000))
                if blk and len(blk) >= expected_pts:
                    bufs = [np.frombuffer(blk, dtype=np.uint8)]
                    break
                if blk and attempt == 4:
                    bufs = [np.frombuffer(blk, dtype=np.uint8)]
                    break
                time.sleep(0.08)
        if use_single or raw or force_trig:
            self._ensure_run()
        if not bufs:
            raise BenchError("Failed to read waveform data from oscilloscope")
        raw_u8 = np.concatenate(bufs).astype(np.float64)
        v = (raw_u8 - yref - yorig) * yinc
        n = len(v)
        dt = xinc if xinc > 0 else (14.0 * tdiv / n)
        t = (np.arange(n, dtype=np.float64) - n / 2.0) * dt
        clipped = bool(np.any(raw_u8 <= 1) or np.any(raw_u8 >= 254))
        return Capture(t=t, v=v, dt=dt, tdiv=tdiv, vdiv=vdiv, clipped=clipped)

    def capture_periodic(self, freq: float, vpp: float, periods: float = 8.0,
                         offset: float = 0.0, trig_level: float | None = None,
                         min_tdiv: float = 5e-9, raw: bool = False) -> Capture:
        """Captures a periodic waveform selecting timebase and V/div for the target number of periods."""
        tdiv = max(min_tdiv, periods / freq / 14.0)
        vdiv = self.autorange_vdiv(vpp, offset)
        trig = offset if trig_level is None else trig_level
        settle = 0.60 if vpp < 0.15 else 0.42
        cap = self.capture(tdiv, vdiv, offset=-offset, trig_level=trig, settle=settle, trig_sweep="SING", raw=raw)
        ptp = float(np.ptp(cap.v))
        if not cap.clipped and (ptp < 0.25 * max(0.02, vpp) or ptp > 1.65 * max(0.05, vpp)):
            self._wait_ms(0.40)
            cap = self.capture(tdiv, vdiv, offset=-offset, trig_level=trig, settle=0.60, trig_sweep="SING", raw=raw)
        return cap

    def measure_dc(self, expected_v: float) -> float:
        vdiv = self.autorange_vdiv(max(0.2, abs(expected_v) * 2.0), 0.0)
        cap = self.capture(tdiv=1e-3, vdiv=vdiv, offset=0.0, trig_level=0.0, settle=0.55, force_trig=True)
        mean_v = float(np.mean(cap.v))
        std_v = float(np.std(cap.v))
        if cap.clipped or std_v > max(0.06, 0.08 * abs(expected_v)) or (abs(expected_v) >= 0.5 and abs(mean_v) < 0.3 * abs(expected_v)):
            self._wait_ms(0.45)
            cap = self.capture(tdiv=1e-3, vdiv=vdiv, offset=0.0, trig_level=0.0, settle=0.65, force_trig=True)
            mean_v = float(np.mean(cap.v))
        return mean_v


def discover_instruments(saved_lan=None, log=None):
    """Discovers USB (DG822) and LAN (DS2302A) instruments. Returns (osc_resource, gen_resource)."""
    log = log or (lambda m: None)
    items = VisaDevice.list_devices_with_info(include_lan=True, saved_resources=saved_lan or [])
    osc = ""
    gen = ""
    for res, idn in items:
        up = res.upper()
        idn_up = (idn or "").upper()
        log(f"VISA resource: {res} {idn}")
        if "0X0643" in up or "DG8" in up or "DG8" in idn_up:
            gen = gen or res
        elif up.startswith("TCPIP") and (not idn or "DS2" in idn_up or "MSO2" in idn_up or "RIGOL" in idn_up):
            osc = osc or res
        elif "0X04B0" in up:
            osc = osc or res
    return osc, gen

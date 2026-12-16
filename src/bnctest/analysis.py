"""Waveform analysis functions (pure NumPy, hardware-independent).

All functions accept time (s) and voltage (V) arrays without any oscilloscope
or generator dependency, making them straightforward to unit-test with synthetic data.
"""
from __future__ import annotations

import math

import numpy as np

NAN = float("nan")


# ----------------------------------------------------------------------
# Sine fitting / harmonic analysis
# ----------------------------------------------------------------------
def sine_fit(t: np.ndarray, v: np.ndarray, f: float, nharm: int = 1) -> dict:
    """Least-squares sine fit at a known frequency.

    When nharm > 1, fundamental + (nharm - 1) harmonics are fitted simultaneously.
    Returns: amp (peak amplitude), vpp, offset, phase, harm (list of harmonic amplitudes),
    resid_rms (fit residual RMS), thd (ratio 0..1).
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    cols = []
    for k in range(1, nharm + 1):
        w = 2.0 * np.pi * f * k * t
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    cols.append(np.ones_like(t))
    a = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(a, v, rcond=None)
    harm = [float(np.hypot(coef[2 * i], coef[2 * i + 1])) for i in range(nharm)]
    resid = v - a @ coef
    amp = harm[0]
    thd = (math.sqrt(sum(h * h for h in harm[1:])) / amp) if (amp > 0 and nharm > 1) else NAN
    phase = math.atan2(coef[1], coef[0])
    return {
        "amp": amp,
        "vpp": 2.0 * amp,
        "offset": float(coef[-1]),
        "phase": phase,
        "harm": harm,
        "resid_rms": float(np.sqrt(np.mean(resid ** 2))),
        "thd": thd,
    }


def trim_to_whole_periods(t: np.ndarray, v: np.ndarray, f: float):
    """Trims the record to an integer number of periods (reduces spectral leakage)."""
    if len(t) < 4 or f <= 0:
        return t, v
    span = t[-1] - t[0]
    n = int(math.floor(span * f))
    if n < 1:
        return t, v
    keep = t <= (t[0] + n / f)
    return t[keep], v[keep]


# ----------------------------------------------------------------------
# Level / edge measurements
# ----------------------------------------------------------------------
def top_base(v: np.ndarray, bins: int = 100):
    """Finds (base, top) levels via histogram modes (square/pulse signals)."""
    v = np.asarray(v, dtype=np.float64)
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo < 1e-9:
        return lo, hi
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    mid = bins // 2
    low_i = int(np.argmax(hist[:mid]))
    high_i = mid + int(np.argmax(hist[mid:]))
    base = float(np.mean(v[(v >= edges[low_i]) & (v <= edges[low_i + 1])]))
    top = float(np.mean(v[(v >= edges[high_i]) & (v <= edges[high_i + 1])]))
    return base, top


def level_crossings(t: np.ndarray, v: np.ndarray, level: float, rising: bool = True):
    """Threshold crossing times using linear interpolation."""
    s = v - level
    if rising:
        idx = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    else:
        idx = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
    if len(idx) == 0:
        return np.array([])
    denom = s[idx + 1] - s[idx]
    denom = np.where(denom == 0, 1e-18, denom)
    frac = -s[idx] / denom
    return t[idx] + frac * (t[idx + 1] - t[idx])


def hysteresis_crossings(t: np.ndarray, v: np.ndarray, mid: float, hyst: float):
    """Returns rising and falling crossing times with hysteresis (immune to quantization noise)."""
    lo = mid - abs(hyst)
    hi = mid + abs(hyst)
    up_times = []
    dn_times = []
    # Determine initial state
    state = 1 if v[0] >= mid else -1
    for i in range(1, len(v)):
        if state < 0 and v[i] >= hi:
            # Scan backward to find mid-level crossing
            j = i
            while j > 0 and v[j - 1] > mid:
                j -= 1
            dv = v[j] - v[j - 1]
            tc = t[j - 1] + ((mid - v[j - 1]) / dv if abs(dv) > 1e-18 else 0.5) * (t[j] - t[j - 1])
            up_times.append(float(tc))
            state = 1
        elif state > 0 and v[i] <= lo:
            j = i
            while j > 0 and v[j - 1] < mid:
                j -= 1
            dv = v[j] - v[j - 1]
            tc = t[j - 1] + ((mid - v[j - 1]) / dv if abs(dv) > 1e-18 else 0.5) * (t[j] - t[j - 1])
            dn_times.append(float(tc))
            state = -1
    return np.asarray(up_times, dtype=np.float64), np.asarray(dn_times, dtype=np.float64)


def edge_metrics(t: np.ndarray, v: np.ndarray, rising: bool = True,
                 base: float | None = None, top: float | None = None) -> dict:
    """10-90% rise/fall time, overshoot, and preshoot for the first valid edge.

    Return keys: rise (s), t50 (s), overshoot_pct, preshoot_pct, base, top.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    b, tp = top_base(v)
    base = b if base is None else base
    top = tp if top is None else top
    amp = top - base
    out = {"rise": NAN, "t50": NAN, "overshoot_pct": NAN, "preshoot_pct": NAN,
           "base": base, "top": top, "amp": amp}
    if amp <= 1e-6:
        return out
    l10 = base + 0.1 * amp
    l50 = base + 0.5 * amp
    l90 = base + 0.9 * amp
    c10 = level_crossings(t, v, l10, rising)
    c90 = level_crossings(t, v, l90, rising)
    c50 = level_crossings(t, v, l50, rising)
    if len(c10) == 0 or len(c90) == 0 or len(c50) == 0:
        return out
    # First valid 10->90 (rising) or 90->10 (falling) pair around the edge
    if rising:
        for a in c10:
            nxt = c90[c90 > a]
            if len(nxt):
                b90 = nxt[0]
                out["rise"] = float(b90 - a)
                m = c50[(c50 >= a) & (c50 <= b90)]
                out["t50"] = float(m[0]) if len(m) else float(0.5 * (a + b90))
                break
    else:
        for b90 in c90:
            nxt = c10[c10 > b90]
            if len(nxt):
                a10 = nxt[0]
                out["rise"] = float(a10 - b90)
                m = c50[(c50 >= b90) & (c50 <= a10)]
                out["t50"] = float(m[0]) if len(m) else float(0.5 * (b90 + a10))
                break
    if not math.isnan(out["rise"]):
        t50 = out["t50"]
        win = max(6.0 * out["rise"], 30e-9)
        opp = level_crossings(t, v, l50, not rising)
        next_opp = opp[opp > t50]
        prev_opp = opp[opp < t50]
        t_after_end = min(t50 + win, float(next_opp[0]) - 2.0 * out["rise"]) if len(next_opp) else t50 + win
        t_before_start = max(t50 - win, float(prev_opp[-1]) + 2.0 * out["rise"]) if len(prev_opp) else t50 - win
        before = v[(t >= t_before_start) & (t < t50 - 1.5 * out["rise"])]
        after = v[(t > t50 + 1.5 * out["rise"]) & (t <= t_after_end)]
        if rising:
            if len(after):
                out["overshoot_pct"] = max(0.0, (float(np.max(after)) - top) / amp * 100.0)
            if len(before):
                out["preshoot_pct"] = max(0.0, (base - float(np.min(before))) / amp * 100.0)
        else:
            if len(after):
                out["overshoot_pct"] = max(0.0, (base - float(np.min(after))) / amp * 100.0)
            if len(before):
                out["preshoot_pct"] = max(0.0, (float(np.max(before)) - top) / amp * 100.0)
    return out


def duty_cycle(t: np.ndarray, v: np.ndarray) -> dict:
    """Hysteresis-based 50%-level duty cycle, pulse width, and period for square/pulse signals."""
    base, top = top_base(v)
    amp = top - base
    res = {"duty_pct": NAN, "period": NAN, "width": NAN, "freq": NAN}
    if amp <= 1e-6:
        return res
    mid = 0.5 * (base + top)
    up, dn = hysteresis_crossings(t, v, mid, 0.08 * amp)
    if len(up) < 2 or len(dn) < 1:
        return res
    periods = np.diff(up)
    period = float(np.median(periods))
    widths = []
    for u in up[:-1]:
        d = dn[dn > u]
        if len(d):
            widths.append(d[0] - u)
    if not widths:
        return res
    width = float(np.median(widths))
    res.update(duty_pct=width / period * 100.0, period=period, width=width, freq=1.0 / period)
    return res


def ramp_linearity(t: np.ndarray, v: np.ndarray, f: float) -> dict:
    """Triangle/ramp wave linearity and symmetry.

    Fits a straight line to the rising segments and reports RMS deviation as % of Vpp.
    sym_pct: ratio of rising duration to total period (%).
    """
    base, top = float(np.min(v)), float(np.max(v))
    amp = top - base
    res = {"lin_err_pct": NAN, "sym_pct": NAN, "vpp": amp}
    if amp <= 1e-6 or f <= 0:
        return res
    dv = np.gradient(v)
    k = max(3, int(len(v) / 250))
    dv_s = np.convolve(dv, np.ones(k) / k, mode="same")
    slope_ref = float(np.percentile(np.abs(dv_s), 75))
    sel = (dv_s > 0.35 * slope_ref) & (v > base + 0.15 * amp) & (v < top - 0.15 * amp)
    if np.count_nonzero(sel) < 8:
        return res
    idx = np.where(sel)[0]
    breaks = np.where(np.diff(idx) > 1)[0]
    segs = [s for s in np.split(idx, breaks + 1) if len(s) >= 8]
    if not segs:
        return res
    errs = []
    for s in segs:
        p = np.polyfit(t[s], v[s], 1)
        rms_err = float(np.sqrt(np.mean((v[s] - np.polyval(p, t[s])) ** 2)))
        errs.append(rms_err)
    res["lin_err_pct"] = float(np.median(errs)) / amp * 100.0
    # Symmetry: up -> dn with hysteresis (fallback to complement of dn -> up)
    mid = base + 0.5 * amp
    up, dn = hysteresis_crossings(t, v, mid, 0.06 * amp)
    if len(up) >= 1 and len(dn) >= 1:
        times = [d[0] - u for u in up if len(d := dn[dn > u])]
        if times:
            res["sym_pct"] = float(np.median(times)) * f * 100.0
        else:
            times_dn = [u[0] - d for d in dn if len(u := up[up > d])]
            if times_dn:
                res["sym_pct"] = 100.0 - float(np.median(times_dn)) * f * 100.0
    if math.isnan(res["sym_pct"]) and np.count_nonzero(np.abs(dv_s) > 0.2 * slope_ref) > 10:
        pos_cnt = float(np.count_nonzero(dv_s > 0.2 * slope_ref))
        neg_cnt = float(np.count_nonzero(dv_s < -0.2 * slope_ref))
        if pos_cnt + neg_cnt > 0:
            res["sym_pct"] = pos_cnt / (pos_cnt + neg_cnt) * 100.0
    return res


# ----------------------------------------------------------------------
# TDR-style reflection analysis
# ----------------------------------------------------------------------
def step_plateaus(t: np.ndarray, v: np.ndarray, edge: dict, min_len_ns: float = 2.0) -> dict:
    """Extracts post-edge step plateaus.

    Finds the initial settled level (V1) after the 50% edge and the final settled
    level (Vfinal), and estimates the round-trip transition delay between plateaus.
    Returns: v1, vfinal, round_trip (two-way transit time in s) or NaN.
    """
    out = {"v1": NAN, "vfinal": NAN, "round_trip": NAN, "ripple_pct": NAN}
    if math.isnan(edge.get("t50", NAN)):
        return out
    t50 = edge["t50"]
    rise = edge["rise"]
    base = edge["base"]
    top = edge["top"]
    amp = top - base
    if amp <= 1e-6:
        return out
    after = (t > t50 + 0.6 * rise)
    ta, va = t[after], v[after]
    if len(ta) < 10:
        return out
    # vfinal: average over final 20% of the capture
    n_end = max(5, len(va) // 5)
    vfinal = float(np.mean(va[-n_end:]))
    out["vfinal"] = vfinal
    # Peak post-step deviation (ringing / reflection amplitude)
    out["ripple_pct"] = float(np.max(np.abs(va - vfinal)) / amp * 100.0)
    # v1: first locally flat plateau after the rising edge
    win = max(3, int(round(2e-9 / max(1e-12, float(np.median(np.diff(t)))))))
    if len(va) <= win + 2:
        return out
    # Sliding-window standard deviation
    cs = np.cumsum(np.insert(va, 0, 0.0))
    cs2 = np.cumsum(np.insert(va ** 2, 0, 0.0))
    n = len(va) - win
    mean = (cs[win:win + n] - cs[:n]) / win
    var = np.maximum((cs2[win:win + n] - cs2[:n]) / win - mean ** 2, 0.0)
    std = np.sqrt(var)
    thr = 0.012 * amp
    flat = np.where(std < thr)[0]
    if len(flat):
        i0 = flat[0]
        out["v1"] = float(mean[i0])
        # End of the first flat plateau -> transition to next step
        end = i0
        while end < n and std[end] < thr and abs(mean[end] - mean[i0]) < 0.03 * amp:
            end += 1
        out["round_trip"] = float(ta[min(end, len(ta) - 1)] - t50)
    return out


# ----------------------------------------------------------------------
# Noise / single-sided FFT spectrum
# ----------------------------------------------------------------------
def noise_stats(t: np.ndarray, v: np.ndarray) -> dict:
    """Noise metrics under 0 V DC output: AC RMS, pk-pk, 50/100 Hz hum, and spectral peak."""
    v = np.asarray(v, dtype=np.float64)
    ac = v - np.mean(v)
    dt = float(np.median(np.diff(t)))
    n = len(ac)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(ac * win)) / (np.sum(win) / 2.0)
    freqs = np.fft.rfftfreq(n, dt)
    peak_i = 1 + int(np.argmax(spec[1:])) if len(spec) > 2 else 0
    hum_mask = (freqs >= 40.0) & (freqs <= 120.0)
    hum_amp = float(np.max(spec[hum_mask])) if np.any(hum_mask) else NAN
    return {
        "rms": float(np.std(ac)),
        "pkpk": float(np.max(v) - np.min(v)),
        "mean": float(np.mean(v)),
        "peak_freq": float(freqs[peak_i]) if len(freqs) else NAN,
        "peak_amp": float(spec[peak_i]) if len(spec) else NAN,
        "hum_amp": hum_amp,
        "freqs": freqs,
        "spec": spec,
    }


# ----------------------------------------------------------------------
# PRBS eye diagram
# ----------------------------------------------------------------------
def eye_analysis(t: np.ndarray, v: np.ndarray, bitrate: float) -> dict:
    """Clock recovery + eye diagram metrics from a PRBS capture.

    Estimates actual UI from hysteresis crossings and folds samples onto 1 UI.
    Returns: eye_height_pct, eye_width_pct, jitter_pp_ps, ui (s), fold_t, fold_v, n_bits.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    res = {"eye_height_pct": NAN, "eye_width_pct": NAN, "jitter_pp_ps": NAN,
           "ui": 1.0 / bitrate if bitrate > 0 else NAN, "n_bits": 0,
           "fold_t": None, "fold_v": None, "base": NAN, "top": NAN}
    base, top = top_base(v)
    amp = top - base
    res["base"] = base
    res["top"] = top
    if amp <= 1e-6 or bitrate <= 0:
        return res
    mid = 0.5 * (base + top)
    up, dn = hysteresis_crossings(t, v, mid, 0.08 * amp)
    raw_cross = np.sort(np.concatenate([up, dn]))
    ui0 = 1.0 / bitrate
    # Filter out double crossings closer than 0.55*UI
    cross_list = []
    for c in raw_cross:
        if not cross_list or (c - cross_list[-1]) >= 0.55 * ui0:
            cross_list.append(float(c))
    cross = np.asarray(cross_list, dtype=np.float64)
    if len(cross) < 12:
        return res
    # Actual UI via linear regression of crossing times vs integer UI counts
    n_acc = np.zeros(len(cross), dtype=np.float64)
    for i in range(1, len(cross)):
        step_bits = max(1, round((cross[i] - cross[i - 1]) / ui0))
        n_acc[i] = n_acc[i - 1] + step_bits
    p = np.polyfit(n_acc, cross, 1)
    ui = float(p[0])
    if not (0.9 * ui0 < ui < 1.1 * ui0):
        ui = ui0
        t0 = float(cross[0])
    else:
        t0 = float(p[1])
    jit = cross - (t0 + n_acc * ui)
    # Phase: 0 and 1 at edge transitions, 0.5 at eye center
    phase = np.mod(t - t0, ui) / ui
    # Eye height: separation between upper and lower rails around eye center (0.44..0.56 UI)
    ctr = (phase > 0.44) & (phase < 0.56)
    vc = v[ctr]
    if len(vc) < 20:
        return res
    hi = vc[vc > mid]
    lo = vc[vc <= mid]
    if len(hi) < 5 or len(lo) < 5:
        return res
    height = float(np.percentile(hi, 2) - np.percentile(lo, 98))
    res["eye_height_pct"] = max(0.0, height / amp * 100.0)
    # Eye width: 1 UI minus peak-to-peak edge jitter
    jit_pp = float(np.percentile(jit, 99.5) - np.percentile(jit, 0.5))
    res["jitter_pp_ps"] = jit_pp * 1e12
    res["eye_width_pct"] = max(0.0, (1.0 - jit_pp / ui) * 100.0)
    res["ui"] = ui
    res["n_bits"] = int(n_acc[-1])
    step = max(1, len(t) // 8000)
    res["fold_t"] = phase[::step]
    res["fold_v"] = v[::step]
    return res


def am_envelope_metrics(t: np.ndarray, v: np.ndarray, f_carrier: float, f_mod: float) -> dict:
    """Extracts carrier amplitude and modulation depth from an AM-modulated capture."""
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    res = {"carrier_vpp": NAN, "env_max_vpp": NAN, "env_min_vpp": NAN, "depth_pct": NAN}
    dt = float(np.median(np.diff(t)))
    if dt <= 0 or f_carrier <= 0 or f_mod <= 0:
        return res
    # Sliding-window peak-to-peak envelope (at least 1.5 carrier periods)
    win = max(5, int(round(1.5 / (f_carrier * dt))))
    if win >= len(v) // 4:
        return res
    stride = max(1, win // 3)
    envs = []
    ts = []
    for i in range(0, len(v) - win, stride):
        seg = v[i:i + win]
        envs.append(float(np.max(seg) - np.min(seg)))
        ts.append(float(t[i + win // 2]))
    envs = np.asarray(envs, dtype=np.float64)
    ts = np.asarray(ts, dtype=np.float64)
    fit = sine_fit(ts, envs, f_mod, nharm=1)
    mean_env = fit["offset"]
    mod_amp = fit["amp"]
    if mean_env <= 1e-6:
        return res
    res["carrier_vpp"] = float(mean_env)
    res["env_max_vpp"] = float(mean_env + mod_amp)
    res["env_min_vpp"] = float(max(0.0, mean_env - mod_amp))
    res["depth_pct"] = float(mod_amp / mean_env * 100.0)
    return res


def db(ratio: float) -> float:
    if ratio is None or ratio <= 0 or math.isnan(ratio):
        return NAN
    return 20.0 * math.log10(ratio)

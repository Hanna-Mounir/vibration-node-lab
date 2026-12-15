"""
Milestone 4 — testing and validation of the Vibration Node Lab simulation.

Every test compares a result of the simulation with something the simulation does not contain:

  Theory       a closed-form result, checked by an independent numerical method (time-domain integration of the
               equation of motion, a Langevin simulation of the thermal noise, the full acquisition chain)
  Datasheet    ADXL345 datasheet values (noise, self-test limits)
  Standard     ISO 10816-1 Class I zone boundaries
  Requirement  the targets R1–R8 set in Table 1 of the Milestone 3 report
  Measured     a bench recording of the real ADXL345 + ESP32 data path on the 12 V PC fan (sensor not yet mounted)

All tests run at the final design point of Milestone 3 (Table 6). Nothing here is tuned to make a test pass:
the criteria were fixed before the tests were run and are listed with each result.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd

import sensor_model as sm
import signal_model as sg
import health as hl

G0 = sm.G0
KB = sm.KB
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_CSV = os.path.join(HERE, "data", "bench_A8_fan_pwm100.csv")
BENCH_JSON = os.path.join(HERE, "data", "bench_A8_fan_pwm100.json")
DESIGN = sm.SensorParams()                      # final design point (Milestone 3, Table 6)
ISO_AB_MG_24_7 = sg.velocity_to_accel_mg(0.71, 24.7)   # R2 target: 11.2 mg

BASIS = ("Measured", "Simulated", "Assumed", "Datasheet")


# =============================================================================================== helpers
def _row(tid, group, title, conditions, reference, predicted, result, unit, error, criterion, passed, basis="Simulated"):
    return dict(ID=tid, Group=group, Test=title, Conditions=conditions, Reference=reference, Predicted=predicted,
                Result=result, Unit=unit, Error=error, Criterion=criterion, Passed=bool(passed), Basis=basis)


def _pct(sim, ref):
    return (sim / ref - 1) * 100


def _epct(x, d=3):
    """Signed percentage text; values that round to zero are shown as below the last digit."""
    return f"< {10 ** -d:.{d}f} %" if abs(x) < 0.5 * 10 ** -d else f"{x:+.{d}f} %"


def _quiet_machine(rpm=1800.0, unb=0.0):
    """Machine with a pure 1× tone (no blade pass, no background) — a clean test input."""
    return sg.MachineState(rpm=rpm, unbalance_mm_s=unb, blade_pass_mg=0.0, background_mg=0.0)


# =============================================================================================== T1 — dynamics
def ode_frequency_response(p: sm.SensorParams = DESIGN, freqs=None, a_g: float = 0.1, cycles: int = 2,
                           pts_per_period: int = 60) -> dict:
    """Integrate the proof-mass equation of motion in time (RK4) under sinusoidal acceleration and read the
    steady-state gain and phase with a least-squares sine fit — an independent check of the closed-form |H(f)|.

        x'' + 2ζω0 x' + ω0² x (1 + β x²/d0²) = a(t)        (cubic spring kept; a_g small)
    """
    if freqs is None:
        freqs = np.unique(np.round(np.concatenate([np.geomspace(20, 5000, 31), np.arange(1500, 1725, 5), [500.0]]), 6))
    freqs = np.asarray(freqs, float)
    f0 = sm.natural_frequency(p)
    w0 = 2 * np.pi * f0
    z = p.zeta
    xs = (p.m_mg * 1e-6) * a_g * G0 / sm.k_at_temp(p)            # static deflection [m]
    nl = p.beta * (xs / (p.d0_um * 1e-6)) ** 2                   # cubic term in normalised units
    w = 2 * np.pi * freqs
    dt = 1.0 / (max(freqs.max(), f0) * pts_per_period)
    settle = 25.0 / (z * w0)                                     # transient decays by e^-25
    n = int(np.ceil((settle + cycles / freqs.min()) / dt))
    start = n - np.round(cycles / (freqs * dt)).astype(int)      # fit window: the last `cycles` periods
    y = np.zeros_like(freqs); v = np.zeros_like(freqs)
    S = np.zeros((len(freqs), 3, 3)); B = np.zeros((len(freqs), 3))

    def acc(t, y, v):
        return w0 ** 2 * (np.sin(w * t) - y - nl * y ** 3) - 2 * z * w0 * v

    for i in range(n):
        t = i * dt
        if i >= start.min():
            on = i >= start
            s, c = np.sin(w * t), np.cos(w * t)
            basis = np.stack([s, c, np.ones_like(s)], axis=1) * on[:, None]
            S += basis[:, :, None] * basis[:, None, :]
            B += basis * y[:, None]
        k1y, k1v = v, acc(t, y, v)
        k2y, k2v = v + 0.5 * dt * k1v, acc(t + 0.5 * dt, y + 0.5 * dt * k1y, v + 0.5 * dt * k1v)
        k3y, k3v = v + 0.5 * dt * k2v, acc(t + 0.5 * dt, y + 0.5 * dt * k2y, v + 0.5 * dt * k2v)
        k4y, k4v = v + dt * k3v, acc(t + dt, y + dt * k3y, v + dt * k3v)
        y = y + dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    coef = np.linalg.solve(S, B[:, :, None])[:, :, 0]
    gain = np.hypot(coef[:, 0], coef[:, 1])
    phase = np.degrees(np.arctan2(coef[:, 1], coef[:, 0]))
    theory = sm.freq_response(p, freqs)
    r = freqs / f0
    phase_th = -np.degrees(np.arctan2(2 * z * r, 1 - r ** 2))
    # -3 dB and -90° crossings of the simulated curve (linear interpolation in log f)
    lf = np.log(freqs)
    j = np.where((gain[:-1] >= 1 / np.sqrt(2)) & (gain[1:] < 1 / np.sqrt(2)))[0][0]
    f3_sim = float(np.exp(np.interp(1 / np.sqrt(2), [gain[j + 1], gain[j]], [lf[j + 1], lf[j]])))
    k = np.where((phase[:-1] > -90) & (phase[1:] <= -90))[0][0]
    f0_sim = float(np.exp(np.interp(-90, [phase[k + 1], phase[k]], [lf[k + 1], lf[k]])))
    g500 = float(gain[np.argmin(np.abs(freqs - 500))])
    return dict(f=freqs, gain=gain, phase=phase, theory=theory, phase_th=phase_th, f3_sim=f3_sim, f3_th=sm.f3db(p),
                f0_sim=f0_sim, f0_th=f0, g500=g500, g500_th=float(sm.freq_response(p, np.array([500.0]))[0]),
                max_dev=float(np.max(np.abs(gain / theory - 1)) * 100), a_g=a_g, dt=dt, steps=n)


# =============================================================================================== T2 — calibration
def small_signal_calibration(p: sm.SensorParams = DESIGN, a_max: float = 0.25, levels: int = 11, repeats: int = 20,
                             seed: int = 2) -> dict:
    """The Milestone 3 virtual calibration repeated at ±0.25 g, where the spring is linear: the fitted slope must
    equal the closed-form sensitivity G·Vb·m·g/(k·d0)."""
    cal = sm.virtual_calibration(replace(p, a_min=-a_max, a_max=a_max), levels=levels, repeats=repeats, seed=seed)
    a = np.repeat(cal["a"], repeats)
    se = cal["pooled_sd"] / np.sqrt(np.sum((a - a.mean()) ** 2))
    return dict(S_sim=float(cal["S"]), S_se=float(se), S_th=float(sm.linear_sensitivity_mv(p)), cal=cal)


# =============================================================================================== T3 — Brownian noise
def langevin_brownian(p: sm.SensorParams = DESIGN, n_real: int = 64, t_sim: float = 0.8, wdt: float = 0.05,
                      decim: int = 10, seed: int = 4) -> dict:
    """Simulate the proof mass as a damped spring-mass kicked by thermal force noise (Langevin equation, BAOAB
    integrator) and compare (i) its displacement variance with equipartition, kT/k, and (ii) its low-frequency
    displacement spectrum, converted to acceleration, with the closed-form Brownian floor √(4kTω0/(mQ))."""
    rng = np.random.default_rng(seed)
    m = p.m_mg * 1e-6
    k = sm.k_at_temp(p)
    T = p.temp_c + 273.15
    w0 = np.sqrt(k / m)
    gam = 2 * p.zeta * w0
    dt = wdt / w0
    n = int(t_sim / dt) // decim * decim
    c1 = np.exp(-gam * dt)
    c2 = np.sqrt((1 - c1 ** 2) * KB * T / m)
    x = rng.normal(0, np.sqrt(KB * T / k), n_real)
    v = rng.normal(0, np.sqrt(KB * T / m), n_real)
    acc_sum = np.zeros(n_real)
    sq_sum = np.zeros(n_real)
    xd = np.empty((n // decim, n_real))
    for i in range(n):
        v += 0.5 * dt * (-k / m * x)
        x += 0.5 * dt * v
        v = c1 * v + c2 * rng.standard_normal(n_real)
        x += 0.5 * dt * v
        v += 0.5 * dt * (-k / m * x)
        acc_sum += x
        sq_sum += x * x
        if (i + 1) % decim == 0:                     # block average = anti-alias filter before decimation
            xd[(i + 1) // decim - 1] = acc_sum / decim
            acc_sum[:] = 0
    fs = 1 / (dt * decim)
    var_sim = float(np.mean(sq_sum) / n)                          # every step, before decimation
    nper = 2048
    win = np.hanning(nper)
    step = nper // 2
    psd = []
    for r in range(n_real):
        for s0 in range(0, len(xd) - nper + 1, step):
            seg = xd[s0:s0 + nper, r]
            X = np.fft.rfft((seg - seg.mean()) * win)
            psd.append(2 * np.abs(X) ** 2 / (fs * np.sum(win ** 2)))
    psd = np.mean(psd, axis=0)
    f = np.fft.rfftfreq(nper, 1 / fs)
    band = (f >= 20) & (f <= 200)
    sx = float(np.mean(psd[band] / sm.freq_response(p, f[band]) ** 2))      # |H|² ≥ 0.9996 in this band
    a_n_ug = np.sqrt(sx) * w0 ** 2 / G0 * 1e6
    return dict(var_sim=var_sim, var_th=KB * T / k, a_n_sim=float(a_n_ug), a_n_th=float(sm.brownian_floor_ug(p)),
                f=f, psd=psd, n_avg=n_real * ((len(xd) - nper) // step + 1), T=T)


# =============================================================================================== T4 — spectral line noise
def line_noise(odr: float = 3200.0, nfft: int = 4096, averages: int = 4, reps: int = 24, f_lo=50.0, f_hi=1500.0) -> dict:
    """Stationary sensor through the full acquisition chain (noise, quantisation, Hann FFT, 4 averages): the r.m.s. of
    the line amplitudes must match σ·√(ENBW/(ODR/2)) (Heinzel et al.), so 3σ = the 1× detection limit."""
    lines, last = [], None
    for seed in range(reps):
        d = sg.acquire(_quiet_machine(), sg.SensorState(odr=odr), duration_s=nfft * averages / odr, seed=100 + seed)
        sp = sg.spectrum(d["acc"][0], odr, nfft, averages)
        m = (sp["f"] >= f_lo) & (sp["f"] <= f_hi)
        lines.append(sp["amp"][m])
        last = sp
    lines = np.concatenate(lines)
    sigma_line = float(np.sqrt(np.mean(lines ** 2)) * 1e3)
    return dict(lod_sim=3 * sigma_line, lod_th=float(sg.line_detection_limit_mg(odr, nfft)), n_lines=len(lines), sp=last)


# =============================================================================================== D1 — ADXL345 noise
def adxl_noise_vs_odr(odrs=(100, 200, 400, 800, 1600, 3200), n: int = 20000, seed: int = 7) -> pd.DataFrame:
    rows = []
    for i, odr in enumerate(odrs):
        d = sg.acquire(_quiet_machine(), sg.SensorState(odr=float(odr)), duration_s=n / odr, seed=seed + i)
        sd = d["acc"].std(axis=1) / sg.LSB_G
        ds = np.array(sg.NOISE_LSB_100HZ) * np.sqrt(odr / 100)
        rows.append(dict(odr=odr, x_sim=sd[0], x_ds=ds[0], z_sim=sd[2], z_ds=ds[2]))
    df = pd.DataFrame(rows)
    df["x_err"] = _pct(df.x_sim, df.x_ds)
    df["z_err"] = _pct(df.z_sim, df.z_ds)
    return df


# =============================================================================================== D2 — self-test
def selftest_cases(losses=(0, 5, 15, 30), vs=3.3, tol=10) -> pd.DataFrame:
    """Self-test decision for a healthy and three degraded elements: the M3 rule is datasheet limits AND ±10 % of
    the commissioning baseline. Expected: pass, pass, fail, fail."""
    import figs
    lim = sg.self_test_limits_g(vs)
    rows = []
    for loss in losses:
        s = figs.compute_selftest(dict(vs=vs, loss=loss, tol=tol))
        z = next(r for r in s["res"] if r[0] == "z")
        in_ds = all(lim[ax][0] <= meas <= lim[ax][1] for ax, meas, _, _ in s["res"])
        rows.append(dict(loss=loss, z_meas=z[1], z_dev=z[2], inside_datasheet=in_ds, passed=all(r[3] for r in s["res"]),
                         expected=abs(loss) <= tol))
    return pd.DataFrame(rows)


# =============================================================================================== D3 — ISO 10816-1
def velocity_noise_floor(odr=3200.0, f_lo=10.0, f_hi=1000.0) -> float:
    """r.m.s. velocity [mm/s] that the ADXL345 white noise alone adds in the 10–1000 Hz ISO band."""
    sigma = sg.adxl_noise_g(odr)[0] * G0                    # m/s² rms over 0 … ODR/2
    psd = sigma ** 2 / (odr / 2)
    return float(np.sqrt(psd / (2 * np.pi) ** 2 * (1 / f_lo - 1 / f_hi)) * 1e3)


def iso_end_to_end(velocities=(0.5, 1.2, 3.0, 6.0), rpm: float = 1638.0, seed: int = 31) -> pd.DataFrame:
    """Inject a 1× tone of known velocity at the measured fan speed and run the whole chain (mount, ADXL345 noise,
    quantisation, FFT N = 4096 × 4, velocity 10–1000 Hz). Prediction: √(v² + v_noise²) and the ISO zone of v."""
    vn = velocity_noise_floor()
    rows = []
    for i, v in enumerate(velocities):
        d = sg.acquire(_quiet_machine(rpm, v), sg.SensorState(), duration_s=4 * 4096 / 3200, seed=seed + i)
        sp = sg.spectrum(d["acc"][0], 3200, 4096, 4)
        vm = sg.velocity_rms_mm_s(sp, 10, 1000)
        pred = float(np.hypot(v, vn))
        rows.append(dict(v_in=v, v_pred=pred, v_sim=vm, err=_pct(vm, pred), zone_true=sg.iso_zone(v),
                         zone_sim=sg.iso_zone(vm)))
    return pd.DataFrame(rows)


def iso_sweep(velocities=None, rpm: float = 1638.0, seed: int = 50) -> pd.DataFrame:
    if velocities is None:
        velocities = np.geomspace(0.1, 10, 21)
    vn = velocity_noise_floor()
    out = []
    for i, v in enumerate(velocities):
        d = sg.acquire(_quiet_machine(rpm, float(v)), sg.SensorState(), duration_s=4 * 4096 / 3200, seed=seed + i)
        sp = sg.spectrum(d["acc"][0], 3200, 4096, 4)
        out.append(dict(v_in=float(v), v_sim=sg.velocity_rms_mm_s(sp, 10, 1000), v_pred=float(np.hypot(v, vn))))
    return pd.DataFrame(out)


# =============================================================================================== R2 — 1× at the ISO boundary
def r2_boundary_tone(seed: int = 9) -> dict:
    rpm = 24.7 * 60
    d = sg.acquire(_quiet_machine(rpm, 0.71), sg.SensorState(), duration_s=4 * 4096 / 3200, seed=seed)
    sp = sg.spectrum(d["acc"][0], 3200, 4096, 4)
    f1, a1 = sg.peak_near(sp, 24.7)
    return dict(f1=f1, a1_mg=a1 * 1e3, a1_th=ISO_AB_MG_24_7, sp=sp)


# =============================================================================================== R3 — range
def r3_worst_case(seed: int = 12) -> dict:
    """Largest plausible input: unbalance 8 mm/s (ISO zone D) at 3000 rpm, strong looseness, rattling mount, gravity."""
    ms = sg.MachineState(rpm=3000, unbalance_mm_s=8.0, looseness=1.0)
    d = sg.acquire(ms, sg.SensorState(mount="Loose (rattling)", range_g=8.0), duration_s=4.0, seed=seed)
    d16 = sg.acquire(ms, sg.SensorState(mount="Loose (rattling)", range_g=1e3, quantise=False), duration_s=4.0, seed=seed)
    peak = float(np.max(np.abs(d16["acc"])))
    clip = float(np.mean(np.abs(d["acc"]) >= 0.98 * 8.0) * 100)
    return dict(peak_g=peak, clip_pct=clip)


# =============================================================================================== R4 — DC / gravity
def r4_tilt(tilts=(2.0, 5.0, 10.0), seed: int = 14) -> pd.DataFrame:
    rows = []
    for i, tdeg in enumerate(tilts):
        d = sg.acquire(sg.MachineState(), sg.SensorState(tilt_deg=tdeg), duration_s=1.0, seed=seed + i)
        g = d["acc"].mean(axis=1)
        est = float(np.degrees(np.arccos(g[2] / np.linalg.norm(g))))
        rows.append(dict(tilt=tdeg, est=est, err=est - tdeg, g_norm=float(np.linalg.norm(g))))
    return pd.DataFrame(rows)


# =============================================================================================== R7 — decision layer
def demo_batch(models: dict, window: int = 256, severity: float = 1.0, seed: int = 3,
               sequence=("healthy", "unbalance", "loose mount", "healthy", "gain loss", "looseness")) -> dict:
    """Same plant sequence and random draws as health.demo_stream, but the classifier is called once for all windows."""
    rng = np.random.default_rng(seed)
    g_ref = sg.gravity_vector(0.0)
    true, feats, sig = [], [], []
    for name in sequence:
        ms, ss, ramp = hl.condition(name, severity, rng)
        d = sg.acquire(ms, ss, duration_s=24 * window / ss.odr, seed=int(rng.integers(1e9)), fault_ramp_mg=ramp)
        for k in range(0, d["acc"].shape[1] - window + 1, window):
            w = d["acc"][:, k:k + window]
            feats.append(hl.window_features(w, d["fs"], ss.range_g, g_ref)); true.append(name); sig.append(w[0])
    raw = np.array(hl.CLASSES)[models["rf"].predict(np.array(feats))]
    return dict(true=np.array(true), raw=raw, groups_raw=np.array([hl.GROUP[c] for c in raw]), signal=np.concatenate(sig),
                window=window)


def conventional_node(signal: np.ndarray, window: int, thr_mg: float, k: int = 7) -> np.ndarray:
    """A conventional vibration-level node: alarm when the window r.m.s. exceeds the 99th percentile of healthy
    operation, confirmed by k of 12 windows; no sensor-health layer."""
    rms = signal.reshape(-1, window).std(axis=1) * 1e3
    return hl.gate(np.where(rms > thr_mg, "machine fault", "healthy"), k=k, n=12, k_sensor=0)


def healthy_threshold(models: dict) -> float:
    return float(np.percentile(models["Xte"][models["yte"] == 0][:, 0], 99))      # std_x of healthy windows [mg]


def _gate_stats(true_g, dec):
    sensor = true_g == hl.SENSOR
    machine = true_g == "machine fault"
    return dict(false_alarm=int(np.sum(sensor & (dec == "machine fault"))),
                check_sensor=int(np.sum(sensor & (dec == hl.SENSOR))),
                check_outside=int(np.sum(~sensor & (dec == hl.SENSOR))),
                machine_detect=int(np.sum(machine & (dec == "machine fault"))),
                agree=float(np.mean(dec == true_g)))


GATES = {"Conventional node (level alarm)": None, "M3 gate (sensor doubt 2 of 4)": 2, "M4 gate (sensor doubt 1 of 4)": 1}


def gate_study(models: dict, severity: float, seeds=range(3, 13), window: int = 256) -> pd.DataFrame:
    """Run the demo sequence with several random seeds and count, for each gate, the windows in which the node shows a
    machine alarm while the true condition is a sensor/mount fault (R7: must be 0)."""
    thr = healthy_threshold(models)
    acc = {g: dict(false_alarm=0, check_sensor=0, check_outside=0, machine_detect=0, agree=0.0) for g in GATES}
    n_sensor = n_machine = n_other = n_all = 0
    for seed in seeds:
        d = demo_batch(models, window, severity, seed)
        tg = np.array([hl.GROUP[c] for c in d["true"]])
        n_sensor += int(np.sum(tg == hl.SENSOR)); n_machine += int(np.sum(tg == "machine fault"))
        n_other += int(np.sum(tg != hl.SENSOR)); n_all += len(tg)
        for g, ks in GATES.items():
            dec = conventional_node(d["signal"], window, thr) if ks is None else hl.gate(d["groups_raw"], k=7, n=12,
                                                                                          k_sensor=ks, n_sensor=4)
            st_ = _gate_stats(tg, dec)
            for key in st_:
                acc[g][key] += st_[key] * (len(tg) if key == "agree" else 1)
    rows = []
    for g in GATES:
        a = acc[g]
        rows.append({"Node": g, "Severity": severity, "Sequences": len(list(seeds)),
                     "False machine alarm (windows)": a["false_alarm"], "Sensor/mount-fault windows": n_sensor,
                     "Check sensor during sensor faults (%)": a["check_sensor"] / n_sensor * 100,
                     "Machine fault shown during machine faults (%)": a["machine_detect"] / n_machine * 100,
                     "Check sensor outside sensor faults (%)": a["check_outside"] / n_other * 100,
                     "Agreement with true condition (%)": a["agree"] / n_all * 100})
    return pd.DataFrame(rows)


def conventional_vs_node(models: dict, window: int = 256, severity: float = 1.0, seed: int = 3, k_sensor: int = 1) -> dict:
    """The demonstration run shown on the page: one plant sequence, the conventional node and our node."""
    demo = demo_batch(models, window, severity, seed)
    true_g = np.array([hl.GROUP[c] for c in demo["true"]])
    gated = hl.gate(demo["groups_raw"], k=7, n=12, k_sensor=k_sensor, n_sensor=4)
    gated_m3 = hl.gate(demo["groups_raw"], k=7, n=12, k_sensor=2, n_sensor=4)
    conv = conventional_node(demo["signal"], window, healthy_threshold(models))
    return dict(demo=demo, true_g=true_g, gated=gated, gated_m3=gated_m3, conv=conv, ours=_gate_stats(true_g, gated),
                m3=_gate_stats(true_g, gated_m3), conventional=_gate_stats(true_g, conv),
                n_sensor=int(np.sum(true_g == hl.SENSOR)), n_machine=int(np.sum(true_g == "machine fault")),
                win_s=window / 3200, n=len(true_g), thr=healthy_threshold(models))


def classifier_scores(models: dict) -> dict:
    yte, yp = models["yte"], models["yp"]
    cm = hl.confusion(yte, yp)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return dict(acc=float(np.trace(cm) / cm.sum()) * 100, group=hl.group_accuracy(yte, yp) * 100,
                recall=dict(zip(hl.CLASSES, rec * 100)), n_test=int(len(yte)))


# =============================================================================================== measured — bench
def load_bench(path: str = BENCH_CSV):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    meta = json.load(open(BENCH_JSON)) if os.path.exists(BENCH_JSON) else {}
    return df, meta


def bench_analysis(nfft: int = 4096) -> dict | None:
    """Real ADXL345 + ESP32 recording, 12 V PC fan at 100 % PWM, sensor on the breadboard (not yet mounted).
    Same estimators as the logger's check.py: averaged Hann spectra, median noise density, Gaussian peak interpolation."""
    got = load_bench()
    if got is None:
        return None
    df, meta = got
    t = df["time_s"].to_numpy()
    acc = df[["ax_g", "ay_g", "az_g"]].to_numpy().T * 1e3                    # mg
    n = acc.shape[1]
    fs = float(meta.get("rate_hz_measured") or n / (t[-1] - t[0]))
    w = np.hanning(nfft)
    nseg = n // nfft
    spec = {}
    for i, ax in enumerate("xyz"):
        segs = acc[i, :nseg * nfft].reshape(nseg, nfft)
        segs = segs - segs.mean(axis=1, keepdims=True)
        X = np.fft.rfft(segs * w, axis=1)
        spec[ax] = ((2 * np.abs(X) / w.sum()).mean(axis=0), (2 * np.abs(X) ** 2 / (fs * (w ** 2).sum())).mean(axis=0))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    enbw = 1.5 * fs / nfft
    band = (f > 50) & (f < 1500)
    lod = {ax: float(3 * np.sqrt(np.median(spec[ax][1][band])) * np.sqrt(enbw)) for ax in "xyz"}
    amp_xy = np.sqrt(spec["x"][0] ** 2 + spec["y"][0] ** 2)
    f_tach = float(df["rpm"].mean() / 60)
    m = (f > f_tach * 0.94) & (f < f_tach * 1.06)
    i = int(np.argmax(np.where(m, amp_xy, -1)))
    a, b, c = np.log(amp_xy[i - 1]), np.log(amp_xy[i]), np.log(amp_xy[i + 1])
    dlt = 0.5 * (a - c) / (a - 2 * b + c)
    f1 = float(f[i] + dlt * (f[1] - f[0]))
    a1 = float(np.exp(b - 0.25 * (a - c) * dlt))
    g = acc.mean(axis=1) / 1e3
    loc = (f > 15) & (f < 45) & (np.abs(f - f_tach) > 1.5)
    peak_ratio = float(amp_xy[np.argmin(np.abs(f - f_tach))] / np.median(amp_xy[loc]))
    a1_rms = a1 / np.sqrt(2)
    lod_xy = float(np.hypot(lod["x"], lod["y"]))
    model_lod = {ax: float(3 * sg.adxl_noise_g(fs)[j] * np.sqrt(enbw / (fs / 2)) * 1e3) for j, ax in enumerate("xyz")}
    return dict(n=n, duration=float(n / fs), fs=fs, fs_nominal=3200.0, fifo_full=int(meta.get("fifo_full_events", -1)),
                bad_frames=int(meta.get("bad_frames", -1)), rpm=float(df["rpm"].mean()), f_tach=f_tach, f1=f1, a1_mg=a1,
                a1_rms=float(a1_rms), lod_xy=lod_xy, detected=bool(a1_rms > lod_xy), peak_ratio=peak_ratio,
                rpm_min=int(df["rpm"].min()), rpm_max=int(df["rpm"].max()),
                f1_err=_pct(f1, f_tach), bin_hz=float(fs / nfft), lod=lod, model_lod=model_lod, g=g,
                g_norm=float(np.linalg.norm(g)), f=f, amp_xy=amp_xy, started=meta.get("started", ""),
                pwm=meta.get("pwm_percent"), acc=acc / 1e3)


# =============================================================================================== suite
def run_all(models_fn, progress=None) -> dict:
    """Run every test. models_fn(window, severity, per_class) returns trained models (cached by the app)."""
    steps = 12
    tick = (lambda i, msg: progress(i / steps, msg)) if progress else (lambda i, msg: None)
    p = DESIGN
    fom = sm.figures_of_merit(p)
    rows = []

    tick(0, "Integrating the equation of motion …")
    ode = ode_frequency_response(p)
    rows.append(_row("T1", "Theory", "Natural frequency f0 (−90° phase)",
                     "Equation of motion integrated in time (RK4), 0.1 g sine, 20 Hz–5 kHz",
                     "Closed form √(k/m)/2π", f"{ode['f0_th']:.1f}", f"{ode['f0_sim']:.1f}", "Hz",
                     _epct(_pct(ode['f0_sim'], ode['f0_th'])), "|error| ≤ 0.5 %",
                     abs(_pct(ode["f0_sim"], ode["f0_th"])) <= 0.5))
    rows.append(_row("T2", "Theory", "Bandwidth f−3dB", "Same time-domain run",
                     "Closed form, 2nd-order low-pass (ζ = 0.7)", f"{ode['f3_th']:.1f}", f"{ode['f3_sim']:.1f}", "Hz",
                     _epct(_pct(ode['f3_sim'], ode['f3_th'])), "|error| ≤ 0.5 %",
                     abs(_pct(ode["f3_sim"], ode["f3_th"])) <= 0.5))
    rows.append(_row("T3", "Theory", "Gain at every test frequency", f"{len(ode['f'])} frequencies, 20 Hz–5 kHz",
                     "Closed form |H(f)|", "0", f"{ode['max_dev']:.3f}", "% max. dev.", f"{ode['max_dev']:.3f} %",
                     "max. |deviation| ≤ 0.5 %", ode["max_dev"] <= 0.5))

    tick(1, "Small-signal calibration …")
    cal = small_signal_calibration(p)
    rows.append(_row("T4", "Theory", "Small-signal sensitivity", "Virtual calibration ±0.25 g, 11 levels × 20 readings, noise on",
                     "Closed form G·Vb·m·g/(k·d0)", f"{cal['S_th']:.1f}", f"{cal['S_sim']:.1f} ± {cal['S_se']:.1f}", "mV/g",
                     f"{_pct(cal['S_sim'], cal['S_th']):+.2f} %", "|error| ≤ 0.5 %",
                     abs(_pct(cal["S_sim"], cal["S_th"])) <= 0.5))

    tick(2, "Langevin simulation of the thermal noise …")
    br = langevin_brownian(p)
    rows.append(_row("T5", "Theory", "Thermal motion of the proof mass", f"Langevin simulation, {br['T']:.0f} K, 64 runs × 0.8 s",
                     "Equipartition ⟨x²⟩ = kT/k", f"{np.sqrt(br['var_th']) * 1e12:.3f}", f"{np.sqrt(br['var_sim']) * 1e12:.3f}",
                     "pm rms", f"{_pct(np.sqrt(br['var_sim']), np.sqrt(br['var_th'])):+.2f} %", "|error| ≤ 2 %",
                     abs(_pct(np.sqrt(br["var_sim"]), np.sqrt(br["var_th"]))) <= 2))
    rows.append(_row("T6", "Theory", "Brownian noise floor", f"Same runs, spectrum 20–200 Hz, {br['n_avg']} averages",
                     "Closed form √(4kTω0/(mQ))", f"{br['a_n_th']:.3f}", f"{br['a_n_sim']:.3f}", "µg/√Hz",
                     f"{_pct(br['a_n_sim'], br['a_n_th']):+.2f} %", "|error| ≤ 3 %",
                     abs(_pct(br["a_n_sim"], br["a_n_th"])) <= 3))

    tick(3, "Noise per FFT line …")
    ln = line_noise()
    rows.append(_row("T7", "Theory", "1× line detection limit (3σ)",
                     f"Sensor at rest, 3200 Hz, N = 4096 Hann × 4, {ln['n_lines']} lines 50–1500 Hz",
                     "3σ·√(ENBW/(ODR/2)), Heinzel et al.", f"{ln['lod_th']:.3f}", f"{ln['lod_sim']:.3f}", "mg",
                     f"{_pct(ln['lod_sim'], ln['lod_th']):+.2f} %", "|error| ≤ 5 %",
                     abs(_pct(ln["lod_sim"], ln["lod_th"])) <= 5))

    tick(4, "ADXL345 noise against the datasheet …")
    nz = adxl_noise_vs_odr()
    worst = nz.iloc[np.argmax(np.abs(nz.x_err))]
    r3200 = nz[nz.odr == 3200].iloc[0]
    rows.append(_row("D1", "Datasheet", "ADXL345 noise at 3200 Hz (x)", "Sensor at rest, 20 000 samples, quantised",
                     "0.75 LSB at 100 Hz × √(ODR/100)", f"{r3200.x_ds:.2f}", f"{r3200.x_sim:.2f}", "LSB rms",
                     f"{r3200.x_err:+.1f} %", "|error| ≤ 10 %", abs(r3200.x_err) <= 10))
    rows.append(_row("D2", "Datasheet", "ADXL345 noise, 100–3200 Hz (x and z)", "Six output data rates, quantised",
                     "Datasheet x 0.75 / z 1.1 LSB at 100 Hz, √2 per doubling", "—",
                     f"worst {worst.x_err:+.1f} % at {int(worst.odr)} Hz", "",
                     f"x ≤ {np.max(np.abs(nz.x_err)):.1f} %, z ≤ {np.max(np.abs(nz.z_err)):.1f} %", "|error| ≤ 10 % at every rate",
                     bool((np.abs(nz.x_err) <= 10).all() and (np.abs(nz.z_err) <= 10).all())))

    tick(5, "Self-test decisions …")
    stc = selftest_cases()
    rows.append(_row("D3", "Datasheet", "Self-test decision (A2)", "Gain loss 0, 5, 15, 30 %; 3.3 V; ±16 g",
                     "Datasheet limits ×1.77 / ×1.47 at 3.3 V and ±10 % of baseline",
                     " / ".join("pass" if e else "fail" for e in stc.expected),
                     " / ".join("pass" if e else "fail" for e in stc.passed), "",
                     f"{int((stc.passed == stc.expected).sum())} of {len(stc)} correct", "all four decisions correct",
                     bool((stc.passed == stc.expected).all())))

    tick(6, "ISO 10816-1 end to end …")
    iso = iso_end_to_end()
    vn = velocity_noise_floor()
    rows.append(_row("S1", "Standard", "ISO 10816-1 Class I zone", f"1× tone 0.5 / 1.2 / 3.0 / 6.0 mm/s at 1638 rpm, full chain",
                     "Zone of the injected velocity", " / ".join(z[0] for z in iso.zone_true),
                     " / ".join(z[0] for z in iso.zone_sim), "", f"{int((iso.zone_true == iso.zone_sim).sum())} of 4 correct",
                     "all four zones correct", bool((iso.zone_true == iso.zone_sim).all())))
    rows.append(_row("S2", "Standard", "Velocity r.m.s. 10–1000 Hz", "Same four runs",
                     f"√(v² + v_noise²), v_noise = {vn:.3f} mm/s", " / ".join(f"{v:.2f}" for v in iso.v_pred),
                     " / ".join(f"{v:.2f}" for v in iso.v_sim), "mm/s", f"max {np.max(np.abs(iso.err)):.2f} %",
                     "|error| ≤ 3 %", bool((np.abs(iso.err) <= 3).all())))

    tick(7, "Requirements R1–R8 …")
    r2 = r2_boundary_tone()
    r3 = r3_worst_case()
    r4 = r4_tilt()
    rows.append(_row("R1", "Requirement", "Flat to 500 Hz and f−3dB ≥ 1.5 kHz", "Time-domain run (T1–T3)",
                     "±1 % at 500 Hz; ≥ 1500 Hz", "≤ 1 % · ≥ 1500", f"{(ode['g500'] - 1) * 100:+.2f} % · {ode['f3_sim']:.0f}",
                     "% · Hz", "—", "both met", abs(ode["g500"] - 1) <= 0.01 and ode["f3_sim"] >= 1500))
    rows.append(_row("R2", "Requirement", "Resolve 0.71 mm/s at 24.7 Hz", "1× tone 0.71 mm/s at 1482 rpm, full chain",
                     "3σ line limit ≤ 11 mg; tone 11.2 mg", f"≤ {ISO_AB_MG_24_7:.1f}",
                     f"{ln['lod_sim']:.2f} (tone read {r2['a1_mg']:.2f})", "mg", f"tone {_pct(r2['a1_mg'], r2['a1_th']):+.2f} %",
                     "3σ ≤ 11 mg", ln["lod_sim"] <= ISO_AB_MG_24_7))
    rows.append(_row("R3", "Requirement", "Range ±8 g covers the worst case", "8 mm/s at 3000 rpm, looseness 1.0, rattling mount",
                     "Peak < 0.98 × 8 g, no clipping", "< 7.84", f"{r3['peak_g']:.2f}", "g peak",
                     f"clipped {r3['clip_pct']:.2f} %", "no clipping", r3["clip_pct"] == 0 and r3["peak_g"] < 7.84))
    rows.append(_row("R4", "Requirement", "DC response: tilt from gravity", "Mount tilted 2°, 5°, 10°, fan running, 1 s",
                     "Set tilt", " / ".join(f"{t:g}" for t in r4.tilt), " / ".join(f"{t:.2f}" for t in r4.est), "°",
                     f"max {np.max(np.abs(r4.err)):.3f}°", "|error| ≤ 0.2°", bool((np.abs(r4.err) <= 0.2).all())))

    tick(8, "Drift correction over 10–70 °C …")
    import figs
    dc = figs.compute_drift_correction(p, 10.0, 70.0, tco=0.4)
    tb = dc["table"].set_index("Method")
    poly = tb.loc["Polynomial (V, T), degree 3"]
    clas = tb.loc["Classical line at 25 °C (ignores T)"]
    span_mg = (p.a_max - p.a_min) * 1e3
    poly_max_mg = poly["Max error (% of span)"] / 100 * span_mg
    rows.append(_row("R5", "Requirement", "Temperature 10–70 °C (assumed range)",
                     "Model drift law 0.4 mg/K + quadratic; temperature polynomial", "Residual < 34.9 mg (= 2° tilt threshold)",
                     "< 34.9", f"{poly_max_mg:.1f}", "mg max",
                     f"RMSE {poly['RMSE (mg)']:.1f} mg; line at 25 °C: {clas['Max error (% of span)'] / 100 * span_mg:.1f} mg max",
                     "max residual < 34.9 mg", poly_max_mg < 34.9,
                     basis="Simulated · range assumed"))
    rows.append(_row("R6", "Requirement", "Nonlinearity", "Cubic spring, ±4 g, least-squares line", "≤ 1.2 % FS", "≤ 1.2",
                     f"{fom['nl']:.2f}", "% FS", "—", "≤ 1.2 % FS", fom["nl"] <= 1.2))

    tick(9, "Training the node at fault severity 0.3 (subtle) …")
    m03 = models_fn(256, 0.3, 120)
    tick(10, "Training the node at fault severity 1.0 …")
    m10 = models_fn(256, 1.0, 120)
    s03, s10 = classifier_scores(m03), classifier_scores(m10)
    demo = conventional_vs_node(m10)
    gs = pd.concat([gate_study(m10, 1.0), gate_study(m03, 0.3)], ignore_index=True)
    fa = gs.groupby("Node")["False machine alarm (windows)"].sum()
    n_sens = int(gs[gs.Node == list(GATES)[1]]["Sensor/mount-fault windows"].sum())
    n_seq = int(gs[gs.Node == list(GATES)[1]]["Sequences"].sum())
    conv_fa, m3_fa, m4_fa = (int(fa[g]) for g in GATES)
    rows.append(_row("R7", "Requirement", "Sensor-health accuracy on subtle faults",
                     f"256-sample windows, severity 0.3, {s03['n_test']} hold-out windows", "≥ 90 %", "≥ 90",
                     f"{s03['acc']:.1f} (decision {s03['group']:.1f})", "%", "—", "accuracy ≥ 90 %", s03["acc"] >= 90))
    cond = f"{n_seq} plant sequences (severity 1.0 and 0.3), {n_sens} sensor/mount-fault windows"
    rows.append(_row("R7", "Requirement", "No false machine alarm — M3 gate (2 of 4)", cond, "0 windows", "0", f"{m3_fa}",
                     "windows", f"conventional node: {conv_fa}", "0 windows", m3_fa == 0))
    rows.append(_row("R7", "Requirement", "No false machine alarm — M4 gate (1 of 4)", cond, "0 windows", "0", f"{m4_fa}",
                     "windows", f"conventional node: {conv_fa}", "0 windows", m4_fa == 0))
    rows.append(_row("R8", "Requirement", "Proof-mass travel at full scale", "±4 g, design point", "x/d0 ≤ 0.3", "≤ 0.3",
                     f"{fom['xgap']:.3f}", "", "—", "≤ 0.3", fom["xgap"] <= 0.3))

    tick(11, "Bench recording …")
    bench = bench_analysis()
    if bench:
        rows.append(_row("M1", "Measured", "Data path: no lost samples",
                         f"{bench['n']} samples in {bench['duration']:.2f} s, fan at {bench['pwm']} % PWM",
                         "0 FIFO overflows, 0 bad frames", "0 / 0", f"{bench['fifo_full']} / {bench['bad_frames']}", "",
                         f"rate {bench['fs']:.1f} Hz ({_pct(bench['fs'], 3200):+.1f} % vs 3200)", "0 lost samples",
                         bench["fifo_full"] == 0 and bench["bad_frames"] == 0, basis="Measured"))
        rows.append(_row("M2", "Measured", "3σ line limit on the real sensor (upper bound)",
                         "Fan running, sensor on the breadboard, 50–1500 Hz median",
                         f"R2 ≤ 11 mg (model {bench['model_lod']['x']:.2f} mg)", f"≤ {ISO_AB_MG_24_7:.1f}",
                         " / ".join(f"{bench['lod'][a]:.2f}" for a in "xyz"), "mg (x / y / z)",
                         f"x {bench['lod']['x'] / bench['model_lod']['x']:.1f}× model", "all axes ≤ 11 mg",
                         max(bench["lod"].values()) <= ISO_AB_MG_24_7, basis="Measured"))
    tick(12, "Done")
    df = pd.DataFrame(rows)
    return dict(table=df, ode=ode, cal=cal, br=br, ln=ln, nz=nz, stc=stc, iso=iso, iso_sweep=iso_sweep(), vn=vn, r2=r2, r3=r3,
                r4=r4, dc=dc, s03=s03, s10=s10, demo=demo, gates=gs, bench=bench, fom=fom)


# =============================================================================================== data sheet
def datasheet(res: dict) -> pd.DataFrame:
    """Key specifications of the node, each tagged Measured / Simulated / Assumed / Datasheet."""
    fom, ode, br, ln, iso, b = res["fom"], res["ode"], res["br"], res["ln"], res["iso"], res["bench"]
    s03, s10, demo = res["s03"], res["s10"], res["demo"]
    dc = res["dc"]["table"].set_index("Method")
    R = []
    add = lambda sec, par, val, cond, basis, test="": R.append((sec, par, val, cond, basis, test))
    add("Sensing", "Sensing element", "ADXL345 3-axis capacitive MEMS on ESP32 (SPI 5 MHz, FIFO)", "", "Datasheet")
    add("Sensing", "Measurement range", "±8 g, full resolution", "±2 g / ±16 g only for tests", "Datasheet")
    add("Sensing", "Scale factor", "3.9 mg/LSB", "every range, full resolution", "Datasheet")
    if b:
        add("Sensing", "Output data rate", f"{b['fs']:.1f} Hz", "set 3200 Hz; rate counted by the ESP32", "Measured", "M1")
    add("Sensing", "Usable bandwidth", f"f−3dB {ode['f3_sim']:.0f} Hz; {(ode['g500'] - 1) * 100:+.2f} % at 500 Hz",
        "sensing-element model, time-domain check", "Simulated", "T2, R1")
    add("Sensing", "Sensitivity (element model)", f"{fom['S']:.1f} mV/g (±4 g LS); {res['cal']['S_sim']:.1f} mV/g small-signal",
        "behavioural model of the element", "Simulated", "T4")
    add("Sensing", "Nonlinearity", f"{fom['nl']:.2f} % FS", "±4 g, cubic spring", "Simulated", "R6")
    add("Sensing", "Proof-mass travel", f"x/d0 = {fom['xgap']:.3f}", "at ±4 g", "Simulated", "R8")
    add("Noise", "Broadband noise", f"{sg.adxl_noise_g(3200)[0] * 1e3:.1f} mg rms (x, y); {sg.adxl_noise_g(3200)[2] * 1e3:.1f} mg (z)",
        "3200 Hz; datasheet 0.75 / 1.1 LSB at 100 Hz × √(ODR/100)", "Datasheet", "D1, D2")
    add("Noise", "Brownian floor of the element", f"{br['a_n_sim']:.3f} µg/√Hz", "298 K; electronics dominate", "Simulated", "T6")
    add("Noise", "1× line detection limit (3σ)", f"{ln['lod_sim']:.2f} mg", "N = 4096, Hann, 4 averages", "Simulated", "T7")
    if b:
        add("Noise", "1× line detection limit (3σ), real sensor",
            " / ".join(f"{b['lod'][a]:.2f}" for a in "xyz") + " mg (x / y / z)",
            "upper bound: fan running, sensor not mounted", "Measured", "M2")
    add("Machine", "Velocity measurement", "r.m.s. 10–1000 Hz vs ISO 10816-1 Class I", f"noise adds {res['vn']:.2f} mm/s (RSS)",
        "Simulated", "S1, S2")
    add("Machine", "Velocity accuracy", f"≤ {np.max(np.abs(iso.err)):.1f} % against √(v² + v_noise²)", "0.5–6 mm/s", "Simulated", "S2")
    if b:
        add("Machine", "Rig fan speed", f"{b['rpm']:.0f} rpm ({b['rpm_min']}–{b['rpm_max']}) at 100 % PWM",
            "tachometer, Cooler Master 120 mm, 12 V", "Measured", "M1")
    add("Machine", "Plant motor speed", "1000–3000 rpm (17–50 Hz)", "from M3", "Assumed")
    add("Health", "Conditions recognised", "11: healthy, 2 machine faults, 8 sensor/mount faults", "256-sample windows (80 ms)",
        "Simulated")
    add("Health", "Accuracy, 11 conditions", f"{s10['acc']:.1f} % (severity 1.0); {s03['acc']:.1f} % (0.3)",
        "hold-out windows", "Simulated", "R7")
    add("Health", "Decision accuracy (healthy / machine / sensor)", f"{s10['group']:.1f} % (1.0); {s03['group']:.1f} % (0.3)",
        "hold-out windows", "Simulated", "R7")
    gs = res["gates"]
    fa = gs.groupby("Node")["False machine alarm (windows)"].sum()
    n_sens = int(gs[gs.Node == list(GATES)[2]]["Sensor/mount-fault windows"].sum())
    extra = gs.set_index(["Node", "Severity"])["Check sensor outside sensor faults (%)"]
    add("Health", "False machine alarms from a faulty sensor", f"{int(fa[list(GATES)[2]])} of {n_sens} windows",
        f"M3 gate {int(fa[list(GATES)[1]])}; conventional node {int(fa[list(GATES)[0]])}", "Simulated", "R7")
    more = {sv: extra[(list(GATES)[2], sv)] - extra[(list(GATES)[1], sv)] for sv in (1.0, 0.3)}
    add("Health", "Decision gate", "check sensor: 1 of the last 4 windows (revised in M4); machine alarm: 7 of 12 (≈ 1 s)",
        f"cost vs M3 gate: +{more[1.0]:.1f} / +{more[0.3]:.1f} points of check-sensor time (severity 1.0 / 0.3)",
        "Simulated", "R7")
    add("Health", "Self-test (A2)", "±16 g; pass inside 3.3 V datasheet limits and ±10 % of baseline", "machine stopped",
        "Datasheet", "D3")
    add("Health", "Mount check (A3) thresholds", "tilt > 2°; 0.6–1.5 kHz energy vs baseline", "initial values, to be tuned",
        "Assumed")
    add("Health", "Tilt resolution", f"{np.max(np.abs(res['r4'].err)):.3f}° max error", "1 s average", "Simulated", "R4")
    add("Health", "Mount resonances", "stud 20 kHz · epoxy 12 kHz · magnet 6 kHz · tape 2.5 kHz · loose 0.7 kHz",
        "illustrative values", "Assumed")
    add("Environment", "Operating temperature", "10–70 °C", "plant floor + motor housing", "Assumed")
    add("Environment", "Offset after temperature correction",
        f"{dc.loc['Polynomial (V, T), degree 3', 'RMSE (mg)']:.1f} mg rms "
        f"(uncorrected {dc.loc['Classical line at 25 °C (ignores T)', 'RMSE (mg)']:.1f} mg)", "model drift law 0.4 mg/K",
        "Simulated", "R5")
    add("Environment", "Supply", "3.3 V (ESP32 board)", "", "Datasheet")
    return pd.DataFrame(R, columns=["Section", "Parameter", "Value", "Condition", "Basis", "Test"])


def test_plan() -> pd.DataFrame:
    """Procedure: what each test does, its input conditions and its pass criterion (fixed before running)."""
    P = [
        ("T1–T3", "Dynamics of the sensing element", "Integrate the equation of motion in time (RK4, 60 steps per period) for a "
         "0.1 g sine at 77 frequencies, fit amplitude and phase over the last two periods", "Closed-form 2nd-order |H(f)|, "
         "f0 and f−3dB", "≤ 0.5 %"),
        ("T4", "Static calibration", "Virtual calibration at ±0.25 g (11 levels × 20 noisy readings), least-squares slope",
         "Closed-form sensitivity", "≤ 0.5 %"),
        ("T5–T6", "Thermal (Brownian) noise", "Langevin simulation of the proof mass (64 runs × 0.8 s); displacement variance "
         "and low-frequency spectrum", "Equipartition kT/k; closed-form Brownian floor", "≤ 2 % / ≤ 3 %"),
        ("T7", "Spectral detection limit", "Sensor at rest through the full chain; r.m.s. of 24 runs × 1857 FFT lines (50–1500 Hz)",
         "Heinzel et al. line noise; 1.34 mg", "≤ 5 %"),
        ("D1–D2", "ADXL345 noise", "Sensor at rest at 100–3200 Hz, 20 000 quantised samples each", "Datasheet noise, √2 per "
         "doubling", "≤ 10 %"),
        ("D3", "Self-test decision", "Gain loss 0, 5, 15, 30 %, 3.3 V", "Datasheet limits and ±10 % baseline rule", "4 of 4"),
        ("S1–S2", "ISO 10816-1 velocity", "1× tone of 0.5, 1.2, 3.0, 6.0 mm/s at the measured fan speed through the full chain",
         "Zone of the input; √(v² + v_noise²)", "4 of 4; ≤ 3 %"),
        ("R1–R8", "Milestone 3 requirements", "Results above plus worst-case range, tilt, drift and classifier runs",
         "Targets of M3 Table 1", "each target"),
        ("M1–M2", "Bench recording (real hardware)", "ADXL345 + ESP32, 12 V fan at 100 % PWM, 10 s at 3200 Hz, "
         "sensor on the breadboard", "No lost samples; R2", "0; ≤ 11 mg"),
    ]
    return pd.DataFrame(P, columns=["Tests", "What is tested", "Procedure and input conditions", "Compared with", "Pass criterion"])


# =============================================================================================== discussion
def summary(res: dict) -> dict:
    df = res["table"]
    gs = res["gates"]
    fa = gs.groupby("Node")["False machine alarm (windows)"].sum()
    n_sens = int(gs[gs.Node == list(GATES)[2]]["Sensor/mount-fault windows"].sum())
    req = df[df.Group == "Requirement"]
    final = req[~req.Test.str.contains("M3 gate")]
    return dict(n_tests=len(df), n_pass=int(df.Passed.sum()), failed=df[~df.Passed],
                req_ids=sorted(set(final.ID)), req_met=sorted(set(final[final.Passed].ID)),
                fa_conv=int(fa[list(GATES)[0]]), fa_m3=int(fa[list(GATES)[1]]), fa_m4=int(fa[list(GATES)[2]]), n_sens=n_sens,
                n_seq=int(gs[gs.Node == list(GATES)[1]]["Sequences"].sum()))


def limitations(res: dict) -> list:
    """Discrepancies found by the tests and limits of what they show (title, text)."""
    vn = res["vn"]
    shift = (np.hypot(0.71, vn) / 0.71 - 1) * 100
    v_lo = float(np.sqrt(0.71 ** 2 - vn ** 2))
    gs = res["gates"].set_index(["Node", "Severity"])
    col = "Check sensor outside sensor faults (%)"
    more03 = gs.loc[(list(GATES)[2], 0.3), col] - gs.loc[(list(GATES)[1], 0.3), col]
    more10 = gs.loc[(list(GATES)[2], 1.0), col] - gs.loc[(list(GATES)[1], 1.0), col]
    s = summary(res)
    nz = res["nz"]
    out = [
        ("R7 failed with the Milestone 3 gate — design changed",
         f"With sensor doubt on 2 of the last 4 windows, the first one or two windows after a mount comes loose still show the "
         f"machine alarm held from before: {s['fa_m3']} of {s['n_sens']} sensor-fault windows over {s['n_seq']} plant "
         f"sequences (80 ms per window). Reporting “check sensor” on 1 of 4 windows removes all of them ({s['fa_m4']}). The price is more "
         f"“check sensor” time: +{more10:.1f} percentage points at severity 1.0 and +{more03:.1f} at severity 0.3, mostly "
         "isolated misclassified windows of subtle faults. A false “check sensor” costs a technician's visit; a false machine "
         "alarm can stop a line, so the M4 node uses 1 of 4."),
        ("The noise floor biases the ISO velocity upwards",
         f"The ADXL345 noise adds {vn:.2f} mm/s (r.m.s. sum) to the 10–1000 Hz velocity. At the zone A/B boundary the node "
         f"reads {shift:+.1f} % high, so a machine at {v_lo:.2f}–0.71 mm/s is placed in zone B. The simulation matches this "
         "prediction within 2 % (S2). Subtracting the known noise power, √(v² − v_noise²), or averaging longer would remove "
         "the bias; it does not affect zones C and D."),
        ("Bench data come from an unmounted sensor",
         (f"The recording was taken with the ADXL345 on the breadboard, not on the fan. It verifies the real data path "
          f"(sample rate, no lost samples) and gives an upper bound of the noise floor, but not the mount checks or the speed "
          f"measurement: the fan's 1× line ({res['bench']['f_tach']:.2f} Hz by the tachometer) does not stand out — the bin "
          f"nearest to it is only {res['bench']['peak_ratio']:.1f}× the local spectrum and below the 3σ line limit. The measured "
          f"line limit is {res['bench']['lod']['x'] / res['bench']['model_lod']['x']:.1f}× (x) to "
          f"{res['bench']['lod']['z'] / res['bench']['model_lod']['z']:.1f}× (z) the sensor-only model because fan vibration "
          f"reaches the loose breadboard; it still meets R2 by a factor of {va_ratio(res):.1f}. The mean gravity reading was "
          f"{res['bench']['g_norm']:.3f} g instead of 1 g: the offset calibration at commissioning has not been done yet.")
         if res.get("bench") else "No bench recording was available."),
        ("Real sample rate differs from the nominal rate",
         (f"The ESP32 counted {res['bench']['fs']:.1f} samples per second, {(res['bench']['fs'] / 3200 - 1) * 100:+.1f} % from "
          "the nominal 3200 Hz. Every frequency must be computed with the measured rate (the logger stores it); with the nominal "
          f"rate every line would be read {(3200 / res['bench']['fs'] - 1) * 100:.1f} % too high, e.g. the fan's 1× at "
          f"{res['bench']['f_tach'] * 3200 / res['bench']['fs']:.1f} Hz instead of {res['bench']['f_tach']:.1f} Hz.")
         if res.get("bench") else ""),
        ("The sensing-element model is a behavioural stand-in",
         "T1–T7 show that the simulation solves its own physics correctly and matches the ADXL345 datasheet noise, but the "
         "internal structure of the ADXL345 is not modelled: its bandwidth is set by a digital filter at ODR/2, not by a "
         f"mechanical resonance. At 100 Hz quantisation adds {nz.x_err.iloc[0]:.1f} % to the noise (D2); at 3200 Hz it is negligible."),
        ("Classifier results are simulated",
         "The 11-condition classifier and the gate were trained and tested on simulated windows. On the real node the healthy "
         "reference is a commissioning baseline and the faults are not idealised, so the measured accuracy is expected to be "
         "lower than in R7."),
        ("Assumed values remain",
         "The plant temperature range (10–70 °C), the plant motor speeds (1000–3000 rpm), the mount resonances of tape and a loose "
         "sensor, the 2° tilt and mount-band thresholds and the drift law (0.4 mg/K) are assumptions. R5 is met only on the "
         f"assumed range. The rig fan reaches {res['bench']['rpm']:.0f} rpm at 100 % PWM, so speeds above about 27 Hz cannot be "
         "reproduced on this rig." if res.get("bench") else "Assumed values: temperature range, motor speeds, mount values."),
    ]
    return [(t, x) for t, x in out if x]


def va_ratio(res: dict) -> float:
    return ISO_AB_MG_24_7 / max(res["bench"]["lod"].values())

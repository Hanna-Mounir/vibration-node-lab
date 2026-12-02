"""
Physics model of the capacitive MEMS accelerometer (mass-spring-damper) used by the
Self-Validating Vibration Node Lab.

Model (same principle as the course's reference Sensor Lab Studio):
  * mechanical:   m*a = k*x*(1 + beta*(x/d0)^2)        (cubic spring stiffening)
  * readout:      V   = G * V_b * x / d0                (differential capacitive bridge)
  * dynamics:     second-order low-pass, f0 = sqrt(k/m)/(2*pi), damping ratio zeta
  * noise:        electronic  e_n*G [V/sqrt(Hz)]  and Brownian sqrt(4 kB T w0 /(m Q)) [m/s^2/sqrt(Hz)]
  * temperature:  k(T) = k*(1 + TCk*(T-25)),  0-g offset drift TCo [mg/K] (ADXL345: 0.4 mg/K x/y)

All functions are plain numpy so they can be unit-tested without Streamlit.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, asdict, replace

G0 = 9.80665          # m/s^2 per g
KB = 1.380649e-23     # J/K


@dataclass
class SensorParams:
    m_mg: float = 1.0            # proof mass [mg]
    k: float = 100.0             # spring stiffness [N/m]
    zeta: float = 0.7            # damping ratio [-]
    d0_um: float = 2.0           # electrode gap [um]
    vb: float = 2.5              # bias voltage [V]
    gain: float = 2.5            # readout gain [-]
    en_uv: float = 12.0          # amplifier input noise [uV/sqrt(Hz)]
    bw_hz: float = 1610.0        # measurement (noise) bandwidth [Hz]
    beta: float = 2.0            # cubic spring nonlinearity [-]
    tck_ppm: float = -60.0       # temperature coefficient of stiffness [ppm/K]
    tco_mg: float = 0.4          # 0-g offset drift [mg/K]
    a_min: float = -4.0          # measurand range [g]
    a_max: float = 4.0
    temp_c: float = 25.0         # temperature [deg C]

    def as_dict(self):
        return asdict(self)


# Parameters a user can sweep: key -> (label, unit, min, max, log-scale)
SWEEPABLE = {
    "m_mg":   ("Proof mass m", "mg", 0.05, 20.0, True),
    "k":      ("Spring stiffness k", "N/m", 5.0, 5000.0, True),
    "zeta":   ("Damping ratio ζ", "-", 0.05, 5.0, True),
    "d0_um":  ("Electrode gap d0", "µm", 0.5, 10.0, True),
    "vb":     ("Bias voltage V_b", "V", 0.5, 10.0, False),
    "gain":   ("Readout gain G", "-", 0.5, 50.0, True),
    "en_uv":  ("Amplifier noise e_n", "µV/√Hz", 1.0, 200.0, True),
    "bw_hz":  ("Measurement bandwidth", "Hz", 1.0, 5000.0, True),
    "beta":   ("Spring nonlinearity β", "-", 0.0, 20.0, False),
    "temp_c": ("Temperature", "°C", -40.0, 125.0, False),
}

# Quantities a user can plot: key -> (label, unit, log-friendly)
QUANTITIES = {
    "S":        ("Sensitivity (least-squares)", "mV/g", True),
    "f3db":     ("Bandwidth f-3dB", "Hz", True),
    "noise_mv": ("Noise, 1 SD", "mV", True),
    "noise_mg": ("Noise, 1 SD (input-referred)", "mg", True),
    "lod_mg":   ("Detection limit 3σ/S", "mg", True),
    "nl":       ("Nonlinearity", "% FS", False),
    "fs_mv":    ("Full-scale output", "mV", True),
    "xgap":     ("Max displacement / gap", "-", False),
    "f0":       ("Natural frequency f0", "Hz", True),
    "peak":     ("Resonance peak |S|max/S0", "-", False),
}


def k_at_temp(p: SensorParams) -> float:
    return p.k * (1.0 + p.tck_ppm * 1e-6 * (p.temp_c - 25.0))


def natural_frequency(p: SensorParams) -> float:
    return np.sqrt(k_at_temp(p) / (p.m_mg * 1e-6)) / (2 * np.pi)


def static_displacement_ratio(p: SensorParams, a_g: np.ndarray) -> np.ndarray:
    """Solve u + beta*u^3 = u0 (u = x/d0) by Newton iteration."""
    u0 = (p.m_mg * 1e-6) * np.asarray(a_g, float) * G0 / k_at_temp(p) / (p.d0_um * 1e-6)
    u = u0.copy()
    for _ in range(60):
        u -= (u + p.beta * u ** 3 - u0) / (1 + 3 * p.beta * u ** 2)
    return u


def static_output_mv(p: SensorParams, a_g: np.ndarray) -> np.ndarray:
    """Noise-free output voltage [mV] for static acceleration a_g [g]."""
    return p.gain * p.vb * static_displacement_ratio(p, a_g) * 1e3


def linear_sensitivity_mv(p: SensorParams) -> float:
    return p.gain * p.vb * (p.m_mg * 1e-6) * G0 / (k_at_temp(p) * p.d0_um * 1e-6) * 1e3


def freq_response(p: SensorParams, f: np.ndarray) -> np.ndarray:
    """|H(f)| of the second-order mechanical low-pass (1 at DC)."""
    r = np.asarray(f, float) / natural_frequency(p)
    return 1.0 / np.sqrt((1 - r ** 2) ** 2 + (2 * p.zeta * r) ** 2)


def f3db(p: SensorParams) -> float:
    """Exact -3 dB frequency of a 2nd-order low-pass."""
    z2 = 1 - 2 * p.zeta ** 2
    return natural_frequency(p) * np.sqrt(z2 + np.sqrt(z2 ** 2 + 1))


def brownian_floor_ug(p: SensorParams) -> float:
    w0 = 2 * np.pi * natural_frequency(p)
    q = 1 / (2 * p.zeta)
    t = p.temp_c + 273.15
    return np.sqrt(4 * KB * t * w0 / (p.m_mg * 1e-6 * q)) / G0 * 1e6


def electronic_floor_ug(p: SensorParams) -> float:
    return p.en_uv * 1e-6 * p.gain / (linear_sensitivity_mv(p) * 1e-3) * 1e6


def figures_of_merit(p: SensorParams, n_cal: int = 41) -> dict:
    """Datasheet-style figures of merit of the design."""
    a = np.linspace(p.a_min, p.a_max, n_cal)
    v = static_output_mv(p, a)
    s, c = np.polyfit(a, v, 1)
    span = p.a_max - p.a_min
    nl = np.max(np.abs(v - (s * a + c))) / (abs(s) * span) * 100
    s_lin = linear_sensitivity_mv(p)
    e_v = p.en_uv * 1e-6 * p.gain                               # V/sqrt(Hz)
    b_v = brownian_floor_ug(p) * 1e-6 * s_lin * 1e-3            # V/sqrt(Hz)
    noise_mv = np.sqrt(e_v ** 2 + b_v ** 2) * np.sqrt(p.bw_hz) * 1e3
    f0 = natural_frequency(p)
    amax = max(abs(p.a_min), abs(p.a_max))
    xgap = (p.m_mg * 1e-6) * amax * G0 / k_at_temp(p) / (p.d0_um * 1e-6)
    peak = 1.0 if p.zeta >= 1 / np.sqrt(2) else 1 / (2 * p.zeta * np.sqrt(1 - p.zeta ** 2))
    return dict(
        S=s, offset_mv=c, S_lin=s_lin, fs_mv=abs(s) * span, nl=nl,
        noise_mv=noise_mv, noise_mg=noise_mv / abs(s) * 1e3, lod_mg=3 * noise_mv / abs(s) * 1e3,
        f0=f0, f3db=f3db(p), q=1 / (2 * p.zeta), xgap=xgap, peak=peak,
        brown_ug=brownian_floor_ug(p), elec_ug=electronic_floor_ug(p),
        mech_nm_per_g=(p.m_mg * 1e-6) * G0 / k_at_temp(p) * 1e9,
    )


def virtual_calibration(p: SensorParams, levels: int = 11, repeats: int = 20, seed: int = 1) -> dict:
    """Simulated calibration: known accelerations, repeated noisy readings, LS fit."""
    rng = np.random.default_rng(seed)
    fom = figures_of_merit(p)
    a = np.linspace(p.a_min, p.a_max, levels)
    v_true = static_output_mv(p, a)
    readings = v_true[:, None] + rng.normal(0, fom["noise_mv"], (levels, repeats))
    mean = readings.mean(1); sd = readings.std(1, ddof=1)
    A = np.repeat(a, repeats); Y = readings.ravel()
    s, c = np.polyfit(A, Y, 1)
    resid_levels = mean - (s * a + c)
    yhat = s * A + c
    r2 = 1 - np.sum((Y - yhat) ** 2) / np.sum((Y - Y.mean()) ** 2)
    pooled = np.sqrt(np.mean(sd ** 2))
    return dict(a=a, readings=readings, mean=mean, sd=sd, S=s, c=c, r2=r2,
                resid=resid_levels, pooled_sd=pooled,
                nl=np.max(np.abs(resid_levels)) / (abs(s) * (p.a_max - p.a_min)) * 100,
                lod_mg=3 * sd[np.argmin(np.abs(a))] / abs(s) * 1e3)


def quantity(p: SensorParams, key: str) -> float:
    return figures_of_merit(p)[key]


def sweep_1d(p: SensorParams, param: str, values: np.ndarray, qkey: str) -> np.ndarray:
    return np.array([quantity(replace(p, **{param: float(v)}), qkey) for v in values])


def sweep_2d(p: SensorParams, px: str, xs: np.ndarray, py: str, ys: np.ndarray, qkey: str) -> np.ndarray:
    z = np.empty((len(ys), len(xs)))
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            z[i, j] = quantity(replace(p, **{px: float(xv), py: float(yv)}), qkey)
    return z


def elasticities(p: SensorParams, qkey: str, rel: float = 0.10) -> dict:
    """d ln(Q) / d ln(param) by central differences (+/- rel)."""
    out = {}
    q0 = quantity(p, qkey)
    for key in ["m_mg", "k", "zeta", "d0_um", "vb", "gain", "en_uv", "bw_hz", "beta"]:
        v = getattr(p, key)
        if v == 0:
            out[key] = 0.0
            continue
        qp = quantity(replace(p, **{key: v * (1 + rel)}), qkey)
        qm = quantity(replace(p, **{key: v * (1 - rel)}), qkey)
        out[key] = (np.log(abs(qp)) - np.log(abs(qm))) / (np.log(1 + rel) - np.log(1 - rel)) if q0 else 0.0
    return out


def temperature_curves(p: SensorParams, temps: np.ndarray) -> dict:
    s25 = figures_of_merit(replace(p, temp_c=25.0))["S"]
    ds = np.array([(figures_of_merit(replace(p, temp_c=float(t)))["S"] / s25 - 1) * 100 for t in temps])
    off_mg = p.tco_mg * (np.asarray(temps) - 25.0)
    return dict(T=np.asarray(temps), dS_pct=ds, offset_mg=off_mg)


# ---------------------------------------------------------------- requirements (from the M3 report)
REQUIREMENTS = [
    ("R1", "Bandwidth f-3dB ≥ 1.5 kHz (mount-health band)", lambda f: f["f3db"] >= 1500),
    ("R1b", "Flat within ±1 % up to 500 Hz (1× … 10× harmonics)", None),
    ("R6", "Nonlinearity ≤ 1.2 % FS", lambda f: f["nl"] <= 1.2),
    ("R8", "Max displacement / gap ≤ 0.3 (pull-in margin)", lambda f: f["xgap"] <= 0.3),
    ("Q", "No resonance peaking (|S|max/S0 ≤ 1.05)", lambda f: f["peak"] <= 1.05),
]


def flat_to(p: SensorParams, f_hz: float = 500.0, tol: float = 0.01) -> bool:
    return abs(freq_response(p, np.array([f_hz]))[0] - 1) <= tol

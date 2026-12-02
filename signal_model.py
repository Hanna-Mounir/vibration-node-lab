"""
Machine vibration, sensor mount and ADXL345 acquisition model for the
Self-Validating Vibration Node Lab.

Signal chain simulated (per axis):
  machine vibration (1x unbalance, looseness harmonics + impacts, blade-pass, background)
  -> mount transmissibility (base-excitation 2nd-order, resonance f_m, damping zeta_m)
  -> optional rattle impacts of a loose mount
  + gravity vector (mount orientation / tilt)
  -> sensor gain and 0-g offset (temperature drift)
  -> ADXL345 noise (datasheet: 0.75 LSB rms x/y, 1.1 LSB z at 100 Hz, +sqrt(2) per ODR doubling)
  -> range clipping and quantisation (full resolution 3.9 mg/LSB)

Units: acceleration in g unless stated otherwise.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

LSB_G = 3.9e-3                        # ADXL345 full-resolution scale factor [g/LSB]
NOISE_LSB_100HZ = (0.75, 0.75, 1.1)   # ADXL345 datasheet noise at 100 Hz ODR [LSB rms] (x, y, z)
G0 = 9.80665

ISO_CLASS_I = [(0.71, "A — good"), (1.8, "B — satisfactory"), (4.5, "C — unsatisfactory"), (np.inf, "D — unacceptable")]

MOUNT_PRESETS = {
    # name: (mounted resonance [Hz], damping ratio, preload [g] for rattle, comment)
    "Screwed / stud (rigid)": (20000.0, 0.05, np.inf, "reference mount"),
    "Epoxy / hot glue": (12000.0, 0.06, np.inf, "assumed value"),
    "Magnet": (6000.0, 0.06, np.inf, "order of magnitude from PCB WPL_68"),
    "Double-sided tape": (2500.0, 0.12, np.inf, "assumed value — measure in M4"),
    "Loose (rattling)": (700.0, 0.03, 0.01, "assumed value — measure in M4"),
}


def adxl_noise_g(odr: float) -> np.ndarray:
    """Per-axis rms noise [g] of the ADXL345 at a given output data rate."""
    factor = np.sqrt(max(odr, 100.0) / 100.0)
    return np.array(NOISE_LSB_100HZ) * factor * LSB_G


def iso_zone(v_mm_s: float) -> str:
    for lim, name in ISO_CLASS_I:
        if v_mm_s <= lim:
            return name
    return ISO_CLASS_I[-1][1]


def velocity_to_accel_mg(v_mm_s: float, f_hz: float) -> float:
    """RMS acceleration [mg] of a tone with RMS velocity v [mm/s] at f [Hz]."""
    return 2 * np.pi * f_hz * v_mm_s * 1e-3 / G0 * 1e3


def mount_transmissibility(f: np.ndarray, fm: float, zm: float) -> np.ndarray:
    """Complex base-excitation transmissibility of the sensor on its mount."""
    r = np.asarray(f, float) / fm
    return (1 + 2j * zm * r) / (1 - r ** 2 + 2j * zm * r)


@dataclass
class MachineState:
    rpm: float = 1800.0
    unbalance_mm_s: float = 0.5        # 1x RMS velocity [mm/s]
    looseness: float = 0.0             # 0 = none, 1 = strong harmonics + impacts
    blades: int = 7
    blade_pass_mg: float = 3.0         # blade-pass tone [mg rms]
    background_mg: float = 2.0         # broadband machine background [mg rms]
    axis_weights: tuple = (1.0, 0.7, 0.3)   # vibration seen on x, y, z


@dataclass
class SensorState:
    odr: float = 3200.0
    range_g: float = 8.0
    gain: float = 1.0                  # 1 = healthy; <1 = gain loss
    offset_mg: tuple = (0.0, 0.0, 0.0) # 0-g offset per axis
    noise_factor: float = 1.0          # >1 = noise increase
    spikes_per_s: float = 0.0
    spike_g: float = 2.0
    stuck: bool = False
    tilt_deg: float = 0.0              # rotation of the sensor about its x axis
    mount: str = "Screwed / stud (rigid)"
    quantise: bool = True


def machine_vibration(t: np.ndarray, ms: MachineState, rng) -> np.ndarray:
    """Machine acceleration [g] at the mounting surface, shape (3, n)."""
    f1 = ms.rpm / 60.0
    a1 = velocity_to_accel_mg(ms.unbalance_mm_s, f1) * 1e-3 * np.sqrt(2)   # peak [g]
    sig = a1 * np.sin(2 * np.pi * f1 * t + rng.uniform(0, 2 * np.pi))
    if ms.looseness > 0:
        for h in range(2, 9):
            amp = a1 * ms.looseness * 0.9 / h ** 0.5
            sig = sig + amp * np.sin(2 * np.pi * h * f1 * t + rng.uniform(0, 2 * np.pi))
        # once-per-revolution impacts exciting a structural mode (~400 Hz)
        fs = 1 / (t[1] - t[0])
        imp = np.zeros_like(t)
        t0 = rng.uniform(0, 1 / f1)
        for ti in np.arange(t0, t[-1], 1 / f1):
            k = int(ti * fs)
            if k < len(t):
                n = len(t) - k
                tau = np.arange(n) / fs
                imp[k:] += ms.looseness * 0.6 * np.exp(-tau * 120) * np.sin(2 * np.pi * 400 * tau)
        sig = sig + imp
    sig = sig + ms.blade_pass_mg * 1e-3 * np.sqrt(2) * np.sin(2 * np.pi * ms.blades * f1 * t + rng.uniform(0, 6.3))
    out = np.zeros((3, len(t)))
    for i, w in enumerate(ms.axis_weights):
        out[i] = w * sig + rng.normal(0, ms.background_mg * 1e-3, len(t))
    return out


def apply_mount(acc: np.ndarray, fs: float, mount: str, rng) -> np.ndarray:
    fm, zm, preload, _ = MOUNT_PRESETS[mount]
    n = acc.shape[1]
    f = np.fft.rfftfreq(n, 1 / fs)
    H = mount_transmissibility(f, fm, zm)
    out = np.fft.irfft(np.fft.rfft(acc, axis=1) * H, n=n, axis=1)
    if np.isfinite(preload):
        # rattle: when the machine acceleration exceeds the preload the sensor lifts and re-impacts
        mag = np.abs(acc[0])
        hits = np.where((mag[1:] > preload) & (mag[:-1] <= preload))[0]
        tau = np.arange(n) / fs
        kept, last = [], -10 ** 9
        for k in hits:                       # refractory period: one impact per 8 ms at most
            if k - last >= int(0.008 * fs):
                kept.append(k); last = k
        for k in kept:
            m = n - k
            burst = rng.uniform(0.5, 1.5) * 1.2 * np.exp(-tau[:m] * 300) * np.sin(2 * np.pi * fm * tau[:m])
            out[:, k:] += burst * np.array([[1.0], [0.6], [0.8]])
    return out


def gravity_vector(tilt_deg: float) -> np.ndarray:
    th = np.radians(tilt_deg)
    return np.array([0.0, np.sin(th), np.cos(th)])      # sensor z up, rotated about x


def acquire(ms: MachineState, ss: SensorState, duration_s: float = 2.0, seed: int = 0,
            fault_ramp_mg: float = 0.0) -> dict:
    """Simulate what the ESP32 reads from the ADXL345. Returns t and (3, n) samples in g."""
    rng = np.random.default_rng(seed)
    fs = ss.odr
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    vib = machine_vibration(t, ms, rng)
    vib = apply_mount(vib, fs, ss.mount, rng)
    acc = vib + gravity_vector(ss.tilt_deg)[:, None]
    acc = ss.gain * acc + np.array(ss.offset_mg)[:, None] * 1e-3
    if fault_ramp_mg:
        acc = acc + np.linspace(0, fault_ramp_mg * 1e-3, n)[None, :]
    acc = acc + rng.normal(0, 1, acc.shape) * (adxl_noise_g(fs) * ss.noise_factor)[:, None]
    if ss.spikes_per_s > 0:
        k = rng.random(n) < ss.spikes_per_s / fs
        acc[:, k] += ss.spike_g * rng.choice([-1, 1], size=(3, k.sum()))
    acc = np.clip(acc, -ss.range_g, ss.range_g)
    if ss.quantise:
        acc = np.round(acc / LSB_G) * LSB_G
    if ss.stuck:
        k0 = n // 3
        acc[:, k0:] = acc[:, k0:k0 + 1]
    return dict(t=t, acc=acc, fs=fs)


# ------------------------------------------------------------------------------------ analysis
def spectrum(x: np.ndarray, fs: float, nfft: int = 4096, averages: int = 4) -> dict:
    """Hann-windowed averaged spectrum. Returns tone amplitude [g rms per line] and PSD [g^2/Hz]."""
    x = np.asarray(x, float)
    need = nfft * averages
    if len(x) < need:
        averages = max(1, len(x) // nfft)
        if len(x) < nfft:
            nfft = int(2 ** np.floor(np.log2(len(x))))
    w = np.hanning(nfft)
    segs = [x[i * nfft:(i + 1) * nfft] for i in range(averages)]
    X = np.mean([np.abs(np.fft.rfft((s - s.mean()) * w)) ** 2 for s in segs], axis=0)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    amp_rms = np.sqrt(X) * 2 / w.sum() / np.sqrt(2)
    psd = X * 2 / (fs * np.sum(w ** 2))
    return dict(f=f, amp=amp_rms, psd=psd, df=fs / nfft, enbw=1.5 * fs / nfft, nfft=nfft, averages=averages)


def velocity_rms_mm_s(sp: dict, f_lo: float = 10.0, f_hi: float = 1000.0) -> float:
    f = sp["f"]; m = (f >= f_lo) & (f <= f_hi)
    v_psd = sp["psd"][m] * (G0 / (2 * np.pi * f[m])) ** 2       # (m/s)^2/Hz
    return float(np.sqrt(np.sum(v_psd) * sp["df"]) * 1e3)


def peak_near(sp: dict, f_target: float, tol: float = 0.08) -> tuple:
    f = sp["f"]; m = (f > f_target * (1 - tol)) & (f < f_target * (1 + tol))
    if not m.any():
        return f_target, 0.0
    idx = np.where(m)[0]
    i = idx[np.argmax(sp["amp"][m])]
    lo, hi = max(i - 3, 0), min(i + 4, len(f))
    # tone power = sum of line powers / ENBW in bins (1.5 for Hann): removes scalloping loss
    rms = np.sqrt(np.sum(sp["amp"][lo:hi] ** 2) / 1.5)
    return float(f[i]), float(rms)


def line_detection_limit_mg(odr: float, nfft: int, axis: int = 0) -> float:
    """3-sigma detection limit of one Hann FFT line [mg]."""
    sigma = adxl_noise_g(odr)[axis]
    bw = odr / 2
    enbw = 1.5 * odr / nfft
    return 3 * sigma * np.sqrt(enbw / bw) * 1e3


def self_test_limits_g(vs: float = 3.3) -> dict:
    """ADXL345 self-test output-change limits [g], scaled from the 2.5 V values with the datasheet supply factors."""
    base = {"x": (0.20, 2.10), "y": (-2.10, -0.20), "z": (0.30, 3.40)}
    # datasheet scale factors at 3.3 V: x/y 1.77, z 1.47 ; use interpolation through (2.0, 2.5, 3.3, 3.6)
    vtab = np.array([2.0, 2.5, 3.3, 3.6])
    sxy = np.interp(vs, vtab, [0.64, 1.0, 1.77, 2.11])
    sz = np.interp(vs, vtab, [0.8, 1.0, 1.47, 1.69])
    return {"x": tuple(v * sxy for v in base["x"]), "y": tuple(v * sxy for v in base["y"]),
            "z": tuple(v * sz for v in base["z"])}

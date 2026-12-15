"""
Sensor-health layer of the Self-Validating Vibration Node Lab.

Each class below is simulated with the signal model, cut into windows, turned into features,
and learned by a random forest (names the condition) and an Isolation Forest trained on healthy
windows only (flags anything unusual). The node then gates its decision:
sensor/mount fault  ->  "check sensor"  (machine alarm blocked)
machine fault       ->  "machine alarm"
otherwise           ->  "healthy"
"""
from __future__ import annotations
import numpy as np
from dataclasses import replace
from signal_model import MachineState, SensorState, acquire, gravity_vector

CLASSES = ["healthy", "unbalance", "looseness",
           "drift", "gain loss", "noise increase", "spikes", "stuck", "saturation",
           "loose mount", "tilted mount"]
GROUP = {"healthy": "healthy", "unbalance": "machine fault", "looseness": "machine fault"}
for c in CLASSES[3:]:
    GROUP[c] = "sensor / mount fault"

FEATURES = ["std_x", "kurt_x", "crest_x", "skew_x", "lag1_x", "flat_frac", "clip_frac",
            "hf_ratio", "g_norm_err", "tilt_deg", "dc_shift_mg", "corr_xy", "spike_score"]


def _kurt(x):
    x = x - x.mean(); s2 = np.mean(x ** 2)
    return np.mean(x ** 4) / s2 ** 2 - 3 if s2 > 0 else 0.0


def _skew(x):
    x = x - x.mean(); s2 = np.mean(x ** 2)
    return np.mean(x ** 3) / s2 ** 1.5 if s2 > 0 else 0.0


def window_features(w: np.ndarray, fs: float, range_g: float, g_ref: np.ndarray) -> np.ndarray:
    """Features of one 3-axis window w (3, L) [g]."""
    x = w[0]; xa = x - x.mean()
    std = xa.std()
    d = np.diff(w, axis=1)
    flat = np.mean(np.all(d == 0, axis=0))
    clip = np.mean(np.any(np.abs(w) >= 0.98 * range_g, axis=0))
    X = np.abs(np.fft.rfft(xa * np.hanning(len(xa)))) ** 2
    f = np.fft.rfftfreq(len(xa), 1 / fs)
    tot = X[f > 5].sum() + 1e-18
    hf = X[(f >= 600) & (f <= 1500)].sum() / tot
    gm = w.mean(axis=1)
    gn = np.linalg.norm(gm)
    cosang = np.clip(np.dot(gm, g_ref) / (gn * np.linalg.norm(g_ref) + 1e-12), -1, 1)
    tilt = np.degrees(np.arccos(cosang))
    dc_shift = (gn - np.linalg.norm(g_ref)) * 1e3
    lag1 = np.corrcoef(xa[:-1], xa[1:])[0, 1] if std > 0 else 1.0
    corr = np.corrcoef(w[0] - w[0].mean(), w[1] - w[1].mean())[0, 1] if std > 0 and w[1].std() > 0 else 0.0
    med = np.median(np.abs(d[0])) + 1e-9
    spike = np.max(np.abs(d[0])) / med
    return np.array([std * 1e3, _kurt(x), np.max(np.abs(xa)) / (std + 1e-12), _skew(x), lag1, flat, clip,
                     hf, abs(gn - 1.0) * 1e3, tilt, dc_shift, corr, np.log10(spike + 1)])


def condition(name: str, sev: float, rng) -> tuple:
    """Machine and sensor states for a class at a given severity (0.3 … 2)."""
    ms = MachineState(rpm=rng.uniform(1000, 3000), unbalance_mm_s=rng.uniform(0.2, 0.6),
                      blade_pass_mg=rng.uniform(1, 4), background_mg=rng.uniform(1, 3))
    ss = SensorState()
    ramp = 0.0
    if name == "unbalance":
        ms = replace(ms, unbalance_mm_s=ms.unbalance_mm_s + 1.5 * sev * rng.uniform(0.7, 1.3))
    elif name == "looseness":
        ms = replace(ms, looseness=0.25 * sev * rng.uniform(0.7, 1.3), unbalance_mm_s=ms.unbalance_mm_s + 0.5 * sev)
    elif name == "drift":
        ss = replace(ss, offset_mg=tuple(rng.normal(0, 1, 3) * 40 * sev))
        ramp = 30 * sev * rng.choice([-1, 1])
    elif name == "gain loss":
        ss = replace(ss, gain=1 - 0.15 * sev * rng.uniform(0.7, 1.3))
    elif name == "noise increase":
        ss = replace(ss, noise_factor=1 + 1.5 * sev * rng.uniform(0.7, 1.3))
    elif name == "spikes":
        ss = replace(ss, spikes_per_s=60 * sev, spike_g=0.5 + sev)
    elif name == "stuck":
        ss = replace(ss, stuck=True)
    elif name == "saturation":
        ms = replace(ms, unbalance_mm_s=ms.unbalance_mm_s + 4 * sev)
        ss = replace(ss, range_g=1.02 + 0.02 * rng.random())      # +-2 g mode with ~1 g of gravity on z
    elif name == "loose mount":
        ss = replace(ss, mount="Loose (rattling)", tilt_deg=rng.uniform(0, 2) * sev)
        ms = replace(ms, unbalance_mm_s=ms.unbalance_mm_s + 0.3 * sev)
    elif name == "tilted mount":
        ss = replace(ss, tilt_deg=rng.choice([-1, 1]) * (2 + 4 * sev) * rng.uniform(0.7, 1.3))
    return ms, ss, ramp


def make_dataset(window: int = 256, per_class: int = 120, severity: float = 1.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    X, y = [], []
    g_ref = gravity_vector(0.0)
    for ci, name in enumerate(CLASSES):
        n_made = 0
        while n_made < per_class:
            ms, ss, ramp = condition(name, severity, rng)
            dur = 8 * window / ss.odr
            d = acquire(ms, ss, duration_s=dur, seed=int(rng.integers(1e9)), fault_ramp_mg=ramp)
            acc = d["acc"]
            start = acc.shape[1] // 3 if name == "stuck" else 0
            for k in range(start, acc.shape[1] - window + 1, window):
                if n_made >= per_class:
                    break
                X.append(window_features(acc[:, k:k + window], d["fs"], ss.range_g, g_ref)); y.append(ci)
                n_made += 1
    return np.array(X), np.array(y)


def train_models(X, y, seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    rf = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=seed).fit(Xtr[ytr == 0])
    yp = rf.predict(Xte)
    flag = iso.predict(Xte) == -1
    return dict(rf=rf, iso=iso, Xte=Xte, yte=yte, yp=yp, flag=flag)


def confusion(yte, yp, n=len(CLASSES)):
    cm = np.zeros((n, n), int)
    for a, b in zip(yte, yp):
        cm[a, b] += 1
    return cm


def group_accuracy(yte, yp):
    g = np.array([GROUP[CLASSES[i]] for i in yte]); h = np.array([GROUP[CLASSES[i]] for i in yp])
    return float(np.mean(g == h))


def persistence(labels: np.ndarray, k: int = 7, n: int = 12) -> np.ndarray:
    """Report a group only if at least k of the last n windows agree; else keep previous decision."""
    out = []
    current = labels[0] if len(labels) else "healthy"
    for i in range(len(labels)):
        last = labels[max(0, i - n + 1):i + 1]
        vals, counts = np.unique(last, return_counts=True)
        j = np.argmax(counts)
        if counts[j] >= k:
            current = vals[j]
        out.append(current)
    return np.array(out)


SENSOR = "sensor / mount fault"


def gate(labels: np.ndarray, k: int = 7, n: int = 12, k_sensor: int = 1, n_sensor: int = 4) -> np.ndarray:
    """Asymmetric decision gate of the node.

    * Sensor doubt wins fast: if at least k_sensor of the last n_sensor windows say "sensor / mount fault",
      the node reports it at once, so no machine alarm can be raised from a sensor it no longer trusts.
    * Any other state (healthy, machine fault) must be confirmed by k of the last n windows; otherwise the
      previous decision is held.
    A false "check sensor" costs a technician visit; a false machine alarm can stop a production line.
    Milestone 4 testing lowered k_sensor from 2 to 1: with 2 of 4, the window in which a mount came loose still showed the
    previous machine alarm (requirement R7 not met); with 1 of 4 no sensor-fault window shows a machine alarm.
    """
    out = []
    current = labels[0] if len(labels) else "healthy"
    for i in range(len(labels)):
        recent = labels[max(0, i - n_sensor + 1):i + 1]
        if k_sensor > 0 and np.sum(recent == SENSOR) >= k_sensor:
            current = SENSOR
        else:
            last = labels[max(0, i - n + 1):i + 1]
            vals, counts = np.unique(last, return_counts=True)
            j = np.argmax(counts)
            if counts[j] >= k:
                current = vals[j]
        out.append(current)
    return np.array(out)


def demo_stream(models, window: int = 256, severity: float = 1.0, seed: int = 3,
                sequence=("healthy", "unbalance", "loose mount", "healthy", "gain loss", "looseness")):
    """Run the trained node on a sequence of conditions; returns per-window raw and gated decisions."""
    rng = np.random.default_rng(seed)
    g_ref = gravity_vector(0.0)
    true, raw, sig = [], [], []
    for name in sequence:
        ms, ss, ramp = condition(name, severity, rng)
        d = acquire(ms, ss, duration_s=24 * window / ss.odr, seed=int(rng.integers(1e9)), fault_ramp_mg=ramp)
        for k in range(0, d["acc"].shape[1] - window + 1, window):
            w = d["acc"][:, k:k + window]
            f = window_features(w, d["fs"], ss.range_g, g_ref)
            raw.append(CLASSES[int(models["rf"].predict(f[None])[0])]); true.append(name)
            sig.append(w[0].copy())
    groups_raw = np.array([GROUP[c] for c in raw])
    gated = gate(groups_raw)
    return dict(true=np.array(true), raw=np.array(raw), groups_raw=groups_raw, gated=gated,
                signal=np.concatenate(sig), window=window)

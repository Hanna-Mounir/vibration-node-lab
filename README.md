# Vibration Node Lab — Self-Validating Low-Cost MEMS Vibration Node

Sensing Technology Design Project · Milestone 3 (Design & Simulation)
ARAtronics Research Center, German University in Cairo

**Team:** Hanna Mounir · Omar Hossam · Youssef Abdelkhalek

Our own sensor-simulation application for the proposed node: an ADXL345 capacitive MEMS accelerometer on an
ESP32 that checks its own health (sensing element, mount, drift) before it reports a machine fault.

## Pages
| Page | Adjustable | Output |
|---|---|---|
| Sensor Lab | proof mass, stiffness, damping, gap, bias, gain, noise, bandwidth, nonlinearity, temperature, range, presets | figure-of-merit cards, virtual calibration and datasheet table, 1-D/2-D sweeps with design limits, elasticities, frequency response, noise budget, temperature drift, requirement check |
| Acquisition Lab | speed, unbalance, looseness, blades, mount type, tilt, ODR, range, FFT length and averages | spectrum, 1× amplitude, ISO 10816 zone, detection limit, time signal and gravity vector, mount transmissibility |
| Sensor-Health Lab | window length, fault severity, data size, decision gate (machine k of 12, sensor k of 4) | confusion matrix, Isolation Forest, feature importance, gated decision on a demo stream |
| Self-Test & Drift | supply voltage, gain loss, tolerance, offset drift, temperature range | self-test pass/fail per axis, apparent tilt vs. temperature |
| Theory & References | — | equations, ISO zones, sources |

## Files
- `app.py` — Streamlit pages and navigation
- `ui.py` — shared visual style (banner, figure-of-merit cards, plot theme)
- `sensor_model.py` — MEMS mass-spring-damper physics (validated against the course's Sensor Lab Studio)
- `signal_model.py` — machine vibration, mount, ADXL345 acquisition, FFT and ISO 10816 analysis
- `health.py` — fault injection, window features, random forest + Isolation Forest, asymmetric decision gate

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Model validation
At m = 1 mg, k = 100 N/m, ζ = 0.7, d0 = 2 µm, V_b = 2.5 V, G = 2.5, e_n = 12 µV/√Hz, ±4 g, 1.61 kHz the app gives
S = 293.7 mV/g, noise 1.204 mV, detection limit 0.0123 g, nonlinearity 1.12 % FS, f-3dB = 1608 Hz — identical to the
reference Sensor Lab Studio (v2026-09-21). Full sweeps agree to within 0.004 %.

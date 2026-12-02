# Vibration Node Lab — Self-Validating Low-Cost MEMS Vibration Node

Sensing Technology Design Project · Milestone 3 (Design & Simulation)
ARAtronics Research Center, German University in Cairo

**Team:** Hanna Mounir (58-11495) · Omar Hossam (58-10096) · Youssef Abdelkhalek (58-4544)

Our own sensor-simulation application for the proposed node: an ADXL345 capacitive MEMS accelerometer on an
ESP32 that checks its own health (sensing element, mount, drift) before it reports a machine fault.

## Pages
| Page | Adjustable | Output |
|---|---|---|
| 1 · Sensor design | proof mass, stiffness, damping, gap, bias, gain, noise, bandwidth, nonlinearity, temperature, range | figures of merit, calibration, frequency response, noise budget, requirement check |
| 2 · Parameter study | any parameter and range | 1-D sweeps (two quantities), 2-D maps with design limits, elasticities, CSV export |
| 3 · Mount & acquisition | speed, unbalance, looseness, blades, mount type, tilt, ODR, range, FFT | time signal, spectrum, 1× amplitude, ISO 10816 zone, detection limit, mount transmissibility |
| 4 · Sensor-health lab | window length, fault severity, data size, persistence | confusion matrix, Isolation Forest, feature importance, gated decision on a demo stream |
| 5 · Self-test & drift | supply voltage, gain loss, tolerance, offset drift, temperature range | self-test pass/fail, apparent tilt vs. temperature |

## Files
- `app.py` — Streamlit user interface
- `sensor_model.py` — MEMS mass-spring-damper physics (validated against the course's Sensor Lab Studio)
- `signal_model.py` — machine vibration, mount, ADXL345 acquisition, FFT and ISO 10816 analysis
- `health.py` — fault injection, window features, random forest + Isolation Forest, persistence filter

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Model validation
At m = 1 mg, k = 100 N/m, ζ = 0.7, d0 = 2 µm, V_b = 2.5 V, G = 2.5, e_n = 12 µV/√Hz, ±4 g, 1.61 kHz the app gives
S = 293.7 mV/g, noise 1.204 mV, detection limit 0.0123 g, nonlinearity 1.12 % FS, f-3dB = 1608 Hz — identical to the
reference Sensor Lab Studio (v2026-09-21). Full sweeps agree to within 0.004 %.

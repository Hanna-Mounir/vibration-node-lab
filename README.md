# Vibration Node Lab — Self-Validating Low-Cost MEMS Vibration Node

Sensing Technology Design Project · Milestone 3 (Design & Simulation) and Milestone 4 (Prototype & Testing)
ARAtronics Research Center, German University in Cairo

**Team:** Hanna Mounir · Omar Hossam · Youssef Abdelkhalek

Our own sensor-simulation application for the proposed node: an ADXL345 capacitive MEMS accelerometer on an
ESP32 that checks its own health (sensing element, mount, drift) before it reports a machine fault.

## Pages
| Page | Adjustable | Output |
|---|---|---|
| Home | — | how the node works (signal chain), design at a glance, the four self-checks, links to every lab |
| Sensor Lab | proof mass, stiffness, damping, gap, bias, gain, noise, bandwidth, nonlinearity, temperature, range, presets, baseline | figure-of-merit cards (with change vs. a pinned baseline), virtual calibration with readings and error bars, 1-D/2-D sweeps with design limits and the baseline drawn for comparison, trade-off curve, elasticities, frequency response, derived quantities, noise budget, temperature drift, requirement check |
| Acquisition Lab | speed, unbalance, looseness, blades, mount type, tilt, ODR, range, FFT length and averages | spectrum, 1× amplitude, ISO 10816 zone, detection limit, mount-band energy, time signal and gravity vector, mount transmissibility, results table |
| Sensor-Health Lab | window length, fault severity, data size, decision gate (machine k of 12, sensor k of 4), uploaded recordings | accuracy, macro F1, confusion matrix, feature importance, Isolation Forest per condition, gated decision on a demo stream, window-length × fault-severity study, analysis of an uploaded ADXL345 log (CSV) |
| Self-Test & Drift | supply voltage, gain loss, tolerance, offset drift, temperature range, compensation | self-test pass/fail per axis, pass band vs. gain loss, apparent tilt vs. temperature, comparison of drift-correction methods |
| Prototype & Testing (M4) | — (fixed final design point) | demonstration (conventional node vs our node on one plant sequence), test procedure and input conditions, 24 tests against theory, ADXL345 datasheet, ISO 10816-1, requirements R1–R8 and a bench recording of the real hardware, plots, data sheet tagged measured / simulated / assumed / datasheet, discussion and limitations, test report (HTML) and test data (ZIP) |
| Report & Export | report sections | design report (standalone HTML, printable to PDF) and all data as a ZIP of CSV files |
| Theory & References | — | equations, ISO zones, sources |

Every chart has an **Export** menu (interactive HTML, data as CSV) and a camera icon for PNG; every table has a CSV
download. A **Dark mode** switch in the sidebar changes the whole app between its light and dark theme.

## Files
- `app.py` — Streamlit pages and navigation
- `ui.py` — visual style (HUD theme, cards, banners), export menus, light/dark switching
- `figs.py` — figures, computations and exports shared by the pages and the report
- `report.py` — downloadable HTML report and ZIP data bundle
- `sensor_model.py` — MEMS mass-spring-damper physics
- `signal_model.py` — machine vibration, mount, ADXL345 acquisition, FFT and ISO 10816 analysis
- `health.py` — fault injection, window features, random forest + Isolation Forest, asymmetric decision gate
- `validation.py` — Milestone 4 test suite (time-domain and Langevin checks, datasheet, ISO, requirements, bench data) and data sheet
- `figs_val.py` — figures of the Prototype & Testing page
- `data/bench_A8_fan_pwm100.csv` — bench recording of the real ADXL345 + ESP32 (fan at 100 % PWM, sensor not yet mounted)
- `tools/capture.py` + `.github/workflows/screenshots.yml` — end-to-end test of every page (light and dark) and screenshots

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

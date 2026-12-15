"""Downloadable design report (standalone HTML) and data bundle (ZIP of CSV files) built from the current settings."""
from __future__ import annotations
import datetime as _dt
import html

import numpy as np
import pandas as pd

import sensor_model as sm
import health as hl
import figs

SECTIONS = ["Sensing element", "Acquisition", "Sensor health", "Self-test & drift"]

CSS = """
body{font-family:'Exo 2','Segoe UI',Arial,sans-serif;color:#0B1726;margin:0;background:#F3F7FB;
 background-image:linear-gradient(rgba(14,116,144,.06) 1px,transparent 1px),linear-gradient(90deg,rgba(14,116,144,.06) 1px,transparent 1px);background-size:34px 34px}
.wrap{max-width:1080px;margin:0 auto;padding:24px 28px 60px}
.hero{position:relative;color:#E6FBFF;padding:24px 28px;border:1px solid rgba(34,211,238,.45);border-radius:4px;
 background:radial-gradient(900px 260px at 85% -40%,rgba(34,211,238,.28),transparent 60%),linear-gradient(115deg,#04101F,#072238 55%,#0A2E4A)}
.hero .k{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:.16em;color:#7DEBFF;text-transform:uppercase}
.hero h1{font-family:Orbitron,Rajdhani,sans-serif;font-size:28px;margin:8px 0 6px;letter-spacing:.04em;color:#E6FBFF}
.hero p{margin:0;color:#B9D7EA}
h2{font-family:Rajdhani,'Exo 2',sans-serif;text-transform:uppercase;letter-spacing:.09em;color:#0E7490;border-bottom:1px solid rgba(14,116,144,.3);
 padding-bottom:4px;margin-top:34px}
h3{font-family:Rajdhani,'Exo 2',sans-serif;text-transform:uppercase;letter-spacing:.08em;margin:22px 0 6px}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:14px;background:#fff}
th{background:#0B2236;color:#E6FBFF;text-align:left;padding:6px 8px;font-family:Rajdhani,sans-serif;letter-spacing:.06em;text-transform:uppercase}
td{border-bottom:1px solid rgba(14,116,144,.2);padding:6px 8px}
tr:nth-child(even) td{background:rgba(14,116,144,.04)}
.ok{color:#047857;font-weight:600}.bad{color:#BE123C;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px;margin:10px 0}
.card{background:#fff;border:1px solid rgba(14,116,144,.25);border-top:2px solid #0E7490;padding:10px 12px;border-radius:3px}
.card .l{font-family:Rajdhani,sans-serif;font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#4A5B70;font-weight:700}
.card .v{font-family:Orbitron,sans-serif;font-size:22px;color:#0E7490;font-weight:700}
.card .v small{font-family:Rajdhani,sans-serif;font-size:13px;color:#4A5B70;margin-left:4px}
.note{font-size:13px;color:#4A5B70}
.fig{background:#fff;border:1px solid rgba(14,116,144,.2);border-radius:3px;margin:10px 0 16px;padding:4px}
.foot{font-family:'JetBrains Mono',monospace;font-size:11px;color:#6B7C90;margin-top:40px;border-top:1px solid rgba(14,116,144,.3);padding-top:8px}
.btn{display:inline-block;margin-top:12px;font-family:Rajdhani,sans-serif;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
 color:#7DEBFF;border:1px solid rgba(34,211,238,.6);padding:4px 12px;border-radius:3px;cursor:pointer;background:transparent}
@media print{.btn{display:none}body{background:#fff}.fig{break-inside:avoid}h2{break-after:avoid}}
"""


def _tbl(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            s = html.escape(str(v))
            cls = ' class="ok"' if s in ("met", "pass") else (' class="bad"' if s in ("not met", "fail") else "")
            cells.append(f"<td{cls}>{s}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def _cards(items) -> str:
    return '<div class="grid">' + "".join(
        f'<div class="card"><div class="l">{html.escape(l)}</div><div class="v">{html.escape(v)}<small>{html.escape(u)}</small></div></div>'
        for l, v, u in items) + "</div>"


class _Figs:
    def __init__(self):
        self.first = True

    def __call__(self, fig, caption=""):
        out = fig.to_html(full_html=False, include_plotlyjs="cdn" if self.first else False,
                          config={"displaylogo": False, "responsive": True})
        self.first = False
        cap = f'<div class="note">{html.escape(caption)}</div>' if caption else ""
        return f'<div class="fig">{out}</div>{cap}'


def build(p, acq_cfg, health_cfg, st_cfg, sections, models_fn, team="Hanna Mounir · Omar Hossam · Youssef Abdelkhalek") -> str:
    F = _Figs()
    now = _dt.datetime.now().strftime("%d %b %Y, %H:%M")
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Vibration Node Lab — design report</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700&family=Rajdhani:wght@600;700&family=Exo+2:wght@400;600&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><div class="wrap">
<div class="hero"><div class="k">● Vibration Node Lab · design report · {now}</div>
<h1>Self-Validating Low-Cost MEMS Vibration Node</h1>
<p>Telling machine faults apart from sensor and mounting faults — ADXL345 accelerometer on an ESP32.</p>
<p style="margin-top:6px">{html.escape(team)} · Sensing Technology Design Project, GUC</p>
<button class="btn" onclick="window.print()">Print / save as PDF</button></div>
<p class="note" style="margin-top:12px">Generated from the settings in the application at the time of download. Charts are interactive
(hover, zoom, PNG export from the chart toolbar).</p>"""]

    if "Sensing element" in sections:
        f = sm.figures_of_merit(p)
        cal = sm.virtual_calibration(p)
        ct = figs.calibration_tables(p, cal)
        parts.append("<h2>1 · Sensing element</h2><h3>Design parameters</h3>" + _tbl(figs.params_table(p)))
        parts.append("<h3>Figures of merit</h3>" + _cards([
            ("Sensitivity", f"{f['S']:.1f}", "mV/g"), ("Noise, 1 SD", f"{f['noise_mv']:.3g}", "mV"),
            ("Detection limit", f"{f['lod_mg']:.3g}", "mg"), ("Nonlinearity", f"{f['nl']:.2f}", "% FS"),
            ("Bandwidth f-3dB", f"{f['f3db']:.0f}", "Hz"), ("Displacement / gap", f"{f['xgap']:.3f}", "")]))
        parts.append("<h3>Requirement check</h3>" + _tbl(figs.requirement_table(p, f)))
        parts.append("<h3>Virtual calibration</h3>" + F(figs.fig_calibration(p, cal), "11 levels × 20 readings; S-shaped residuals = cubic spring nonlinearity.")
                     + _tbl(ct["table"]))
        fg, _ = figs.fig_sweep(p, "m_mg", "S", "f3db")
        parts.append("<h3>Parameter study</h3>" + F(fg, "Proof-mass sweep: sensitivity rises, bandwidth falls (S·f0² = const)."))
        fg, _ = figs.fig_map(p, "m_mg", "k", "S", 24)
        parts.append(F(fg, "Two-parameter map with the bandwidth requirement and the pull-in limit."))
        fg, _ = figs.fig_freqresp(p, f)
        parts.append("<h3>Transducer physics</h3>" + F(fg) + _tbl(figs.derived_table(f)))
        fg, _ = figs.fig_lod_bw(p, f)
        parts.append(F(fg, "Detection limit grows with √bandwidth; electronics dominate the noise."))

    if "Acquisition" in sections:
        r = figs.compute_acquisition(acq_cfg)
        parts.append("<h2>2 · Acquisition</h2>" + _tbl(figs.acq_table(r)))
        fg, _ = figs.fig_spectrum(r)
        parts.append(F(fg, "Peaks above the dotted line are resolvable."))
        fg, _ = figs.fig_mount(r["cfg"]["mount"], r["cfg"]["odr"])
        parts.append(F(fg, f"Selected mount: {r['cfg']['mount']}."))

    if "Sensor health" in sections:
        c = {**figs.HEALTH_DEFAULT, **(health_cfg or {})}
        m = models_fn(c["window"], c["sev"], c["per"])
        hm = figs.health_metrics(m)
        parts.append("<h2>3 · Sensor health</h2>" + _cards([
            ("Accuracy, 11 classes", f"{hm['acc'] * 100:.1f}", "%"), ("Decision accuracy", f"{hm['group_acc'] * 100:.1f}", "%"),
            ("Macro F1", f"{hm['f1']:.3f}", ""), ("Isolation Forest caught", f"{hm['if_caught'] * 100:.0f}", "%"),
            ("Isolation Forest false alarms", f"{hm['if_fa'] * 100:.1f}", "%"), ("Window", f"{c['window']}", "samples")]))
        parts.append(F(figs.fig_confusion(hm["cm"])) + _tbl(figs.recall_table(hm["cm"])))
        fg, _ = figs.fig_importance(m)
        parts.append(F(fg))
        demo = hl.demo_stream(m, window=c["window"], severity=c["sev"])
        gated = hl.gate(demo["groups_raw"], k=c["k_of_n"], n=12, k_sensor=c["k_sensor"], n_sensor=4)
        dm = figs.demo_metrics(demo, gated, c["window"])
        fg, _ = figs.fig_decision(demo["signal"], 3200, c["window"], demo["true"], demo["groups_raw"], gated,
                                  label=f" (machine {c['k_of_n']}/12, sensor {c['k_sensor']}/4)")
        parts.append(F(fg, f"False machine alarms during sensor faults: {dm['false_gated']} windows (raw {dm['false_raw']}); "
                           f"mean confirmation delay {dm['delay']:.2f} s; gated agreement {dm['gated_agree'] * 100:.1f} %."))

    if "Self-test & drift" in sections:
        s = figs.compute_selftest(st_cfg)
        parts.append("<h2>4 · Self-test &amp; drift</h2>" + _tbl(figs.selftest_table(s)))
        fg, _ = figs.fig_selftest(s)
        parts.append(F(fg))
        fg, _ = figs.fig_drift(s)
        parts.append(F(fg, f"Worst-case offset {np.max(np.abs(s['resid'])):.1f} mg → apparent tilt {np.max(s['tilt']):.2f}° "
                           "(threshold 2°)."))

    parts.append('<div class="foot">VIBRATION NODE LAB · SELF-VALIDATING MEMS VIBRATION NODE · SENSING TECHNOLOGY DESIGN PROJECT · GUC</div>'
                 "</div></body></html>")
    return "".join(parts)


def data_bundle(p, acq_cfg, health_cfg, st_cfg, models_fn) -> bytes:
    f = sm.figures_of_merit(p)
    cal = sm.virtual_calibration(p)
    ct = figs.calibration_tables(p, cal)
    files = {
        "sensor/parameters.csv": figs.csv_bytes(figs.params_table(p)),
        "sensor/figures_of_merit.csv": figs.csv_bytes(figs.fom_table(p, f)),
        "sensor/requirements.csv": figs.csv_bytes(figs.requirement_table(p, f)),
        "sensor/calibration_statistics.csv": figs.csv_bytes(ct["table"]),
        "sensor/calibration_readings.csv": figs.csv_bytes(ct["readings"]),
        "sensor/derived_quantities.csv": figs.csv_bytes(figs.derived_table(f)),
    }
    for par, q1, q2 in [("m_mg", "S", "f3db"), ("zeta", "f3db", "peak"), ("bw_hz", "lod_mg", "noise_mv"), ("k", "S", "f3db")]:
        _, df = figs.fig_sweep(p, par, q1, q2)
        files[f"sensor/sweep_{par}.csv"] = figs.csv_bytes(df)
    _, df = figs.fig_freqresp(p, f)
    files["sensor/frequency_response.csv"] = figs.csv_bytes(df)
    _, df = figs.fig_temperature(p)
    files["sensor/temperature_drift.csv"] = figs.csv_bytes(df)
    r = figs.compute_acquisition(acq_cfg)
    files["acquisition/results.csv"] = figs.csv_bytes(figs.acq_table(r))
    _, df = figs.fig_spectrum(r)
    files["acquisition/spectrum.csv"] = figs.csv_bytes(df)
    _, df = figs.fig_time(r)
    files["acquisition/adxl345_samples.csv"] = figs.csv_bytes(df)
    _, df = figs.fig_mount(r["cfg"]["mount"], r["cfg"]["odr"])
    files["acquisition/mount_transmissibility.csv"] = figs.csv_bytes(df)
    c = {**figs.HEALTH_DEFAULT, **(health_cfg or {})}
    m = models_fn(c["window"], c["sev"], c["per"])
    hm = figs.health_metrics(m)
    files["health/recall_per_condition.csv"] = figs.csv_bytes(figs.recall_table(hm["cm"]))
    files["health/confusion_matrix.csv"] = figs.csv_bytes(pd.DataFrame(hm["cm"], index=hl.CLASSES, columns=hl.CLASSES).reset_index())
    _, df = figs.fig_importance(m)
    files["health/feature_importance.csv"] = figs.csv_bytes(df)
    s = figs.compute_selftest(st_cfg)
    files["selftest/selftest.csv"] = figs.csv_bytes(figs.selftest_table(s))
    _, df = figs.fig_drift(s)
    files["selftest/offset_drift.csv"] = figs.csv_bytes(df)
    return figs.zip_bytes(files)


# ============================================================================================ Milestone 4
def build_m4(res: dict, team="Hanna Mounir · Omar Hossam · Youssef Abdelkhalek") -> str:
    """Standalone HTML test report of the Prototype & Testing page."""
    import validation as va
    import figs_val as fv
    F = _Figs()
    now = _dt.datetime.now().strftime("%d %b %Y, %H:%M")
    df = res["table"]
    s = va.summary(res)
    b = res["bench"]
    cv = res["demo"]
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Vibration Node Lab — Milestone 4 test report</title>
<style>{CSS}</style></head><body><div class="wrap">
<div class="hero"><div class="k">Sensing Technology Design Project · Milestone 4 — Prototype &amp; Testing</div>
<h1>Self-validating vibration node — test report</h1>
<p>Validated simulation (Vibration Node Lab) with a bench check of the real ADXL345 + ESP32 data path · {html.escape(team)} · {now}</p>
<button class="btn" onclick="window.print()">Print / save as PDF</button></div>"""]
    parts.append(_cards([("Tests passed", f"{s['n_pass']} / {s['n_tests']}", ""),
                         ("Requirements met", f"{len(s['req_met'])} / {len(s['req_ids'])}", "R1–R8"),
                         ("False machine alarms", f"{s['fa_m4']}", f"of {s['n_sens']} windows"),
                         ("Conventional node", f"{s['fa_conv']}", "false alarm windows"),
                         ("Lost samples (bench)", f"{b['fifo_full'] + b['bad_frames']}" if b else "—",
                          f"of {b['n']}" if b else "")]))
    parts.append("<h2>1 · Demonstration</h2><p>One plant sequence (healthy → unbalance → loose mount → healthy → gain loss → "
                 "looseness) seen by a conventional vibration-level node and by our node.</p>")
    fg, _ = fv.fig_demo(cv)
    c, o = cv["conventional"], cv["ours"]
    parts.append(F(fg, f"Conventional node: {c['false_alarm']} of {cv['n_sensor']} sensor/mount-fault windows shown as a machine "
                       f"alarm. Our node: {o['false_alarm']}; it reports “check sensor” in "
                       f"{o['check_sensor'] / cv['n_sensor'] * 100:.0f} % of them."))
    parts.append("<h2>2 · Test procedure</h2>" + _tbl(va.test_plan()))
    parts.append("<h2>3 · Results</h2>")
    for grp in ("Theory", "Datasheet", "Standard", "Requirement", "Measured"):
        part = df[df.Group == grp]
        if len(part):
            t = part[["ID", "Test", "Conditions", "Reference", "Predicted", "Result", "Unit", "Error", "Passed"]].copy()
            t["Passed"] = np.where(t.Passed, "pass", "fail")
            t = t.rename(columns={"Reference": "Compared with", "Predicted": "Predicted / target", "Passed": "Verdict"})
            parts.append(f"<h3>{grp}</h3>" + _tbl(t))
    parts.append("<h2>4 · Plots</h2>")
    for fg, cap in ((fv.fig_freq(res["ode"])[0], "Time-domain integration of the equation of motion against the closed form."),
                    (fv.fig_brownian(res["br"])[0], "Langevin simulation of the thermal noise against the closed-form Brownian floor."),
                    (fv.fig_adxl(res["nz"])[0], "ADXL345 noise of the simulated sensor against the datasheet."),
                    (fv.fig_iso(res["iso_sweep"], res["iso"], res["vn"])[0], "Velocity read by the node against the injected velocity."),
                    (fv.fig_gates(res["gates"])[0], "False machine alarms of the conventional node and of the two gates.")):
        parts.append(F(fg, cap))
    if b:
        parts.append("<h3>Bench recording</h3>" + F(fv.fig_bench(b)[0], "Real ADXL345 on the breadboard next to the fan at 100 % PWM; the fan 1× is not resolved because the sensor was not mounted."))
    parts.append("<h2>5 · Data sheet</h2><p class='note'>Basis: Measured = bench recording of our hardware; Simulated = this "
                 "application, validated by the tests; Assumed = not yet verified; Datasheet = ADXL345 / ESP32 values.</p>"
                 + _tbl(va.datasheet(res)))
    parts.append("<h2>6 · Discussion and limitations</h2>" + "".join(f"<p><b>{html.escape(t)}.</b> {html.escape(x)}</p>"
                                                                   for t, x in va.limitations(res)))
    parts.append('<div class="foot">VIBRATION NODE LAB · MILESTONE 4 TEST REPORT · SENSING TECHNOLOGY DESIGN PROJECT · GUC</div>'
                 "</div></body></html>")
    return "".join(parts)


def m4_bundle(res: dict) -> bytes:
    import validation as va
    import figs_val as fv
    files = {"M4_test_results.csv": figs.csv_bytes(res["table"]), "M4_datasheet.csv": figs.csv_bytes(va.datasheet(res)),
             "M4_test_plan.csv": figs.csv_bytes(va.test_plan()), "M4_gate_study.csv": figs.csv_bytes(res["gates"]),
             "plots/T1-T3_frequency_response.csv": figs.csv_bytes(fv.fig_freq(res["ode"])[1]),
             "plots/T5-T6_brownian_noise.csv": figs.csv_bytes(fv.fig_brownian(res["br"])[1]),
             "plots/D1-D2_adxl345_noise.csv": figs.csv_bytes(fv.fig_adxl(res["nz"])[1]),
             "plots/S1-S2_iso_velocity_sweep.csv": figs.csv_bytes(fv.fig_iso(res["iso_sweep"], res["iso"], res["vn"])[1]),
             "plots/S1-S2_iso_test_points.csv": figs.csv_bytes(res["iso"]),
             "plots/D3_selftest_cases.csv": figs.csv_bytes(res["stc"]),
             "plots/R4_tilt.csv": figs.csv_bytes(res["r4"]),
             "plots/R5_drift_correction.csv": figs.csv_bytes(res["dc"]["table"]),
             "demonstration/decisions_per_window.csv": figs.csv_bytes(fv.fig_demo(res["demo"])[1])}
    if res["bench"]:
        files["bench/bench_spectrum.csv"] = figs.csv_bytes(fv.fig_bench(res["bench"])[1])
        files["bench/bench_A8_fan_pwm100.csv"] = open(va.BENCH_CSV, "rb").read()
        files["bench/bench_A8_fan_pwm100.json"] = open(va.BENCH_JSON, "rb").read()
    return figs.zip_bytes(files)

"""
Vibration Node Lab — simulation application for the self-validating low-cost MEMS vibration node.
Sensing Technology Design Project, Milestones 3–4 (GUC · ARAtronics Research Center).

Run locally:   pip install -r requirements.txt   then   streamlit run app.py
"""
from dataclasses import replace
import numpy as np
import pandas as pd
import streamlit as st

import sensor_model as sm
import signal_model as sg
import health as hl
import figs
import report
import ui
import validation as va
import figs_val as fv

st.set_page_config(page_title="Vibration Node Lab", page_icon=":material/sensors:", layout="wide")
ui.setup()
ui.init_theme()

KICKER = "ARAtronics Research Center · GUC — Sensing Technology Design Project"

# ---------------------------------------------------------------- persistent widget state (survives page changes)
DEFAULTS = sm.SensorParams()
PKEYS = ["m_mg", "k", "zeta", "d0_um", "vb", "gain", "en_uv", "bw_hz", "beta", "tck_ppm", "tco_mg", "a_min", "a_max", "temp_c"]
PRESETS = {
    "Design point (ADXL345-equivalent)": {},
    "ADXL345 noise-matched (e_n = 48.7 µV/√Hz)": {"en_uv": 48.7},
    "Classroom defaults (±5 g, 100 Hz bandwidth)": {"a_min": -5.0, "a_max": 5.0, "bw_hz": 100.0},
}
STATE = {**{"w_" + k: getattr(DEFAULTS, k) for k in PKEYS},
         "preset": list(PRESETS)[0], "student_mode": True, "cal_show": True, "cal_err": 0.0,
         "sw_par": "m_mg", "sw_q1": "S", "sw_q2": "f3db", "sw_n": 40, "sw_logy": True,
         "m_px": "m_mg", "m_py": "k", "m_q": "S", "m_ng": 24, "el_q": "S", "el_rel": 10,
         "a_rpm": 1800, "a_unb": 0.5, "a_loose": 0.0, "a_blades": 7, "a_mount": "Screwed / stud (rigid)", "a_tilt": 0.0,
         "a_odr": 3200, "a_rng": 8, "a_nfft": 4096, "a_avg": 4,
         "h_window": 256, "h_sev": 1.0, "h_per": 120, "h_k": 7, "h_ks": 1, "h_range": 8,
         "s_vs": 3.3, "s_loss": 0, "s_tol": 10, "s_tco": 0.4, "s_trange": (10, 70), "s_comp": True,
         "r_sections": list(report.SECTIONS)}
for _k, _v in STATE.items():
    st.session_state[_k] = st.session_state[_k] if _k in st.session_state else _v


def _apply_preset():
    vals = sm.SensorParams(**PRESETS[st.session_state["preset"]]).as_dict()
    for k in PKEYS:
        st.session_state["w_" + k] = vals[k]


def _geom(lo, hi, value, n=61):
    opts = np.unique(np.round(np.concatenate([np.geomspace(lo, hi, n), [value]]), 6))
    return [float(o) for o in opts]


def _fmt(v):
    return f"{v:.3g}" if abs(v) < 1e4 else f"{v:.2e}"


def _log(container, label, key, lo, hi, help_=None):
    container.select_slider(label, options=_geom(lo, hi, float(st.session_state["w_" + key])), key="w_" + key,
                            format_func=_fmt, help=help_)


def current_params() -> sm.SensorParams:
    return sm.SensorParams(**{k: float(st.session_state["w_" + k]) for k in PKEYS})


def acq_cfg():
    s = st.session_state
    return dict(rpm=s.a_rpm, unb=s.a_unb, loose=s.a_loose, blades=s.a_blades, mount=s.a_mount, tilt=s.a_tilt,
                odr=s.a_odr, rng_g=s.a_rng, nfft=s.a_nfft, avg=s.a_avg)


def health_cfg():
    s = st.session_state
    return dict(window=s.h_window, sev=s.h_sev, per=s.h_per, k_of_n=s.h_k, k_sensor=s.h_ks)


def st_cfg():
    s = st.session_state
    return dict(vs=s.s_vs, loss=s.s_loss, tol=s.s_tol, tco=s.s_tco, t_lo=s.s_trange[0], t_hi=s.s_trange[1], comp=s.s_comp)


@st.cache_resource(show_spinner="Simulating windows and training the classifier …")
def trained(window, severity, per_class):
    X, y = hl.make_dataset(window=window, per_class=per_class, severity=severity)
    return hl.train_models(X, y)


@st.cache_data(show_spinner="Training the drift-correction models …")
def drift_correction(ptuple, t_lo, t_hi, tco):
    return figs.compute_drift_correction(sm.SensorParams(*ptuple), t_lo, t_hi, tco=tco)


def M():
    return ui.mode()


# ======================================================================================== HOME
def page_home():
    ui.banner(KICKER, "Vibration Node Lab",
              "Simulation application for our self-validating vibration node: an ADXL345 MEMS accelerometer on an ESP32 "
              "that checks its own health before it reports a machine fault.",
              tags=("ADXL345 · ±8 g · 3200 Hz", "ESP32 · FFT N = 4096", "13 health features", "ISO 10816-1 Class I"))
    ui.problem("<b>Industrial problem.</b> Low-cost wireless MEMS vibration sensors are spreading through predictive maintenance "
               "of motors, pumps and fans in food &amp; beverage and steel plants, but a single node cannot tell whether an abnormal "
               "signal comes from the machine or from the sensor itself. A loosened mount, gain loss, a stuck output, drift or "
               "saturation can raise a false machine alarm — or hide a real one. This lab designs the sensing element, the "
               "acquisition and the sensor-health layer that separates the two.")

    st.markdown("### How the node works")
    ui.flow([
        ("01 · SOURCE", "Machine", "Motor or fan at 17–50 Hz: unbalance at 1×, looseness at harmonics, blade pass.", ""),
        ("02 · PATH", "Mount", "Stud, epoxy or magnet passes the vibration; a loose mount rattles and tilts.", ""),
        ("03 · SENSE", "ADXL345", "Capacitive MEMS, ±8 g, 3200 Hz, 3.9 mg/LSB; gravity is a built-in reference.", ""),
        ("04 · PROCESS", "ESP32", "SPI + FIFO; 4096-point FFT for the 1× line and ISO velocity; 13 features per 80 ms window.", ""),
        ("05 · VALIDATE", "Health gate", "Classifier + self-test + mount and drift checks decide whether the sensor can be trusted.", ""),
        ("06 · OUTPUT", "Decision", "One of three answers:",
         '<span class="vn-out ok">● HEALTHY</span><span class="vn-out warn">● MACHINE ALARM</span>'
         '<span class="vn-out bad">● CHECK SENSOR</span>'),
    ])

    st.markdown("### Design at a glance")
    p = DEFAULTS
    f = sm.figures_of_merit(p)
    ui.cards([
        dict(label="Sensitivity", value=f"{f['S']:.1f}", unit="mV/g", meta="design point m = 1 mg, k = 100 N/m"),
        dict(label="Bandwidth f-3dB", value=f"{f['f3db']:.0f}", unit="Hz", meta="≥ 1.5 kHz for the mount band", state="ok"),
        dict(label="1× line detection limit", value=f"{sg.line_detection_limit_mg(3200, 4096):.2f}", unit="mg",
             meta="3σ, N = 4096 · ISO A/B boundary 11 mg", state="ok"),
        dict(label="Nonlinearity", value=f"{f['nl']:.2f}", unit="% FS", meta="±4 g · requirement ≤ 1.2 %", state="ok"),
        dict(label="Health window", value="256", unit="samples", meta="80 ms at 3200 Hz"),
        dict(label="Decision gate", value="7/12 · 1/4", unit="", meta="machine alarm · sensor doubt (revised in M4)"),
    ], cols=3)

    st.markdown("### Four self-checks")
    ui.boxes([("CHECK A1", "Health classifier", "Random forest on 13 window features names healthy, machine and sensor/mount faults."),
              ("CHECK A2", "Self-test", "ADXL345 electrostatic self-test at ±16 g against datasheet limits and the commissioning baseline."),
              ("CHECK A3", "Mount check", "Gravity direction, 0.6–1.5 kHz energy and impacts reveal a loose or moved sensor."),
              ("CHECK A4", "Drift check", "Temperature-compensated offset and noise floor tracked against the baseline.")])

    st.markdown("### Explore the labs")
    labs = [(PG_SENSOR, "LAB 01", "Sensor Lab", "Design the MEMS element: sensitivity, noise, bandwidth and linearity; sweep any parameter."),
            (PG_ACQ, "LAB 02", "Acquisition Lab", "Machine, mount and ADXL345 settings through the FFT to an ISO 10816 zone."),
            (PG_HEALTH, "LAB 03", "Sensor-Health Lab", "Inject faults, train the classifier, watch the gated decision, upload a log."),
            (PG_SELF, "LAB 04", "Self-Test & Drift", "Self-test limits, gain loss, offset drift and drift-correction methods."),
            (PG_TEST, "M4", "Prototype & Testing", "Demonstration, test results against theory, datasheet and bench data, data sheet."),
            (PG_REPORT, "LAB 05", "Report & Export", "Download the design report (HTML) and every data set (ZIP of CSV).")]
    ui.boxes([(k, t, d) for _, k, t, d in labs])
    for col, (pg, _, t, _) in zip(st.columns(len(labs)), labs):
        col.page_link(pg, label="Open", icon=":material/arrow_forward:", help=f"Open the {t}")
    ui.read("every chart has an <b>Export</b> menu (interactive HTML, data as CSV) and a camera icon for PNG; every table can be "
            "downloaded as CSV; the <b>Report &amp; Export</b> page bundles everything. Switch between light and dark mode in the sidebar.")

    st.markdown("### Project team")
    st.markdown('<div class="vn-team"><b>Hanna Mounir</b> &nbsp;·&nbsp; <b>Omar Hossam</b> &nbsp;·&nbsp; <b>Youssef Abdelkhalek</b>'
                '<br>Sensing Technology Design Project — Assoc. Prof. Dr. Eng. Amir Roushdy, ARAtronics Research Center, GUC</div>',
                unsafe_allow_html=True)
    ui.footer()


# ======================================================================================== SENSOR LAB
def sensor_sidebar() -> sm.SensorParams:
    sb = st.sidebar
    sb.markdown("#### 1 · Transducer")
    sb.markdown("Capacitive MEMS accelerometer (mass-spring-damper). A proof mass on a spring moves between "
                "electrodes; the displacement is read as a capacitance change. Real part: **ADXL345**.")
    sb.selectbox("Start from", list(PRESETS), key="preset", on_change=_apply_preset)
    sb.markdown("#### 2 · Parameters")
    with sb.expander("Design", expanded=True):
        _log(st, "Proof mass m [mg]", "m_mg", 0.05, 20, "Moving mass. More mass = more sensitivity, less bandwidth.")
        _log(st, "Spring stiffness k [N/m]", "k", 5, 5000, "Suspension stiffness; f0 = √(k/m)/2π.")
        _log(st, "Damping ratio ζ", "zeta", 0.05, 5, "0.7 gives the flattest response.")
        _log(st, "Electrode gap d0 [µm]", "d0_um", 0.5, 10, "Output ∝ x/d0; pull-in if x/d0 > 0.3.")
    with sb.expander("Readout", expanded=False):
        st.slider("Bias voltage V_b [V]", 0.5, 10.0, key="w_vb", step=0.1)
        _log(st, "Readout gain G", "gain", 0.5, 50)
        _log(st, "Amplifier noise e_n [µV/√Hz]", "en_uv", 1, 200,
             "12 = model default; 48.7 reproduces the ADXL345 datasheet noise at 3200 Hz.")
        _log(st, "Measurement bandwidth [Hz]", "bw_hz", 1, 5000, "Noise bandwidth; ADXL345 at 3200 Hz ODR → 1600 Hz.")
    with sb.expander("Non-idealities & environment", expanded=False):
        st.slider("Spring nonlinearity β", 0.0, 20.0, key="w_beta", step=0.1)
        st.slider("Temp. coeff. of stiffness [ppm/K]", -200.0, 200.0, key="w_tck_ppm", step=1.0)
        st.slider("0-g offset drift [mg/K]", 0.0, 2.0, key="w_tco_mg", step=0.05, help="ADXL345: ±0.4 (x, y), ±1.2 (z) mg/K.")
        st.slider("Temperature [°C]", -40.0, 125.0, key="w_temp_c", step=1.0)
    sb.markdown("#### 3 · Measurand range")
    c1, c2 = sb.columns(2)
    c1.number_input("a min [g]", key="w_a_min", step=1.0)
    c2.number_input("a max [g]", key="w_a_max", step=1.0)
    sb.markdown("#### 4 · Baseline")
    c1, c2 = sb.columns(2)
    if c1.button("Pin", icon=":material/push_pin:", width="stretch", help="Pin the current design as the baseline"):
        st.session_state["baseline"] = (current_params().as_dict(), sm.figures_of_merit(current_params()))
    if c2.button("Clear", icon=":material/close:", width="stretch"):
        st.session_state.pop("baseline", None)
    if "baseline" in st.session_state:
        sb.caption("Cards show the change against the pinned baseline; sweeps and the frequency response draw it dotted.")
    return current_params()


def baseline_params():
    b = st.session_state.get("baseline")
    return sm.SensorParams(**b[0]) if b and b[0] else None


def _delta(key, value):
    b = st.session_state.get("baseline")
    if not b:
        return None
    ref = b[1][key]
    if ref == 0:
        return None
    return f"Δ vs baseline {(value / ref - 1) * 100:+.1f} %"


def fom_cards(p, f):
    ui.cards([
        dict(label="Sensitivity (model)", value=f"{f['S']:.1f}", unit="mV/g", meta="least-squares slope", delta=_delta("S", f["S"]),
             hint="Output change per g, from the physics equations (noise-free)."),
        dict(label="Noise, 1 SD", value=f"{f['noise_mv']:.3g}", unit="mV", meta=f"= {f['noise_mg']:.3g} mg input-referred",
             delta=_delta("noise_mv", f["noise_mv"]), hint=f"Random scatter of one reading over {p.bw_hz:.0f} Hz bandwidth."),
        dict(label="Detection limit 3σ/S", value=f"{f['lod_mg']:.3g}", unit="mg", meta="intrinsic noise only",
             delta=_delta("lod_mg", f["lod_mg"]), hint="Smallest input distinguishable from noise."),
        dict(label="Full-scale output", value=f"{f['fs_mv']:.0f}", unit="mV", meta=f"{p.a_min:g} to {p.a_max:g} g",
             delta=_delta("fs_mv", f["fs_mv"]), hint="Output change over the measurement range."),
        dict(label="Nonlinearity", value=f"{f['nl']:.2f}", unit="% FS", meta="vs. best-fit line", delta=_delta("nl", f["nl"]),
             state="ok" if f["nl"] <= 1.2 else "warn", hint="Cubic spring stiffening; creates odd harmonics."),
        dict(label="Bandwidth f-3dB", value=f"{f['f3db']:.0f}", unit="Hz", meta="requirement ≥ 1500 Hz", delta=_delta("f3db", f["f3db"]),
             state="ok" if f["f3db"] >= 1500 else "bad", hint="Highest frequency followed within 3 dB."),
        dict(label="Natural frequency f0", value=f"{f['f0']:.0f}", unit="Hz", meta=f"Q = {f['q']:.2f} · peak ×{f['peak']:.2f}",
             delta=_delta("f0", f["f0"]), state="ok" if f["peak"] <= 1.05 else "warn", hint="Resonance of the mass-spring system."),
        dict(label="Displacement / gap", value=f"{f['xgap']:.3f}", unit="", meta="pull-in limit 0.3", delta=_delta("xgap", f["xgap"]),
             state="ok" if f["xgap"] <= 0.3 else "bad", hint="Proof-mass travel at full scale relative to the gap."),
    ])


def page_sensor():
    p = sensor_sidebar()
    f = sm.figures_of_merit(p)
    ui.banner(KICKER, "Sensor Lab", "Choose the parameters of the MEMS sensing element and watch sensitivity, noise, "
              "bandwidth and calibration respond.", tags=("MASS-SPRING-DAMPER", "CAPACITIVE READOUT", "CUBIC SPRING", "THERMAL DRIFT"))
    ui.problem("<b>Design problem — mass-spring-damper.</b> A soft spring gives high sensitivity (S ∝ m/k = 1/ω0²) but a low "
               "resonance, so bandwidth is lost: <i>S × f0² is constant</i>. The node needs ≥ 1.5 kHz to watch its mount, "
               "a detection floor below the ISO 10816 Class I “good” boundary, and a nonlinearity low enough not to fake "
               "looseness harmonics.")
    fom_cards(p, f)
    t1, t2, t3, t4 = st.tabs(["Calibration & statistics", "Parameter study", "Transducer physics", "Design requirements"])
    with t1:
        tab_calibration(p)
    with t2:
        tab_sweeps(p)
    with t3:
        tab_physics(p, f)
    with t4:
        tab_requirements(p, f)
    ui.footer()


def tab_calibration(p):
    st.markdown("A virtual calibration: known accelerations are applied, the sensor is read 20 times per level with its "
                "noise, and datasheet statistics are calculated.")
    c = st.columns([1, 1, 2])
    c[0].toggle("Show individual readings", key="cal_show")
    c[1].slider("Error bars (± k·SD)", 0.0, 3.0, key="cal_err", step=0.5)
    cal = sm.virtual_calibration(p)
    ct = figs.calibration_tables(p, cal)
    ui.cards([
        dict(label="Sensitivity (measured)", value=f"{cal['S']:.1f}", unit="mV/g", meta=f"± {ct['se_s']:.2f} (1 SE)"),
        dict(label="Pooled SD", value=f"{cal['pooled_sd']:.3g}", unit="mV", meta=f"max {cal['sd'].max():.3g} mV"),
        dict(label="R²", value=f"{cal['r2']:.6f}", unit="", meta=f"RMSE {ct['s_res']:.3g} mV"),
        dict(label="LOD (3σ₀/S)", value=f"{cal['lod_mg']:.3g}", unit="mg", meta=f"LOQ {cal['lod_mg'] / 3 * 10:.3g} mg"),
    ])
    ui.chart(figs.fig_calibration(p, cal, M(), st.session_state.cal_show, st.session_state.cal_err), "calibration",
             data=ct["readings"])
    st.markdown(f"**Calibration equation:** V_out = {cal['S']:.2f}·a {cal['c']:+.4f} mV  ·  "
                f"**inverse:** â = (V_out {-cal['c']:+.4f}) / {cal['S']:.2f}")
    ui.read("dots are readings, the line is the fitted equation; a steeper line means higher sensitivity. Random residual "
            "scatter is good — an S-shaped pattern is the cubic spring nonlinearity.")
    st.markdown("#### Datasheet figures of merit")
    ui.table(ct["table"], "calibration_statistics")


def tab_sweeps(p):
    st.markdown("How do the figures of merit respond when one or two design parameters change? Noise-free physics model; "
                "the diamond marks the current design.")
    plab, qlab = figs.SWEEP_LABEL, figs.Q_LABEL
    st.markdown("#### One-parameter sweep")
    c = st.columns([2.2, 2.2, 2.2, 1])
    par = c[0].selectbox("Parameter", list(plab), format_func=plab.get, key="sw_par")
    q1 = c[1].selectbox("Quantity", list(qlab), format_func=qlab.get, key="sw_q1")
    q2 = c[2].selectbox("Second quantity (right axis)", ["none"] + list(qlab),
                        format_func=lambda k: "none" if k == "none" else qlab[k], key="sw_q2")
    npts = c[3].number_input("Points", 8, 120, key="sw_n")
    _, _, lo, hi, islog = sm.SWEEPABLE[par]
    c = st.columns([1, 1, 1])
    a = c[0].number_input("From", value=float(lo), key=f"sw_from_{par}")
    b = c[1].number_input("To", value=float(hi), key=f"sw_to_{par}")
    logy = c[2].checkbox("log y", key="sw_logy")
    xs = np.geomspace(a, b, int(npts)) if (islog and a > 0 and b > 0) else np.linspace(a, b, int(npts))
    base = baseline_params()
    fig, df = figs.fig_sweep(p, par, q1, q2, xs, logy, M(), base=base)
    ui.chart(fig, f"sweep_{par}", data=df)
    if q2 != "none":
        fig, df = figs.fig_tradeoff(p, par, q1, q2, xs, M(), base=base)
        ui.chart(fig, f"tradeoff_{par}_{q1}_{q2}", data=df)
    ui.read("the curves show how each quantity changes when only this parameter changes. Straight lines on log-log axes "
            "are power laws; sensitivity and bandwidth moving in opposite directions is the S × f0² trade-off.")

    st.markdown("#### Two-parameter map with design limits")
    c = st.columns([2, 2, 2, 1.4])
    px = c[0].selectbox("X parameter", list(plab), format_func=plab.get, key="m_px")
    py = c[1].selectbox("Y parameter", list(plab), format_func=plab.get, key="m_py")
    qm = c[2].selectbox("Colour", list(qlab), format_func=qlab.get, key="m_q")
    ng = c[3].slider("Grid size", 8, 40, key="m_ng")
    if px == py:
        st.warning("Choose two different parameters.")
    else:
        fig, df = figs.fig_map(p, px, py, qm, ng, M())
        ui.chart(fig, f"map_{px}_{py}", data=df)
        ui.read("colours show the chosen quantity for every combination; the green line is the bandwidth requirement and the "
                "dashed amber line the pull-in limit. Designs must sit on the correct side of both.")

    st.markdown("#### Which parameters matter most?")
    c = st.columns([2, 2, 3])
    qe = c[0].selectbox("Quantity", ["S", "lod_mg", "f3db", "nl", "noise_mv"], format_func=qlab.get, key="el_q")
    rel = c[1].slider("Change applied (±%)", 1, 50, key="el_rel")
    fig, df = figs.fig_elasticity(p, qe, rel / 100, M())
    ui.chart(fig, f"elasticity_{qe}", data=df)
    ui.read("+1 means proportional, −1 inversely proportional, 0 no influence. Noise-only parameters (bandwidth, amplifier "
            "noise) have no effect on sensitivity but dominate the detection limit.")


def tab_physics(p, f):
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.markdown("**Governing relations**")
        st.latex(r"m\,a = k\,x\left(1+\beta\,\tfrac{x^2}{d_0^2}\right),\qquad V_{out}=G\,V_b\,\frac{x}{d_0}")
        st.latex(r"f_0=\frac{1}{2\pi}\sqrt{\frac{k}{m}},\qquad |H(f)|=\frac{1}{\sqrt{(1-r^2)^2+(2\zeta r)^2}},\; r=\frac{f}{f_0}")
        st.latex(r"a_{n,Brown}=\frac{\sqrt{4k_BT\,\omega_0/(mQ)}}{g},\qquad a_{n,el}=\frac{e_n G}{S_V}")
    with c2:
        fig, df = figs.fig_freqresp(p, f, M(), base=baseline_params())
        ui.chart(fig, "frequency_response", data=df)
        e5 = (sm.freq_response(p, np.array([500.0]))[0] - 1) * 100
        e1 = (sm.freq_response(p, np.array([1000.0]))[0] - 1) * 100
        st.markdown(f"Response error: **{e5:+.2f} %** at 500 Hz · **{e1:+.1f} %** at 1 kHz · resonance peak **×{f['peak']:.2f}**")
    st.markdown("#### Derived quantities of this design")
    ui.table(figs.derived_table(f), "derived_quantities")
    st.markdown("#### Noise budget")
    fig, df = figs.fig_lod_bw(p, f, M())
    ui.chart(fig, "detection_limit_vs_bandwidth", data=df)
    st.markdown("#### Temperature drift")
    fig, df = figs.fig_temperature(p, M())
    ui.chart(fig, "temperature_drift", data=df)
    ui.read(f"electronics dominate the noise (×{f['elec_ug'] / f['brown_ug']:.0f} above the Brownian floor), so the detection "
            "limit grows with √bandwidth. The offset drift is what the tilt and drift checks must compensate.")


def tab_requirements(p, f):
    rows = [(f"<b>{a}</b>", b, c, ui.pill(d)) for a, b, c, d in figs.requirement_rows(p, f)]
    ui.html_table(rows, ["ID", "Requirement", "Current design", "Status"], "requirements")
    ui.read("requirements come from the application: 1× to 10× harmonics of 25–50 Hz machines, the 0.6–1.5 kHz mount-health "
            "band, the ISO 10816-1 Class I boundary of 0.71 mm/s and the pull-in criterion of the MEMS element.")


# ======================================================================================== ACQUISITION
def page_acquisition():
    sb = st.sidebar
    sb.markdown("#### 1 · Machine")
    with sb.expander("Operating point", expanded=True):
        st.slider("Speed [rpm]", 600, 3600, step=30, key="a_rpm")
        st.slider("Unbalance, 1× velocity [mm/s rms]", 0.0, 8.0, step=0.1, key="a_unb")
        st.slider("Machine looseness (0 = none)", 0.0, 1.0, step=0.05, key="a_loose")
        st.slider("Fan blades", 3, 11, key="a_blades")
    sb.markdown("#### 2 · Mount")
    with sb.expander("Mounting", expanded=True):
        st.selectbox("Mount type", list(sg.MOUNT_PRESETS), key="a_mount")
        st.slider("Mount tilt [°]", -20.0, 20.0, step=0.5, key="a_tilt")
    sb.markdown("#### 3 · ADXL345 + ESP32")
    with sb.expander("Acquisition settings", expanded=True):
        st.select_slider("Output data rate [Hz]", [100, 200, 400, 800, 1600, 3200], key="a_odr")
        st.select_slider("Range [±g]", [2, 4, 8, 16], key="a_rng")
        st.select_slider("FFT length N", [512, 1024, 2048, 4096, 8192], key="a_nfft")
        st.slider("FFT averages", 1, 8, key="a_avg")

    ui.banner(KICKER, "Acquisition Lab", "From the machine through the mount and the ADXL345 to the spectrum, the 1× "
              "amplitude and the ISO 10816 severity zone.", tags=("MACHINE MODEL", "MOUNT TRANSFER", "ADXL345 NOISE", "HANN FFT"))
    ui.problem("<b>Measurement problem.</b> The ADXL345 is noisy (≈ 16.5 mg rms at 3200 Hz) while the ISO Class I “good” "
               "boundary at 24.7 Hz is only 11 mg. Broadband RMS cannot resolve it; one line of a 4096-point FFT can. "
               "The mount decides what reaches the sensor above a few hundred hertz.")
    r = figs.compute_acquisition(acq_cfg())
    c = r["cfg"]
    ui.cards([
        dict(label="1× frequency", value=f"{r['f1']:.1f}", unit="Hz", meta=f"{c['rpm']} rpm"),
        dict(label="1× amplitude (x)", value=f"{r['a1_mg']:.2f}", unit="mg rms", meta="power sum around the peak",
             state="ok" if r["a1_mg"] > r["lod"] else "warn"),
        dict(label="Velocity rms 10–1000 Hz", value=f"{r['v']:.2f}", unit="mm/s", meta="ISO 10816-1 zone " + r["zone"],
             state="ok" if r["v"] <= 0.71 else ("warn" if r["v"] <= 4.5 else "bad")),
        dict(label="Line detection limit 3σ", value=f"{r['lod']:.2f}", unit="mg", meta=f"Δf = {r['sp']['df']:.2f} Hz · {r['sp']['averages']} avg"),
        dict(label="Sensor noise (x, y)", value=f"{r['noise_mg']:.1f}", unit="mg rms", meta=f"bandwidth {c['odr'] / 2:.0f} Hz"),
        dict(label="Samples clipped", value=f"{r['clipped']:.1f}", unit="%", meta=f"range ±{c['rng_g']} g",
             state="ok" if r["clipped"] == 0 else "bad"),
        dict(label="Mount-band energy", value=f"{r['mount_band_mg']:.2f}" if np.isfinite(r["mount_band_mg"]) else "—", unit="mg rms",
             meta="0.6–1.5 kHz · input to check A3"),
    ])
    t1, t2, t3, t4 = st.tabs(["Spectrum", "Time signal & gravity", "Mount transfer", "Results table"])
    with t1:
        fig, df = figs.fig_spectrum(r, M())
        ui.chart(fig, "spectrum", data=df)
        ui.read("peaks above the dotted line are resolvable. Unbalance raises the 1× line; machine looseness adds harmonics "
                "and broadband impacts; a loose mount lifts the mount band.")
    with t2:
        fig, df = figs.fig_time(r, M())
        ui.chart(fig, "adxl345_samples", data=df, note="The CSV contains the whole simulated record (all samples, 3 axes).")
        ui.cards([
            dict(label="|g| measured", value=f"{r['g_norm']:.4f}", unit="g", meta="gravity = free reference"),
            dict(label="Tilt from vertical", value=f"{r['tilt']:.2f}", unit="°", meta="mount-check input"),
        ])
    with t3:
        fig, df = figs.fig_mount(c["mount"], c["odr"], M())
        ui.chart(fig, "mount_transmissibility", data=df)
        fm, zm, _, note = sg.MOUNT_PRESETS[c["mount"]]
        ui.read(f"selected: {c['mount']} — mounted resonance {fm:.0f} Hz, ζ = {zm} ({note}). A softer mount moves its resonance "
                "into the measurement band; values are illustrative and are measured on the rig in Milestone 4.")
    with t4:
        ui.table(figs.acq_table(r), "acquisition_results")
    ui.footer()


# ======================================================================================== SENSOR HEALTH
def page_health():
    sb = st.sidebar
    sb.markdown("#### 1 · Data")
    with sb.expander("Simulated training data", expanded=True):
        st.select_slider("Window length [samples]", [32, 64, 128, 256, 512], key="h_window")
        st.slider("Fault severity", 0.3, 2.0, step=0.1, key="h_sev")
        st.slider("Windows per class", 40, 300, step=20, key="h_per")
    sb.markdown("#### 2 · Decision")
    with sb.expander("Gating", expanded=True):
        st.slider("Machine alarm: k of 12 windows", 1, 12, key="h_k",
                  help="A healthy or machine-fault decision must be confirmed by k of the last 12 windows.")
        st.slider("Sensor doubt: k of 4 windows", 0, 4, key="h_ks",
                  help="Report 'check sensor' at once when k of the last 4 windows say sensor/mount fault (0 = off). "
                       "Milestone 3 used 2; Milestone 4 testing showed that 1 is needed for zero false machine alarms.")
    c = health_cfg()
    window, sev = c["window"], c["sev"]

    ui.banner(KICKER, "Sensor-Health Lab", "Inject machine and sensor faults, train the classifier and see whether the "
              "node blocks false machine alarms.", tags=("11 CONDITIONS", "RANDOM FOREST", "ISOLATION FOREST", "ASYMMETRIC GATE"))
    ui.problem("<b>Decision problem.</b> Eleven conditions — healthy, two machine faults and eight sensor/mount faults — are "
               "simulated through the full acquisition chain and cut into windows. A random forest names the condition, an "
               "Isolation Forest trained on healthy data flags anything unusual, and an asymmetric gate decides: "
               "sensor doubt raises <i>check sensor</i> at once and blocks the machine alarm, which itself needs "
               "several windows of confirmation.")
    m = trained(window, sev, c["per"])
    hm = figs.health_metrics(m)
    ui.cards([
        dict(label="Accuracy, 11 classes", value=f"{hm['acc'] * 100:.1f}", unit="%", meta="hold-out windows (30 %)"),
        dict(label="Decision accuracy", value=f"{hm['group_acc'] * 100:.1f}", unit="%", meta="healthy / machine / sensor"),
        dict(label="Macro F1", value=f"{hm['f1']:.3f}", unit="", meta="balanced over all classes (1 = perfect)"),
        dict(label="Isolation Forest — caught", value=f"{hm['if_caught'] * 100:.0f}", unit="%", meta="faulty windows flagged"),
        dict(label="Isolation Forest — false alarms", value=f"{hm['if_fa'] * 100:.1f}", unit="%", meta="healthy windows flagged"),
        dict(label="Window", value=f"{window}", unit="samples", meta=f"{window / 3200 * 1e3:.0f} ms at 3200 Hz"),
    ])
    tabs = st.tabs(["Confusion matrix", "Feature importance", "Isolation Forest", "Gated decision on a demo stream",
                    "Window-length study", "Analyse a recording", "Fault classes"])
    with tabs[0]:
        ui.chart(figs.fig_confusion(hm["cm"], M()), "confusion_matrix",
                 data=pd.DataFrame(hm["cm"], index=hl.CLASSES, columns=hl.CLASSES).reset_index().rename(columns={"index": "true \\ predicted"}))
        ui.table(figs.recall_table(hm["cm"]), "recall_per_condition")
        ui.read("rows are the true condition, columns the prediction; a strong diagonal means correct answers. Errors inside the "
                "same group (e.g. two sensor faults) do not change the alarm decision.")
    with tabs[1]:
        fig, df = figs.fig_importance(m, M())
        ui.chart(fig, "feature_importance", data=df)
        ui.read("g_norm_err and tilt_deg use gravity as a built-in reference: a gain loss shrinks |g|, a moved mount rotates it. "
                "kurtosis and spike_score detect impacts and spikes; flat_frac a stuck output; clip_frac saturation.")
    with tabs[2]:
        fig, df = figs.fig_if_share(m, M())
        ui.chart(fig, "isolation_forest_share", data=df)
        ui.read("the Isolation Forest never sees a fault during training — it learns what healthy windows look like and flags "
                "anything unusual, so it also reacts to fault types nobody simulated. Healthy should be low, faults high.")
    with tabs[3]:
        demo = hl.demo_stream(m, window=window, severity=sev)
        gated = hl.gate(demo["groups_raw"], k=c["k_of_n"], n=12, k_sensor=c["k_sensor"], n_sensor=4)
        dm = figs.demo_metrics(demo, gated, window)
        fig, df = figs.fig_decision(demo["signal"], 3200, window, demo["true"], demo["groups_raw"], gated, M(),
                                    label=f" (machine {c['k_of_n']}/12, sensor {c['k_sensor']}/4)")
        ui.chart(fig, "node_decision_demo", data=df)
        ui.cards([
            dict(label="Per-window agreement", value=f"{dm['raw_agree'] * 100:.1f}", unit="%", meta="raw classifier, every window"),
            dict(label="False machine alarms", value=f"{dm['false_gated']}", unit="windows",
                 meta=f"during sensor/mount faults (raw: {dm['false_raw']})", state="ok" if dm["false_gated"] == 0 else "bad"),
            dict(label="Confirmation delay", value=f"{dm['delay']:.2f}", unit="s", meta=f"mean over {dm['n_changes']} changes"),
            dict(label="Gated agreement", value=f"{dm['gated_agree'] * 100:.1f}", unit="%", meta="lower only because of the delay"),
        ])
        runs = [demo["true"][0]] + [b for a, b in zip(demo["true"][:-1], demo["true"][1:]) if a != b]
        st.caption("Sequence: " + " → ".join(runs) + f" · {dm['n']} windows of {window} samples")
    with tabs[4]:
        tab_window_study(c)
    with tabs[5]:
        tab_upload(m, c)
    with tabs[6]:
        ui.table(figs.FAULT_CLASSES, "fault_classes")
    ui.footer()


@st.cache_data(show_spinner="Training 15 classifiers (5 window lengths × 3 fault severities) — about a minute …")
def window_study(per_class):
    return figs.compute_window_study(per_class)


def tab_window_study(c):
    st.markdown("How long must a window be before the node recognises subtle faults? The study trains the full node for "
                "window lengths of 32–512 samples at fault severities 0.3, 0.6 and 1.0 (same data size as in the sidebar).")
    key = f"ws_done_{c['per']}"
    if not st.session_state.get(key):
        st.button("Run window-length study", icon=":material/play_arrow:", type="primary", key="ws_run",
                  on_click=lambda: st.session_state.__setitem__(key, True))
        ui.read("the study trains 15 classifiers and takes about a minute the first time; the result is kept for this "
                "data size.")
        return
    df = window_study(c["per"])
    ui.chart(figs.fig_window_study(df, M(), chosen=c["window"]), "window_length_study",
             data=df.round(3))
    show = df.rename(columns={"window": "Window (samples)", "severity": "Severity", "accuracy": "Accuracy (%)",
                              "decision_accuracy": "Decision accuracy (%)", "macro_f1": "Macro F1",
                              "if_caught": "Isolation Forest caught (%)", "if_false_alarms": "Isolation Forest false alarms (%)"})
    ui.table(show.round(2), "window_length_study_table", height=570)
    ui.read("short windows react fast but miss subtle faults; past 256 samples (80 ms) the gain is small while the decision "
            "delay keeps growing. The dotted line marks the window chosen in the sidebar.")


@st.cache_data(show_spinner=False)
def _sample_csv() -> bytes:
    return figs.csv_bytes(figs.sample_recording())


def tab_upload(m, c):
    st.markdown("Run the trained node on your own accelerometer log — for example the ADXL345 data logged by the ESP32 on the "
                "fan rig. CSV with columns **time_s, ax_g, ay_g, az_g** (accelerations in g). The first second is taken as the "
                "commissioning baseline for the gravity direction.")
    c1, c2 = st.columns([2, 1])
    with c2:
        st.download_button("Sample recording (CSV)", data=_sample_csv, file_name="sample_adxl345_recording.csv", mime="text/csv",
                           icon=":material/download:", key="dl_sample", on_click="ignore")
        st.select_slider("Sensor range [±g]", [2, 4, 8, 16], key="h_range")
    up = c1.file_uploader("Upload a recording (CSV)", type=["csv"], key="h_upload")
    if up is None:
        ui.read("no file yet — download the sample recording (healthy → loose mount → unbalance), then upload it here to see the "
                "node's decision on it.")
        return
    try:
        df = pd.read_csv(up)
        acc, fs = figs.parse_recording(df)
    except Exception as e:                       # noqa: BLE001
        st.error(f"Could not read the file: {e}")
        return
    if acc.shape[1] < 4 * c["window"]:
        st.error("The recording is too short — it needs at least four analysis windows.")
        return
    if abs(fs - 3200) > 160:
        st.warning(f"The recording is sampled at {fs:.0f} Hz; the classifier was trained at 3200 Hz, so results are indicative only.")
    raw, groups, gated = figs.analyse_recording(m, acc, fs, c["window"], st.session_state.h_range, c["k_of_n"], c["k_sensor"])
    sp = sg.spectrum(acc[0], fs, 4096, max(1, min(4, acc.shape[1] // 4096)))
    v = sg.velocity_rms_mm_s(sp, 10, min(1000, fs / 2))
    share = {g: float(np.mean(gated == g)) for g in ("healthy", "machine fault", hl.SENSOR)}
    ui.cards([
        dict(label="Duration", value=f"{acc.shape[1] / fs:.1f}", unit="s", meta=f"{acc.shape[1]} samples at {fs:.0f} Hz"),
        dict(label="Healthy", value=f"{share['healthy'] * 100:.0f}", unit="% of time", state="ok"),
        dict(label="Machine alarm", value=f"{share['machine fault'] * 100:.0f}", unit="% of time",
             state="warn" if share["machine fault"] > 0 else "ok"),
        dict(label="Check sensor", value=f"{share[hl.SENSOR] * 100:.0f}", unit="% of time", state="bad" if share[hl.SENSOR] > 0 else "ok"),
        dict(label="Velocity rms 10–1000 Hz", value=f"{v:.2f}", unit="mm/s", meta="ISO 10816-1 zone " + sg.iso_zone(v)),
    ])
    fig, dfo = figs.fig_decision(acc[0], fs, c["window"], None, groups, gated, M(), title="Node decision on the uploaded recording")
    dfo.insert(3, "per-window condition", raw)
    ui.chart(fig, "uploaded_recording_decision", data=dfo)


# ======================================================================================== SELF-TEST & DRIFT
def page_selftest():
    sb = st.sidebar
    sb.markdown("#### 1 · Self-test")
    with sb.expander("Electrostatic self-test", expanded=True):
        st.slider("Supply voltage Vs [V]", 2.0, 3.6, step=0.1, key="s_vs")
        st.slider("Gain loss of the sensing element [%]", 0, 60, key="s_loss")
        st.slider("Tolerance vs. commissioning baseline [±%]", 2, 30, key="s_tol")
    sb.markdown("#### 2 · Temperature")
    with sb.expander("Drift", expanded=True):
        st.slider("0-g offset drift [mg/K]", 0.0, 2.0, step=0.05, key="s_tco")
        st.slider("Plant temperature range [°C]", -10, 90, key="s_trange")
        st.checkbox("Temperature-compensate the offset", key="s_comp")

    ui.banner(KICKER, "Self-Test & Drift", "Check A2 verifies the sensing element electrostatically; check A4 tracks the "
              "offset that temperature would otherwise turn into a false tilt.", tags=("CHECK A2", "CHECK A4", "±16 g SELF-TEST", "DRIFT CORRECTION"))
    s = figs.compute_selftest(st_cfg())
    ui.cards([dict(label=f"Self-test Δ{ax}", value=f"{meas:.3f}", unit="g", meta=f"{dev:+.1f} % vs. baseline · {'pass' if ok else 'fail'}",
                   state="ok" if ok else "bad") for ax, meas, dev, ok in s["res"]])
    t1, t2, t3 = st.tabs(["Electrostatic self-test (A2)", "Temperature drift & tilt (A4)", "Drift-correction methods"])
    with t1:
        ui.table(figs.selftest_table(s), "selftest")
        fig, df = figs.fig_selftest(s, M())
        ui.chart(fig, "selftest_vs_gain_loss", data=df)
        lim = s["lim"]
        ui.read(f"limits at 2.5 V are scaled to {s['cfg']['vs']:.1f} V with the datasheet supply factors. Z can reach {lim['z'][1]:.1f} g "
                "plus 1 g of gravity, so the test runs in the ±16 g range; 100 samples per state at 100 Hz give σ(Δ) ≈ 0.41 mg.")
    with t2:
        fig, df = figs.fig_drift(s, M())
        ui.chart(fig, "offset_drift_and_tilt", data=df)
        ui.cards([dict(label="Worst-case offset", value=f"{np.max(np.abs(s['resid'])):.1f}", unit="mg",
                       meta="compensated" if s["cfg"]["comp"] else "not compensated"),
                  dict(label="Worst-case apparent tilt", value=f"{np.max(s['tilt']):.2f}", unit="°",
                       state="ok" if np.max(s["tilt"]) < 2 else "bad", meta="threshold 2°")])
    with t3:
        st.markdown("Which calibration turns the raw output back into acceleration best when the plant temperature changes? "
                    "Data from the sensing-element model of the Sensor Lab over the plant temperature range (cubic spring, "
                    "stiffness temperature coefficient, linear + quadratic offset drift, readout noise).")
        p = current_params()
        dc = drift_correction(tuple(p.as_dict().values()), float(s["cfg"]["t_lo"]), float(s["cfg"]["t_hi"]), float(s["cfg"]["tco"]))
        best = dc["table"].iloc[dc["table"]["RMSE (% of span)"].idxmin()]
        base = dc["table"].iloc[0]
        ui.cards([dict(label="Classical calibration", value=f"{base['RMSE (% of span)']:.3f}", unit="% of span", meta="line at 25 °C, T ignored"),
                  dict(label="Best method", value=f"{best['RMSE (% of span)']:.3f}", unit="% of span", meta=best["Method"], state="ok"),
                  dict(label="Improvement", value=f"{base['RMSE (% of span)'] / best['RMSE (% of span)']:.1f}", unit="×",
                       meta="error reduction")])
        ui.chart(figs.fig_drift_correction(dc, M()), "drift_correction_methods", data=dc["table"])
        ui.table(dc["table"], "drift_correction_table")
        ui.read("a model that also takes temperature removes the drift; the nonlinear models additionally remove the cubic spring "
                "nonlinearity. For the node's health checks only the offset matters, so the on-board temperature sensor plus a "
                "simple temperature model is enough.")
    ui.footer()


# ======================================================================================== PROTOTYPE & TESTING (M4)
@st.cache_resource(show_spinner=False)
def _m4_store():
    """Shared by all sessions: the tests run once per server, with a progress bar for whoever triggers them."""
    import threading
    return {"lock": threading.Lock()}


def m4_results():
    store = _m4_store()
    if "res" not in store:
        slot = st.empty()
        with store["lock"]:
            if "res" not in store:
                store["res"] = va.run_all(trained, progress=lambda f, msg: slot.progress(
                    min(f, 1.0), text=f"Running the Milestone 4 tests — {msg}"))
        slot.empty()
    return store["res"]


def page_testing():
    ui.banner(KICKER, "Prototype & Testing",
              "Milestone 4 — a validated simulation of the self-validating vibration node: the node demonstrated on a plant "
              "sequence, every model tested against theory, the ADXL345 datasheet, ISO 10816-1, the Milestone 3 requirements "
              "and a bench recording of the real hardware, and the data sheet that follows from the tests.",
              tags=("VALIDATED SIMULATION", "DEMONSTRATION", "TEST RESULTS", "DATA SHEET"))
    res = m4_results()
    df = res["table"]
    sm_ = va.summary(res)
    b = res["bench"]
    ui.cards([
        dict(label="Tests passed", value=f"{sm_['n_pass']} / {sm_['n_tests']}", unit="",
             meta="the one failure (R7 with the M3 gate) led to the M4 gate", state="ok"),
        dict(label="Requirements R1–R8", value=f"{len(sm_['req_met'])} / {len(sm_['req_ids'])}", unit="met",
             meta="with the M4 gate · R5 on an assumed range", state="ok" if sm_["req_met"] == sm_["req_ids"] else "bad"),
        dict(label="False machine alarms", value=f"{sm_['fa_m4']}", unit=f"of {sm_['n_sens']} windows",
             meta=f"sensor/mount faults · conventional node: {sm_['fa_conv']}", state="ok" if sm_["fa_m4"] == 0 else "bad"),
        dict(label="Model vs theory", value=f"{float(res['ode']['max_dev']):.3f}", unit="% max.",
             meta="time-domain gain vs closed form, 20 Hz–5 kHz", state="ok"),
        dict(label="Real hardware: lost samples", value=f"{b['fifo_full'] + b['bad_frames']}" if b else "—",
             unit=f"of {b['n']}" if b else "", meta=f"bench, {b['fs']:.1f} Hz measured, fan {b['rpm']:.0f} rpm" if b else
             "no bench file", state="ok"),
        dict(label="1× detection limit", value=f"{res['ln']['lod_sim']:.2f}", unit="mg",
             meta=f"simulated · measured ≤ {max(b['lod'].values()):.1f} mg · R2 ≤ 11.2 mg" if b else "R2 ≤ 11.2 mg", state="ok"),
    ], cols=3)
    tabs = st.tabs(["Demonstration", "Test procedure", "Results", "Plots", "Bench measurement", "Data sheet", "Discussion & limits",
                    "Downloads"])

    with tabs[0]:
        cv = res["demo"]
        st.markdown("#### The problem, replayed")
        st.markdown("A fan line runs **healthy**, develops **unbalance**, then the sensor's **mount comes loose** while the "
                    "machine is fine, is re-mounted (**healthy**), the sensing element **loses gain**, and finally the machine "
                    "develops **looseness**. Two nodes watch the same signal: a conventional node that alarms on vibration level, "
                    "and our node with the health layer and the decision gate.")
        fig, d = fv.fig_demo(cv, M())
        ui.chart(fig, "m4_demonstration", data=d)
        c, o = cv["conventional"], cv["ours"]
        ui.cards([
            dict(label="Conventional node — false machine alarm", value=f"{c['false_alarm']}", unit=f"of {cv['n_sensor']} windows",
                 meta=f"{c['false_alarm'] * cv['win_s']:.2f} s of alarm caused by the sensor", state="bad" if c["false_alarm"] else "ok"),
            dict(label="Our node — false machine alarm", value=f"{o['false_alarm']}", unit=f"of {cv['n_sensor']} windows",
                 meta="sensor or mount fault never reported as a machine fault", state="ok" if o["false_alarm"] == 0 else "bad"),
            dict(label="Our node — check sensor during sensor faults", value=f"{o['check_sensor'] / cv['n_sensor'] * 100:.0f}",
                 unit="%", meta="conventional node: 0 % (it cannot)", state="ok"),
            dict(label="Machine faults shown as alarms", value=f"{o['machine_detect'] / cv['n_machine'] * 100:.0f}", unit="%",
                 meta=f"conventional {c['machine_detect'] / cv['n_machine'] * 100:.0f} % · the rest is the 7-of-12 confirmation"),
        ])
        st.markdown("#### How the node addresses the problem")
        ui.boxes([("SEPARATE", "Two kinds of fault", "Eleven conditions are told apart; any sensor or mount fault becomes "
                   "“check sensor”, never “machine alarm”."),
                  ("REFERENCE", "Gravity built in", "The DC response measures |g| and the tilt; a gain loss or a moved mount "
                   "shows up without any extra hardware."),
                  ("GATE", "Asymmetric decision", "Sensor doubt (1 of 4 windows) wins at once; a machine alarm needs 7 of 12 "
                   "windows, so single wrong windows cannot stop a line."),
                  ("VERIFY", "Self-test and baseline", "The electrostatic self-test and the commissioning baseline catch a gain "
                   "loss long before the datasheet limits do.")])
        ui.read("the green band is the true condition, the coloured line what each node reports. Red crosses mark windows in which "
                "the conventional node reports a machine fault although the machine is fine and the sensor is not. Run other "
                "severities and gate settings live in the Sensor-Health Lab.")

    with tabs[1]:
        st.markdown("#### Test procedure")
        st.markdown("All tests run at the final design point of Milestone 3 (Table 6). Each simulated result is compared with "
                    "something the simulation does not contain — an independent numerical method, a datasheet value, the ISO "
                    "standard, a Milestone 3 requirement or a measurement on the real hardware. The pass criteria were fixed "
                    "before the tests were run; nothing was tuned to pass.")
        ui.table(va.test_plan(), "m4_test_plan")
        st.markdown("#### Input conditions")
        ui.table(pd.DataFrame([
            ("Sensing element", "m = 1 mg, k = 100 N/m, ζ = 0.7, d0 = 2 µm, Vb = 2.5 V, G = 2.5, e_n = 12 µV/√Hz, β = 2, ±4 g, 25 °C"),
            ("Acquisition", "ADXL345 ±8 g full resolution, 3200 Hz, SPI + FIFO, FFT N = 4096, Hann, 4 averages, 10–1000 Hz velocity"),
            ("Machine", "1× tone 0.5–6 mm/s at 1638 rpm (measured fan speed); 0.71 mm/s at 24.7 Hz for R2; 8 mm/s at 3000 rpm for R3"),
            ("Health layer", "256-sample windows, 120 windows per condition, 30 % hold-out, severity 0.3 and 1.0, "
                             "10 plant sequences per severity"),
            ("Bench", "ADXL345 + ESP32 (FW 2), Cooler Master 120 mm fan at 100 % PWM, 10 s at 3200 Hz, sensor on the breadboard "
                      "(not yet mounted)"),
        ], columns=["Block", "Conditions"]), "m4_input_conditions")

    with tabs[2]:
        st.markdown("#### Results against theory, datasheet, standard, requirements and measurement")
        for grp, title in (("Theory", "Simulation vs closed-form theory"), ("Datasheet", "Simulation vs ADXL345 datasheet"),
                           ("Standard", "Simulation vs ISO 10816-1"), ("Requirement", "Milestone 3 requirements R1–R8"),
                           ("Measured", "Real hardware on the bench")):
            part = df[df.Group == grp]
            if len(part):
                st.markdown(f"##### {title}")
                ui.html_table(fv.results_html(part, ui.pill), ["ID", "Test", "Conditions", "Compared with", "Predicted / target",
                                                               "Result", "Error", "Verdict"], f"m4_results_{grp.lower()}")
        ui.read("<b>Predicted</b> is the value from theory, the datasheet, the standard or the requirement; <b>Result</b> is what "
                "the simulation (or, for M1–M2, the real hardware) produced under the listed conditions.")

    with tabs[3]:
        fig, d = fv.fig_freq(res["ode"], M())
        ui.chart(fig, "m4_frequency_response", data=d)
        ui.read("the circles come from integrating the equation of motion in time, the line from the closed-form transfer "
                "function. They agree within 0.004 %, so the bandwidth and flatness behind R1 are not an artefact of the formula.")
        fig, d = fv.fig_brownian(res["br"], M())
        ui.chart(fig, "m4_brownian_noise", data=d)
        ui.read("a damped spring-mass kicked by thermal force noise (Langevin equation) produces the flat equivalent "
                "acceleration noise that the closed-form Brownian floor predicts; it is 60 times below the electronic noise.")
        fig, d = fv.fig_adxl(res["nz"], M())
        ui.chart(fig, "m4_adxl345_noise", data=d)
        fig, d = fv.fig_iso(res["iso_sweep"], res["iso"], res["vn"], M())
        ui.chart(fig, "m4_iso_velocity", data=d)
        ui.read("above about 1 mm/s the node reads the injected velocity; below, the sensor noise adds "
                f"{res['vn']:.2f} mm/s in quadrature — exactly the predicted curve. Zones are shaded.")
        fig, d = fv.fig_gates(res["gates"], M())
        ui.chart(fig, "m4_false_alarms", data=d)
        ui.table(res["gates"].round(1), "m4_gate_study")

    with tabs[4]:
        if not b:
            st.info("No bench recording found.")
        else:
            st.markdown("#### Real ADXL345 + ESP32 next to the fan")
            st.markdown(f"Recorded {b['started'].replace('T', ' ')} with the logger of the node firmware: fan at {b['pwm']} % PWM, "
                        f"{b['n']} samples in {b['duration']:.2f} s. The sensor was still on the breadboard, so this recording "
                        "verifies the data path and bounds the noise floor; the mount checks and the speed from the 1× line "
                        "need the sensor screwed to the fan.")
            fig, d = fv.fig_bench(b, M())
            ui.chart(fig, "m4_bench_spectrum", data=d)
            ui.table(pd.DataFrame([
                ("Samples / duration", f"{b['n']} / {b['duration']:.2f} s", "—", "Measured"),
                ("Sample rate", f"{b['fs']:.1f} Hz", "3200 Hz nominal", "Measured"),
                ("FIFO overflows / bad frames", f"{b['fifo_full']} / {b['bad_frames']}", "0 / 0", "Measured"),
                ("Fan speed (tachometer)", f"{b['rpm']:.0f} rpm = {b['f_tach']:.2f} Hz", "1000–3000 rpm assumed in M3", "Measured"),
                ("Fan 1× line in the spectrum", f"not resolved: {b['peak_ratio']:.1f}× local spectrum, "
                 f"{b['a1_rms']:.2f} mg < 3σ {b['lod_xy']:.2f} mg", "must stand above the 3σ line limit", "Measured"),
                ("3σ line limit x / y / z", " / ".join(f"{b['lod'][a]:.2f}" for a in "xyz") + " mg",
                 " / ".join(f"{b['model_lod'][a]:.2f}" for a in "xyz") + " mg model; R2 ≤ 11.2 mg", "Measured"),
                ("Mean gravity |g|", f"{b['g_norm']:.3f} g", "1.000 g after offset calibration (not yet done)", "Measured"),
            ], columns=["Quantity", "Measured", "Compared with", "Basis"]), "m4_bench_values")
            ui.read("no sample was lost in 10 s at the full output data rate, so the real SPI + FIFO chain keeps up. "
                    "The fan's 1× (green line) is not visible because the sensor was not on the fan; the noise floor (orange) "
                    "is already well below the R2 target (red) and is an upper bound, since the breadboard moves with the fan.")

    with tabs[5]:
        st.markdown("#### Data sheet — self-validating vibration node")
        st.markdown(" ".join(ui.basis(t) for t in ("Measured", "Simulated", "Assumed", "Datasheet")) +
                    "&nbsp; <b>Measured</b>: bench recording of our hardware · <b>Simulated</b>: this application, validated "
                    "by the tests · <b>Assumed</b>: not yet verified · <b>Datasheet</b>: ADXL345 / ESP32 values taken as given.",
                    unsafe_allow_html=True)
        ds = va.datasheet(res)
        import html as _h
        rows = [(f"<b>{_h.escape(r.Section)}</b>", _h.escape(r.Parameter), _h.escape(r.Value), _h.escape(r.Condition),
                 ui.basis(r.Basis), _h.escape(r.Test)) for r in ds.itertuples()]
        ui.html_table(rows, ["Block", "Parameter", "Value", "Condition", "Basis", "Test"], "m4_datasheet")

    with tabs[6]:
        st.markdown("#### Does the node meet its requirements?")
        st.markdown(f"With the M4 decision gate all requirements are met in simulation (**{len(sm_['req_met'])} of "
                    f"{len(sm_['req_ids'])}**). R5 is met only on the assumed 10–70 °C range with the model's own drift law. "
                    f"R2 is also met on the real sensor ({max(b['lod'].values()):.1f} mg ≤ 11.2 mg, bench upper bound)." if b else "")
        st.markdown("#### Discrepancies and limitations")
        for t, x in va.limitations(res):
            st.markdown(f"**{t}.** {x}")

    with tabs[7]:
        st.markdown("#### Test results and data sheet")
        c1, c2, c3 = st.columns(3)
        c1.download_button("M4 test report (HTML)", type="primary", icon=":material/description:", width="stretch",
                           data=lambda: report.build_m4(res).encode("utf-8"), file_name="vibration_node_M4_test_report.html",
                           mime="text/html", key="dl_m4_report", on_click="ignore")
        c2.download_button("Test results (CSV)", icon=":material/table_view:", width="stretch", data=figs.csv_bytes(df),
                           file_name="vibration_node_M4_test_results.csv", mime="text/csv", key="dl_m4_csv", on_click="ignore")
        c3.download_button("All test data (ZIP)", icon=":material/folder_zip:", width="stretch", data=lambda: report.m4_bundle(res),
                           file_name="vibration_node_M4_test_data.zip", mime="application/zip", key="dl_m4_zip", on_click="ignore")
        st.caption("The report holds the demonstration, the procedure, every result with its plot, the data sheet and the "
                   "limitations; open it in a browser and use Print / save as PDF for a PDF copy. The ZIP holds every table and "
                   "the data behind every plot, plus the raw bench recording.")
    ui.footer()


# ======================================================================================== REPORT & EXPORT
def page_report():
    ui.banner(KICKER, "Report & Export", "Download a complete design report and every data set behind the charts, built from the "
              "settings you chose in the labs.", tags=("HTML REPORT", "ZIP OF CSV", "PNG PER CHART", "PRINT TO PDF"))
    p = current_params()
    st.markdown("#### What goes into the report")
    st.multiselect("Sections", report.SECTIONS, key="r_sections")
    c = health_cfg()
    a = acq_cfg()
    s = st_cfg()
    summary = pd.DataFrame([
        ("Sensing element", f"m = {p.m_mg:g} mg · k = {p.k:g} N/m · ζ = {p.zeta:g} · d0 = {p.d0_um:g} µm · e_n = {p.en_uv:g} µV/√Hz · "
                            f"{p.a_min:g}…{p.a_max:g} g · {p.bw_hz:g} Hz"),
        ("Acquisition", f"{a['rpm']} rpm · unbalance {a['unb']} mm/s · looseness {a['loose']} · {a['mount']} · {a['odr']} Hz · "
                        f"±{a['rng_g']} g · N = {a['nfft']} × {a['avg']}"),
        ("Sensor health", f"window {c['window']} · severity {c['sev']} · {c['per']} windows/class · gate {c['k_of_n']}/12, "
                          f"sensor {c['k_sensor']}/4"),
        ("Self-test & drift", f"Vs = {s['vs']} V · gain loss {s['loss']} % · tolerance ±{s['tol']} % · drift {s['tco']} mg/K · "
                              f"{s['t_lo']}–{s['t_hi']} °C · compensation {'on' if s['comp'] else 'off'}"),
    ], columns=["Lab", "Settings used (change them on the lab pages)"])
    ui.table(summary, "report_settings")
    secs = st.session_state.r_sections
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Design report (HTML)", type="primary", icon=":material/description:", width="stretch", key="dl_report", on_click="ignore",
                           data=lambda: report.build(p, a, c, s, secs, trained).encode("utf-8"),
                           file_name="vibration_node_design_report.html", mime="text/html", disabled=not secs)
        st.caption("Interactive charts and tables. Open it in a browser and use **Print / save as PDF** for a PDF copy.")
    with c2:
        st.download_button("All data (ZIP of CSV files)", icon=":material/folder_zip:", width="stretch", key="dl_zip", on_click="ignore",
                           data=lambda: report.data_bundle(p, a, c, s, trained), file_name="vibration_node_data.zip",
                           mime="application/zip")
        st.caption("Parameters, figures of merit, calibration readings, sweeps, spectrum, raw ADXL345 samples, "
                   "confusion matrix, self-test and drift data.")
    st.markdown("#### Export on every page")
    ui.read("each chart has an <b>Export</b> menu below it (interactive HTML and the plotted data as CSV) and a camera icon in its "
            "toolbar for a PNG; each table has a <b>Table (CSV)</b> button and a download icon in its toolbar.")
    ui.footer()


# ======================================================================================== THEORY
def page_theory():
    ui.banner(KICKER, "Theory & References", "Equations behind every page, standards and datasheet values used, and sources.",
              tags=("SENSING ELEMENT", "ACQUISITION", "ISO 10816-1", "SOURCES"))
    st.markdown("#### Sensing element")
    st.latex(r"m\,a = k\,x\Big(1+\beta\,\frac{x^2}{d_0^2}\Big)\quad\Rightarrow\quad S \approx \frac{G\,V_b\,m\,g}{k\,d_0}"
             r"\;\propto\;\frac{1}{\omega_0^2}\qquad\Rightarrow\qquad S\cdot f_0^2 = \text{const.}")
    st.latex(r"\sigma_V=\sqrt{(e_nG)^2+(a_{n,Brown}S_V)^2}\,\sqrt{B},\qquad LOD = 3\,\sigma_V/S")
    st.markdown("#### Acquisition")
    st.latex(r"\sigma_{ADXL345}(ODR)=0.75\,\mathrm{LSB}\sqrt{ODR/100\,\mathrm{Hz}}\times3.9\,\mathrm{mg/LSB},\qquad"
             r"\sigma_{line}=\sigma\sqrt{\frac{ENBW}{ODR/2}},\; ENBW_{Hann}=1.5\,\frac{ODR}{N}")
    st.latex(r"T_{mount}(f)=\frac{1+j2\zeta_m r}{1-r^2+j2\zeta_m r},\; r=f/f_m;\qquad a_{rms}=2\pi f\,v_{rms}")
    zones = pd.DataFrame([["A — good", "≤ 0.71"], ["B — satisfactory", "0.71 – 1.8"], ["C — unsatisfactory", "1.8 – 4.5"],
                          ["D — unacceptable", "> 4.5"]], columns=["ISO 10816-1 Class I zone", "Velocity rms 10–1000 Hz [mm/s]"])
    ui.table(zones, "iso_10816_zones")
    st.markdown("#### Sensor health")
    st.markdown("Window features: standard deviation, kurtosis, crest factor, skewness, lag-1 correlation, flat-line and clipped "
                "fractions, 600–1500 Hz energy ratio, gravity-norm error, tilt, DC shift, cross-axis correlation, spike score. "
                "Random forest (150 trees) for the condition; Isolation Forest (200 trees) trained on healthy windows only; "
                "asymmetric decision gate (sensor doubt k of 4, machine alarm k of 12).")
    st.markdown("#### References")
    st.markdown("""
1. Analog Devices, *ADXL345 3-axis digital accelerometer*, datasheet Rev. G; *AN-1077 ADXL345 quick start guide*.
2. ISO 10816-1:1995 Annex B / ISO 20816-1:2016, *Mechanical vibration — evaluation of machine vibration*.
3. R. B. Randall, *Vibration-based Condition Monitoring*, Wiley, 2011.
4. D. A. Corelli, *How sensor mounting affects measurements*, PCB Piezotronics WPL_68.
5. G. Heinzel, A. Rüdiger, R. Schilling, *Spectrum and spectral density estimation by the DFT*, MPI, 2002.
6. G. Jombo, E. Zhang, N. Lu, *Sensor fault detection and diagnosis: methods and challenges*, IFAC SAFEPROCESS 2024.
7. F. T. Liu, K. M. Ting, Z.-H. Zhou, *Isolation forest*, IEEE ICDM 2008; L. Breiman, *Random forests*, Machine Learning 45, 2001.
8. ARAtronics Research Center, *Sensor Lab Studio*, GUC — course tool whose sensing-element model this lab follows.
""")
    ui.footer()


# ======================================================================================== NAVIGATION
PG_HOME = st.Page(page_home, title="Home", icon=":material/home:", default=True)
PG_SENSOR = st.Page(page_sensor, title="Sensor Lab", icon=":material/sensors:", url_path="sensor_lab")
PG_ACQ = st.Page(page_acquisition, title="Acquisition Lab", icon=":material/graphic_eq:", url_path="acquisition_lab")
PG_HEALTH = st.Page(page_health, title="Sensor-Health Lab", icon=":material/health_and_safety:", url_path="health_lab")
PG_SELF = st.Page(page_selftest, title="Self-Test & Drift", icon=":material/thermostat:", url_path="self_test")
PG_TEST = st.Page(page_testing, title="Prototype & Testing", icon=":material/fact_check:", url_path="testing")
PG_REPORT = st.Page(page_report, title="Report & Export", icon=":material/download:", url_path="report")
PG_THEORY = st.Page(page_theory, title="Theory & References", icon=":material/menu_book:", url_path="theory")

nav = st.navigation([PG_HOME, PG_SENSOR, PG_ACQ, PG_HEALTH, PG_SELF, PG_TEST, PG_REPORT, PG_THEORY])
st.sidebar.toggle("Dark mode", key="dark", on_change=ui.on_theme_toggle,
                  help="Switches the whole app between the light and the dark theme.")
st.sidebar.toggle("Student mode (show explanations)", key="student_mode")
st.sidebar.divider()
nav.run()
ui.theme_sync()

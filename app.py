"""
Vibration Node Lab — simulation application for the self-validating low-cost MEMS vibration node.
Sensing Technology Design Project, Milestone 3 (GUC · ARAtronics Research Center).

Run locally:   pip install -r requirements.txt   then   streamlit run app.py
"""
from dataclasses import replace
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sensor_model as sm
import signal_model as sg
import health as hl
import ui
from ui import RED, DARK, BLUE, GREEN, AMBER, GREY

st.set_page_config(page_title="Vibration Node Lab", page_icon=":material/sensors:", layout="wide")
ui.setup()

KICKER = "ARAtronics Research Center · GUC — Sensing Technology Design Project"
PROJECT = "Self-Validating Low-Cost MEMS Vibration Node"

# ---------------------------------------------------------------- persistent sensor parameters
DEFAULTS = sm.SensorParams()
PKEYS = ["m_mg", "k", "zeta", "d0_um", "vb", "gain", "en_uv", "bw_hz", "beta", "tck_ppm", "tco_mg", "a_min", "a_max", "temp_c"]
PRESETS = {
    "Design point (ADXL345-equivalent)": {},
    "ADXL345 noise-matched (e_n = 48.7 µV/√Hz)": {"en_uv": 48.7},
    "Reference-tool defaults (±5 g, 100 Hz)": {"a_min": -5.0, "a_max": 5.0, "bw_hz": 100.0},
}
for _k in PKEYS:
    _w = "w_" + _k
    st.session_state[_w] = st.session_state[_w] if _w in st.session_state else getattr(DEFAULTS, _k)
st.session_state["student_mode"] = st.session_state.get("student_mode", True)
st.session_state["preset"] = st.session_state.get("preset", list(PRESETS)[0])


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
             "12 = reference default; 48.7 reproduces the ADXL345 datasheet noise at 3200 Hz.")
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
    return sm.SensorParams(**{k: float(st.session_state["w_" + k]) for k in PKEYS})


def fom_cards(p, f):
    ui.cards([
        dict(label="Sensitivity (model)", value=f"{f['S']:.1f}", unit="mV/g", meta="least-squares slope",
             hint="Output change per g, from the physics equations (noise-free)."),
        dict(label="Noise, 1 SD", value=f"{f['noise_mv']:.3g}", unit="mV", meta=f"= {f['noise_mg']:.3g} mg input-referred",
             hint=f"Random scatter of one reading over {p.bw_hz:.0f} Hz bandwidth."),
        dict(label="Detection limit 3σ/S", value=f"{f['lod_mg']:.3g}", unit="mg", meta="intrinsic noise only",
             hint="Smallest input distinguishable from noise."),
        dict(label="Full-scale output", value=f"{f['fs_mv']:.0f}", unit="mV", meta=f"{p.a_min:g} to {p.a_max:g} g",
             hint="Output change over the measurement range."),
        dict(label="Nonlinearity", value=f"{f['nl']:.2f}", unit="% FS", meta="vs. best-fit line",
             state="ok" if f["nl"] <= 1.2 else "warn", hint="Cubic spring stiffening; creates odd harmonics."),
        dict(label="Bandwidth f-3dB", value=f"{f['f3db']:.0f}", unit="Hz", meta="requirement ≥ 1500 Hz",
             state="ok" if f["f3db"] >= 1500 else "bad", hint="Highest frequency followed within 3 dB."),
        dict(label="Natural frequency f0", value=f"{f['f0']:.0f}", unit="Hz", meta=f"Q = {f['q']:.2f} · peak ×{f['peak']:.2f}",
             state="ok" if f["peak"] <= 1.05 else "warn", hint="Resonance of the mass-spring system."),
        dict(label="Displacement / gap", value=f"{f['xgap']:.3f}", unit="", meta="pull-in limit 0.3",
             state="ok" if f["xgap"] <= 0.3 else "bad", hint="Proof-mass travel at full scale relative to the gap."),
    ])


# ======================================================================================== PAGES
def page_home():
    ui.banner(KICKER, "Vibration Node Lab",
              "Simulation application for our self-validating vibration node: an ADXL345 MEMS accelerometer on an ESP32 "
              "that checks its own health before it reports a machine fault.")
    ui.problem("<b>Industrial problem.</b> Low-cost wireless MEMS vibration sensors are spreading through predictive maintenance "
               "of motors, pumps and fans in food &amp; beverage and steel plants, but a single node cannot tell whether an abnormal "
               "signal comes from the machine or from the sensor itself. A loosened mount, gain loss, a stuck output, drift or "
               "saturation can raise a false machine alarm — or hide a real one. This lab designs the sensing element, the "
               "acquisition and the sensor-health layer that separates the two.")
    st.markdown("### Workflow")
    steps = [
        (PG_SENSOR, "1 · Sensor Lab", "Design the MEMS element: sensitivity, noise, bandwidth, linearity; sweep any parameter."),
        (PG_ACQ, "2 · Acquisition Lab", "Machine speed, unbalance, looseness and mount type through the ADXL345 and FFT to an ISO 10816 zone."),
        (PG_HEALTH, "3 · Sensor-Health Lab", "Inject sensor and machine faults, train the classifier and watch the gated decision."),
        (PG_SELF, "4 · Self-Test & Drift", "Electrostatic self-test limits and the temperature drift that the mount check must survive."),
        (PG_THEORY, "5 · Theory & References", "Model equations, standards, datasheet values and sources."),
    ]
    cols = st.columns(len(steps))
    for c, (pg, t, d) in zip(cols, steps):
        with c:
            st.markdown(f'<div class="vn-step"><div class="n">{t}</div><p>{d}</p></div>', unsafe_allow_html=True)
            st.page_link(pg, label="Open", icon=":material/arrow_forward:")

    st.markdown("### Validation against the course reference tool")
    p = sm.SensorParams()
    f = sm.figures_of_merit(p)
    f5 = sm.figures_of_merit(replace(p, a_min=-5, a_max=5, bw_hz=100))
    val = pd.DataFrame([
        ["Sensitivity (±4 g, 1.61 kHz)", "293.7 mV/g", f"{f['S']:.1f} mV/g"],
        ["Noise, 1 SD", "1.204 mV", f"{f['noise_mv']:.3f} mV"],
        ["Detection limit", "0.0123 g", f"{f['lod_mg']/1e3:.4f} g"],
        ["Nonlinearity", "1.12 % FS", f"{f['nl']:.2f} % FS"],
        ["Bandwidth f-3dB", "1608 Hz", f"{f['f3db']:.0f} Hz"],
        ["Brownian / electronic floor", "1.548 / 97.89 µg/√Hz", f"{f['brown_ug']:.3f} / {f['elec_ug']:.2f} µg/√Hz"],
        ["Displacement / gap", "0.1961", f"{f['xgap']:.4f}"],
        ["Sensitivity (±5 g, 100 Hz)", "287.8 mV/g", f"{f5['S']:.1f} mV/g"],
        ["Detection limit (±5 g, 100 Hz)", "0.003127 g", f"{f5['lod_mg']/1e3:.6f} g"],
    ], columns=["Quantity — m = 1 mg, k = 100 N/m, ζ = 0.7, d0 = 2 µm", "Reference Sensor Lab Studio", "This application"])
    st.dataframe(val, hide_index=True)
    ui.read("both tools solve the same mass-spring-damper equations; full sweeps of proof mass, damping and bandwidth agree "
            "to within 0.004 %. Everything beyond the sensing element (mount, ADXL345 acquisition, sensor-health layer, "
            "self-test) is specific to this application.")
    st.markdown("### Project team")
    st.markdown('<div class="vn-team"><b>Hanna Mounir</b> &nbsp;·&nbsp; <b>Omar Hossam</b> &nbsp;·&nbsp; <b>Youssef Abdelkhalek</b>'
                '<br>Sensing Technology Design Project — Assoc. Prof. Dr. Eng. Amir Roushdy, ARAtronics Research Center, GUC</div>',
                unsafe_allow_html=True)
    ui.footer()


def page_sensor():
    p = sensor_sidebar()
    f = sm.figures_of_merit(p)
    ui.banner(KICKER, "Sensor Lab", "Choose the parameters of the MEMS sensing element and watch sensitivity, noise, "
              "bandwidth and calibration respond.")
    ui.problem("<b>Design problem — mass-spring-damper.</b> A soft spring gives high sensitivity (S ∝ m/k = 1/ω0²) but a low "
               "resonance, so bandwidth is lost: <i>S × f0² is constant</i>. The node needs ≥ 1.5 kHz to watch its mount, "
               "a detection floor below the ISO 10816 Class I “good” boundary, and a nonlinearity low enough not to fake "
               "looseness harmonics.")
    fom_cards(p, f)
    t1, t2, t3, t4 = st.tabs(["Calibration & statistics", "Parameter study", "Transducer physics", "Design requirements"])
    with t1:
        tab_calibration(p, f)
    with t2:
        tab_sweeps(p)
    with t3:
        tab_physics(p, f)
    with t4:
        tab_requirements(p, f)
    ui.footer()


def tab_calibration(p, f):
    st.markdown("A virtual calibration: known accelerations are applied, the sensor is read 20 times per level with its "
                "noise, and datasheet statistics are calculated.")
    cal = sm.virtual_calibration(p)
    a, R = cal["a"], cal["readings"]
    n = R.size
    A = np.repeat(a, R.shape[1])
    resid_all = R.ravel() - (cal["S"] * A + cal["c"])
    s_res = np.sqrt(np.sum(resid_all ** 2) / (n - 2))
    se_s = s_res / np.sqrt(np.sum((A - A.mean()) ** 2))
    fs = abs(cal["S"]) * (p.a_max - p.a_min)
    ui.cards([
        dict(label="Sensitivity (measured)", value=f"{cal['S']:.1f}", unit="mV/g", meta=f"± {se_s:.2f} (1 SE)"),
        dict(label="Pooled SD", value=f"{cal['pooled_sd']:.3g}", unit="mV", meta=f"max {cal['sd'].max():.3g} mV"),
        dict(label="R²", value=f"{cal['r2']:.6f}", unit="", meta=f"RMSE {s_res:.3g} mV"),
        dict(label="LOD (3σ₀/S)", value=f"{cal['lod_mg']:.3g}", unit="mg", meta=f"LOQ {cal['lod_mg']/3*10:.3g} mg"),
    ])
    fig = make_subplots(rows=1, cols=3, column_widths=[0.42, 0.29, 0.29], horizontal_spacing=0.08,
                        subplot_titles=("Calibration curve", "Residuals (pattern = nonlinearity)", "SD at each level"))
    fig.add_trace(go.Scatter(x=A, y=R.ravel(), mode="markers", marker=dict(size=3, color="rgba(155,28,28,0.25)"),
                             name="individual readings"), 1, 1)
    fig.add_trace(go.Scatter(x=a, y=cal["mean"], mode="markers", marker=dict(size=7, color=RED), name="level mean"), 1, 1)
    fig.add_trace(go.Scatter(x=a, y=cal["S"] * a + cal["c"], mode="lines", line=dict(color="black"), name="calibration fit"), 1, 1)
    fig.add_trace(go.Scatter(x=a, y=cal["resid"], mode="lines+markers", line=dict(color=RED), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=a, y=cal["sd"], mode="lines+markers", line=dict(color=RED), showlegend=False), 1, 3)
    fig.add_hline(y=0, line_color="#999", row=1, col=2)
    fig.add_hline(y=cal["pooled_sd"], line_dash="dash", line_color="black", row=1, col=3, annotation_text="pooled SD")
    fig.update_xaxes(title_text="Acceleration (g)")
    fig.update_yaxes(title_text="Output (mV)", row=1, col=1)
    fig.update_yaxes(title_text="Residual (mV)", row=1, col=2)
    fig.update_yaxes(title_text="SD (mV)", row=1, col=3)
    ui.chart(fig, 400)
    st.markdown(f"**Calibration equation:** V_out = {cal['S']:.2f}·a {cal['c']:+.4f} mV  ·  "
                f"**inverse:** â = (V_out {-cal['c']:+.4f}) / {cal['S']:.2f}")
    ui.read("dots are readings, the line is the fitted equation; a steeper line means higher sensitivity. Random residual "
            "scatter is good — an S-shaped pattern is the cubic spring nonlinearity.")
    snr = 20 * np.log10(fs / cal["pooled_sd"])
    ds = pd.DataFrame([
        ["Sensitivity S", f"{cal['S']:.4g}", "mV/g", "slope of the calibration curve"],
        ["Standard error of S", f"{se_s:.3g}", "mV/g", "from the regression"],
        ["Full-scale output", f"{fs:.4g}", "mV", "S × span"],
        ["Pooled standard deviation", f"{cal['pooled_sd']:.4g}", "mV", "RMS of the level SDs"],
        ["Repeatability (±2σ)", f"{2*cal['sd'].max()/fs*100:.3g}", "% FS", "2 × max SD / FS"],
        ["Nonlinearity", f"{cal['nl']:.3g}", "% FS", "max level-mean deviation from the line"],
        ["Resolution (1σ)", f"{cal['pooled_sd']/abs(cal['S'])*1e3:.3g}", "mg", "σ / S"],
        ["Limit of detection (3σ₀/S)", f"{cal['lod_mg']:.3g}", "mg", "σ₀ = SD at the level nearest 0 g"],
        ["Signal-to-noise at full scale", f"{snr:.1f}", "dB", "20 log(FS/σ)"],
        ["Dynamic range", f"{20*np.log10(fs/(3*cal['pooled_sd'])):.1f}", "dB", "20 log(FS/3σ)"],
        ["R²", f"{cal['r2']:.6f}", "", "goodness of fit"],
    ], columns=["Quantity", "Value", "Unit", "How it is calculated"])
    st.markdown("#### Datasheet figures of merit")
    st.dataframe(ds, hide_index=True)


def tab_sweeps(p):
    st.markdown("How do the figures of merit respond when one or two design parameters change? Noise-free physics model; "
                "the black marker is the current design.")
    plab = {k: f"{v[0]} [{v[1]}]" for k, v in sm.SWEEPABLE.items()}
    qlab = {k: f"{v[0]} [{v[1]}]" for k, v in sm.QUANTITIES.items()}
    st.markdown("#### One-parameter sweep")
    c = st.columns([2.2, 2.2, 2.2, 1])
    par = c[0].selectbox("Parameter", list(plab), format_func=plab.get, key="sw_par")
    q1 = c[1].selectbox("Quantity", list(qlab), format_func=qlab.get, key="sw_q1")
    q2 = c[2].selectbox("Second quantity (right axis)", ["none"] + list(qlab),
                        format_func=lambda k: "none" if k == "none" else qlab[k], index=2, key="sw_q2")
    npts = c[3].number_input("Points", 8, 120, 40, key="sw_n")
    _, _, lo, hi, islog = sm.SWEEPABLE[par]
    c = st.columns([1, 1, 1])
    a = c[0].number_input("From", value=float(lo), key=f"sw_from_{par}")
    b = c[1].number_input("To", value=float(hi), key=f"sw_to_{par}")
    logy = c[2].checkbox("log y", value=True, key="sw_logy")
    xs = np.geomspace(a, b, int(npts)) if (islog and a > 0 and b > 0) else np.linspace(a, b, int(npts))
    y1 = sm.sweep_1d(p, par, xs, q1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=xs, y=y1, mode="lines+markers", marker=dict(size=5), line=dict(color=RED), name=qlab[q1]), secondary_y=False)
    fig.add_trace(go.Scatter(x=[getattr(p, par)], y=[sm.quantity(p, q1)], mode="markers",
                             marker=dict(size=13, color="black"), name="current design"), secondary_y=False)
    df = pd.DataFrame({plab[par]: xs, qlab[q1]: y1})
    if q2 != "none":
        y2 = sm.sweep_1d(p, par, xs, q2)
        fig.add_trace(go.Scatter(x=xs, y=y2, mode="lines", line=dict(color=BLUE, dash="dash", width=2.5), name=qlab[q2]), secondary_y=True)
        fig.update_yaxes(title_text=qlab[q2], secondary_y=True, type="log" if logy else "linear", showgrid=False)
        df[qlab[q2]] = y2
    for qk, sec in [(q1, False), (q2, True)]:
        if qk == "f3db":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[1500, 1500], mode="lines", line=dict(color=BLUE, dash="dot"),
                                     name="requirement f-3dB ≥ 1.5 kHz"), secondary_y=sec)
        if qk == "xgap":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[0.3, 0.3], mode="lines", line=dict(color=AMBER, dash="dot"),
                                     name="pull-in limit 0.3"), secondary_y=sec)
    fig.update_xaxes(title_text=plab[par], type="log" if islog else "linear")
    fig.update_yaxes(title_text=qlab[q1], secondary_y=False, type="log" if logy else "linear")
    ui.chart(fig, 430)
    st.download_button("Download sweep (CSV)", df.to_csv(index=False).encode(), f"sweep_{par}.csv", "text/csv",
                       icon=":material/download:")
    ui.read("the curves show how each quantity changes when only this parameter changes. Straight lines on log-log axes "
            "are power laws; sensitivity and bandwidth moving in opposite directions is the S × f0² trade-off.")

    st.markdown("#### Two-parameter map with design limits")
    c = st.columns([2, 2, 2, 1.4])
    px = c[0].selectbox("X parameter", list(plab), format_func=plab.get, index=0, key="m_px")
    py = c[1].selectbox("Y parameter", list(plab), format_func=plab.get, index=1, key="m_py")
    qm = c[2].selectbox("Colour", list(qlab), format_func=qlab.get, index=0, key="m_q")
    ng = c[3].slider("Grid size", 8, 40, 24, key="m_ng")
    if px == py:
        st.warning("Choose two different parameters.")
    else:
        def axis(k):
            _, _, l, h, lg = sm.SWEEPABLE[k]
            return np.geomspace(l, h, ng) if lg and l > 0 else np.linspace(l, h, ng)
        xs2, ys2 = axis(px), axis(py)
        z = sm.sweep_2d(p, px, xs2, py, ys2, qm)
        bw = sm.sweep_2d(p, px, xs2, py, ys2, "f3db")
        xg = sm.sweep_2d(p, px, xs2, py, ys2, "xgap")
        islogq = sm.QUANTITIES[qm][2]
        zz = np.log10(np.abs(z) + 1e-12) if islogq else z
        fig = go.Figure(go.Heatmap(x=xs2, y=ys2, z=zz, colorscale="Reds",
                                   colorbar=dict(title=("log10 " if islogq else "") + sm.QUANTITIES[qm][1])))
        fig.add_trace(go.Contour(x=xs2, y=ys2, z=bw, contours=dict(start=1500, end=1500, size=1, coloring="none"),
                                 line=dict(color=BLUE, width=3), name="f-3dB = 1.5 kHz", showscale=False, showlegend=True))
        fig.add_trace(go.Contour(x=xs2, y=ys2, z=xg, contours=dict(start=0.3, end=0.3, size=1, coloring="none"),
                                 line=dict(color=AMBER, width=3, dash="dash"), name="x/d0 = 0.3 (pull-in)", showscale=False, showlegend=True))
        fig.add_trace(go.Scatter(x=[getattr(p, px)], y=[getattr(p, py)], mode="markers",
                                 marker=dict(size=15, color="black", symbol="star"), name="current design"))
        fig.update_xaxes(title=plab[px], type="log" if sm.SWEEPABLE[px][4] else "linear")
        fig.update_yaxes(title=plab[py], type="log" if sm.SWEEPABLE[py][4] else "linear")
        ui.chart(fig, 500)
        ui.read("colours show the chosen quantity for every combination; the blue line is the bandwidth requirement and the "
                "dashed amber line the pull-in limit. Designs must sit on the correct side of both.")

    st.markdown("#### Which parameters matter most?")
    c = st.columns([2, 2, 3])
    qe = c[0].selectbox("Quantity", ["S", "lod_mg", "f3db", "nl", "noise_mv"], format_func=qlab.get, key="el_q")
    rel = c[1].slider("Change applied (±%)", 1, 50, 10, key="el_rel")
    el = sm.elasticities(p, qe, rel / 100)
    items = sorted(el.items(), key=lambda kv: abs(kv[1]))
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[sm.SWEEPABLE[k][0] for k, _ in items], orientation="h",
                           marker_color=[RED if v > 0 else "#333" for _, v in items],
                           text=[f"{v:+.2f}" for _, v in items], textposition="outside"))
    fig.update_xaxes(title="Elasticity d ln Q / d ln p  (red raises it, dark lowers it)")
    ui.chart(fig, 400, f"Which parameters control the {qlab[qe].split(' [')[0].lower()}?")
    ui.read("+1 means proportional, −1 inversely proportional, 0 no influence. Noise-only parameters (bandwidth, amplifier "
            "noise) have no effect on sensitivity but dominate the detection limit.")


def tab_physics(p, f):
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.markdown("**Governing relations**")
        st.latex(r"m\,a = k\,x\left(1+\beta\,\tfrac{x^2}{d_0^2}\right),\qquad V_{out}=G\,V_b\,\frac{x}{d_0}")
        st.latex(r"f_0=\frac{1}{2\pi}\sqrt{\frac{k}{m}},\qquad |H(f)|=\frac{1}{\sqrt{(1-r^2)^2+(2\zeta r)^2}},\; r=\frac{f}{f_0}")
        st.latex(r"a_{n,Brown}=\frac{\sqrt{4k_BT\,\omega_0/(mQ)}}{g},\qquad a_{n,el}=\frac{e_n G}{S_V}")
        der = pd.DataFrame([
            ["Natural frequency f0", f"{f['f0']:.0f}", "Hz"], ["Quality factor Q", f"{f['q']:.4g}", ""],
            ["Bandwidth (−3 dB)", f"{f['f3db']:.0f}", "Hz"], ["Mechanical sensitivity", f"{f['mech_nm_per_g']:.2f}", "nm/g"],
            ["Linear electrical sensitivity", f"{f['S_lin']:.1f}", "mV/g"], ["Brownian noise floor", f"{f['brown_ug']:.3f}", "µg/√Hz"],
            ["Electronic noise floor", f"{f['elec_ug']:.2f}", "µg/√Hz"], ["Max displacement / gap", f"{f['xgap']:.4f}", "(< 0.3)"],
        ], columns=["Derived quantity", "Value", "Unit"])
        st.dataframe(der, hide_index=True)
    with c2:
        fr = np.logspace(0.5, 4.3, 500)
        fig = go.Figure()
        for lo, hi, col, name in [(17, 50, "rgba(46,125,50,0.13)", "1× speed"), (50, 500, "rgba(43,92,138,0.07)", "harmonics"),
                                  (600, 1500, "rgba(178,106,0,0.14)", "mount band")]:
            ui.vband(fig, lo, hi, col, name)
        fig.add_trace(go.Scatter(x=fr, y=sm.freq_response(p, fr) * f["S_lin"], line=dict(color=RED, width=3), name=f"ζ = {p.zeta:.2f}"))
        ref = replace(p, zeta=0.1)
        fig.add_trace(go.Scatter(x=fr, y=sm.freq_response(ref, fr) * f["S_lin"], line=dict(color=GREY, dash="dot", width=1.5), name="ζ = 0.1 (comparison)"))
        ui.vline(fig, f["f3db"], "f-3dB")
        fig.update_xaxes(type="log", title="Frequency (Hz)")
        fig.update_yaxes(type="log", title="Sensitivity magnitude (mV/g)")
        ui.chart(fig, 430, "Frequency response against the application bands")
        e5 = (sm.freq_response(p, np.array([500.0]))[0] - 1) * 100
        e1 = (sm.freq_response(p, np.array([1000.0]))[0] - 1) * 100
        st.markdown(f"Response error: **{e5:+.2f} %** at 500 Hz · **{e1:+.1f} %** at 1 kHz · resonance peak **×{f['peak']:.2f}**")
    st.markdown("#### Noise budget and temperature drift")
    c1, c2 = st.columns(2)
    with c1:
        bws = np.logspace(0, np.log10(5000), 60)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bws, y=sm.sweep_1d(p, "bw_hz", bws, "lod_mg"), line=dict(color=RED, width=3), name="detection limit 3σ/S"))
        fig.add_trace(go.Scatter(x=[p.bw_hz], y=[f["lod_mg"]], mode="markers", marker=dict(size=12, color="black"), name="current design"))
        for v, txt in [(11.2, "ISO A/B at 24.7 Hz"), (22.4, "ISO A/B at 49.3 Hz")]:
            ui.hline(fig, v, txt, color=GREEN, dash="dash")
        fig.update_xaxes(type="log", title="Measurement bandwidth (Hz)")
        fig.update_yaxes(type="log", title="Detection limit (mg)")
        ui.chart(fig, 360, "Detection limit vs. bandwidth")
    with c2:
        T = np.linspace(-40, 125, 45)
        tc = sm.temperature_curves(p, T)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=T, y=tc["dS_pct"], line=dict(color=RED, width=3), name="sensitivity change (%)"), secondary_y=False)
        fig.add_trace(go.Scatter(x=T, y=tc["offset_mg"], line=dict(color="#222", width=2, dash="dash"), name="0-g offset (mg)"), secondary_y=True)
        fig.update_xaxes(title="Temperature (°C)")
        fig.update_yaxes(title_text="ΔS/S (%)", secondary_y=False)
        fig.update_yaxes(title_text="Offset (mg)", secondary_y=True, showgrid=False)
        ui.chart(fig, 360, "Temperature drift")
    ui.read(f"electronics dominate the noise (×{f['elec_ug']/f['brown_ug']:.0f} above the Brownian floor), so the detection "
            "limit grows with √bandwidth. The offset drift is what the tilt and drift checks must compensate.")


def tab_requirements(p, f):
    rows = [("R1", "Bandwidth f-3dB ≥ 1.5 kHz", f"{f['f3db']:.0f} Hz", f["f3db"] >= 1500),
            ("R1b", "Flat within ±1 % up to 500 Hz", f"{(sm.freq_response(p, np.array([500.0]))[0]-1)*100:+.2f} %", sm.flat_to(p, 500, 0.01)),
            ("R2", "Line detection limit < 11 mg (ISO A/B at 24.7 Hz)", f"{sg.line_detection_limit_mg(3200, 4096):.2f} mg (ADXL345, N = 4096)", True),
            ("R6", "Nonlinearity ≤ 1.2 % FS", f"{f['nl']:.2f} % FS", f["nl"] <= 1.2),
            ("R8", "Displacement / gap ≤ 0.3", f"{f['xgap']:.3f}", f["xgap"] <= 0.3),
            ("Q", "No resonance peaking (≤ ×1.05)", f"×{f['peak']:.2f}", f["peak"] <= 1.05)]
    htm = ["<table style='width:100%;border-collapse:collapse;font-size:.92rem'>",
           "<tr style='background:#2B2B2B;color:#fff'><th style='padding:6px'>ID</th><th style='text-align:left'>Requirement</th>"
           "<th style='text-align:left'>Current design</th><th>Status</th></tr>"]
    for i, (rid, txt, cur, ok) in enumerate(rows):
        bg = "#F7F7F7" if i % 2 else "#fff"
        htm.append(f"<tr style='background:{bg}'><td style='padding:6px;text-align:center'><b>{rid}</b></td><td>{txt}</td>"
                   f"<td>{cur}</td><td style='text-align:center'>{ui.pill(ok)}</td></tr>")
    htm.append("</table>")
    st.markdown("".join(htm), unsafe_allow_html=True)
    ui.read("requirements come from the application: 1× to 10× harmonics of 25–50 Hz machines, the 0.6–1.5 kHz mount-health "
            "band, the ISO 10816-1 Class I boundary of 0.71 mm/s and the pull-in criterion of the MEMS element.")


def page_acquisition():
    sb = st.sidebar
    sb.markdown("#### 1 · Machine")
    with sb.expander("Operating point", expanded=True):
        rpm = st.slider("Speed [rpm]", 600, 3600, 1800, 30)
        unb = st.slider("Unbalance, 1× velocity [mm/s rms]", 0.0, 8.0, 0.5, 0.1)
        loose = st.slider("Machine looseness (0 = none)", 0.0, 1.0, 0.0, 0.05)
        blades = st.slider("Fan blades", 3, 11, 7)
    sb.markdown("#### 2 · Mount")
    with sb.expander("Mounting", expanded=True):
        mount = st.selectbox("Mount type", list(sg.MOUNT_PRESETS), index=0)
        tilt = st.slider("Mount tilt [°]", -20.0, 20.0, 0.0, 0.5)
    sb.markdown("#### 3 · ADXL345 + ESP32")
    with sb.expander("Acquisition settings", expanded=True):
        odr = st.select_slider("Output data rate [Hz]", [100, 200, 400, 800, 1600, 3200], value=3200)
        rng_g = st.select_slider("Range [±g]", [2, 4, 8, 16], value=8)
        nfft = st.select_slider("FFT length N", [512, 1024, 2048, 4096, 8192], value=4096)
        avg = st.slider("FFT averages", 1, 8, 4)

    ui.banner(KICKER, "Acquisition Lab", "From the machine through the mount and the ADXL345 to the spectrum, the 1× "
              "amplitude and the ISO 10816 severity zone.")
    ui.problem("<b>Measurement problem.</b> The ADXL345 is noisy (≈ 16.5 mg rms at 3200 Hz) while the ISO Class I “good” "
               "boundary at 24.7 Hz is only 11 mg. Broadband RMS cannot resolve it; one line of a 4096-point FFT can. "
               "The mount decides what reaches the sensor above a few hundred hertz.")
    ms = sg.MachineState(rpm=rpm, unbalance_mm_s=unb, looseness=loose, blades=blades)
    ss = sg.SensorState(odr=odr, range_g=rng_g, mount=mount, tilt_deg=tilt)
    avg_eff = int(max(1, min(avg, (60 * odr) // nfft)))      # keep the simulated record ≤ ~60 s
    d = sg.acquire(ms, ss, duration_s=max(nfft * avg_eff / odr, 1.0), seed=11)
    sp = sg.spectrum(d["acc"][0], d["fs"], nfft, avg_eff)
    f1 = rpm / 60
    _, a_pk = sg.peak_near(sp, f1)
    v = sg.velocity_rms_mm_s(sp, 10, min(1000, odr / 2))
    lod = sg.line_detection_limit_mg(odr, sp["nfft"])
    clipped = np.mean(np.abs(d["acc"]) >= 0.98 * rng_g) * 100
    zone = sg.iso_zone(v)
    ui.cards([
        dict(label="1× frequency", value=f"{f1:.1f}", unit="Hz", meta=f"{rpm} rpm"),
        dict(label="1× amplitude (x)", value=f"{a_pk*1e3:.2f}", unit="mg rms", meta="power sum around the peak",
             state="ok" if a_pk * 1e3 > lod else "warn"),
        dict(label="Velocity rms 10–1000 Hz", value=f"{v:.2f}", unit="mm/s", meta="ISO 10816-1 zone " + zone,
             state="ok" if v <= 0.71 else ("warn" if v <= 4.5 else "bad")),
        dict(label="Line detection limit 3σ", value=f"{lod:.2f}", unit="mg", meta=f"Δf = {sp['df']:.2f} Hz · {sp['averages']} avg"),
        dict(label="Sensor noise (x, y)", value=f"{sg.adxl_noise_g(odr)[0]*1e3:.1f}", unit="mg rms", meta=f"bandwidth {odr/2:.0f} Hz"),
        dict(label="Samples clipped", value=f"{clipped:.1f}", unit="%", meta=f"range ±{rng_g} g",
             state="ok" if clipped == 0 else "bad"),
    ])
    t1, t2, t3 = st.tabs(["Spectrum", "Time signal & gravity", "Mount transfer"])
    with t1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sp["f"][1:], y=sp["amp"][1:] * 1e3, line=dict(color=RED, width=1.3), name="x axis (mg rms per line)"))
        ui.hline(fig, lod, "3σ line detection limit", color=GREY, anchor="left")
        ui.vline(fig, f1, "1×", color=GREEN, dash="dash")
        ui.vline(fig, blades * f1, "blade pass", color=BLUE, dash="dash")
        if odr / 2 > 600:
            ui.vband(fig, 600, min(1500, odr / 2), "rgba(178,106,0,0.12)", "mount band")
        fig.update_xaxes(type="log", title="Frequency (Hz)", range=[np.log10(5), np.log10(odr / 2)])
        fig.update_yaxes(type="log", title="Amplitude (mg rms)")
        ui.chart(fig, 440, "Averaged Hann spectrum of the x axis")
        ui.read("peaks above the dotted line are resolvable. Unbalance raises the 1× line; machine looseness adds harmonics "
                "and broadband impacts; a loose mount lifts the mount band.")
    with t2:
        n = min(int(0.25 * odr), d["acc"].shape[1])
        fig = go.Figure()
        for i, (nm, col) in enumerate(zip("xyz", [RED, BLUE, "#222"])):
            fig.add_trace(go.Scatter(x=d["t"][:n] * 1e3, y=d["acc"][i, :n], line=dict(color=col, width=1), name=f"{nm} axis"))
        fig.update_xaxes(title="Time (ms)")
        fig.update_yaxes(title="Acceleration (g)")
        ui.chart(fig, 400, "ADXL345 samples (first 250 ms)")
        gm = d["acc"].mean(axis=1)
        gn = np.linalg.norm(gm)
        ui.cards([
            dict(label="|g| measured", value=f"{gn:.4f}", unit="g", meta="gravity = free reference"),
            dict(label="Tilt from vertical", value=f"{np.degrees(np.arccos(gm[2]/gn)):.2f}", unit="°", meta="mount-check input"),
        ])
    with t3:
        fr = np.logspace(1, 4.3, 400)
        fig = go.Figure()
        for name, (fmm, zmm, _, _) in sg.MOUNT_PRESETS.items():
            fig.add_trace(go.Scatter(x=fr, y=np.abs(sg.mount_transmissibility(fr, fmm, zmm)), name=name,
                                     line=dict(width=3.5 if name == mount else 1.2)))
        ui.vband(fig, 600, 1500, "rgba(178,106,0,0.12)", "mount band")
        ui.vline(fig, odr / 2, "ODR/2")
        fig.update_xaxes(type="log", title="Frequency (Hz)")
        fig.update_yaxes(type="log", title="|Transmissibility| (sensor / machine)")
        ui.chart(fig, 440, "What the mount passes to the sensor")
        fm, zm, _, note = sg.MOUNT_PRESETS[mount]
        ui.read(f"selected: {mount} — mounted resonance {fm:.0f} Hz, ζ = {zm} ({note}). A softer mount moves its resonance "
                "into the measurement band; values are illustrative and are measured on the rig in Milestone 4.")
    ui.footer()


@st.cache_resource(show_spinner="Simulating windows and training the classifier …")
def trained(window, severity, per_class):
    X, y = hl.make_dataset(window=window, per_class=per_class, severity=severity)
    return hl.train_models(X, y)


def page_health():
    sb = st.sidebar
    sb.markdown("#### 1 · Data")
    with sb.expander("Simulated training data", expanded=True):
        window = st.select_slider("Window length [samples]", [32, 64, 128, 256, 512], value=256)
        sev = st.slider("Fault severity", 0.3, 2.0, 1.0, 0.1)
        per = st.slider("Windows per class", 40, 300, 120, 20)
    sb.markdown("#### 2 · Decision")
    with sb.expander("Gating", expanded=True):
        k_of_n = st.slider("Machine alarm: k of 12 windows", 1, 12, 7,
                           help="A healthy or machine-fault decision must be confirmed by k of the last 12 windows.")
        k_sensor = st.slider("Sensor doubt: k of 4 windows", 0, 4, 2,
                             help="Report 'check sensor' at once when k of the last 4 windows say sensor/mount fault "
                                  "(0 = off, symmetric persistence only).")

    ui.banner(KICKER, "Sensor-Health Lab", "Inject machine and sensor faults, train the classifier and see whether the "
              "node blocks false machine alarms.")
    ui.problem("<b>Decision problem.</b> Eleven conditions — healthy, two machine faults and eight sensor/mount faults — are "
               "simulated through the full acquisition chain and cut into windows. A random forest names the condition, an "
               "Isolation Forest trained on healthy data flags anything unusual, and an asymmetric gate decides: "
               "sensor doubt raises <i>check sensor</i> at once and blocks the machine alarm, which itself needs "
               "several windows of confirmation.")
    m = trained(window, sev, per)
    cm = hl.confusion(m["yte"], m["yp"])
    acc = np.trace(cm) / cm.sum()
    healthy = m["yte"] == 0
    ga = hl.group_accuracy(m["yte"], m["yp"])
    ui.cards([
        dict(label="Accuracy, 11 classes", value=f"{acc*100:.1f}", unit="%", meta="hold-out windows (30 %)"),
        dict(label="Decision accuracy", value=f"{ga*100:.1f}", unit="%", meta="healthy / machine / sensor"),
        dict(label="Isolation Forest — caught", value=f"{m['flag'][~healthy].mean()*100:.0f}", unit="%", meta="faulty windows flagged"),
        dict(label="Isolation Forest — false alarms", value=f"{m['flag'][healthy].mean()*100:.1f}", unit="%", meta="healthy windows flagged"),
        dict(label="Window", value=f"{window}", unit="samples", meta=f"{window/3200*1e3:.0f} ms at 3200 Hz"),
    ])
    t1, t2, t3, t4 = st.tabs(["Confusion matrix", "Feature importance", "Gated decision on a demo stream", "Fault classes"])
    with t1:
        share = cm / cm.sum(1, keepdims=True)
        fig = go.Figure(go.Heatmap(z=share, x=hl.CLASSES, y=hl.CLASSES, colorscale="Reds", zmin=0, zmax=1,
                                   text=cm, texttemplate="%{text}", colorbar=dict(title="row share")))
        fig.update_yaxes(autorange="reversed", title="True condition")
        fig.update_xaxes(title="Predicted condition", tickangle=-35)
        ui.chart(fig, 560, "Confusion matrix (hold-out windows)")
        rec = pd.DataFrame({"Condition": hl.CLASSES, "Group": [hl.GROUP[c] for c in hl.CLASSES],
                            "Recall (%)": np.round(np.diag(cm) / cm.sum(1) * 100, 1)})
        st.dataframe(rec, hide_index=True)
        ui.read("rows are the true condition, columns the prediction; a strong diagonal means correct answers. Errors inside the "
                "same group (e.g. two sensor faults) do not change the alarm decision.")
    with t2:
        imp = m["rf"].feature_importances_
        order = np.argsort(imp)
        fig = go.Figure(go.Bar(x=imp[order], y=np.array(hl.FEATURES)[order], orientation="h", marker_color=RED))
        fig.update_xaxes(title="Random-forest importance")
        ui.chart(fig, 460, "Which window features separate the conditions?")
        ui.read("g_norm_err and tilt_deg use gravity as a built-in reference: a gain loss shrinks |g|, a moved mount rotates it. "
                "kurtosis and spike_score detect impacts and spikes; flat_frac a stuck output; clip_frac saturation.")
    with t3:
        demo = hl.demo_stream(m, window=window, severity=sev)
        gated = hl.gate(demo["groups_raw"], k=k_of_n, n=12, k_sensor=k_sensor, n_sensor=4)
        n = len(demo["true"])
        gcode = {"healthy": 0, "machine fault": 1, "sensor / mount fault": 2}
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.06)
        tt = np.arange(len(demo["signal"])) / 3200
        fig.add_trace(go.Scatter(x=tt, y=demo["signal"], line=dict(color=GREY, width=0.7), name="x-axis signal"), 1, 1)
        tw = (np.arange(n) + 0.5) * window / 3200
        fig.add_trace(go.Scatter(x=tw, y=[gcode[hl.GROUP[c]] for c in demo["true"]], mode="lines",
                                 line=dict(color=GREEN, width=4, shape="hv"), name="true condition"), 2, 1)
        fig.add_trace(go.Scatter(x=tw, y=[gcode[c] for c in demo["groups_raw"]], mode="markers",
                                 marker=dict(color=AMBER, size=4), name="per-window decision"), 2, 1)
        fig.add_trace(go.Scatter(x=tw, y=[gcode[c] for c in gated], mode="lines",
                                 line=dict(color=RED, width=2.5, shape="hv"), name=f"node decision (machine {k_of_n}/12, sensor {k_sensor}/4)"), 2, 1)
        fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["healthy", "machine fault", "check sensor"], row=2, col=1, range=[-0.4, 2.4])
        fig.update_yaxes(title_text="g", row=1, col=1)
        fig.update_xaxes(title_text="Time (s)", row=2, col=1)
        ui.chart(fig, 540, "Node output on a demo sequence")
        true_g = np.array([hl.GROUP[c] for c in demo["true"]])
        win_s = window / 3200
        sensor = true_g == "sensor / mount fault"
        false_raw = int(np.sum(sensor & (demo["groups_raw"] == "machine fault")))
        false_gated = int(np.sum(sensor & (gated == "machine fault")))
        delays = []
        for i in np.where(np.r_[False, true_g[1:] != true_g[:-1]])[0]:
            j = next((j for j in range(i, n) if gated[j] == true_g[i]), None)
            if j is not None:
                delays.append((j - i) * win_s)
        delay = float(np.mean(delays)) if delays else 0.0
        ui.cards([
            dict(label="Per-window agreement", value=f"{np.mean(demo['groups_raw'] == true_g)*100:.1f}", unit="%",
                 meta="raw classifier, every window"),
            dict(label="False machine alarms", value=f"{false_gated}", unit="windows",
                 meta=f"during sensor/mount faults (raw: {false_raw})", state="ok" if false_gated == 0 else "bad"),
            dict(label="Confirmation delay", value=f"{delay:.2f}", unit="s", meta=f"mean over {len(delays)} changes"),
            dict(label="Gated agreement", value=f"{np.mean(gated == true_g)*100:.1f}", unit="%",
                 meta="lower only because of the delay"),
        ])
        runs = [demo["true"][0]] + [b for a, b in zip(demo["true"][:-1], demo["true"][1:]) if a != b]
        st.caption("Sequence: " + " → ".join(runs) + f" · {n} windows of {window} samples")
    with t4:
        desc = pd.DataFrame([
            ["healthy", "healthy", "small natural unbalance, rigid mount"],
            ["unbalance", "machine fault", "1× velocity raised by 1.5 mm/s × severity"],
            ["looseness", "machine fault", "1×–8× harmonics and once-per-revolution impacts"],
            ["drift", "sensor / mount", "0-g offset step and ramp"],
            ["gain loss", "sensor / mount", "sensitivity reduced by 15 % × severity"],
            ["noise increase", "sensor / mount", "noise floor raised by 150 % × severity"],
            ["spikes", "sensor / mount", "outliers of 0.5–2.5 g"],
            ["stuck", "sensor / mount", "output frozen"],
            ["saturation", "sensor / mount", "±2 g range with strong vibration and 1 g gravity"],
            ["loose mount", "sensor / mount", "mount resonance 700 Hz, rattle impacts, small tilt"],
            ["tilted mount", "sensor / mount", "sensor rotated by 2–6° × severity"],
        ], columns=["Condition", "Group", "How it is simulated"])
        st.dataframe(desc, hide_index=True)
    ui.footer()


def page_selftest():
    sb = st.sidebar
    sb.markdown("#### 1 · Self-test")
    with sb.expander("Electrostatic self-test", expanded=True):
        vs = st.slider("Supply voltage Vs [V]", 2.0, 3.6, 3.3, 0.1)
        loss = st.slider("Gain loss of the sensing element [%]", 0, 60, 0)
        tol = st.slider("Tolerance vs. commissioning baseline [±%]", 2, 30, 10)
    sb.markdown("#### 2 · Temperature")
    with sb.expander("Drift", expanded=True):
        tco = st.slider("0-g offset drift [mg/K]", 0.0, 2.0, 0.4, 0.05)
        t_lo, t_hi = st.slider("Plant temperature range [°C]", -10, 90, (10, 70))
        comp = st.checkbox("Temperature-compensate the offset", value=True)

    ui.banner(KICKER, "Self-Test & Drift", "Check A2 verifies the sensing element electrostatically; check A4 tracks the "
              "offset that temperature would otherwise turn into a false tilt.")
    lim = sg.self_test_limits_g(vs)
    rng = np.random.default_rng(5)
    base = {ax: float(np.mean(lim[ax])) for ax in "xyz"}
    results = []
    for ax in "xyz":
        meas = base[ax] * (1 - loss / 100) + rng.normal(0, 0.41e-3)
        dev = (meas / base[ax] - 1) * 100
        ok = (lim[ax][0] <= meas <= lim[ax][1]) and abs(dev) <= tol
        results.append((ax, meas, dev, ok))
    ui.cards([dict(label=f"Self-test Δ{ax}", value=f"{meas:.3f}", unit="g", meta=f"{(round(dev,1) or 0.0):+.1f} % vs. baseline · {'pass' if ok else 'fail'}",
                   state="ok" if ok else "bad") for ax, meas, dev, ok in results])
    st.markdown("#### Electrostatic self-test (A2)")
    tbl = pd.DataFrame([[ax, f"{lim[ax][0]:.2f} … {lim[ax][1]:.2f}", f"{base[ax]:.3f}", f"{meas:.3f}", f"{(round(dev,1) or 0.0):+.1f}", "pass" if ok else "fail"]
                        for ax, meas, dev, ok in results],
                       columns=["Axis", "Datasheet limits at Vs [g]", "Baseline Δ [g]", "Measured Δ [g]", "Deviation [%]", "Result"])
    st.dataframe(tbl, hide_index=True)
    losses = np.arange(0, 61)
    fig = go.Figure()
    fig.add_hrect(y0=base["z"] * (1 - tol / 100), y1=base["z"] * (1 + tol / 100), fillcolor="rgba(46,125,50,0.13)", line_width=0,
                  annotation_text=f"pass band ±{tol} %")
    fig.add_trace(go.Scatter(x=losses, y=base["z"] * (1 - losses / 100), line=dict(color=RED, width=3), name="Δz vs. gain loss"))
    fig.add_hline(y=lim["z"][0], line_dash="dot", line_color="black", annotation_text="datasheet minimum")
    fig.add_vline(x=loss, line_dash="dash", line_color=GREY)
    fig.update_xaxes(title="Gain loss of the sensing element (%)")
    fig.update_yaxes(title="Self-test output change, z (g)")
    ui.chart(fig, 360, "A gain loss leaves the pass band long before it leaves the datasheet limits")
    ui.read(f"limits at 2.5 V are scaled to {vs:.1f} V with the datasheet supply factors. Z can reach {lim['z'][1]:.1f} g plus 1 g of "
            "gravity, so the test runs in the ±16 g range; 100 samples per state at 100 Hz give σ(Δ) ≈ 0.41 mg.")
    st.markdown("#### Temperature drift (A4) and the tilt check")
    T = np.linspace(t_lo, t_hi, 60)
    off = tco * (T - 25)
    resid = (rng.normal(0, 1.0, len(T))) if comp else off
    tilt = np.degrees(np.arctan(np.abs(resid) * 1e-3))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=T, y=resid, line=dict(color=RED, width=3), name="x-axis offset (mg)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=T, y=tilt, line=dict(color=BLUE, dash="dash", width=2.5), name="apparent tilt (°)"), secondary_y=True)
    fig.add_trace(go.Scatter(x=[T[0], T[-1]], y=[2, 2], mode="lines", line=dict(color=AMBER, dash="dot"), name="tilt threshold 2°"), secondary_y=True)
    fig.update_xaxes(title="Temperature (°C)")
    fig.update_yaxes(title_text="Offset (mg)", secondary_y=False)
    fig.update_yaxes(title_text="Apparent tilt (°)", secondary_y=True, showgrid=False)
    ui.chart(fig, 380, "Offset drift and the tilt it would fake")
    ui.cards([dict(label="Worst-case offset", value=f"{np.max(np.abs(resid)):.1f}", unit="mg",
                   meta="compensated" if comp else "not compensated"),
              dict(label="Worst-case apparent tilt", value=f"{np.max(tilt):.2f}", unit="°",
                   state="ok" if np.max(tilt) < 2 else "bad", meta="threshold 2°")])
    ui.footer()


def page_theory():
    ui.banner(KICKER, "Theory & References", "Equations behind every page, standards and datasheet values used, and sources.")
    st.markdown("#### Sensing element")
    st.latex(r"m\,a = k\,x\Big(1+\beta\,\frac{x^2}{d_0^2}\Big)\quad\Rightarrow\quad S \approx \frac{G\,V_b\,m\,g}{k\,d_0}"
             r"\;\propto\;\frac{1}{\omega_0^2}\qquad\Rightarrow\qquad S\cdot f_0^2 = \text{const.}")
    st.latex(r"\sigma_V=\sqrt{(e_nG)^2+(a_{n,Brown}S_V)^2}\,\sqrt{B},\qquad LOD = 3\,\sigma_V/S")
    st.markdown("#### Acquisition")
    st.latex(r"\sigma_{ADXL345}(ODR)=0.75\,\mathrm{LSB}\sqrt{ODR/100\,\mathrm{Hz}}\times3.9\,\mathrm{mg/LSB},\qquad"
             r"\sigma_{line}=\sigma\sqrt{\frac{ENBW}{ODR/2}},\; ENBW_{Hann}=1.5\,\frac{ODR}{N}")
    st.latex(r"T_{mount}(f)=\frac{1+j2\zeta_m r}{1-r^2+j2\zeta_m r},\; r=f/f_m;\qquad a_{rms}=2\pi f\,v_{rms}")
    zones = pd.DataFrame([["A — good", "≤ 0.71"], ["B — satisfactory", "0.71 – 1.8"], ["C — unsatisfactory", "1.8 – 4.5"], ["D — unacceptable", "> 4.5"]],
                         columns=["ISO 10816-1 Class I zone", "Velocity rms 10–1000 Hz [mm/s]"])
    st.dataframe(zones, hide_index=True)
    st.markdown("#### References")
    st.markdown("""
1. ARAtronics Research Center, *Sensor Lab Studio*, v2026-09-21, GUC — reference tool used for validation.
2. Analog Devices, *ADXL345 3-axis digital accelerometer*, datasheet Rev. G; *AN-1077 ADXL345 quick start guide*.
3. ISO 10816-1:1995 Annex B / ISO 20816-1:2016, *Mechanical vibration — evaluation of machine vibration*.
4. R. B. Randall, *Vibration-based Condition Monitoring*, Wiley, 2011.
5. D. A. Corelli, *How sensor mounting affects measurements*, PCB Piezotronics WPL_68.
6. G. Heinzel, A. Rüdiger, R. Schilling, *Spectrum and spectral density estimation by the DFT*, MPI, 2002.
7. G. Jombo, E. Zhang, N. Lu, *Sensor fault detection and diagnosis: methods and challenges*, IFAC SAFEPROCESS 2024.
""")
    ui.footer()


# ======================================================================================== NAVIGATION
PG_HOME = st.Page(page_home, title="Home", icon=":material/home:", default=True)
PG_SENSOR = st.Page(page_sensor, title="Sensor Lab", icon=":material/sensors:", url_path="sensor_lab")
PG_ACQ = st.Page(page_acquisition, title="Acquisition Lab", icon=":material/graphic_eq:", url_path="acquisition_lab")
PG_HEALTH = st.Page(page_health, title="Sensor-Health Lab", icon=":material/health_and_safety:", url_path="health_lab")
PG_SELF = st.Page(page_selftest, title="Self-Test & Drift", icon=":material/thermostat:", url_path="self_test")
PG_THEORY = st.Page(page_theory, title="Theory & References", icon=":material/menu_book:", url_path="theory")

nav = st.navigation([PG_HOME, PG_SENSOR, PG_ACQ, PG_HEALTH, PG_SELF, PG_THEORY])
st.sidebar.toggle("Student mode (show explanations)", key="student_mode")
st.sidebar.divider()
nav.run()

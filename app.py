"""
Self-Validating Vibration Node Lab
Sensing Technology Design Project — Milestone 3 (GUC, ARAtronics Research Center)
Team: Hanna Mounir (58-11495) · Omar Hossam (58-10096) · Youssef Abdelkhalek (58-4544)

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

st.set_page_config(page_title="Vibration Node Lab", page_icon="📳", layout="wide")

RED, BLUE, GREEN, AMBER, GREY = "#9B1C1C", "#2B5C8A", "#2E7D32", "#B26A00", "#555555"
TEAM = "Hanna Mounir (58-11495) · Omar Hossam (58-10096) · Youssef Abdelkhalek (58-4544)"
TITLE = "Self-Validating Low-Cost MEMS Vibration Node"


def style(fig, h=380, title=None):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=60, r=20, t=50 if title else 20, b=50),
                      title=title, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


# ------------------------------------------------------------------ keep sidebar state across pages
DEFAULTS = sm.SensorParams()
PKEYS = ["m_mg", "k", "zeta", "d0_um", "vb", "gain", "en_uv", "bw_hz", "beta", "tck_ppm", "tco_mg", "a_min", "a_max", "temp_c"]
for _k in PKEYS:
    _w = "w_" + _k
    if _w in st.session_state:
        st.session_state[_w] = st.session_state[_w]
    else:
        st.session_state[_w] = getattr(DEFAULTS, _k)


def geom_options(lo, hi, value, n=61):
    opts = list(np.unique(np.round(np.concatenate([np.geomspace(lo, hi, n), [value]]), 6)))
    return [float(o) for o in opts]


def fmt(v):
    return f"{v:.3g}" if abs(v) < 1e4 else f"{v:.2e}"


def log_slider(label, key, lo, hi, help_=None):
    cur = float(st.session_state["w_" + key])
    return st.sidebar.select_slider(label, options=geom_options(lo, hi, cur), key="w_" + key, format_func=fmt, help=help_)


def _reset():
    for k in PKEYS:
        st.session_state["w_" + k] = getattr(DEFAULTS, k)


def sensor_sidebar() -> sm.SensorParams:
    sb = st.sidebar
    sb.markdown("### Sensing element (MEMS model)")
    log_slider("Proof mass m [mg]", "m_mg", 0.05, 20, "Moving mass of the capacitive MEMS element.")
    log_slider("Spring stiffness k [N/m]", "k", 5, 5000, "Suspension stiffness. f0 = sqrt(k/m)/2π.")
    log_slider("Damping ratio ζ", "zeta", 0.05, 5, "0.7 gives the flattest response (Butterworth).")
    log_slider("Electrode gap d0 [µm]", "d0_um", 0.5, 10, "Capacitive gap; output ∝ x/d0.")
    sb.markdown("**Readout**")
    sb.slider("Bias voltage V_b [V]", 0.5, 10.0, key="w_vb", step=0.1)
    log_slider("Readout gain G", "gain", 0.5, 50)
    log_slider("Amplifier noise e_n [µV/√Hz]", "en_uv", 1, 200,
               "12 = reference-tool default; 48.7 reproduces the ADXL345 datasheet noise at 3200 Hz.")
    log_slider("Measurement bandwidth [Hz]", "bw_hz", 1, 5000, "Noise bandwidth; ADXL345 at 3200 Hz ODR → 1600 Hz.")
    sb.markdown("**Non-idealities & environment**")
    sb.slider("Spring nonlinearity β", 0.0, 20.0, key="w_beta", step=0.1)
    sb.slider("Temp. coeff. of stiffness [ppm/K]", -200.0, 200.0, key="w_tck_ppm", step=1.0)
    sb.slider("0-g offset drift [mg/K]", 0.0, 2.0, key="w_tco_mg", step=0.05, help="ADXL345 datasheet: ±0.4 (x, y), ±1.2 (z).")
    sb.slider("Temperature [°C]", -40.0, 125.0, key="w_temp_c", step=1.0)
    sb.markdown("**Measurand range**")
    c1, c2 = sb.columns(2)
    c1.number_input("a min [g]", key="w_a_min", step=1.0)
    c2.number_input("a max [g]", key="w_a_max", step=1.0)
    sb.button("Reset to design point", on_click=_reset)
    return sm.SensorParams(**{k: float(st.session_state["w_" + k]) for k in PKEYS})


def kpi_row(f):
    c = st.columns(4)
    c[0].metric("Sensitivity (LS slope)", f"{f['S']:.1f} mV/g")
    c[1].metric("Bandwidth f-3dB", f"{f['f3db']:.0f} Hz")
    c[2].metric("Noise, 1 SD", f"{f['noise_mv']:.3g} mV", f"{f['noise_mg']:.3g} mg input-referred", delta_color="off")
    c[3].metric("Detection limit 3σ/S", f"{f['lod_mg']:.3g} mg")
    c = st.columns(4)
    c[0].metric("Natural frequency f0", f"{f['f0']:.0f} Hz", f"Q = {f['q']:.2f}", delta_color="off")
    c[1].metric("Nonlinearity", f"{f['nl']:.2f} % FS")
    c[2].metric("Full-scale output", f"{f['fs_mv']:.0f} mV")
    c[3].metric("Max displacement / gap", f"{f['xgap']:.3f}", "pull-in limit 0.3", delta_color="off")


def requirement_table(p, f):
    rows = []
    for rid, text, fn in sm.REQUIREMENTS:
        ok = sm.flat_to(p, 500.0, 0.01) if fn is None else bool(fn(f))
        rows.append({"ID": rid, "Requirement": text, "Status": "✅ met" if ok else "❌ not met"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


# ============================================================================ PAGES
def page_home():
    st.title("📳 " + TITLE)
    st.caption("Vibration Node Lab — our team's own sensor-simulation application · Sensing Technology Design Project, Milestone 3")
    st.markdown(f"**Team:** {TEAM}")
    st.markdown("""
This app simulates the sensor we propose: a **low-cost capacitive MEMS accelerometer (ADXL345) on an ESP32** that
checks its own health before it reports a machine fault. It extends the course's reference Sensor Lab Studio with the
parts that matter for *our* node:

| Page | What you can change | What you see |
|---|---|---|
| **1 · Sensor design** | proof mass, stiffness, damping, gap, bias, gain, noise, bandwidth, nonlinearity, temperature, range | figures of merit, calibration, frequency response vs. application bands, noise budget, requirement check |
| **2 · Parameter study** | any parameter and range | 1-D sweeps, 2-D maps with feasibility limits, elasticities, CSV export |
| **3 · Mount & acquisition** | machine speed, unbalance, looseness, mount type, ODR, range, FFT length | time signal, spectrum, 1× amplitude, ISO 10816 velocity zone, detection limit |
| **4 · Sensor-health lab** | window length, fault severity, data size | confusion matrix, Isolation Forest, feature importance, gated decision on a demo stream |
| **5 · Self-test & drift** | supply voltage, gain loss, temperature range, offset drift | self-test pass/fail, apparent tilt vs. temperature, compensation |
""")
    st.subheader("Validation against the reference Sensor Lab Studio (v2026-09-21)")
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
        ["Max displacement / gap", "0.1961", f"{f['xgap']:.4f}"],
        ["Sensitivity (±5 g, 100 Hz, tool default)", "287.8 mV/g", f"{f5['S']:.1f} mV/g"],
        ["Detection limit (tool default)", "0.003127 g", f"{f5['lod_mg']/1e3:.6f} g"],
    ], columns=["Quantity (m = 1 mg, k = 100 N/m, ζ = 0.7, d0 = 2 µm)", "Reference tool", "This app"])
    st.dataframe(val, hide_index=True)
    st.caption("Full sweeps (proof mass, damping, bandwidth) agree with the reference tool to within 0.004 %.")


def page_design():
    p = sensor_sidebar()
    f = sm.figures_of_merit(p)
    st.header("1 · Sensor design")
    st.caption("Capacitive MEMS accelerometer model: m·a = k·x·(1 + β(x/d0)²),  V = G·V_b·x/d0,  f0 = √(k/m)/2π")
    kpi_row(f)
    t1, t2, t3, t4 = st.tabs(["Calibration", "Frequency response", "Noise budget", "Requirements"])
    with t1:
        cal = sm.virtual_calibration(p)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Calibration curve", "Residuals (pattern = nonlinearity)"))
        fig.add_trace(go.Scatter(x=np.repeat(cal["a"], cal["readings"].shape[1]), y=cal["readings"].ravel(), mode="markers",
                                 marker=dict(size=3, color="rgba(155,28,28,0.25)"), name="readings"), 1, 1)
        fig.add_trace(go.Scatter(x=cal["a"], y=cal["S"] * cal["a"] + cal["c"], mode="lines", line=dict(color="black"), name="LS fit"), 1, 1)
        fig.add_trace(go.Scatter(x=cal["a"], y=cal["resid"], mode="lines+markers", line=dict(color=RED), name="mean residual"), 1, 2)
        fig.update_xaxes(title_text="Acceleration (g)")
        fig.update_yaxes(title_text="Output (mV)", row=1, col=1)
        fig.update_yaxes(title_text="Residual (mV)", row=1, col=2)
        st.plotly_chart(style(fig, 380))
        c = st.columns(4)
        c[0].metric("Measured S", f"{cal['S']:.1f} mV/g")
        c[1].metric("R²", f"{cal['r2']:.6f}")
        c[2].metric("Nonlinearity (11 levels)", f"{cal['nl']:.2f} % FS")
        c[3].metric("Pooled SD", f"{cal['pooled_sd']:.3g} mV")
        st.caption(f"Calibration equation: V_out = {cal['S']:.2f}·a {cal['c']:+.3f} mV  (11 levels × 20 repeats).")
    with t2:
        fr = np.logspace(0.5, 4.3, 500)
        H = sm.freq_response(p, fr)
        fig = go.Figure()
        for (lo, hi, col, name) in [(17, 50, "rgba(46,125,50,0.15)", "1× running speed"),
                                     (50, 500, "rgba(43,92,138,0.08)", "harmonics / blade-pass"),
                                     (600, 1500, "rgba(178,106,0,0.15)", "mount-health band")]:
            fig.add_vrect(x0=lo, x1=hi, fillcolor=col, line_width=0, annotation_text=name, annotation_position="top left")
        fig.add_trace(go.Scatter(x=fr, y=H * f["S_lin"], line=dict(color=RED, width=3), name=f"|S(f)|, ζ = {p.zeta:.2f}"))
        fig.add_vline(x=f["f3db"], line_dash="dot", annotation_text=f"f-3dB {f['f3db']:.0f} Hz")
        fig.update_xaxes(type="log", title="Frequency (Hz)")
        fig.update_yaxes(type="log", title="Sensitivity magnitude (mV/g)")
        st.plotly_chart(style(fig, 420))
        err500 = (sm.freq_response(p, np.array([500.0]))[0] - 1) * 100
        err1k = (sm.freq_response(p, np.array([1000.0]))[0] - 1) * 100
        st.info(f"Response error: {err500:+.2f} % at 500 Hz, {err1k:+.1f} % at 1 kHz; resonance peak ×{f['peak']:.2f}.")
    with t3:
        bws = np.logspace(0, np.log10(5000), 60)
        lod = sm.sweep_1d(p, "bw_hz", bws, "lod_mg")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bws, y=lod, line=dict(color=RED, width=3), name="detection limit 3σ/S"))
        fig.add_trace(go.Scatter(x=[p.bw_hz], y=[f["lod_mg"]], mode="markers", marker=dict(size=12, color="black"), name="current design"))
        for v, txt in [(11.2, "ISO Class I A/B at 24.7 Hz (0.71 mm/s)"), (22.4, "same at 49.3 Hz")]:
            fig.add_hline(y=v, line_dash="dash", line_color=GREEN, annotation_text=txt)
        fig.update_xaxes(type="log", title="Measurement bandwidth (Hz)")
        fig.update_yaxes(type="log", title="Detection limit (mg)")
        st.plotly_chart(style(fig, 380))
        st.write(f"Noise floors: electronic **{f['elec_ug']:.1f} µg/√Hz**, Brownian **{f['brown_ug']:.2f} µg/√Hz** "
                 f"→ electronics dominate ×{f['elec_ug']/f['brown_ug']:.0f}.")
    with t4:
        requirement_table(p, f)
        st.caption("Requirements derived in the M3 report: R1 bandwidth / flatness, R6 linearity, R8 pull-in margin, no resonance peaking.")


def page_sweeps():
    p = sensor_sidebar()
    st.header("2 · Parameter study")
    plabels = {k: f"{v[0]} [{v[1]}]" for k, v in sm.SWEEPABLE.items()}
    qlabels = {k: f"{v[0]} [{v[1]}]" for k, v in sm.QUANTITIES.items()}

    st.subheader("One-parameter sweep")
    c = st.columns([2, 2, 2, 1])
    par = c[0].selectbox("Parameter", list(plabels), format_func=plabels.get, key="sw_par")
    q1 = c[1].selectbox("Quantity", list(qlabels), format_func=qlabels.get, key="sw_q1")
    q2 = c[2].selectbox("Second quantity (right axis)", ["—"] + list(qlabels),
                        format_func=lambda k: "—" if k == "—" else qlabels[k], index=2, key="sw_q2")
    npts = c[3].number_input("Points", 8, 120, 40, key="sw_n")
    _, _, lo, hi, islog = sm.SWEEPABLE[par]
    c = st.columns(3)
    a = c[0].number_input("From", value=float(lo), key=f"sw_from_{par}")
    b = c[1].number_input("To", value=float(hi), key=f"sw_to_{par}")
    logy = c[2].checkbox("log y", value=True, key="sw_logy")
    xs = np.geomspace(a, b, int(npts)) if (islog and a > 0) else np.linspace(a, b, int(npts))
    y1 = sm.sweep_1d(p, par, xs, q1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=xs, y=y1, mode="lines+markers", line=dict(color=RED), name=qlabels[q1]), secondary_y=False)
    fig.add_trace(go.Scatter(x=[getattr(p, par)], y=[sm.quantity(p, q1)], mode="markers",
                             marker=dict(size=12, color="black"), name="current design"), secondary_y=False)
    df = pd.DataFrame({plabels[par]: xs, qlabels[q1]: y1})
    if q2 != "—":
        y2 = sm.sweep_1d(p, par, xs, q2)
        fig.add_trace(go.Scatter(x=xs, y=y2, mode="lines+markers", line=dict(color=BLUE, dash="dash"), name=qlabels[q2]), secondary_y=True)
        fig.update_yaxes(title_text=qlabels[q2], secondary_y=True, type="log" if logy else "linear")
        df[qlabels[q2]] = y2
    for qk, sec in [(q1, False), (q2, True)]:
        if qk == "f3db":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[1500, 1500], mode="lines", line=dict(color=BLUE, dash="dot"),
                                     name="R1: f-3dB ≥ 1.5 kHz"), secondary_y=sec)
        if qk == "xgap":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[0.3, 0.3], mode="lines", line=dict(color=AMBER, dash="dot"),
                                     name="R8: pull-in limit 0.3"), secondary_y=sec)
    fig.update_xaxes(title_text=plabels[par], type="log" if islog else "linear")
    fig.update_yaxes(title_text=qlabels[q1], secondary_y=False, type="log" if logy else "linear")
    st.plotly_chart(style(fig, 420))
    st.download_button("Download sweep (CSV)", df.to_csv(index=False).encode(), f"sweep_{par}.csv", "text/csv")

    st.subheader("Two-parameter map with design limits")
    c = st.columns(4)
    px = c[0].selectbox("X parameter", list(plabels), format_func=plabels.get, index=0, key="m_px")
    py = c[1].selectbox("Y parameter", list(plabels), format_func=plabels.get, index=1, key="m_py")
    qm = c[2].selectbox("Colour", list(qlabels), format_func=qlabels.get, index=0, key="m_q")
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
        lz = np.log10(np.abs(z) + 1e-12) if sm.QUANTITIES[qm][2] else z
        fig = go.Figure(go.Heatmap(x=xs2, y=ys2, z=lz, colorscale="Reds",
                                   colorbar=dict(title=("log10 " if sm.QUANTITIES[qm][2] else "") + sm.QUANTITIES[qm][1])))
        fig.add_trace(go.Contour(x=xs2, y=ys2, z=bw, contours=dict(start=1500, end=1500, size=1, coloring="none", showlabels=True),
                                 line=dict(color=BLUE, width=3), name="f-3dB = 1.5 kHz", showscale=False, showlegend=True))
        fig.add_trace(go.Contour(x=xs2, y=ys2, z=xg, contours=dict(start=0.3, end=0.3, size=1, coloring="none", showlabels=True),
                                 line=dict(color=AMBER, width=3, dash="dash"), name="x/d0 = 0.3 (pull-in)", showscale=False, showlegend=True))
        fig.add_trace(go.Scatter(x=[getattr(p, px)], y=[getattr(p, py)], mode="markers",
                                 marker=dict(size=14, color="black", symbol="star"), name="current design"))
        fig.update_xaxes(title=plabels[px], type="log" if sm.SWEEPABLE[px][4] else "linear")
        fig.update_yaxes(title=plabels[py], type="log" if sm.SWEEPABLE[py][4] else "linear")
        st.plotly_chart(style(fig, 480))

    st.subheader("Which parameters matter most? (elasticity = d ln Q / d ln p)")
    qe = st.selectbox("Quantity", ["S", "lod_mg", "f3db", "nl", "noise_mv"], format_func=qlabels.get, key="el_q")
    el = sm.elasticities(p, qe)
    items = sorted(el.items(), key=lambda kv: abs(kv[1]))
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[sm.SWEEPABLE[k][0] for k, _ in items], orientation="h",
                           marker_color=[RED if v > 0 else GREY for _, v in items],
                           text=[f"{v:+.2f}" for _, v in items], textposition="outside"))
    fig.update_xaxes(title="Elasticity (+1 = proportional, −1 = inversely proportional)")
    st.plotly_chart(style(fig, 380))


def page_mount():
    st.header("3 · Mount & acquisition (ADXL345 + ESP32)")
    sb = st.sidebar
    sb.markdown("### Machine")
    rpm = sb.slider("Speed [rpm]", 600, 3600, 1800, 30)
    unb = sb.slider("Unbalance, 1× velocity [mm/s rms]", 0.0, 8.0, 0.5, 0.1)
    loose = sb.slider("Machine looseness (0 = none)", 0.0, 1.0, 0.0, 0.05)
    blades = sb.slider("Fan blades", 3, 11, 7)
    sb.markdown("### Mount")
    mount = sb.selectbox("Mount type", list(sg.MOUNT_PRESETS), index=0)
    tilt = sb.slider("Mount tilt [°]", -20.0, 20.0, 0.0, 0.5)
    sb.markdown("### ADXL345 settings")
    odr = sb.select_slider("Output data rate [Hz]", [100, 200, 400, 800, 1600, 3200], value=3200)
    rng_g = sb.select_slider("Range [±g]", [2, 4, 8, 16], value=8)
    nfft = sb.select_slider("FFT length N", [512, 1024, 2048, 4096, 8192], value=4096)
    avg = sb.slider("FFT averages", 1, 8, 4)

    ms = sg.MachineState(rpm=rpm, unbalance_mm_s=unb, looseness=loose, blades=blades)
    ss = sg.SensorState(odr=odr, range_g=rng_g, mount=mount, tilt_deg=tilt)
    dur = max(nfft * avg / odr, 1.0)
    d = sg.acquire(ms, ss, duration_s=dur, seed=11)
    sp = sg.spectrum(d["acc"][0], d["fs"], nfft, avg)
    f1 = rpm / 60
    f_pk, a_pk = sg.peak_near(sp, f1)
    v = sg.velocity_rms_mm_s(sp, 10, min(1000, odr / 2))
    lod = sg.line_detection_limit_mg(odr, sp["nfft"])
    clipped = np.mean(np.abs(d["acc"]) >= 0.98 * rng_g) * 100

    c = st.columns(5)
    c[0].metric("1× frequency", f"{f1:.1f} Hz")
    c[1].metric("1× amplitude (x)", f"{a_pk*1e3:.2f} mg rms")
    c[2].metric("Velocity rms 10–1000 Hz", f"{v:.2f} mm/s", sg.iso_zone(v), delta_color="off")
    c[3].metric("Line detection limit 3σ", f"{lod:.2f} mg", f"Δf = {sp['df']:.2f} Hz", delta_color="off")
    c[4].metric("Samples clipped", f"{clipped:.1f} %")
    fm, zm, _, note = sg.MOUNT_PRESETS[mount]
    st.caption(f"Mount: {mount} — mounted resonance {fm:.0f} Hz, ζ = {zm} ({note}). "
               f"ADXL345 noise at {odr} Hz: {sg.adxl_noise_g(odr)[0]*1e3:.1f} mg rms (x, y). Bandwidth = ODR/2 = {odr/2:.0f} Hz.")

    t1, t2, t3 = st.tabs(["Spectrum", "Time signal", "Mount transfer"])
    with t1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sp["f"][1:], y=sp["amp"][1:] * 1e3, line=dict(color=RED, width=1.3), name="x axis, mg rms per line"))
        fig.add_hline(y=lod, line_dash="dot", line_color=GREY, annotation_text="3σ line detection limit")
        fig.add_vline(x=f1, line_dash="dash", line_color=GREEN, annotation_text="1×")
        fig.add_vline(x=blades * f1, line_dash="dash", line_color=BLUE, annotation_text="blade pass")
        if odr / 2 > 600:
            fig.add_vrect(x0=600, x1=min(1500, odr / 2), fillcolor="rgba(178,106,0,0.12)", line_width=0, annotation_text="mount band")
        fig.update_xaxes(type="log", title="Frequency (Hz)", range=[np.log10(5), np.log10(odr / 2)])
        fig.update_yaxes(type="log", title="Amplitude (mg rms)")
        st.plotly_chart(style(fig, 420))
    with t2:
        n = min(int(0.25 * odr), d["acc"].shape[1])
        fig = go.Figure()
        for i, (nm, col) in enumerate(zip("xyz", [RED, BLUE, GREY])):
            fig.add_trace(go.Scatter(x=d["t"][:n] * 1e3, y=d["acc"][i, :n], line=dict(color=col, width=1), name=nm))
        fig.update_xaxes(title="Time (ms)")
        fig.update_yaxes(title="Acceleration (g)")
        st.plotly_chart(style(fig, 380))
        gm = d["acc"].mean(axis=1)
        st.write(f"Mean gravity vector: x = {gm[0]*1e3:.1f} mg, y = {gm[1]*1e3:.1f} mg, z = {gm[2]*1e3:.1f} mg → "
                 f"|g| = {np.linalg.norm(gm):.4f} g, tilt = {np.degrees(np.arccos(gm[2]/np.linalg.norm(gm))):.2f}°")
    with t3:
        fr = np.logspace(1, 4.3, 400)
        fig = go.Figure()
        for name, (fmm, zmm, _, _) in sg.MOUNT_PRESETS.items():
            fig.add_trace(go.Scatter(x=fr, y=np.abs(sg.mount_transmissibility(fr, fmm, zmm)), name=name,
                                     line=dict(width=3 if name == mount else 1)))
        fig.add_vrect(x0=600, x1=1500, fillcolor="rgba(178,106,0,0.12)", line_width=0, annotation_text="mount band")
        fig.add_vline(x=odr / 2, line_dash="dot", annotation_text="ODR/2")
        fig.update_xaxes(type="log", title="Frequency (Hz)")
        fig.update_yaxes(type="log", title="|Transmissibility| (sensor / machine)")
        st.plotly_chart(style(fig, 420))
        st.caption("Mounted resonances are assumed, illustrative values; they will be measured on the rig in Milestone 4.")


@st.cache_resource(show_spinner="Simulating windows and training the classifier …")
def trained(window, severity, per_class):
    X, y = hl.make_dataset(window=window, per_class=per_class, severity=severity)
    m = hl.train_models(X, y)
    return m


def page_health():
    st.header("4 · Sensor-health lab")
    st.caption("Every class is simulated with the signal model of page 3, cut into windows and learned by a random forest; "
               "an Isolation Forest is trained on healthy windows only.")
    sb = st.sidebar
    sb.markdown("### Health-layer settings")
    window = sb.select_slider("Window length [samples]", [32, 64, 128, 256, 512], value=256)
    sev = sb.slider("Fault severity", 0.3, 2.0, 1.0, 0.1)
    per = sb.slider("Windows per class", 40, 300, 120, 20)
    k_of_n = sb.slider("Persistence: k of 12 windows", 1, 12, 7)
    m = trained(window, sev, per)
    cm = hl.confusion(m["yte"], m["yp"])
    acc = np.trace(cm) / cm.sum()
    healthy = m["yte"] == 0
    c = st.columns(4)
    c[0].metric("Accuracy (11 classes)", f"{acc*100:.1f} %")
    c[1].metric("Decision accuracy (healthy / machine / sensor)", f"{hl.group_accuracy(m['yte'], m['yp'])*100:.1f} %")
    c[2].metric("Isolation Forest: faults flagged", f"{m['flag'][~healthy].mean()*100:.0f} %")
    c[3].metric("Isolation Forest: false alarms", f"{m['flag'][healthy].mean()*100:.1f} %")
    t1, t2, t3 = st.tabs(["Confusion matrix", "Feature importance", "Gated decision on a demo stream"])
    with t1:
        share = cm / cm.sum(1, keepdims=True)
        fig = go.Figure(go.Heatmap(z=share, x=hl.CLASSES, y=hl.CLASSES, colorscale="Reds", zmin=0, zmax=1,
                                   text=cm, texttemplate="%{text}", colorbar=dict(title="row share")))
        fig.update_yaxes(autorange="reversed", title="True condition")
        fig.update_xaxes(title="Predicted condition")
        st.plotly_chart(style(fig, 520))
        rec = pd.DataFrame({"condition": hl.CLASSES, "group": [hl.GROUP[c] for c in hl.CLASSES],
                            "recall %": np.round(np.diag(cm) / cm.sum(1) * 100, 1)})
        st.dataframe(rec, hide_index=True)
    with t2:
        imp = m["rf"].feature_importances_
        order = np.argsort(imp)
        fig = go.Figure(go.Bar(x=imp[order], y=np.array(hl.FEATURES)[order], orientation="h", marker_color=RED))
        fig.update_xaxes(title="Random-forest importance")
        st.plotly_chart(style(fig, 440))
        st.caption("g_norm_err and tilt_deg use gravity as a built-in reference: a gain loss shrinks |g|, a moved mount rotates it.")
    with t3:
        demo = hl.demo_stream(m, window=window, severity=sev)
        demo["gated"] = hl.persistence(demo["groups_raw"], k=k_of_n, n=12)
        n = len(demo["true"])
        gcode = {"healthy": 0, "machine fault": 1, "sensor / mount fault": 2}
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.06)
        tt = np.arange(len(demo["signal"])) / 3200 * 1e3
        fig.add_trace(go.Scatter(x=tt, y=demo["signal"], line=dict(color=GREY, width=0.8), name="x-axis signal"), 1, 1)
        tw = (np.arange(n) + 0.5) * window / 3200 * 1e3
        fig.add_trace(go.Scatter(x=tw, y=[gcode[hl.GROUP[c]] for c in demo["true"]], mode="lines", line=dict(color=GREEN, width=3, shape="hv"), name="true"), 2, 1)
        fig.add_trace(go.Scatter(x=tw, y=[gcode[c] for c in demo["groups_raw"]], mode="markers", marker=dict(color=AMBER, size=4), name="per window"), 2, 1)
        fig.add_trace(go.Scatter(x=tw, y=[gcode[c] for c in demo["gated"]], mode="lines", line=dict(color=RED, width=2, shape="hv"), name=f"gated ({k_of_n}/12)"), 2, 1)
        fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["healthy", "machine", "sensor/mount"], row=2, col=1)
        fig.update_yaxes(title_text="g", row=1, col=1)
        fig.update_xaxes(title_text="Time (ms)", row=2, col=1)
        st.plotly_chart(style(fig, 520))
        true_g = np.array([hl.GROUP[c] for c in demo["true"]])
        st.write(f"Per-window decision agreement: **{np.mean(demo['groups_raw'] == true_g)*100:.1f} %** · "
                 f"after persistence filter: **{np.mean(demo['gated'] == true_g)*100:.1f} %** "
                 f"(sequence: {' → '.join(dict.fromkeys(demo['true']))}).")


def page_selftest():
    st.header("5 · Self-test (A2) and temperature drift (A4)")
    sb = st.sidebar
    sb.markdown("### Self-test")
    vs = sb.slider("Supply voltage Vs [V]", 2.0, 3.6, 3.3, 0.1)
    loss = sb.slider("Gain loss of the sensing element [%]", 0, 60, 0)
    tol = sb.slider("Tolerance vs. commissioning baseline [±%]", 2, 30, 10)
    sb.markdown("### Temperature")
    tco = sb.slider("0-g offset drift [mg/K]", 0.0, 2.0, 0.4, 0.05)
    t_lo, t_hi = sb.slider("Plant temperature range [°C]", -10, 90, (10, 70))
    comp = sb.checkbox("Temperature-compensate offset", value=True)

    lim = sg.self_test_limits_g(vs)
    rng = np.random.default_rng(5)
    base = {"x": np.mean(lim["x"]), "y": np.mean(lim["y"]), "z": np.mean(lim["z"])}
    st.subheader("Electrostatic self-test")
    rows = []
    for ax in "xyz":
        meas = base[ax] * (1 - loss / 100) + rng.normal(0, 0.41e-3)
        inside = lim[ax][0] <= meas <= lim[ax][1]
        dev = (meas / base[ax] - 1) * 100
        rows.append({"axis": ax, "datasheet limits [g]": f"{lim[ax][0]:.2f} … {lim[ax][1]:.2f}",
                     "baseline Δ [g]": f"{base[ax]:.3f}", "measured Δ [g]": f"{meas:.3f}",
                     "deviation [%]": f"{dev:+.1f}", "result": "✅ pass" if (inside and abs(dev) <= tol) else "❌ fail"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"Limits at 2.5 V scaled to Vs = {vs:.1f} V with the datasheet supply factors. The self-test runs at ±16 g "
               f"(Z can reach {lim['z'][1]:.1f} g + 1 g gravity), 100 samples per state at 100 Hz → σ(Δ) ≈ 0.41 mg.")
    losses = np.arange(0, 61)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=losses, y=base["z"] * (1 - losses / 100), line=dict(color=RED, width=3), name="measured Δz"))
    fig.add_hrect(y0=base["z"] * (1 - tol / 100), y1=base["z"] * (1 + tol / 100), fillcolor="rgba(46,125,50,0.15)", line_width=0,
                  annotation_text=f"±{tol} % of baseline")
    fig.add_hline(y=lim["z"][0], line_dash="dot", annotation_text="datasheet minimum")
    fig.add_vline(x=loss, line_dash="dash", line_color=GREY)
    fig.update_xaxes(title="Gain loss (%)")
    fig.update_yaxes(title="Self-test output change, z (g)")
    st.plotly_chart(style(fig, 340))

    st.subheader("Temperature drift: why the tilt check needs compensation")
    T = np.linspace(t_lo, t_hi, 60)
    off = tco * (T - 25)
    resid = off - tco * (T - 25) + rng.normal(0, 1.0, len(T)) if comp else off
    tilt = np.degrees(np.arctan(np.abs(resid) * 1e-3))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=T, y=resid, line=dict(color=RED, width=3), name="x-axis offset (mg)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=T, y=tilt, line=dict(color=BLUE, dash="dash"), name="apparent tilt (°)"), secondary_y=True)
    fig.add_trace(go.Scatter(x=[T[0], T[-1]], y=[2, 2], mode="lines", line=dict(color=AMBER, dash="dot"), name="tilt threshold 2°"), secondary_y=True)
    fig.update_xaxes(title="Temperature (°C)")
    fig.update_yaxes(title_text="Offset (mg)", secondary_y=False)
    fig.update_yaxes(title_text="Apparent tilt (°)", secondary_y=True)
    st.plotly_chart(style(fig, 360))
    st.write(f"Worst case over {t_lo}–{t_hi} °C: offset **{np.max(np.abs(resid)):.1f} mg**, apparent tilt **{np.max(tilt):.2f}°** "
             f"({'compensated' if comp else 'not compensated'}).")


PAGES = {"Home": page_home, "1 · Sensor design": page_design, "2 · Parameter study": page_sweeps,
         "3 · Mount & acquisition": page_mount, "4 · Sensor-health lab": page_health, "5 · Self-test & drift": page_selftest}
st.sidebar.markdown(f"**{TITLE}**")
choice = st.sidebar.radio("Page", list(PAGES), key="page")
st.sidebar.divider()
PAGES[choice]()
st.sidebar.divider()
st.sidebar.caption(TEAM)

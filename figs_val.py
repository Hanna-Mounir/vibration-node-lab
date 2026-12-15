"""
Figures of the Milestone 4 page (Prototype & Testing). Same styling and export helpers as figs.py; no Streamlit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sensor_model as sm
import signal_model as sg
import health as hl
import validation as va
from figs import pal, style, vline, hline, vband

GCODE = {"healthy": 0, "machine fault": 1, hl.SENSOR: 2}
GLAB = ["healthy", "machine alarm", "check sensor"]


def fig_demo(cv: dict, mode="light"):
    """One plant sequence seen by a conventional level-alarm node and by our node."""
    P = pal(mode)
    d = cv["demo"]
    fs, window = 3200, d["window"]
    n = cv["n"]
    tw = (np.arange(n) + 0.5) * window / fs
    sig = d["signal"]
    tt = np.arange(len(sig)) / fs
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.36, 0.32, 0.32], vertical_spacing=0.08,
                        subplot_titles=("", "Conventional node — vibration-level alarm", "Our node — health layer + gate"))
    fig.add_trace(go.Scatter(x=tt[::2], y=sig[::2], line=dict(color=P["neu"], width=0.7), name="x-axis signal",
                             showlegend=False), 1, 1)
    true_y = [GCODE[g] for g in cv["true_g"]]
    for row, dec, name, col in ((2, cv["conv"], "conventional node", P["warn"]), (3, cv["gated"], "our node", P["pri"])):
        fig.add_trace(go.Scatter(x=tw, y=true_y, mode="lines", line=dict(color=P["ok"], width=7, shape="hv"), opacity=0.35,
                                 name="true condition", legendgroup="true", showlegend=row == 2), row, 1)
        fig.add_trace(go.Scatter(x=tw, y=[GCODE[g] for g in dec], mode="lines", line=dict(color=col, width=2.6, shape="hv"),
                                 name=name), row, 1)
        fig.update_yaxes(tickvals=[0, 1, 2], ticktext=GLAB, range=[-0.4, 2.4], row=row, col=1)
    # mark the windows in which a sensor/mount fault is shown as a machine alarm
    bad = (cv["true_g"] == hl.SENSOR) & (cv["conv"] == "machine fault")
    if bad.any():
        fig.add_trace(go.Scatter(x=tw[bad], y=np.ones(bad.sum()), mode="markers",
                                 marker=dict(color=P["bad"], size=7, symbol="x"), name="false machine alarm"), 2, 1)
    # condition labels along the top
    runs, start = [], 0
    for i in range(1, n + 1):
        if i == n or d["true"][i] != d["true"][start]:
            runs.append((d["true"][start], tw[start] - 0.5 * window / fs, tw[i - 1] + 0.5 * window / fs))
            start = i
    for name, a, b in runs:
        fig.add_vrect(x0=a, x1=b, line_width=0, fillcolor=P["b_mount"] if hl.GROUP[name] == hl.SENSOR else
                      (P["b_harm"] if hl.GROUP[name] == "machine fault" else "rgba(0,0,0,0)"), layer="below")
        fig.add_annotation(x=(a + b) / 2, y=0.99, xref="x", yref="y domain", text=f"<b>{name}</b>", showarrow=False,
                           yanchor="top", font=dict(size=11, color=P["text"]))
    fig.update_yaxes(title_text="x signal (g)", row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig = style(fig, mode, 680, "Same plant, two nodes", top=100)
    df = pd.DataFrame({"window": np.arange(n), "time (s)": tw, "true condition": d["true"], "true group": cv["true_g"],
                       "conventional node": cv["conv"], "our node (M4 gate)": cv["gated"], "our node (M3 gate)": cv["gated_m3"]})
    return fig, df


def fig_freq(ode: dict, mode="light"):
    P = pal(mode)
    f = ode["f"]
    fl = np.geomspace(f.min(), f.max(), 400)
    p = va.DESIGN
    r = fl / ode["f0_th"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.07)
    fig.add_trace(go.Scatter(x=fl, y=sm.freq_response(p, fl), line=dict(color=P["neu"], width=2), name="closed form"), 1, 1)
    fig.add_trace(go.Scatter(x=f, y=ode["gain"], mode="markers", marker=dict(color=P["pri"], size=7, symbol="circle-open",
                                                                             line=dict(width=2)),
                             name="time-domain simulation (RK4)"), 1, 1)
    fig.add_trace(go.Scatter(x=fl, y=-np.degrees(np.arctan2(2 * p.zeta * r, 1 - r ** 2)), line=dict(color=P["neu"], width=2),
                             showlegend=False, name="closed form (phase)"), 2, 1)
    fig.add_trace(go.Scatter(x=f, y=ode["phase"], mode="markers", marker=dict(color=P["pri"], size=7, symbol="circle-open",
                                                                              line=dict(width=2)),
                             showlegend=False, name="simulation (phase)"), 2, 1)
    for x, t in ((500, "500 Hz (R1 flatness)"), (ode["f3_sim"], f"f−3dB {ode['f3_sim']:.0f} Hz")):
        fig.add_vline(x=x, line_dash="dot", line_color=P["warn"], line_width=1.3)
        fig.add_annotation(x=np.log10(x), y=1, xref="x", yref="paper", text=t, showarrow=False, xanchor="left", yanchor="top",
                           xshift=3, font=dict(size=11, color=P["warn"]))
    fig.add_hline(y=1 / np.sqrt(2), line_dash="dot", line_color=P["neu"], line_width=1, row=1, col=1)
    fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=2, col=1)
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_yaxes(title_text="|H| (output / static)", row=1, col=1)
    fig.update_yaxes(title_text="Phase (°)", tickvals=[0, -45, -90, -135, -180], row=2, col=1)
    df = pd.DataFrame({"frequency (Hz)": f, "gain simulated": ode["gain"], "gain closed form": ode["theory"],
                       "phase simulated (deg)": ode["phase"], "phase closed form (deg)": ode["phase_th"]})
    return style(fig, mode, 500, "T1–T3 · Equation of motion vs closed form"), df


def fig_brownian(br: dict, mode="light"):
    P = pal(mode)
    p = va.DESIGN
    f, psd = br["f"], br["psd"]
    m = (f >= 10) & (f <= 2500)
    w0 = 2 * np.pi * sm.natural_frequency(p)
    a = np.sqrt(psd[m]) * w0 ** 2 / sm.freq_response(p, f[m]) / sm.G0 * 1e6
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f[m], y=a, line=dict(color=P["pri"], width=1.6), name="Langevin simulation"))
    fig.add_trace(go.Scatter(x=[f[m][0], f[m][-1]], y=[br["a_n_th"]] * 2, line=dict(color=P["neu"], width=2.5, dash="dash"),
                             name=f"closed form √(4kTω0/(mQ)) = {br['a_n_th']:.3f} µg/√Hz"))
    vband(fig, 20, 200, P["pass_band"], "band used for T6", color=P["ok"])
    fig.update_xaxes(type="log", title="Frequency (Hz)")
    fig.update_yaxes(title="Equivalent acceleration noise (µg/√Hz)", range=[0, 2.4])
    df = pd.DataFrame({"frequency (Hz)": f[m], "simulated (ug/sqrt(Hz))": a, "closed form (ug/sqrt(Hz))": br["a_n_th"]})
    return style(fig, mode, 400, "T5–T6 · Thermal noise of the proof mass"), df


def fig_adxl(nz: pd.DataFrame, mode="light"):
    P = pal(mode)
    odr = np.geomspace(100, 3200, 50)
    fig = go.Figure()
    for ax, i, col in (("x", 0, P["pri"]), ("z", 2, P["sec"])):
        fig.add_trace(go.Scatter(x=odr, y=sg.NOISE_LSB_100HZ[i] * np.sqrt(odr / 100), line=dict(color=col, width=2, dash="dash"),
                                 name=f"datasheet, {ax} axis"))
        fig.add_trace(go.Scatter(x=nz.odr, y=nz[f"{ax}_sim"], mode="markers", marker=dict(color=col, size=10, symbol="diamond"),
                                 name=f"simulated, {ax} axis"))
    fig.update_xaxes(type="log", title="Output data rate (Hz)")
    fig.update_yaxes(type="log", title="Noise (LSB r.m.s.)")
    return style(fig, mode, 400, "D1–D2 · ADXL345 noise vs datasheet"), nz.rename(columns={
        "odr": "ODR (Hz)", "x_sim": "x simulated (LSB)", "x_ds": "x datasheet (LSB)", "z_sim": "z simulated (LSB)",
        "z_ds": "z datasheet (LSB)", "x_err": "x error (%)", "z_err": "z error (%)"})


def fig_iso(sw: pd.DataFrame, iso: pd.DataFrame, vn: float, mode="light"):
    P = pal(mode)
    v = np.geomspace(0.1, 10, 200)
    fig = go.Figure()
    zones = [(0.1, 0.71, "A"), (0.71, 1.8, "B"), (1.8, 4.5, "C"), (4.5, 10, "D")]
    fills = [P["b_speed"], P["b_harm"], P["b_mount"], "rgba(190,18,60,0.07)"]
    for (a, b, z), fc in zip(zones, fills):
        vband(fig, a, b, fc, f"zone {z}", color=P["neu"])
    fig.add_trace(go.Scatter(x=v, y=v, line=dict(color=P["neu"], width=1.4, dash="dot"), name="ideal (output = input)"))
    fig.add_trace(go.Scatter(x=v, y=np.hypot(v, vn), line=dict(color=P["neu"], width=2.4),
                             name=f"prediction √(v² + {vn:.2f}²)"))
    fig.add_trace(go.Scatter(x=sw.v_in, y=sw.v_sim, mode="markers", marker=dict(color=P["pri"], size=8, symbol="circle-open",
                                                                                line=dict(width=2)),
                             name="full-chain simulation"))
    fig.add_trace(go.Scatter(x=iso.v_in, y=iso.v_sim, mode="markers", marker=dict(color=P["marker"], size=12, symbol="diamond"),
                             name="test points S1–S2"))
    fig.update_xaxes(type="log", title="Injected 1× velocity (mm/s r.m.s.)")
    fig.update_yaxes(type="log", title="Velocity read by the node, 10–1000 Hz (mm/s)")
    df = sw.rename(columns={"v_in": "injected (mm/s)", "v_sim": "simulated (mm/s)", "v_pred": "predicted (mm/s)"})
    return style(fig, mode, 450, "S1–S2 · ISO 10816-1 velocity end to end"), df


def fig_gates(gs: pd.DataFrame, mode="light"):
    P = pal(mode)
    cols = [P["warn"], P["neu"], P["pri"]]
    fig = go.Figure()
    for node, col in zip(va.GATES, cols):
        d = gs[gs.Node == node]
        fig.add_trace(go.Bar(x=[f"severity {s:g}" for s in d.Severity], y=d["False machine alarm (windows)"], name=node,
                             marker_color=col, text=d["False machine alarm (windows)"], textposition="outside"))
    fig.update_layout(barmode="group", bargap=0.3)
    ymax = float(gs["False machine alarm (windows)"].max())
    fig.update_yaxes(title="Machine alarm during a sensor fault (windows)", range=[0, ymax * 1.18])
    n = int(gs["Sensor/mount-fault windows"].iloc[0])
    return style(fig, mode, 400, f"R7 · False machine alarms (of {n} sensor-fault windows each)"), gs


def fig_bench(b: dict, mode="light"):
    """Measured spectrum (x and y combined), shown as r.m.s. per line so that it compares with R2 and the line limit."""
    P = pal(mode)
    f, a = b["f"], b["amp_xy"] / np.sqrt(2)
    m = (f >= 5) & (f <= 1550)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f[m], y=a[m], line=dict(color=P["pri"], width=1.3), name="measured spectrum (x, y)"))
    vline(fig, b["f_tach"], f"fan 1× by tachometer {b['f_tach']:.2f} Hz", color=P["ok"])
    hline(fig, va.ISO_AB_MG_24_7, f"R2 target {va.ISO_AB_MG_24_7:.1f} mg", color=P["bad"])
    hline(fig, b["lod"]["x"], f"measured 3σ line limit, x: {b['lod']['x']:.2f} mg", color=P["warn"], anchor="left")
    fig.update_xaxes(type="log", title="Frequency (Hz)")
    fig.update_yaxes(type="log", title="Amplitude (mg r.m.s.)")
    df = pd.DataFrame({"frequency (Hz)": f[m], "amplitude x-y (mg rms)": a[m]})
    return style(fig, mode, 420, "M1–M2 · Bench recording, real ADXL345 next to the fan"), df


def results_html(df: pd.DataFrame, pill) -> list:
    """Rows of the results table with pass/fail pills (HTML-safe cells)."""
    import html
    rows = []
    for r in df.itertuples():
        rows.append((f"<b>{r.ID}</b>", html.escape(r.Test), html.escape(r.Conditions), html.escape(r.Reference),
                     f"<span class='num'>{html.escape(str(r.Predicted))}</span>",
                     f"<span class='num'>{html.escape(str(r.Result))}</span> {html.escape(r.Unit)}",
                     html.escape(str(r.Error)), pill(r.Passed, "pass", "fail")))
    return rows

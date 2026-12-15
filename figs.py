"""
Figures, computations and exports shared by the app pages and the downloadable report.
Pure Python (numpy / pandas / plotly / scikit-learn) — no Streamlit, so it can be tested on its own.
"""
from __future__ import annotations
from dataclasses import replace
import io
import json
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sensor_model as sm
import signal_model as sg
import health as hl

# ------------------------------------------------------------------------------------------ palettes
# Two palettes: neon on deep navy for dark mode, deeper inks of the same hues for light mode / print.
PAL = {
    "dark": dict(pri="#22D3EE", sec="#A78BFA", neu="#94A3B8", ok="#34D399", warn="#FBBF24", bad="#FB7185",
                 blue="#60A5FA", text="#DCEBFA", title="#7DEBFF", grid="rgba(125,211,252,0.10)",
                 axis="rgba(125,211,252,0.35)", template="plotly_dark", marker="#FBBF24",
                 b_speed="rgba(52,211,153,0.10)", b_harm="rgba(96,165,250,0.08)", b_mount="rgba(251,191,36,0.12)",
                 pass_band="rgba(52,211,153,0.12)",
                 heat=[[0.0, "rgba(34,211,238,0.03)"], [0.35, "rgba(34,211,238,0.30)"], [0.7, "#0EA5E9"], [1.0, "#A5F3FC"]],
                 dots="rgba(34,211,238,0.28)"),
    "light": dict(pri="#0E7490", sec="#6D28D9", neu="#475569", ok="#047857", warn="#B45309", bad="#BE123C",
                  blue="#1D4ED8", text="#0B1726", title="#0B3954", grid="rgba(14,116,144,0.10)",
                  axis="rgba(11,23,38,0.35)", template="plotly_white", marker="#BE123C",
                  b_speed="rgba(4,120,87,0.09)", b_harm="rgba(29,78,216,0.06)", b_mount="rgba(180,83,9,0.10)",
                  pass_band="rgba(4,120,87,0.12)",
                  heat=[[0.0, "rgba(14,116,144,0.03)"], [0.35, "rgba(14,116,144,0.30)"], [0.7, "#0E7490"], [1.0, "#083344"]],
                  dots="rgba(14,116,144,0.25)"),
}
# Charts use system fonts only: Plotly measures legend text when it draws, so a web font that arrives later
# would widen the text and make legend entries overlap.
FONT = "Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
HEAD_FONT = "Segoe UI Semibold, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"


def pal(mode: str) -> dict:
    return PAL["dark" if mode == "dark" else "light"]


# ------------------------------------------------------------------------------------------ styling
_LOG_VALS = [m * 10.0 ** e for e in range(-6, 8) for m in (1, 2, 5)]


def _tick_label(v: float) -> str:
    return f"{v / 1e3:g}k" if v >= 1e4 else f"{v:g}"


def _log_ticks(ax):
    if ax.type == "log":
        ax.update(tickmode="array", tickvals=_LOG_VALS, ticktext=[_tick_label(v) for v in _LOG_VALS], dtick=None)


def style(fig, mode="light", h=400, title=None, legend_y=1.02, top=None):
    P = pal(mode)
    fig.update_layout(
        template=P["template"], height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title.upper(), font=dict(family=HEAD_FONT, size=17, color=P["title"]), y=0.985, yanchor="top", x=0.01)
        if title else None,
        font=dict(family=FONT, size=13, color=P["text"]),
        margin=dict(l=64, r=28, t=top or (92 if title else 40), b=54),
        legend=dict(orientation="h", yanchor="bottom", y=legend_y, x=0, font=dict(size=12, family=FONT), bgcolor="rgba(0,0,0,0)",
                    itemsizing="constant", tracegroupgap=6),
        colorway=[P["pri"], P["sec"], P["neu"], P["ok"], P["warn"], P["bad"]],
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(showline=True, linecolor=P["axis"], gridcolor=P["grid"], zerolinecolor=P["grid"], mirror=False)
    fig.update_yaxes(showline=True, linecolor=P["axis"], gridcolor=P["grid"], zerolinecolor=P["grid"])
    fig.for_each_xaxis(_log_ticks)
    fig.for_each_yaxis(_log_ticks)
    fig.update_annotations(font_family=FONT)
    return fig


def _ann(v, log):
    return float(np.log10(v)) if log else v


def vline(fig, x, text=None, color="#888", dash="dot", logx=True):
    """Shapes on log axes take data values, annotations take log10 values — so they are added separately."""
    fig.add_vline(x=x, line_dash=dash, line_color=color, line_width=1.3)
    if text:
        fig.add_annotation(x=_ann(x, logx), y=1, xref="x", yref="paper", text=text, showarrow=False,
                           xanchor="left", yanchor="top", xshift=3, font=dict(size=11, color=color))


def hline(fig, y, text=None, color="#888", dash="dot", logy=True, anchor="right"):
    fig.add_hline(y=y, line_dash=dash, line_color=color, line_width=1.3)
    if text:
        fig.add_annotation(x=1 if anchor == "right" else 0, y=_ann(y, logy), xref="paper", yref="y", text=text,
                           showarrow=False, xanchor=anchor, yanchor="bottom", font=dict(size=11, color=color))


def vband(fig, x0, x1, fill, text=None, logx=True, color="#888"):
    fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, line_width=0, layer="below")
    if text:
        fig.add_annotation(x=_ann(x0, logx), y=1, xref="x", yref="paper", text=text, showarrow=False,
                           xanchor="left", yanchor="top", xshift=3, yshift=-2, font=dict(size=11, color=color))


# ------------------------------------------------------------------------------------------ export helpers
def fig_to_df(fig) -> pd.DataFrame:
    """Long-format table of every trace in a figure (series, x, y[, z])."""
    rows = []
    for i, t in enumerate(fig.data):
        name = t.name or f"trace {i + 1}"
        if t.type == "heatmap":
            z = np.asarray(t.z, dtype=float)
            xs = list(t.x) if t.x is not None else list(range(z.shape[1]))
            ys = list(t.y) if t.y is not None else list(range(z.shape[0]))
            for yi, yv in enumerate(ys):
                for xi, xv in enumerate(xs):
                    rows.append(dict(series=name, x=xv, y=yv, z=z[yi, xi]))
        elif t.type == "contour":
            continue
        else:
            x = list(t.x) if t.x is not None else []
            y = list(t.y) if t.y is not None else []
            for xv, yv in zip(x, y):
                rows.append(dict(series=name, x=xv, y=yv))
    return pd.DataFrame(rows)


def fig_html(fig, title="chart") -> str:
    return fig.to_html(include_plotlyjs="cdn", full_html=True, config={"displaylogo": False},
                       default_width="100%", default_height="100%").replace("<head>", f"<head><title>{title}</title>", 1)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------------------------------ sensor lab
SWEEP_LABEL = {k: f"{v[0]} [{v[1]}]" for k, v in sm.SWEEPABLE.items()}
Q_LABEL = {k: f"{v[0]} [{v[1]}]" for k, v in sm.QUANTITIES.items()}


def fig_calibration(p, cal, mode="light", show_readings=True, err_k=0.0):
    P = pal(mode)
    a, R = cal["a"], cal["readings"]
    A = np.repeat(a, R.shape[1])
    fig = make_subplots(rows=1, cols=3, column_widths=[0.42, 0.29, 0.29], horizontal_spacing=0.08,
                        subplot_titles=("Calibration curve", "Residuals (pattern = nonlinearity)", "SD at each level"))
    if show_readings:
        fig.add_trace(go.Scatter(x=A, y=R.ravel(), mode="markers", marker=dict(size=3, color=P["dots"]),
                                 name="individual readings"), 1, 1)
    err = dict(type="data", array=err_k * cal["sd"], visible=err_k > 0, color=P["pri"], thickness=1.2, width=4)
    fig.add_trace(go.Scatter(x=a, y=cal["mean"], mode="markers", marker=dict(size=7, color=P["pri"]), error_y=err,
                             name="level mean" + (f" ± {err_k:g} SD" if err_k > 0 else "")), 1, 1)
    fig.add_trace(go.Scatter(x=a, y=cal["S"] * a + cal["c"], mode="lines", line=dict(color=P["sec"], width=2),
                             name="calibration fit"), 1, 1)
    fig.add_trace(go.Scatter(x=a, y=cal["resid"], mode="lines+markers", line=dict(color=P["pri"]), name="residual",
                             showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=a, y=cal["sd"], mode="lines+markers", line=dict(color=P["pri"]), name="SD",
                             showlegend=False), 1, 3)
    fig.add_hline(y=0, line_color=P["neu"], row=1, col=2)
    fig.add_trace(go.Scatter(x=[a[0], a[-1]], y=[cal["pooled_sd"]] * 2, mode="lines", line=dict(color=P["sec"], dash="dash", width=2),
                             name=f"pooled SD = {cal['pooled_sd']:.2f} mV"), 1, 3)
    fig.update_xaxes(title_text="Acceleration (g)")
    fig.update_yaxes(title_text="Output (mV)", row=1, col=1)
    fig.update_yaxes(title_text="Residual (mV)", row=1, col=2)
    fig.update_yaxes(title_text="SD (mV)", row=1, col=3)
    return style(fig, mode, 440, legend_y=1.14, top=88)


def calibration_tables(p, cal):
    a, R = cal["a"], cal["readings"]
    n = R.size
    A = np.repeat(a, R.shape[1])
    resid_all = R.ravel() - (cal["S"] * A + cal["c"])
    s_res = np.sqrt(np.sum(resid_all ** 2) / (n - 2))
    se_s = s_res / np.sqrt(np.sum((A - A.mean()) ** 2))
    fs = abs(cal["S"]) * (p.a_max - p.a_min)
    snr = 20 * np.log10(fs / cal["pooled_sd"])
    ds = pd.DataFrame([
        ["Sensitivity S", f"{cal['S']:.4g}", "mV/g", "slope of the calibration curve"],
        ["Standard error of S", f"{se_s:.3g}", "mV/g", "from the regression"],
        ["Full-scale output", f"{fs:.4g}", "mV", "S × span"],
        ["Pooled standard deviation", f"{cal['pooled_sd']:.4g}", "mV", "RMS of the level SDs"],
        ["Repeatability (±2σ)", f"{2 * cal['sd'].max() / fs * 100:.3g}", "% FS", "2 × max SD / FS"],
        ["Nonlinearity", f"{cal['nl']:.3g}", "% FS", "max level-mean deviation from the line"],
        ["Resolution (1σ)", f"{cal['pooled_sd'] / abs(cal['S']) * 1e3:.3g}", "mg", "σ / S"],
        ["Limit of detection (3σ₀/S)", f"{cal['lod_mg']:.3g}", "mg", "σ₀ = SD at the level nearest 0 g"],
        ["Signal-to-noise at full scale", f"{snr:.1f}", "dB", "20 log(FS/σ)"],
        ["Dynamic range", f"{20 * np.log10(fs / (3 * cal['pooled_sd'])):.1f}", "dB", "20 log(FS/3σ)"],
        ["R²", f"{cal['r2']:.6f}", "", "goodness of fit"],
    ], columns=["Quantity", "Value", "Unit", "How it is calculated"])
    readings = pd.DataFrame(cal["readings"], index=cal["a"]).reset_index()
    readings.columns = ["applied acceleration (g)"] + [f"reading {i + 1} (mV)" for i in range(cal["readings"].shape[1])]
    return dict(se_s=se_s, s_res=s_res, fs=fs, table=ds, readings=readings)


def fig_sweep(p, par, q1, q2="none", xs=None, logy=True, mode="light", base=None):
    """One-parameter sweep of q1 (left axis) and optionally q2 (right axis); `base` = pinned baseline design to compare."""
    P = pal(mode)
    _, _, lo, hi, islog = sm.SWEEPABLE[par]
    if xs is None:
        xs = np.geomspace(lo, hi, 40) if islog else np.linspace(lo, hi, 40)
    y1 = sm.sweep_1d(p, par, xs, q1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=xs, y=y1, mode="lines+markers", marker=dict(size=5), line=dict(color=P["pri"], width=2.5),
                             name=Q_LABEL[q1]), secondary_y=False)
    df = pd.DataFrame({SWEEP_LABEL[par]: xs, Q_LABEL[q1]: y1})
    if base is not None:
        yb = sm.sweep_1d(base, par, xs, q1)
        fig.add_trace(go.Scatter(x=xs, y=yb, mode="lines", line=dict(color=P["neu"], width=2, dash="dot"),
                                 name="baseline design"), secondary_y=False)
        fig.add_trace(go.Scatter(x=[getattr(base, par)], y=[sm.quantity(base, q1)], mode="markers",
                                 marker=dict(size=11, color=P["neu"], symbol="diamond-open", line=dict(width=2)),
                                 name="baseline point"), secondary_y=False)
        df[Q_LABEL[q1] + " (baseline)"] = yb
    fig.add_trace(go.Scatter(x=[getattr(p, par)], y=[sm.quantity(p, q1)], mode="markers",
                             marker=dict(size=13, color=P["marker"], symbol="diamond"), name="current design"), secondary_y=False)
    if q2 != "none":
        y2 = sm.sweep_1d(p, par, xs, q2)
        fig.add_trace(go.Scatter(x=xs, y=y2, mode="lines", line=dict(color=P["sec"], dash="dash", width=2.5), name=Q_LABEL[q2]),
                      secondary_y=True)
        fig.update_yaxes(title_text=Q_LABEL[q2], secondary_y=True, type="log" if logy else "linear", showgrid=False)
        df[Q_LABEL[q2]] = y2
    for qk, sec in [(q1, False), (q2, True)]:
        if qk == "f3db":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[1500, 1500], mode="lines", line=dict(color=P["ok"], dash="dot"),
                                     name="requirement f-3dB ≥ 1.5 kHz"), secondary_y=sec)
        if qk == "xgap":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[0.3, 0.3], mode="lines", line=dict(color=P["warn"], dash="dot"),
                                     name="pull-in limit 0.3"), secondary_y=sec)
        if qk == "nl":
            fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[1.2, 1.2], mode="lines", line=dict(color=P["bad"], dash="dot"),
                                     name="nonlinearity limit 1.2 % FS"), secondary_y=sec)
    fig.update_xaxes(title_text=SWEEP_LABEL[par], type="log" if islog else "linear")
    fig.update_yaxes(title_text=Q_LABEL[q1], secondary_y=False, type="log" if logy else "linear")
    return style(fig, mode, 450), df


LIMITS = {"f3db": (1500, "≥", "requirement f-3dB ≥ 1.5 kHz"), "xgap": (0.3, "≤", "pull-in limit x/d0 ≤ 0.3"),
          "nl": (1.2, "≤", "nonlinearity ≤ 1.2 % FS"), "peak": (1.05, "≤", "resonance peak ≤ ×1.05"),
          "lod_mg": (11.0, "≤", "ISO A/B boundary 11 mg")}


def fig_tradeoff(p, par, q1, q2, xs, mode="light", base=None):
    """Trade-off curve: q1 against q2 while `par` is swept; designs that meet every listed limit are highlighted."""
    P = pal(mode)
    y = sm.sweep_1d(p, par, xs, q1)
    x = sm.sweep_1d(p, par, xs, q2)
    ok = np.ones(len(xs), bool)
    for k, (lim, sign, _) in LIMITS.items():
        if k in ("lod_mg",):
            continue
        v = sm.sweep_1d(p, par, xs, k)
        ok &= (v >= lim) if sign == "≥" else (v <= lim)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=P["neu"], width=1.5), name=f"sweep of {sm.SWEEPABLE[par][0].lower()}",
                             text=[f"{SWEEP_LABEL[par]} = {v:.3g}" for v in xs], hoverinfo="text+x+y"))
    fig.add_trace(go.Scatter(x=x[ok], y=y[ok], mode="markers", marker=dict(color=P["ok"], size=7),
                             name="meets bandwidth, peaking, linearity and pull-in limits",
                             text=[f"{SWEEP_LABEL[par]} = {v:.3g}" for v in xs[ok]],
                             hoverinfo="text+x+y"))
    if base is not None:
        fig.add_trace(go.Scatter(x=[sm.quantity(base, q2)], y=[sm.quantity(base, q1)], mode="markers",
                                 marker=dict(size=12, color=P["neu"], symbol="diamond-open", line=dict(width=2)), name="baseline design"))
    fig.add_trace(go.Scatter(x=[sm.quantity(p, q2)], y=[sm.quantity(p, q1)], mode="markers",
                             marker=dict(size=15, color=P["marker"], symbol="star"), name="current design"))
    if q2 in LIMITS:
        vline(fig, LIMITS[q2][0], LIMITS[q2][2], color=P["ok"], dash="dash", logx=sm.QUANTITIES[q2][2])
    if q1 in LIMITS:
        hline(fig, LIMITS[q1][0], LIMITS[q1][2], color=P["ok"], dash="dash", logy=sm.QUANTITIES[q1][2])
    fig.update_xaxes(title=Q_LABEL[q2], type="log" if sm.QUANTITIES[q2][2] else "linear")
    fig.update_yaxes(title=Q_LABEL[q1], type="log" if sm.QUANTITIES[q1][2] else "linear")
    df = pd.DataFrame({SWEEP_LABEL[par]: xs, Q_LABEL[q2]: x, Q_LABEL[q1]: y, "meets limits": ok})
    return style(fig, mode, 440, f"Trade-off: {Q_LABEL[q1].split(' [')[0].lower()} against {Q_LABEL[q2].split(' [')[0].lower()}"), df


def fig_map(p, px, py, qm, ng=24, mode="light"):
    P = pal(mode)

    def axis(k):
        _, _, l, h, lg = sm.SWEEPABLE[k]
        return np.geomspace(l, h, ng) if lg and l > 0 else np.linspace(l, h, ng)
    xs2, ys2 = axis(px), axis(py)
    z = sm.sweep_2d(p, px, xs2, py, ys2, qm)
    bw = sm.sweep_2d(p, px, xs2, py, ys2, "f3db")
    xg = sm.sweep_2d(p, px, xs2, py, ys2, "xgap")
    islogq = sm.QUANTITIES[qm][2]
    zz = np.log10(np.abs(z) + 1e-12) if islogq else z
    fig = go.Figure(go.Heatmap(x=xs2, y=ys2, z=zz, colorscale=P["heat"], name=("log10 " if islogq else "") + Q_LABEL[qm],
                               colorbar=dict(title=("log10 " if islogq else "") + sm.QUANTITIES[qm][1])))
    fig.add_trace(go.Contour(x=xs2, y=ys2, z=bw, contours=dict(start=1500, end=1500, size=1, coloring="none"),
                             line=dict(color=P["ok"], width=3), name="f-3dB = 1.5 kHz", showscale=False, showlegend=True))
    fig.add_trace(go.Contour(x=xs2, y=ys2, z=xg, contours=dict(start=0.3, end=0.3, size=1, coloring="none"),
                             line=dict(color=P["warn"], width=3, dash="dash"), name="x/d0 = 0.3 (pull-in)",
                             showscale=False, showlegend=True))
    fig.add_trace(go.Scatter(x=[getattr(p, px)], y=[getattr(p, py)], mode="markers",
                             marker=dict(size=16, color=P["marker"], symbol="star", line=dict(width=1, color=P["text"])),
                             name="current design"))
    fig.update_xaxes(title=SWEEP_LABEL[px], type="log" if sm.SWEEPABLE[px][4] else "linear")
    fig.update_yaxes(title=SWEEP_LABEL[py], type="log" if sm.SWEEPABLE[py][4] else "linear")
    df = pd.DataFrame([(x, y, z[i, j], bw[i, j], xg[i, j]) for i, y in enumerate(ys2) for j, x in enumerate(xs2)],
                      columns=[SWEEP_LABEL[px], SWEEP_LABEL[py], Q_LABEL[qm], "f-3dB [Hz]", "x/d0 [-]"])
    return style(fig, mode, 520), df


def fig_elasticity(p, qe, rel=0.10, mode="light"):
    P = pal(mode)
    el = sm.elasticities(p, qe, rel)
    items = sorted(el.items(), key=lambda kv: abs(kv[1]))
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[sm.SWEEPABLE[k][0] for k, _ in items], orientation="h",
                           marker_color=[P["pri"] if v > 0 else P["sec"] for _, v in items], name="elasticity",
                           text=[f"{v:+.2f}" for _, v in items], textposition="outside"))
    fig.update_xaxes(title="Elasticity d ln Q / d ln p  (cyan raises it, violet lowers it)")
    df = pd.DataFrame([(sm.SWEEPABLE[k][0], v) for k, v in items], columns=["Parameter", "Elasticity"])
    return style(fig, mode, 410, f"Which parameters control the {Q_LABEL[qe].split(' [')[0].lower()}?"), df


DERIVED_INFO = [
    ("Natural frequency f0", "f0", "{:.0f}", "Hz", "Frequency at which the proof mass resonates.", "√(k/m) / 2π"),
    ("Quality factor Q", "q", "{:.4g}", "", "How sharp the resonance is.", "1 / (2ζ)"),
    ("Bandwidth (−3 dB)", "f3db", "{:.0f}", "Hz", "Highest frequency followed within 3 dB.", "exact 2nd-order −3 dB point"),
    ("Mechanical sensitivity", "mech_nm_per_g", "{:.2f}", "nm/g", "Proof-mass displacement per g.", "m·g / k"),
    ("Linear electrical sensitivity", "S_lin", "{:.1f}", "mV/g", "Output per g for small inputs.", "G·V_b·m·g / (k·d0)"),
    ("Brownian noise floor", "brown_ug", "{:.3f}", "µg/√Hz", "Thermal motion of the proof mass.", "√(4k_B·T·ω0/(m·Q)) / g"),
    ("Electronic noise floor", "elec_ug", "{:.2f}", "µg/√Hz", "Amplifier noise referred to the input.", "e_n·G / S_V"),
    ("Max displacement / gap", "xgap", "{:.4f}", "(< 0.3)", "Proof-mass travel at full scale vs. the gap.", "m·a_max·g / (k·d0)"),
]


def derived_table(f):
    return pd.DataFrame([[n, fmt.format(f[k]), u, w, fo] for n, k, fmt, u, w, fo in DERIVED_INFO],
                        columns=["Derived quantity", "Value", "Unit", "What it means", "Formula"])


def fig_freqresp(p, f, mode="light", base=None):
    P = pal(mode)
    fr = np.logspace(0.5, 4.3, 500)
    fig = go.Figure()
    for lo, hi, col, name in [(17, 50, P["b_speed"], "1× speed"), (50, 500, P["b_harm"], "harmonics"),
                              (600, 1500, P["b_mount"], "mount band")]:
        vband(fig, lo, hi, col, name, color=P["neu"])
    y = sm.freq_response(p, fr) * f["S_lin"]
    y01 = sm.freq_response(replace(p, zeta=0.1), fr) * f["S_lin"]
    fig.add_trace(go.Scatter(x=fr, y=y, line=dict(color=P["pri"], width=3), name=f"current design (ζ = {p.zeta:.2f})"))
    fig.add_trace(go.Scatter(x=fr, y=y01, line=dict(color=P["neu"], dash="dot", width=1.5), name="same design with ζ = 0.1"))
    data = {"frequency (Hz)": fr, f"|S| current (mV/g)": y, "|S| zeta=0.1 (mV/g)": y01}
    if base is not None:
        fb = sm.figures_of_merit(base)
        yb = sm.freq_response(base, fr) * fb["S_lin"]
        fig.add_trace(go.Scatter(x=fr, y=yb, line=dict(color=P["sec"], dash="dash", width=2), name="baseline design"))
        data["|S| baseline (mV/g)"] = yb
    # f-3dB label at the foot of its line, where it cannot collide with the band labels at the top
    fig.add_vline(x=f["f3db"], line_dash="dot", line_color=P["warn"], line_width=1.3)
    fig.add_annotation(x=float(np.log10(f["f3db"])), y=0, xref="x", yref="paper", text=f"f-3dB = {f['f3db']:.0f} Hz",
                       showarrow=False, xanchor="left", yanchor="bottom", xshift=4, yshift=4, font=dict(size=11, color=P["warn"]))
    fig.update_xaxes(type="log", title="Frequency (Hz)")
    fig.update_yaxes(type="log", title="Sensitivity magnitude (mV/g)")
    return style(fig, mode, 450, "Frequency response against the application bands"), pd.DataFrame(data)


def fig_lod_bw(p, f, mode="light"):
    """Detection limit against noise bandwidth, for the current design and for the ADXL345-matched noise, with the
    3σ limit of one 4096-point FFT line of the real ADXL345 at 3200 Hz and the ISO Class I A/B boundaries."""
    P = pal(mode)
    bws = np.logspace(0, np.log10(5000), 60)
    lod = sm.sweep_1d(p, "bw_hz", bws, "lod_mg")
    pa = replace(p, en_uv=48.7)
    lod_a = sm.sweep_1d(pa, "bw_hz", bws, "lod_mg")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bws, y=lod, line=dict(color=P["pri"], width=3), name=f"current design, e_n = {p.en_uv:g} µV/√Hz"))
    if abs(p.en_uv - 48.7) > 1e-9:
        fig.add_trace(go.Scatter(x=bws, y=lod_a, line=dict(color=P["sec"], width=2.5, dash="dash"),
                                 name="ADXL345 noise, e_n = 48.7 µV/√Hz"))
    fig.add_trace(go.Scatter(x=[p.bw_hz], y=[f["lod_mg"]], mode="markers", marker=dict(size=12, color=P["marker"], symbol="diamond"),
                             name="current bandwidth", showlegend=False))
    enbw = 1.5 * 3200 / 4096
    line = sg.line_detection_limit_mg(3200, 4096)
    fig.add_trace(go.Scatter(x=[enbw], y=[line], mode="markers", marker=dict(size=13, color=P["ok"], symbol="square"),
                             name=f"one 4096-point FFT line (ADXL345): {line:.2f} mg"))
    for v, txt in [(11.2, "ISO A/B at 24.7 Hz (11 mg)"), (22.4, "ISO A/B at 49.3 Hz (22 mg)")]:
        hline(fig, v, txt, color=P["ok"], dash="dash", anchor="left")
    fig.update_xaxes(type="log", title="Measurement (noise) bandwidth (Hz)")
    fig.update_yaxes(type="log", title="Detection limit 3σ/S (mg)")
    return (style(fig, mode, 430, "Detection limit vs. bandwidth"),
            pd.DataFrame({"bandwidth (Hz)": bws, "detection limit current (mg)": lod, "detection limit ADXL345-matched (mg)": lod_a}))


def fig_temperature(p, mode="light"):
    P = pal(mode)
    T = np.linspace(-40, 125, 45)
    tc = sm.temperature_curves(p, T)
    # two panels: both curves are straight lines in T, so on shared axes they would lie on top of each other
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=("Sensitivity change", "0-g offset"))
    fig.add_trace(go.Scatter(x=T, y=tc["dS_pct"], line=dict(color=P["pri"], width=3), name="sensitivity change (%)"), 1, 1)
    fig.add_trace(go.Scatter(x=T, y=tc["offset_mg"], line=dict(color=P["sec"], width=3), name="0-g offset (mg)"), 1, 2)
    for col in (1, 2):
        fig.add_vrect(x0=10, x1=70, fillcolor=P["b_speed"], line_width=0, layer="below", row=1, col=col)
        sfx = "" if col == 1 else str(col)
        fig.add_annotation(x=10, y=1, xref="x" + sfx, yref=f"y{sfx} domain", text="plant 10–70 °C", showarrow=False,
                           xanchor="left", yanchor="top", xshift=3, font=dict(size=11, color=P["ok"]))
    fig.update_xaxes(title_text="Temperature (°C)")
    fig.update_yaxes(title_text="ΔS/S (%)", row=1, col=1)
    fig.update_yaxes(title_text="Offset (mg)", row=1, col=2)
    fig.update_layout(showlegend=False)
    df = pd.DataFrame({"temperature (°C)": T, "sensitivity change (%)": tc["dS_pct"], "offset (mg)": tc["offset_mg"]})
    return style(fig, mode, 380, "Temperature drift", top=96), df


def requirement_rows(p, f):
    """Requirement IDs match Table 1 of the Milestone 3 report (R1 flatness/bandwidth, R2 detection, R3 range,
    R6 nonlinearity, R8 pull-in margin; R4, R5 and R7 concern the node and are tested on the Prototype & Testing page)."""
    return [("R1a", "Bandwidth f-3dB ≥ 1.5 kHz", f"{f['f3db']:.0f} Hz", f["f3db"] >= 1500),
            ("R1b", "Flat within ±1 % up to 500 Hz", f"{(sm.freq_response(p, np.array([500.0]))[0] - 1) * 100:+.2f} %",
             sm.flat_to(p, 500, 0.01)),
            ("Q", "Design rule: no resonance peaking (≤ ×1.05)", f"×{f['peak']:.2f}", f["peak"] <= 1.05),
            ("R2", "Line detection limit < 11 mg (ISO A/B at 24.7 Hz)",
             f"{sg.line_detection_limit_mg(3200, 4096):.2f} mg (ADXL345, N = 4096)", True),
            ("R3", "Measurement range ≥ ±4 g", f"{p.a_min:g} … {p.a_max:g} g", p.a_max >= 4 and p.a_min <= -4),
            ("R6", "Nonlinearity ≤ 1.2 % FS", f"{f['nl']:.2f} % FS", f["nl"] <= 1.2),
            ("R8", "Displacement / gap ≤ 0.3", f"{f['xgap']:.3f}", f["xgap"] <= 0.3)]


def requirement_table(p, f):
    return pd.DataFrame([(a, b, c, "met" if d else "not met") for a, b, c, d in requirement_rows(p, f)],
                        columns=["ID", "Requirement", "Current design", "Status"])


def fom_table(p, f):
    rows = [("Sensitivity (least-squares)", f["S"], "mV/g"), ("Noise, 1 SD", f["noise_mv"], "mV"),
            ("Noise, input-referred", f["noise_mg"], "mg"), ("Detection limit 3σ/S", f["lod_mg"], "mg"),
            ("Full-scale output", f["fs_mv"], "mV"), ("Nonlinearity", f["nl"], "% FS"), ("Bandwidth f-3dB", f["f3db"], "Hz"),
            ("Natural frequency f0", f["f0"], "Hz"), ("Quality factor Q", f["q"], ""), ("Displacement / gap", f["xgap"], "")]
    return pd.DataFrame([(n, float(f"{v:.5g}"), u) for n, v, u in rows], columns=["Figure of merit", "Value", "Unit"])


def params_table(p):
    lab = {"m_mg": "Proof mass m [mg]", "k": "Spring stiffness k [N/m]", "zeta": "Damping ratio ζ", "d0_um": "Electrode gap d0 [µm]",
           "vb": "Bias voltage V_b [V]", "gain": "Readout gain G", "en_uv": "Amplifier noise e_n [µV/√Hz]",
           "bw_hz": "Measurement bandwidth [Hz]", "beta": "Spring nonlinearity β", "tck_ppm": "Temp. coeff. of stiffness [ppm/K]",
           "tco_mg": "0-g offset drift [mg/K]", "a_min": "Range min [g]", "a_max": "Range max [g]", "temp_c": "Temperature [°C]"}
    return pd.DataFrame([(lab[k], v) for k, v in p.as_dict().items()], columns=["Parameter", "Value"])


# ------------------------------------------------------------------------------------------ acquisition
ACQ_DEFAULT = dict(rpm=1800, unb=0.5, loose=0.0, blades=7, mount="Screwed / stud (rigid)", tilt=0.0,
                   odr=3200, rng_g=8, nfft=4096, avg=4)


def compute_acquisition(cfg: dict) -> dict:
    c = {**ACQ_DEFAULT, **(cfg or {})}
    ms = sg.MachineState(rpm=c["rpm"], unbalance_mm_s=c["unb"], looseness=c["loose"], blades=c["blades"])
    ss = sg.SensorState(odr=c["odr"], range_g=c["rng_g"], mount=c["mount"], tilt_deg=c["tilt"])
    avg_eff = int(max(1, min(c["avg"], (60 * c["odr"]) // c["nfft"])))
    d = sg.acquire(ms, ss, duration_s=max(c["nfft"] * avg_eff / c["odr"], 1.0), seed=11)
    sp = sg.spectrum(d["acc"][0], d["fs"], c["nfft"], avg_eff)
    f1 = c["rpm"] / 60
    _, a_pk = sg.peak_near(sp, f1)
    v = sg.velocity_rms_mm_s(sp, 10, min(1000, c["odr"] / 2))
    lod = sg.line_detection_limit_mg(c["odr"], sp["nfft"])
    clipped = float(np.mean(np.abs(d["acc"]) >= 0.98 * c["rng_g"]) * 100)
    gm = d["acc"].mean(axis=1)
    gn = float(np.linalg.norm(gm))
    mb = (sp["f"] >= 600) & (sp["f"] <= min(1500, c["odr"] / 2))
    mount_band = float(np.sqrt(np.sum(sp["amp"][mb] ** 2)) * 1e3) if mb.any() else float("nan")
    return dict(cfg=c, d=d, sp=sp, f1=f1, a1_mg=a_pk * 1e3, v=v, lod=lod, clipped=clipped, zone=sg.iso_zone(v),
                noise_mg=float(sg.adxl_noise_g(c["odr"])[0] * 1e3), g_norm=gn,
                tilt=float(np.degrees(np.arccos(np.clip(gm[2] / gn, -1, 1)))), mount_band_mg=mount_band)


def acq_table(r):
    c = r["cfg"]
    return pd.DataFrame([
        ("1× frequency", f"{r['f1']:.1f}", "Hz"), ("1× amplitude (x)", f"{r['a1_mg']:.2f}", "mg rms"),
        ("Velocity rms 10–1000 Hz", f"{r['v']:.2f}", "mm/s"), ("ISO 10816-1 Class I zone", r["zone"], ""),
        ("Line detection limit 3σ", f"{r['lod']:.2f}", "mg"), ("Sensor noise (x)", f"{r['noise_mg']:.1f}", "mg rms"),
        ("Samples clipped", f"{r['clipped']:.1f}", "%"), ("Mount-band energy 0.6–1.5 kHz", f"{r['mount_band_mg']:.2f}", "mg rms"),
        ("|g| measured", f"{r['g_norm']:.4f}", "g"), ("Tilt from vertical", f"{r['tilt']:.2f}", "°"),
        ("Settings", f"{c['rpm']} rpm · unbalance {c['unb']} mm/s · looseness {c['loose']} · {c['mount']} · tilt {c['tilt']}° · "
                     f"{c['odr']} Hz · ±{c['rng_g']} g · N = {c['nfft']} × {c['avg']}", ""),
    ], columns=["Quantity", "Value", "Unit"])


def fig_spectrum(r, mode="light"):
    P = pal(mode)
    c, sp = r["cfg"], r["sp"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sp["f"][1:], y=sp["amp"][1:] * 1e3, line=dict(color=P["pri"], width=1.3), name="x axis (mg rms per line)"))
    hline(fig, r["lod"], "3σ line detection limit", color=P["neu"], anchor="left")
    vline(fig, r["f1"], "1×", color=P["ok"], dash="dash")
    fs, fbp = c["odr"], c["blades"] * r["f1"]
    if fbp < fs / 2:
        vline(fig, fbp, "blade pass", color=P["sec"], dash="dash")
    else:  # above Nyquist: the blade-pass line folds back into the band
        fa = fbp % fs
        fa = fs - fa if fa > fs / 2 else fa
    if fbp >= fs / 2 and fa >= 5:
        fig.add_vline(x=fa, line_dash="dash", line_color=P["bad"], line_width=1.3)
        right = np.log10(fa / 5) > 0.75 * np.log10(fs / 2 / 5)
        fig.add_annotation(x=float(np.log10(fa)), y=1, xref="x", yref="paper", text=f"blade pass {fbp:.0f} Hz, aliased to {fa:.0f} Hz",
                           showarrow=False, xanchor="right" if right else "left", yanchor="top", xshift=-3 if right else 3,
                           font=dict(size=11, color=P["bad"]))
    if c["odr"] / 2 > 600:
        vband(fig, 600, min(1500, c["odr"] / 2), P["b_mount"], "mount band", color=P["warn"])
    fig.update_xaxes(type="log", title="Frequency (Hz)", range=[np.log10(5), np.log10(c["odr"] / 2)])
    fig.update_yaxes(type="log", title="Amplitude (mg rms)")
    df = pd.DataFrame({"frequency (Hz)": sp["f"], "amplitude x (mg rms)": sp["amp"] * 1e3, "PSD x (g^2/Hz)": sp["psd"]})
    return style(fig, mode, 450, "Averaged Hann spectrum of the x axis"), df


def fig_time(r, mode="light"):
    P = pal(mode)
    d, odr = r["d"], r["cfg"]["odr"]
    n = min(int(0.25 * odr), d["acc"].shape[1])
    fig = go.Figure()
    for i, (nm, col) in enumerate(zip("xyz", [P["pri"], P["sec"], P["neu"]])):
        fig.add_trace(go.Scatter(x=d["t"][:n] * 1e3, y=d["acc"][i, :n], line=dict(color=col, width=1), name=f"{nm} axis"))
    fig.update_xaxes(title="Time (ms)")
    fig.update_yaxes(title="Acceleration (g)")
    df = pd.DataFrame({"time (s)": d["t"], "ax (g)": d["acc"][0], "ay (g)": d["acc"][1], "az (g)": d["acc"][2]})
    return style(fig, mode, 410, "ADXL345 samples (first 250 ms)"), df


def fig_mount(mount, odr, mode="light"):
    P = pal(mode)
    fr = np.logspace(1, 4.3, 400)
    cols = [P["neu"], P["blue"], P["sec"], P["ok"], P["warn"]]
    fig = go.Figure()
    data = {"frequency (Hz)": fr}
    for (name, (fmm, zmm, _, _)), col in zip(sg.MOUNT_PRESETS.items(), cols):
        y = np.abs(sg.mount_transmissibility(fr, fmm, zmm))
        data[name] = y
        fig.add_trace(go.Scatter(x=fr, y=y, name=name, line=dict(color=P["pri"] if name == mount else col,
                                                                 width=4 if name == mount else 1.3)))
    vband(fig, 600, 1500, P["b_mount"], "mount band", color=P["warn"])
    vline(fig, odr / 2, "ODR/2", color=P["neu"])
    fig.update_xaxes(type="log", title="Frequency (Hz)")
    fig.update_yaxes(type="log", title="|Transmissibility| (sensor / machine)")
    return style(fig, mode, 450, "What the mount passes to the sensor"), pd.DataFrame(data)


# ------------------------------------------------------------------------------------------ sensor health
HEALTH_DEFAULT = dict(window=256, sev=1.0, per=120, k_of_n=7, k_sensor=1)


def health_metrics(m):
    from sklearn.metrics import f1_score
    cm = hl.confusion(m["yte"], m["yp"])
    healthy = m["yte"] == 0
    return dict(cm=cm, acc=float(np.trace(cm) / cm.sum()), group_acc=hl.group_accuracy(m["yte"], m["yp"]),
                f1=float(f1_score(m["yte"], m["yp"], average="macro")),
                if_caught=float(m["flag"][~healthy].mean()), if_fa=float(m["flag"][healthy].mean()))


def recall_table(cm):
    return pd.DataFrame({"Condition": hl.CLASSES, "Group": [hl.GROUP[c] for c in hl.CLASSES],
                         "Windows": cm.sum(1), "Recall (%)": np.round(np.diag(cm) / np.maximum(cm.sum(1), 1) * 100, 1)})


def fig_confusion(cm, mode="light"):
    P = pal(mode)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig = go.Figure(go.Heatmap(z=share, x=hl.CLASSES, y=hl.CLASSES, colorscale=P["heat"], zmin=0, zmax=1, name="row share",
                               text=cm, texttemplate="%{text}", colorbar=dict(title="row share")))
    fig.update_yaxes(autorange="reversed", title="True condition")
    fig.update_xaxes(title="Predicted condition", tickangle=-35)
    return style(fig, mode, 570, "Confusion matrix (hold-out windows)")


def fig_importance(m, mode="light"):
    P = pal(mode)
    imp = m["rf"].feature_importances_
    order = np.argsort(imp)
    fig = go.Figure(go.Bar(x=imp[order], y=np.array(hl.FEATURES)[order], orientation="h", marker_color=P["pri"], name="importance"))
    fig.update_xaxes(title="Random-forest importance")
    df = pd.DataFrame({"feature": np.array(hl.FEATURES)[order][::-1], "importance": imp[order][::-1]})
    return style(fig, mode, 470, "Which window features separate the conditions?"), df


def fig_if_share(m, mode="light"):
    P = pal(mode)
    share = [float(m["flag"][m["yte"] == i].mean()) if np.any(m["yte"] == i) else 0.0 for i in range(len(hl.CLASSES))]
    cols = [P["ok"] if c == "healthy" else P["pri"] for c in hl.CLASSES]
    fig = go.Figure(go.Bar(x=share, y=hl.CLASSES, orientation="h", marker_color=cols, name="share flagged",
                           text=[f"{s:.2f}" for s in share], textposition="outside"))
    fig.update_xaxes(title="Share of windows flagged as unusual", range=[0, 1.12])
    fig.update_yaxes(autorange="reversed")
    df = pd.DataFrame({"condition": hl.CLASSES, "share flagged by Isolation Forest": share})
    return style(fig, mode, 430, "Isolation Forest — share of windows flagged per condition"), df


def demo_metrics(demo, gated, window):
    n = len(demo["true"])
    true_g = np.array([hl.GROUP[c] for c in demo["true"]])
    win_s = window / 3200
    sensor = true_g == hl.SENSOR
    delays = []
    for i in np.where(np.r_[False, true_g[1:] != true_g[:-1]])[0]:
        j = next((j for j in range(i, n) if gated[j] == true_g[i]), None)
        if j is not None:
            delays.append((j - i) * win_s)
    return dict(true_g=true_g, raw_agree=float(np.mean(demo["groups_raw"] == true_g)),
                false_raw=int(np.sum(sensor & (demo["groups_raw"] == "machine fault"))),
                false_gated=int(np.sum(sensor & (gated == "machine fault"))),
                delay=float(np.mean(delays)) if delays else 0.0, n_changes=len(delays),
                gated_agree=float(np.mean(gated == true_g)), n=n)


GCODE = {"healthy": 0, "machine fault": 1, hl.SENSOR: 2}


def fig_decision(signal, fs, window, true_labels, raw_groups, gated, mode="light", title="Node output on a demo sequence",
                 label=""):
    P = pal(mode)
    n = len(gated)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.06)
    step = max(1, len(signal) // 60000)               # keep the browser responsive on long records
    tt = np.arange(len(signal))[::step] / fs
    fig.add_trace(go.Scatter(x=tt, y=signal[::step], line=dict(color=P["neu"], width=0.7), name="x-axis signal"), 1, 1)
    tw = (np.arange(n) + 0.5) * window / fs
    if true_labels is not None:
        fig.add_trace(go.Scatter(x=tw, y=[GCODE[hl.GROUP[c]] for c in true_labels], mode="lines",
                                 line=dict(color=P["ok"], width=4, shape="hv"), name="true condition"), 2, 1)
    fig.add_trace(go.Scatter(x=tw, y=[GCODE[c] for c in raw_groups], mode="markers",
                             marker=dict(color=P["warn"], size=4), name="per-window decision"), 2, 1)
    fig.add_trace(go.Scatter(x=tw, y=[GCODE[c] for c in gated], mode="lines",
                             line=dict(color=P["pri"], width=2.5, shape="hv"), name="node decision" + label), 2, 1)
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["healthy", "machine fault", "check sensor"], row=2, col=1, range=[-0.4, 2.4])
    fig.update_yaxes(title_text="g", row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    df = pd.DataFrame({"window": np.arange(n), "time (s)": tw, "per-window group": raw_groups, "node decision": gated})
    if true_labels is not None:
        df.insert(2, "true condition", true_labels)
    return style(fig, mode, 560, title), df


def compute_window_study(per_class=120, windows=(32, 64, 128, 256, 512), severities=(0.3, 0.6, 1.0), progress=None):
    """Train the node for every window length × fault severity and collect the hold-out scores."""
    rows = []
    total = len(windows) * len(severities)
    for i, sev in enumerate(severities):
        for j, w in enumerate(windows):
            X, y = hl.make_dataset(window=w, per_class=per_class, severity=sev)
            m = hl.train_models(X, y)
            hm = health_metrics(m)
            rows.append(dict(window=w, severity=sev, accuracy=hm["acc"] * 100, decision_accuracy=hm["group_acc"] * 100,
                             macro_f1=hm["f1"], if_caught=hm["if_caught"] * 100, if_false_alarms=hm["if_fa"] * 100))
            if progress:
                progress((i * len(windows) + j + 1) / total)
    return pd.DataFrame(rows)


def fig_window_study(df, mode="light", chosen=256):
    P = pal(mode)
    cols = {0.3: P["bad"], 0.6: P["warn"], 1.0: P["pri"]}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Accuracy, 11 classes (%)", "Decision accuracy: healthy / machine / sensor (%)"))
    for sev, g in df.groupby("severity"):
        c = cols.get(round(sev, 1), P["neu"])
        fig.add_trace(go.Scatter(x=g["window"], y=g["accuracy"], mode="lines+markers", line=dict(color=c, width=2.5),
                                 name=f"severity {sev:g}", legendgroup=str(sev)), 1, 1)
        fig.add_trace(go.Scatter(x=g["window"], y=g["decision_accuracy"], mode="lines+markers", line=dict(color=c, width=2.5),
                                 name=f"severity {sev:g}", legendgroup=str(sev), showlegend=False), 1, 2)
    for col in (1, 2):
        fig.add_vline(x=chosen, line_dash="dot", line_color=P["ok"], row=1, col=col)
        sfx = "" if col == 1 else str(col)
        fig.add_annotation(x=float(np.log10(chosen)), y=0, xref="x" + sfx, yref=f"y{sfx} domain", text=f"chosen: {chosen}",
                           showarrow=False, xanchor="right", yanchor="bottom", xshift=-4, yshift=4, font=dict(size=11, color=P["ok"]))
    fig.update_xaxes(type="log", tickvals=[32, 64, 128, 256, 512], ticktext=["32", "64", "128", "256", "512"],
                     title_text="Window length (samples)")
    fig.update_yaxes(range=[60, 101])
    fig = style(fig, mode, 430, legend_y=1.14, top=90)
    fig.update_xaxes(tickmode="array", tickvals=[32, 64, 128, 256, 512], ticktext=["32", "64", "128", "256", "512"])
    return fig


FAULT_CLASSES = pd.DataFrame([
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


def sample_recording(seconds_each=3.0, seed=21) -> pd.DataFrame:
    """A demo ADXL345 log (healthy → loose mount → unbalance) in the CSV format the upload expects."""
    rng = np.random.default_rng(seed)
    parts = []
    for name in ("healthy", "loose mount", "unbalance"):
        ms, ss, ramp = hl.condition(name, 1.0, rng)
        d = sg.acquire(ms, ss, duration_s=seconds_each, seed=int(rng.integers(1e9)), fault_ramp_mg=ramp)
        parts.append(d["acc"])
    acc = np.concatenate(parts, axis=1)
    t = np.arange(acc.shape[1]) / 3200
    return pd.DataFrame({"time_s": np.round(t, 7), "ax_g": acc[0], "ay_g": acc[1], "az_g": acc[2]})


def parse_recording(df: pd.DataFrame, fs_default=3200.0):
    cols = {c.lower().strip(): c for c in df.columns}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)
    cx, cy, cz = pick("ax_g", "ax", "x", "acc_x"), pick("ay_g", "ay", "y", "acc_y"), pick("az_g", "az", "z", "acc_z")
    if not (cx and cy and cz):
        num = df.select_dtypes("number").columns
        if len(num) >= 3:
            cx, cy, cz = num[-3], num[-2], num[-1]
        else:
            raise ValueError("Need three acceleration columns (ax_g, ay_g, az_g) in g.")
    acc = df[[cx, cy, cz]].to_numpy(float).T
    tcol = pick("time_s", "time", "t")
    fs = fs_default
    if tcol is not None and len(df) > 10:
        dt = np.median(np.diff(df[tcol].to_numpy(float)))
        if dt > 0:
            fs = 1.0 / dt
            for std in (100, 200, 400, 800, 1600, 3200):      # snap to an ADXL345 output data rate
                if abs(fs / std - 1) < 0.02:
                    fs = float(std)
    return acc, fs


def analyse_recording(models, acc, fs, window=256, range_g=8.0, k_of_n=7, k_sensor=1, baseline_s=1.0):
    """Run the trained node on a recording; gravity reference = mean of the first `baseline_s` seconds."""
    nb = max(window, int(baseline_s * fs))
    g_ref = acc[:, :nb].mean(axis=1)
    g_ref = g_ref / (np.linalg.norm(g_ref) + 1e-12)
    raw = []
    for k in range(0, acc.shape[1] - window + 1, window):
        f = hl.window_features(acc[:, k:k + window], fs, range_g, g_ref)
        raw.append(hl.CLASSES[int(models["rf"].predict(f[None])[0])])
    raw = np.array(raw)
    groups = np.array([hl.GROUP[c] for c in raw])
    gated = hl.gate(groups, k=k_of_n, n=12, k_sensor=k_sensor) if len(groups) else groups
    return raw, groups, gated


# ------------------------------------------------------------------------------------------ self-test & drift
ST_DEFAULT = dict(vs=3.3, loss=0, tol=10, tco=0.4, t_lo=10, t_hi=70, comp=True)


def compute_selftest(cfg: dict) -> dict:
    c = {**ST_DEFAULT, **(cfg or {})}
    lim = sg.self_test_limits_g(c["vs"])
    rng = np.random.default_rng(5)
    base = {ax: float(np.mean(lim[ax])) for ax in "xyz"}
    res = []
    for ax in "xyz":
        meas = base[ax] * (1 - c["loss"] / 100) + rng.normal(0, 0.41e-3)
        dev = (meas / base[ax] - 1) * 100
        ok = (lim[ax][0] <= meas <= lim[ax][1]) and abs(dev) <= c["tol"]
        res.append((ax, meas, round(dev, 1) or 0.0, ok))
    T = np.linspace(c["t_lo"], c["t_hi"], 60)
    off = c["tco"] * (T - 25)
    resid = rng.normal(0, 1.0, len(T)) if c["comp"] else off
    tilt = np.degrees(np.arctan(np.abs(resid) * 1e-3))
    tilt_raw = np.degrees(np.arctan(np.abs(off) * 1e-3))
    return dict(cfg=c, lim=lim, base=base, res=res, T=T, resid=resid, tilt=tilt, off=off, tilt_raw=tilt_raw)


def selftest_table(s):
    return pd.DataFrame([[ax, f"{s['lim'][ax][0]:.2f} … {s['lim'][ax][1]:.2f}", f"{s['base'][ax]:.3f}", f"{m:.3f}",
                          f"{dv:+.1f}", "pass" if ok else "fail"] for ax, m, dv, ok in s["res"]],
                        columns=["Axis", "Datasheet limits at Vs [g]", "Baseline Δ [g]", "Measured Δ [g]", "Deviation [%]", "Result"])


def fig_selftest(s, mode="light"):
    P = pal(mode)
    c, base, lim = s["cfg"], s["base"], s["lim"]
    losses = np.arange(0, 61)
    fig = go.Figure()
    fig.add_hrect(y0=base["z"] * (1 - c["tol"] / 100), y1=base["z"] * (1 + c["tol"] / 100), fillcolor=P["pass_band"], line_width=0,
                  annotation_text=f"pass band ±{c['tol']} %", annotation_font_color=P["ok"])
    y = base["z"] * (1 - losses / 100)
    fig.add_trace(go.Scatter(x=losses, y=y, line=dict(color=P["pri"], width=3), name="Δz vs. gain loss"))
    fig.add_hline(y=lim["z"][0], line_dash="dot", line_color=P["bad"], annotation_text="datasheet minimum",
                  annotation_font_color=P["bad"])
    fig.add_trace(go.Scatter(x=[c["loss"]], y=[base["z"] * (1 - c["loss"] / 100)], mode="markers",
                             marker=dict(size=13, color=P["marker"], symbol="diamond"), name=f"current setting: {c['loss']:g} % gain loss"))
    fig.update_xaxes(title="Gain loss of the sensing element (%)")
    fig.update_yaxes(title="Self-test output change, z (g)")
    return (style(fig, mode, 370, "A gain loss leaves the pass band long before it leaves the datasheet limits"),
            pd.DataFrame({"gain loss (%)": losses, "self-test delta z (g)": y}))


def fig_drift(s, mode="light"):
    P = pal(mode)
    T, resid, tilt, off, tilt_raw, comp = s["T"], s["resid"], s["tilt"], s["off"], s["tilt_raw"], s["cfg"]["comp"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.5, 0.5])
    fig.add_trace(go.Scatter(x=T, y=off, line=dict(color=P["neu"], width=2, dash="dash"), name="without temperature compensation",
                             legendgroup="raw"), 1, 1)
    fig.add_trace(go.Scatter(x=T, y=tilt_raw, line=dict(color=P["neu"], width=2, dash="dash"), name="without temperature compensation",
                             legendgroup="raw", showlegend=False), 2, 1)
    if comp:
        fig.add_trace(go.Scatter(x=T, y=resid, line=dict(color=P["pri"], width=2.5), name="with compensation (residual)",
                                 legendgroup="comp"), 1, 1)
        fig.add_trace(go.Scatter(x=T, y=tilt, line=dict(color=P["pri"], width=2.5), name="with compensation (residual)",
                                 legendgroup="comp", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=[T[0], T[-1]], y=[2, 2], mode="lines", line=dict(color=P["bad"], dash="dot", width=2),
                             name="tilt alarm threshold 2°"), 2, 1)
    fig.update_xaxes(title_text="Temperature (°C)", row=2, col=1)
    fig.update_yaxes(title_text="x-axis offset (mg)", row=1, col=1)
    fig.update_yaxes(title_text="Apparent tilt (°)", rangemode="tozero", row=2, col=1)
    data = {"temperature (°C)": T, "offset without compensation (mg)": off, "apparent tilt without compensation (deg)": tilt_raw}
    if comp:
        data.update({"offset after compensation (mg)": resid, "apparent tilt after compensation (deg)": tilt})
    return style(fig, mode, 470, "Offset drift and the tilt it would fake"), pd.DataFrame(data)


def compute_drift_correction(p, t_lo=10.0, t_hi=70.0, n=1500, seed=3, tco=0.4, quad_ppm=40.0):
    """Compare calibration methods that turn (output voltage, temperature) back into acceleration.

    The data come from the sensing-element model over the plant temperature range: cubic spring nonlinearity,
    stiffness temperature coefficient, a linear plus a small quadratic 0-g offset drift and readout noise.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(seed)
    a = rng.uniform(p.a_min, p.a_max, n)
    T = rng.uniform(t_lo, t_hi, n)
    f25 = sm.figures_of_merit(replace(p, temp_c=25.0))
    V = np.empty(n)
    for i in range(n):
        V[i] = sm.static_output_mv(replace(p, temp_c=float(T[i])), np.array([a[i]]))[0]
    S25 = f25["S"]
    off_mg = tco * (T - 25) + quad_ppm * 1e-3 * (T - 25) ** 2 / 10
    V = V + off_mg * 1e-3 * S25 + rng.normal(0, f25["noise_mv"], n)
    X = np.column_stack([V, T])
    Xtr, Xte, atr, ate = train_test_split(X, a, test_size=0.3, random_state=0)
    span = p.a_max - p.a_min
    out = []
    # classical: straight line fitted at 25 °C, temperature ignored
    a25 = np.linspace(p.a_min, p.a_max, 21)
    v25 = sm.static_output_mv(replace(p, temp_c=25.0), a25)
    s, c0 = np.polyfit(a25, v25, 1)
    pred = {"Classical line at 25 °C (ignores T)": (Xte[:, 0] - c0) / s}
    models = {
        "Linear in (V, T)": LinearRegression(),
        "Polynomial (V, T), degree 3": make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression()),
        "Gradient boosting": GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3),
        "Neural network (MLP)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=3000,
                                                                              random_state=0, learning_rate_init=0.01)),
    }
    for name, mdl in models.items():
        mdl.fit(Xtr, atr)
        pred[name] = mdl.predict(Xte)
    for name, pr in pred.items():
        err = pr - ate
        out.append((name, float(np.sqrt(np.mean(err ** 2)) * 1e3), float(np.sqrt(np.mean(err ** 2)) / span * 100),
                    float(np.max(np.abs(err)) / span * 100)))
    df = pd.DataFrame(out, columns=["Method", "RMSE (mg)", "RMSE (% of span)", "Max error (% of span)"])
    return dict(table=df, Xte=Xte, ate=ate, pred=pred)


def fig_drift_correction(dc, mode="light"):
    P = pal(mode)
    df = dc["table"]
    cols = [P["neu"], P["sec"], P["blue"], P["warn"], P["pri"]]
    fig = go.Figure(go.Bar(x=df["Method"], y=df["RMSE (% of span)"], marker_color=cols[:len(df)], name="RMSE (% of span)",
                           text=[f"{v:.3f} %" for v in df["RMSE (% of span)"]], textposition="outside"))
    fig.update_yaxes(title="RMSE (% of span)")
    return style(fig, mode, 400, "Drift correction — error after each calibration method")


# ------------------------------------------------------------------------------------------ bundle
def zip_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data if isinstance(data, (bytes, str)) else json.dumps(data))
    return buf.getvalue()

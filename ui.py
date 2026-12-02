"""Shared look-and-feel for the Vibration Node Lab (modelled on the course's Sensor Lab Studio)."""
import html
import streamlit as st
import plotly.graph_objects as go

RED, DARK, BLUE, GREEN, AMBER, GREY = "#9B1C1C", "#6E1212", "#2B5C8A", "#2E7D32", "#B26A00", "#5A5A5A"
SERIF = "Georgia, 'Times New Roman', serif"

CSS = f"""
<style>
h1, h2, h3, h4 {{ font-family: {SERIF}; color: {DARK}; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {{ color: {DARK}; font-family: {SERIF}; }}
.vn-banner {{ background: linear-gradient(120deg, #5E0E0E 0%, {RED} 70%, #B23A3A 100%); color: #fff;
  border-radius: 6px; padding: 26px 30px 22px; margin: 0 0 18px; box-shadow: 0 2px 8px rgba(0,0,0,.18); }}
.vn-banner .kicker {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; opacity: .85; }}
.vn-banner .title {{ font-family: {SERIF}; font-size: 2.05rem; font-weight: 700; line-height: 1.15; margin: 6px 0 8px; }}
.vn-banner .sub {{ font-size: 1.0rem; opacity: .93; max-width: 60rem; line-height: 1.5; }}
.vn-problem {{ background: #F4F1F1; border-left: 5px solid {RED}; padding: 12px 16px; border-radius: 3px;
  margin: 0 0 18px; line-height: 1.55; color: #222; }}
.vn-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 14px; margin: 4px 0 16px; }}
.vn-card {{ background: #fff; border: 1px solid #E4E0E0; border-top: 4px solid {RED}; border-radius: 6px;
  padding: 12px 14px 10px; box-shadow: 0 1px 3px rgba(0,0,0,.05); }}
.vn-card .lab {{ font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; color: #555; font-weight: 600; }}
.vn-card .val {{ font-family: {SERIF}; font-size: 2.0rem; color: {RED}; font-weight: 700; line-height: 1.1; margin-top: 6px; }}
.vn-card .val small {{ font-size: .95rem; color: #333; font-weight: 600; margin-left: 4px; }}
.vn-card .meta {{ font-size: .82rem; color: #444; margin-top: 4px; }}
.vn-card .hint {{ font-size: .76rem; color: #666; font-style: italic; border-top: 1px dashed #ddd; margin-top: 6px; padding-top: 5px; }}
.vn-card.ok {{ border-top-color: {GREEN}; }} .vn-card.warn {{ border-top-color: {AMBER}; }} .vn-card.bad {{ border-top-color: #C62828; }}
.vn-read {{ background: #F7F7F7; border-left: 4px solid #333; padding: 9px 14px; font-size: .9rem; color: #333;
  border-radius: 3px; margin: 6px 0 14px; line-height: 1.5; }}
.vn-step {{ background: #fff; border: 1px solid #E4E0E0; border-radius: 6px; padding: 14px 16px; height: 100%; }}
.vn-step .n {{ font-family: {SERIF}; color: {RED}; font-size: 1.15rem; font-weight: 700; }}
.vn-step p {{ font-size: .88rem; color: #444; margin: 6px 0 0; line-height: 1.45; }}
.vn-team {{ border: 1px solid #E4E0E0; border-radius: 6px; padding: 12px 16px; background: #FBFAFA; font-size: .92rem; color: #333; }}
.vn-team b {{ font-family: {SERIF}; color: {DARK}; }}
.vn-pill {{ display: inline-block; padding: 1px 9px; border-radius: 10px; font-size: .78rem; font-weight: 600; }}
.vn-pill.ok {{ background: #E6F2E7; color: {GREEN}; }} .vn-pill.bad {{ background: #FBE7E7; color: #B71C1C; }}
.vn-foot {{ color: #777; font-size: .78rem; margin-top: 26px; border-top: 1px solid #eee; padding-top: 8px; }}
div[data-testid="stMetricValue"] {{ font-family: {SERIF}; color: {RED}; }}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def banner(kicker: str, title: str, sub: str):
    st.markdown(f'<div class="vn-banner"><div class="kicker">{html.escape(kicker)}</div>'
                f'<div class="title">{html.escape(title)}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def problem(text: str):
    st.markdown(f'<div class="vn-problem">{text}</div>', unsafe_allow_html=True)


def _lab(text: str) -> str:
    """Escape a card label; keep Greek letters lower-case (CSS upper-casing turns σ into Σ)."""
    out = html.escape(text)
    for ch in "σµμζβωΔ":
        out = out.replace(ch, f'<span style="text-transform:none">{ch}</span>')
    return out


def cards(items):
    """items: list of dicts {label, value, unit, meta, hint, state}"""
    out = ['<div class="vn-grid">']
    for it in items:
        cls = "vn-card " + it.get("state", "")
        out.append(f'<div class="{cls}"><div class="lab">{_lab(it["label"])}</div>'
                   f'<div class="val">{it["value"]}<small>{html.escape(it.get("unit", ""))}</small></div>'
                   + (f'<div class="meta">{it["meta"]}</div>' if it.get("meta") else "")
                   + (f'<div class="hint">{it["hint"]}</div>' if it.get("hint") and explain() else "")
                   + '</div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def explain() -> bool:
    return bool(st.session_state.get("student_mode", True))


def read(text: str):
    if explain():
        st.markdown(f'<div class="vn-read"><b>How to read this:</b> {text}</div>', unsafe_allow_html=True)


def pill(ok: bool, yes="met", no="not met"):
    return f'<span class="vn-pill {"ok" if ok else "bad"}">{yes if ok else no}</span>'


def footer():
    st.markdown('<div class="vn-foot">Vibration Node Lab · Sensing Technology Design Project, GUC · '
                'model validated against the course reference Sensor Lab Studio (v2026-09-21)</div>', unsafe_allow_html=True)


def fig_style(fig, h=400, title=None):
    fig.update_layout(template="plotly_white", height=h,
                      title=dict(text=title, font=dict(family=SERIF, size=16, color=DARK), y=0.985, yanchor="top", x=0.01) if title else None,
                      font=dict(size=13), margin=dict(l=60, r=24, t=92 if title else 40, b=52),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)),
                      colorway=[RED, BLUE, GREY, GREEN, AMBER])
    fig.update_xaxes(showline=True, linecolor="#999", mirror=False, gridcolor="#EEE")
    fig.update_yaxes(showline=True, linecolor="#999", gridcolor="#EEE")
    # log axes: label 1-2-5 steps with plain numbers (Plotly otherwise prints every minor digit)
    fig.for_each_xaxis(_log_ticks)
    fig.for_each_yaxis(_log_ticks)
    return fig


_LOG_VALS = [m * 10.0 ** e for e in range(-6, 8) for m in (1, 2, 5)]


def _tick_label(v: float) -> str:
    if v >= 1e4:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


def _log_ticks(ax):
    if ax.type == "log":
        ax.update(tickmode="array", tickvals=_LOG_VALS, ticktext=[_tick_label(v) for v in _LOG_VALS], dtick=None)


def _ann(v, log):
    import math
    return math.log10(v) if log else v


def vline(fig, x, text=None, color="black", dash="dot", logx=True):
    """Vertical marker. Shapes on log axes take data values, annotations take log10 values, so add them separately."""
    fig.add_vline(x=x, line_dash=dash, line_color=color, line_width=1.3)
    if text:
        fig.add_annotation(x=_ann(x, logx), y=1, xref="x", yref="paper", text=text, showarrow=False,
                           xanchor="left", yanchor="top", xshift=3, font=dict(size=11, color=color))


def hline(fig, y, text=None, color="black", dash="dot", logy=True, anchor="right"):
    fig.add_hline(y=y, line_dash=dash, line_color=color, line_width=1.3)
    if text:
        fig.add_annotation(x=1 if anchor == "right" else 0, y=_ann(y, logy), xref="paper", yref="y", text=text,
                           showarrow=False, xanchor=anchor, yanchor="bottom", font=dict(size=11, color=color))


def vband(fig, x0, x1, fill, text=None, logx=True, color="#555"):
    fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, line_width=0, layer="below")
    if text:
        fig.add_annotation(x=_ann(x0, logx), y=1, xref="x", yref="paper", text=text, showarrow=False,
                           xanchor="left", yanchor="top", xshift=3, yshift=-2, font=dict(size=11, color=color))


def chart(fig, h=400, title=None):
    st.plotly_chart(fig_style(fig, h, title))

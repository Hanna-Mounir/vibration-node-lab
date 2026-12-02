"""Shared look-and-feel for the Vibration Node Lab (modelled on the course's Sensor Lab Studio)."""
import html
import streamlit as st
import plotly.graph_objects as go

RED, DARK, BLUE, GREEN, AMBER, GREY = "#9B1C1C", "#6E1212", "#2B5C8A", "#2E7D32", "#B26A00", "#5A5A5A"
SERIF = "Georgia, 'Times New Roman', serif"

# Light values reproduce the original look exactly; dark values are used when the app runs in Streamlit's dark theme.
LIGHT_VARS = dict(accent=RED, head=DARK, card="#FFFFFF", border="#E4E0E0", lab="#555555", meta="#444444", hint="#666666",
                  dash="#DDDDDD", panel="#F4F1F1", ptext="#222222", read="#F7F7F7", rborder="#333333", rtext="#333333",
                  team="#FBFAFA", foot="#777777", rule="#EEEEEE", unit="#333333", th="#2B2B2B", alt="#F7F7F7", row="#FFFFFF",
                  okbg="#E6F2E7", ok=GREEN, badbg="#FBE7E7", bad="#B71C1C", green=GREEN, amber=AMBER, red2="#C62828",
                  shadow="rgba(0,0,0,.05)")
DARK_VARS = dict(accent="#F07C7C", head="#F2B8B8", card="#1A1D24", border="#2E323C", lab="#A9ADB6", meta="#C9CCD2",
                 hint="#9A9EA7", dash="#3A3E48", panel="#1E2129", ptext="#E4E4E4", read="#1A1D24", rborder="#8A8F99",
                 rtext="#D5D7DC", team="#1A1D24", foot="#8A8F99", rule="#2A2D35", unit="#D5D7DC", th="#0B0C10", alt="#1A1D24",
                 row="#14161C", okbg="#1E3A22", ok="#81C784", badbg="#3A1E1E", bad="#EF9A9A", green="#66BB6A", amber="#FFB74D",
                 red2="#EF5350", shadow="rgba(0,0,0,.35)")


def _vars(d):
    return "; ".join(f"--vn-{k}: {v}" for k, v in d.items())


CSS = f"""
<style>
:root {{ {_vars(LIGHT_VARS)}; }}
body[data-vn-theme="dark"] {{ {_vars(DARK_VARS)}; }}
h1, h2, h3, h4 {{ font-family: {SERIF}; color: var(--vn-head); letter-spacing: -0.01em; }}
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {{ color: var(--vn-head); font-family: {SERIF}; }}
.vn-banner {{ background: linear-gradient(120deg, #5E0E0E 0%, {RED} 70%, #B23A3A 100%); color: #fff;
  border-radius: 6px; padding: 26px 30px 22px; margin: 0 0 18px; box-shadow: 0 2px 8px rgba(0,0,0,.18); }}
.vn-banner .kicker {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; opacity: .85; }}
.vn-banner .title {{ font-family: {SERIF}; font-size: 2.05rem; font-weight: 700; line-height: 1.15; margin: 6px 0 8px; color: #fff; }}
.vn-banner .sub {{ font-size: 1.0rem; opacity: .93; max-width: 60rem; line-height: 1.5; }}
.vn-problem {{ background: var(--vn-panel); border-left: 5px solid var(--vn-accent); padding: 12px 16px; border-radius: 3px;
  margin: 0 0 18px; line-height: 1.55; color: var(--vn-ptext); }}
.vn-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 14px; margin: 4px 0 16px; }}
.vn-card {{ background: var(--vn-card); border: 1px solid var(--vn-border); border-top: 4px solid var(--vn-accent); border-radius: 6px;
  padding: 12px 14px 10px; box-shadow: 0 1px 3px var(--vn-shadow); }}
.vn-card .lab {{ font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; color: var(--vn-lab); font-weight: 600; }}
.vn-card .val {{ font-family: {SERIF}; font-size: 2.0rem; color: var(--vn-accent); font-weight: 700; line-height: 1.1; margin-top: 6px; }}
.vn-card .val small {{ font-size: .95rem; color: var(--vn-unit); font-weight: 600; margin-left: 4px; }}
.vn-card .meta {{ font-size: .82rem; color: var(--vn-meta); margin-top: 4px; }}
.vn-card .hint {{ font-size: .76rem; color: var(--vn-hint); font-style: italic; border-top: 1px dashed var(--vn-dash); margin-top: 6px; padding-top: 5px; }}
.vn-card.ok {{ border-top-color: var(--vn-green); }} .vn-card.warn {{ border-top-color: var(--vn-amber); }} .vn-card.bad {{ border-top-color: var(--vn-red2); }}
.vn-read {{ background: var(--vn-read); border-left: 4px solid var(--vn-rborder); padding: 9px 14px; font-size: .9rem; color: var(--vn-rtext);
  border-radius: 3px; margin: 6px 0 14px; line-height: 1.5; }}
.vn-step {{ background: var(--vn-card); border: 1px solid var(--vn-border); border-radius: 6px; padding: 14px 16px; height: 100%; }}
.vn-step .n {{ font-family: {SERIF}; color: var(--vn-accent); font-size: 1.15rem; font-weight: 700; }}
.vn-step p {{ font-size: .88rem; color: var(--vn-meta); margin: 6px 0 0; line-height: 1.45; }}
.vn-team {{ border: 1px solid var(--vn-border); border-radius: 6px; padding: 12px 16px; background: var(--vn-team); font-size: .92rem; color: var(--vn-rtext); }}
.vn-team b {{ font-family: {SERIF}; color: var(--vn-head); }}
.vn-pill {{ display: inline-block; padding: 1px 9px; border-radius: 10px; font-size: .78rem; font-weight: 600; }}
.vn-pill.ok {{ background: var(--vn-okbg); color: var(--vn-ok); }} .vn-pill.bad {{ background: var(--vn-badbg); color: var(--vn-bad); }}
.vn-foot {{ color: var(--vn-foot); font-size: .78rem; margin-top: 26px; border-top: 1px solid var(--vn-rule); padding-top: 8px; }}
.vn-table {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
.vn-table th {{ background: var(--vn-th); color: #fff; padding: 6px; text-align: left; }}
.vn-table td {{ padding: 6px; border-bottom: 1px solid var(--vn-rule); }}
.vn-table tr.r0 {{ background: var(--vn-row); }} .vn-table tr.r1 {{ background: var(--vn-alt); }}
div[data-testid="stMetricValue"] {{ font-family: {SERIF}; color: var(--vn-accent); }}
</style>
"""

# Marks <body data-vn-theme="light|dark"> from the app's actual background colour, so the custom HTML above follows
# whichever theme Streamlit is showing (device setting or the ⋮ menu) and switches instantly when it changes.
THEME_JS = """
<script>
(function () {
  const doc = window.parent.document;
  if (doc.getElementById("vn-theme-watch")) return;
  const s = doc.createElement("script");
  s.id = "vn-theme-watch";
  s.textContent = `
    (function () {
      function lum(c) { const m = (c || "").match(/[0-9.]+/g); if (!m) return 1;
        return (0.299 * +m[0] + 0.587 * +m[1] + 0.114 * +m[2]) / 255; }
      function apply() {
        const app = document.querySelector('[data-testid="stApp"]') || document.body;
        const t = lum(getComputedStyle(app).backgroundColor) < 0.5 ? "dark" : "light";
        if (document.body.getAttribute("data-vn-theme") !== t) document.body.setAttribute("data-vn-theme", t);
      }
      apply(); setInterval(apply, 400);
    })();`;
  doc.head.appendChild(s);
})();
</script>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def theme_watch():
    """Call once per run (it renders an invisible 0-px component)."""
    try:
        import streamlit.components.v1 as components
        components.html(THEME_JS, height=0)
    except Exception:
        pass


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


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


def fig_style(fig, h=400, title=None, legend_y=1.02, top=None):
    fig.update_layout(template="plotly_white", height=h,
                      title=dict(text=title, font=dict(family=SERIF, size=16, color=DARK), y=0.985, yanchor="top", x=0.01) if title else None,
                      font=dict(size=13), margin=dict(l=60, r=24, t=top or (92 if title else 40), b=52),
                      legend=dict(orientation="h", yanchor="bottom", y=legend_y, x=0, font=dict(size=12)),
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


_DARK_MAP = {k.lower(): v for k, v in {
    RED: "#F07C7C", DARK: "#F2B8B8", BLUE: "#7FB2E5", GREEN: "#66BB6A", AMBER: "#FFB74D", GREY: "#A0A4AD",
    "black": "#E8E6E3", "#222": "#D0D0D0", "#333": "#9AA0A6", "#999": "#6B717B", "#555": "#A9ADB6"}.items()}
_DARK_REDS = [[0.0, "#1A1D24"], [0.25, "#4A1A1A"], [0.6, "#A33A3A"], [1.0, "#F5A3A3"]]


def _dc(c):
    if isinstance(c, str):
        return _DARK_MAP.get(c.lower(), c)
    if isinstance(c, (list, tuple)) and c and all(isinstance(x, str) for x in c):
        return [_DARK_MAP.get(x.lower(), x) for x in c]
    return c


def _recolor(obj, path):
    """Map a colour property (e.g. ('line', 'color')) of a Plotly object to its dark equivalent, if it exists."""
    try:
        parent = obj
        for key in path[:-1]:
            parent = getattr(parent, key)
        cur = getattr(parent, path[-1])
        if cur is not None:
            setattr(parent, path[-1], _dc(cur))
    except (AttributeError, ValueError, TypeError):
        pass


def _darken(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=[_dc(c) for c in (RED, BLUE, GREY, GREEN, AMBER)])
    if fig.layout.title and fig.layout.title.text:
        fig.layout.title.font.color = "#F2B8B8"
    fig.update_xaxes(linecolor="#5A5F69", gridcolor="#2A2D35", zerolinecolor="#3A3E48")
    fig.update_yaxes(linecolor="#5A5F69", gridcolor="#2A2D35", zerolinecolor="#3A3E48")
    for t in fig.data:
        for path in (("line", "color"), ("marker", "color"), ("marker", "line", "color"), ("fillcolor",)):
            _recolor(t, path)
        if t.type == "heatmap":
            t.colorscale = _DARK_REDS
    for s in fig.layout.shapes:
        _recolor(s, ("line", "color"))
    for a in fig.layout.annotations:
        _recolor(a, ("font", "color"))
    return fig


def chart(fig, h=400, title=None, **kw):
    fig = fig_style(fig, h, title, **kw)
    if is_dark():
        fig = _darken(fig)
    st.plotly_chart(fig)

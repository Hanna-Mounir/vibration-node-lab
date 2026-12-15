"""Look-and-feel of Vibration Node Lab: a futuristic data-interface (HUD) style with matching light and dark themes."""
import html
import re

import streamlit as st

import figs

# -------------------------------------------------------------------------------------------- theme variables
LIGHT_VARS = dict(
    bg="#F3F7FB", grid="rgba(14,116,144,0.07)", panel="rgba(255,255,255,0.92)", panel2="#EAF2F8",
    border="rgba(14,116,144,0.22)", border2="rgba(14,116,144,0.45)", accent="#0E7490", accent2="#6D28D9",
    glow="rgba(14,116,144,0.0)", text="#0B1726", muted="#4A5B70", faint="#6B7C90",
    ok="#047857", warn="#B45309", bad="#BE123C", okbg="rgba(4,120,87,0.10)", badbg="rgba(190,18,60,0.10)",
    th="#0B2236", thtext="#E6FBFF", alt="rgba(14,116,144,0.05)", shadow="0 1px 2px rgba(11,23,38,0.06)",
    valglow="none")
DARK_VARS = dict(
    bg="#050A14", grid="rgba(34,211,238,0.055)", panel="rgba(10,22,40,0.78)", panel2="#0B1830",
    border="rgba(34,211,238,0.20)", border2="rgba(34,211,238,0.55)", accent="#22D3EE", accent2="#A78BFA",
    glow="rgba(34,211,238,0.18)", text="#DCEBFA", muted="#93A8C0", faint="#6E829B",
    ok="#34D399", warn="#FBBF24", bad="#FB7185", okbg="rgba(52,211,153,0.12)", badbg="rgba(251,113,133,0.12)",
    th="#071425", thtext="#7DEBFF", alt="rgba(34,211,238,0.04)", shadow="0 0 0 1px rgba(34,211,238,0.04), 0 8px 24px rgba(0,0,0,0.35)",
    valglow="0 0 12px rgba(34,211,238,0.45)")


def _vars(d):
    return "; ".join(f"--vn-{k}: {v}" for k, v in d.items())


FONTS = ("https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Rajdhani:wght@500;600;700"
         "&family=Exo+2:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap")
ORB = "'Orbitron', 'Rajdhani', sans-serif"
RAJ = "'Rajdhani', 'Exo 2', sans-serif"
MONO = "'JetBrains Mono', ui-monospace, monospace"
EXO = "'Exo 2', 'Segoe UI', sans-serif"

CSS = f"""
<style>
@import url('{FONTS}');
:root {{ {_vars(LIGHT_VARS)}; }}
body[data-vn-theme="dark"] {{ {_vars(DARK_VARS)}; }}

/* fonts: Exo 2 for text, Rajdhani for headings and labels, Orbitron for read-outs */
[data-testid="stApp"] p, [data-testid="stApp"] label, [data-testid="stApp"] summary, [data-testid="stApp"] input,
[data-testid="stApp"] textarea, [data-testid="stApp"] li, [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"], [data-baseweb="popover"] li, [data-baseweb="popover"] p {{ font-family: {EXO}; }}
/* multiselect chips and dropdown options otherwise fall back to a serif font; icons keep their own font */
[data-testid="stMultiSelect"] *:not([data-testid="stIconMaterial"]), [role="listbox"] [role="option"],
[role="listbox"] [role="option"] *:not([data-testid="stIconMaterial"]) {{ font-family: {EXO} !important; }}
/* canvas: blueprint grid */
[data-testid="stApp"] {{
  background-image: linear-gradient(var(--vn-grid) 1px, transparent 1px), linear-gradient(90deg, var(--vn-grid) 1px, transparent 1px);
  background-size: 34px 34px; background-position: -1px -1px; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--vn-border); }}
[data-testid="stSidebarNavLink"] [data-testid="stSidebarNavLinkLabel"], [data-testid="stSidebarNavLink"] p {{ font-family: {RAJ};
  font-weight: 600; letter-spacing: .05em; font-size: 1.0rem; }}
[data-testid="stApp"] .stMarkdown p, [data-testid="stApp"] .stMarkdown li, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], .vn-problem, .vn-read, .vn-card .meta, .vn-card .hint, .vn-step p, .vn-node .d,
.vn-banner .sub, .vn-team, .vn-table td {{ font-family: {EXO}; }}
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {{ font-family: {RAJ}; color: var(--vn-accent); text-transform: uppercase;
  letter-spacing: .12em; font-size: .92rem; font-weight: 700; }}
h1, h2, h3, h4 {{ font-family: {RAJ}; letter-spacing: .02em; }}
h3, h4 {{ text-transform: uppercase; letter-spacing: .09em; color: var(--vn-text); }}
h3::before, h4::before {{ content: ""; display: inline-block; width: 8px; height: 8px; margin-right: 10px; vertical-align: middle;
  background: var(--vn-accent); box-shadow: 0 0 8px var(--vn-glow); transform: rotate(45deg) translateY(-2px); }}
[data-testid="stSidebar"] h3::before, [data-testid="stSidebar"] h4::before {{ width: 6px; height: 6px; margin-right: 8px; }}

/* tabs */
[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--vn-border); }}
[data-baseweb="tab"] p {{ font-family: {RAJ}; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; font-size: .92rem; }}
[data-baseweb="tab"][aria-selected="true"] p {{ color: var(--vn-accent); text-shadow: var(--vn-valglow); }}

/* buttons, popovers */
.stDownloadButton button, [data-testid="stPopover"] button, .stButton button {{
  font-family: {RAJ}; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; border: 1px solid var(--vn-border2);
  border-radius: 3px; }}
.stDownloadButton button:hover, [data-testid="stPopover"] button:hover, .stButton button:hover {{ box-shadow: 0 0 12px var(--vn-glow); }}

/* banner (HUD header) */
.vn-banner {{ position: relative; overflow: hidden; color: #E6FBFF; padding: 22px 28px 20px; margin: 0 0 18px; border-radius: 4px;
  background: radial-gradient(1200px 300px at 85% -40%, rgba(34,211,238,.28), transparent 60%),
              linear-gradient(115deg, #04101F 0%, #072238 55%, #0A2E4A 100%);
  border: 1px solid rgba(34,211,238,.45); box-shadow: 0 0 0 1px rgba(34,211,238,.08) inset, 0 10px 30px rgba(3,10,20,.25); }}
.vn-banner::before {{ content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(34,211,238,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(34,211,238,.08) 1px, transparent 1px);
  background-size: 22px 22px; mask-image: linear-gradient(90deg, transparent 0%, #000 55%); -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 55%); }}
.vn-banner .corner {{ position: absolute; width: 18px; height: 18px; border-color: #22D3EE; border-style: solid; }}
.vn-banner .c1 {{ top: 6px; left: 6px; border-width: 2px 0 0 2px; }} .vn-banner .c2 {{ top: 6px; right: 6px; border-width: 2px 2px 0 0; }}
.vn-banner .c3 {{ bottom: 6px; left: 6px; border-width: 0 0 2px 2px; }} .vn-banner .c4 {{ bottom: 6px; right: 6px; border-width: 0 2px 2px 0; }}
.vn-banner .kicker {{ font-family: {MONO}; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; color: #7DEBFF; }}
.vn-banner .kicker .dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #34D399; margin-right: 8px;
  box-shadow: 0 0 8px #34D399; vertical-align: middle; }}
.vn-banner .title {{ font-family: {ORB}; font-size: 2.0rem; font-weight: 800; line-height: 1.15; margin: 8px 0 8px; letter-spacing: .04em;
  background: linear-gradient(90deg, #E6FBFF 0%, #7DEBFF 55%, #A78BFA 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.vn-banner .sub {{ font-size: 1.0rem; color: #B9D7EA; max-width: 62rem; line-height: 1.5; }}
.vn-banner .tags {{ margin-top: 12px; }}
.vn-banner .tag {{ display: inline-block; font-family: {MONO}; font-size: .7rem; letter-spacing: .08em; color: #7DEBFF;
  border: 1px solid rgba(34,211,238,.4); padding: 2px 8px; margin: 0 6px 4px 0; border-radius: 2px; background: rgba(34,211,238,.06); }}

/* panels */
.vn-problem {{ position: relative; background: var(--vn-panel); border: 1px solid var(--vn-border); border-left: 3px solid var(--vn-accent);
  padding: 12px 16px; border-radius: 3px; margin: 0 0 18px; line-height: 1.55; color: var(--vn-text); box-shadow: var(--vn-shadow); }}
.vn-problem b:first-child {{ font-family: {RAJ}; text-transform: uppercase; letter-spacing: .08em; color: var(--vn-accent); }}
.vn-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 12px; margin: 4px 0 16px; }}
.vn-card {{ position: relative; background: var(--vn-panel); border: 1px solid var(--vn-border); border-radius: 3px;
  padding: 12px 14px 10px; box-shadow: var(--vn-shadow); overflow: hidden; }}
.vn-card::before {{ content: ""; position: absolute; left: 0; top: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, var(--vn-accent), transparent 85%); }}
.vn-card::after {{ content: ""; position: absolute; right: 6px; top: 6px; width: 10px; height: 10px;
  border-top: 1.5px solid var(--vn-border2); border-right: 1.5px solid var(--vn-border2); }}
.vn-card.ok::before {{ background: linear-gradient(90deg, var(--vn-ok), transparent 85%); }}
.vn-card.warn::before {{ background: linear-gradient(90deg, var(--vn-warn), transparent 85%); }}
.vn-card.bad::before {{ background: linear-gradient(90deg, var(--vn-bad), transparent 85%); }}
.vn-card .lab {{ font-family: {RAJ}; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: var(--vn-muted); font-weight: 700; }}
.vn-card .lab .st {{ display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: 6px; vertical-align: middle; background: var(--vn-accent); }}
.vn-card.ok .lab .st {{ background: var(--vn-ok); }} .vn-card.warn .lab .st {{ background: var(--vn-warn); }} .vn-card.bad .lab .st {{ background: var(--vn-bad); }}
.vn-card .val {{ font-family: {ORB}; font-size: 1.62rem; color: var(--vn-accent); font-weight: 700; line-height: 1.15; margin-top: 6px;
  text-shadow: var(--vn-valglow); letter-spacing: .02em; }}
.vn-card .val small {{ font-family: {RAJ}; font-size: .92rem; color: var(--vn-muted); font-weight: 600; margin-left: 6px; text-shadow: none; letter-spacing: .04em; }}
.vn-card .meta {{ font-size: .8rem; color: var(--vn-muted); margin-top: 4px; }}
.vn-card .delta {{ font-family: {MONO}; font-size: .72rem; margin-top: 3px; color: var(--vn-accent2); }}
.vn-card .hint {{ font-size: .75rem; color: var(--vn-faint); border-top: 1px dashed var(--vn-border); margin-top: 6px; padding-top: 5px; }}
.vn-read {{ background: var(--vn-panel); border: 1px solid var(--vn-border); border-left: 3px solid var(--vn-accent2); padding: 9px 14px;
  font-size: .9rem; color: var(--vn-text); border-radius: 3px; margin: 6px 0 14px; line-height: 1.5; }}
.vn-read b {{ font-family: {RAJ}; text-transform: uppercase; letter-spacing: .08em; color: var(--vn-accent2); }}
.vn-step {{ position: relative; background: var(--vn-panel); border: 1px solid var(--vn-border); border-radius: 3px; padding: 14px 16px; height: 100%;
  box-shadow: var(--vn-shadow); }}
.vn-step .n {{ font-family: {MONO}; color: var(--vn-accent); font-size: .74rem; letter-spacing: .14em; }}
.vn-step .t {{ font-family: {RAJ}; font-size: 1.15rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--vn-text); margin-top: 2px; }}
.vn-step p {{ font-size: .86rem; color: var(--vn-muted); margin: 6px 0 0; line-height: 1.45; }}
.vn-team {{ border: 1px solid var(--vn-border); border-radius: 3px; padding: 12px 16px; background: var(--vn-panel); font-size: .92rem; color: var(--vn-muted); }}
.vn-team b {{ font-family: {RAJ}; font-size: 1.05rem; color: var(--vn-text); letter-spacing: .05em; }}
.vn-pill {{ display: inline-block; padding: 1px 9px; border-radius: 2px; font-family: {MONO}; font-size: .72rem; font-weight: 600;
  letter-spacing: .06em; text-transform: uppercase; }}
.vn-pill.ok {{ background: var(--vn-okbg); color: var(--vn-ok); border: 1px solid var(--vn-ok); }}
.vn-pill.bad {{ background: var(--vn-badbg); color: var(--vn-bad); border: 1px solid var(--vn-bad); }}
.vn-basis {{ display: inline-block; padding: 1px 8px; border-radius: 2px; font-family: {MONO}; font-size: .70rem; font-weight: 600;
  letter-spacing: .05em; text-transform: uppercase; white-space: nowrap; border: 1px solid currentColor; }}
.vn-basis.measured {{ color: var(--vn-ok); background: var(--vn-okbg); }}
.vn-basis.simulated {{ color: var(--vn-accent); background: var(--vn-alt); }}
.vn-basis.assumed {{ color: var(--vn-warn); background: rgba(180,83,9,0.08); }}
.vn-basis.datasheet {{ color: var(--vn-accent2); background: rgba(109,40,217,0.07); }}
.vn-table td.num {{ font-family: {MONO}; font-size: .84rem; white-space: nowrap; }}
.vn-foot {{ font-family: {MONO}; color: var(--vn-faint); font-size: .72rem; letter-spacing: .06em; margin-top: 26px;
  border-top: 1px solid var(--vn-border); padding-top: 8px; }}
.vn-table {{ width: 100%; border-collapse: collapse; font-size: .92rem; border: 1px solid var(--vn-border); }}
.vn-table th {{ background: var(--vn-th); color: var(--vn-thtext); padding: 7px 8px; text-align: left; font-family: {RAJ};
  text-transform: uppercase; letter-spacing: .08em; font-size: .85rem; }}
.vn-table td {{ padding: 7px 8px; border-bottom: 1px solid var(--vn-border); color: var(--vn-text); }}
.vn-table tr.r1 {{ background: var(--vn-alt); }}

/* equal-size boxes: one grid per row, every cell stretches to the tallest */
.vn-row {{ display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 12px; align-items: stretch; margin: 4px 0 6px; }}
.vn-row .vn-step {{ height: 100%; box-sizing: border-box; }}
@media (max-width: 800px) {{ .vn-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 640px) {{ .vn-row {{ grid-template-columns: 1fr; }} }}
.vn-grid.c3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
@media (max-width: 900px) {{ .vn-grid.c3 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
/* node signal chain */
.vn-flow {{ display: flex; align-items: stretch; gap: 0; flex-wrap: wrap; margin: 6px 0 18px; }}
.vn-node {{ flex: 1 1 140px; min-width: 130px; background: var(--vn-panel); border: 1px solid var(--vn-border); border-radius: 3px;
  padding: 10px 12px; box-shadow: var(--vn-shadow); }}
.vn-node .k {{ font-family: {MONO}; font-size: .68rem; color: var(--vn-accent); letter-spacing: .12em; }}
.vn-node .h {{ font-family: {RAJ}; font-weight: 700; font-size: 1.02rem; text-transform: uppercase; letter-spacing: .05em; color: var(--vn-text); }}
.vn-node .d {{ font-size: .78rem; color: var(--vn-muted); line-height: 1.35; margin-top: 3px; }}
.vn-node.out {{ border-color: var(--vn-border2); }}
.vn-arrow {{ flex: 0 0 26px; display: flex; align-items: center; justify-content: center; color: var(--vn-accent); font-size: 1.1rem; }}
.vn-out {{ font-family: {MONO}; font-size: .7rem; display: block; margin-top: 3px; }}
.vn-out.ok {{ color: var(--vn-ok); }} .vn-out.warn {{ color: var(--vn-warn); }} .vn-out.bad {{ color: var(--vn-bad); }}

/* metrics */
div[data-testid="stMetricValue"] {{ font-family: {ORB}; color: var(--vn-accent); }}
/* hide the theme radio group in the ⋮ menu: the sidebar switch drives it */
[data-testid="stThemeSwitcher"] {{ display: none !important; }}
body.vn-switching [data-testid="stMainMenuPopover"] {{ opacity: 0 !important; }}
div[data-testid="stElementContainer"]:has(iframe[title="vn-theme-sync"]) {{ display: none; }}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


# -------------------------------------------------------------------------------------------- theme switching
def mode() -> str:
    return "dark" if st.session_state.get("dark", False) else "light"


def _context_mode():
    try:
        t = st.context.theme.type
        return t if t in ("light", "dark") else None
    except Exception:
        return None


def init_theme():
    """Until the visitor uses the switch, follow the theme the browser shows (device setting or a remembered choice)."""
    st.session_state.setdefault("dark_src", "auto")
    ctx = _context_mode()
    if st.session_state["dark_src"] == "auto" and ctx is not None:
        st.session_state["dark"] = ctx == "dark"
    st.session_state.setdefault("dark", False)


def on_theme_toggle():
    st.session_state["dark_src"] = "user"


_SYNC_JS = """<!-- vn-theme-sync -->
<script>
(function () {
  const desired = "__MODE__", force = __FORCE__;
  const P = window.parent, doc = P.document;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const store = { get() { try { return P.localStorage.getItem("vn-theme"); } catch (e) { return null; } },
                  set(v) { try { P.localStorage.setItem("vn-theme", v); } catch (e) {} } };
  function lum(c) { const m = (c || "").match(/[0-9.]+/g); if (!m) return 1; return (0.299 * +m[0] + 0.587 * +m[1] + 0.114 * +m[2]) / 255; }
  function native() { const app = doc.querySelector('[data-testid="stApp"]') || doc.body;
    return lum(P.getComputedStyle(app).backgroundColor) < 0.5 ? "dark" : "light"; }
  function rerun() {   // Streamlit's own "R" shortcut: re-runs the script so it sees the theme the browser shows
    doc.dispatchEvent(new KeyboardEvent("keydown", {key: "r", bubbles: true}));
    doc.dispatchEvent(new KeyboardEvent("keyup", {key: "r", bubbles: true}));
  }
  let busy = false;
  async function setNative(target) {   // select Light/Dark in Streamlit's own menu (its theme items are hidden by CSS)
    if (busy) return; busy = true;
    doc.body.classList.add("vn-switching");
    try {
      const btn = doc.querySelector('[data-testid="stMainMenuButton"]');
      if (!btn) return;
      btn.click();
      const id = target === "dark" ? "Dark" : "Light";
      for (let i = 0; i < 40; i++) {
        await sleep(40);
        const it = doc.querySelector('[data-testid="stMainMenuItem-theme-' + id + '"]');
        if (it) { it.click(); break; }
      }
      await sleep(120);
      if (doc.querySelector('[data-testid="stMainMenuPopover"]')) btn.click();
    } finally { await sleep(150); doc.body.classList.remove("vn-switching"); busy = false; }
  }
  let tries = 0, reruns = 0;
  async function sync() {
    if (busy) return;
    if (force) {                                   // the visitor used the switch: make the browser follow it
      store.set(desired);
      doc.body.setAttribute("data-vn-theme", desired);
      if (native() !== desired && tries < 6) { tries += 1; await setNative(desired); }
      return;
    }
    const pref = store.get();                      // a choice made earlier (any page, any visit)
    if (pref && pref !== native() && tries < 3) { tries += 1; await setNative(pref); }
    const n = native();
    doc.body.setAttribute("data-vn-theme", n);
    if (n !== desired && reruns < 3) { reruns += 1; await sleep(200); if (native() !== desired) rerun(); }
  }
  sync(); setInterval(sync, 700);
})();
</script>"""


def theme_sync():
    """Render the invisible helper that applies the sidebar switch to the whole app (custom styling + Streamlit theme)."""
    force = "true" if st.session_state.get("dark_src") == "user" else "false"
    st.iframe(_SYNC_JS.replace("__MODE__", mode()).replace("__FORCE__", force), height=1, alt="vn-theme-sync")


# -------------------------------------------------------------------------------------------- components
def banner(kicker: str, title: str, sub: str, tags=()):
    tg = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in tags)
    st.markdown(f'<div class="vn-banner"><span class="corner c1"></span><span class="corner c2"></span><span class="corner c3"></span>'
                f'<span class="corner c4"></span><div class="kicker"><span class="dot"></span>{html.escape(kicker)}</div>'
                f'<div class="title">{html.escape(title)}</div><div class="sub">{sub}</div>'
                + (f'<div class="tags">{tg}</div>' if tg else "") + '</div>', unsafe_allow_html=True)


def problem(text: str):
    st.markdown(f'<div class="vn-problem">{text}</div>', unsafe_allow_html=True)


def _lab(text: str) -> str:
    out = html.escape(text)
    for ch in "σµμζβωΔ":
        out = out.replace(ch, f'<span style="text-transform:none">{ch}</span>')
    return out


def cards(items, cols=None):
    """items: list of dicts {label, value, unit, meta, hint, state, delta}; cols=3 forces three equal columns."""
    out = [f'<div class="vn-grid{" c3" if cols == 3 else ""}">']
    for it in items:
        cls = "vn-card " + it.get("state", "")
        out.append(f'<div class="{cls}"><div class="lab"><span class="st"></span>{_lab(it["label"])}</div>'
                   f'<div class="val">{it["value"]}<small>{html.escape(it.get("unit", ""))}</small></div>'
                   + (f'<div class="meta">{it["meta"]}</div>' if it.get("meta") else "")
                   + (f'<div class="delta">{it["delta"]}</div>' if it.get("delta") else "")
                   + (f'<div class="hint">{it["hint"]}</div>' if it.get("hint") and explain() else "")
                   + '</div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def explain() -> bool:
    return bool(st.session_state.get("student_mode", True))


def read(text: str):
    if explain():
        st.markdown(f'<div class="vn-read"><b>How to read this ▸</b> {text}</div>', unsafe_allow_html=True)


def pill(ok: bool, yes="met", no="not met"):
    return f'<span class="vn-pill {"ok" if ok else "bad"}">{yes if ok else no}</span>'


def basis(tag: str) -> str:
    """Coloured badge for Measured / Simulated / Assumed / Datasheet."""
    key = tag.split()[0].lower()
    return f'<span class="vn-basis {html.escape(key)}">{html.escape(tag)}</span>'


def footer():
    st.markdown('<div class="vn-foot">VIBRATION NODE LAB · SELF-VALIDATING MEMS VIBRATION NODE · SENSING TECHNOLOGY DESIGN PROJECT · GUC</div>',
                unsafe_allow_html=True)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60] or "chart"


def chart(fig, name: str, data=None, note: str | None = None):
    """Show a styled figure with an export menu: PNG (camera icon), interactive HTML and the plotted data as CSV."""
    fn = _slug(name)
    st.plotly_chart(fig, theme=None, key=f"pc_{fn}",
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "filename": fn, "scale": 2}})
    with st.popover("Export", icon=":material/download:", key=f"pop_{fn}"):
        st.caption("PNG: use the camera icon on the chart toolbar (top right of the chart).")
        st.download_button("Chart (interactive HTML)", data=lambda: figs.fig_html(fig, name), file_name=f"{fn}.html",
                           mime="text/html", key=f"dlh_{fn}", icon=":material/insert_chart:", on_click="ignore")
        st.download_button("Data (CSV)", data=lambda: figs.csv_bytes(data if data is not None else figs.fig_to_df(fig)),
                           file_name=f"{fn}.csv", mime="text/csv", key=f"dlc_{fn}", icon=":material/table_view:", on_click="ignore")
        if note:
            st.caption(note)


def table(df, name: str, height=None):
    """Interactive table with a CSV download button (the table toolbar also offers download and search)."""
    fn = _slug(name)
    kw = {"height": height} if height else {}
    st.dataframe(df, hide_index=True, **kw)
    st.download_button("Table (CSV)", data=lambda: figs.csv_bytes(df), file_name=f"{fn}.csv", mime="text/csv",
                       key=f"dlt_{fn}", icon=":material/download:", on_click="ignore")


def html_table(rows, header, name: str):
    """Custom HTML table (used for pass/fail tables) plus CSV download. rows: list of tuples with HTML-safe cells."""
    import pandas as pd
    htm = ["<table class='vn-table'><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"]
    for i, r in enumerate(rows):
        htm.append(f"<tr class='r{i % 2}'>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    htm.append("</table>")
    st.markdown("".join(htm), unsafe_allow_html=True)
    plain = pd.DataFrame([[re.sub("<[^>]+>", "", str(c)) for c in r] for r in rows], columns=header)
    st.download_button("Table (CSV)", data=lambda: figs.csv_bytes(plain), file_name=f"{_slug(name)}.csv", mime="text/csv",
                       key=f"dlt_{_slug(name)}", icon=":material/download:", on_click="ignore")


def boxes(items):
    """A row of equal-size boxes. items: list of (kicker, title, text)."""
    cells = "".join(f'<div class="vn-step"><div class="n">{html.escape(k)}</div><div class="t">{html.escape(t)}</div>'
                    f'<p>{html.escape(d)}</p></div>' for k, t, d in items)
    st.markdown(f'<div class="vn-row" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def flow(nodes):
    """Signal-chain diagram. nodes: list of (key, heading, description, extra_html)."""
    out = ['<div class="vn-flow">']
    for i, (k, h, d, extra) in enumerate(nodes):
        if i:
            out.append('<div class="vn-arrow">➜</div>')
        out.append(f'<div class="vn-node{" out" if i == len(nodes) - 1 else ""}"><div class="k">{k}</div><div class="h">{h}</div>'
                   f'<div class="d">{d}</div>{extra}</div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)

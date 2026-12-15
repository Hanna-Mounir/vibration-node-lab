"""End-to-end test of the running app: every page, key settings, downloads, light/dark switching. Saves screenshots.

Run with the app on localhost:8501 (see .github/workflows/screenshots.yml). Writes shots/*.png, shots/capture_log.txt,
shots/boxes.json (element boxes for cropping) and shots/downloads/* (files downloaded through the app).
"""
import json
import os
import sys
import time
import traceback
from playwright.sync_api import sync_playwright

sys.path.insert(0, os.getcwd())
BASE = "http://localhost:8501"
W, H = 1440, 1000
LOG, BOXES, FAILS = [], {}, []
os.makedirs("shots/downloads", exist_ok=True)
# Reports the computed font of the first multiselect chip and the elements around it (for the chip-font fix).
CHIP_PROBE = """() => {
  const ms = document.querySelector('[data-testid="stMultiSelect"]');
  if (!ms) return 'no multiselect';
  const w = document.createTreeWalker(ms, NodeFilter.SHOW_TEXT); let n;
  while ((n = w.nextNode())) { if (n.textContent.trim().startsWith('Sensing')) break; }
  if (!n) return 'no chip text';
  const el = n.parentElement, chain = [];
  for (let e = el; e && e !== ms; e = e.parentElement)
    chain.push(e.tagName.toLowerCase() + (e.getAttribute('data-baseweb') ? '[bw=' + e.getAttribute('data-baseweb') + ']' : '')
               + (e.getAttribute('data-testid') ? '[tid=' + e.getAttribute('data-testid') + ']' : ''));
  return 'font=' + getComputedStyle(el).fontFamily + ' | chain=' + chain.join(' < ');
}"""


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def fail(msg):
    FAILS.append(msg)
    log("FAIL", msg)


def settle(page, timeout=180):
    time.sleep(1.2)
    t0 = time.time()
    while time.time() - t0 < timeout:
        sw = page.locator('[data-testid="stStatusWidget"]')
        running = sw.count() > 0 and sw.first.is_visible()
        spin = page.locator('[data-testid="stSpinner"]').count() > 0
        if not running and not spin:
            break
        time.sleep(0.6)
    time.sleep(1.4)


def check(page, name):
    n = page.locator('[data-testid="stException"]').count()
    if n:
        fail(f"exception on {name}: " + page.locator('[data-testid="stException"]').first.inner_text()[:1500])
    warn = page.locator('[data-testid="stAlertContentWarning"]').count()
    err = page.locator('[data-testid="stAlertContentError"]').count()
    log(f"ok {name}" + (f" (warnings {warn})" if warn else "") + (f" (errors {err})" if err else ""))


CONTENT_H = """() => {
  let h = 0;
  for (const el of document.querySelectorAll('*')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight) h = Math.max(h, el.scrollHeight);
  }
  return Math.max(h, document.body.scrollHeight);
}"""

BOXES_JS = """() => {
  const out = [];
  const add = (sel, kind) => document.querySelectorAll(sel).forEach((el, i) => {
    const r = el.getBoundingClientRect();
    if (r.width > 50 && r.height > 30) out.push({kind, i, x: r.x, y: r.y, w: r.width, h: r.height});
  });
  add('[data-testid="stPlotlyChart"]', 'chart');
  add('.vn-grid', 'cards');
  add('[data-testid="stDataFrame"], [data-testid="stTable"]', 'table');
  add('.vn-table', 'htable');
  add('[data-testid="stSidebar"]', 'sidebar');
  add('.vn-banner', 'banner');
  add('.vn-flow', 'flow');
  add('[data-testid="stTabs"] [role="tablist"]', 'tabs');
  add('[data-testid="stFileUploader"]', 'uploader');
  return out;
}"""

THEME_JS = """() => {
  const app = document.querySelector('[data-testid="stApp"]');
  const bg = getComputedStyle(app).backgroundColor;
  const m = bg.match(/[0-9.]+/g).map(Number);
  const lum = (0.299*m[0] + 0.587*m[1] + 0.114*m[2]) / 255;
  const svg = document.querySelector('[data-testid="stPlotlyChart"] .main-svg text');
  return {native: lum < 0.5 ? 'dark' : 'light', attr: document.body.getAttribute('data-vn-theme'),
          chartText: svg ? getComputedStyle(svg).fill : null, bg};
}"""


def shot(page, name):
    check(page, name)
    h = int(page.evaluate(CONTENT_H)) + 60
    page.set_viewport_size({"width": W, "height": max(H, min(h, 9500))})
    settle(page, timeout=30)
    BOXES[name] = page.evaluate(BOXES_JS)
    page.mouse.move(2, 2)          # no hover: keeps chart toolbars and tooltips out of the screenshot
    time.sleep(0.4)
    page.screenshot(path=f"shots/{name}.png")
    page.set_viewport_size({"width": W, "height": H})
    time.sleep(0.6)


def select(page, label, option):
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first
    box.scroll_into_view_if_needed()
    box.click()
    time.sleep(0.4)
    page.keyboard.type(option)
    time.sleep(0.3)
    page.keyboard.press("Enter")
    settle(page)


def slide(page, label, key, n):
    s = page.locator('[data-testid="stSlider"]').filter(has_text=label).get_by_role("slider").first
    s.scroll_into_view_if_needed()
    s.focus()
    for _ in range(n):
        page.keyboard.press(key)
        time.sleep(0.05)
    settle(page)


def slide_to(page, label, target, maxn=90):
    """Move a slider with the keyboard until its displayed value equals target (robust against dropped key presses)."""
    sl = page.locator('[data-testid="stSlider"]').filter(has_text=label).first
    sl.scroll_into_view_if_needed()
    thumb = sl.get_by_role("slider").first
    val = sl.locator('[data-testid="stSliderThumbValue"]').first
    def read():
        try:
            return float(val.inner_text().replace(",", "").split()[0])
        except Exception:
            return float(thumb.get_attribute("aria-valuenow"))
    for _ in range(maxn):
        v = read()
        if abs(v - target) < 1e-6:
            break
        thumb.focus()
        page.keyboard.press("ArrowRight" if v < target else "ArrowLeft")
        time.sleep(0.25)
    settle(page)
    v = read()
    (log if abs(v - target) < 1e-6 else fail)(f"slider {label} -> {v} (target {target})")


def tab(page, name):
    page.get_by_role("tab", name=name).click()
    settle(page)


def toggle(page, label):
    t = page.locator('[data-testid="stCheckbox"], [data-testid="stToggle"]').filter(has_text=label).first
    t.scroll_into_view_if_needed()
    t.locator("label").first.click()
    settle(page)


def go(page, path):
    page.set_viewport_size({"width": W, "height": H})
    page.goto(BASE + "/" + path)
    settle(page)


def download(page, button_text, save_as, within=None, min_bytes=50):
    scope = within if within is not None else page
    btn = scope.get_by_role("button", name=button_text).first
    btn.scroll_into_view_if_needed()
    with page.expect_download(timeout=180000) as dl:
        btn.click()
    path = f"shots/downloads/{save_as}"
    dl.value.save_as(path)
    size = os.path.getsize(path)
    (log if size >= min_bytes else fail)(f"download {save_as}: {size} bytes")
    return path


def export(page, index, save_prefix):
    """Open the n-th chart Export popover on the page and download the interactive chart and its data."""
    pops = [p for p in page.locator('[data-testid="stPopover"]').all() if p.is_visible()]
    pop = pops[index]
    pop.scroll_into_view_if_needed()
    for label, ext, mn in [("Chart (interactive HTML)", "html", 2000), ("Data (CSV)", "csv", 20)]:
        b = page.get_by_role("button", name=label)
        if not (b.count() and b.first.is_visible()):
            pop.locator('[data-testid="stPopoverButton"]').first.click()
            time.sleep(0.8)
        download(page, label, f"{save_prefix}.{ext}", None, mn)
    page.keyboard.press("Escape")
    time.sleep(0.4)


def theme_state(page, label):
    s = page.evaluate(THEME_JS)
    log(f"theme {label}: {s}")
    return s


def step(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception:
        fail(f"step {fn.__name__}{a[1:] if len(a) > 1 else ''}: " + traceback.format_exc()[-900:])


def run_light(br):
    ctx = br.new_context(viewport={"width": W, "height": H}, device_scale_factor=1.5, color_scheme="light", accept_downloads=True)
    page = ctx.new_page()
    console_errors = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: log("HTTP", r.status, r.url[:160]) if r.status >= 400 else None)

    go(page, ""); step(shot, page, "01_home")
    s = theme_state(page, "light start")
    if s["native"] != "light" or s["attr"] != "light":
        fail("light start: theme mismatch")

    # ---- Sensor Lab
    go(page, "sensor_lab"); step(shot, page, "02_sensor_calibration")
    step(export, page, 0, "calibration")
    step(download, page, "Table (CSV)", "calibration_statistics.csv")
    step(toggle, page, "Show individual readings"); step(slide_to, page, "Error bars", 3.0)
    step(shot, page, "03_calibration_errorbars")
    step(toggle, page, "Show individual readings")
    step(tab, page, "Parameter study"); step(shot, page, "04_sweep_mass")
    step(export, page, 0, "sweep_mass")
    step(select, page, "Parameter", "Damping"); step(select, page, "Second quantity", "Resonance")
    step(shot, page, "05_sweep_damping")
    step(select, page, "Parameter", "Measurement"); step(select, page, "Quantity", "Detection")
    step(select, page, "Second quantity", "Noise, 1 SD [mV]"); step(shot, page, "06_sweep_bw")
    step(tab, page, "Transducer physics"); step(shot, page, "07_physics")
    step(tab, page, "Design requirements"); step(shot, page, "08_requirements")
    step(download, page, "Table (CSV)", "requirements.csv")
    # baseline + heavier proof mass
    step(lambda pg: (pg.get_by_role("button", name="Pin", exact=True).click(), settle(pg)), page)
    step(slide_to, page, "Proof mass", 1.82); step(shot, page, "09_requirements_heavy_mass_vs_baseline")
    step(tab, page, "Parameter study"); step(select, page, "Parameter", "Proof mass")
    step(select, page, "Quantity", "Sensitivity"); step(select, page, "Second quantity", "Bandwidth")
    step(shot, page, "09b_sweep_vs_baseline")
    step(tab, page, "Transducer physics"); step(shot, page, "09c_physics_vs_baseline")
    step(slide_to, page, "Proof mass", 1.0)
    step(lambda pg: (pg.get_by_role("button", name="Clear", exact=True).click(), settle(pg)), page)
    step(tab, page, "Parameter study"); step(shot, page, "09d_sweep_mass_tradeoff")
    step(select, page, "Start from", "ADXL345"); step(tab, page, "Calibration & statistics"); step(shot, page, "10_sensor_adxl_matched")
    step(select, page, "Start from", "Design point")

    # ---- Acquisition Lab
    go(page, "acquisition_lab"); step(shot, page, "11_acq_default")
    step(export, page, 0, "spectrum")
    step(select, page, "Mount type", "Double"); step(tab, page, "Mount transfer"); step(shot, page, "12_acq_tape_transfer")
    step(select, page, "Mount type", "Loose"); step(slide_to, page, "Unbalance", 2.5)
    step(tab, page, "Spectrum"); step(shot, page, "13_acq_loose_unbalance")
    step(tab, page, "Time signal & gravity"); step(shot, page, "14_acq_loose_time")
    step(export, page, 0, "adxl345_samples")
    step(tab, page, "Results table"); step(shot, page, "15_acq_results_table")
    step(select, page, "Mount type", "Screwed"); step(slide_to, page, "Unbalance", 0.5)
    step(slide_to, page, "Output data rate", 400); step(tab, page, "Spectrum"); step(shot, page, "16_acq_odr400")
    step(slide_to, page, "Output data rate", 3200)

    # ---- Sensor-Health Lab
    go(page, "health_lab"); step(shot, page, "17_health_w256_sev1")
    step(tab, page, "Feature importance"); step(shot, page, "18_health_features")
    step(tab, page, "Isolation Forest"); step(shot, page, "19_health_isolation_forest")
    step(tab, page, "Gated decision on a demo stream"); step(shot, page, "20_health_demo")
    step(tab, page, "Window-length study")
    def run_study(pg):
        pg.get_by_role("button", name="Run window-length study").click()
        settle(pg, timeout=600)
        if not pg.get_by_text("Accuracy, 11 classes (%)").count():
            fail("window study did not run")
    step(run_study, page); step(shot, page, "20b_health_window_study")
    step(tab, page, "Analyse a recording")
    step(download, page, "Sample recording (CSV)", "sample_adxl345_recording.csv", min_bytes=100000)
    def upload(pg):
        pg.locator('[data-testid="stFileUploader"] input[type="file"]').set_input_files("shots/downloads/sample_adxl345_recording.csv")
        settle(pg)
    step(upload, page); step(shot, page, "21_health_upload")
    step(tab, page, "Fault classes"); step(shot, page, "22_health_classes")
    step(slide_to, page, "Fault severity", 0.3); step(tab, page, "Confusion matrix"); step(shot, page, "23_health_w256_sev03")
    step(slide_to, page, "Window length", 64); step(shot, page, "24_health_w64_sev03")

    # ---- Self-test & drift
    go(page, "self_test"); step(shot, page, "25_selftest_default")
    step(slide_to, page, "Gain loss", 30); step(shot, page, "26_selftest_gainloss30")
    step(slide_to, page, "Gain loss", 0)
    step(tab, page, "Temperature drift & tilt (A4)"); step(shot, page, "27_drift_tilt")
    step(tab, page, "Drift-correction methods"); step(shot, page, "28_drift_correction")

    # ---- Prototype & Testing (Milestone 4)
    go(page, "testing"); settle(page, timeout=900); step(shot, page, "m4_01_demonstration")
    step(export, page, 0, "m4_demonstration")
    for i, (t, name) in enumerate([("Test procedure", "m4_02_procedure"), ("Results", "m4_03_results"), ("Plots", "m4_04_plots"),
                                   ("Bench measurement", "m4_05_bench"), ("Data sheet", "m4_06_datasheet"),
                                   ("Discussion & limits", "m4_07_discussion"), ("Downloads", "m4_08_downloads")]):
        step(tab, page, t); step(shot, page, name)
    step(download, page, "M4 test report (HTML)", "vibration_node_M4_test_report.html", min_bytes=20000)
    step(download, page, "Test results (CSV)", "vibration_node_M4_test_results.csv", min_bytes=500)
    step(download, page, "All test data (ZIP)", "vibration_node_M4_test_data.zip", min_bytes=5000)

    # ---- Report
    go(page, "report"); step(shot, page, "29_report_page")
    step(lambda pg: log("chip font probe:", pg.evaluate(CHIP_PROBE)), page)
    step(download, page, "Design report (HTML)", "vibration_node_design_report.html", min_bytes=20000)
    step(download, page, "All data (ZIP of CSV files)", "vibration_node_data.zip", min_bytes=5000)
    go(page, "theory"); step(shot, page, "30_theory")

    # ---- switch to dark with the sidebar toggle, move between pages, reload, then back to light
    go(page, "sensor_lab")
    step(toggle, page, "Dark mode"); time.sleep(2.5)
    s = theme_state(page, "after toggle -> dark")
    if s["native"] != "dark" or s["attr"] != "dark":
        fail("toggle to dark did not switch the theme")
    step(shot, page, "d01_sensor_after_toggle")
    page.get_by_role("link", name="Acquisition Lab").first.click(); settle(page); time.sleep(1.5)
    s = theme_state(page, "dark after sidebar navigation")
    if s["native"] != "dark" or s["attr"] != "dark":
        fail("dark lost after sidebar navigation")
    step(shot, page, "d02_acq_dark")
    go(page, "health_lab"); time.sleep(5); settle(page)
    s = theme_state(page, "dark after full reload")
    on = page.locator('[data-testid="stCheckbox"]').filter(has_text="Dark mode").locator("input").first.is_checked()
    log("toggle state after reload:", on)
    if s["native"] != "dark" or s["attr"] != "dark" or not on:
        fail("dark choice not kept after reload")
    step(toggle, page, "Dark mode"); time.sleep(2.5)
    on = page.locator('[data-testid="stCheckbox"]').filter(has_text="Dark mode").locator("input").first.is_checked()
    s = theme_state(page, f"after toggle -> light (switch on: {on})")
    if s["native"] != "light" or s["attr"] != "light":
        fail("toggle back to light did not switch the theme")
    step(shot, page, "d03_health_back_to_light")
    log("console errors (light context):", len(console_errors), console_errors[:5])
    ctx.close()


def run_dark(br):
    ctx = br.new_context(viewport={"width": W, "height": H}, device_scale_factor=1.5, color_scheme="dark", accept_downloads=True)
    page = ctx.new_page()
    go(page, ""); time.sleep(1.5)
    s = theme_state(page, "dark device start")
    if s["native"] != "dark" or s["attr"] != "dark":
        fail("dark device: app did not start dark")
    step(shot, page, "d10_home")
    for path, name in [("sensor_lab", "d11_sensor"), ("acquisition_lab", "d12_acq"), ("health_lab", "d13_health"),
                       ("self_test", "d15_selftest"), ("testing", "d19_testing"), ("report", "d16_report"), ("theory", "d17_theory")]:
        go(page, path); step(shot, page, name)
    go(page, "sensor_lab"); step(tab, page, "Parameter study"); step(shot, page, "d18_sweeps")
    go(page, "health_lab"); step(tab, page, "Gated decision on a demo stream"); step(shot, page, "d14_health_demo")
    go(page, "testing"); step(tab, page, "Plots"); step(shot, page, "d20_testing_plots")
    step(tab, page, "Data sheet"); step(shot, page, "d21_testing_datasheet")
    ctx.close()


with sync_playwright() as p:
    br = p.chromium.launch()
    run_light(br)
    run_dark(br)
    # render the downloaded HTML report for a visual check
    for fn, out in (("vibration_node_design_report.html", "31_downloaded_report"),
                    ("vibration_node_M4_test_report.html", "m4_09_downloaded_test_report")):
        rp = os.path.abspath("shots/downloads/" + fn)
        if os.path.exists(rp):
            pg = br.new_page(viewport={"width": 1200, "height": 1000}, device_scale_factor=1.25)
            pg.goto("file://" + rp)
            time.sleep(6)
            pg.screenshot(path=f"shots/{out}.png", full_page=True)
            log(f"{fn} rendered, plotly divs:", pg.locator(".plotly-graph-div").count())
            pg.close()
    br.close()

log(f"SUMMARY: {len(FAILS)} failures")
open("shots/capture_log.txt", "w").write("\n".join(LOG))
open("shots/failures.txt", "w").write("\n".join(FAILS))
json.dump(BOXES, open("shots/boxes.json", "w"), indent=1)

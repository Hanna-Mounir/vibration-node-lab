"""Open every page of the running app, change settings, check for exceptions and save full-page screenshots.

Run with the app on localhost:8501 (see .github/workflows/screenshots.yml). For every screenshot the
bounding boxes of the charts, metric cards and tables are written to shots/boxes.json so figures can be cropped.
"""
import time, json, traceback
from playwright.sync_api import sync_playwright

BASE = "http://localhost:8501"
W, H = 1440, 1000
LOG, BOXES = [], {}


def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def settle(page, timeout=150):
    time.sleep(1.5)
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = page.locator('[data-testid="stStatusWidget"]')
        running = st.count() > 0 and st.first.is_visible()
        spinner = page.locator('[data-testid="stSpinner"]').count() > 0
        if not running and not spinner:
            break
        time.sleep(0.7)
    time.sleep(1.5)


def check(page, name):
    n = page.locator('[data-testid="stException"]').count()
    if n:
        log(f"EXCEPTION on {name}:", page.locator('[data-testid="stException"]').first.inner_text()[:1500])
    else:
        log(f"ok {name}")


CONTENT_H = """() => {
  let h = 0;
  for (const el of document.querySelectorAll('*')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight)
      h = Math.max(h, el.scrollHeight);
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
  add('[data-testid="stSidebar"]', 'sidebar');
  add('.vn-banner', 'banner');
  add('[data-testid="stTabs"] [role="tablist"]', 'tabs');
  return out;
}"""


def shot(page, name):
    check(page, name)
    h = int(page.evaluate(CONTENT_H)) + 60
    page.set_viewport_size({"width": W, "height": max(H, min(h, 9000))})
    settle(page, timeout=30)
    BOXES[name] = page.evaluate(BOXES_JS)
    page.screenshot(path=f"shots/{name}.png")
    page.set_viewport_size({"width": W, "height": H})
    time.sleep(0.8)


def select(page, label, option):
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first
    box.click(); time.sleep(0.4)
    page.keyboard.type(option); time.sleep(0.3); page.keyboard.press("Enter")
    settle(page)


def slide(page, label, key, n):
    s = page.locator('[data-testid="stSlider"]').filter(has_text=label).get_by_role("slider").first
    s.scroll_into_view_if_needed(); s.focus()
    for _ in range(n):
        page.keyboard.press(key); time.sleep(0.05)
    settle(page)


def tab(page, name):
    page.get_by_role("tab", name=name).click(); settle(page)


def go(page, path):
    page.set_viewport_size({"width": W, "height": H})
    page.goto(BASE + "/" + path); settle(page)


def step(fn, *a):
    try:
        fn(*a)
    except Exception:
        log("STEP FAILED", fn.__name__, a, traceback.format_exc()[-1200:])


with sync_playwright() as p:
    br = p.chromium.launch()
    page = br.new_page(viewport={"width": W, "height": H}, device_scale_factor=1.5)

    go(page, ""); step(shot, page, "01_home")

    # ---- Sensor Lab
    go(page, "sensor_lab"); step(shot, page, "02_sensor_calibration")
    step(tab, page, "Parameter study"); step(shot, page, "03_sweep_mass_S_BW")
    step(select, page, "Parameter", "Damping"); step(select, page, "Second quantity", "Resonance")
    step(shot, page, "04_sweep_damping_peak")
    step(select, page, "Parameter", "Measurement"); step(select, page, "Quantity", "Detection")
    step(select, page, "Second quantity", "Noise, 1 SD [mV]"); step(shot, page, "05_sweep_bw_lod")
    step(tab, page, "Transducer physics"); step(shot, page, "06_sensor_physics")
    step(tab, page, "Design requirements"); step(shot, page, "07_sensor_requirements")
    step(slide, page, "Proof mass", "ArrowRight", 6); step(shot, page, "08_requirements_heavy_mass")
    step(select, page, "Start from", "ADXL345"); step(tab, page, "Calibration & statistics")
    step(shot, page, "09_sensor_adxl_matched")
    step(select, page, "Start from", "Reference"); step(shot, page, "10_sensor_reference_defaults")

    # ---- Acquisition Lab
    go(page, "acquisition_lab"); step(shot, page, "11_acq_default")
    step(select, page, "Mount type", "Double"); step(tab, page, "Mount transfer"); step(shot, page, "12_acq_tape_transfer")
    step(select, page, "Mount type", "Loose"); step(slide, page, "Unbalance", "ArrowRight", 20)
    step(tab, page, "Spectrum"); step(shot, page, "13_acq_loose_unbalance")
    step(tab, page, "Time signal & gravity"); step(shot, page, "14_acq_loose_time")
    go(page, "acquisition_lab"); step(slide, page, "Output data rate", "ArrowLeft", 3)
    step(shot, page, "15_acq_odr400")

    # ---- Sensor-Health Lab
    go(page, "health_lab"); step(shot, page, "16_health_w256_sev1")
    step(tab, page, "Gated decision on a demo stream"); step(shot, page, "17_health_demo")
    step(tab, page, "Feature importance"); step(shot, page, "18_health_features")
    step(slide, page, "Fault severity", "ArrowLeft", 7)
    step(tab, page, "Confusion matrix"); step(shot, page, "19_health_w256_sev03")
    step(slide, page, "Window length", "ArrowLeft", 2); step(shot, page, "20_health_w64_sev03")
    step(tab, page, "Fault classes"); step(shot, page, "21_health_classes")

    # ---- Self-test & drift, theory
    go(page, "self_test"); step(shot, page, "22_selftest_default")
    step(slide, page, "Gain loss", "ArrowRight", 30); step(shot, page, "23_selftest_gainloss30")
    go(page, "theory"); step(shot, page, "24_theory")
    log("light theme attribute:", page.evaluate("document.body.getAttribute('data-vn-theme')"))

    # ---- dark theme (the app follows the device setting)
    ctx = br.new_context(viewport={"width": W, "height": H}, device_scale_factor=1.5, color_scheme="dark")
    page = ctx.new_page()
    go(page, ""); step(shot, page, "d01_home")
    log("dark theme attribute:", page.evaluate("document.body.getAttribute('data-vn-theme')"))
    go(page, "sensor_lab"); step(shot, page, "d02_sensor_calibration")
    step(tab, page, "Parameter study"); step(shot, page, "d03_sweeps")
    step(tab, page, "Transducer physics"); step(shot, page, "d04_physics")
    step(tab, page, "Design requirements"); step(shot, page, "d05_requirements")
    go(page, "acquisition_lab"); step(shot, page, "d06_acq")
    step(tab, page, "Mount transfer"); step(shot, page, "d07_acq_mount")
    go(page, "health_lab"); step(shot, page, "d08_health")
    step(tab, page, "Gated decision on a demo stream"); step(shot, page, "d09_health_demo")
    go(page, "self_test"); step(shot, page, "d10_selftest")
    go(page, "theory"); step(shot, page, "d11_theory")
    br.close()

open("shots/capture_log.txt", "w").write("\n".join(LOG))
json.dump(BOXES, open("shots/boxes.json", "w"), indent=1)

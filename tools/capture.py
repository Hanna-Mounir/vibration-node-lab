"""Open every page of the running app, change settings, check for exceptions and save screenshots."""
import time, json, traceback
from playwright.sync_api import sync_playwright

BASE = "http://localhost:8501"
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def settle(page, timeout=150):
    time.sleep(1.5)
    t0 = time.time()
    while time.time() - t0 < timeout:
        running = page.locator('[data-testid="stStatusWidget"]').count() > 0 and page.locator('[data-testid="stStatusWidget"]').first.is_visible()
        spinner = page.locator('[data-testid="stSpinner"]').count() > 0
        if not running and not spinner:
            break
        time.sleep(0.7)
    time.sleep(1.2)


def check(page, name):
    n = page.locator('[data-testid="stException"]').count()
    w = page.locator('[data-testid="stAlertContentWarning"], [data-testid="stAlert"]').count()
    if n:
        log(f"EXCEPTION on {name}:", page.locator('[data-testid="stException"]').first.inner_text()[:1500])
    else:
        log(f"ok {name} (alerts: {w})")


def shot(page, name):
    check(page, name)
    page.screenshot(path=f"shots/{name}.png", full_page=True)


def select(page, label, option):
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first
    box.click(); time.sleep(0.4)
    page.keyboard.type(option); time.sleep(0.3); page.keyboard.press("Enter")
    settle(page)


def slide(page, label, key, n):
    s = page.locator('[data-testid="stSlider"]').filter(has_text=label).get_by_role("slider").first
    s.focus()
    for _ in range(n):
        page.keyboard.press(key); time.sleep(0.05)
    settle(page)


def tab(page, name):
    page.get_by_role("tab", name=name).click(); settle(page)


def go(page, path):
    page.goto(BASE + "/" + path); settle(page)


def step(fn, *a):
    try:
        fn(*a)
    except Exception:
        log("STEP FAILED", fn.__name__, a, traceback.format_exc()[-1200:])


with sync_playwright() as p:
    br = p.chromium.launch()
    page = br.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
    go(page, ""); step(shot, page, "01_home")
    go(page, "sensor_lab"); step(shot, page, "02_sensor_calibration")
    step(tab, page, "Parameter study"); step(shot, page, "03_sensor_sweeps_default")
    step(select, page, "Parameter", "Damping"); step(select, page, "Quantity", "Bandwidth")
    step(shot, page, "04_sensor_sweeps_damping")
    step(tab, page, "Transducer physics"); step(shot, page, "05_sensor_physics")
    step(tab, page, "Design requirements"); step(shot, page, "06_sensor_requirements")
    step(select, page, "Start from", "ADXL345"); step(tab, page, "Calibration & statistics"); step(shot, page, "07_sensor_adxl_matched")
    step(select, page, "Start from", "Reference"); step(shot, page, "08_sensor_reference_defaults")
    go(page, "acquisition_lab"); step(shot, page, "09_acq_default")
    step(select, page, "Mount type", "Loose"); step(slide, page, "Unbalance", "ArrowRight", 20)
    step(shot, page, "10_acq_loose_unbalance")
    step(tab, page, "Mount transfer"); step(shot, page, "11_acq_mount_transfer")
    step(tab, page, "Time signal & gravity"); step(shot, page, "12_acq_time")
    go(page, "health_lab"); step(shot, page, "13_health_default")
    step(tab, page, "Gated decision on a demo stream"); step(shot, page, "14_health_demo")
    step(tab, page, "Feature importance"); step(shot, page, "15_health_features")
    step(slide, page, "Fault severity", "ArrowLeft", 7); step(slide, page, "Window length", "ArrowLeft", 2)
    step(tab, page, "Confusion matrix"); step(shot, page, "16_health_w64_sev03")
    go(page, "self_test"); step(shot, page, "17_selftest_default")
    step(slide, page, "Gain loss", "ArrowRight", 30); step(shot, page, "18_selftest_gainloss30")
    go(page, "theory"); step(shot, page, "19_theory")
    br.close()
open("shots/capture_log.txt", "w").write("\n".join(LOG))

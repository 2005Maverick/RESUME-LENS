"""Capture high-resolution screenshots of the running app (streamlit run app.py).

    python report/capture_app.py [http://localhost:8501]
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parent / "figures"


def wait_ready(page) -> None:
    page.wait_for_selector("text=ResumeLens", timeout=180_000)
    page.wait_for_selector(".card", timeout=180_000)
    page.wait_for_timeout(2500)


def open_tab(page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(2500)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    page.goto(URL)
    wait_ready(page)
    page.screenshot(path=str(OUT / "app_shortlist.png"))
    print("wrote app_shortlist.png")

    open_tab(page, "Candidate deep-dive")
    page.mouse.wheel(0, 330)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "app_deepdive.png"))
    print("wrote app_deepdive.png")

    open_tab(page, "Evaluation")
    page.mouse.wheel(0, -2000)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "app_evaluation.png"))
    print("wrote app_evaluation.png")

    open_tab(page, "How it works")
    page.wait_for_timeout(3000)
    page.screenshot(path=str(OUT / "app_howitworks.png"))
    print("wrote app_howitworks.png")
    browser.close()

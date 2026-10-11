"""Start the web app on the offline backend, run the demo through the browser and save screenshots to
docs/screenshots/. Needs Playwright's Chromium (``python -m playwright install chromium``)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
REQUEST = "RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    port = free_port()
    env = {**os.environ, "CC_LLM_BACKEND": "test", "CC_MODEL": "test:flawed", "PYTHONPATH": str(ROOT / "backend")}
    env.setdefault("CC_RUNS_DIR", str(ROOT / "runs"))
    proc = subprocess.Popen([sys.executable, "-m", "circuit_council.cli", "serve", "--port", str(port), "--no-open"], env=env, cwd=ROOT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(base + "/api/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            raise SystemExit("the server did not start")
        OUT.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(base + "/")
            page.wait_for_selector("textarea")
            page.fill("textarea", REQUEST)
            page.screenshot(path=str(OUT / "ui_home.png"), full_page=True)
            page.click("text=Start the council")
            page.wait_for_url("**/run/**", timeout=15000)
            time.sleep(2.5)
            page.screenshot(path=str(OUT / "ui_run_designing.png"), full_page=False)
            answered = False
            for _ in range(240):
                run_id = page.url.rsplit("/", 1)[-1]
                st = httpx.get(f"{base}/api/runs/{run_id}", timeout=5).json()
                if st["status"] == "awaiting_human" and st.get("pending"):
                    time.sleep(1.5)
                    kind = st["pending"]["kind"]
                    if kind == "answer_questions" and not answered:
                        page.screenshot(path=str(OUT / "ui_run_questions.png"), full_page=False)
                        page.click("text=Use the defaults")
                        answered = True
                    elif kind == "pick_design":
                        page.screenshot(path=str(OUT / "ui_run_pick.png"), full_page=False)
                        page.click("text=Choose")
                    time.sleep(1.0)
                if st["status"] in ("resolved", "unresolved", "failed", "stopped"):
                    break
                time.sleep(0.5)
            time.sleep(1.5)
            page.screenshot(path=str(OUT / "ui_run_done.png"), full_page=True)
            page.goto(f"{base}/api/runs/{run_id}/report")
            page.wait_for_selector("h1")
            page.screenshot(path=str(OUT / "report_top.png"), full_page=False)
            page.screenshot(path=str(OUT / "report_full.png"), full_page=True)
            browser.close()
        print(f"screenshots in {OUT} for run {run_id} ({st['status']})")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())

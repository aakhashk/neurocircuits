"""Record architecture.html replaying a run timeline into an H.264 mp4.

usage: python record.py <timeline.json> <out.mp4> [--frames DIR]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from playwright.sync_api import sync_playwright

FF = imageio_ffmpeg.get_ffmpeg_exe()
HERE = Path(__file__).resolve().parent
W, H, FPS, LENGTH = 1920, 1080, 30, 31.0


def record(timeline: Path, workdir: Path) -> Path:
    data = json.loads(timeline.read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1,
                                  record_video_dir=str(workdir), record_video_size={"width": W, "height": H})
        page = ctx.new_page()
        page.goto((HERE / "architecture.html").as_uri())
        info = page.evaluate("tl => window.loadTimeline(tl)", data)
        print("segments:", info["segments"])
        page.wait_for_timeout(600)  # blank (white) lead-in, trimmed below
        page.evaluate("window.start()")
        page.wait_for_function("window.done === true", timeout=60_000, polling=100)
        page.wait_for_timeout(900)
        video = page.video
        ctx.close()
        webm = Path(video.path())
        browser.close()
    return webm


def lead_in(webm: Path) -> float:
    """Seconds of blank white before the first drawn frame (the animation starts with the frame)."""
    cmd = [FF, "-v", "error", "-i", str(webm), "-vf", f"fps={FPS},scale=192:108,format=gray",
           "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 108, 192)
    for i, f in enumerate(frames):
        if f.min() < 128:
            return i / FPS
    return 0.0


def encode(webm: Path, out: Path, start: float) -> None:
    cmd = [FF, "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(webm), "-t", f"{LENGTH:.3f}",
           "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", "-an", str(out)]
    subprocess.run(cmd, check=True)


def probe(path: Path) -> tuple[str, str]:
    err = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    dur = re.search(r"Duration: ([\d:.]+)", err)
    res = re.search(r"Video: .*?(\d{3,5}x\d{3,5})", err)
    return (dur.group(1) if dur else "?"), (res.group(1) if res else "?")


def frames(mp4: Path, outdir: Path, every: int = 3, upto: int = 30) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for s in range(0, upto + 1, every):
        t = min(s, LENGTH - 0.05)
        subprocess.run([FF, "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1",
                        str(outdir / f"f_{s:02d}.png")], check=True)


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    timeline, out = Path(args[0]).resolve(), Path(args[1]).resolve()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        webm = record(timeline, Path(tmp))
        start = lead_in(webm)
        print(f"trimmed lead-in: {start:.3f} s")
        encode(webm, out, start)
    dur, res = probe(out)
    print(f"{out}: duration {dur}, resolution {res}")
    if "--frames" in args:
        frames(out, Path(args[args.index("--frames") + 1]).resolve())


if __name__ == "__main__":
    main()

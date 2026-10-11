# Architecture video

Thirty-second black-on-white animation of one real run: the request becomes a brief, the agents design and
simulate in parallel, their proposals, checks, evaluations and decisions travel as signed envelopes over the SLIM
group session, the engine verifies and the report is written. Counters (simulations, model calls, messages, spans,
real run time) tick at the real event times, compressed into 30 s.

- `architecture_live_run.mp4`: replays run 01M4P75NG8FQNR9D16P1WQB7XK (2 kHz tone detector, 3 agents, over the
  live AGNTCY fabric: 24 signed messages, 72 of 72 deliveries verified, 128 simulations, 7 of 7 checks, 5.6 min).
- `architecture_bench_run.mp4`: replays run 01M4KKBWGDCY4NZ6VWZWXR8PE5 (the design that was built on the bench;
  predates the fabric, so its envelopes are synthesised from the proposal, evaluation and decision events).
- Rebuild: `python timeline.py <run_id> timeline.json` from the repo root, then
  `python record.py timeline.json out.mp4` (headless Chromium via Playwright, mp4 via imageio-ffmpeg).

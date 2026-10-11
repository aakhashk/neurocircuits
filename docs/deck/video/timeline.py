"""Build the animation timeline (JSON) for one run from runs/<id>/events.jsonl and fabric.jsonl.

usage: python timeline.py <run_id> <out.json>

Every entry: {"t": seconds since the run started, "kind": ..., plus fields per kind}. Kinds:
  run        request, agents (ids), model, backend
  phase      phase (brief|design|verify|fix|report), round
  step       agent, step (intake|propose|evaluate|fix), state ("start"|"done")
  sim        n (running count of simulations)
  tool       agent, tool
  proposal   agent, label, proposal_id
  checked    proposal_id, passed, total
  evaluation agent, proposal_id, score, hard_fail
  round      phase, round, rule, chosen_agent, chosen_label
  dissent    agent
  verification passed, total, hard_failing
  fixdecided agent, label, adopted
  resolved   summary
  report     path
  fabric     mode, channel, agents, directory_records
  message    sender, type, round, phase, recipients (count) -- from fabric.jsonl 'out' lines
  fabric_closed stats
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

run_id, out = sys.argv[1], Path(sys.argv[2])
run_dir = Path("runs") / run_id
events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]
t0 = dt.datetime.fromisoformat(events[0]["ts"])


def rel(ts: str) -> float:
    return round((dt.datetime.fromisoformat(ts) - t0).total_seconds(), 3)


labels: dict[str, tuple[str, str]] = {}  # proposal id -> (agent, label)
version_label: dict[str, tuple[str, str]] = {}
entries: list[dict] = []
sims = 0
for e in events:
    k, p, t = e["kind"], e["payload"], rel(e["ts"])
    if k == "RunCreated":
        entries.append({"t": t, "kind": "run", "request": p["request"], "agents": p["personas"], "model": p.get("model"), "backend": p.get("backend")})
    elif k == "PhaseStarted":
        entries.append({"t": t, "kind": "phase", "phase": p["phase"], "round": p.get("round", 0)})
    elif k == "StepStarted":
        entries.append({"t": t, "kind": "step", "agent": p["agent"], "step": p["step"], "state": "start"})
    elif k == "LLMCall":
        entries.append({"t": t, "kind": "step", "agent": p.get("agent"), "step": p.get("step") or "", "state": "done", "tokens_in": p.get("input_tokens"), "tool_calls": p.get("tool_call_count")})
    elif k == "SimRun":
        sims += 1
        entries.append({"t": t, "kind": "sim", "n": sims})
    elif k == "ToolCall":
        entries.append({"t": t, "kind": "tool", "agent": p.get("agent"), "tool": p.get("tool") or p.get("name")})
    elif k == "VersionCreated":
        v = p["version"]
        version_label[v["id"]] = (v.get("agent"), v.get("label"))
    elif k == "ProposalSubmitted":
        pr = p.get("proposal", p)
        vid = pr.get("version_id")
        agent, label = version_label.get(vid, (pr.get("agent"), pr.get("summary", "")[:60]))
        labels[pr["id"]] = (agent, label)
        entries.append({"t": t, "kind": "proposal", "agent": agent, "label": label, "proposal_id": pr["id"], "phase": pr.get("phase", "design"), "round": pr.get("round")})
    elif k == "ProposalChecked":
        res = p.get("results") or p.get("checks") or []
        entries.append({"t": t, "kind": "checked", "proposal_id": p.get("proposal_id"), "passed": sum(1 for r in res if r.get("passed")), "total": len(res)})
    elif k == "EvaluationSubmitted":
        ev = p.get("evaluation", p)
        entries.append({"t": t, "kind": "evaluation", "agent": ev.get("agent"), "proposal_id": ev.get("proposal_id"), "score": ev.get("score"), "hard_fail": ev.get("hard_fail")})
    elif k == "RoundResolved":
        r = p["result"]
        agent, label = labels.get(r.get("chosen_id"), (None, None))
        entries.append({"t": t, "kind": "round", "phase": r["phase"], "round": r["round"], "rule": r.get("rule"), "chosen_agent": agent, "chosen_label": label, "n_candidates": len(r.get("proposal_ids", []))})
    elif k == "DissentRecorded":
        d = p.get("dissent", p)
        entries.append({"t": t, "kind": "dissent", "agent": d.get("agent")})
    elif k == "VerificationDone":
        v = p["verification"]
        res = v.get("results", [])
        entries.append({"t": t, "kind": "verification", "passed": sum(1 for r in res if r.get("passed")), "total": len(res), "hard_failing": sum(1 for r in res if r.get("hard") and r.get("passed") is False), "phase": v.get("phase"), "round": v.get("round")})
    elif k == "FixDecided":
        d = p["decision"]
        agent, label = version_label.get(d.get("version_id"), (None, None))
        entries.append({"t": t, "kind": "fixdecided", "agent": agent, "label": label, "rule": d.get("rule")})
    elif k == "Resolved":
        entries.append({"t": t, "kind": "resolved", "summary": p.get("summary")})
    elif k == "ReportBuilt":
        entries.append({"t": t, "kind": "report", "path": p.get("pdf_path") or p.get("path")})
    elif k == "FabricOpened":
        entries.append({"t": t, "kind": "fabric", "mode": p.get("mode"), "channel": p.get("channel"), "agents": p.get("roster"), "directory_records": p.get("directory")})
    elif k == "FabricClosed":
        entries.append({"t": t, "kind": "fabric_closed", "stats": p.get("stats")})

fab = run_dir / "fabric.jsonl"
if fab.exists():
    for line in fab.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("direction") != "out":
            continue
        env = rec["envelope"]
        entries.append({"t": rel(rec["observed_at"]), "kind": "message", "sender": env["sender"], "type": env["type"], "round": env.get("round"), "phase": env.get("phase"), "recipients": len(env.get("recipients") or []) or None})

entries.sort(key=lambda x: x["t"])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"run_id": run_id, "duration_s": entries[-1]["t"] if entries else 0, "entries": entries}, indent=1))
kinds = {}
for x in entries:
    kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
print(run_id, "entries", len(entries), kinds, "duration_s", entries[-1]["t"])

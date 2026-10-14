import time

import pytest
from circuit_council.config import get_settings
from circuit_council.main import create_app
from fastapi.testclient import TestClient

pytestmark = pytest.mark.spice


def _wait(client, run_id, want, timeout=120, with_report=False):
    deadline = time.time() + timeout
    st = None
    while time.time() < deadline:
        st = client.get(f"/api/runs/{run_id}").json()
        if st["status"] in want and (not with_report or st["report_path"] or st["errors"]):
            return st
        time.sleep(0.3)
    return st


def test_api_run_lifecycle():
    app = create_app(get_settings(), with_ui=False)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["ok"] and h["min_agents"] == 2
        r = client.post("/api/runs", json={"request": "RC low-pass filter with 1 kHz cutoff", "agents": 2, "max_rounds": 1, "max_fix_rounds": 0, "auto": True, "report": True})
        assert r.status_code == 200, r.text
        run_id = r.json()["run_id"]
        st = _wait(client, run_id, ("resolved", "unresolved", "failed"), with_report=True)
        assert st and st["status"] == "resolved", st and st["outcome"]
        assert client.get(f"/api/runs/{run_id}/report").status_code == 200, (st["errors"], st["report_path"])
        assert any(x["run_id"] == run_id for x in client.get("/api/runs").json())
        assert client.get("/api/runs/nope").status_code == 404
        assert client.post("/api/runs", json={"request": "a low-pass filter", "agents": 9}).status_code == 422
        assert client.post("/api/runs", json={"request": "x"}).status_code == 422


def test_api_runs_do_not_generate_reports_by_default():
    import asyncio

    app = create_app(get_settings(), with_ui=False)
    with TestClient(app) as client:
        r = client.post("/api/runs", json={"request": "RC low-pass filter with 1 kHz cutoff", "agents": 2, "max_rounds": 1, "max_fix_rounds": 0, "auto": True})
        run_id = r.json()["run_id"]

        async def finish():
            await asyncio.wait_for(app.state.service.active[run_id].task, timeout=120)

        client.portal.call(finish)
        st = client.get(f"/api/runs/{run_id}").json()
        assert st["status"] == "resolved" and st["report_path"] is None and st["tex_path"] is None
        assert client.get(f"/api/runs/{run_id}/report").status_code == 404
        assert client.get(f"/api/runs/{run_id}/debate").status_code == 404
        events = app.state.service.log(run_id).read()
        assert not any(e.kind == "ReportBuilt" for e in events)


def test_api_answers_questions_and_stop():
    app = create_app(get_settings(), with_ui=False)
    with TestClient(app) as client:
        run_id = client.post("/api/runs", json={"request": "RC low-pass filter for an audio signal", "agents": 2, "max_rounds": 1, "max_fix_rounds": 0}).json()["run_id"]
        st = _wait(client, run_id, ("awaiting_human",), timeout=30)
        assert st and st["pending"] and st["pending"]["kind"] == "answer_questions", st and st["status"]
        answers = [{"question_id": q["id"], "text": "2 kHz"} for q in st["pending"]["payload"]["questions"]]
        assert client.post(f"/api/runs/{run_id}/answer", json={"ask_id": st["pending"]["id"], "decision": {"answers": answers}}).json()["ok"]
        st = _wait(client, run_id, ("resolved", "unresolved", "failed"))
        assert st["status"] == "resolved" and any("2 kHz" in a["text"] for a in st["answers"])
        run2 = client.post("/api/runs", json={"request": "RC low-pass filter with 1 kHz cutoff", "max_rounds": 2, "auto": True}).json()["run_id"]
        assert client.post(f"/api/runs/{run2}/stop").json()["ok"]
        st2 = _wait(client, run2, ("stopped", "resolved", "unresolved"))
        assert st2["status"] in ("stopped", "resolved")

"""Exercise actual Textual keyboard handling without launching EDA."""
from circuit_council.config import Settings
from circuit_council.tui import NeuroCircuits, Questions
from textual.widgets import Button, Checkbox, TextArea


async def test_workflow_keys_and_optional_report(tmp_path):
    app = NeuroCircuits(settings=Settings(runs_dir=tmp_path, llm_backend="test"))
    async with app.run_test(size=(120, 45)) as pilot:
        assert app.mode == "circuit"
        assert not app.query_one("#report", Checkbox).value
        assert app.query_one("#no-pdf", Checkbox).disabled
        assert isinstance(app.focused, TextArea)
        await pilot.press("f2")
        assert app.mode == "asic" and app.query_one("#mode-asic", Button).has_class("selected")
        await pilot.press("f1")
        assert app.mode == "circuit"
        app.query_one("#report", Checkbox).value = True
        await pilot.pause()
        assert not app.query_one("#no-pdf", Checkbox).disabled
        await pilot.press("ctrl+g")
        assert not app.running and app.run_id is None


async def test_global_stop_works_while_editing(tmp_path):
    class Service:
        stopped = []

        def stop(self, run_id):
            self.stopped.append(run_id)

    service = Service()
    app = NeuroCircuits(settings=Settings(runs_dir=tmp_path), service=service)
    async with app.run_test(size=(90, 35)) as pilot:
        app.run_id, app.running = "test-run", True
        await pilot.press("ctrl+x")
        assert service.stopped == ["test-run"]
        app.running = False


async def test_asic_selection_warns_when_docker_is_missing(tmp_path, monkeypatch):
    from circuit_council.asic.runner import DockerAsicRunner
    from textual.widgets import Static

    monkeypatch.setattr(DockerAsicRunner, "cli_available", lambda settings: False)
    app = NeuroCircuits(settings=Settings(runs_dir=tmp_path))
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.press("f2")
        assert "Docker is needed for synthesis and simulation" in str(app.query_one("#mode-description", Static).content)
        assert "only Verilog/SystemVerilog" in str(app.query_one("#mode-description", Static).content)


async def test_circuit_run_clarifies_goal_and_finishes(tmp_path):
    app = NeuroCircuits(settings=Settings(runs_dir=tmp_path, llm_backend="test", model="test:canned", agents=2, max_rounds=1, max_fix_rounds=0))
    async with app.run_test(size=(120, 45)) as pilot:
        app.query_one("#request", TextArea).load_text("RC low-pass filter")
        await pilot.press("ctrl+g")
        for _ in range(100):
            if isinstance(app.screen, Questions):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, Questions)
        await pilot.click("#answer")
        for _ in range(200):
            if not app.running:
                break
            await pilot.pause(0.05)
        assert not app.running
        assert app.service.state(app.run_id).status == "resolved"
        assert not app.service.state(app.run_id).report_path
        assert app.query_one("#stop", Button).disabled
        assert not app.query_one("#start", Button).disabled

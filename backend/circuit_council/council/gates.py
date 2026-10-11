"""Where the person comes in: answering the brief's questions and breaking a tie between designs."""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from circuit_council.domain.brief import Answer
from circuit_council.domain.ids import new_id

#: the decision a stopped run gets for any question: defaults, no person involved
STOPPED_DECISION: dict[str, Any] = {"auto": True, "stopped": True}


class HumanGate(Protocol):
    async def ask(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]: ...


class QuestionAnswers(BaseModel):
    """The decision for ``answer_questions``: one answer per question (missing ones keep their defaults)."""

    answers: list[Answer] = Field(default_factory=list)
    auto: bool = False


class DesignPick(BaseModel):
    """The decision for ``pick_design``: one of the offered proposal ids."""

    chosen_id: str
    auto: bool = False


DECISION_MODELS: dict[str, type[BaseModel]] = {"answer_questions": QuestionAnswers, "pick_design": DesignPick}


def check_decision(kind: str, payload: dict[str, Any], decision: Any) -> tuple[dict[str, Any] | None, str | None]:
    """``(normalized decision, None)`` when ``decision`` fits the question, else ``(None, why not)``. The stopped
    decision (:data:`STOPPED_DECISION`) fits every question: the run falls back to its defaults."""
    if isinstance(decision, dict) and decision.get("stopped") is True:
        return dict(STOPPED_DECISION), None
    model = DECISION_MODELS.get(kind)
    if model is None:
        return (dict(decision), None) if isinstance(decision, dict) else (None, "the decision must be an object")
    try:
        parsed = model.model_validate(decision)
    except ValidationError as exc:
        return None, "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:4])
    if isinstance(parsed, QuestionAnswers):
        known = [q.get("id") for q in payload.get("questions", [])]
        unknown = [a.question_id for a in parsed.answers if a.question_id not in known]
        if unknown:
            return None, f"unknown question ids {unknown}; the questions are {known}"
    if isinstance(parsed, DesignPick):
        options = [o.get("proposal_id") for o in payload.get("options", [])]
        if parsed.chosen_id not in options:
            return None, f"chosen_id must be one of {options}"
    return parsed.model_dump(mode="json"), None


class AutoGate:
    """Unattended runs: questions get their defaults, ties go to the first option."""

    async def ask(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if kind == "answer_questions":
            return {"answers": [{"question_id": q["id"], "text": q["default"]} for q in payload.get("questions", [])], "auto": True}
        if kind == "pick_design":
            options = payload.get("options", [])
            return {"chosen_id": options[0]["proposal_id"] if options else None, "auto": True}
        return {"auto": True}


class WaitingGate:
    """Interactive runs: emits ``HumanAsked`` and waits until :meth:`resolve` is called (by the UI, the API or
    the CLI). ``resolve`` may be called from any thread; a decision that does not fit the question is refused.
    With a ``control`` (anything with ``stop_requested``), a stopped run is never asked anything."""

    def __init__(self, sink: Any, timeout_s: float | None = None, control: Any = None) -> None:
        self.sink = sink
        self.timeout_s = timeout_s
        self.control = control
        self.pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.current: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def _stop_requested(self) -> bool:
        return bool(getattr(self.control, "stop_requested", False))

    async def ask(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._stop_requested():
            return dict(STOPPED_DECISION)
        ask_id = new_id()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        current = {"id": ask_id, "kind": kind, "payload": payload}
        with self._lock:
            self.pending[ask_id] = fut
            self.current = current
        self.sink.emit("HumanAsked", {"ask": current})
        try:
            if self.timeout_s:
                decision = await asyncio.wait_for(fut, timeout=self.timeout_s)
            else:
                decision = await fut
        except TimeoutError:
            decision = await AutoGate().ask(kind, payload)
            decision["timed_out"] = True
        finally:
            with self._lock:
                self.pending.pop(ask_id, None)
                if self.current is current:
                    self.current = None
        self.sink.emit("HumanAnswered", {"ask_id": ask_id, "kind": kind, "decision": decision})
        return decision

    def problem(self, ask_id: str, decision: Any) -> str | None:
        """Why ``decision`` would be refused for the pending question ``ask_id`` (None: fine, or no such question)."""
        with self._lock:
            current = self.current if self.current and self.current["id"] == ask_id else None
        if current is None:
            return None
        return check_decision(current["kind"], current["payload"], decision)[1]

    def resolve(self, ask_id: str, decision: Any) -> bool:
        """Answer the pending question ``ask_id``. False when there is no such question, it was already answered,
        or the decision does not fit it. Claims the question atomically, so two callers never both win."""
        with self._lock:
            current = self.current if self.current and self.current["id"] == ask_id else None
            if current is None or ask_id not in self.pending:
                return False
            normalized, why = check_decision(current["kind"], current["payload"], decision)
            if normalized is None:
                return False
            fut = self.pending.pop(ask_id)
        return self._deliver(fut, normalized)

    def stop_pending(self) -> bool:
        """Answer the pending question (if any) with :data:`STOPPED_DECISION`: the run is stopping."""
        with self._lock:
            if self.current is None or self.current["id"] not in self.pending:
                return False
            fut = self.pending.pop(self.current["id"])
        return self._deliver(fut, dict(STOPPED_DECISION))

    @staticmethod
    def _deliver(fut: asyncio.Future[dict[str, Any]], decision: dict[str, Any]) -> bool:
        def _set() -> None:
            if not fut.done():  # the wait may have timed out meanwhile
                fut.set_result(decision)

        loop = fut.get_loop()
        if loop.is_closed():
            return False
        loop.call_soon_threadsafe(_set)
        return True

"""AGNTCY SLIM transport (slim-bindings 2.2.0 against ghcr.io/agntcy/slim:3.0.1).

Topology of one council run:

* A technical moderator App (``circuit_council/system/moderator``) creates a GROUP session on the channel
  ``circuit_council/council/<run_id>`` and invites every agent App. SLIM needs the session creator to manage
  membership; the moderator publishes control messages, the brief's check results and the council rules' outcome,
  and never evaluates a design.
* Each agent owns its App (``circuit_council/agents/<id>``) with its own SLIM identity, subscribes, accepts the
  invitation with ``listen_for_session_async`` and publishes on the group; every publish reaches all other members.
* ``SessionConfig(max_retries=5, interval=1s)`` turns on ack and retransmit. Every blocking SLIM call runs under
  ``asyncio.wait_for``: completion handles can block for good when the peers are gone.

Verified quirks (from hackroute, re-checked against SLIM 3.0.1): the shared secret must be at least 32 characters;
``create_app_with_secret`` is synchronous; ``subscribe_async`` is mandatory; receive timeouts raise ``SlimError``
with "timeout" in the text; ``listen_for_session`` timeouts raise ``ReceiveError``; deleting a group session that
has no participants takes about 6 s; ``unsubscribe_async`` after the delete raises "id not found: NULL_COMPONENT"
(suppressed). ``slim_bindings`` is imported inside functions only.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
from typing import Any

from circuit_council.config import Settings, get_settings
from circuit_council.fabric.envelope import (
    AGENT_NS,
    COUNCIL_NS,
    MODERATOR,
    ORG,
    PAYLOAD_TYPE,
    SYSTEM_NS,
    Envelope,
)
from circuit_council.fabric.transport import TransportError, TransportMode

log = logging.getLogger(__name__)

PUBLISH_TIMEOUT_S = 10.0
INVITE_TIMEOUT_S = 20.0
CONNECT_TIMEOUT_S = 10.0
DELETE_TIMEOUT_S = 15.0
RECV_POLL_S = 0.5
MIN_SECRET_LEN = 32


class SlimError(RuntimeError):
    """SLIM could not be reached or refused an operation."""


def _name(org: str, ns: str, agent: str) -> Any:
    import slim_bindings as s

    return s.Name(org, ns, agent)


def _session_config() -> Any:
    import slim_bindings as s

    return s.SessionConfig(
        session_type=s.SessionType.GROUP,
        max_retries=5,
        interval=dt.timedelta(seconds=1),
        metadata={"app": "circuit_council"},
        mls_settings=None,
    )


class SlimNode:
    """The process-wide SLIM service and its connection to one node, shared by every App in this process. SLIM
    rejects a second connection to the same node ("client already connected"), so later runs reuse it."""

    def __init__(self, endpoint: str, secret: str) -> None:
        self.endpoint = endpoint
        self.secret = secret
        self.conn_id: int | None = None
        self.service: Any = None

    async def connect(self) -> None:
        import slim_bindings as s

        if self.service is None:
            try:
                tc = s.new_tracing_config()
                tc.log_level = "error"
                s.initialize_with_configs(runtime_config=s.new_runtime_config(), tracing_config=tc, service_config=[s.new_service_config()])
            except Exception:  # noqa: BLE001 - already initialised in this process
                with contextlib.suppress(Exception):
                    s.initialize_with_defaults()
            self.service = s.get_global_service()
        if self.conn_id is not None:
            return
        existing = None
        with contextlib.suppress(Exception):
            existing = self.service.get_connection_id(self.endpoint)
        if existing is not None:
            self.conn_id = existing
            return
        cfg = s.new_insecure_client_config(self.endpoint)
        try:
            self.conn_id = await asyncio.wait_for(self.service.connect_async(cfg), CONNECT_TIMEOUT_S)
        except TimeoutError as exc:
            raise SlimError(f"no answer from SLIM at {self.endpoint} within {CONNECT_TIMEOUT_S:.0f} s") from exc
        except Exception as exc:
            if "already connected" in str(exc):
                self.conn_id = self.service.get_connection_id(self.endpoint) or 0
            else:
                raise SlimError(f"cannot connect to SLIM at {self.endpoint}: {exc}") from exc
        log.info("connected to SLIM node %s (conn %s)", self.endpoint, self.conn_id)

    def create_app(self, ns: str, agent: str) -> tuple[Any, Any]:
        if len(self.secret) < MIN_SECRET_LEN:
            raise TransportError(f"CC_SLIM_SHARED_SECRET must be at least {MIN_SECRET_LEN} characters")
        name = _name(ORG, ns, agent)
        return self.service.create_app_with_secret(name, self.secret), name


_NODES: dict[str, SlimNode] = {}


def node_for(settings: Settings) -> SlimNode:
    secret = settings.slim_shared_secret.get_secret_value()
    node = _NODES.get(settings.slim_endpoint)
    if node is None or node.secret != secret:
        node = _NODES[settings.slim_endpoint] = SlimNode(settings.slim_endpoint, secret)
    return node


class SlimTransport:
    """One participant's view of the council group session."""

    mode: TransportMode = "slim"

    def __init__(self, node: SlimNode, agent_id: str, *, ns: str = AGENT_NS, listen_timeout_s: float = 30.0) -> None:
        self.node = node
        self.agent_id = agent_id
        self.ns = ns
        self.listen_timeout_s = listen_timeout_s
        self.app: Any = None
        self.name: Any = None
        self.session: Any = None
        self._queue: asyncio.Queue[Envelope] = asyncio.Queue()
        self._reader: asyncio.Task[None] | None = None
        self.stats = {"sent": 0, "received": 0, "dropped": 0, "retries": 0}

    @property
    def slim_name(self) -> str:
        return f"{ORG}/{self.ns}/{self.agent_id}"

    async def start(self) -> None:
        await self.node.connect()
        self.app, self.name = self.node.create_app(self.ns, self.agent_id)
        await asyncio.wait_for(self.app.subscribe_async(self.name, self.node.conn_id), 10.0)

    async def await_invitation(self) -> None:
        """Wait until the moderator invites this App into the council group."""
        self.session = await asyncio.wait_for(
            self.app.listen_for_session_async(dt.timedelta(seconds=self.listen_timeout_s)), self.listen_timeout_s + 5
        )
        self._reader = asyncio.create_task(self._read_loop(), name=f"slim-reader-{self.agent_id}")

    def attach_session(self, session: Any) -> None:
        self.session = session
        self._reader = asyncio.create_task(self._read_loop(), name=f"slim-reader-{self.agent_id}")

    async def _read_loop(self) -> None:
        import slim_bindings as s

        while True:
            try:
                msg = await self.session.get_message_async(dt.timedelta(seconds=RECV_POLL_S))
            except asyncio.CancelledError:
                raise
            except s.SlimError as exc:
                text = str(getattr(exc, "message", exc))
                if "timeout" in text:
                    continue
                if "closed" in text:
                    log.info("%s: session closed", self.slim_name)
                    return
                if "disconnected" not in text:
                    log.warning("%s: receive error %s", self.slim_name, text)
                await asyncio.sleep(0.2)
                continue
            try:
                env = Envelope.from_bytes(bytes(msg.payload))
            except Exception as exc:  # noqa: BLE001
                self.stats["dropped"] += 1
                log.warning("%s: dropped an undecodable message: %s", self.slim_name, exc)
                continue
            # transport-level attribution: the SLIM source must be the envelope's sender
            src = str(msg.context.source_name)
            if src != env.sender_name:
                self.stats["dropped"] += 1
                log.warning("%s: dropped a message whose SLIM source %s is not its sender %s", self.slim_name, src, env.sender_name)
                continue
            self.stats["received"] += 1
            await self._queue.put(env)

    async def publish(self, env: Envelope) -> None:
        if self.session is None:
            raise TransportError(f"{self.slim_name} has no session yet")
        if env.transport != "slim":
            raise TransportError("an envelope for SLIM must say transport='slim' before it is signed")
        data = env.to_bytes()
        for attempt in range(2):
            try:
                await asyncio.wait_for(self.session.publish_and_wait_async(data, PAYLOAD_TYPE, {"type": env.type, "sender": env.sender}), PUBLISH_TIMEOUT_S)
                self.stats["sent"] += 1
                return
            except TimeoutError:
                self.stats["retries"] += 1
                log.warning("%s: publish timeout (attempt %d)", self.slim_name, attempt + 1)
        raise TransportError(f"{self.slim_name}: publish failed after retries")

    async def receive(self, timeout_s: float) -> Envelope | None:
        try:
            if timeout_s <= 0:
                return self._queue.get_nowait()
            return await asyncio.wait_for(self._queue.get(), timeout_s)
        except (TimeoutError, asyncio.QueueEmpty):
            return None

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self.session is not None and self.app is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.app.delete_session_and_wait_async(self.session), DELETE_TIMEOUT_S)
        if self.app is not None and self.name is not None:
            # leave the node cleanly so a stale App never receives the next run's invitation
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.app.unsubscribe_async(self.name, self.node.conn_id), 5.0)
        self.session = None


class SlimModerator(SlimTransport):
    """The technical moderator: creates the group session and manages membership."""

    def __init__(self, node: SlimNode, run_id: str) -> None:
        super().__init__(node, MODERATOR, ns=SYSTEM_NS)
        self.run_id = run_id
        self.channel: Any = None

    @property
    def channel_name(self) -> str:
        return f"{ORG}/{COUNCIL_NS}/{self.run_id}"

    async def open_group(self, participant_ids: list[str]) -> dict[str, str]:
        if self.app is None:
            await self.start()
        self.channel = _name(ORG, COUNCIL_NS, self.run_id)
        session = await asyncio.wait_for(self.app.create_session_and_wait_async(_session_config(), self.channel), INVITE_TIMEOUT_S)
        self.attach_session(session)
        roster: dict[str, str] = {}
        for pid in participant_ids:
            pname = _name(ORG, AGENT_NS, pid)
            await asyncio.wait_for(self.app.set_route_async(pname, self.node.conn_id), 10.0)
            try:
                await asyncio.wait_for(self.session.invite_and_wait_async(pname), INVITE_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001
                raise TransportError(f"could not invite {pid}: {exc}") from exc
            roster[pid] = "invited"
        return roster

    async def participants(self) -> list[tuple[str, str]]:
        plist = await asyncio.wait_for(self.session.participants_list_async(), 10.0)
        return [(str(p.name), str(p.status).split(".")[-1]) for p in plist]


async def probe_slim(settings: Settings | None = None) -> tuple[bool, str]:
    """Doctor check: connect, create an App, subscribe and leave again. The node does not authenticate Apps
    (plaintext, no auth), so success says nothing about the shared secret, which only signs App-to-App tokens."""
    settings = settings or get_settings()
    try:
        import slim_bindings as s
    except ImportError:
        return False, "slim-bindings not installed (make install-agntcy)"
    node = node_for(settings)
    try:
        await node.connect()
        app, name = node.create_app(SYSTEM_NS, "doctor")
        await asyncio.wait_for(app.subscribe_async(name, node.conn_id), 10.0)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(app.unsubscribe_async(name, node.conn_id), 5.0)
        return True, (
            f"SLIM core {s.get_version()} at {settings.slim_endpoint}: connected, app created and subscribed (node is "
            "plaintext with no auth; the shared secret only signs app-to-app identity tokens)"
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:160]}"

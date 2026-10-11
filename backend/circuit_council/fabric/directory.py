"""AGNTCY Directory: each council agent is published as an OASF 1.1.0 record (agntcy-dir 1.5.0 SDK against
dir-apiserver v1.5.0).

Verified constraints (hackroute, re-checked here): the required fields are name, version, schema_version,
description, authors, created_at and skills; custom module names are rejected, so Circuit Council's metadata goes
into record-level ``annotations``; pushing identical content raises INTERNAL "already exists", which counts as
success; ``search_records`` returns no CIDs, so CIDs come from ``search_cids``; several ANNOTATION queries are
OR-ed by the server, so AND is applied client-side. ``created_at`` is fixed so a record's CID is stable.

The client is synchronous gRPC: call it from asyncio with ``asyncio.to_thread``. Every ``agntcy``/``grpc``
import is inside a function, so this module costs nothing offline.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from circuit_council.config import Settings, get_settings
from circuit_council.fabric.envelope import ENVELOPE_SCHEMA_VERSION, ORG, sender_name_for

log = logging.getLogger(__name__)
logging.getLogger("agntcy.dir_sdk").setLevel(logging.CRITICAL)

OASF_SCHEMA_VERSION = "1.1.0"
RECORD_CREATED_AT = "2026-10-10T00:00:00Z"  # fixed so re-registration is content-identical (idempotent CID)
RECORD_VERSION = "0.1.0"
AGENT_GLOB = f"{ORG}/agents/*"
TOOLS = ("simulate", "run_checks", "render_schematic", "part_info")
#: per-call gRPC deadline (a push is validated against the public OASF schema service, so it can be slow)
RPC_TIMEOUT_S = 45.0
#: the stub methods this module calls, by stub attribute on the agntcy-dir Client
_RPCS = {"store_client": ("Push", "Pull"), "search_client": ("SearchCIDs", "SearchRecords")}


class RegistrationCancelled(RuntimeError):
    """The run gave up on the registration (Stop, or the caller's wait ran out)."""

# OASF 1.1.0 taxonomy ids, verified against https://schema.oasf.outshift.com/api/skills and /api/domains.
# There is no electronics or hardware domain in OASF 1.1.0; scientific_research is the closest.
SKILLS = {
    "scientific_simulation": {"id": 140403},
    "multi_agent_coordination": {"id": 70901},
    "problem_solving": {"id": 150102},
    "system_design": {"id": 60901},
}
DOMAINS = {"scientific_research": {"id": 1906}}


def build_oasf_record(agent_id: str, *, model: str, public_key_b64: str | None, slim_endpoint: str) -> dict[str, Any]:
    """The OASF record of one designer agent."""
    name = sender_name_for(agent_id)
    annotations = {
        "circuit_council.role": "designer",
        "circuit_council.agent": agent_id,
        "circuit_council.model": model or "unspecified",
        "circuit_council.tools": ",".join(TOOLS),
        "circuit_council.slim.name": name,
        "circuit_council.slim.endpoint": slim_endpoint,
        "circuit_council.schema.envelope": ENVELOPE_SCHEMA_VERSION,
        "circuit_council.identity.mode": "development-ed25519",
        **({"circuit_council.public_key": public_key_b64} if public_key_b64 else {}),
    }
    return {
        "name": name,
        "version": RECORD_VERSION,
        "schema_version": OASF_SCHEMA_VERSION,
        "description": (
            "Circuit Council designer agent: proposes analog circuits as ngspice netlists, measures every proposal "
            "on the simulator, argues with the measured numbers and votes under the council's bargaining rules."
        ),
        "authors": ["Circuit Council"],
        "created_at": RECORD_CREATED_AT,
        "annotations": annotations,
        "skills": [SKILLS[s] for s in ("scientific_simulation", "multi_agent_coordination", "problem_solving", "system_design")],
        "domains": [DOMAINS["scientific_research"]],
        "locators": [{"type": "url", "urls": [f"slim://{name}"]}],
    }


class DirectoryClient:
    """Thin synchronous wrapper over the agntcy-dir client."""

    def __init__(self, settings: Settings | None = None, endpoint: str | None = None) -> None:
        from agntcy.dir_sdk.client import Client, Config

        # the SDK logs every gRPC error with a traceback on its "client" logger, "already exists" included; the
        # errors that matter are raised to us anyway
        logging.getLogger("client").setLevel(logging.CRITICAL)
        self.settings = settings or get_settings()
        self.endpoint = endpoint or self.settings.directory_endpoint
        if not self.endpoint:
            raise ValueError("no Directory endpoint (set CC_DIRECTORY_ENDPOINT, e.g. localhost:8888)")
        self.client = Client(Config(server_address=self.endpoint))
        self._set_deadlines(RPC_TIMEOUT_S)

    def _set_deadlines(self, timeout_s: float) -> None:
        """The SDK takes no timeout, so every call it makes on the stubs gets a gRPC deadline: a worker thread
        never outlives the run that started it by more than one deadline."""
        for stub_attr, methods in _RPCS.items():
            stub = getattr(self.client, stub_attr, None)
            for m in methods:
                fn = getattr(stub, m, None)
                if callable(fn):
                    setattr(stub, m, functools.partial(fn, timeout=timeout_s))

    def register(self, record: dict[str, Any], known_cid: str | None = None, wait_s: float = 6.0) -> tuple[str, str]:
        """Push a record; returns (cid, status) with status 'pushed' or 'exists'. A record pushed a moment ago
        may not be searchable yet, so "already exists" polls the search for up to ``wait_s`` and then falls back
        to ``known_cid`` (this machine's cache) when it has one."""
        import grpc
        from agntcy.dir_sdk.models import core_v1

        try:
            return str(self.client.push([core_v1.Record(data=record)])[0].cid), "pushed"
        except grpc.RpcError as exc:
            details = exc.details() or ""  # type: ignore[attr-defined]
            if "already exists" not in details:
                raise
            deadline = time.monotonic() + wait_s
            while True:
                existing = self.find_matching_cid(record)
                if existing:
                    return existing, "exists"
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.5)
            if known_cid:
                return known_cid, "exists"
            raise

    def find_matching_cid(self, record: dict[str, Any]) -> str | None:
        """CID of the stored record with this name and version and exactly these annotations (model, public key,
        endpoint ...). Several records share a name and version (another model, a rotated key); comparing the
        annotations never returns one of those. ``search_cids`` is used because ``search_records`` has no CIDs."""
        from agntcy.dir_sdk.models import search_v1

        want = record.get("annotations", {})
        q = [
            search_v1.RecordQuery(type=search_v1.RECORD_QUERY_TYPE_NAME, value=record["name"]),
            search_v1.RecordQuery(type=search_v1.RECORD_QUERY_TYPE_VERSION, value=record["version"]),
        ]
        for r in self.client.search_cids(search_v1.SearchCIDsRequest(queries=q, limit=100)):
            cid = str(r.record_cid)
            try:
                data = self.pull(cid)
            except Exception:  # noqa: BLE001
                continue
            if data.get("annotations", {}) == want:
                return cid
        return None

    def search(self, *, name_glob: str | None = None, annotations: dict[str, str] | None = None, skill_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
        from agntcy.dir_sdk.models import search_v1
        from google.protobuf.json_format import MessageToDict

        queries = []
        if name_glob:
            queries.append(search_v1.RecordQuery(type=search_v1.RECORD_QUERY_TYPE_NAME, value=name_glob))
        for k, v in (annotations or {}).items():
            queries.append(search_v1.RecordQuery(type=search_v1.RECORD_QUERY_TYPE_ANNOTATION, value=f"{k}:{v}"))
        if skill_id is not None:
            queries.append(search_v1.RecordQuery(type=search_v1.RECORD_QUERY_TYPE_SKILL_ID, value=str(skill_id)))
        out = [MessageToDict(r.record.data, preserving_proto_field_name=True) for r in self.client.search_records(search_v1.SearchRecordsRequest(queries=queries, limit=limit))]
        if annotations:  # several ANNOTATION filters are OR-ed by the server
            out = [d for d in out if all(d.get("annotations", {}).get(k) == v for k, v in annotations.items())]
        return out

    def pull(self, cid: str) -> dict[str, Any]:
        from agntcy.dir_sdk.models import core_v1
        from google.protobuf.json_format import MessageToDict

        rec = self.client.pull([core_v1.RecordRef(cid=cid)])[0]
        return MessageToDict(rec.data, preserving_proto_field_name=True)


def _cache_path(settings: Settings) -> Path:
    return settings.runs_dir / "_fabric" / "directory_registrations.json"


def register_agents(settings: Settings, agent_ids: list[str], models: dict[str, str], identity: Any, *, use_cache: bool = True, cancel: threading.Event | None = None) -> list[dict[str, str]]:
    """Publish every agent to the Directory (idempotent). Returns one ``{agent, name, cid, status}`` per agent.

    Pushes are validated by the server against the public OASF schema service (slow, needs the internet), so a
    cache keyed by the record's content hash and the endpoint skips records this machine already registered, after
    a cheap lookup confirms the CID is still there. When ``cancel`` is set the function stops before the next agent
    and does not write the cache."""

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise RegistrationCancelled("Directory registration cancelled")

    dc = DirectoryClient(settings)
    path = _cache_path(settings)
    cache: dict[str, dict[str, str]] = {}
    if use_cache and path.exists():
        with contextlib.suppress(Exception):
            cache = json.loads(path.read_text())
    out: list[dict[str, str]] = []
    for aid in agent_ids:
        check()
        record = build_oasf_record(aid, model=models.get(aid, ""), public_key_b64=identity.public_key_b64(aid), slim_endpoint=settings.slim_endpoint)
        key = hashlib.sha256((dc.endpoint + json.dumps(record, sort_keys=True)).encode()).hexdigest()
        hit = cache.get(key)
        if hit and dc.find_matching_cid(record) == hit["cid"]:
            out.append({"agent": aid, "name": record["name"], "cid": hit["cid"], "status": "cached"})
            continue
        cid, status = dc.register(record, known_cid=hit["cid"] if hit else None)
        out.append({"agent": aid, "name": record["name"], "cid": cid, "status": status})
        cache[key] = {"cid": cid, "agent": aid}
    check()
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=1))
    return out


def discover_agents(settings: Settings | None = None, *, model: str | None = None) -> list[dict[str, Any]]:
    """The council agents registered in the Directory, optionally only those on ``model``."""
    recs = DirectoryClient(settings).search(name_glob=AGENT_GLOB)
    if model:
        recs = [r for r in recs if r.get("annotations", {}).get("circuit_council.model") == model]
    return recs


def probe_directory(settings: Settings | None = None, endpoint: str | None = None) -> tuple[bool, str]:
    try:
        import agntcy.dir_sdk  # noqa: F401
    except ImportError:
        return False, "agntcy-dir not installed (make install-agntcy)"
    try:
        dc = DirectoryClient(settings, endpoint=endpoint)
        recs = dc.search(name_glob=AGENT_GLOB, limit=20)
        return True, f"gRPC ok at {dc.endpoint}; {len(recs)} Circuit Council agent record(s) registered"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:160]}"

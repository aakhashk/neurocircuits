# AGNTCY in Circuit Council

Circuit Council's agents talk through a message fabric. By default that fabric is an in-process bus: offline, and
used by the tests and `make check`. With the optional `agntcy` extra and the compose stack, it uses three AGNTCY
(Cisco Internet of Agents) components:

| Piece | AGNTCY component | Setting | What it does here |
|---|---|---|---|
| Transport | SLIM 3.0.1 (`slim-bindings` 2.2.0) | `CC_FABRIC=slim`, `CC_SLIM_ENDPOINT`, `CC_SLIM_SHARED_SECRET` | One GROUP session per run on `circuit_council/council/<run_id>` |
| Discovery | Directory v1.5.0 (`agntcy-dir` 1.5.0) | `CC_DIRECTORY_ENDPOINT=localhost:8888` | Publishes each agent as an OASF 1.1.0 record |
| Tracing | Observe SDK (`ioa-observe-sdk`) | `CC_OBSERVABILITY=otlp\|file`, `CC_OTLP_ENDPOINT` | Records run, phase, step, tool and decision spans |

The code is in `backend/circuit_council/fabric/`. The port started from hackroute's `src/neuralpath/fabric`, with
these changes:

- Signing is written directly on `cryptography`; there is no `agntcy_extensions`.
- Every optional import is lazy.
- Directory records are matched on their annotations.
- Close timeouts are longer, to fit SLIM's quirks.

## How it is wired

The engine (`council/engine.py`) opens a `CouncilFabric` before any model call. When `CC_FABRIC=slim` and SLIM
cannot be reached, the run fails at once with a clear message and no model is called.

For SLIM:

1. A moderator App `circuit_council/system/moderator` creates the group session.
2. Each agent App `circuit_council/agents/agentN` subscribes and accepts the moderator's invitation.

`SessionConfig(max_retries=5, interval=1s)` turns on ack and retransmit. Every blocking call has a timeout.

The engine then publishes on the agents' behalf, each message on the sender's own transport:

| Type | Sender | When | Payload (main fields) |
|---|---|---|---|
| `control` | moderator | session open/close, round open/close | `event`, roster, channel, public keys |
| `proposal` | the proposing agent | after its propose step | proposal id, version id, netlist + hash, label, approach, rationale, expected |
| `checks` | moderator | after the engine runs the brief's checks on every proposal | per proposal: check results with measurement ids |
| `evaluation` | the evaluating agent | after its evaluate step | its kept verdicts: score, veto, evidence ids, argument |
| `decision` | moderator | after each design round (`final: false`), and the adopted design (`final: true`) | chosen id, rule, vetoes, Pareto set, Nash products |
| `dissent` | the dissenting agent | after a decision it disagrees with | preferred id, margin, statement |
| `verification` | moderator | after each verification | hard/all passed, results with measurement ids |
| `fix` | the fixing agent | after its fix step | as `proposal`, plus targets |
| `fix_decision` | moderator | after each fix round's vote (`final: false`), and after the re-verification (`final: true`, `adopted`) | chosen id, rule, adopted |

An agent's evaluate context is built from what it received. For each agent, the engine reads its inbox for that
round's `proposal` (or `fix`) envelopes:

- Only envelopes whose signature verifies, whose sender name matches, and whose netlist hash matches are used.
- Each received proposal is joined with the engine's own check results.
- A group session does not echo a message back to its sender, so the agent's own proposal is added from memory.
- If a proposal has not arrived when the timeout runs out (`CC_FABRIC_INBOX_TIMEOUT_S`, 0.25 s on the
  in-process bus), the agent evaluates without it. The run records a non-fatal problem,
  `fabric: agentN did not receive <id>; evaluating without it`, and never hangs.

The event log is still the single source of truth for the UI, the CLI and the report. The fabric adds a wire
record and two events:

- **Wire record** (`runs/<id>/fabric.jsonl`): one `out` line per publish, observed by the sender, and one `in`
  line per accepted delivery, observed by the receiver.
- **`FabricOpened`**: mode, channel, roster, SLIM participants, Directory records and trace mode.
- **`FabricClosed`**: messages by type, deliveries, signature failures, drops and p95 publish latency.

The fold puts these in `RunState.fabric`. The CLI header, the run page, the paper's Run details and the debate
page's appendix all read it.

## What is development-mode

- **Identities.** Ed25519 keys come from `sha256("circuit-council-dev:<agent>")`, so anyone can re-verify a
  `fabric.jsonl` later. They are labelled `development` everywhere. Production would use issued credentials
  (AGNTCY Identity) behind the same `sign_envelope` / `verify_envelope`.
- **SLIM.** The node runs as plaintext gRPC on localhost with no authentication: any local process can connect
  and create Apps. `CC_SLIM_SHARED_SECRET` works only between Apps: each App signs and verifies identity tokens
  with it, so Apps holding different secrets cannot exchange messages, but it does not stop anyone connecting to
  the node. The built-in default is for development only and must be at least 32 characters.
- **Directory.** It is a local `dir-apiserver` with sqlite. Pushes are validated against the public OASF schema
  service, which needs the internet. If registration fails, the run records a non-fatal problem and continues
  without records.
- **Observe.** `Observe.init` is process-global, so the first mode chosen in a process stays for that process.
  The SDK's SLIM instrumentation is never enabled, because it rewrites payloads and would break the signatures.
  Its auto-instrumentation of model clients is blocked.
- **One SLIM council per process.** SLIM App names are global per node, so a second run in the same process
  is refused with a clear message while one is open.

## Verified quirks (SLIM 3.0.1, agntcy-dir 1.5.0)

- **SLIM shared secret.** It must be at least 32 characters.
- **SLIM App creation.** `create_app_with_secret` is synchronous, and `subscribe_async` is mandatory.
- **SLIM timeout errors.** A receive timeout raises `SlimError` with "timeout" in its text. A `listen_for_session`
  timeout raises `ReceiveError`.
- **SLIM reconnecting.** A second connect raises "client already connected". The node reuses the connection id.
- **SLIM closing a session.** Deleting a group session that has no members takes about 6 s, so the moderator
  closes first, while the agents are still members. `unsubscribe_async` after the delete raises
  `id not found: NULL_COMPONENT`, which is suppressed.
- **Directory: identical push.** Pushing identical content raises INTERNAL "already exists", which counts as
  success.
- **Directory: finding a CID.** `search_records` returns no CIDs, so the CID is found with `search_cids` and
  matched on the record's annotations. A record pushed a moment ago may not be searchable yet. The client polls,
  then falls back to the local cache (`runs/_fabric/directory_registrations.json`).

## Running it

```bash
make install-agntcy
docker compose up -d        # or reuse hackroute's running stack: same ports, never both
make agntcy-smoke
CC_AGNTCY_LIVE=1 make test  # adds the live SLIM / Directory / OTLP tests
```

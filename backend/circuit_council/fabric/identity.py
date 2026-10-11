"""Application-level provenance: every envelope is signed with its sender's Ed25519 key.

``DevIdentityProvider`` derives deterministic development keys from a seed and the agent id
(``sha256(f"{seed}:{agent_id}")`` as the private key seed), so anyone holding the seed can re-verify a run's
``fabric.jsonl`` later. These are development identities, labelled ``mode="development"`` wherever they are shown;
production would swap in issued credentials (AGNTCY Identity badges) behind the same three methods.
"""

from __future__ import annotations

import base64
import hashlib

from circuit_council.fabric.envelope import Envelope, Signature

DEV_SEED = "circuit-council-dev"


class _Ed25519Key:
    def __init__(self, key_id: str, private_key_bytes: bytes) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        self.key_id = key_id
        self._priv = Ed25519PrivateKey.from_private_bytes(private_key_bytes)
        self._pub = self._priv.public_key()

    def public_key_b64(self) -> str:
        from cryptography.hazmat.primitives import serialization

        raw = self._pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return base64.b64encode(raw).decode()

    def sign(self, payload: bytes) -> Signature:
        return Signature(algorithm="ed25519", key_id=self.key_id, value=base64.b64encode(self._priv.sign(payload)).decode(), mode="development")

    def verify(self, payload: bytes, signature: Signature) -> bool:
        from cryptography.exceptions import InvalidSignature

        if signature.algorithm != "ed25519":
            return False
        try:
            self._pub.verify(base64.b64decode(signature.value), payload)
            return True
        except (InvalidSignature, ValueError):
            return False


class DevIdentityProvider:
    """Deterministic Ed25519 development identities (not production-grade)."""

    mode = "development"

    def __init__(self, agent_ids: list[str] | tuple[str, ...] = (), seed: str = DEV_SEED) -> None:
        self.seed = seed
        self._keys: dict[str, _Ed25519Key] = {}
        for aid in agent_ids:
            self.add(aid)

    def add(self, agent_id: str) -> None:
        priv = hashlib.sha256(f"{self.seed}:{agent_id}".encode()).digest()
        self._keys[agent_id] = _Ed25519Key(agent_id, priv)

    def known_agents(self) -> list[str]:
        return sorted(self._keys)

    def public_key_b64(self, agent_id: str) -> str | None:
        k = self._keys.get(agent_id)
        return k.public_key_b64() if k else None

    def public_keys(self) -> dict[str, str]:
        return {aid: k.public_key_b64() for aid, k in self._keys.items()}

    def sign_envelope(self, env: Envelope) -> Envelope:
        sig = self._keys[env.sender].sign(env.canonical_bytes())
        return env.model_copy(update={"signature": sig})

    def verify_envelope(self, env: Envelope) -> bool:
        sig = env.signature
        if sig is None or sig.key_id != env.sender:
            return False
        key = self._keys.get(sig.key_id)
        return key is not None and key.verify(env.canonical_bytes(), sig)

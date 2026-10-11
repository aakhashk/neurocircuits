"""The fabric: how the council's agents talk to each other.

Every proposal, evaluation, decision and verification travels as a signed :class:`Envelope`. By default the
envelopes go over an in-process bus (offline, used by tests and ``make check``); with ``CC_FABRIC=slim`` they go
over an AGNTCY SLIM group session, agents are published as OASF records in the AGNTCY Directory
(``CC_DIRECTORY_ENDPOINT``) and spans go through the AGNTCY Observe SDK (``CC_OBSERVABILITY``).

Only the offline pieces are imported here. ``slim``, ``directory`` and the Observe SDK are imported lazily, so the
default path never loads ``slim_bindings``, ``agntcy.dir_sdk``, ``ioa_observe`` or ``opentelemetry``.
"""

from circuit_council.fabric.envelope import MODERATOR, Envelope, MessageType, Signature, sender_name_for
from circuit_council.fabric.identity import DevIdentityProvider
from circuit_council.fabric.session import CouncilFabric, FabricError
from circuit_council.fabric.transport import LocalBus, LocalTransport, MessageLog, Transport

__all__ = [
    "MODERATOR",
    "CouncilFabric",
    "DevIdentityProvider",
    "Envelope",
    "FabricError",
    "LocalBus",
    "LocalTransport",
    "MessageLog",
    "MessageType",
    "Signature",
    "Transport",
    "sender_name_for",
]

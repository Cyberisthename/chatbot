"""Shared conversation state + module interface records.

Every module call is recorded as a ModuleCall (module, function, request, response,
latency, ok, error). Answers carry provenance (module + evidence ids/sentences) and an
epistemic status that keeps UNKNOWN distinct from FALSE / CONFLICT / UNCERTAIN.
"""
from __future__ import annotations
import time, uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# Epistemic statuses (unknown-vs-false preserved)
KNOWN = "known"            # supported by local evidence
UNKNOWN = "unknown"        # nothing in memory supports or refutes
FALSE = "false"            # memory contradicts the premise / yes-no answered "no" from evidence
CONFLICT = "conflict"      # memory has disagreeing values
UNCERTAIN = "uncertain"    # only hedged/unverified support
NA = "n/a"                 # chit-chat, jokes, etc.


@dataclass
class ModuleCall:
    module: str            # e.g. "N4.memory", "N7.hsr", "N8.callosum", "N11.shadow"
    function: str          # real python function invoked, file:function
    request: Any
    response: Any = None
    latency_ms: float = 0.0
    ok: bool = True
    error: Optional[str] = None


@dataclass
class Turn:
    turn_id: int
    user_raw: str
    normalized: str = ""
    corrections: list = field(default_factory=list)
    resolved: str = ""                 # after coreference / follow-up expansion
    resolution_notes: list = field(default_factory=list)
    intent: str = ""
    query: dict = field(default_factory=dict)    # structured query handed to reasoner
    calls: list = field(default_factory=list)     # list[ModuleCall]
    answer: Optional[str] = None
    status: str = NA
    decided_by: str = ""
    provenance: list = field(default_factory=list)
    response: str = ""
    shadow_n11: dict = field(default_factory=dict)
    fallbacks: list = field(default_factory=list)
    latency_ms: float = 0.0
    focus: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        return d


@dataclass
class ConversationState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    turns: list = field(default_factory=list)
    # discourse focus for references: last work, author/person, place, slot, task template
    focus: dict = field(default_factory=dict)
    user_facts: dict = field(default_factory=dict)   # things the user told JARVIS this session (provenance=user)
    started: float = field(default_factory=time.time)

    def context_turns(self, n=4):
        out = []
        for t in self.turns[-n:]:
            out.append({"speaker": "user", "text": t.user_raw})
            out.append({"speaker": "assistant", "text": t.response})
        return out

"""Conversation memory models and sliding-window session store for ChronoGraph.

Tracks multi-turn forensic investigation history so follow-up questions can inherit
active entities, temporal windows, and cited context from earlier turns.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from src.schemas import ForensicAnswer, format_iso_utc, parse_iso_utc


def _dedupe_lower(items: List[str]) -> List[str]:
    """Lowercase, strip, and deduplicate strings while preserving first-seen order."""
    seen: List[str] = []
    for raw in items:
        norm = raw.strip().lower()
        if norm and norm not in seen:
            seen.append(norm)
    return seen


class ConversationTurn(BaseModel):
    """A single forensic Q&A turn stored in session memory."""

    turn_id: int = Field(..., ge=1)
    timestamp: str = Field(
        default_factory=lambda: format_iso_utc(datetime.now(timezone.utc)),
        description="ISO-8601 UTC timestamp when this turn was recorded",
    )
    query: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    intent: str = Field(default="general_forensic")
    entities: List[str] = Field(default_factory=list)
    point_in_time: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    citations: List[str] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, v: str) -> str:
        dt = parse_iso_utc(v)
        if dt is None:
            raise ValueError("timestamp cannot be empty")
        return format_iso_utc(dt)

    @field_validator("point_in_time", "start_time", "end_time")
    @classmethod
    def normalize_optional_ts(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        dt = parse_iso_utc(v)
        return format_iso_utc(dt) if dt else None

    @field_validator("entities")
    @classmethod
    def normalize_entities(cls, v: List[str]) -> List[str]:
        return _dedupe_lower(v)

    @field_validator("citations")
    @classmethod
    def normalize_citations(cls, v: List[str]) -> List[str]:
        seen: List[str] = []
        for raw in v:
            cid = raw.strip().upper()
            if cid and cid not in seen:
                seen.append(cid)
        return seen


class ConversationMemory:
    """Sliding-window session store for multi-turn ChronoGraph investigations."""

    def __init__(self, max_turns: int = 10) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.max_turns = max_turns
        self._next_turn_id = 1
        self._turns: List[ConversationTurn] = []

    def __len__(self) -> int:
        return len(self._turns)

    def add_turn(
        self,
        query: str,
        answer: str,
        *,
        intent: str = "general_forensic",
        entities: Optional[List[str]] = None,
        point_in_time: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        citations: Optional[List[str]] = None,
        timestamp: Optional[str] = None,
    ) -> ConversationTurn:
        """Record a completed Q&A turn and enforce the sliding window."""
        turn_kwargs: Dict[str, Any] = {
            "turn_id": self._next_turn_id,
            "query": query.strip(),
            "answer": answer.strip(),
            "intent": intent,
            "entities": entities or [],
            "point_in_time": point_in_time,
            "start_time": start_time,
            "end_time": end_time,
            "citations": citations or [],
        }
        if timestamp is not None:
            turn_kwargs["timestamp"] = timestamp

        turn = ConversationTurn(**turn_kwargs)
        self._next_turn_id += 1
        self._turns.append(turn)
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns :]
        return turn

    def add_from_answer(self, answer: ForensicAnswer) -> ConversationTurn:
        """Record a turn directly from a synthesized ForensicAnswer."""
        plan = answer.query_plan
        return self.add_turn(
            query=answer.query,
            answer=answer.answer,
            intent=plan.intent.value,
            entities=list(plan.entities),
            point_in_time=plan.point_in_time,
            start_time=plan.start_time,
            end_time=plan.end_time,
            citations=list(answer.citations),
        )

    def get_recent_turns(self, limit: Optional[int] = None) -> List[ConversationTurn]:
        """Return turns in chronological order, optionally capped to the last `limit`."""
        if limit is None:
            return list(self._turns)
        if limit <= 0:
            return []
        return list(self._turns[-limit:])

    def get_active_entities(self, limit: int = 8) -> List[str]:
        """Return unique entities ordered from most-recently mentioned to oldest."""
        if limit <= 0:
            return []
        active: List[str] = []
        for turn in reversed(self._turns):
            for ent in turn.entities:
                if ent not in active:
                    active.append(ent)
                    if len(active) >= limit:
                        return active
        return active

    def get_last_temporal_context(self) -> Dict[str, Optional[str]]:
        """Return temporal bounds from the most recent turn that specified any."""
        for turn in reversed(self._turns):
            if turn.point_in_time or turn.start_time or turn.end_time:
                return {
                    "point_in_time": turn.point_in_time,
                    "start_time": turn.start_time,
                    "end_time": turn.end_time,
                }
        return {"point_in_time": None, "start_time": None, "end_time": None}

    def format_history_for_prompt(
        self,
        limit: Optional[int] = 4,
        max_answer_chars: int = 400,
    ) -> str:
        """Format recent turns into a compact block for LLM synthesis prompts."""
        turns = self.get_recent_turns(limit=limit)
        if not turns:
            return ""
        lines: List[str] = []
        for turn in turns:
            ans = turn.answer
            if max_answer_chars > 0 and len(ans) > max_answer_chars:
                ans = ans[: max_answer_chars - 3].rstrip() + "..."
            ent_str = ", ".join(turn.entities) if turn.entities else "none"
            cit_str = ", ".join(turn.citations) if turn.citations else "none"
            lines.append(
                f"Turn {turn.turn_id} ({turn.timestamp}) [entities={ent_str} | citations={cit_str}]:\n"
                f"  Q: {turn.query}\n"
                f"  A: {ans}"
            )
        return "\n".join(lines)

    def clear(self) -> None:
        """Remove all stored turns and reset the turn counter."""
        self._turns.clear()
        self._next_turn_id = 1

    def to_dict(self) -> Dict[str, Any]:
        """Serialize session memory to a JSON-safe dictionary."""
        return {
            "max_turns": self.max_turns,
            "next_turn_id": self._next_turn_id,
            "turns": [turn.model_dump() for turn in self._turns],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConversationMemory:
        """Restore session memory from a serialized dictionary."""
        memory = cls(max_turns=int(data.get("max_turns", 10)))
        turns = [ConversationTurn(**item) for item in data.get("turns", [])]
        if len(turns) > memory.max_turns:
            turns = turns[-memory.max_turns :]
        memory._turns = turns
        default_next = (turns[-1].turn_id + 1) if turns else 1
        memory._next_turn_id = max(int(data.get("next_turn_id", default_next)), default_next)
        return memory

"""Unit tests for multi-turn conversation memory models and session store."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.memory import ConversationMemory, ConversationTurn
from src.schemas import ForensicAnswer, QueryIntent, QueryPlan


class TestConversationTurn:
    def test_normalizes_entities_citations_and_timestamps(self) -> None:
        turn = ConversationTurn(
            turn_id=1,
            timestamp="2025-10-08T21:00:00+00:00",
            query="Who had Temp_Admin_Role?",
            answer="bob.martinez held Temp_Admin_Role [DOC-004, 2025-10-06T09:00:00Z].",
            entities=[" Bob.Martinez ", "prod-db-01", "bob.martinez", ""],
            point_in_time="2025-10-08T21:00:00",
            citations=["doc-004", "DOC-004", " doc-015 "],
        )
        assert turn.timestamp == "2025-10-08T21:00:00Z"
        assert turn.point_in_time == "2025-10-08T21:00:00Z"
        assert turn.entities == ["bob.martinez", "prod-db-01"]
        assert turn.citations == ["DOC-004", "DOC-015"]


class TestConversationMemory:
    def test_rejects_invalid_max_turns(self) -> None:
        with pytest.raises(ValueError):
            ConversationMemory(max_turns=0)

    def test_sliding_window_and_turn_ids(self) -> None:
        memory = ConversationMemory(max_turns=2)
        memory.add_turn("Q1", "A1", entities=["alice.chen"])
        memory.add_turn("Q2", "A2", entities=["bob.martinez"])
        memory.add_turn("Q3", "A3", entities=["eve.vance"])

        assert len(memory) == 2
        turns = memory.get_recent_turns()
        assert [t.turn_id for t in turns] == [2, 3]
        assert [t.query for t in turns] == ["Q2", "Q3"]
        assert memory.get_recent_turns(limit=0) == []
        assert [t.query for t in memory.get_recent_turns(limit=1)] == ["Q3"]

    def test_active_entities_most_recent_first(self) -> None:
        memory = ConversationMemory()
        memory.add_turn("Q1", "A1", entities=["alice.chen", "prod-db-01"])
        memory.add_turn("Q2", "A2", entities=["bob.martinez", "alice.chen"])

        assert memory.get_active_entities() == ["bob.martinez", "alice.chen", "prod-db-01"]
        assert memory.get_active_entities(limit=2) == ["bob.martinez", "alice.chen"]
        assert memory.get_active_entities(limit=0) == []

    def test_last_temporal_context_skips_timeless_turns(self) -> None:
        memory = ConversationMemory()
        assert memory.get_last_temporal_context() == {
            "point_in_time": None,
            "start_time": None,
            "end_time": None,
        }

        memory.add_turn(
            "Who had access on Oct 8?",
            "bob.martinez did.",
            point_in_time="2025-10-08T21:00:00Z",
        )
        memory.add_turn("And why?", "To cover sabbatical.")

        assert memory.get_last_temporal_context() == {
            "point_in_time": "2025-10-08T21:00:00Z",
            "start_time": None,
            "end_time": None,
        }

    def test_add_from_answer_extracts_plan_metadata(self) -> None:
        plan = QueryPlan(
            original_query="Trace bastion-02 to external IP",
            intent=QueryIntent.MULTI_HOP_CAUSAL,
            entities=["bastion-02", "185.220.101.42"],
            start_time="2025-10-08T00:00:00Z",
            end_time="2025-10-09T23:59:59Z",
        )
        answer = ForensicAnswer(
            query=plan.original_query,
            answer="Traffic flowed via fw-442 [DOC-012, 2025-10-08T22:15:00Z].",
            citations=["DOC-012"],
            query_plan=plan,
        )
        memory = ConversationMemory()
        turn = memory.add_from_answer(answer)

        assert turn.intent == "multi_hop_causal"
        assert turn.entities == ["bastion-02", "185.220.101.42"]
        assert turn.start_time == "2025-10-08T00:00:00Z"
        assert turn.end_time == "2025-10-09T23:59:59Z"
        assert turn.citations == ["DOC-012"]

    def test_format_history_for_prompt_and_truncation(self) -> None:
        memory = ConversationMemory()
        assert memory.format_history_for_prompt() == ""

        long_answer = "A" * 50
        memory.add_turn(
            "What happened?",
            long_answer,
            entities=["fw-442"],
            citations=["DOC-012"],
            timestamp="2025-10-08T22:15:00Z",
        )
        formatted = memory.format_history_for_prompt(limit=2, max_answer_chars=20)
        assert "Turn 1 (2025-10-08T22:15:00Z)" in formatted
        assert "entities=fw-442" in formatted
        assert "citations=DOC-012" in formatted
        assert "Q: What happened?" in formatted
        assert "A: " + ("A" * 17) + "..." in formatted

    def test_serialization_roundtrip_and_clear(self) -> None:
        memory = ConversationMemory(max_turns=5)
        memory.add_turn("Q1", "A1", entities=["alice.chen"], citations=["DOC-001"])
        memory.add_turn("Q2", "A2", entities=["bob.martinez"], start_time="2025-10-06T09:00:00Z")

        restored = ConversationMemory.from_dict(memory.to_dict())
        assert len(restored) == 2
        assert restored.max_turns == 5
        assert restored.get_active_entities() == ["bob.martinez", "alice.chen"]

        t3 = restored.add_turn("Q3", "A3")
        assert t3.turn_id == 3

        restored.clear()
        assert len(restored) == 0
        assert restored.add_turn("Q_new", "A_new").turn_id == 1

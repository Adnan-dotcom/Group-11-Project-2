"""Unit tests for timestamp normalization, interval overlap, and temporal graph traversal."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_generator import generate_breach_dataset
from src.graph_store import TemporalGraphStore
from src.schemas import EntityType, TemporalTriplet
from src.temporal_extractor import (
    TemporalExtractor,
    interval_overlaps,
    is_valid_at,
    normalize_relative_expressions,
    normalize_relative_timestamp,
)


class TestTimestampNormalization:
    def test_yesterday_afternoon_normalization(self) -> None:
        ts = normalize_relative_timestamp(
            "yesterday afternoon I got MFA prompts",
            "2025-10-08T09:15:00Z",
        )
        assert ts == "2025-10-07T14:30:00Z"

    def test_earlier_today_utc(self) -> None:
        matches = normalize_relative_expressions(
            "earlier today at 08:45 UTC my VPN dropped twice",
            "2025-10-08T09:15:00Z",
        )
        assert any(m["iso_timestamp"] == "2025-10-08T08:45:00Z" for m in matches)

    def test_hours_and_days_ago(self) -> None:
        assert (
            normalize_relative_timestamp("two hours ago", "2025-10-08T12:00:00Z")
            == "2025-10-08T10:00:00Z"
        )
        assert (
            normalize_relative_timestamp("3 days earlier", "2025-10-09T08:30:00Z")
            == "2025-10-06T08:30:00Z"
        )

    def test_iso_passthrough(self) -> None:
        assert (
            normalize_relative_timestamp("2025-10-08T14:15:00Z", "2025-10-10T00:00:00Z")
            == "2025-10-08T14:15:00Z"
        )

    def test_last_weekday(self) -> None:
        # 2025-10-13 is a Monday; "last wednesday" -> 2025-10-08
        ts = normalize_relative_timestamp("last Wednesday", "2025-10-13T15:00:00Z")
        assert ts.startswith("2025-10-08")


class TestIntervalLogic:
    def test_is_valid_at_closed_interval(self) -> None:
        vf = "2025-10-08T14:15:00Z"
        vt = "2025-10-09T09:30:00Z"
        assert is_valid_at(vf, vt, "2025-10-08T22:47:00Z") is True
        assert is_valid_at(vf, vt, "2025-10-08T14:15:00Z") is True
        assert is_valid_at(vf, vt, "2025-10-09T09:30:00Z") is True
        assert is_valid_at(vf, vt, "2025-10-08T14:14:59Z") is False
        assert is_valid_at(vf, vt, "2025-10-09T09:30:01Z") is False

    def test_is_valid_at_open_ended_interval(self) -> None:
        assert is_valid_at("2025-10-01T00:00:00Z", None, "2025-12-31T23:59:59Z") is True
        assert is_valid_at("2025-10-01T00:00:00Z", None, "2025-09-30T23:59:59Z") is False

    def test_interval_overlaps(self) -> None:
        # Partial overlap
        assert (
            interval_overlaps(
                "2025-10-06T09:00:00Z",
                "2025-10-10T18:00:00Z",
                "2025-10-08T00:00:00Z",
                "2025-10-08T23:59:59Z",
            )
            is True
        )
        # Disjoint intervals
        assert (
            interval_overlaps(
                "2025-09-01T00:00:00Z",
                "2025-10-05T17:00:00Z",
                "2025-10-08T00:00:00Z",
                "2025-10-09T00:00:00Z",
            )
            is False
        )


class TestTemporalGraphTraversal:
    @pytest.fixture()
    def populated_graph(self, tmp_path: Path) -> TemporalGraphStore:
        store = TemporalGraphStore(graph_dir=tmp_path / "graph")
        extractor = TemporalExtractor(use_llm=False)
        for doc in generate_breach_dataset():
            store.add_extraction(extractor.extract(doc), save=False)
        store.save()
        return store

    def test_persistence_json_and_graphml(self, tmp_path: Path) -> None:
        g_dir = tmp_path / "persist"
        store = TemporalGraphStore(graph_dir=g_dir)
        store.add_triplet(
            TemporalTriplet(
                subject="alice.chen",
                subject_type=EntityType.USER,
                predicate="HAS_ROLE",
                obj="lead_sre",
                object_type=EntityType.ROLE,
                valid_from="2025-09-01T00:00:00Z",
                valid_to="2025-10-05T17:00:00Z",
                event_time="2025-10-01T08:00:00Z",
                source_id="DOC-001",
                is_state=True,
            )
        )
        store.save()
        assert (g_dir / "temporal_graph.json").exists()
        assert (g_dir / "temporal_graph.graphml").exists()

        reloaded = TemporalGraphStore(graph_dir=g_dir)
        assert reloaded.graph.number_of_nodes() == 2
        assert reloaded.graph.number_of_edges() == 1

    def test_point_in_time_role_change(self, populated_graph: TemporalGraphStore) -> None:
        # Before revocation: Alice holds lead_sre
        before = populated_graph.query_point_in_time(
            "2025-10-03T12:00:00Z", entity="alice.chen", predicate="HAS_ROLE"
        )
        assert any(e["target"] == "lead_sre" for e in before)

        # During breach: Alice no longer holds lead_sre; she holds read_only_auditor
        during = populated_graph.query_point_in_time(
            "2025-10-08T21:00:00Z", entity="alice.chen", predicate="HAS_ROLE"
        )
        assert all(e["target"] != "lead_sre" for e in during)
        assert any(e["target"] == "read_only_auditor" for e in during)

        # Meanwhile Bob holds temp_admin_role
        bob_during = populated_graph.query_point_in_time(
            "2025-10-08T21:00:00Z", entity="bob.martinez", predicate="HAS_ROLE"
        )
        assert any(e["target"] == "temp_admin_role" for e in bob_during)

    def test_firewall_rule_window(self, populated_graph: TemporalGraphStore) -> None:
        active = populated_graph.query_point_in_time(
            "2025-10-08T22:47:00Z", entity="fw-442", predicate="ALLOWS_EGRESS_TO"
        )
        assert len(active) == 1

        after_revoke = populated_graph.query_point_in_time(
            "2025-10-09T12:00:00Z", entity="fw-442", predicate="ALLOWS_EGRESS_TO"
        )
        assert len(after_revoke) == 0

    def test_causal_chain_traversal(self, populated_graph: TemporalGraphStore) -> None:
        nodes, edges = populated_graph.traverse_causal_chain(
            ["email-401"], max_hops=3, start_time="2025-10-07T00:00:00Z", end_time="2025-10-09T00:00:00Z"
        )
        node_ids = {n["id"] for n in nodes}
        assert "eve.vance" in node_ids
        assert "185.220.101.42" in node_ids
        assert len(edges) >= 3

    def test_chronological_path_finding(self, populated_graph: TemporalGraphStore) -> None:
        path = populated_graph.find_temporal_path("bastion-02", "185.220.101.42", max_hops=6)
        assert len(path) >= 2
        assert path[0]["source"] == "bastion-02"
        assert path[-1]["target"] == "185.220.101.42"

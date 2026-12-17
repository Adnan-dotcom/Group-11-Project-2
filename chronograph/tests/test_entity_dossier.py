"""Unit tests for entity chronological dossiers and CLI timeline inspection."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cli
from src.data_generator import generate_breach_dataset
from src.graph_store import TemporalGraphStore
from src.temporal_extractor import TemporalExtractor


class TestEntityDossier:
    def test_alice_chen_dossier_separates_states_and_events(self, tmp_path: Path) -> None:
        store = TemporalGraphStore(graph_dir=tmp_path / "graph")
        extractor = TemporalExtractor(use_llm=False)
        for doc in generate_breach_dataset():
            store.add_extraction(extractor.extract(doc), save=False)

        dossier = store.get_entity_dossier("alice.chen")
        assert dossier["exists"] is True
        assert dossier["entity_type"] == "USER"
        assert len(dossier["state_windows"]) == 2
        assert len(dossier["point_events"]) == 1
        assert "lead_sre" in dossier["neighbors"]
        assert "read_only_auditor" in dossier["neighbors"]

    def test_unknown_entity_dossier(self, tmp_path: Path) -> None:
        store = TemporalGraphStore(graph_dir=tmp_path / "empty_graph")
        dossier = store.get_entity_dossier("nonexistent.user")
        assert dossier["exists"] is False
        assert dossier["total_edges"] == 0

    def test_cli_timeline_for_fw_442(self) -> None:
        dossier = cli.timeline_for_entity("fw-442")
        assert dossier["exists"] is True
        assert dossier["total_edges"] >= 5
        assert "185.220.101.42" in dossier["neighbors"]

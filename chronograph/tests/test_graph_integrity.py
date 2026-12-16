"""Tests for temporal graph integrity verification and batch JSONL ingestion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_generator import generate_breach_dataset
from src.graph_store import TemporalGraphStore
from src.temporal_extractor import TemporalExtractor


class TestGraphIntegrityAndBatchExtraction:
    def test_verify_integrity_passes_on_clean_graph(self, tmp_path: Path) -> None:
        store = TemporalGraphStore(graph_dir=tmp_path / "graph")
        extractor = TemporalExtractor(use_llm=False)
        for res in extractor.extract_batch(generate_breach_dataset()):
            store.add_extraction(res, save=False)
        store.save()

        report = store.verify_integrity()
        assert report["ok"] is True
        assert report["invalid_edge_count"] == 0
        assert report["edge_count"] > 0
        assert report["state_edge_count"] > 0

    def test_verify_integrity_flags_inverted_interval(self, tmp_path: Path) -> None:
        store = TemporalGraphStore(graph_dir=tmp_path / "bad_graph")
        store.graph.add_edge(
            "alice.chen",
            "lead_sre",
            key="DOC-BAD:HAS_ROLE:2025-10-10T00:00:00Z",
            source_id="DOC-BAD",
            predicate="HAS_ROLE",
            valid_from="2025-10-10T00:00:00Z",
            valid_to="2025-10-01T00:00:00Z",
            is_state=True,
        )
        report = store.verify_integrity()
        assert report["ok"] is False
        assert report["invalid_edge_count"] == 1
        assert report["invalid_edges"][0]["source_id"] == "DOC-BAD"

    def test_jsonl_parsing_shape(self, tmp_path: Path) -> None:
        sample = {
            "source_id": "DOC-099",
            "source_type": "incident_note",
            "timestamp": "2025-10-16T09:00:00Z",
            "author": "marcus.reid",
            "title": "Post-incident review",
            "content": "marcus.reid verified 185.220.101.42 remains blocked.",
        }
        jsonl_file = tmp_path / "batch.jsonl"
        jsonl_file.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        lines = [json.loads(l) for l in jsonl_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 1
        assert lines[0]["source_id"] == "DOC-099"

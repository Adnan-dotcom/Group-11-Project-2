"""Tests for ChronoVectorStore metadata filters and ChronoGraph CLI helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cli
from src.data_generator import generate_breach_dataset
from src.vector_store import ChronoVectorStore


class TestVectorStoreTemporalFilters:
    @pytest.fixture()
    def populated_vector_store(self, tmp_path: Path) -> ChronoVectorStore:
        store = ChronoVectorStore(
            persist_dir=tmp_path / "chroma",
            collection_name="test_vec_filters",
            use_gemini_embeddings=False,
        )
        store.ingest_documents(generate_breach_dataset())
        return store

    def test_start_and_end_time_filter(self, populated_vector_store: ChronoVectorStore) -> None:
        hits = populated_vector_store.search(
            "firewall exfiltration prod-db-01",
            top_k=10,
            start_time="2025-10-08T00:00:00Z",
            end_time="2025-10-08T23:59:59Z",
        )
        assert len(hits) > 0
        for h in hits:
            assert h["timestamp"].startswith("2025-10-08")

    def test_source_type_filter(self, populated_vector_store: ChronoVectorStore) -> None:
        hits = populated_vector_store.search(
            "firewall rule FW-442",
            top_k=5,
            source_type="firewall_log",
        )
        assert len(hits) > 0
        assert all(h["source_type"] == "firewall_log" for h in hits)

    def test_get_by_ids_returns_expected_docs(self, populated_vector_store: ChronoVectorStore) -> None:
        items = populated_vector_store.get_by_ids(["DOC-001", "DOC-015", "DOC-001"])
        sids = [i["source_id"] for i in items]
        assert sorted(sids) == ["DOC-001", "DOC-015"]


class TestForensicCLI:
    def test_cli_stats_and_path(self) -> None:
        stats = cli.show_stats()
        assert stats["node_count"] > 0
        assert stats["edge_count"] > 0
        assert stats["chroma_doc_count"] == 24

        path = cli.trace_path("bastion-02", "185.220.101.42", max_hops=6)
        assert len(path) >= 2
        assert path[0]["source"] == "bastion-02"
        assert path[-1]["target"] == "185.220.101.42"

    def test_cli_run_query_exports_markdown(self, tmp_path: Path) -> None:
        out_md = tmp_path / "report.md"
        res = cli.run_query(
            "Was firewall rule FW-442 active on 2025-10-08T22:47:00Z?",
            out_markdown=out_md,
        )
        assert "DOC-011" in res["citations"]
        assert out_md.exists()
        assert "# ChronoGraph Forensic Investigation Report" in out_md.read_text(encoding="utf-8")

    def test_cli_compare_modes(self) -> None:
        res = cli.compare_modes(
            "Who had Temp_Admin_Role on prod-db-01 on 2025-10-08T21:00:00Z?",
            top_k=5,
        )
        assert "baseline" in res and "chronograph" in res
        assert "DOC-004" in res["chronograph"]["citations"]

    def test_cli_verify_and_stats_exit_codes(self) -> None:
        assert cli.main(["stats"]) == 0
        assert cli.main(["verify"]) == 0

    def test_cli_json_flags(self, capsys) -> None:
        import json as _json

        assert cli.main(["path", "bastion-02", "185.220.101.42", "--json"]) == 0
        out = capsys.readouterr().out
        parsed = _json.loads(out)
        assert isinstance(parsed, list) and len(parsed) >= 2

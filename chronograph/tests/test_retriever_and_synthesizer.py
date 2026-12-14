"""End-to-end tests for HybridTemporalRetriever, ForensicSynthesizer, and report export."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_generator import generate_breach_dataset
from src.graph_store import TemporalGraphStore
from src.retriever import HybridTemporalRetriever
from src.schemas import QueryIntent
from src.synthesizer import CITATION_RE, ForensicSynthesizer, export_forensic_markdown
from src.temporal_extractor import TemporalExtractor
from src.vector_store import ChronoVectorStore


@pytest.fixture(scope="module")
def hybrid_stack(tmp_path_factory: pytest.TempPathFactory):
    base = tmp_path_factory.mktemp("cg_stack")
    docs = generate_breach_dataset()
    g_store = TemporalGraphStore(graph_dir=base / "graph")
    v_store = ChronoVectorStore(
        persist_dir=base / "chroma",
        collection_name="test_chronograph_evidence",
        use_gemini_embeddings=False,
    )
    extractor = TemporalExtractor(use_llm=False)
    for doc in docs:
        g_store.add_extraction(extractor.extract(doc), save=False)
    g_store.save()
    v_store.ingest_documents(docs)

    retriever = HybridTemporalRetriever(g_store, v_store)
    synthesizer = ForensicSynthesizer(use_llm=False)
    return retriever, synthesizer, {d.source_id: d.timestamp for d in docs}


class TestHybridRetrieverAndSynthesizer:
    def test_point_in_time_query_identifies_bob_not_alice(self, hybrid_stack) -> None:
        retriever, synthesizer, doc_ts = hybrid_stack
        q = "Who had Temp_Admin_Role on prod-db-01 on 2025-10-08T21:00:00Z?"
        ret = retriever.retrieve_chronograph(q, top_k=6)
        assert ret.query_plan.intent == QueryIntent.POINT_IN_TIME
        assert any(e.source_id == "DOC-004" for e in ret.evidence)

        ans = synthesizer.synthesize(q, ret)
        assert "bob.martinez" in ans.answer.lower()
        assert "DOC-004" in ans.citations
        for sid, ts in CITATION_RE.findall(ans.answer):
            assert doc_ts[sid] == ts

    def test_multi_hop_causal_chain_retrieval(self, hybrid_stack) -> None:
        retriever, synthesizer, _ = hybrid_stack
        q = "How did EMAIL-401 lead to attacker VPN login on vpn-gateway-eu?"
        ret = retriever.retrieve_chronograph(q, top_k=8)
        assert ret.query_plan.intent == QueryIntent.MULTI_HOP_CAUSAL
        sids = {e.source_id for e in ret.evidence}
        assert {"DOC-006", "DOC-007", "DOC-008"}.issubset(sids)

        ans = synthesizer.synthesize(q, ret)
        assert len(ans.citations) >= 3

    def test_baseline_vector_mode_returns_vector_channel(self, hybrid_stack) -> None:
        retriever, _, _ = hybrid_stack
        ret = retriever.retrieve_baseline_vector("firewall rule FW-442 exfiltration", top_k=4)
        assert len(ret.evidence) == 4
        assert all(e.channel == "vector" for e in ret.evidence)

    def test_export_forensic_markdown_contains_sections_and_citations(self, hybrid_stack) -> None:
        retriever, synthesizer, _ = hybrid_stack
        q = "Was firewall rule FW-442 active on 2025-10-08T22:47:00Z?"
        ret = retriever.retrieve_chronograph(q, top_k=6)
        ans = synthesizer.synthesize(q, ret)

        md = export_forensic_markdown(ans)
        assert "# ChronoGraph Forensic Investigation Report" in md
        assert "## Retrieved Evidence Artifacts" in md
        assert "DOC-011" in md

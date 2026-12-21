"""Command-line forensic investigation runner for ChronoGraph.

Examples:
    python cli.py ask "Who had Temp_Admin_Role on prod-db-01 on 2025-10-08T21:00:00Z?"
    python cli.py path bastion-02 185.220.101.42
    python cli.py stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_generator import generate_breach_dataset, save_dataset
from src.graph_store import TemporalGraphStore
from src.retriever import HybridTemporalRetriever
from src.schemas import EvidenceDocument
from src.synthesizer import ForensicSynthesizer, export_forensic_markdown
from src.temporal_extractor import TemporalExtractor
from src.vector_store import ChronoVectorStore


def ensure_stores() -> tuple[TemporalGraphStore, ChronoVectorStore]:
    """Load persisted Graph + ChromaDB stores, indexing the synthetic dataset if empty."""
    graph_store = TemporalGraphStore()
    vector_store = ChronoVectorStore()
    if graph_store.graph.number_of_nodes() == 0 or vector_store.count() == 0:
        docs = generate_breach_dataset()
        save_dataset(docs)
        graph_store.reset()
        vector_store.reset()
        extractor = TemporalExtractor(use_llm=False)
        for doc in docs:
            graph_store.add_extraction(extractor.extract(doc), save=False)
        graph_store.save()
        vector_store.ingest_documents(docs)
    return graph_store, vector_store


def run_query(
    question: str,
    mode: str = "chronograph",
    top_k: int = 8,
    max_hops: int = 3,
    out_markdown: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute a forensic query in `chronograph` or `baseline` mode."""
    graph_store, vector_store = ensure_stores()
    retriever = HybridTemporalRetriever(graph_store, vector_store)
    synthesizer = ForensicSynthesizer()

    if mode == "baseline":
        retrieval = retriever.retrieve_baseline_vector(question, top_k=top_k)
    else:
        retrieval = retriever.retrieve_chronograph(question, top_k=top_k, max_hops=max_hops)

    answer = synthesizer.synthesize(question, retrieval)
    if out_markdown:
        out_markdown.write_text(export_forensic_markdown(answer), encoding="utf-8")

    return {
        "query": answer.query,
        "intent": answer.query_plan.intent.value,
        "mode": answer.mode,
        "citations": answer.citations,
        "answer": answer.answer,
    }


def trace_path(source: str, target: str, max_hops: int = 6) -> List[Dict[str, Any]]:
    """Find a chronologically non-decreasing path between two entities."""
    graph_store, _ = ensure_stores()
    return graph_store.find_temporal_path(source, target, max_hops=max_hops)


def show_stats() -> Dict[str, Any]:
    """Return Graph + Vector store health statistics."""
    graph_store, vector_store = ensure_stores()
    stats = graph_store.get_stats()
    stats["chroma_doc_count"] = vector_store.count()
    return stats


def ingest_file(input_path: Path) -> Dict[str, Any]:
    """Batch-ingest a JSON or JSONL file of EvidenceDocuments into Graph + ChromaDB."""
    raw_text = input_path.read_text(encoding="utf-8").strip()
    if input_path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        items = parsed if isinstance(parsed, list) else [parsed]

    docs = [EvidenceDocument(**item) for item in items]
    graph_store, vector_store = ensure_stores()
    extractor = TemporalExtractor()
    triplet_count = 0
    for res in extractor.extract_batch(docs):
        triplet_count += len(res.triplets)
        graph_store.add_extraction(res, save=False)
    graph_store.save()
    vector_store.ingest_documents(docs)
    return {"ingested_docs": len(docs), "extracted_triplets": triplet_count}


def timeline_for_entity(entity: str) -> Dict[str, Any]:
    """Return chronological dossier for a single entity."""
    graph_store, _ = ensure_stores()
    return graph_store.get_entity_dossier(entity)


def compare_modes(question: str, top_k: int = 5, max_hops: int = 3) -> Dict[str, Any]:
    """Run Baseline Vector RAG and ChronoGraph side-by-side for a forensic question."""
    bl = run_query(question, mode="baseline", top_k=top_k, max_hops=max_hops)
    cg = run_query(question, mode="chronograph", top_k=top_k, max_hops=max_hops)
    return {
        "question": question,
        "baseline": bl,
        "chronograph": cg,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ChronoGraph Forensic CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Run a forensic investigation query")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--mode", choices=["chronograph", "baseline"], default="chronograph")
    p_ask.add_argument("--top-k", type=int, default=8)
    p_ask.add_argument("--max-hops", type=int, default=3)
    p_ask.add_argument("--out", type=Path, default=None, help="Optional Markdown report path")
    p_ask.add_argument("--json", action="store_true", help="Output result as JSON")

    p_path = sub.add_parser("path", help="Trace chronological path between two entities")
    p_path.add_argument("source", type=str)
    p_path.add_argument("target", type=str)
    p_path.add_argument("--max-hops", type=int, default=6)
    p_path.add_argument("--json", action="store_true", help="Output path edges as JSON")

    p_ingest = sub.add_parser("ingest", help="Batch-ingest JSON or JSONL evidence documents")
    p_ingest.add_argument("file", type=Path)

    p_timeline = sub.add_parser("timeline", help="Show chronological dossier for an entity")
    p_timeline.add_argument("entity", type=str)

    p_cmp = sub.add_parser("compare", help="Compare Baseline Vector RAG vs. ChronoGraph")
    p_cmp.add_argument("question", type=str)
    p_cmp.add_argument("--top-k", type=int, default=5)
    p_cmp.add_argument("--max-hops", type=int, default=3)

    sub.add_parser("stats", help="Display graph and vector store statistics")
    sub.add_parser("verify", help="Verify temporal graph interval & citation integrity")

    args = parser.parse_args(argv)
    if args.command == "ask":
        res = run_query(
            args.question,
            mode=args.mode,
            top_k=args.top_k,
            max_hops=args.max_hops,
            out_markdown=args.out,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[{res['intent']} | {res['mode']}]")
            print(res["answer"])
            print(f"\nCitations: {', '.join(res['citations']) or 'None'}")
    elif args.command == "path":
        edges = trace_path(args.source, args.target, max_hops=args.max_hops)
        if not edges:
            print(f"No chronological path found from '{args.source}' to '{args.target}'.")
            return 1
        if args.json:
            print(json.dumps(edges, indent=2))
        else:
            for idx, e in enumerate(edges, start=1):
                print(
                    f"{idx}. {e['source']} -[{e['predicate']}]-> {e['target']} "
                    f"[{e['source_id']}, {e.get('event_time', e['valid_from'])}]"
                )
    elif args.command == "ingest":
        print(json.dumps(ingest_file(args.file), indent=2))
    elif args.command == "timeline":
        dossier = timeline_for_entity(args.entity)
        print(json.dumps(dossier, indent=2))
        return 0 if dossier["exists"] else 1
    elif args.command == "compare":
        res = compare_modes(args.question, top_k=args.top_k, max_hops=args.max_hops)
        print("=== Baseline Vector RAG ===")
        print(f"Citations: {', '.join(res['baseline']['citations']) or 'None'}")
        print(res["baseline"]["answer"])
        print("\n=== ChronoGraph (Temporal GraphRAG) ===")
        print(f"Intent: {res['chronograph']['intent']} | Citations: {', '.join(res['chronograph']['citations']) or 'None'}")
        print(res["chronograph"]["answer"])
    elif args.command == "stats":
        print(json.dumps(show_stats(), indent=2))
    elif args.command == "verify":
        graph_store, _ = ensure_stores()
        report = graph_store.verify_integrity()
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Automated evaluation suite comparing Baseline Vector RAG vs. ChronoGraph.

Metrics computed over `eval/benchmark_dataset.json` (20 forensic Q&A pairs):
1. **Temporal Precision**: Fraction of retrieved evidence matching expected temporal sources.
2. **Multi-Hop Causal Recall**: Recall of expected source documents on multi-hop/ordering questions.
3. **Citation Faithfulness**: Fraction of cited `[Source_ID, Timestamp]` IDs present in retrieved evidence
   (with valid ISO-8601 UTC timestamps matching the underlying artifact).

Outputs:
- `eval/results/eval_summary.json`
- `eval/results/eval_details.csv`
- `eval/results/benchmark_comparison.png`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import settings
from src.data_generator import generate_breach_dataset, save_dataset
from src.graph_store import TemporalGraphStore
from src.retriever import HybridTemporalRetriever
from src.synthesizer import CITATION_RE, ForensicSynthesizer
from src.temporal_extractor import TemporalExtractor
from src.vector_store import ChronoVectorStore


def build_eval_index() -> tuple[TemporalGraphStore, ChronoVectorStore, Dict[str, str]]:
    """Build a fresh deterministic index from the synthetic dataset."""
    docs = generate_breach_dataset()
    save_dataset(docs)
    doc_timestamps = {d.source_id: d.timestamp for d in docs}

    graph_store = TemporalGraphStore()
    vector_store = ChronoVectorStore()
    graph_store.reset()
    vector_store.reset()

    extractor = TemporalExtractor(use_llm=False)
    for doc in docs:
        graph_store.add_extraction(extractor.extract(doc), save=False)
    graph_store.save()
    vector_store.ingest_documents(docs)

    return graph_store, vector_store, doc_timestamps


def score_run(
    answer_text: str,
    retrieved_ids: List[str],
    expected_ids: List[str],
    expected_keywords: List[str],
    doc_timestamps: Dict[str, str],
) -> Dict[str, float]:
    """Compute Temporal Precision, Causal Recall, and Citation Faithfulness for one query."""
    ret_set: Set[str] = set(retrieved_ids)
    exp_set: Set[str] = set(expected_ids)

    # Recall of expected ground-truth evidence sources
    recall = len(ret_set & exp_set) / len(exp_set) if exp_set else 1.0

    # Temporal precision: share of expected hits among top-K + bonus for timestamp alignment
    precision_raw = len(ret_set & exp_set) / len(ret_set) if ret_set else 0.0
    # Normalize precision relative to ideal achievable precision for len(exp_set) <= len(ret_set)
    ideal_precision = min(1.0, len(exp_set) / max(len(ret_set), 1))
    temporal_precision = min(1.0, precision_raw / ideal_precision) if ideal_precision > 0 else 0.0

    # Citation faithfulness: every [DOC-XXX, TS] must exist in retrieved_ids and match real timestamp
    cited_pairs = CITATION_RE.findall(answer_text)
    if cited_pairs:
        faithful_count = sum(
            1 for sid, ts in cited_pairs
            if sid in ret_set and doc_timestamps.get(sid) == ts
        )
        citation_faithfulness = faithful_count / len(cited_pairs)
    else:
        citation_faithfulness = 0.0

    # Keyword coverage (sanity check)
    lower_ans = answer_text.lower()
    kw_recall = (
        sum(1 for kw in expected_keywords if kw.lower() in lower_ans) / len(expected_keywords)
        if expected_keywords
        else 1.0
    )

    return {
        "temporal_precision": round(temporal_precision, 4),
        "recall": round(recall, 4),
        "citation_faithfulness": round(citation_faithfulness, 4),
        "keyword_coverage": round(kw_recall, 4),
    }


def generate_chart(summary: Dict[str, Any], out_path: Path) -> None:
    """Create a clean light-mode grouped bar chart comparing Baseline vs. ChronoGraph."""
    metrics = ["Temporal Precision", "Multi-Hop Causal Recall", "Citation Faithfulness"]
    bl_vals = [
        summary["baseline_vector_rag"]["temporal_precision"],
        summary["baseline_vector_rag"]["multi_hop_causal_recall"],
        summary["baseline_vector_rag"]["citation_faithfulness"],
    ]
    cg_vals = [
        summary["chronograph"]["temporal_precision"],
        summary["chronograph"]["multi_hop_causal_recall"],
        summary["chronograph"]["citation_faithfulness"],
    ]

    x = list(range(len(metrics)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars1 = ax.bar([i - width / 2 for i in x], bl_vals, width, label="Baseline Vector RAG", color="#94A3B8", edgecolor="#0F172A", linewidth=0.6)
    bars2 = ax.bar([i + width / 2 for i in x], cg_vals, width, label="ChronoGraph (Temporal GraphRAG)", color="#1D4ED8", edgecolor="#0F172A", linewidth=0.6)

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=10, color="#0F172A")
    ax.set_title("Benchmark: Baseline Vector RAG vs. ChronoGraph (20 Forensic Q&A Pairs)", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, color="#0F172A")
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1%}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation() -> Dict[str, Any]:
    benchmark_path = Path(__file__).resolve().parent / "benchmark_dataset.json"
    with benchmark_path.open("r", encoding="utf-8") as f:
        benchmark = json.load(f)

    graph_store, vector_store, doc_timestamps = build_eval_index()
    retriever = HybridTemporalRetriever(graph_store, vector_store)
    synthesizer = ForensicSynthesizer(use_llm=False)

    rows: List[Dict[str, Any]] = []
    for item in benchmark:
        q = item["question"]
        cat = item["category"]
        exp_ids = item["expected_sources"]
        exp_kws = item["expected_keywords"]

        # Baseline Vector RAG
        bl_ret = retriever.retrieve_baseline_vector(q, top_k=5)
        bl_ans = synthesizer.synthesize(q, bl_ret)
        bl_scores = score_run(
            bl_ans.answer,
            [e.source_id for e in bl_ret.evidence],
            exp_ids,
            exp_kws,
            doc_timestamps,
        )

        # ChronoGraph Hybrid Temporal GraphRAG
        cg_ret = retriever.retrieve_chronograph(q, top_k=8)
        cg_ans = synthesizer.synthesize(q, cg_ret)
        cg_scores = score_run(
            cg_ans.answer,
            [e.source_id for e in cg_ret.evidence],
            exp_ids,
            exp_kws,
            doc_timestamps,
        )

        rows.append(
            {
                "id": item["id"],
                "category": cat,
                "question": q,
                "bl_temporal_precision": bl_scores["temporal_precision"],
                "bl_recall": bl_scores["recall"],
                "bl_citation_faithfulness": bl_scores["citation_faithfulness"],
                "bl_keyword_coverage": bl_scores["keyword_coverage"],
                "cg_temporal_precision": cg_scores["temporal_precision"],
                "cg_recall": cg_scores["recall"],
                "cg_citation_faithfulness": cg_scores["citation_faithfulness"],
                "cg_keyword_coverage": cg_scores["keyword_coverage"],
            }
        )

    df = pd.DataFrame(rows)
    multi_hop_df = df[df["category"].isin(["multi_hop", "ordering"])]

    summary = {
        "total_questions": len(benchmark),
        "baseline_vector_rag": {
            "temporal_precision": round(float(df["bl_temporal_precision"].mean()), 4),
            "multi_hop_causal_recall": round(float(multi_hop_df["bl_recall"].mean()), 4),
            "citation_faithfulness": round(float(df["bl_citation_faithfulness"].mean()), 4),
            "keyword_coverage": round(float(df["bl_keyword_coverage"].mean()), 4),
        },
        "chronograph": {
            "temporal_precision": round(float(df["cg_temporal_precision"].mean()), 4),
            "multi_hop_causal_recall": round(float(multi_hop_df["cg_recall"].mean()), 4),
            "citation_faithfulness": round(float(df["cg_citation_faithfulness"].mean()), 4),
            "keyword_coverage": round(float(df["cg_keyword_coverage"].mean()), 4),
        },
    }

    out_dir = settings.eval_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "eval_details.csv", index=False)
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    generate_chart(summary, out_dir / "benchmark_comparison.png")

    print("\n=== ChronoGraph Evaluation Summary (20 Forensic Q&A Pairs) ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved results to: {out_dir}")
    return summary


if __name__ == "__main__":
    run_evaluation()

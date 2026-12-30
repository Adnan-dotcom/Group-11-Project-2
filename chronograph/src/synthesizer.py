"""Forensic answer synthesizer with mandatory `[Source_ID, Timestamp]` citations.

Uses `google-genai` `gemini-2.5-pro` when `GEMINI_API_KEY` is configured, and falls
back cleanly to an evidence-grounded deterministic synthesizer in local-mock mode.
"""

from __future__ import annotations

import re
from typing import List, Optional

from src.config import settings
from src.memory import ConversationMemory
from src.schemas import ForensicAnswer, QueryIntent, RetrievalResult

CITATION_RE = re.compile(r"\[(DOC-\d+),\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\]")


def extract_citations(text: str) -> List[str]:
    """Extract unique `source_id`s from `[DOC-XXX, ISO_TIMESTAMP]` citations."""
    seen: List[str] = []
    for sid, _ in CITATION_RE.findall(text):
        if sid not in seen:
            seen.append(sid)
    return seen


class ForensicSynthesizer:
    """Synthesizes grounded forensic answers from retrieval results."""

    def __init__(self, use_llm: Optional[bool] = None) -> None:
        self.use_llm = settings.has_gemini_key if use_llm is None else (use_llm and settings.has_gemini_key)
        self._client = None
        if self.use_llm:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=settings.gemini_api_key)
            except Exception:
                self.use_llm = False
                self._client = None

    def synthesize(
        self,
        query: str,
        retrieval: RetrievalResult,
        memory: Optional[ConversationMemory] = None,
    ) -> ForensicAnswer:
        if self.use_llm and self._client is not None:
            try:
                answer_text = self._synthesize_with_gemini(query, retrieval, memory=memory)
                mode = "live-gemini-2.5-pro"
            except Exception:
                answer_text = self._synthesize_deterministic(query, retrieval, memory=memory)
                mode = "local-mock (fallback)"
        else:
            answer_text = self._synthesize_deterministic(query, retrieval, memory=memory)
            mode = "local-mock"

        citations = extract_citations(answer_text)
        return ForensicAnswer(
            query=query,
            answer=answer_text,
            citations=citations,
            query_plan=retrieval.query_plan,
            retrieved_evidence=retrieval.evidence,
            subgraph_edges=retrieval.subgraph_edges,
            subgraph_nodes=retrieval.subgraph_nodes,
            timeline_events=retrieval.timeline_events,
            mode=mode,
            confidence_note=(
                f"Grounded in {len(citations)} cited evidence artifacts and "
                f"{len(retrieval.subgraph_edges)} temporal graph edges."
            ),
        )

    def _synthesize_with_gemini(
        self,
        query: str,
        retrieval: RetrievalResult,
        memory: Optional[ConversationMemory] = None,
    ) -> str:
        history_block = memory.format_history_for_prompt(limit=4) if memory and len(memory) > 0 else ""
        history_section = (
            f"\nPrior Conversation Context (use only to resolve follow-up references; "
            f"cite facts strictly from Retrieved Evidence below):\n{history_block}\n"
            if history_block
            else ""
        )
        evidence_block = "\n\n".join(
            f"- {e.source_id} ({e.timestamp}) [{e.source_type} | channel={e.channel}]: "
            f"{e.title}\n  {e.content}"
            for e in retrieval.evidence
        )
        edge_block = "\n".join(
            f"- ({e['source']}) -[{e['predicate']} | valid_from={e['valid_from']}, "
            f"valid_to={e.get('valid_to') or 'open'}]-> ({e['target']}) "
            f"[{e['source_id']}, {e.get('event_time', e['valid_from'])}]"
            for e in retrieval.subgraph_edges[:25]
        )
        prompt = f"""You are a senior digital forensics investigator using ChronoGraph Temporal GraphRAG.
Answer the investigator's question strictly using the evidence and temporal graph facts below.

CRITICAL RULES:
1. Every factual claim MUST include an inline citation formatted exactly as `[Source_ID, Timestamp]`
   (e.g. `[DOC-015, 2025-10-08T22:47:00Z]`).
2. Explicitly respect state validity intervals (`valid_from`, `valid_to`). If a role, key, or rule
   was revoked or expired at the time asked about, say so clearly.
3. Preserve strict chronological ordering when describing multi-hop attack chains.
4. Do NOT fabricate facts absent from the evidence.

Question: {query}
Detected Intent: {retrieval.query_plan.intent.value}
Temporal Window: point_in_time={retrieval.query_plan.point_in_time}, start={retrieval.query_plan.start_time}, end={retrieval.query_plan.end_time}
{history_section}
Temporal Graph Facts:
{edge_block or "None"}

Retrieved Evidence Artifacts:
{evidence_block or "None"}
"""
        resp = self._client.models.generate_content(
            model=settings.gemini_pro_model,
            contents=prompt,
        )
        return resp.text.strip()

    def _synthesize_deterministic(
        self,
        query: str,
        retrieval: RetrievalResult,
        memory: Optional[ConversationMemory] = None,
    ) -> str:
        """Evidence-grounded forensic summary with strict `[Source_ID, Timestamp]` citations."""
        plan = retrieval.query_plan
        ev = sorted(retrieval.evidence, key=lambda x: x.timestamp)
        ev_map = {item.source_id: item.timestamp for item in ev}
        # Only cite graph edges whose source_id is grounded in retrieved evidence
        edges = [e for e in retrieval.subgraph_edges if e.get("source_id") in ev_map]

        if not ev:
            return (
                "No relevant forensic evidence was retrieved within the specified temporal constraints. "
                "Try widening the time window or adjusting entity filters."
            )

        lines: List[str] = []
        if memory is not None and len(memory) > 0:
            active_ents = memory.get_active_entities(limit=4)
            ent_note = f" (active entities: {', '.join(f'`{e}`' for e in active_ents)})" if active_ents else ""
            lines.append(f"_Follow-up context: continuing from {len(memory)} prior turn(s){ent_note}._\n")

        if plan.intent == QueryIntent.POINT_IN_TIME and plan.point_in_time:
            lines.append(f"### Point-in-Time Forensic Assessment (`{plan.point_in_time}`)")
            state_edges = [e for e in edges if e.get("is_state")]
            if state_edges:
                lines.append("\n**Active Validity Windows & States:**")
                for e in state_edges[:8]:
                    vt = e.get("valid_to") or "open-ended"
                    ev_ts = ev_map[e["source_id"]]
                    lines.append(
                        f"- `{e['source']}` **{e['predicate']}** `{e['target']}` "
                        f"(valid `{e['valid_from']}` → `{vt}`) [{e['source_id']}, {ev_ts}]"
                    )
            lines.append("\n**Supporting Evidence Artifacts:**")
            for item in ev[:6]:
                lines.append(f"- **{item.title}**: {item.content} [{item.source_id}, {item.timestamp}]")

        elif plan.intent == QueryIntent.MULTI_HOP_CAUSAL:
            lines.append("### Multi-Hop Causal Chain Reconstruction")
            lines.append(
                "\nOrdered chronologically using Temporal Graph traversal and hybrid evidence retrieval:\n"
            )
            for idx, item in enumerate(ev[:8], start=1):
                lines.append(
                    f"{idx}. **`{item.timestamp}`** — **{item.title}**: {item.content} "
                    f"[{item.source_id}, {item.timestamp}]"
                )
            if edges:
                lines.append("\n**Verified Graph Transitions:**")
                for e in edges[:10]:
                    ev_ts = ev_map[e["source_id"]]
                    lines.append(
                        f"- `{e['source']}` —`{e['predicate']}`→ `{e['target']}` "
                        f"[{e['source_id']}, {ev_ts}]"
                    )

        elif plan.intent == QueryIntent.TEMPORAL_ORDERING:
            lines.append("### Chronological Event Ordering")
            lines.append("\nEvents ordered strictly by normalized UTC timestamp:\n")
            for idx, item in enumerate(ev[:8], start=1):
                lines.append(
                    f"{idx}. **`{item.timestamp}`** — {item.title}: {item.content} "
                    f"[{item.source_id}, {item.timestamp}]"
                )

        elif plan.intent == QueryIntent.STATE_DURATION:
            lines.append("### State Validity Window Analysis")
            state_edges = [e for e in edges if e.get("is_state")]
            if state_edges:
                for e in state_edges[:8]:
                    vt = e.get("valid_to") or "still active"
                    ev_ts = ev_map[e["source_id"]]
                    lines.append(
                        f"- `{e['source']}` **{e['predicate']}** `{e['target']}` — "
                        f"valid from `{e['valid_from']}` to `{vt}` [{e['source_id']}, {ev_ts}]"
                    )
            lines.append("\n**Corroborating Records:**")
            for item in ev[:6]:
                lines.append(f"- {item.title}: {item.content} [{item.source_id}, {item.timestamp}]")

        else:
            lines.append("### Forensic Investigation Summary")
            lines.append("")
            for item in ev[:6]:
                lines.append(
                    f"- **{item.title}** (`{item.source_type}`): {item.content} "
                    f"[{item.source_id}, {item.timestamp}]"
                )

        return "\n".join(lines)


def export_forensic_markdown(ans: ForensicAnswer) -> str:
    """Format a `ForensicAnswer` into a portable Markdown incident dossier."""
    lines = [
        "# ChronoGraph Forensic Investigation Report",
        "",
        f"**Query:** {ans.query}",
        f"**Intent:** `{ans.query_plan.intent.value}`",
        f"**Execution Mode:** `{ans.mode}`",
        f"**Citations:** {', '.join(ans.citations) if ans.citations else 'None'}",
        "",
        "---",
        "",
        ans.answer,
        "",
        "---",
        "",
        "## Retrieved Evidence Artifacts",
        "",
    ]
    for ev in ans.retrieved_evidence:
        lines.append(
            f"- **{ev.source_id}** (`{ev.timestamp}`, `{ev.source_type}`, "
            f"channel=`{ev.channel}`, score=`{ev.score}`): **{ev.title}** — {ev.content}"
        )
    if ans.subgraph_edges:
        lines.extend(["", "## Temporal Graph Transitions", ""])
        for edge in ans.subgraph_edges:
            vt = edge.get("valid_to") or "open"
            lines.append(
                f"- `{edge['source']}` —`{edge['predicate']}`→ `{edge['target']}` "
                f"(valid `{edge['valid_from']}` → `{vt}`, source `{edge['source_id']}`)"
            )
    return "\n".join(lines)

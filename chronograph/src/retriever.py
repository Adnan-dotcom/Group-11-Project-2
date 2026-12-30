"""Query decomposer and Hybrid Temporal Graph + Vector Retriever."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from src.config import settings
from src.graph_store import TemporalGraphStore
from src.memory import ConversationMemory
from src.schemas import (
    QueryIntent,
    QueryPlan,
    RetrievalResult,
    RetrievedEvidence,
    format_iso_utc,
)
from src.vector_store import ChronoVectorStore

ENTITY_ALIASES: Dict[str, str] = {
    "alice": "alice.chen",
    "alice chen": "alice.chen",
    "bob": "bob.martinez",
    "bob martinez": "bob.martinez",
    "eve": "eve.vance",
    "eve vance": "eve.vance",
    "marcus": "marcus.reid",
    "marcus reid": "marcus.reid",
    "david": "david.kim",
    "david kim": "david.kim",
    "priya": "priya.nair",
    "priya nair": "priya.nair",
    "lead sre": "lead_sre",
    "lead_sre": "lead_sre",
    "temp admin": "temp_admin_role",
    "temp_admin_role": "temp_admin_role",
    "read only auditor": "read_only_auditor",
    "read_only_auditor": "read_only_auditor",
    "prod db 01": "prod-db-01",
    "prod-db-01": "prod-db-01",
    "prod db 02": "prod-db-02",
    "prod-db-02": "prod-db-02",
    "staging api": "staging-api-01",
    "staging-api-01": "staging-api-01",
    "bastion": "bastion-02",
    "bastion-02": "bastion-02",
    "vpn": "vpn-gateway-eu",
    "vpn-gateway-eu": "vpn-gateway-eu",
    "finance vault": "s3://acme-finance-vault",
    "acme-finance-vault": "s3://acme-finance-vault",
    "s3://acme-finance-vault": "s3://acme-finance-vault",
    "deploy bot": "svc-deploy-bot",
    "svc-deploy-bot": "svc-deploy-bot",
}

MONTH_MAP = {
    "oct": 10,
    "october": 10,
    "sep": 9,
    "september": 9,
    "nov": 11,
    "november": 11,
}


def _extract_dates_from_query(query: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse explicit ISO timestamps or 'Oct 8' style dates from a natural-language query.

    Returns `(point_in_time, start_time, end_time)`.
    """
    iso_matches = re.findall(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?Z?)\b", query)
    normalized_isos: List[str] = []
    for raw in iso_matches:
        ts = raw if raw.endswith("Z") else f"{raw}Z"
        if len(ts) == 17:  # YYYY-MM-DDTHH:MMZ
            ts = ts[:-1] + ":00Z"
        normalized_isos.append(ts)

    if len(normalized_isos) >= 2:
        s, e = sorted(normalized_isos[:2])
        return None, s, e
    if len(normalized_isos) == 1:
        lower = query.lower()
        if any(k in lower for k in ["between", "from", "during", "window"]):
            return None, normalized_isos[0], None
        return normalized_isos[0], None, None

    # Date-only ISO: YYYY-MM-DD
    date_matches = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", query)
    if len(date_matches) >= 2:
        d0, d1 = sorted(date_matches[:2])
        return None, f"{d0}T00:00:00Z", f"{d1}T23:59:59Z"
    if len(date_matches) == 1:
        d = date_matches[0]
        lower = query.lower()
        if any(k in lower for k in ["at ", "on ", "as of", "during"]):
            return f"{d}T12:00:00Z", f"{d}T00:00:00Z", f"{d}T23:59:59Z"
        return None, f"{d}T00:00:00Z", f"{d}T23:59:59Z"

    # Natural month/day: e.g. "Oct 8" or "October 8, 2025"
    nat_matches = re.findall(
        r"\b(oct(?:ober)?|sep(?:tember)?|nov(?:ember)?)\s+(\d{1,2})(?:,?\s*(\d{4}))?\b",
        query.lower(),
    )
    if nat_matches:
        parsed_days: List[datetime] = []
        for mon_str, day_str, yr_str in nat_matches:
            year = int(yr_str) if yr_str else 2025
            month = MONTH_MAP[mon_str]
            day = int(day_str)
            parsed_days.append(datetime(year, month, day, tzinfo=timezone.utc))
        if len(parsed_days) >= 2:
            d0, d1 = sorted(parsed_days[:2])
            return (
                None,
                format_iso_utc(d0.replace(hour=0, minute=0, second=0)),
                format_iso_utc(d1.replace(hour=23, minute=59, second=59)),
            )
        d = parsed_days[0]
        return (
            format_iso_utc(d.replace(hour=22, minute=0, second=0)),
            format_iso_utc(d.replace(hour=0, minute=0, second=0)),
            format_iso_utc(d.replace(hour=23, minute=59, second=59)),
        )

    return None, None, None


_FOLLOW_UP_RE = re.compile(
    r"\b(it|its|that|those|this|they|them|their|he|she|him|her|"
    r"then|next|also|same|after that|before that|above|earlier|"
    r"who approved|who else|why did that|what happened next|follow[- ]?up)\b",
    re.IGNORECASE,
)


def _looks_like_follow_up(query: str) -> bool:
    """Return True when a query appears to reference entities or timing from earlier turns."""
    return bool(_FOLLOW_UP_RE.search(query))


def _apply_follow_up_context(plan: QueryPlan, memory: Optional[ConversationMemory]) -> Tuple[QueryPlan, List[str]]:
    """Enrich a `QueryPlan` with active entities and temporal bounds from prior turns.

    Returns `(updated_plan, inherited_entities)`.
    """
    if memory is None or len(memory) == 0:
        return plan, []

    is_follow_up = _looks_like_follow_up(plan.original_query)
    inherited_entities: List[str] = []
    inherited_temporal: List[str] = []

    if is_follow_up or not plan.entities:
        for ent in memory.get_active_entities(limit=4):
            if ent not in plan.entities:
                plan.entities.append(ent)
                inherited_entities.append(ent)

    has_temporal = bool(plan.point_in_time or plan.start_time or plan.end_time)
    if is_follow_up and not has_temporal:
        prev_time = memory.get_last_temporal_context()
        for field in ("point_in_time", "start_time", "end_time"):
            val = prev_time.get(field)
            if val:
                setattr(plan, field, val)
                inherited_temporal.append(f"{field}={val}")

    if inherited_entities or inherited_temporal:
        notes: List[str] = []
        if inherited_entities:
            notes.append(f"inherited_entities={inherited_entities}")
        if inherited_temporal:
            notes.append(f"inherited_temporal=[{', '.join(inherited_temporal)}]")
        suffix = f" Follow-up context applied: {'; '.join(notes)}."
        plan.reasoning = (plan.reasoning + suffix).strip()

    return plan, inherited_entities


class QueryDecomposer:
    """Decomposes forensic questions into structured temporal `QueryPlan`s."""

    def __init__(self, known_entities: Optional[List[str]] = None) -> None:
        self.known_entities = [e.lower() for e in (known_entities or [])]
        self._client = None
        if settings.has_gemini_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=settings.gemini_api_key)
            except Exception:
                self._client = None

    def decompose(self, query: str, memory: Optional[ConversationMemory] = None) -> QueryPlan:
        if self._client is not None:
            try:
                plan = self._decompose_with_gemini(query)
                plan, _ = _apply_follow_up_context(plan, memory)
                return plan
            except Exception:
                pass
        plan = self._decompose_heuristic(query)
        plan, _ = _apply_follow_up_context(plan, memory)
        return plan

    def _decompose_heuristic(self, query: str) -> QueryPlan:
        lower = query.lower()

        # Intent classification
        if any(
            k in lower
            for k in ["how did", "chain", "path", "pivot", "trace", "root cause", "lead to", "connected", "reach"]
        ):
            intent = QueryIntent.MULTI_HOP_CAUSAL
            max_hops = 4
        elif any(k in lower for k in ["order", "before", "after", "first", "sequence", "timeline", "chronolog", "when did"]):
            intent = QueryIntent.TEMPORAL_ORDERING
            max_hops = 3
        elif any(k in lower for k in ["how long", "window", "duration", "valid from", "expire", "rotated", "active period"]):
            intent = QueryIntent.STATE_DURATION
            max_hops = 2
        elif any(
            k in lower
            for k in ["at the time", "as of", "who had", "was ", "did ", "active on", "valid on", "role on", "enabled on"]
        ):
            intent = QueryIntent.POINT_IN_TIME
            max_hops = 2
        else:
            intent = QueryIntent.GENERAL_FORENSIC
            max_hops = 3

        # Entity matching against known graph nodes + aliases
        found_entities: List[str] = []
        for alias, canonical in ENTITY_ALIASES.items():
            if alias in lower and canonical not in found_entities:
                found_entities.append(canonical)
        for ent in self.known_entities:
            if len(ent) >= 3 and ent in lower and ent not in found_entities:
                found_entities.append(ent)

        # Regex capture for IPs, tickets, rules, keys, alerts
        for ip in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", lower):
            if ip not in found_entities:
                found_entities.append(ip)
        for code in re.findall(r"\b(?:fw|sec|email|alert|key)-[a-z0-9]+\b", lower):
            if code not in found_entities:
                found_entities.append(code)

        pit, start_t, end_t = _extract_dates_from_query(query)
        keywords = [
            w for w in re.findall(r"[a-z0-9_.-]{3,}", lower)
            if w not in {"the", "and", "was", "were", "that", "what", "who", "when", "how", "did", "from", "with", "during", "have", "had"}
        ]

        return QueryPlan(
            original_query=query,
            intent=intent,
            entities=found_entities,
            start_time=start_t,
            end_time=end_t,
            point_in_time=pit,
            max_hops=max_hops,
            keywords=keywords[:10],
            reasoning=(
                f"Detected intent={intent.value}, entities={found_entities or ['none']}, "
                f"point_in_time={pit}, window=[{start_t}, {end_t}]."
            ),
        )

    def _decompose_with_gemini(self, query: str) -> QueryPlan:
        prompt = f"""Decompose this enterprise forensic investigation question into a JSON temporal query plan.
Known entities: {self.known_entities[:40]}
Question: {query}

Return ONLY valid JSON:
{{
  "intent": "point_in_time|temporal_ordering|multi_hop_causal|state_duration|general_forensic",
  "entities": ["lowercase_entity_id"],
  "start_time": "YYYY-MM-DDTHH:MM:SSZ or null",
  "end_time": "YYYY-MM-DDTHH:MM:SSZ or null",
  "point_in_time": "YYYY-MM-DDTHH:MM:SSZ or null",
  "max_hops": 3,
  "keywords": ["kw1"],
  "reasoning": "brief explanation"
}}
"""
        resp = self._client.models.generate_content(
            model=settings.gemini_flash_model,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        raw = json.loads(resp.text)
        raw["original_query"] = query
        return QueryPlan(**raw)


class HybridTemporalRetriever:
    """Combines Temporal Knowledge Graph traversal with ChromaDB vector search."""

    def __init__(
        self,
        graph_store: TemporalGraphStore,
        vector_store: ChronoVectorStore,
    ) -> None:
        self.graph_store = graph_store
        self.vector_store = vector_store
        self.decomposer = QueryDecomposer(
            known_entities=[n["id"] for n in self.graph_store.get_all_nodes()]
        )

    def refresh_entities(self) -> None:
        self.decomposer.known_entities = [n["id"] for n in self.graph_store.get_all_nodes()]

    def retrieve_baseline_vector(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Standard Vector RAG baseline: pure semantic similarity, NO temporal graph."""
        plan = QueryPlan(
            original_query=query,
            intent=QueryIntent.GENERAL_FORENSIC,
            reasoning="Baseline Vector RAG (no temporal filtering or graph traversal).",
        )
        vec_hits = self.vector_store.search(query=query, top_k=top_k)
        evidence = [
            RetrievedEvidence(
                source_id=h["source_id"],
                timestamp=h["timestamp"],
                title=h["title"],
                content=h["content"],
                source_type=h["source_type"],
                score=h["score"],
                channel="vector",
            )
            for h in vec_hits
        ]
        return RetrievalResult(query_plan=plan, evidence=evidence)

    def retrieve_chronograph(
        self,
        query: str,
        top_k: int = 8,
        override_start: Optional[str] = None,
        override_end: Optional[str] = None,
        max_hops: Optional[int] = None,
        memory: Optional[ConversationMemory] = None,
    ) -> RetrievalResult:
        """Hybrid Temporal GraphRAG retrieval with RRF fusion and chronological sorting."""
        plan = self.decomposer.decompose(query, memory=memory)
        if override_start:
            plan.start_time = override_start
        if override_end:
            plan.end_time = override_end
        if max_hops:
            plan.max_hops = max_hops

        # Expand vector search text lightly when resolving referential follow-ups
        vector_query = query
        if memory is not None and len(memory) > 0 and _looks_like_follow_up(query) and plan.entities:
            lower_q = query.lower()
            extra_terms = [e for e in plan.entities if e not in lower_q]
            if extra_terms:
                vector_query = f"{query} {' '.join(extra_terms[:4])}"

        # 1. Graph retrieval branch
        subgraph_nodes: List[Dict[str, Any]] = []
        subgraph_edges: List[Dict[str, Any]] = []

        if plan.intent == QueryIntent.POINT_IN_TIME and plan.point_in_time:
            if plan.entities:
                for ent in plan.entities:
                    subgraph_edges.extend(
                        self.graph_store.query_point_in_time(plan.point_in_time, entity=ent)
                    )
            else:
                subgraph_edges = self.graph_store.query_point_in_time(plan.point_in_time)

            # Also grab contextual state edges for mentioned entities
            if plan.entities:
                nodes_bfs, edges_bfs = self.graph_store.traverse_causal_chain(
                    plan.entities,
                    max_hops=1,
                    start_time=plan.start_time,
                    end_time=plan.end_time,
                )
                seen_k = {(e["source"], e["target"], e.get("predicate"), e.get("source_id")) for e in subgraph_edges}
                for e in edges_bfs:
                    sig = (e["source"], e["target"], e.get("predicate"), e.get("source_id"))
                    if sig not in seen_k:
                        subgraph_edges.append(e)
                        seen_k.add(sig)
                subgraph_nodes = nodes_bfs

        elif plan.intent == QueryIntent.MULTI_HOP_CAUSAL and len(plan.entities) >= 2:
            # Try direct chronological path first, then expand with BFS
            path_edges = self.graph_store.find_temporal_path(
                plan.entities[0], plan.entities[-1], max_hops=max(plan.max_hops, 6)
            )
            nodes_bfs, edges_bfs = self.graph_store.traverse_causal_chain(
                plan.entities,
                max_hops=plan.max_hops,
                start_time=plan.start_time,
                end_time=plan.end_time,
            )
            subgraph_nodes = nodes_bfs
            seen_k: Set[Tuple[Any, ...]] = set()
            for e in path_edges + edges_bfs:
                sig = (e["source"], e["target"], e.get("predicate"), e.get("source_id"))
                if sig not in seen_k:
                    subgraph_edges.append(e)
                    seen_k.add(sig)

        elif plan.entities:
            subgraph_nodes, subgraph_edges = self.graph_store.traverse_causal_chain(
                plan.entities,
                max_hops=plan.max_hops,
                start_time=plan.start_time,
                end_time=plan.end_time,
            )
        else:
            subgraph_edges = self.graph_store.query_time_window(
                start_time=plan.start_time,
                end_time=plan.end_time,
            )

        # Build node list if populated only via point-in-time/window queries
        if not subgraph_nodes and subgraph_edges:
            node_ids = sorted({e["source"] for e in subgraph_edges} | {e["target"] for e in subgraph_edges})
            all_nodes_map = {n["id"]: n for n in self.graph_store.get_all_nodes()}
            subgraph_nodes = [all_nodes_map[nid] for nid in node_ids if nid in all_nodes_map]

        # 2. Vector retrieval branch (temporally filtered when window is specified)
        vec_hits = self.vector_store.search(
            query=vector_query,
            top_k=top_k,
            start_time=plan.start_time if plan.intent != QueryIntent.STATE_DURATION else None,
            end_time=plan.end_time if plan.intent != QueryIntent.STATE_DURATION else None,
        )
        # Soft fallback if strict time filter returns fewer than 2 hits
        if len(vec_hits) < 2 and (plan.start_time or plan.end_time):
            vec_hits = self.vector_store.search(query=vector_query, top_k=top_k)

        # 3. Map graph edges by source_id
        edges_by_source: Dict[str, List[Dict[str, Any]]] = {}
        for edge in subgraph_edges:
            sid = edge.get("source_id", "")
            if sid:
                edges_by_source.setdefault(sid, []).append(edge)

        # Rank graph sources by number of matched edges + temporal relevance
        graph_ranked_ids = sorted(
            edges_by_source.keys(),
            key=lambda sid: (len(edges_by_source[sid]), sid),
            reverse=True,
        )

        # 4. Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        channels: Dict[str, Set[str]] = {}
        k_rrf = 60.0

        for rank, sid in enumerate(graph_ranked_ids):
            rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.35 / (k_rrf + rank + 1)
            channels.setdefault(sid, set()).add("graph")

        vec_map: Dict[str, Dict[str, Any]] = {}
        for rank, hit in enumerate(vec_hits):
            sid = hit["source_id"]
            vec_map[sid] = hit
            rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)
            channels.setdefault(sid, set()).add("vector")

        fused_ids = sorted(rrf_scores.keys(), key=lambda s: rrf_scores[s], reverse=True)[:top_k]

        # Backfill docs found only via graph traversal
        missing_ids = [sid for sid in fused_ids if sid not in vec_map]
        if missing_ids:
            for item in self.vector_store.get_by_ids(missing_ids):
                vec_map[item["source_id"]] = item

        evidence: List[RetrievedEvidence] = []
        for sid in fused_ids:
            doc = vec_map.get(sid)
            if not doc:
                continue
            ch_set = channels.get(sid, {"hybrid"})
            channel_label = "hybrid" if len(ch_set) == 2 else next(iter(ch_set))
            evidence.append(
                RetrievedEvidence(
                    source_id=sid,
                    timestamp=doc["timestamp"],
                    title=doc["title"],
                    content=doc["content"],
                    source_type=doc["source_type"],
                    score=round(rrf_scores[sid] * 50.0, 4),
                    channel=channel_label,
                    matched_triplets=edges_by_source.get(sid, []),
                )
            )

        # Build chronological timeline events from retrieved evidence
        timeline_events = sorted(
            [
                {
                    "source_id": e.source_id,
                    "timestamp": e.timestamp,
                    "title": e.title,
                    "source_type": e.source_type,
                    "channel": e.channel,
                    "triplets_count": len(e.matched_triplets),
                }
                for e in evidence
            ],
            key=lambda item: item["timestamp"],
        )

        # Sort subgraph edges chronologically as well
        subgraph_edges.sort(key=lambda e: e.get("event_time") or e.get("valid_from", ""))

        return RetrievalResult(
            query_plan=plan,
            evidence=evidence,
            subgraph_edges=subgraph_edges,
            subgraph_nodes=subgraph_nodes,
            timeline_events=timeline_events,
        )

"""Temporal Knowledge Graph store.

Default backend: NetworkX `MultiDiGraph` with persistent JSON & GraphML serialization
under `data/graph/` so ChronoGraph runs out-of-the-box with zero external infrastructure.

Optional backend: Neo4j adapter (`GRAPH_BACKEND=neo4j` in `.env`).
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from src.config import settings
from src.schemas import ExtractionResult, TemporalTriplet, parse_iso_utc
from src.temporal_extractor import interval_overlaps, is_valid_at


class TemporalGraphStore:
    """NetworkX-backed Temporal Knowledge Graph with persistent JSON + GraphML storage."""

    def __init__(self, graph_dir: Optional[Path] = None) -> None:
        self.graph_dir = Path(graph_dir) if graph_dir else settings.graph_dir
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.graph_dir / "temporal_graph.json"
        self.graphml_path = self.graph_dir / "temporal_graph.graphml"
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.events: List[Dict[str, Any]] = []
        self._neo4j_adapter: Optional[Neo4jGraphAdapter] = None

        if settings.graph_backend == "neo4j":
            try:
                self._neo4j_adapter = Neo4jGraphAdapter()
            except Exception:
                self._neo4j_adapter = None

        self.load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist graph to both JSON (lossless) and GraphML (interoperable)."""
        payload = {
            "nodes": [
                {"id": n, **attrs}
                for n, attrs in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, "key": str(k), **attrs}
                for u, v, k, attrs in self.graph.edges(keys=True, data=True)
            ],
            "events": self.events,
        }
        with self.json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        # Write GraphML copy with scalar-safe attributes
        safe_g = nx.MultiDiGraph()
        for n, attrs in self.graph.nodes(data=True):
            safe_g.add_node(n, **{k: str(v) for k, v in attrs.items()})
        for u, v, k, attrs in self.graph.edges(keys=True, data=True):
            safe_g.add_edge(u, v, key=str(k), **{ak: str(av) for ak, av in attrs.items()})
        nx.write_graphml(safe_g, self.graphml_path)

    def load(self) -> None:
        """Load persisted graph from JSON if available."""
        if not self.json_path.exists():
            return
        with self.json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        self.graph = nx.MultiDiGraph()
        for node in payload.get("nodes", []):
            nid = node.pop("id")
            self.graph.add_node(nid, **node)
        for edge in payload.get("edges", []):
            src = edge.pop("source")
            dst = edge.pop("target")
            key = edge.pop("key", None)
            self.graph.add_edge(src, dst, key=key, **edge)
        self.events = payload.get("events", [])

    def reset(self) -> None:
        """Clear graph memory and remove persisted files."""
        self.graph = nx.MultiDiGraph()
        self.events = []
        if self.json_path.exists():
            self.json_path.unlink()
        if self.graphml_path.exists():
            self.graphml_path.unlink()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_triplet(self, triplet: TemporalTriplet) -> None:
        """Insert a TemporalTriplet into the graph (idempotent edge key)."""
        s = triplet.subject.lower()
        o = triplet.obj.lower()

        if not self.graph.has_node(s):
            self.graph.add_node(s, label=s, entity_type=triplet.subject_type.value)
        if not self.graph.has_node(o):
            self.graph.add_node(o, label=o, entity_type=triplet.object_type.value)

        edge_key = f"{triplet.source_id}:{triplet.predicate}:{triplet.valid_from}"
        self.graph.add_edge(s, o, key=edge_key, **triplet.to_storage_dict())

        if self._neo4j_adapter is not None:
            self._neo4j_adapter.upsert_triplet(triplet)

    def add_extraction(self, result: ExtractionResult, save: bool = False) -> None:
        """Add all triplets and events from an ExtractionResult."""
        for triplet in result.triplets:
            self.add_triplet(triplet)
        for evt in result.events:
            if not any(e["event_id"] == evt.event_id for e in self.events):
                self.events.append(evt.model_dump())
        if save:
            self.save()

    # ------------------------------------------------------------------
    # Temporal queries
    # ------------------------------------------------------------------

    def query_point_in_time(
        self,
        point_in_time: str,
        entity: Optional[str] = None,
        predicate: Optional[str] = None,
        states_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return all edges valid at an exact ISO-8601 UTC timestamp."""
        target = entity.lower() if entity else None
        pred = predicate.upper() if predicate else None
        matches: List[Dict[str, Any]] = []

        for u, v, _, attrs in self.graph.edges(keys=True, data=True):
            if target and u != target and v != target:
                continue
            if pred and attrs.get("predicate") != pred:
                continue
            if states_only and not attrs.get("is_state", False):
                continue
            if is_valid_at(attrs.get("valid_from", ""), attrs.get("valid_to") or None, point_in_time):
                matches.append({"source": u, "target": v, **attrs})

        matches.sort(key=lambda e: e.get("valid_from", ""))
        return matches

    def query_time_window(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        entity: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return all edges whose validity interval overlaps `[start_time, end_time]`."""
        target = entity.lower() if entity else None
        matches: List[Dict[str, Any]] = []

        for u, v, _, attrs in self.graph.edges(keys=True, data=True):
            if target and u != target and v != target:
                continue
            if interval_overlaps(
                attrs.get("valid_from", ""),
                attrs.get("valid_to") or None,
                start_time,
                end_time,
            ):
                matches.append({"source": u, "target": v, **attrs})

        matches.sort(key=lambda e: e.get("event_time") or e.get("valid_from", ""))
        return matches

    def traverse_causal_chain(
        self,
        seed_entities: List[str],
        max_hops: int = 3,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """BFS multi-hop traversal from seed entities with optional time-window filtering.

        Returns `(nodes, edges)` ordered chronologically.
        """
        visited_nodes: Set[str] = set()
        seen_edge_ids: Set[str] = set()
        collected_edges: List[Dict[str, Any]] = []
        queue: deque[Tuple[str, int]] = deque()

        for ent in seed_entities:
            e_norm = ent.lower()
            if self.graph.has_node(e_norm) and e_norm not in visited_nodes:
                visited_nodes.add(e_norm)
                queue.append((e_norm, 0))

        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue

            # Explore outgoing and incoming edges
            incident = list(self.graph.out_edges(current, keys=True, data=True)) + list(
                self.graph.in_edges(current, keys=True, data=True)
            )
            for u, v, k, attrs in incident:
                if not interval_overlaps(
                    attrs.get("valid_from", ""),
                    attrs.get("valid_to") or None,
                    start_time,
                    end_time,
                ):
                    continue
                edge_id = f"{u}|{v}|{k}"
                if edge_id not in seen_edge_ids:
                    seen_edge_ids.add(edge_id)
                    collected_edges.append({"source": u, "target": v, **attrs})
                neighbor = v if u == current else u
                if neighbor not in visited_nodes:
                    visited_nodes.add(neighbor)
                    queue.append((neighbor, depth + 1))

        collected_edges.sort(key=lambda e: e.get("event_time") or e.get("valid_from", ""))
        nodes = [
            {"id": n, **self.graph.nodes[n]}
            for n in sorted(visited_nodes)
            if self.graph.has_node(n)
        ]
        return nodes, collected_edges

    def find_temporal_path(
        self,
        source_entity: str,
        target_entity: str,
        max_hops: int = 6,
    ) -> List[Dict[str, Any]]:
        """Find a chronologically non-decreasing path between two entities."""
        src = source_entity.lower()
        dst = target_entity.lower()
        if not self.graph.has_node(src) or not self.graph.has_node(dst):
            return []

        # Queue holds (current_node, last_edge_ts, path_edges)
        queue: deque[Tuple[str, Optional[Any], List[Dict[str, Any]]]] = deque([(src, None, [])])

        while queue:
            curr, last_dt, path = queue.popleft()
            if len(path) >= max_hops:
                continue

            for u, v, _, attrs in self.graph.out_edges(curr, keys=True, data=True):
                edge_dt = parse_iso_utc(attrs.get("event_time") or attrs.get("valid_from"))
                if edge_dt is None:
                    continue
                # Enforce chronological causality: allow state edges that overlap or forward events
                is_state = bool(attrs.get("is_state", False))
                if last_dt is not None and not is_state and edge_dt < last_dt:
                    continue
                if any(p["target"] == v for p in path) or v == src:
                    continue

                edge_dict = {"source": u, "target": v, **attrs}
                new_path = path + [edge_dict]
                if v == dst:
                    return new_path
                next_dt = edge_dt if (last_dt is None or (not is_state and edge_dt > last_dt)) else last_dt
                queue.append((v, next_dt, new_path))

        return []

    def get_entity_timeline(self, entity: str) -> List[Dict[str, Any]]:
        """Return all chronological edges touching `entity`."""
        return self.query_time_window(entity=entity)

    def get_entity_dossier(self, entity: str) -> Dict[str, Any]:
        """Return a structured chronological dossier (states, events, neighbors) for `entity`."""
        norm = entity.lower()
        node_attrs = dict(self.graph.nodes[norm]) if self.graph.has_node(norm) else {}
        edges = self.get_entity_timeline(norm)
        states = [e for e in edges if e.get("is_state")]
        events = [e for e in edges if not e.get("is_state")]
        neighbors = sorted(
            {
                e["target"] if e["source"] == norm else e["source"]
                for e in edges
            }
        )
        return {
            "entity": norm,
            "exists": self.graph.has_node(norm),
            "entity_type": node_attrs.get("entity_type", "UNKNOWN"),
            "state_windows": states,
            "point_events": events,
            "neighbors": neighbors,
            "total_edges": len(edges),
        }

    def get_all_nodes(self) -> List[Dict[str, Any]]:
        return [{"id": n, **attrs} for n, attrs in self.graph.nodes(data=True)]

    def get_all_edges(self) -> List[Dict[str, Any]]:
        edges = [
            {"source": u, "target": v, **attrs}
            for u, v, _, attrs in self.graph.edges(keys=True, data=True)
        ]
        edges.sort(key=lambda e: e.get("event_time") or e.get("valid_from", ""))
        return edges

    def get_stats(self) -> Dict[str, Any]:
        return {
            "backend": "neo4j+networkx" if self._neo4j_adapter else "networkx",
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "event_count": len(self.events),
            "json_path": str(self.json_path),
            "graphml_path": str(self.graphml_path),
        }

    def verify_integrity(self) -> Dict[str, Any]:
        """Validate temporal metadata and interval consistency across all edges."""
        invalid_edges: List[Dict[str, Any]] = []
        state_edges = 0
        for u, v, _, attrs in self.graph.edges(keys=True, data=True):
            vf_raw = attrs.get("valid_from", "")
            vt_raw = attrs.get("valid_to", "")
            sid = attrs.get("source_id", "")
            if attrs.get("is_state"):
                state_edges += 1
            try:
                vf_dt = parse_iso_utc(vf_raw)
                vt_dt = parse_iso_utc(vt_raw) if vt_raw else None
            except ValueError:
                vf_dt = None
                vt_dt = None
            if vf_dt is None or not sid or (vt_dt is not None and vt_dt < vf_dt):
                invalid_edges.append(
                    {"source": u, "target": v, "source_id": sid, "valid_from": vf_raw, "valid_to": vt_raw}
                )
        return {
            "ok": len(invalid_edges) == 0,
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "state_edge_count": state_edges,
            "invalid_edge_count": len(invalid_edges),
            "invalid_edges": invalid_edges,
        }


class Neo4jGraphAdapter:
    """Optional Neo4j persistence adapter enabled via GRAPH_BACKEND=neo4j."""

    def __init__(self) -> None:
        from neo4j import GraphDatabase  # type: ignore

        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        self._database = settings.neo4j_database

    def close(self) -> None:
        self._driver.close()

    def upsert_triplet(self, triplet: TemporalTriplet) -> None:
        cypher = (
            "MERGE (s:Entity {id: $subject}) "
            "SET s.entity_type = $subject_type "
            "MERGE (o:Entity {id: $object}) "
            "SET o.entity_type = $object_type "
            "MERGE (s)-[r:TEMPORAL_REL {source_id: $source_id, predicate: $predicate, valid_from: $valid_from}]->(o) "
            "SET r.valid_to = $valid_to, r.event_time = $event_time, "
            "    r.description = $description, r.is_state = $is_state, r.confidence = $confidence"
        )
        with self._driver.session(database=self._database) as session:
            session.run(cypher, **triplet.to_storage_dict())

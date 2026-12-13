"""ChromaDB persistent vector store with optional Gemini `text-embedding-004`.

When `GEMINI_API_KEY` is unavailable, falls back to a deterministic local hashed
bag-of-tokens + character-ngram embedding so ChromaDB semantic search runs fully
offline with zero model downloads.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from src.config import settings
from src.schemas import EvidenceDocument, parse_iso_utc

_TOKEN_RE = re.compile(r"[a-z0-9_.:/-]+")


def _local_deterministic_embedding(text: str, dim: int = 256) -> List[float]:
    """Produce an L2-normalized deterministic embedding vector for offline mode."""
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign

        # Add character 3-gram features for partial/fuzzy entity matches
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                gram = tok[i : i + 3]
                gh = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).hexdigest(), 16)
                gidx = gh % dim
                vec[gidx] += 0.35

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _gemini_embed_batch(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings using Google GenAI `text-embedding-004`."""
    from google import genai  # type: ignore

    client = genai.Client(api_key=settings.gemini_api_key)
    embeddings: List[List[float]] = []
    for text in texts:
        resp = client.models.embed_content(
            model=settings.gemini_embedding_model,
            contents=text,
        )
        embeddings.append(list(resp.embeddings[0].values))
    return embeddings


class ChronoVectorStore:
    """Persistent ChromaDB wrapper supporting metadata & timestamp range filtering."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        use_gemini_embeddings: Optional[bool] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir else settings.chroma_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection_name
        self.use_gemini = (
            settings.has_gemini_key
            if use_gemini_embeddings is None
            else (use_gemini_embeddings and settings.has_gemini_key)
        )
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if self.use_gemini:
            try:
                return _gemini_embed_batch(texts)
            except Exception:
                pass
        return [_local_deterministic_embedding(t) for t in texts]

    def reset(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def ingest_documents(self, docs: List[EvidenceDocument]) -> int:
        """Upsert EvidenceDocuments into ChromaDB with rich temporal metadata."""
        if not docs:
            return 0

        ids = [d.source_id for d in docs]
        texts = [f"{d.title}\n{d.content}" for d in docs]
        embeddings = self._embed(texts)
        metadatas: List[Dict[str, Any]] = []

        for d in docs:
            dt = parse_iso_utc(d.timestamp)
            epoch_ts = float(dt.timestamp()) if dt else 0.0
            meta: Dict[str, Any] = {
                "source_id": d.source_id,
                "source_type": d.source_type.value,
                "timestamp": d.timestamp,
                "epoch_ts": epoch_ts,
                "title": d.title,
                "author": d.author,
            }
            if d.metadata.get("valid_from"):
                meta["valid_from"] = str(d.metadata["valid_from"])
            if d.metadata.get("valid_to"):
                meta["valid_to"] = str(d.metadata["valid_to"])
            metadatas.append(meta)

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(docs)

    def search(
        self,
        query: str,
        top_k: int = 8,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        source_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic search with optional Chroma metadata filters."""
        total = self.collection.count()
        if total == 0:
            return []

        where_clauses: List[Dict[str, Any]] = []
        if source_type:
            where_clauses.append({"source_type": source_type})
        if start_time:
            sdt = parse_iso_utc(start_time)
            if sdt:
                where_clauses.append({"epoch_ts": {"$gte": float(sdt.timestamp())}})
        if end_time:
            edt = parse_iso_utc(end_time)
            if edt:
                where_clauses.append({"epoch_ts": {"$lte": float(edt.timestamp())}})

        where: Optional[Dict[str, Any]] = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        query_embedding = self._embed([query])[0]
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self.collection.query(**kwargs)
        results: List[Dict[str, Any]] = []
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        for sid, text, meta, dist in zip(ids, docs, metas, dists):
            sim_score = max(0.0, round(1.0 - float(dist), 4))
            parts = text.split("\n", 1)
            title = meta.get("title") or parts[0]
            content = parts[1] if len(parts) > 1 else text
            results.append(
                {
                    "source_id": sid,
                    "timestamp": meta.get("timestamp", ""),
                    "title": title,
                    "content": content,
                    "source_type": meta.get("source_type", "unknown"),
                    "score": sim_score,
                    "metadata": meta,
                }
            )
        return results

    def get_by_ids(self, source_ids: List[str]) -> List[Dict[str, Any]]:
        """Fetch specific documents from ChromaDB by their `source_id`."""
        if not source_ids:
            return []
        unique_ids = list(dict.fromkeys(source_ids))
        raw = self.collection.get(ids=unique_ids, include=["documents", "metadatas"])
        items: List[Dict[str, Any]] = []
        for sid, text, meta in zip(
            raw.get("ids", []),
            raw.get("documents", []),
            raw.get("metadatas", []),
        ):
            parts = text.split("\n", 1)
            items.append(
                {
                    "source_id": sid,
                    "timestamp": meta.get("timestamp", ""),
                    "title": meta.get("title") or parts[0],
                    "content": parts[1] if len(parts) > 1 else text,
                    "source_type": meta.get("source_type", "unknown"),
                    "score": 0.9,
                    "metadata": meta,
                }
            )
        return items

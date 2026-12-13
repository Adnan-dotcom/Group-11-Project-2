"""Central configuration for ChronoGraph.

Loads environment variables from `.env` (if present), resolves storage paths,
exposes model identifiers, and defines the high-contrast light-mode UI theme.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_relative: str) -> Path:
    raw = os.getenv(env_key, default_relative)
    p = Path(raw)
    if not p.is_absolute():
        p = BASE_DIR / p
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class Settings:
    """Application settings resolved from environment variables."""

    # LLM / Embedding configuration
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_flash_model: str = os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash")
    gemini_pro_model: str = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-pro")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")

    # Graph backend
    graph_backend: str = os.getenv("GRAPH_BACKEND", "networkx").strip().lower()
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "password")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = _resolve_path("DATA_DIR", "data")
    graph_dir: Path = _resolve_path("GRAPH_DIR", "data/graph")
    chroma_dir: Path = _resolve_path("CHROMA_DIR", "data/chroma")
    raw_data_dir: Path = _resolve_path("RAW_DATA_DIR", "data/raw")
    eval_output_dir: Path = _resolve_path("EVAL_OUTPUT_DIR", "eval/results")

    # Retrieval defaults
    default_top_k_vector: int = 8
    default_max_hops: int = 3
    chroma_collection_name: str = "chronograph_evidence"

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a real-looking Gemini API key is configured."""
        return bool(self.gemini_api_key) and not self.gemini_api_key.startswith("your_")

    @property
    def llm_mode(self) -> str:
        """Active execution mode label."""
        return "live-gemini" if self.has_gemini_key else "local-mock"


settings = Settings()


# High-contrast light-mode UI theme constants for Streamlit & Plotly/PyVis
THEME: Dict[str, str] = {
    "bg_primary": "#FFFFFF",
    "bg_secondary": "#F4F6FA",
    "bg_card": "#FFFFFF",
    "border": "#D6DCE6",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "accent_primary": "#1D4ED8",      # Royal Cobalt
    "accent_secondary": "#0F766E",    # Deep Teal
    "accent_warning": "#B45309",      # Amber
    "accent_danger": "#B91C1C",       # Crimson
    "accent_info": "#4338CA",         # Indigo
    "grid_line": "#E2E8F0",
}

ENTITY_TYPE_COLORS: Dict[str, str] = {
    "USER": "#1D4ED8",         # Blue
    "ROLE": "#4338CA",         # Indigo
    "HOST": "#0F766E",         # Teal
    "SERVICE_ACCOUNT": "#6D28D9",  # Violet
    "CREDENTIAL": "#B45309",   # Amber
    "IP_ADDRESS": "#B91C1C",   # Crimson
    "RESOURCE": "#047857",     # Emerald
    "TICKET": "#475569",       # Slate
    "RULE": "#C2410C",         # Burnt Orange
    "ALERT": "#DC2626",        # Red
    "EMAIL": "#0369A1",        # Sky
    "EVENT": "#334155",        # Charcoal
}

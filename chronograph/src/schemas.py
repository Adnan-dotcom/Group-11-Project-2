"""Pydantic schemas for ChronoGraph temporal extraction, storage, and retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


def parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not ts:
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    """Format a datetime as a canonical UTC ISO-8601 string (YYYY-MM-DDTHH:MM:SSZ)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SourceType(str, Enum):
    IAM_LOG = "iam_log"
    VPN_LOG = "vpn_log"
    CLOUDTRAIL = "cloudtrail"
    EDR_ALERT = "edr_alert"
    FIREWALL_LOG = "firewall_log"
    SLACK_MESSAGE = "slack_message"
    EMAIL_LOG = "email_log"
    JIRA_TICKET = "jira_ticket"
    INCIDENT_NOTE = "incident_note"


class EntityType(str, Enum):
    USER = "USER"
    ROLE = "ROLE"
    HOST = "HOST"
    SERVICE_ACCOUNT = "SERVICE_ACCOUNT"
    CREDENTIAL = "CREDENTIAL"
    IP_ADDRESS = "IP_ADDRESS"
    RESOURCE = "RESOURCE"
    TICKET = "TICKET"
    RULE = "RULE"
    ALERT = "ALERT"
    EMAIL = "EMAIL"
    EVENT = "EVENT"


class QueryIntent(str, Enum):
    POINT_IN_TIME = "point_in_time"
    TEMPORAL_ORDERING = "temporal_ordering"
    MULTI_HOP_CAUSAL = "multi_hop_causal"
    STATE_DURATION = "state_duration"
    GENERAL_FORENSIC = "general_forensic"


class EvidenceDocument(BaseModel):
    """A raw enterprise forensic artifact (log entry, Slack message, ticket, etc.)."""

    source_id: str = Field(..., description="Unique citation identifier, e.g. DOC-001")
    source_type: SourceType
    timestamp: str = Field(..., description="Document event/creation ISO-8601 UTC timestamp")
    author: str = Field(default="system")
    title: str = Field(...)
    content: str = Field(...)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        dt = parse_iso_utc(v)
        if dt is None:
            raise ValueError("timestamp cannot be empty")
        return format_iso_utc(dt)


class TemporalTriplet(BaseModel):
    """A directed, temporally-scoped relationship extracted from evidence."""

    subject: str = Field(..., description="Source entity ID (normalized lowercase)")
    subject_type: EntityType = Field(default=EntityType.EVENT)
    predicate: str = Field(..., description="UPPER_SNAKE_CASE relationship label")
    obj: str = Field(..., alias="object", description="Target entity ID (normalized lowercase)")
    object_type: EntityType = Field(default=EntityType.EVENT)
    valid_from: str = Field(..., description="ISO-8601 UTC timestamp when fact became true")
    valid_to: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp when fact ceased to be true (None = still valid / instantaneous)",
    )
    event_time: str = Field(..., description="ISO-8601 UTC timestamp of the underlying observation")
    source_id: str = Field(..., description="Evidence citation ID")
    description: str = Field(default="", description="Short factual summary of this edge")
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    is_state: bool = Field(
        default=False,
        description="True for ongoing state/validity intervals (roles, rules, keys); False for point events",
    )

    model_config = {"populate_by_name": True}

    @field_validator("valid_from", "event_time")
    @classmethod
    def normalize_required_ts(cls, v: str) -> str:
        dt = parse_iso_utc(v)
        if dt is None:
            raise ValueError("Timestamp cannot be empty")
        return format_iso_utc(dt)

    @field_validator("valid_to")
    @classmethod
    def normalize_optional_ts(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        dt = parse_iso_utc(v)
        return format_iso_utc(dt) if dt else None

    @field_validator("predicate")
    @classmethod
    def normalize_predicate(cls, v: str) -> str:
        return v.strip().upper().replace(" ", "_").replace("-", "_")

    def to_storage_dict(self) -> Dict[str, Any]:
        """Serialize with `object` key for clean JSON / GraphML compatibility."""
        return {
            "subject": self.subject,
            "subject_type": self.subject_type.value,
            "predicate": self.predicate,
            "object": self.obj,
            "object_type": self.object_type.value,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to or "",
            "event_time": self.event_time,
            "source_id": self.source_id,
            "description": self.description,
            "confidence": self.confidence,
            "is_state": self.is_state,
        }


class ForensicEvent(BaseModel):
    """Chronological event record extracted from an evidence document."""

    event_id: str
    source_id: str
    timestamp: str
    summary: str
    actors: List[str] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)
    severity: str = Field(default="INFO")


class ExtractionResult(BaseModel):
    """Structured extraction output produced for a single EvidenceDocument."""

    source_id: str
    triplets: List[TemporalTriplet] = Field(default_factory=list)
    events: List[ForensicEvent] = Field(default_factory=list)
    normalized_notes: List[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """Structured temporal query plan generated by the query decomposer."""

    original_query: str
    intent: QueryIntent = QueryIntent.GENERAL_FORENSIC
    entities: List[str] = Field(default_factory=list)
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    point_in_time: Optional[str] = None
    max_hops: int = Field(default=3, ge=1, le=5)
    keywords: List[str] = Field(default_factory=list)
    reasoning: str = ""


class RetrievedEvidence(BaseModel):
    """Unified evidence item returned by Hybrid Temporal GraphRAG or Baseline Vector RAG."""

    source_id: str
    timestamp: str
    title: str
    content: str
    source_type: str
    score: float = 0.0
    channel: str = "hybrid"  # "vector", "graph", or "hybrid"
    matched_triplets: List[Dict[str, Any]] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Output of a retrieval pass."""

    query_plan: QueryPlan
    evidence: List[RetrievedEvidence] = Field(default_factory=list)
    subgraph_edges: List[Dict[str, Any]] = Field(default_factory=list)
    subgraph_nodes: List[Dict[str, Any]] = Field(default_factory=list)
    timeline_events: List[Dict[str, Any]] = Field(default_factory=list)


class ForensicAnswer(BaseModel):
    """Synthesized forensic investigation answer with citations and verification metadata."""

    query: str
    answer: str
    citations: List[str] = Field(default_factory=list)
    query_plan: QueryPlan
    retrieved_evidence: List[RetrievedEvidence] = Field(default_factory=list)
    subgraph_edges: List[Dict[str, Any]] = Field(default_factory=list)
    subgraph_nodes: List[Dict[str, Any]] = Field(default_factory=list)
    timeline_events: List[Dict[str, Any]] = Field(default_factory=list)
    mode: str = "local-mock"
    confidence_note: str = ""

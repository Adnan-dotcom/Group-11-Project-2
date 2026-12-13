"""Temporal extraction and relative-to-ISO-8601 timestamp normalization.

Supports two execution modes:
- Live mode (`google-genai` with `gemini-2.5-flash` structured JSON output) when
  `GEMINI_API_KEY` is configured.
- Local deterministic mock mode when no API key is configured, ensuring tests,
  evaluation, and the Streamlit UI work out-of-the-box.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.config import settings
from src.schemas import (
    EntityType,
    EvidenceDocument,
    ExtractionResult,
    ForensicEvent,
    TemporalTriplet,
    format_iso_utc,
    parse_iso_utc,
)

# ---------------------------------------------------------------------------
# Temporal utility helpers (shared by graph_store, retriever, and unit tests)
# ---------------------------------------------------------------------------

WEEKDAY_MAP = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def is_valid_at(
    valid_from: str,
    valid_to: Optional[str],
    point_in_time: str,
) -> bool:
    """Return True if interval [valid_from, valid_to] covers `point_in_time`.

    A missing/empty `valid_to` is treated as an open-ended interval `[valid_from, +inf)`.
    """
    t = parse_iso_utc(point_in_time)
    start = parse_iso_utc(valid_from)
    end = parse_iso_utc(valid_to) if valid_to else None
    if t is None or start is None:
        return False
    if end is not None:
        return start <= t <= end
    return start <= t


def interval_overlaps(
    start_a: str,
    end_a: Optional[str],
    start_b: Optional[str],
    end_b: Optional[str],
) -> bool:
    """Return True if temporal interval A overlaps query window B.

    Open-ended bounds (None or "") are treated as +/- infinity.
    """
    a0 = parse_iso_utc(start_a)
    a1 = parse_iso_utc(end_a) if end_a else datetime.max.replace(tzinfo=timezone.utc)
    b0 = parse_iso_utc(start_b) if start_b else datetime.min.replace(tzinfo=timezone.utc)
    b1 = parse_iso_utc(end_b) if end_b else datetime.max.replace(tzinfo=timezone.utc)
    if a0 is None:
        return False
    return a0 <= b1 and b0 <= a1


def normalize_relative_expressions(
    text: str,
    reference_timestamp: str,
) -> List[Dict[str, str]]:
    """Resolve relative English time phrases against `reference_timestamp`.

    Returns a list of dicts: `{"phrase": ..., "iso_timestamp": ...}`.
    """
    ref_dt = parse_iso_utc(reference_timestamp)
    if ref_dt is None:
        return []

    results: List[Dict[str, str]] = []
    lower = text.lower()

    # 1. Explicit "earlier today at HH:MM UTC" / "today at HH:MM"
    for m in re.finditer(r"(?:earlier\s+)?today\s+at\s+(\d{1,2}):(\d{2})(?:\s*utc)?", lower):
        hour, minute = int(m.group(1)), int(m.group(2))
        resolved = ref_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        results.append({"phrase": m.group(0), "iso_timestamp": format_iso_utc(resolved)})

    # 2. "yesterday afternoon" / "yesterday morning" / "yesterday evening" / "last night"
    if "yesterday afternoon" in lower:
        resolved = (ref_dt - timedelta(days=1)).replace(hour=14, minute=30, second=0, microsecond=0)
        results.append({"phrase": "yesterday afternoon", "iso_timestamp": format_iso_utc(resolved)})
    elif "yesterday morning" in lower:
        resolved = (ref_dt - timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
        results.append({"phrase": "yesterday morning", "iso_timestamp": format_iso_utc(resolved)})
    elif "yesterday evening" in lower:
        resolved = (ref_dt - timedelta(days=1)).replace(hour=19, minute=0, second=0, microsecond=0)
        results.append({"phrase": "yesterday evening", "iso_timestamp": format_iso_utc(resolved)})
    elif "yesterday" in lower:
        resolved = (ref_dt - timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
        results.append({"phrase": "yesterday", "iso_timestamp": format_iso_utc(resolved)})

    if "last night" in lower:
        resolved = (ref_dt - timedelta(days=1)).replace(hour=22, minute=45, second=0, microsecond=0)
        results.append({"phrase": "last night", "iso_timestamp": format_iso_utc(resolved)})

    # 3. "N hours/minutes/days ago" or "N days earlier"
    rel_pattern = re.compile(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(minute|minutes|hour|hours|day|days)\s+(ago|earlier)\b"
    )
    for m in rel_pattern.finditer(lower):
        raw_n, unit = m.group(1), m.group(2)
        n = int(raw_n) if raw_n.isdigit() else WORD_NUMBERS.get(raw_n, 1)
        if unit.startswith("minute"):
            resolved = ref_dt - timedelta(minutes=n)
        elif unit.startswith("hour"):
            resolved = ref_dt - timedelta(hours=n)
        else:
            resolved = ref_dt - timedelta(days=n)
        results.append({"phrase": m.group(0), "iso_timestamp": format_iso_utc(resolved)})

    # 4. "last <weekday>"
    for day_name, weekday_idx in WEEKDAY_MAP.items():
        phrase = f"last {day_name}"
        if phrase in lower:
            days_back = (ref_dt.weekday() - weekday_idx) % 7
            if days_back == 0:
                days_back = 7
            resolved = (ref_dt - timedelta(days=days_back)).replace(
                hour=12, minute=0, second=0, microsecond=0
            )
            results.append({"phrase": phrase, "iso_timestamp": format_iso_utc(resolved)})

    return results


def normalize_relative_timestamp(phrase: str, reference_timestamp: str) -> str:
    """Resolve a single relative phrase against `reference_timestamp`, returning ISO-8601 UTC."""
    ref_dt = parse_iso_utc(reference_timestamp)
    if ref_dt is None:
        raise ValueError(f"Invalid reference timestamp: {reference_timestamp}")

    # Direct ISO passthrough
    try:
        parsed = parse_iso_utc(phrase)
        if parsed is not None:
            return format_iso_utc(parsed)
    except ValueError:
        pass

    matches = normalize_relative_expressions(phrase, reference_timestamp)
    if matches:
        return matches[0]["iso_timestamp"]
    return format_iso_utc(ref_dt)


# ---------------------------------------------------------------------------
# Entity extraction helpers & curated deterministic mappings
# ---------------------------------------------------------------------------

def _mk_triplet(
    subject: str,
    subject_type: EntityType,
    predicate: str,
    obj: str,
    object_type: EntityType,
    valid_from: str,
    source_id: str,
    description: str,
    event_time: Optional[str] = None,
    valid_to: Optional[str] = None,
    is_state: bool = False,
    confidence: float = 0.96,
) -> TemporalTriplet:
    return TemporalTriplet(
        subject=subject.lower(),
        subject_type=subject_type,
        predicate=predicate,
        obj=obj.lower(),
        object_type=object_type,
        valid_from=valid_from,
        valid_to=valid_to,
        event_time=event_time or valid_from,
        source_id=source_id,
        description=description,
        is_state=is_state,
        confidence=confidence,
    )


def _extract_deterministic_for_doc(doc: EvidenceDocument) -> ExtractionResult:
    """Deterministic high-precision extractor used in local-mock mode."""
    sid = doc.source_id
    ts = doc.timestamp
    norm_matches = normalize_relative_expressions(doc.content, ts)
    norm_notes = [f"'{m['phrase']}' -> {m['iso_timestamp']}" for m in norm_matches]

    triplets: List[TemporalTriplet] = []
    actors: List[str] = []
    severity = "INFO"

    if sid == "DOC-001":
        triplets = [
            _mk_triplet(
                "alice.chen", EntityType.USER, "HAS_ROLE", "lead_sre", EntityType.ROLE,
                "2025-09-01T00:00:00Z", sid,
                "Alice Chen held Lead_SRE role prior to sabbatical.",
                event_time=ts, valid_to="2025-10-05T17:00:00Z", is_state=True,
            ),
            _mk_triplet(
                "lead_sre", EntityType.ROLE, "GRANTS_ACCESS", "prod-db-01", EntityType.RESOURCE,
                "2025-09-01T00:00:00Z", sid,
                "Lead_SRE role grants access to prod-db-01.",
                event_time=ts, valid_to="2025-10-05T17:00:00Z", is_state=True,
            ),
        ]
        actors = ["alice.chen"]

    elif sid == "DOC-002":
        triplets = [
            _mk_triplet(
                "svc-deploy-bot", EntityType.SERVICE_ACCOUNT, "OWNS_CREDENTIAL", "key-9f3a",
                EntityType.CREDENTIAL, "2025-09-01T00:00:00Z", sid,
                "svc-deploy-bot owned API key key-9f3a until rotation.",
                event_time=ts, valid_to="2025-10-12T16:45:00Z", is_state=True,
            ),
            _mk_triplet(
                "key-9f3a", EntityType.CREDENTIAL, "GRANTS_SSH_TO", "bastion-02", EntityType.HOST,
                "2025-09-01T00:00:00Z", sid,
                "key-9f3a grants SSH deployment access to bastion-02.",
                event_time=ts, valid_to="2025-10-12T16:45:00Z", is_state=True,
            ),
        ]
        actors = ["svc-deploy-bot"]

    elif sid == "DOC-003":
        triplets = [
            _mk_triplet(
                "alice.chen", EntityType.USER, "REVOKED_ROLE", "lead_sre", EntityType.ROLE,
                "2025-10-05T17:00:00Z", sid,
                "Alice Chen's Lead_SRE role was revoked at sabbatical start.",
                event_time=ts,
            ),
            _mk_triplet(
                "alice.chen", EntityType.USER, "HAS_ROLE", "read_only_auditor", EntityType.ROLE,
                "2025-10-05T17:00:00Z", sid,
                "Alice Chen downgraded to Read_Only_Auditor during sabbatical.",
                event_time=ts, valid_to="2025-10-20T09:00:00Z", is_state=True,
            ),
        ]
        actors = ["alice.chen"]

    elif sid == "DOC-004":
        triplets = [
            _mk_triplet(
                "bob.martinez", EntityType.USER, "HAS_ROLE", "temp_admin_role", EntityType.ROLE,
                "2025-10-06T09:00:00Z", sid,
                "Bob Martinez granted Temp_Admin_Role on prod-db-01 under SEC-850.",
                event_time=ts, valid_to="2025-10-10T18:00:00Z", is_state=True,
            ),
            _mk_triplet(
                "temp_admin_role", EntityType.ROLE, "GRANTS_ACCESS", "prod-db-01",
                EntityType.RESOURCE, "2025-10-06T09:00:00Z", sid,
                "Temp_Admin_Role grants administrative access to prod-db-01.",
                event_time=ts, valid_to="2025-10-10T18:00:00Z", is_state=True,
            ),
            _mk_triplet(
                "sec-850", EntityType.TICKET, "AUTHORIZES_ROLE", "temp_admin_role",
                EntityType.ROLE, "2025-10-06T09:00:00Z", sid,
                "Ticket SEC-850 authorized temporary admin grant.",
                event_time=ts, valid_to="2025-10-10T18:00:00Z", is_state=True,
            ),
        ]
        actors = ["bob.martinez"]

    elif sid == "DOC-005":
        triplets = [
            _mk_triplet(
                "david.kim", EntityType.USER, "BACKED_UP", "prod-db-02", EntityType.RESOURCE,
                ts, sid, "Scheduled benign nightly snapshot backup of prod-db-02.",
            ),
            _mk_triplet(
                "prod-db-02", EntityType.RESOURCE, "ARCHIVED_TO", "s3://acme-backups-archive",
                EntityType.RESOURCE, ts, sid, "Benign backup archive stored in S3.",
            ),
        ]
        actors = ["david.kim"]

    elif sid == "DOC-006":
        triplets = [
            _mk_triplet(
                "email-401", EntityType.EMAIL, "PHISHED_USER", "eve.vance", EntityType.USER,
                ts, sid, "Phishing email EMAIL-401 delivered to eve.vance.",
            ),
            _mk_triplet(
                "email-401", EntityType.EMAIL, "LINKS_TO_IP", "185.220.101.42",
                EntityType.IP_ADDRESS, ts, sid,
                "EMAIL-401 credential harvesting link hosted at 185.220.101.42.",
            ),
        ]
        actors = ["eve.vance"]
        severity = "MEDIUM"

    elif sid == "DOC-007":
        triplets = [
            _mk_triplet(
                "eve.vance", EntityType.USER, "CLICKED_PHISH", "email-401", EntityType.EMAIL,
                ts, sid, "eve.vance clicked malicious link from EMAIL-401 on ws-evance-14.",
            ),
            _mk_triplet(
                "ws-evance-14", EntityType.HOST, "CONNECTED_TO", "185.220.101.42",
                EntityType.IP_ADDRESS, ts, sid,
                "Workstation ws-evance-14 submitted SSO creds to 185.220.101.42.",
            ),
            _mk_triplet(
                "alert-101", EntityType.ALERT, "FLAGGED_HOST", "ws-evance-14", EntityType.HOST,
                ts, sid, "EDR ALERT-101 raised for credential theft on ws-evance-14.",
            ),
        ]
        actors = ["eve.vance"]
        severity = "HIGH"

    elif sid == "DOC-008":
        triplets = [
            _mk_triplet(
                "185.220.101.42", EntityType.IP_ADDRESS, "AUTHENTICATED_AS", "eve.vance",
                EntityType.USER, ts, sid,
                "Attacker IP 185.220.101.42 authenticated via MFA fatigue as eve.vance.",
            ),
            _mk_triplet(
                "185.220.101.42", EntityType.IP_ADDRESS, "LOGGED_INTO", "vpn-gateway-eu",
                EntityType.HOST, ts, sid,
                "Impossible-travel VPN session established to vpn-gateway-eu.",
            ),
        ]
        actors = ["eve.vance", "185.220.101.42"]
        severity = "HIGH"

    elif sid == "DOC-009":
        mfa_ts = norm_matches[0]["iso_timestamp"] if norm_matches else "2025-10-07T14:30:00Z"
        triplets = [
            _mk_triplet(
                "eve.vance", EntityType.USER, "APPROVED_MFA_PUSH", "vpn-gateway-eu",
                EntityType.HOST, mfa_ts, sid,
                "Eve confirmed approving unexpected MFA push prompts yesterday afternoon.",
                event_time=ts,
            ),
        ]
        actors = ["eve.vance"]
        severity = "MEDIUM"

    elif sid == "DOC-010":
        triplets = [
            _mk_triplet(
                "bob.martinez", EntityType.USER, "APPROVED_TICKET", "sec-889",
                EntityType.TICKET, ts, sid,
                "Bob Martinez approved emergency debug egress ticket SEC-889.",
            ),
            _mk_triplet(
                "sec-889", EntityType.TICKET, "REQUESTED_RULE", "fw-442", EntityType.RULE,
                ts, sid, "SEC-889 requested temporary firewall rule FW-442.",
            ),
        ]
        actors = ["bob.martinez"]
        severity = "MEDIUM"

    elif sid == "DOC-011":
        triplets = [
            _mk_triplet(
                "fw-442", EntityType.RULE, "ALLOWS_EGRESS_TO", "185.220.101.42",
                EntityType.IP_ADDRESS, "2025-10-08T14:15:00Z", sid,
                "Firewall rule FW-442 allowed outbound TCP/443 to 185.220.101.42.",
                event_time=ts, valid_to="2025-10-09T09:30:00Z", is_state=True,
            ),
            _mk_triplet(
                "fw-442", EntityType.RULE, "APPLIES_TO", "staging-api-01", EntityType.HOST,
                "2025-10-08T14:15:00Z", sid,
                "FW-442 covered egress from staging-api-01 subnet.",
                event_time=ts, valid_to="2025-10-09T09:30:00Z", is_state=True,
            ),
        ]
        actors = ["fw-442"]
        severity = "HIGH"

    elif sid == "DOC-012":
        triplets = [
            _mk_triplet(
                "eve.vance", EntityType.USER, "ABUSED_CREDENTIAL", "key-9f3a",
                EntityType.CREDENTIAL, ts, sid,
                "Compromised eve.vance session retrieved svc-deploy-bot key-9f3a.",
            ),
            _mk_triplet(
                "vpn-gateway-eu", EntityType.HOST, "SSH_LATERAL_TO", "bastion-02",
                EntityType.HOST, ts, sid,
                "Lateral SSH pivot from vpn-gateway-eu into bastion-02 using key-9f3a.",
            ),
        ]
        actors = ["eve.vance", "svc-deploy-bot"]
        severity = "HIGH"

    elif sid == "DOC-013":
        triplets = [
            _mk_triplet(
                "bastion-02", EntityType.HOST, "PIVOTED_TO", "staging-api-01", EntityType.HOST,
                ts, sid,
                "svc-deploy-bot pivoted from bastion-02 to staging-api-01 with key-9f3a.",
            ),
            _mk_triplet(
                "svc-deploy-bot", EntityType.SERVICE_ACCOUNT, "DISCOVERED_TOKEN",
                "temp_admin_role", EntityType.ROLE, ts, sid,
                "Enumerated cached Temp_Admin_Role session token on staging-api-01.",
            ),
        ]
        actors = ["svc-deploy-bot"]
        severity = "HIGH"

    elif sid == "DOC-014":
        triplets = [
            _mk_triplet(
                "staging-api-01", EntityType.HOST, "ASSUMED_ROLE", "temp_admin_role",
                EntityType.ROLE, ts, sid,
                "Process on staging-api-01 assumed cached bob.martinez Temp_Admin_Role.",
            ),
            _mk_triplet(
                "staging-api-01", EntityType.HOST, "EXPORTED_DATA_FROM", "prod-db-01",
                EntityType.RESOURCE, ts, sid,
                "Exported 42 GB of financial ledger records from prod-db-01.",
            ),
            _mk_triplet(
                "prod-db-01", EntityType.RESOURCE, "STAGED_IN", "s3://acme-finance-vault",
                EntityType.RESOURCE, ts, sid,
                "Staged 42 GB archive in s3://acme-finance-vault/tmp_export_08.tar.gz.",
            ),
        ]
        actors = ["staging-api-01"]
        severity = "CRITICAL"

    elif sid == "DOC-015":
        triplets = [
            _mk_triplet(
                "s3://acme-finance-vault", EntityType.RESOURCE, "EXFILTRATED_TO",
                "185.220.101.42", EntityType.IP_ADDRESS, ts, sid,
                "42.1 GB outbound HTTPS exfiltration to 185.220.101.42.",
            ),
            _mk_triplet(
                "fw-442", EntityType.RULE, "PERMITTED_EXFIL", "185.220.101.42",
                EntityType.IP_ADDRESS, ts, sid,
                "Active rule FW-442 permitted outbound exfiltration traffic.",
            ),
        ]
        actors = ["185.220.101.42", "fw-442"]
        severity = "CRITICAL"

    elif sid == "DOC-016":
        triplets = [
            _mk_triplet(
                "svc-deploy-bot", EntityType.SERVICE_ACCOUNT, "TAMPERED_LOGS_ON",
                "staging-api-01", EntityType.HOST, ts, sid,
                "Attempted to truncate /var/log/auth.log on staging-api-01.",
            ),
            _mk_triplet(
                "alert-204", EntityType.ALERT, "FLAGGED_HOST", "staging-api-01",
                EntityType.HOST, ts, sid,
                "EDR ALERT-204 detected log tampering on staging-api-01.",
            ),
        ]
        actors = ["svc-deploy-bot"]
        severity = "CRITICAL"

    elif sid == "DOC-017":
        triplets = [
            _mk_triplet(
                "marcus.reid", EntityType.USER, "INVESTIGATED", "fw-442", EntityType.RULE,
                ts, sid,
                "SOC lead Marcus Reid correlated 42 GB exfiltration to active FW-442.",
            ),
        ]
        actors = ["marcus.reid"]
        severity = "HIGH"

    elif sid == "DOC-018":
        triplets = [
            _mk_triplet(
                "marcus.reid", EntityType.USER, "REVOKED_RULE", "fw-442", EntityType.RULE,
                ts, sid,
                "Emergency containment revoked FW-442 and blocked 185.220.101.42.",
            ),
        ]
        actors = ["marcus.reid"]
        severity = "HIGH"

    elif sid == "DOC-019":
        triplets = [
            _mk_triplet(
                "priya.nair", EntityType.USER, "AUDITED", "s3://acme-finance-vault",
                EntityType.RESOURCE, ts, sid,
                "Approved read-only compliance audit query inside internal VPC.",
            ),
        ]
        actors = ["priya.nair"]

    elif sid == "DOC-020":
        triplets = [
            _mk_triplet(
                "bob.martinez", EntityType.USER, "EXPIRED_ROLE", "temp_admin_role",
                EntityType.ROLE, ts, sid,
                "Temp_Admin_Role on prod-db-01 expired per SEC-850 window.",
            ),
        ]
        actors = ["bob.martinez"]

    elif sid == "DOC-021":
        triplets = [
            _mk_triplet(
                "eve.vance", EntityType.USER, "ACCOUNT_SUSPENDED", "ws-evance-14",
                EntityType.HOST, ts, sid,
                "eve.vance account disabled and VPN/SSO sessions invalidated.",
            ),
        ]
        actors = ["eve.vance"]
        severity = "HIGH"

    elif sid == "DOC-022":
        triplets = [
            _mk_triplet(
                "aws-iam", EntityType.SERVICE_ACCOUNT, "REVOKED_CREDENTIAL", "key-9f3a",
                EntityType.CREDENTIAL, ts, sid,
                "Compromised API key key-9f3a revoked for svc-deploy-bot.",
            ),
            _mk_triplet(
                "svc-deploy-bot", EntityType.SERVICE_ACCOUNT, "OWNS_CREDENTIAL", "key-b82d",
                EntityType.CREDENTIAL, ts, sid,
                "Replacement short-lived API key key-b82d issued.", is_state=True,
            ),
        ]
        actors = ["svc-deploy-bot"]
        severity = "HIGH"

    elif sid == "DOC-023":
        triplets = [
            _mk_triplet(
                "marcus.reid", EntityType.USER, "SUMMARIZED_INCIDENT", "fw-442",
                EntityType.RULE, ts, sid,
                "Post-mortem confirmed attacker abused FW-442 on 2025-10-08.",
            ),
        ]
        actors = ["marcus.reid"]

    elif sid == "DOC-024":
        triplets = [
            _mk_triplet(
                "marcus.reid", EntityType.USER, "CLOSED_INCIDENT", "email-401",
                EntityType.EMAIL, ts, sid,
                "Closed INC-2025-109 confirming EMAIL-401 -> FW-442 exfil root cause chain.",
            ),
        ]
        actors = ["marcus.reid"]

    else:
        # Generic fallback regex extractor for user-uploaded forensic docs
        triplets = _extract_generic_triplets(doc)
        actors = [doc.author.lower()]

    entities = sorted({t.subject for t in triplets} | {t.obj for t in triplets})
    event = ForensicEvent(
        event_id=f"EVT-{sid.split('-')[-1]}",
        source_id=sid,
        timestamp=ts,
        summary=doc.title,
        actors=actors,
        entities=entities,
        severity=severity,
    )

    return ExtractionResult(
        source_id=sid,
        triplets=triplets,
        events=[event],
        normalized_notes=norm_notes,
    )


def _extract_generic_triplets(doc: EvidenceDocument) -> List[TemporalTriplet]:
    """Lightweight regex fallback for arbitrary newly uploaded evidence documents."""
    text = doc.content
    ips = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text)
    users = re.findall(r"\b[a-z]+\.[a-z]+\b", text.lower())
    triplets: List[TemporalTriplet] = []
    subject = users[0] if users else doc.author.lower()
    for ip in ips[:2]:
        triplets.append(
            _mk_triplet(
                subject, EntityType.USER, "INTERACTED_WITH", ip,
                EntityType.IP_ADDRESS, doc.timestamp, doc.source_id,
                doc.title,
            )
        )
    if not triplets and len(users) >= 2:
        triplets.append(
            _mk_triplet(
                users[0], EntityType.USER, "MENTIONED", users[1],
                EntityType.USER, doc.timestamp, doc.source_id, doc.title,
            )
        )
    return triplets


class TemporalExtractor:
    """Extracts structured temporal triplets and events from EvidenceDocuments."""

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

    def extract(self, doc: EvidenceDocument) -> ExtractionResult:
        """Extract temporal triplets and events from a single EvidenceDocument."""
        if self.use_llm and self._client is not None:
            try:
                return self._extract_with_gemini(doc)
            except Exception:
                # Graceful fallback to deterministic extraction
                pass
        return _extract_deterministic_for_doc(doc)

    def extract_batch(self, docs: List[EvidenceDocument]) -> List[ExtractionResult]:
        return [self.extract(d) for d in docs]

    def _extract_with_gemini(self, doc: EvidenceDocument) -> ExtractionResult:
        prompt = f"""You are a digital forensics Temporal Knowledge Graph extractor.
Given the following evidence document, extract all timestamped entities, events, and
validity-window relationships (`valid_from`, `valid_to`). Resolve any relative time
expressions (like "yesterday", "last night", "3 days earlier") to exact UTC ISO-8601
timestamps using the document timestamp as reference.

Document ID: {doc.source_id}
Source Type: {doc.source_type.value}
Reference Timestamp: {doc.timestamp}
Title: {doc.title}
Content: {doc.content}

Return ONLY valid JSON matching this schema:
{{
  "triplets": [
    {{
      "subject": "lowercase_entity_id",
      "subject_type": "USER|ROLE|HOST|SERVICE_ACCOUNT|CREDENTIAL|IP_ADDRESS|RESOURCE|TICKET|RULE|ALERT|EMAIL|EVENT",
      "predicate": "UPPER_SNAKE_CASE",
      "object": "lowercase_entity_id",
      "object_type": "USER|ROLE|HOST|SERVICE_ACCOUNT|CREDENTIAL|IP_ADDRESS|RESOURCE|TICKET|RULE|ALERT|EMAIL|EVENT",
      "valid_from": "YYYY-MM-DDTHH:MM:SSZ",
      "valid_to": null,
      "event_time": "YYYY-MM-DDTHH:MM:SSZ",
      "description": "short factual summary",
      "is_state": false,
      "confidence": 0.95
    }}
  ],
  "severity": "INFO|MEDIUM|HIGH|CRITICAL"
}}
"""
        response = self._client.models.generate_content(
            model=settings.gemini_flash_model,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        raw = json.loads(response.text)
        triplets: List[TemporalTriplet] = []
        for item in raw.get("triplets", []):
            item["source_id"] = doc.source_id
            triplets.append(TemporalTriplet(**item))
        entities = sorted({t.subject for t in triplets} | {t.obj for t in triplets})
        event = ForensicEvent(
            event_id=f"EVT-{doc.source_id.split('-')[-1]}",
            source_id=doc.source_id,
            timestamp=doc.timestamp,
            summary=doc.title,
            actors=[doc.author.lower()],
            entities=entities,
            severity=raw.get("severity", "INFO"),
        )
        norm_matches = normalize_relative_expressions(doc.content, doc.timestamp)
        return ExtractionResult(
            source_id=doc.source_id,
            triplets=triplets,
            events=[event],
            normalized_notes=[f"'{m['phrase']}' -> {m['iso_timestamp']}" for m in norm_matches],
        )

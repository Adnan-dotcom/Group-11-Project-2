"""Synthetic enterprise breach dataset generator ("Operation Midnight Vault").

Generates 24 realistic, cross-referenced forensic artifacts spanning 2025-10-01 to
2025-10-15, complete with:
- State validity windows (role changes, temporary firewall rules, API key rotation)
- Informal relative timestamps in Slack/incident notes (for normalization testing)
- Multi-hop causal chains (phishing -> VPN -> lateral movement -> exfiltration)
- Distractor / benign operational records to expose baseline Vector RAG failures
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.config import settings
from src.schemas import EvidenceDocument, SourceType


def generate_breach_dataset() -> List[EvidenceDocument]:
    """Return the curated synthetic enterprise breach dataset."""
    docs: List[EvidenceDocument] = [
        # --- Pre-breach baseline & state validity windows ---
        EvidenceDocument(
            source_id="DOC-001",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-01T08:00:00Z",
            author="okta-iam",
            title="IAM Role Snapshot: Alice Chen holds Lead_SRE",
            content=(
                "Okta IAM directory event: user alice.chen is assigned role Lead_SRE on "
                "prod-db-01 and staging-api-01. Assignment valid_from 2025-09-01T00:00:00Z "
                "until 2025-10-05T17:00:00Z prior to scheduled sabbatical."
            ),
            metadata={
                "actor": "alice.chen",
                "role": "Lead_SRE",
                "resource": "prod-db-01",
                "valid_from": "2025-09-01T00:00:00Z",
                "valid_to": "2025-10-05T17:00:00Z",
                "is_state": True,
            },
        ),
        EvidenceDocument(
            source_id="DOC-002",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-01T09:00:00Z",
            author="aws-iam",
            title="Service Account Key Issued: svc-deploy-bot key-9f3a",
            content=(
                "AWS IAM issued API key key-9f3a for service account svc-deploy-bot with "
                "SSH bastion deployment permissions on bastion-02 and staging-api-01. "
                "Validity window: 2025-09-01T00:00:00Z to 2025-10-12T16:45:00Z."
            ),
            metadata={
                "service_account": "svc-deploy-bot",
                "credential": "key-9f3a",
                "valid_from": "2025-09-01T00:00:00Z",
                "valid_to": "2025-10-12T16:45:00Z",
                "is_state": True,
            },
        ),
        EvidenceDocument(
            source_id="DOC-003",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-05T17:00:00Z",
            author="okta-iam",
            title="IAM Role Revocation: Alice Chen Lead_SRE Suspended",
            content=(
                "Sabbatical policy triggered: alice.chen role Lead_SRE on prod-db-01 was "
                "revoked at 2025-10-05T17:00:00Z and downgraded to Read_Only_Auditor. "
                "New role Read_Only_Auditor is valid from 2025-10-05T17:00:00Z to 2025-10-20T09:00:00Z."
            ),
            metadata={
                "actor": "alice.chen",
                "revoked_role": "Lead_SRE",
                "new_role": "Read_Only_Auditor",
                "valid_from": "2025-10-05T17:00:00Z",
                "valid_to": "2025-10-20T09:00:00Z",
                "is_state": True,
            },
        ),
        EvidenceDocument(
            source_id="DOC-004",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-06T09:00:00Z",
            author="okta-iam",
            title="Temporary Admin Grant: Bob Martinez on prod-db-01",
            content=(
                "To cover Alice Chen's sabbatical, bob.martinez was granted Temp_Admin_Role "
                "on prod-db-01 under ticket SEC-850. Role valid from 2025-10-06T09:00:00Z "
                "until 2025-10-10T18:00:00Z."
            ),
            metadata={
                "actor": "bob.martinez",
                "role": "Temp_Admin_Role",
                "resource": "prod-db-01",
                "ticket": "SEC-850",
                "valid_from": "2025-10-06T09:00:00Z",
                "valid_to": "2025-10-10T18:00:00Z",
                "is_state": True,
            },
        ),
        # --- Distractor: Benign maintenance window ---
        EvidenceDocument(
            source_id="DOC-005",
            source_type=SourceType.CLOUDTRAIL,
            timestamp="2025-10-06T22:00:00Z",
            author="cloudtrail",
            title="Scheduled Backup Job on prod-db-02 by David Kim",
            content=(
                "Benign scheduled maintenance: david.kim executed nightly snapshot backup "
                "from prod-db-02 to s3://acme-backups-archive. Verified checksum OK. "
                "No unauthorized access or outbound external IP involved."
            ),
            metadata={"actor": "david.kim", "resource": "prod-db-02", "benign": True},
        ),
        # --- Initial Access Phase (Oct 7) ---
        EvidenceDocument(
            source_id="DOC-006",
            source_type=SourceType.EMAIL_LOG,
            timestamp="2025-10-07T10:12:00Z",
            author="email-gateway",
            title="Inbound Phishing Email to Eve Vance",
            content=(
                "External sender payroll-verify@acme-secure-portal.example sent email "
                "EMAIL-401 titled 'Urgent Q4 Tax Form Review' to eve.vance containing a "
                "credential-harvesting link hosted at IP 185.220.101.42."
            ),
            metadata={"email_id": "EMAIL-401", "recipient": "eve.vance", "ip": "185.220.101.42"},
        ),
        EvidenceDocument(
            source_id="DOC-007",
            source_type=SourceType.EDR_ALERT,
            timestamp="2025-10-07T10:28:00Z",
            author="crowdstrike-edr",
            title="ALERT-101: Suspicious Browser Redirect on ws-evance-14",
            content=(
                "EDR raised ALERT-101 on workstation ws-evance-14 assigned to eve.vance. "
                "User clicked link from EMAIL-401 and connected to external IP 185.220.101.42, "
                "submitting SSO credentials to a lookalike login page."
            ),
            metadata={"alert_id": "ALERT-101", "host": "ws-evance-14", "actor": "eve.vance", "ip": "185.220.101.42"},
        ),
        EvidenceDocument(
            source_id="DOC-008",
            source_type=SourceType.VPN_LOG,
            timestamp="2025-10-07T14:40:00Z",
            author="vpn-gateway-eu",
            title="VPN Login Anomaly: eve.vance from 185.220.101.42",
            content=(
                "After 4 rapid MFA fatigue push notifications, eve.vance successfully "
                "authenticated to vpn-gateway-eu from external IP 185.220.101.42. "
                "Impossible travel flagged relative to prior London office session."
            ),
            metadata={"actor": "eve.vance", "host": "vpn-gateway-eu", "ip": "185.220.101.42"},
        ),
        # --- Slack message with RELATIVE timestamp ---
        EvidenceDocument(
            source_id="DOC-009",
            source_type=SourceType.SLACK_MESSAGE,
            timestamp="2025-10-08T09:15:00Z",
            author="eve.vance",
            title="Slack #it-helpdesk: Eve mentions MFA prompts yesterday",
            content=(
                "Hey team, yesterday afternoon I got bombarded with MFA push prompts on my "
                "phone and accidentally tapped approve while rushing to a meeting. Also "
                "earlier today at 08:45 UTC my VPN dropped twice."
            ),
            metadata={"channel": "#it-helpdesk", "actor": "eve.vance"},
        ),
        # --- Temporary Firewall Rule (Oct 8) ---
        EvidenceDocument(
            source_id="DOC-010",
            source_type=SourceType.JIRA_TICKET,
            timestamp="2025-10-08T13:50:00Z",
            author="bob.martinez",
            title="Jira SEC-889: Emergency Debug Egress Exception",
            content=(
                "bob.martinez approved temporary ticket SEC-889 requesting outbound HTTPS "
                "egress firewall rule FW-442 from app-subnet-b to external endpoints for "
                "vendor debugging. Ticket approved at 2025-10-08T13:50:00Z."
            ),
            metadata={"ticket": "SEC-889", "rule": "FW-442", "actor": "bob.martinez"},
        ),
        EvidenceDocument(
            source_id="DOC-011",
            source_type=SourceType.FIREWALL_LOG,
            timestamp="2025-10-08T14:15:00Z",
            author="paloalto-fw",
            title="Firewall Rule FW-442 Enabled",
            content=(
                "Firewall rule FW-442 activated on perimeter-fw-01 permitting outbound TCP/443 "
                "from staging-api-01 and prod-db-01 subnets to external IP 185.220.101.42 "
                "(wildcard debug rule). Valid from 2025-10-08T14:15:00Z to 2025-10-09T09:30:00Z."
            ),
            metadata={
                "rule": "FW-442",
                "ip": "185.220.101.42",
                "valid_from": "2025-10-08T14:15:00Z",
                "valid_to": "2025-10-09T09:30:00Z",
                "is_state": True,
            },
        ),
        # --- Lateral Movement & Privilege Abuse (Oct 8 evening) ---
        EvidenceDocument(
            source_id="DOC-012",
            source_type=SourceType.VPN_LOG,
            timestamp="2025-10-08T18:10:00Z",
            author="bastion-02",
            title="Lateral SSH into bastion-02 using svc-deploy-bot key-9f3a",
            content=(
                "Session initiated by eve.vance from vpn-gateway-eu accessed internal repo "
                "and retrieved API key key-9f3a belonging to svc-deploy-bot, then opened "
                "an SSH session to bastion-02."
            ),
            metadata={
                "actor": "eve.vance",
                "service_account": "svc-deploy-bot",
                "credential": "key-9f3a",
                "host": "bastion-02",
            },
        ),
        EvidenceDocument(
            source_id="DOC-013",
            source_type=SourceType.CLOUDTRAIL,
            timestamp="2025-10-08T19:05:00Z",
            author="cloudtrail",
            title="Pivot from bastion-02 to staging-api-01",
            content=(
                "Using credential key-9f3a, svc-deploy-bot pivoted from bastion-02 to "
                "staging-api-01 and enumerated IAM policies, discovering Temp_Admin_Role "
                "session token cached by bob.martinez."
            ),
            metadata={
                "credential": "key-9f3a",
                "source_host": "bastion-02",
                "target_host": "staging-api-01",
            },
        ),
        EvidenceDocument(
            source_id="DOC-014",
            source_type=SourceType.CLOUDTRAIL,
            timestamp="2025-10-08T21:20:00Z",
            author="cloudtrail",
            title="Unauthorized Access to prod-db-01 via Cached Admin Token",
            content=(
                "Process on staging-api-01 assumed bob.martinez Temp_Admin_Role and queried "
                "prod-db-01, exporting 42 GB of financial ledger records to "
                "s3://acme-finance-vault/tmp_export_08.tar.gz."
            ),
            metadata={
                "source_host": "staging-api-01",
                "target_resource": "prod-db-01",
                "s3_bucket": "s3://acme-finance-vault",
            },
        ),
        # --- Data Exfiltration (Oct 8 night - while FW-442 is ACTIVE) ---
        EvidenceDocument(
            source_id="DOC-015",
            source_type=SourceType.FIREWALL_LOG,
            timestamp="2025-10-08T22:47:00Z",
            author="paloalto-fw",
            title="42 GB Outbound Transfer to 185.220.101.42 via FW-442",
            content=(
                "Perimeter firewall logged 42.1 GB outbound HTTPS transfer from "
                "s3://acme-finance-vault (via staging-api-01) to external IP 185.220.101.42. "
                "Traffic was permitted by active temporary firewall rule FW-442."
            ),
            metadata={
                "rule": "FW-442",
                "ip": "185.220.101.42",
                "resource": "s3://acme-finance-vault",
                "bytes_gb": 42.1,
            },
        ),
        EvidenceDocument(
            source_id="DOC-016",
            source_type=SourceType.EDR_ALERT,
            timestamp="2025-10-08T23:12:00Z",
            author="crowdstrike-edr",
            title="ALERT-204: Log Tampering Attempt on staging-api-01",
            content=(
                "EDR generated ALERT-204 after detecting shell command attempting to truncate "
                "/var/log/auth.log on staging-api-01 using service account svc-deploy-bot. "
                "Tampering was partially blocked by immutable syslog forwarding."
            ),
            metadata={"alert_id": "ALERT-204", "host": "staging-api-01", "actor": "svc-deploy-bot"},
        ),
        # --- Detection & Investigation (Oct 9 morning) ---
        EvidenceDocument(
            source_id="DOC-017",
            source_type=SourceType.INCIDENT_NOTE,
            timestamp="2025-10-09T08:30:00Z",
            author="marcus.reid",
            title="SOC Triage Note: Exfiltration Correlated to FW-442",
            content=(
                "SOC lead marcus.reid opened incident INC-2025-109. Last night's 42 GB "
                "exfiltration to 185.220.101.42 occurred while FW-442 was enabled. "
                "Confirmed alice.chen was NOT involved; her Lead_SRE role was revoked 3 days earlier."
            ),
            metadata={"incident": "INC-2025-109", "analyst": "marcus.reid"},
        ),
        EvidenceDocument(
            source_id="DOC-018",
            source_type=SourceType.FIREWALL_LOG,
            timestamp="2025-10-09T09:30:00Z",
            author="paloalto-fw",
            title="Firewall Rule FW-442 Revoked & IP Blocked",
            content=(
                "Emergency containment by marcus.reid: firewall rule FW-442 revoked at "
                "2025-10-09T09:30:00Z and outbound egress to 185.220.101.42 permanently blocked."
            ),
            metadata={"rule": "FW-442", "ip": "185.220.101.42", "analyst": "marcus.reid"},
        ),
        # --- Distractor: Post-exfiltration benign access ---
        EvidenceDocument(
            source_id="DOC-019",
            source_type=SourceType.CLOUDTRAIL,
            timestamp="2025-10-09T11:00:00Z",
            author="cloudtrail",
            title="Routine Compliance Audit Export by Priya Nair",
            content=(
                "priya.nair ran an approved read-only audit query on s3://acme-finance-vault "
                "under compliance ticket COMP-311 to verify exported archive hashes. "
                "All traffic stayed inside the internal VPC."
            ),
            metadata={"actor": "priya.nair", "resource": "s3://acme-finance-vault", "benign": True},
        ),
        # --- Containment & Post-Incident Actions (Oct 10 - Oct 12) ---
        EvidenceDocument(
            source_id="DOC-020",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-10T18:00:00Z",
            author="okta-iam",
            title="Temporary Admin Expired: Bob Martinez on prod-db-01",
            content=(
                "bob.martinez Temp_Admin_Role on prod-db-01 expired and was automatically "
                "removed at 2025-10-10T18:00:00Z upon completion of SEC-850 window."
            ),
            metadata={"actor": "bob.martinez", "role": "Temp_Admin_Role", "resource": "prod-db-01"},
        ),
        EvidenceDocument(
            source_id="DOC-021",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-11T10:15:00Z",
            author="okta-iam",
            title="Account Suspended: eve.vance Disabled",
            content=(
                "Security team suspended user account eve.vance and invalidated all active "
                "VPN and SSO sessions pending forensic re-imaging of ws-evance-14."
            ),
            metadata={"actor": "eve.vance", "host": "ws-evance-14"},
        ),
        EvidenceDocument(
            source_id="DOC-022",
            source_type=SourceType.IAM_LOG,
            timestamp="2025-10-12T16:45:00Z",
            author="aws-iam",
            title="Credential Rotated: svc-deploy-bot key-9f3a Revoked",
            content=(
                "aws-iam revoked compromised API key key-9f3a for svc-deploy-bot at "
                "2025-10-12T16:45:00Z and replaced it with short-lived key-b82d."
            ),
            metadata={
                "service_account": "svc-deploy-bot",
                "revoked_key": "key-9f3a",
                "new_key": "key-b82d",
            },
        ),
        EvidenceDocument(
            source_id="DOC-023",
            source_type=SourceType.SLACK_MESSAGE,
            timestamp="2025-10-13T15:00:00Z",
            author="marcus.reid",
            title="Slack #incident-response: Post-Mortem Summary",
            content=(
                "Quick wrap-up: yesterday we rotated the compromised svc-deploy-bot key, "
                "and last Wednesday (2025-10-08) was the exact day the attacker abused "
                "FW-442 to exfiltrate 42 GB from prod-db-01 via s3://acme-finance-vault."
            ),
            metadata={"channel": "#incident-response", "actor": "marcus.reid"},
        ),
        EvidenceDocument(
            source_id="DOC-024",
            source_type=SourceType.INCIDENT_NOTE,
            timestamp="2025-10-15T12:00:00Z",
            author="marcus.reid",
            title="Final Forensic Closure Report INC-2025-109",
            content=(
                "Incident INC-2025-109 closed. Root cause chain verified: EMAIL-401 phishing "
                "-> eve.vance credentials stolen -> VPN login from 185.220.101.42 -> "
                "key-9f3a abuse on bastion-02 -> staging-api-01 cached Temp_Admin_Role -> "
                "prod-db-01 export to s3://acme-finance-vault -> exfiltration via FW-442. "
                "Total exposure window for key-9f3a ended 2025-10-12T16:45:00Z."
            ),
            metadata={"incident": "INC-2025-109", "status": "CLOSED"},
        ),
    ]
    return docs


def save_dataset(docs: List[EvidenceDocument], path: Path | None = None) -> Path:
    """Persist the synthetic dataset as JSON under data/raw/."""
    target = path or (settings.raw_data_dir / "breach_dataset.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump([d.model_dump() for d in docs], f, indent=2)
    return target


def load_dataset(path: Path | None = None) -> List[EvidenceDocument]:
    """Load the dataset from disk, generating and saving it first if absent."""
    target = path or (settings.raw_data_dir / "breach_dataset.json")
    if not target.exists():
        docs = generate_breach_dataset()
        save_dataset(docs, target)
        return docs
    with target.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return [EvidenceDocument(**item) for item in raw]


if __name__ == "__main__":
    generated = generate_breach_dataset()
    out = save_dataset(generated)
    print(f"Generated {len(generated)} forensic evidence documents -> {out}")

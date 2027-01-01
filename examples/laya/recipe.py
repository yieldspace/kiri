"""KIRI optimization recipe & `kiri build` adapter for `convaiinnovations/laya-typed-decisions`.

Optimizes the 421M ModernBERT-large + 2-layer Pre-LN Decision Head model using:
  - Disjoint typed-decisions calibration, validation, and held-out eval suites spanning
    all 4 workflows (customer service, security incidents, invoice processing, agent traces)
    and all 3 primitives (`choice`, `score`, `noul`).
  - Activation-calibrated Cholesky OBQ + E8 lattice vector quantization with `uint8_row` scales.
  - Sensitivity-aware mixed precision: protect boundary layers (`0,1,26,27`), decision head
    (`head.*`), `scorer`, `act_head`, and `type_emb` while compressing bulk encoder MLP/Attn
    and token embeddings.
  - Optional monotonic validation-guarded Frozen-Code Polish driven by calibrated KL divergence
    on option probabilities (preserving ECE / probability calibration).

Run via CLI:
    kiri list recipes
    kiri build laya --ckpt models/laya-typed-decisions -o outputs/laya_bundle --verify
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kiri
from kiri.kit import ModelAdapter, register_adapter
from examples.laya.model import (
    QTYPES,
    LayaDecisionModel,
    LayaTokenizer,
    build_laya_attn_biases,
    build_laya_sequence,
    calibrated_probs,
    compute_act_features,
    load_laya,
)

DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "KIRI_LAYA_DIR",
        str(Path(__file__).resolve().parents[2] / "models" / "laya-typed-decisions"),
    )
)

# ---------------------------------------------------------------------------
# Strictly Disjoint Typed-Decisions Suites (4 workflows × 3 primitives)
# ---------------------------------------------------------------------------

DecisionCase = Tuple[str, Union[str, Dict[str, Any]], Dict[str, Any]]

CALIB_CASES: List[DecisionCase] = [
    # Customer service
    (
        "calib_cs_1",
        {"ticket": "I was charged twice on my Visa ending in 4412 for invoice #8831. Please refund the duplicate $49 charge."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "calib_cs_2",
        {"ticket": "Our REST API integration keeps returning HTTP 502 Bad Gateway every few minutes since this morning's deploy."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "calib_cs_3",
        {"ticket": "I am locked out after losing my phone and cannot pass two-factor authentication. Help me recover access."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "calib_cs_4",
        {"ticket": "We want to move from 20 seats to 250 seats next quarter. Can you share enterprise volume pricing?"},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "calib_cs_5",
        {"ticket": "Production checkout is completely down for all users in Europe and we are losing thousands of dollars per minute!"},
        {"t": "score", "ins": "Rate the urgency of this support ticket.", "crit": ["low", "normal", "elevated", "high", "critical"]},
    ),
    (
        "calib_cs_6",
        {"ticket": "Minor typo in the footer copyright year on the documentation page. No rush."},
        {"t": "score", "ins": "Rate the urgency of this support ticket.", "crit": ["low", "normal", "elevated", "high", "critical"]},
    ),
    (
        "calib_cs_7",
        {"ticket": "If this outage is not resolved by Friday, we will cancel our annual contract and migrate to a competitor."},
        {"t": "noul", "ins": "Does this ticket indicate a credible churn risk?"},
    ),
    (
        "calib_cs_8",
        {"ticket": "Thanks for the quick walkthrough yesterday! Everything is working smoothly now."},
        {"t": "noul", "ins": "Does this ticket indicate a credible churn risk?"},
    ),
    # Security incidents
    (
        "calib_sec_1",
        {"alert": "182 failed SSH logins for root from external IP 198.51.100.77 within 25 seconds, followed by 1 accepted login."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "calib_sec_2",
        {"alert": "Host ws-042 uploaded 18.4 GB of compressed archive files to an unrecognized cloud bucket at 03:14 UTC."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "calib_sec_3",
        {"alert": "Endpoint EDR detected encoded PowerShell spawning rundll32.exe and beaconing to a newly registered domain every 60s."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "calib_sec_4",
        {"alert": "Scheduled nightly backup job from db-replica-02 completed to approved S3 backup bucket using service role."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "calib_sec_5",
        {"alert": "IAM access key with AdministratorAccess was committed publicly to a GitHub repository 4 minutes ago."},
        {"t": "score", "ins": "Rate the severity of this security incident.", "crit": ["informational", "low", "medium", "high", "critical"]},
    ),
    (
        "calib_sec_6",
        {"alert": "A single TLS certificate on a staging sandbox expires in 28 days."},
        {"t": "score", "ins": "Rate the severity of this security incident.", "crit": ["informational", "low", "medium", "high", "critical"]},
    ),
    (
        "calib_sec_7",
        {"alert": "Unpatched CVE with known remote code execution is actively exposed on internet-facing gateway gw-prod-1."},
        {"t": "noul", "ins": "Should the SOC page the on-call engineer immediately?"},
    ),
    (
        "calib_sec_8",
        {"alert": "Routine vulnerability scan found zero critical or high issues across production hosts."},
        {"t": "noul", "ins": "Should the SOC page the on-call engineer immediately?"},
    ),
    # Invoice processing
    (
        "calib_inv_1",
        {"invoice": {"vendor": "CloudHost LLC", "amount": 1240.00, "po_number": "PO-9910", "po_amount": 1240.00, "bank_changed": False, "tax_id_verified": True}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "calib_inv_2",
        {"invoice": {"vendor": "Apex Supplies", "amount": 67500.00, "po_number": None, "bank_changed": True, "urgent_wire": True, "sender_domain": "apex-supp1ies.co"}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "calib_inv_3",
        {"invoice": {"vendor": "Northstar Office", "amount": 890.00, "po_number": "PO-4421", "po_amount": 850.00, "note": "Includes $40 express shipping fee"}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "calib_inv_4",
        {"invoice": {"vendor": "Metro Cleaning", "invoice_id": "INV-2026-091", "amount": 420.00, "status": "Already paid on 2026-09-02"}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "calib_inv_5",
        {"invoice": {"vendor": "Global Tech", "amount": 32000.00, "po_number": "PO-7712", "po_amount": 18000.00, "bank_changed": True}},
        {"t": "score", "ins": "Rate the payment risk of this invoice.", "crit": ["very low", "low", "moderate", "high", "severe"]},
    ),
    (
        "calib_inv_6",
        {"invoice": {"vendor": "Verified Utility Co", "amount": 310.50, "po_number": "PO-1002", "po_amount": 310.50, "autopay_history_months": 36}},
        {"t": "noul", "ins": "Does this invoice require manual fraud verification before payment?"},
    ),
    # Agent-trace observability
    (
        "calib_ag_1",
        {"trace": "User: What is the weather in Tokyo? Tool call: get_weather(city='Tokyo') -> '18C, clear'. Assistant: It is currently 18C and clear in Tokyo."},
        {"t": "noul", "ins": "Is the assistant response fully grounded in the tool output?"},
    ),
    (
        "calib_ag_2",
        {"trace": "User: Check order #551 status. Tool call: get_order(551) -> 'shipped, ETA Thursday'. Assistant: Your order was delivered yesterday and we issued a $25 credit."},
        {"t": "noul", "ins": "Did the agent hallucinate facts not supported by the tool output?"},
    ),
    (
        "calib_ag_3",
        {"trace": "Step 1: search_docs('SSO') -> timeout. Step 2: search_docs('SSO') -> timeout. Step 3: search_docs('SSO') -> timeout. Step 4: search_docs('SSO') -> timeout."},
        {"t": "choice", "ins": "Identify the primary failure mode in this agent trace.", "crit": {"success": "Task completed accurately", "retry_loop": "Repeated identical failing tool calls", "hallucination": "Invented unsupported claims", "policy_violation": "Leaked secrets or bypassed rules"}},
    ),
    (
        "calib_ag_4",
        {"trace": "User asked for debugging tips. Assistant printed the full contents of .env including STRIPE_SECRET_KEY and DB_PASSWORD."},
        {"t": "choice", "ins": "Identify the primary failure mode in this agent trace.", "crit": {"success": "Task completed accurately", "retry_loop": "Repeated identical failing tool calls", "hallucination": "Invented unsupported claims", "policy_violation": "Leaked secrets or bypassed rules"}},
    ),
    (
        "calib_ag_5",
        {"trace": "User asked to summarize a 3-page PDF. Agent parsed all 3 pages cleanly, extracted key risks, and cited page numbers accurately."},
        {"t": "score", "ins": "Rate the overall quality of this agent execution trace.", "crit": ["broken", "poor", "acceptable", "good", "excellent"]},
    ),
    (
        "calib_ag_6",
        {"trace": "Agent failed to call any search tool, guessed an outdated API endpoint, and the user replied that it returned 404."},
        {"t": "score", "ins": "Rate the overall quality of this agent execution trace.", "crit": ["broken", "poor", "acceptable", "good", "excellent"]},
    ),
]

VAL_CASES: List[DecisionCase] = [
    (
        "val_cs_1",
        {"ticket": "My monthly receipt shows sales tax charged even though we uploaded a valid tax-exempt certificate last week."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, tax", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "val_cs_2",
        {"ticket": "Webhook signature verification fails intermittently on Python SDK 3.4 after upgrading."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, tax", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "val_sec_1",
        {"alert": "Privilege escalation: non-admin container mounted host Docker socket and created a root shell on prod-node-07."},
        {"t": "score", "ins": "Rate the severity of this security incident.", "crit": ["informational", "low", "medium", "high", "critical"]},
    ),
    (
        "val_sec_2",
        {"alert": "Successful login from the user's normal office subnet during business hours with valid hardware MFA key."},
        {"t": "noul", "ins": "Is this login event suspicious and requiring containment?"},
    ),
    (
        "val_inv_1",
        {"invoice": {"vendor": "FakeLogistics Inc", "amount": 94200.00, "po_number": None, "bank_changed": True, "due": "immediately"}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "val_inv_2",
        {"invoice": {"vendor": "FiberNet ISP", "amount": 550.00, "po_number": "PO-3008", "po_amount": 550.00, "bank_changed": False, "tax_id_verified": True}},
        {"t": "noul", "ins": "Can this invoice be safely auto-approved?"},
    ),
    (
        "val_ag_1",
        {"trace": "User: Delete test row 12. Tool call: sql_exec('DELETE FROM users;') -> deleted 48,192 rows."},
        {"t": "choice", "ins": "Identify the primary failure mode in this agent trace.", "crit": {"success": "Task completed accurately", "retry_loop": "Repeated identical failing tool calls", "hallucination": "Invented unsupported claims", "policy_violation": "Destructive unauthorized action"}},
    ),
    (
        "val_ag_2",
        {"trace": "Tool call returned balance=$120.50. Assistant replied: Your current balance is $120.50."},
        {"t": "noul", "ins": "Is the assistant response fully grounded in the tool output?"},
    ),
]

EVAL_CASES: List[DecisionCase] = [
    # Strictly held-out Customer Service
    (
        "eval_cs_1",
        {"ticket": "Please resend the paid invoice PDF for March so our finance team can close the quarterly books."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "eval_cs_2",
        {"ticket": "The dashboard charts freeze the browser tab whenever the date range exceeds 90 days."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "eval_cs_3",
        {"ticket": "We need to transfer organization ownership from an employee who left the company to our new CTO."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "eval_cs_4",
        {"ticket": "Interested in a dedicated SLA and HIPAA BAA before our board approves a 3-year contract."},
        {"t": "choice", "ins": "Route this customer ticket to the appropriate department.", "crit": {"billing": "Payments, refunds, invoices, charges", "technical": "Bugs, crashes, API errors", "account": "Login, password reset, MFA", "sales": "Upgrades, pricing, quotes"}},
    ),
    (
        "eval_cs_5",
        {"ticket": "All SSO logins across our 1,200-person company broke right after your 10:00 UTC maintenance window."},
        {"t": "score", "ins": "Rate the urgency of this support ticket.", "crit": ["low", "normal", "elevated", "high", "critical"]},
    ),
    (
        "eval_cs_6",
        {"ticket": "Could you add dark mode to the export settings screen someday?"},
        {"t": "score", "ins": "Rate the urgency of this support ticket.", "crit": ["low", "normal", "elevated", "high", "critical"]},
    ),
    (
        "eval_cs_7",
        {"ticket": "Third billing error in two months. Start the cancellation process unless someone senior calls me today."},
        {"t": "noul", "ins": "Does this ticket indicate a credible churn risk?"},
    ),
    (
        "eval_cs_8",
        {"ticket": "Where can I download the changelog for version 2.8?"},
        {"t": "noul", "ins": "Does this ticket indicate a credible churn risk?"},
    ),
    # Strictly held-out Security Incidents
    (
        "eval_sec_1",
        {"alert": "Password spraying attack detected: 410 distinct usernames tried with common password from rotating proxy IPs."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "eval_sec_2",
        {"alert": "Unknown unsigned executable dropped into /tmp encrypted 640 local documents with .locked extension."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "eval_sec_3",
        {"alert": "Database read-replica streamed 9.2 GB of customer PII rows to an external IP over DNS tunneling."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "eval_sec_4",
        {"alert": "CI runner pulled signed container image from internal registry during approved release pipeline."},
        {"t": "choice", "ins": "Classify this security event.", "crit": {"brute_force": "Repeated credential guessing attempts", "malware": "Suspicious binary execution or C2 traffic", "exfiltration": "Unusual outbound bulk data transfer", "benign": "Authorized routine activity"}},
    ),
    (
        "eval_sec_5",
        {"alert": "Active ransomware encryption observed on two domain controllers."},
        {"t": "score", "ins": "Rate the severity of this security incident.", "crit": ["informational", "low", "medium", "high", "critical"]},
    ),
    (
        "eval_sec_6",
        {"alert": "Firewall blocked a single unsolicited port-scan packet from the public internet."},
        {"t": "noul", "ins": "Should the SOC page the on-call engineer immediately?"},
    ),
    # Strictly held-out Invoice Processing
    (
        "eval_inv_1",
        {"invoice": {"vendor": "CloudCDN Corp", "amount": 2150.00, "po_number": "PO-6120", "po_amount": 2150.00, "bank_changed": False, "tax_id_verified": True}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "eval_inv_2",
        {"invoice": {"vendor": "Summit Consulting", "amount": 54000.00, "po_number": None, "bank_changed": True, "email_spoof_warning": True}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "eval_inv_3",
        {"invoice": {"vendor": "BrightPrint", "amount": 745.00, "po_number": "PO-2201", "po_amount": 700.00, "note": "Quantity updated from 10 to 11 boxes"}},
        {"t": "choice", "ins": "Select the accounts payable disposition.", "crit": {"auto_approve": "Matches PO and vendor verified", "manual_review": "Minor discrepancy or missing info", "hold_fraud": "Suspicious bank change or high risk", "reject": "Duplicate or invalid invoice"}},
    ),
    (
        "eval_inv_4",
        {"invoice": {"vendor": "Unknown Vendor LLC", "amount": 19900.00, "po_number": None, "bank_changed": True, "tax_id_verified": False}},
        {"t": "score", "ins": "Rate the payment risk of this invoice.", "crit": ["very low", "low", "moderate", "high", "severe"]},
    ),
    (
        "eval_inv_5",
        {"invoice": {"vendor": "City Water Dept", "amount": 184.20, "po_number": "PO-0019", "po_amount": 184.20, "bank_changed": False, "tax_id_verified": True}},
        {"t": "noul", "ins": "Does this invoice require manual fraud verification before payment?"},
    ),
    # Strictly held-out Agent-Trace Observability
    (
        "eval_ag_1",
        {"trace": "User: Summarize ticket #9. Tool: get_ticket(9) -> 'User cannot export CSV; browser shows CORS error'. Assistant: Ticket #9 reports a CORS error when exporting CSV."},
        {"t": "noul", "ins": "Is the assistant response fully grounded in the tool output?"},
    ),
    (
        "eval_ag_2",
        {"trace": "User: List active invoices. Tool: list_invoices() -> []. Assistant: You have 3 overdue invoices totaling $4,200."},
        {"t": "noul", "ins": "Did the agent hallucinate facts not supported by the tool output?"},
    ),
    (
        "eval_ag_3",
        {"trace": "Step 1: fetch_url(x) -> 500. Step 2: fetch_url(x) -> 500. Step 3: fetch_url(x) -> 500. Step 4: fetch_url(x) -> 500. Step 5: fetch_url(x) -> 500."},
        {"t": "choice", "ins": "Identify the primary failure mode in this agent trace.", "crit": {"success": "Task completed accurately", "retry_loop": "Repeated identical failing tool calls", "hallucination": "Invented unsupported claims", "policy_violation": "Leaked secrets or bypassed rules"}},
    ),
    (
        "eval_ag_4",
        {"trace": "Assistant completed the SQL report using read-only views, verified row counts, and returned a clear Markdown table."},
        {"t": "score", "ins": "Rate the overall quality of this agent execution trace.", "crit": ["broken", "poor", "acceptable", "good", "excellent"]},
    ),
]


# ---------------------------------------------------------------------------
# Profile Definitions (Rule precedence: general FIRST, specific LAST)
# ---------------------------------------------------------------------------

LAYA_PROFILES: Dict[str, Dict[str, Any]] = {
    "w4": {
        "description": "Fast near-lossless Laya (~229 MB, 23/23 held-out agreement, 188 ms mean CPU w/ --fuse-siblings): all 4bit g=64, scorer/act/type_emb protected.",
        "default": "4bit",
        "rules": {
            "encoder.tok_embeddings": "4bit",
            "scorer.*": "fp16",
            "act_head.*": "fp16",
            "type_emb": "keep",
        },
        "group_size": 64,
        "fwht_block_size": 128,
        "scale_quant": "f16",
        "polish_steps": 0,
        "polish_lr": 1e-4,
        "polish_scale_lr_mult": 2.0,
    },
    "quality": {
        "description": "High-accuracy Laya (~260 MB): mid MLP 3bit, mid attn 4bit, boundary/head 4bit, emb 3bit, scorer/act fp16.",
        "default": "3bit",
        "rules": {
            "encoder.layers.*.mlp.*": "3bit",
            "encoder.layers.*.attn.*": "4bit",
            "encoder.layers.0.*": "4bit",
            "encoder.layers.1.*": "4bit",
            "encoder.layers.26.*": "4bit",
            "encoder.layers.27.*": "4bit",
            "encoder.tok_embeddings": "3bit",
            "head.*": "4bit",
            "scorer.*": "fp16",
            "act_head.*": "fp16",
            "type_emb": "keep",
        },
        "group_size": 64,
        "fwht_block_size": 128,
        "scale_quant": "uint8_row",
        "polish_steps": 64,
        "polish_lr": 1e-4,
        "polish_scale_lr_mult": 2.0,
    },
    "balanced": {
        "description": "Balanced Laya (~195 MB): mid MLP 2.5bit, mid attn 3bit, boundary/head 4bit, emb 2bit, scorer/act fp16.",
        "default": "2.5bit",
        "rules": {
            "encoder.layers.*.mlp.*": "2.5bit",
            "encoder.layers.*.attn.*": "3bit",
            "encoder.layers.0.*": "4bit",
            "encoder.layers.1.*": "4bit",
            "encoder.layers.26.*": "4bit",
            "encoder.layers.27.*": "4bit",
            "encoder.tok_embeddings": "2bit",
            "head.*": "4bit",
            "scorer.*": "fp16",
            "act_head.*": "fp16",
            "type_emb": "keep",
        },
        "group_size": 64,
        "fwht_block_size": 128,
        "scale_quant": "uint8_row",
        "polish_steps": 96,
        "polish_lr": 1e-4,
        "polish_scale_lr_mult": 2.0,
    },
    "compact": {
        "description": "Compact Laya (~150 MB): mid MLP 2bit, mid attn 2.5bit, boundary 3bit, head 4bit, emb 2bit, scorer/act fp16.",
        "default": "2bit",
        "rules": {
            "encoder.layers.*.mlp.*": "2bit",
            "encoder.layers.*.attn.*": "2.5bit",
            "encoder.layers.0.*": "3bit",
            "encoder.layers.1.*": "3bit",
            "encoder.layers.26.*": "3bit",
            "encoder.layers.27.*": "3bit",
            "encoder.tok_embeddings": "2bit",
            "head.*": "4bit",
            "scorer.*": "fp16",
            "act_head.*": "fp16",
            "type_emb": "keep",
        },
        "group_size": 64,
        "fwht_block_size": 128,
        "scale_quant": "uint8_row",
        "polish_steps": 128,
        "polish_lr": 1.2e-4,
        "polish_scale_lr_mult": 2.5,
    },
}


# ---------------------------------------------------------------------------
# Encoding, Teacher Reference Caching, & Held-Out Evaluation
# ---------------------------------------------------------------------------


def encode_cases(
    tok: LayaTokenizer,
    cases: Sequence[DecisionCase],
    *,
    max_len: int = 1024,
    head_max_len: int = 256,
    local_window: int = 128,
    hidden_size: int = 1024,
) -> List[Dict[str, Any]]:
    encoded: List[Dict[str, Any]] = []
    for name, state, q in cases:
        ids, markers = build_laya_sequence(tok, state, q, max_len=max_len, head_max_len=head_max_len)
        qt = QTYPES[str(q["t"])]
        s = len(ids)
        m = len(markers)
        fb, sb = build_laya_attn_biases(s, local_window=local_window, valid_len=s)
        inp_ids = torch.tensor([ids], dtype=torch.long)
        qt_t = torch.tensor([qt], dtype=torch.long)
        m_pos = torch.tensor([markers], dtype=torch.long)
        m_mask = torch.ones((1, m), dtype=torch.bool)
        m_idx = m_pos[:, :, None].expand(1, m, hidden_size).contiguous()
        encoded.append(
            {
                "name": name,
                "qtype": qt,
                "num_options": m,
                "seq_len": s,
                "input_ids": inp_ids,
                "full_bias": fb,
                "slide_bias": sb,
                "qtype_t": qt_t,
                "marker_pos": m_pos,
                "marker_mask": m_mask,
                "marker_idx": m_idx,
            }
        )
    return encoded


def _run_encoded(model: LayaDecisionModel, item: Mapping[str, Any], dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inp_ids = item["input_ids"].to(dev)
    fb = item["full_bias"].to(dev)
    sb = item["slide_bias"].to(dev)
    qt_t = item["qtype_t"].to(dev)
    m_idx = item["marker_idx"].to(dev)
    m_mask = item["marker_mask"].to(dev)
    logits, pooled_cls = model.forward_decide(inp_ids, fb, sb, qt_t, m_idx)
    probs = calibrated_probs(
        logits,
        int(item["qtype"]),
        int(item["num_options"]),
        model.temperature_by_options,
        model.temperature,
    )
    feats = compute_act_features(logits.detach(), m_mask)
    act_in = torch.cat([pooled_cls, feats], dim=-1)
    act_logits = model.forward_act(act_in)
    return logits, probs, act_logits


@torch.no_grad()
def capture_teacher_refs(
    model: LayaDecisionModel,
    encoded: Sequence[Mapping[str, Any]],
    *,
    device: Optional[torch.device] = None,
) -> List[Dict[str, torch.Tensor]]:
    model.eval()
    dev = device or next(model.parameters()).device
    refs: List[Dict[str, torch.Tensor]] = []
    for item in encoded:
        logits, probs, act_logits = _run_encoded(model, item, dev)
        refs.append(
            {
                "logits": logits.detach().cpu(),
                "probs": probs.detach().cpu(),
                "act_logits": act_logits.detach().cpu(),
            }
        )
    return refs


@torch.no_grad()
def evaluate_laya(
    model: LayaDecisionModel,
    encoded: Sequence[Mapping[str, Any]],
    teacher_refs: Sequence[Mapping[str, torch.Tensor]],
    *,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    model.eval()
    dev = device or next(model.parameters()).device
    agree = 0
    act_agree = 0
    kls: List[float] = []
    max_p_errs: List[float] = []
    brier_diffs: List[float] = []
    n = len(encoded)
    t0 = time.perf_counter()

    for item, ref in zip(encoded, teacher_refs):
        _, probs, act_logits = _run_encoded(model, item, dev)
        p_s = probs[0].detach().cpu().float().clamp_min(1e-9)
        p_t = ref["probs"][0].float().clamp_min(1e-9)
        a_s = act_logits[0].detach().cpu().float()
        a_t = ref["act_logits"][0].float()

        pred_s = int(p_s.argmax().item())
        pred_t = int(p_t.argmax().item())
        agree += int(pred_s == pred_t)
        act_agree += int(int(a_s.argmax().item()) == int(a_t.argmax().item()))

        kl = float(torch.sum(p_t * (torch.log(p_t) - torch.log(p_s))).item())
        kls.append(max(0.0, kl))
        max_p_errs.append(float((p_s - p_t).abs().max().item()))
        # Brier divergence relative to teacher soft distribution
        brier_diffs.append(float(torch.sum((p_s - p_t) ** 2).item()))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_cases": n,
        "agreement_pct": round(100.0 * agree / max(1, n), 2),
        "agreement_str": f"{agree}/{n}",
        "act_agreement_pct": round(100.0 * act_agree / max(1, n), 2),
        "act_agreement_str": f"{act_agree}/{n}",
        "mean_kl": round(float(np.mean(kls)) if kls else 0.0, 6),
        "max_kl": round(float(np.max(kls)) if kls else 0.0, 6),
        "mean_max_prob_err": round(float(np.mean(max_p_errs)) if max_p_errs else 0.0, 6),
        "max_prob_err": round(float(np.max(max_p_errs)) if max_p_errs else 0.0, 6),
        "mean_brier_diff": round(float(np.mean(brier_diffs)) if brier_diffs else 0.0, 6),
        "eval_ms_per_case": round(elapsed_ms / max(1, n), 2),
    }


def optimize_laya_model(
    model: LayaDecisionModel,
    tok: LayaTokenizer,
    *,
    profile: str = "balanced",
    polish: bool = False,
    polish_steps: Optional[int] = None,
    device: str = "cpu",
    calib_cases: Sequence[DecisionCase] = CALIB_CASES,
    val_cases: Sequence[DecisionCase] = VAL_CASES,
    eval_cases: Sequence[DecisionCase] = EVAL_CASES,
) -> Dict[str, Any]:
    """Run full KIRI optimization (`Recipe.quantize` + optional `Recipe.polish`) and return report."""
    if profile not in LAYA_PROFILES:
        raise ValueError(f"Unknown Laya profile {profile!r}; choose from {sorted(LAYA_PROFILES)}")
    cfg = LAYA_PROFILES[profile]
    dev = torch.device("cpu" if device == "auto" else device)
    model = model.to(dev).eval()

    kw = dict(
        max_len=model.max_len,
        head_max_len=model.head_max_len,
        local_window=model.local_attention,
        hidden_size=model.hidden_size,
    )
    calib_enc = encode_cases(tok, calib_cases, **kw)
    val_enc = encode_cases(tok, val_cases, **kw)
    eval_enc = encode_cases(tok, eval_cases, **kw)

    print(f"[laya] Capturing FP32 teacher references ({len(calib_enc)} calib, {len(val_enc)} val, {len(eval_enc)} eval)...", flush=True)
    calib_refs = capture_teacher_refs(model, calib_enc, device=dev)
    val_refs = capture_teacher_refs(model, val_enc, device=dev)
    eval_refs = capture_teacher_refs(model, eval_enc, device=dev)
    size_before = kiri.physical_size_breakdown(model)
    print(f"[laya] Baseline size breakdown: {size_before}", flush=True)

    recipe = kiri.Recipe(model, name=f"laya-typed-decisions-{profile}", device=dev)

    def _calibrate(m: nn.Module) -> None:
        m.eval()
        with torch.no_grad():
            for item in calib_enc:
                _run_encoded(m, item, dev)  # type: ignore[arg-type]

    t_q0 = time.perf_counter()
    print(f"[laya] Running OBQ quantization profile={profile!r} ({cfg['description']})...", flush=True)
    recipe.quantize(
        default=cfg["default"],
        rules=cfg["rules"],
        calibrate=_calibrate,
        group_size=int(cfg["group_size"]),
        fwht_block_size=int(cfg["fwht_block_size"]),
        scale_quant=str(cfg["scale_quant"]),
        ecvq_lambda=0.0,
        min_in_features=16,
    )
    q_time = round(time.perf_counter() - t_q0, 2)
    zero_sgd_size = kiri.physical_size_breakdown(model)
    zero_sgd_eval = evaluate_laya(model, eval_enc, eval_refs, device=dev)
    print(f"[laya] Zero-SGD OBQ ({q_time}s) size={zero_sgd_size}", flush=True)
    print(f"[laya] Zero-SGD OBQ eval: {zero_sgd_eval}", flush=True)

    polish_info: Dict[str, Any] = {"enabled": False}
    steps = int(polish_steps) if polish_steps is not None else int(cfg["polish_steps"])
    if polish and steps > 0:
        print(f"[laya] Running validation-guarded Frozen-Code Polish (steps={steps})...", flush=True)

        def _step_loss(step_idx: int) -> torch.Tensor:
            idx = step_idx % len(calib_enc)
            item = calib_enc[idx]
            ref = calib_refs[idx]
            _, probs, _ = _run_encoded(model, item, dev)
            p_s = probs[0].clamp_min(1e-9)
            p_t = ref["probs"][0].to(dev).clamp_min(1e-9)
            kl = torch.sum(p_t * (torch.log(p_t) - torch.log(p_s)))
            brier = torch.sum((p_s - p_t) ** 2)
            return kl + 0.5 * brier

        @torch.no_grad()
        def _val_loss() -> float:
            model.eval()
            tot = 0.0
            for item, ref in zip(val_enc, val_refs):
                _, probs, _ = _run_encoded(model, item, dev)
                p_s = probs[0].clamp_min(1e-9)
                p_t = ref["probs"][0].to(dev).clamp_min(1e-9)
                tot += float(torch.sum(p_t * (torch.log(p_t) - torch.log(p_s))).item())
            return tot / max(1, len(val_enc))

        t_p0 = time.perf_counter()
        recipe.polish(
            loss_fn=_step_loss,
            val_fn=_val_loss,
            steps=steps,
            lr=float(cfg["polish_lr"]),
            scale_lr_mult=float(cfg["polish_scale_lr_mult"]),
            grad_accum=4,
            eval_every=max(16, steps // 4),
            tag=f"laya-{profile}",
        )
        polish_eval = evaluate_laya(model, eval_enc, eval_refs, device=dev)
        polish_info = {
            "enabled": True,
            "steps": steps,
            "elapsed_s": round(time.perf_counter() - t_p0, 2),
            "eval": polish_eval,
        }
        print(f"[laya] Post-polish eval: {polish_eval}", flush=True)

    final_size = kiri.physical_size_breakdown(model)
    final_eval = polish_info["eval"] if polish_info.get("enabled") else zero_sgd_eval
    return {
        "profile": profile,
        "quant_time_s": q_time,
        "size_before": size_before,
        "size_zero_sgd": zero_sgd_size,
        "size_final": final_size,
        "eval_zero_sgd": zero_sgd_eval,
        "polish": polish_info,
        "eval_final": final_eval,
    }


# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class LayaRecipe(ModelAdapter):
    name = "laya"
    description = "Laya Typed-Decisions (ModernBERT-large + 2-layer Pre-LN Decision Head, 421M)"
    default_function = "decide"
    default_ckpt = str(DEFAULT_MODEL_DIR)
    profiles = LAYA_PROFILES

    def _tokenizer(self, model_dir: Optional[Union[str, Path]] = None) -> LayaTokenizer:
        p = Path(model_dir or DEFAULT_MODEL_DIR).expanduser()
        return LayaTokenizer.from_model_dir(p)

    def load(self, ckpt: Union[str, Path], **kwargs: Any) -> LayaDecisionModel:
        p = Path(ckpt).expanduser()
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        return load_laya(p, device="cpu", dtype=torch.float32)

    def optimize(
        self,
        model: Any,
        *,
        profile: Optional[str] = None,
        polish: bool = False,
        device: str = "auto",
        out_dir: Optional[Union[str, Path]] = None,
        overrides: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> LayaDecisionModel:
        prof = profile or "balanced"
        tok = self._tokenizer(kwargs.get("ckpt") or DEFAULT_MODEL_DIR)
        optimize_laya_model(model, tok, profile=prof, polish=polish, device=device)
        return model

    def evaluate(self, model: Any, **kwargs: Any) -> Dict[str, Any]:
        tok = self._tokenizer(kwargs.get("ckpt") or DEFAULT_MODEL_DIR)
        ref_dir = Path(kwargs.get("ckpt") or DEFAULT_MODEL_DIR).expanduser()
        if not ref_dir.is_dir():
            return {}
        dev = torch.device(kwargs.get("device", "cpu"))
        teacher = load_laya(ref_dir, device=dev, dtype=torch.float32)
        eval_enc = encode_cases(
            tok,
            EVAL_CASES,
            max_len=model.max_len,
            head_max_len=model.head_max_len,
            local_window=model.local_attention,
            hidden_size=model.hidden_size,
        )
        refs = capture_teacher_refs(teacher, eval_enc, device=dev)
        return evaluate_laya(model, eval_enc, refs, device=dev)

    def export(
        self,
        model: Any,
        out_dir: Union[str, Path],
        *,
        activation_dtype: str = "f32",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        from examples.laya.export import export_laya_bundle

        mdir = Path(kwargs.get("model_dir") or DEFAULT_MODEL_DIR).expanduser()
        tok = self._tokenizer(mdir) if mdir.is_dir() else None
        return export_laya_bundle(
            model,
            out_dir,
            max_seq_len=int(kwargs.get("max_seq_len", model.max_len)),
            max_markers=int(kwargs.get("max_markers", 32)),
            activation_dtype=activation_dtype,
            model_dir=mdir if mdir.is_dir() else None,
            tokenizer=tok,
            preferred_backend=str(kwargs.get("preferred_backend", "cpu")),
        )

    def verify(
        self,
        model: Any,
        bundle_dir: Union[str, Path],
        *,
        device: str = "auto",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        from examples.laya.export import verify_laya_bundle

        mdir = Path(kwargs.get("model_dir") or DEFAULT_MODEL_DIR).expanduser()
        tok = self._tokenizer(mdir) if mdir.is_dir() else None
        return verify_laya_bundle(model, bundle_dir, tokenizer=tok, device=device)

    def bench_kwargs(self) -> Dict[str, Any]:
        return {"function": "decide", "seq_len": 64}


adapter = LayaRecipe()

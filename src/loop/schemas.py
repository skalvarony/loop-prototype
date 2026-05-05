"""Shared schemas for the LOOP system.

Three layers:

1. Domain entities — typed records of the CSV dataset (Merchant, Deal, ...).
2. Analytical types — what agents produce (RootCauseCluster, Impact, ActionPlan, ...).
3. Memo type — the final executive output of an end-to-end run.

Conventions:
- All money fields are USD floats.
- All timestamps are timezone-aware (UTC by default).
- All identifiers are strings to allow non-numeric IDs (e.g. "MR-2847").
- Enums are str-backed so they serialize cleanly to JSON / DuckDB.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# Enumerations
# ============================================================


class MerchantStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    SUSPENDED = "suspended"
    OFFBOARDED = "offboarded"


class QualityTrajectory(StrEnum):
    IMPROVING = "improving"
    STABLE = "stable"
    DECLINING = "declining"
    CRITICAL = "critical"


class DealStatus(StrEnum):
    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    EXPIRED = "expired"


class OrderStatus(StrEnum):
    PURCHASED = "purchased"
    REDEEMED = "redeemed"
    REFUNDED = "refunded"
    EXPIRED = "expired"


class ContactChannel(StrEnum):
    CHAT = "chat"
    EMAIL = "email"
    PHONE = "phone"


class ContactCategory(StrEnum):
    DEAL_QUALITY = "deal_quality"
    MERCHANT_ISSUE = "merchant_issue"
    REDEMPTION = "redemption"
    BILLING = "billing"
    OTHER = "other"


class ResolutionOutcome(StrEnum):
    RESOLVED_FIRST_CONTACT = "resolved_first_contact"
    RESOLVED_AFTER_TRANSFER = "resolved_after_transfer"
    REOPENED = "reopened"
    UNRESOLVED = "unresolved"


class EscalationSeverity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXEC = "exec"


class RootCauseCategory(StrEnum):
    """Closed taxonomy of root causes. New patterns surface via anomaly detection."""

    DEAL_MISCONFIGURATION = "deal_misconfiguration"
    MERCHANT_NOT_HONORING = "merchant_not_honoring"
    MERCHANT_UNRESPONSIVE = "merchant_unresponsive"
    REDEMPTION_FAILURE = "redemption_failure"
    POLICY_AMBIGUITY = "policy_ambiguity"
    BILLING_ERROR = "billing_error"
    AGENT_ERROR = "agent_error"
    UNKNOWN = "unknown"


class ActionType(StrEnum):
    """Concrete actions the system can recommend or execute."""

    DEAL_FIX = "deal_fix"
    DEAL_PAUSE = "deal_pause"
    MERCHANT_PAUSE = "merchant_pause"
    MERCHANT_SUSPEND = "merchant_suspend"
    MERCHANT_OUTREACH = "merchant_outreach"
    ALERT_SUPPLY_TEAM = "alert_supply_team"
    ALERT_PRODUCT_TEAM = "alert_product_team"
    NO_OP = "no_op"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ConfidenceLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


# ============================================================
# Domain entities (CSV records)
# ============================================================


class _BaseRecord(BaseModel):
    """Base for CSV-backed records. Forbids extra fields to catch schema drift."""

    model_config = ConfigDict(extra="forbid", frozen=False)


class Merchant(_BaseRecord):
    """One row of merchants.csv."""

    merchant_id: str
    name: str
    country: str
    category: str
    status: MerchantStatus
    quality_trajectory: QualityTrajectory
    contact_rate: float = Field(description="Avg CS contacts per 100 orders.")
    response_time_business_days: float
    onboarding_date: datetime
    last_updated: datetime


class Deal(_BaseRecord):
    """One row of deals.csv."""

    deal_id: str
    merchant_id: str
    title: str
    category: str
    is_final_sale: bool
    is_final_sale_misconfigured: bool
    defect_score: float = Field(ge=0, le=1, description="0 = perfect, 1 = worst.")
    has_ai_review_summary: bool
    customer_review_count: int
    status: DealStatus
    created_at: datetime
    last_updated: datetime


class Order(_BaseRecord):
    """One row of orders.csv."""

    order_id: str
    deal_id: str
    customer_id: str
    purchase_value_usd: float
    purchased_at: datetime
    status: OrderStatus
    refund_amount_usd: float = 0.0
    refunded_at: datetime | None = None
    redeemed_at: datetime | None = None


class CSContact(_BaseRecord):
    """One row of cs_contacts.csv."""

    contact_id: str
    order_id: str | None = None
    customer_id: str
    channel: ContactChannel
    category: ContactCategory
    opened_at: datetime
    closed_at: datetime | None = None
    resolution_outcome: ResolutionOutcome
    transfers: int = 0
    csat_score: int | None = Field(default=None, ge=1, le=5)
    agent_id: str | None = None


class Escalation(_BaseRecord):
    """One row of escalations.csv."""

    escalation_id: str
    contact_id: str | None = None
    order_id: str | None = None
    customer_id: str
    severity: EscalationSeverity
    root_cause: RootCauseCategory
    is_repeat_root_cause: bool
    is_preventable: bool
    cost_usd: float = 0.0
    opened_at: datetime
    resolved_at: datetime | None = None
    notes: str = ""


class ChatbotSession(_BaseRecord):
    """One row of chatbot_sessions.csv."""

    session_id: str
    customer_id: str
    intent: str
    deflected: bool
    is_false_deflection: bool
    frustration_score: float = Field(ge=0, le=1)
    duration_seconds: int
    started_at: datetime


# ============================================================
# Analytical types (agent outputs)
# ============================================================


class RootCauseCluster(BaseModel):
    """A cluster of escalations sharing the same root cause and pattern."""

    cluster_id: str
    root_cause: RootCauseCategory
    escalation_ids: list[str]
    affected_merchant_ids: list[str] = Field(default_factory=list)
    affected_deal_ids: list[str] = Field(default_factory=list)
    severity: Severity
    detected_at: datetime
    description: str = Field(description="Human-readable summary of the pattern.")
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


class Impact(BaseModel):
    """Estimated business impact of a cluster or proposed action."""

    direct_cost_usd: float = Field(description="Already incurred: refunds, agent time, exec time.")
    blast_radius_orders: int = Field(description="Orders at risk if not addressed.")
    projected_30d_cost_usd: float = Field(description="Estimated cost in next 30 days if no action.")
    confidence: ConfidenceLevel
    assumptions: list[str] = Field(default_factory=list)


class DraftedContent(BaseModel):
    """The concrete operational content the system would deliver to the
    target system / human / team if executed (mocked, never sent in the
    prototype). Generated by ActionDrafter."""

    channel: Literal[
        "email",
        "slack",
        "jira_ticket",
        "internal_note",
        "system_command",
    ] = Field(description="Where this would be delivered in production.")
    recipient: str = Field(description="Human-readable recipient: e.g. 'Product team', 'Merchant_1847', '#supply-alerts'.")
    subject: str = Field(description="One-line subject / title.")
    body: str = Field(description="Full message body, ready to send.")


class ProposedAction(BaseModel):
    """A single concrete action recommended or executed by the system."""

    action_id: str
    action_type: ActionType
    target_id: str = Field(description="Merchant or deal ID being acted upon.")
    target_type: Literal["merchant", "deal", "team", "system"] = "merchant"
    rationale: str
    confidence: ConfidenceLevel
    requires_human_approval: bool
    risk_level: Severity
    estimated_impact_usd: float = 0.0
    produced_by_agent: str | None = Field(
        default=None,
        description="The sub-agent that produced this action "
                    "(deal_auditor, merchant_health_monitor, chatbot_intelligence). "
                    "Used by the UI to surface action provenance.",
    )
    drafted_content: DraftedContent | None = Field(
        default=None,
        description="Concrete content for the action (email body, ticket text, etc.). "
                    "Populated by ActionDrafter after the router builds the plan; mocked, never sent.",
    )


class ActionPlan(BaseModel):
    """A bundle of actions emitted by the cross-stream router for a given cluster."""

    plan_id: str
    cluster_id: str
    actions: list[ProposedAction]
    rationale: str
    created_at: datetime


class AgentDecision(BaseModel):
    """Trace record of any agent invocation. Used for the decision trail in the memo."""

    agent_name: str
    decision_id: str
    timestamp: datetime
    input_summary: str
    output_summary: str
    confidence: ConfidenceLevel
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class EscalationAnalysis(BaseModel):
    """Output of the EscalationClassifier agent.

    Enriches a raw escalation with a validated taxonomy assignment, severity
    judgement, preventability assessment, and a recommended next action that
    downstream agents can consume.
    """

    escalation_id: str
    root_cause: RootCauseCategory
    confidence: ConfidenceLevel
    severity_assessment: Severity
    is_preventable: bool
    short_summary: str = Field(description="One-sentence narrative of the issue.")
    recommended_next_action: ActionType
    reasoning: str = Field(description="Brief explanation supporting the classification.")


# ============================================================
# Final report
# ============================================================


class ExecutiveMemo(BaseModel):
    """Final output of an end-to-end LOOP run."""

    memo_id: str
    generated_at: datetime
    title: str
    cluster: RootCauseCluster
    impact: Impact
    triggered_actions: list[ProposedAction] = Field(default_factory=list)
    pending_human_approval: list[ProposedAction] = Field(default_factory=list)
    summary_markdown: str
    decision_trail: list[AgentDecision] = Field(default_factory=list)

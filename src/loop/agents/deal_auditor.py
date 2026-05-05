"""DealAuditor — investigates a list of deals and proposes corrective actions.

Invoked by the CrossStreamRouter (L9) when a cluster's affected deals warrant
investigation. Pulls deal metadata via SQL and asks Claude to propose specific,
risk-rated actions.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

from anthropic import Anthropic

from loop.data.loader import Dataset
from loop.schemas import (
    ActionType,
    AgentDecision,
    ConfidenceLevel,
    ProposedAction,
    Severity,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """\
You are the DealAuditor inside LOOP. You receive a set of deals that may be
contributing to a cluster of customer escalations. Your job is to inspect each
deal's metadata and propose concrete corrective actions.

Allowed action_type values:
- deal_fix: edit the deal's configuration (Final Sale flag, copy, policy text)
- deal_pause: halt new orders on the deal until reviewed by a human
- alert_product_team: route the deal to the product team because the issue is platform-level

Rules:
- One action per deal at most. If the deal looks healthy, omit it (no `no_op`
  filler).
- Set requires_human_approval=true for `deal_pause` and any `deal_fix` that
  changes a Final Sale flag. Other fixes can run autonomously below medium
  risk.
- risk_level: low for cosmetic copy edits, medium for policy edits, high for
  pausing a top-revenue deal.
- rationale must cite the specific signal (e.g. "is_final_sale_misconfigured
  and defect_score 0.78") rather than a generic complaint.
- Never invent fields not present in the input.
"""


class DealAuditor:
    """Investigate deals affected by a cluster and propose corrective actions."""

    name = "deal_auditor"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []

    def audit(self, deal_ids: list[str], dataset: Dataset) -> list[ProposedAction]:
        if not deal_ids:
            return []
        started = time.perf_counter()

        deal_rows = self._fetch_deals(dataset, deal_ids)
        if not deal_rows:
            return []

        actions = self._propose_actions(deal_rows)
        self._record(deal_ids, actions, time.perf_counter() - started)
        return actions

    # ------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------

    def _fetch_deals(self, dataset: Dataset, deal_ids: list[str]) -> list[dict]:
        placeholders = ",".join(["?"] * len(deal_ids))
        return dataset.query(
            f"""
            SELECT
                deal_id, merchant_id, title, category,
                is_final_sale, is_final_sale_misconfigured,
                defect_score, has_ai_review_summary, customer_review_count,
                status
            FROM deals
            WHERE deal_id IN ({placeholders})
            """,
            params=deal_ids,
        )

    def _propose_actions(self, deal_rows: list[dict]) -> list[ProposedAction]:
        tool = {
            "name": "submit_deal_actions",
            "description": "Submit a list of corrective actions, one per problematic deal at most.",
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["actions"],
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": _action_schema(allowed_types=("deal_fix", "deal_pause", "alert_product_team")),
                    }
                },
            },
        }

        user_text = (
            "Audit the following deals and propose corrective actions.\n\n"
            + "\n".join(_format_deal(d) for d in deal_rows)
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_deal_actions"},
            messages=[{"role": "user", "content": user_text}],
        )
        usage = getattr(response, "usage", None)
        self._last_usage = (
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_deal_actions":
                payload = dict(block.input)
                return [
                    _build_action(item, default_target_type="deal", produced_by="deal_auditor")
                    for item in payload.get("actions", [])
                ]
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(
        self, deal_ids: list[str], actions: list[ProposedAction], duration_s: float
    ) -> None:
        in_tokens, out_tokens = getattr(self, "_last_usage", (0, 0))
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"audited {len(deal_ids)} deals",
                output_summary=f"proposed {len(actions)} actions",
                confidence=ConfidenceLevel.MEDIUM,
                duration_ms=int(duration_s * 1000),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                model=self.model,
            )
        )


# ----------------------------------------------------------------
# Helpers shared between deal/merchant agents
# ----------------------------------------------------------------


def _action_schema(*, allowed_types: tuple[str, ...]) -> dict:
    """Inline schema for a single ProposedAction with constrained action_type."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "action_id",
            "action_type",
            "target_id",
            "rationale",
            "confidence",
            "requires_human_approval",
            "risk_level",
        ],
        "properties": {
            "action_id": {"type": "string"},
            "action_type": {"type": "string", "enum": list(allowed_types)},
            "target_id": {"type": "string"},
            "rationale": {"type": "string"},
            "confidence": {
                "type": "string",
                "enum": [c.value for c in ConfidenceLevel],
            },
            "requires_human_approval": {"type": "boolean"},
            "risk_level": {
                "type": "string",
                "enum": [s.value for s in Severity],
            },
            "estimated_impact_usd": {"type": "number"},
        },
    }


def _build_action(
    item: dict,
    *,
    default_target_type: str,
    produced_by: str | None = None,
) -> ProposedAction:
    return ProposedAction(
        action_id=item.get("action_id") or f"AC-{uuid.uuid4().hex[:8]}",
        action_type=ActionType(item["action_type"]),
        target_id=item["target_id"],
        target_type=item.get("target_type", default_target_type),
        rationale=item["rationale"],
        confidence=ConfidenceLevel(item["confidence"]),
        requires_human_approval=bool(item["requires_human_approval"]),
        risk_level=Severity(item["risk_level"]),
        estimated_impact_usd=float(item.get("estimated_impact_usd") or 0.0),
        produced_by_agent=produced_by,
    )


def _format_deal(d: dict) -> str:
    return (
        f"- deal_id={d['deal_id']} merchant_id={d['merchant_id']} "
        f"category={d['category']} status={d['status']}\n"
        f"  is_final_sale={d['is_final_sale']} "
        f"is_final_sale_misconfigured={d['is_final_sale_misconfigured']}\n"
        f"  defect_score={d['defect_score']} reviews={d['customer_review_count']} "
        f"has_ai_review_summary={d['has_ai_review_summary']}"
    )


__all__ = ["DealAuditor"]

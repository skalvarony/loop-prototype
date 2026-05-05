"""MerchantHealthMonitor — investigates merchants and proposes consequences.

Invoked by the CrossStreamRouter (L9) when a cluster implicates specific
merchants. Pulls merchant metadata + recent escalation history via SQL and
asks Claude to recommend appropriate consequences (pause, suspend, outreach,
alert supply).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

from anthropic import Anthropic

from loop.agents.deal_auditor import _action_schema, _build_action
from loop.data.loader import Dataset
from loop.schemas import (
    AgentDecision,
    ConfidenceLevel,
    ProposedAction,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """\
You are the MerchantHealthMonitor inside LOOP. You receive a set of merchants
implicated in a cluster of customer escalations. Your job is to inspect each
merchant's metadata plus their recent escalation history and propose the most
appropriate consequence.

Allowed action_type values:
- merchant_outreach: send a structured communication to the merchant (must be
  drafted upstream by another agent, you only propose the action)
- merchant_pause: halt new orders on the merchant for a defined window
- merchant_suspend: remove the merchant from the platform pending review
- alert_supply_team: escalate to the supply team for human investigation

Rules:
- Suspend only when quality_trajectory is `critical` AND escalation count is
  high. Otherwise prefer pause + outreach.
- Always set requires_human_approval=true for suspend. Pause can be autonomous
  for low-tier merchants but should require approval for high-volume ones.
- One action per merchant at most. Skip merchants whose data does not justify
  any action.
- rationale must cite a specific signal (trajectory, response time, escalation
  count) rather than generic complaints.
- Never invent merchants or fields.
"""


class MerchantHealthMonitor:
    """Investigate merchants and propose consequences (pause, suspend, outreach)."""

    name = "merchant_health_monitor"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []

    def monitor(self, merchant_ids: list[str], dataset: Dataset) -> list[ProposedAction]:
        if not merchant_ids:
            return []
        started = time.perf_counter()

        merchant_rows = self._fetch_merchants(dataset, merchant_ids)
        if not merchant_rows:
            return []

        actions = self._propose_actions(merchant_rows)
        self._record(merchant_ids, actions, time.perf_counter() - started)
        return actions

    # ------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------

    def _fetch_merchants(self, dataset: Dataset, merchant_ids: list[str]) -> list[dict]:
        placeholders = ",".join(["?"] * len(merchant_ids))
        return dataset.query(
            f"""
            SELECT
                m.merchant_id, m.name, m.country, m.category,
                m.status, m.quality_trajectory,
                m.contact_rate, m.response_time_business_days,
                COALESCE(escalation_counts.n_escalations, 0) AS recent_escalations,
                COALESCE(escalation_counts.total_cost, 0) AS recent_escalation_cost
            FROM merchants m
            LEFT JOIN (
                SELECT d.merchant_id,
                       COUNT(*) AS n_escalations,
                       SUM(e.cost_usd) AS total_cost
                FROM escalations e
                JOIN orders o ON o.order_id = e.order_id
                JOIN deals d ON d.deal_id = o.deal_id
                GROUP BY d.merchant_id
            ) escalation_counts ON escalation_counts.merchant_id = m.merchant_id
            WHERE m.merchant_id IN ({placeholders})
            """,
            params=merchant_ids,
        )

    def _propose_actions(self, merchant_rows: list[dict]) -> list[ProposedAction]:
        tool = {
            "name": "submit_merchant_actions",
            "description": "Submit a list of consequences, one per merchant at most.",
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["actions"],
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": _action_schema(
                            allowed_types=(
                                "merchant_outreach",
                                "merchant_pause",
                                "merchant_suspend",
                                "alert_supply_team",
                            )
                        ),
                    }
                },
            },
        }

        user_text = (
            "Investigate the following merchants and propose appropriate consequences.\n\n"
            + "\n".join(_format_merchant(m) for m in merchant_rows)
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_merchant_actions"},
            messages=[{"role": "user", "content": user_text}],
        )
        usage = getattr(response, "usage", None)
        self._last_usage = (
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_merchant_actions":
                payload = dict(block.input)
                return [
                    _build_action(item, default_target_type="merchant", produced_by="merchant_health_monitor")
                    for item in payload.get("actions", [])
                ]
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(
        self, merchant_ids: list[str], actions: list[ProposedAction], duration_s: float
    ) -> None:
        in_tokens, out_tokens = getattr(self, "_last_usage", (0, 0))
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"monitored {len(merchant_ids)} merchants",
                output_summary=f"proposed {len(actions)} actions",
                confidence=ConfidenceLevel.MEDIUM,
                duration_ms=int(duration_s * 1000),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                model=self.model,
            )
        )


def _format_merchant(m: dict) -> str:
    return (
        f"- merchant_id={m['merchant_id']} name={m['name']!r} "
        f"country={m['country']} category={m['category']}\n"
        f"  status={m['status']} quality_trajectory={m['quality_trajectory']}\n"
        f"  contact_rate={m['contact_rate']} "
        f"response_time_business_days={m['response_time_business_days']}\n"
        f"  recent_escalations={m['recent_escalations']} "
        f"recent_escalation_cost=${m['recent_escalation_cost']}"
    )


__all__ = ["MerchantHealthMonitor"]

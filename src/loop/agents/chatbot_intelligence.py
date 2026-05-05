"""ChatbotIntelligenceAgent — surfaces failing chatbot intents.

Invoked by the CrossStreamRouter (L9) when a cluster's root cause is
chatbot-adjacent (redemption_failure, policy_ambiguity) or when the router
wants to know whether the bot is leaking customers into escalation.

Hybrid SQL + LLM design:

- SQL aggregates chatbot_sessions by intent: total sessions, false deflection
  rate, and how often customers go on to escalate after a false deflection.
- LLM reasons over the top failing intents and proposes concrete
  `alert_product_team` actions, one per intent, with a rationale that cites
  the false-deflection rate and the escalation-after-deflection signal.

If `cluster_customer_ids` is provided, the analysis is scoped to those
customers (i.e. "which intents failed THIS cluster's customers"). Otherwise
the agent looks at the global signal across all chatbot sessions.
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

MIN_SESSIONS_PER_INTENT = 100
TOP_N_INTENTS = 5

SYSTEM_PROMPT = """\
You are the ChatbotIntelligenceAgent inside LOOP. You receive a per-intent
breakdown of chatbot performance, focused on intents where the bot reports
"deflected" (resolved without human handoff) but the customer was actually
left frustrated, gave up, or later escalated. Your job is to propose
`alert_product_team` actions that flag the worst-performing intents to the
team that owns the bot.

Allowed action_type values:
- alert_product_team: route the failing intent to the bot's owning product
  team for prompt revision, intent-router tuning, or escalation-path fix.

Rules:
- One action per intent at most. Skip intents that are clearly healthy
  (low false-deflection rate AND low escalation-after-deflection).
- Order proposed actions by severity: highest false-deflection rate first,
  ties broken by absolute count of false deflections.
- requires_human_approval=false (the alert is itself a notification, not a
  destructive action).
- risk_level: low for cosmetic prompt edits, medium for routing changes that
  alter who handles a given intent, high if the intent is also producing
  executive escalations.
- rationale must cite the specific intent, the false-deflection rate, and
  the count of customers who escalated after a false deflection. No generic
  language.
- target_id should be formatted as `bot.intent.<intent_name>` so downstream
  tooling can route the alert.
- target_type must be "system".
- Never invent intents not present in the input.
"""


class ChatbotIntelligenceAgent:
    """Surface failing chatbot intents and propose fixes."""

    name = "chatbot_intelligence"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []

    def analyze(
        self,
        dataset: Dataset,
        cluster_customer_ids: list[str] | None = None,
    ) -> list[ProposedAction]:
        started = time.perf_counter()

        scoped = bool(cluster_customer_ids)
        intent_rows = self._fetch_intent_stats(dataset, cluster_customer_ids)
        if not intent_rows and scoped:
            # Cluster customers have no chatbot history; fall back to global signal.
            intent_rows = self._fetch_intent_stats(dataset, None)
            scoped = False

        if not intent_rows:
            self._record(0, 0, time.perf_counter() - started, scoped=scoped)
            return []

        actions = self._propose_actions(intent_rows)
        self._record(
            len(intent_rows), len(actions), time.perf_counter() - started,
            scoped=scoped,
        )
        return actions

    # ------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------

    def _fetch_intent_stats(
        self,
        dataset: Dataset,
        cluster_customer_ids: list[str] | None,
    ) -> list[dict]:
        """Per-intent: total sessions, false deflection rate, post-FD escalations."""
        if cluster_customer_ids:
            placeholders = ",".join(["?"] * len(cluster_customer_ids))
            scope_clause = f"WHERE cs.customer_id IN ({placeholders})"
            params: list = list(cluster_customer_ids)
        else:
            scope_clause = ""
            params = []

        rows = dataset.query(
            f"""
            WITH scoped_sessions AS (
                SELECT cs.session_id, cs.customer_id, cs.intent,
                       cs.deflected, cs.is_false_deflection,
                       cs.frustration_score, cs.started_at
                FROM chatbot_sessions cs
                {scope_clause}
            ),
            stats AS (
                SELECT
                    s.intent,
                    COUNT(*) AS total_sessions,
                    SUM(CASE WHEN s.is_false_deflection THEN 1 ELSE 0 END)
                        AS false_deflections,
                    100.0 * SUM(CASE WHEN s.is_false_deflection THEN 1 ELSE 0 END)
                        / COUNT(*) AS false_deflection_rate,
                    AVG(s.frustration_score) AS avg_frustration_score,
                    SUM(
                        CASE
                            WHEN s.is_false_deflection AND EXISTS (
                                SELECT 1 FROM escalations e
                                WHERE e.customer_id = s.customer_id
                                  AND e.opened_at >= s.started_at
                            ) THEN 1 ELSE 0
                        END
                    ) AS escalations_after_false_deflection
                FROM scoped_sessions s
                GROUP BY s.intent
            )
            SELECT *
            FROM stats
            WHERE total_sessions >= ?
            ORDER BY false_deflection_rate DESC, false_deflections DESC
            LIMIT ?
            """,
            params=[*params, MIN_SESSIONS_PER_INTENT, TOP_N_INTENTS],
        )
        return rows

    def _propose_actions(self, intent_rows: list[dict]) -> list[ProposedAction]:
        tool = {
            "name": "submit_chatbot_actions",
            "description": (
                "Submit a list of alert_product_team actions, one per failing "
                "intent at most."
            ),
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["actions"],
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": _action_schema(allowed_types=("alert_product_team",)),
                    }
                },
            },
        }

        user_text = (
            "Top failing chatbot intents (sorted by false deflection rate). "
            "Propose alert_product_team actions for the worst-performing intents.\n\n"
            + "\n".join(_format_intent(r) for r in intent_rows)
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_chatbot_actions"},
            messages=[{"role": "user", "content": user_text}],
        )
        usage = getattr(response, "usage", None)
        self._last_usage = (
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_chatbot_actions":
                payload = dict(block.input)
                return [
                    _build_action(item, default_target_type="system", produced_by="chatbot_intelligence")
                    for item in payload.get("actions", [])
                ]
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(
        self,
        n_intents: int,
        n_actions: int,
        duration_s: float,
        *,
        scoped: bool,
    ) -> None:
        in_tokens, out_tokens = getattr(self, "_last_usage", (0, 0))
        scope_tag = "cluster-scoped" if scoped else "global"
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"analyzed {n_intents} intents ({scope_tag})",
                output_summary=f"proposed {n_actions} actions",
                confidence=ConfidenceLevel.MEDIUM,
                duration_ms=int(duration_s * 1000),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                model=self.model,
            )
        )


def _format_intent(r: dict) -> str:
    return (
        f"- intent={r['intent']!r} sessions={r['total_sessions']}\n"
        f"  false_deflections={r['false_deflections']} "
        f"false_deflection_rate={r['false_deflection_rate']:.1f}%\n"
        f"  avg_frustration_score={r['avg_frustration_score']:.2f} "
        f"escalations_after_false_deflection={r['escalations_after_false_deflection']}"
    )


__all__ = ["ChatbotIntelligenceAgent"]

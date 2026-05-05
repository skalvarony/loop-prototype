"""CrossStreamRouter — the L9 component.

Given a RootCauseCluster and its Impact, the router decides which downstream
agents to invoke. It does NOT follow a hard-coded workflow. The model is given
four tools (invoke_deal_auditor, invoke_merchant_health_monitor,
invoke_chatbot_intelligence, submit_action_plan) and reasons turn by turn
about which to call based on the cluster characteristics and the results of
previous tool calls.

This is the "agents-calling-agents" behaviour the case study asks for at L9.
The DealAuditor, MerchantHealthMonitor, and ChatbotIntelligenceAgent are
themselves LLM-backed agents, so each tool call here triggers another agent
loop downstream — the actions returned to the router are produced by another
instance of Claude reasoning over the targeted data.

Implementation pattern: standard multi-turn tool-use loop with
`messages.create` calls and tool_result feedback. Capped at MAX_TURNS to
prevent infinite loops.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

from anthropic import Anthropic

from loop.agents.chatbot_intelligence import ChatbotIntelligenceAgent
from loop.agents.deal_auditor import DealAuditor
from loop.agents.merchant_health_monitor import MerchantHealthMonitor
from loop.data.loader import Dataset
from loop.schemas import (
    ActionPlan,
    ActionType,
    AgentDecision,
    ConfidenceLevel,
    Impact,
    ProposedAction,
    RootCauseCluster,
    Severity,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")
MAX_TURNS = 6


SYSTEM_PROMPT = """\
You are the CrossStreamRouter inside LOOP, the L9 orchestrator that decides
how to respond to a confirmed cluster of repeating customer escalations.

You have four tools available:

1. invoke_deal_auditor(deal_ids: list[str])
     Triggers the DealAuditor sub-agent on a set of deals. It returns a list
     of ProposedAction items targeting deals (deal_fix, deal_pause, alert_product_team).

2. invoke_merchant_health_monitor(merchant_ids: list[str])
     Triggers the MerchantHealthMonitor sub-agent on a set of merchants. It
     returns a list of ProposedAction items targeting merchants
     (merchant_outreach, merchant_pause, merchant_suspend, alert_supply_team).

3. invoke_chatbot_intelligence()
     Triggers the ChatbotIntelligenceAgent. It analyzes chatbot sessions per
     intent, surfaces intents with high false-deflection rates (the bot
     reports "resolved" but the customer was actually frustrated or
     escalated), and returns alert_product_team actions targeting the worst
     intents. No arguments needed; the agent reasons over the chatbot dataset.

4. submit_action_plan(rationale: str)
     Final step. Aggregates everything into the ActionPlan returned to the
     orchestrator. You must call this exactly once at the end.

Decision rules:
- If the cluster's root cause is deal-related (deal_misconfiguration,
  policy_ambiguity, redemption_failure due to deal config) and there are
  affected_deal_ids, invoke the DealAuditor.
- If the cluster implicates merchants (merchant_not_honoring,
  merchant_unresponsive) and there are affected_merchant_ids, invoke the
  MerchantHealthMonitor.
- Invoke the ChatbotIntelligenceAgent when the cluster's root cause is
  redemption_failure or policy_ambiguity (the bot is plausibly leaking
  customers into escalation), or when severity is high/critical and no
  obvious deal/merchant fix would prevent recurrence. The bot fix is a
  Stream-6 prevention lever and complements deal/merchant actions.
- You may invoke multiple sub-agents when multiple signals are strong.
- Aggregate all returned actions into the final action_plan. Do not modify
  individual action fields; treat sub-agent outputs as authoritative.
- The rationale you write into submit_action_plan should explain your routing
  choice in two sentences max, citing the cluster's evidence.
- Cap each sub-agent invocation to at most 8 deal_ids or 8 merchant_ids to
  keep latency and token usage bounded.
"""


class CrossStreamRouter:
    """L9 router: decides which sub-agents to invoke and aggregates results."""

    name = "cross_stream_router"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        deal_auditor: DealAuditor | None = None,
        merchant_health_monitor: MerchantHealthMonitor | None = None,
        chatbot_intelligence: ChatbotIntelligenceAgent | None = None,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.deal_auditor = deal_auditor or DealAuditor(client=self.client, model=self.model)
        self.merchant_health_monitor = merchant_health_monitor or MerchantHealthMonitor(
            client=self.client, model=self.model
        )
        self.chatbot_intelligence = chatbot_intelligence or ChatbotIntelligenceAgent(
            client=self.client, model=self.model
        )
        self.decisions: list[AgentDecision] = []

    def route(
        self, cluster: RootCauseCluster, impact: Impact, dataset: Dataset
    ) -> ActionPlan:
        started = time.perf_counter()

        tools = self._tools()
        messages: list[dict] = [
            {"role": "user", "content": self._initial_user_message(cluster, impact)}
        ]

        collected_actions: list[ProposedAction] = []
        final_payload: dict | None = None
        accumulated_in = 0
        accumulated_out = 0

        for turn in range(MAX_TURNS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
            )

            usage = getattr(response, "usage", None)
            if usage:
                accumulated_in += getattr(usage, "input_tokens", 0)
                accumulated_out += getattr(usage, "output_tokens", 0)

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Should have invoked submit_action_plan by now.
                break

            tool_results: list[dict] = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = dict(block.input)

                if tool_name == "invoke_deal_auditor":
                    deal_ids = tool_input.get("deal_ids", [])[:8]
                    actions = self.deal_auditor.audit(deal_ids, dataset)
                    collected_actions.extend(actions)
                    tool_results.append(
                        _tool_result_block(
                            block.id,
                            {
                                "actions_returned": [a.model_dump(mode="json") for a in actions],
                                "n_actions": len(actions),
                            },
                        )
                    )

                elif tool_name == "invoke_merchant_health_monitor":
                    merchant_ids = tool_input.get("merchant_ids", [])[:8]
                    actions = self.merchant_health_monitor.monitor(merchant_ids, dataset)
                    collected_actions.extend(actions)
                    tool_results.append(
                        _tool_result_block(
                            block.id,
                            {
                                "actions_returned": [a.model_dump(mode="json") for a in actions],
                                "n_actions": len(actions),
                            },
                        )
                    )

                elif tool_name == "invoke_chatbot_intelligence":
                    actions = self.chatbot_intelligence.analyze(dataset)
                    collected_actions.extend(actions)
                    tool_results.append(
                        _tool_result_block(
                            block.id,
                            {
                                "actions_returned": [a.model_dump(mode="json") for a in actions],
                                "n_actions": len(actions),
                            },
                        )
                    )

                elif tool_name == "submit_action_plan":
                    final_payload = tool_input
                    tool_results.append(
                        _tool_result_block(block.id, {"accepted": True})
                    )

                else:
                    tool_results.append(
                        _tool_result_block(
                            block.id, {"error": f"unknown tool {tool_name}"}, is_error=True
                        )
                    )

            if final_payload is not None:
                # The router has finalized; we exit even if the model would have continued.
                break

            messages.append({"role": "user", "content": tool_results})

        plan = self._build_plan(cluster, collected_actions, final_payload)
        self._record(cluster, plan, time.perf_counter() - started, accumulated_in, accumulated_out)
        return plan

    # ------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------

    def _initial_user_message(self, cluster: RootCauseCluster, impact: Impact) -> str:
        return (
            f"Cluster to act on:\n"
            f"  cluster_id: {cluster.cluster_id}\n"
            f"  root_cause: {cluster.root_cause.value}\n"
            f"  severity: {cluster.severity.value}\n"
            f"  description: {cluster.description}\n"
            f"  affected_deal_ids ({len(cluster.affected_deal_ids)}): {cluster.affected_deal_ids[:8]}\n"
            f"  affected_merchant_ids ({len(cluster.affected_merchant_ids)}): {cluster.affected_merchant_ids[:8]}\n"
            f"  escalations_in_cluster: {len(cluster.escalation_ids)}\n\n"
            f"Impact assessment:\n"
            f"  direct_cost_usd: ${impact.direct_cost_usd:,.2f}\n"
            f"  blast_radius_orders: {impact.blast_radius_orders}\n"
            f"  projected_30d_cost_usd: ${impact.projected_30d_cost_usd:,.0f}\n\n"
            "Decide which sub-agents to invoke, then submit the final action plan."
        )

    def _tools(self) -> list[dict]:
        return [
            {
                "name": "invoke_deal_auditor",
                "description": (
                    "Trigger the DealAuditor sub-agent. Pass the deal IDs you want "
                    "investigated. Returns proposed corrective actions per deal."
                ),
                "input_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["deal_ids"],
                    "properties": {
                        "deal_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 8,
                        }
                    },
                },
            },
            {
                "name": "invoke_merchant_health_monitor",
                "description": (
                    "Trigger the MerchantHealthMonitor sub-agent. Pass the merchant IDs "
                    "to investigate. Returns proposed consequences per merchant."
                ),
                "input_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["merchant_ids"],
                    "properties": {
                        "merchant_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 8,
                        }
                    },
                },
            },
            {
                "name": "invoke_chatbot_intelligence",
                "description": (
                    "Trigger the ChatbotIntelligenceAgent. No arguments. Returns "
                    "alert_product_team actions for chatbot intents with high "
                    "false-deflection rates. Use when the cluster's root cause "
                    "is redemption_failure or policy_ambiguity, or when bot "
                    "leakage is a plausible upstream contributor."
                ),
                "input_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                },
            },
            {
                "name": "submit_action_plan",
                "description": (
                    "Finalize the action plan. Call exactly once after all sub-agent "
                    "invocations. Pass a 1-2 sentence rationale explaining the routing choice."
                ),
                "input_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["rationale"],
                    "properties": {
                        "rationale": {"type": "string"},
                    },
                },
            },
        ]

    def _build_plan(
        self,
        cluster: RootCauseCluster,
        collected_actions: list[ProposedAction],
        final_payload: dict | None,
    ) -> ActionPlan:
        rationale = (final_payload or {}).get(
            "rationale",
            "Router exited without finalizing; using collected actions as best-effort plan.",
        )
        return ActionPlan(
            plan_id=f"PL-{uuid.uuid4().hex[:8]}",
            cluster_id=cluster.cluster_id,
            actions=collected_actions,
            rationale=rationale,
            created_at=datetime.utcnow(),
        )

    def _record(
        self,
        cluster: RootCauseCluster,
        plan: ActionPlan,
        duration_s: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        autonomous = sum(1 for a in plan.actions if not a.requires_human_approval)
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"cluster={cluster.cluster_id}",
                output_summary=(
                    f"actions={len(plan.actions)} autonomous={autonomous} "
                    f"requires_approval={len(plan.actions) - autonomous}"
                ),
                confidence=ConfidenceLevel.HIGH if plan.actions else ConfidenceLevel.LOW,
                duration_ms=int(duration_s * 1000),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=self.model,
            )
        )


def _tool_result_block(
    tool_use_id: str, content: dict, *, is_error: bool = False
) -> dict:
    block = {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": json.dumps(content, default=str),
    }
    if is_error:
        block["is_error"] = True
    return block


__all__ = ["CrossStreamRouter", "MAX_TURNS"]

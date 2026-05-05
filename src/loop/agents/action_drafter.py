"""ActionDrafter — turns each ProposedAction into the concrete content that
would actually be delivered to the target system / human / team in production.

Where the rest of the pipeline answers *what to do and why*, this agent
answers *what message would the recipient see*. For a `merchant_outreach`,
that's the email body. For an `alert_product_team`, that's the Jira ticket
description. For a `merchant_pause`, that's the internal note + the
notification to the supply team.

Side effects are still mocked — the drafted content is persisted in the
plan / memo and shown in the UI, but nothing is sent. The point is to
remove the gap between "the system decided this" and "this is what would
land on someone's screen". A reviewer can read the drafts and judge the
quality of the system's communication, not just its decisions.

Pattern: single-turn tool_use. ONE LLM call drafts content for *all*
actions in the plan in a single batched request, keeping cost predictable
(~$0.02 per pipeline run regardless of how many actions).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

from anthropic import Anthropic

from loop.schemas import (
    ActionPlan,
    AgentDecision,
    ConfidenceLevel,
    DraftedContent,
    Impact,
    ProposedAction,
    RootCauseCluster,
)

# ActionDrafter writes bounded prose (email body, Jira ticket, Slack message)
# following clear channel conventions defined in the system prompt. That's
# inside Haiku's sweet-spot; using Sonnet here would burn ~3× the budget on
# a task that doesn't benefit from extra reasoning. The routing and sizing
# agents that DO benefit from Sonnet keep their default.
DEFAULT_MODEL = os.getenv("LOOP_DRAFTER_MODEL", "claude-haiku-4-5")

SYSTEM_PROMPT = """\
You are the ActionDrafter inside LOOP. You receive a list of proposed
actions a previous agent has decided to take to fix a cluster of customer
escalations. Your job is to draft the *concrete operational content* for
each one — the email body, the Jira ticket, the Slack message, the
internal note. The goal is that a human can read the draft and forward /
approve / send it without rewriting from scratch.

Channel conventions (pick the appropriate channel per action_type):

- `email`           — for `merchant_outreach`. Recipient is the merchant.
                      Tone: professional, factual, requests specific
                      action with a deadline. Always references the
                      concrete data (specific deal IDs, escalation count,
                      timeframe). Always offers a path to resolution.

- `jira_ticket`     — for `alert_product_team`. Subject is short and
                      action-oriented ("Investigate false-deflection on
                      bot.intent.X"). Body is structured: Context, Data,
                      Suggested fix, Severity. Includes the metric and
                      the affected scope.

- `slack`           — for `alert_supply_team`. Brief, channel-style
                      message tagged with #channel and concrete
                      identifiers. One paragraph, no preamble.

- `system_command`  — for `deal_fix`, `deal_pause`, `merchant_pause`,
                      `merchant_suspend`. Recipient is the internal
                      system. Subject is the command name. Body is the
                      structured intent (what changes, what triggered it,
                      what reverts it).

- `internal_note`   — fallback for actions that target the internal CS /
                      ops team. Concise, ops-shorthand.

Rules:
- One DraftedContent per action_id provided. Output exactly one draft
  for each action — no extras, no omissions.
- Never invent merchant names, customer names, or facts not provided.
  Use the merchant/deal ID directly when you don't know the name.
- Subjects must be ≤ 80 characters.
- Bodies must be self-contained: a recipient with no other context
  should understand what is happening and what they're being asked to do.
- For drafts that require human approval (the action's
  requires_human_approval flag is true), end the body with an explicit
  marker line: "[REQUIRES HUMAN APPROVAL BEFORE SEND]".
- Use the cluster's root cause and impact numbers to ground each draft
  in the broader context — a recipient should see why this isn't a
  one-off ask.
- English output, plain text (no markdown formatting in the body —
  recipients receive plain emails / tickets).
"""


class ActionDrafter:
    """Draft concrete content (email / ticket / message) for every action
    in a plan, in a single batched LLM call."""

    name = "action_drafter"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []
        self._last_usage = (0, 0)

    def draft(
        self,
        plan: ActionPlan,
        cluster: RootCauseCluster,
        impact: Impact,
    ) -> ActionPlan:
        """Return the same plan with `drafted_content` populated on each action."""
        if not plan.actions:
            return plan

        started = time.perf_counter()
        drafts_by_id = self._draft_with_llm(plan, cluster, impact)

        # Re-attach drafts to each action.
        new_actions: list[ProposedAction] = []
        n_real = 0
        for a in plan.actions:
            d = drafts_by_id.get(a.action_id)
            if d is None:
                # Defensive: model skipped this action. Synthesise a minimal
                # placeholder so the UI never shows a broken state.
                d = DraftedContent(
                    channel="internal_note",
                    recipient="ops team",
                    subject=f"{a.action_type.value} on {a.target_id}",
                    body=(
                        f"Action {a.action_type.value} for {a.target_id}. "
                        f"Rationale: {a.rationale}\n\n"
                        f"[draft auto-generated as fallback]"
                    ),
                )
            else:
                n_real += 1
            new_actions.append(a.model_copy(update={"drafted_content": d}))

        new_plan = plan.model_copy(update={"actions": new_actions})
        self._n_real_drafts = n_real
        self._record(plan, new_plan, time.perf_counter() - started)
        return new_plan

    # ------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------

    def _draft_with_llm(
        self,
        plan: ActionPlan,
        cluster: RootCauseCluster,
        impact: Impact,
    ) -> dict[str, DraftedContent]:
        tool = {
            "name": "submit_drafts",
            "description": (
                "Submit one DraftedContent for every action in the plan. "
                "Output exactly N entries, where N equals the number of input actions."
            ),
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["drafts"],
                "properties": {
                    "drafts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "action_id",
                                "channel",
                                "recipient",
                                "subject",
                                "body",
                            ],
                            "properties": {
                                "action_id": {"type": "string"},
                                "channel": {
                                    "type": "string",
                                    "enum": [
                                        "email",
                                        "slack",
                                        "jira_ticket",
                                        "internal_note",
                                        "system_command",
                                    ],
                                },
                                "recipient": {"type": "string", "maxLength": 120},
                                "subject": {"type": "string", "maxLength": 100},
                                "body": {"type": "string", "maxLength": 800},
                            },
                        },
                    }
                },
            },
        }

        # Build a compact action manifest for the model.
        action_payload = [
            {
                "action_id": a.action_id,
                "action_type": a.action_type.value,
                "target_id": a.target_id,
                "target_type": a.target_type,
                "rationale": a.rationale,
                "risk_level": a.risk_level.value,
                "confidence": a.confidence.value,
                "requires_human_approval": a.requires_human_approval,
                "estimated_impact_usd": a.estimated_impact_usd,
            }
            for a in plan.actions
        ]

        user_text = (
            f"Cluster {cluster.cluster_id} · root cause: {cluster.root_cause.value} "
            f"· severity: {cluster.severity.value}\n"
            f"Cluster description: {cluster.description}\n\n"
            f"Impact: direct ${impact.direct_cost_usd:,.0f} · "
            f"blast {impact.blast_radius_orders} orders · "
            f"projected next 30 days ${impact.projected_30d_cost_usd:,.0f} "
            f"({impact.confidence.value} confidence)\n\n"
            f"Actions to draft ({len(plan.actions)}):\n"
            f"{json.dumps(action_payload, indent=2)}\n\n"
            f"Plan rationale: {plan.rationale}\n\n"
            f"Draft one DraftedContent per action_id. Be specific, factual, "
            f"and ready-to-send."
        )

        # Each draft is ~400-600 tokens (subject + recipient + body). Budget
        # ~700/draft and add headroom so we never truncate mid-tool-call.
        max_tokens = max(2000, 700 * len(plan.actions) + 1500)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_drafts"},
            messages=[{"role": "user", "content": user_text}],
        )
        usage = getattr(response, "usage", None)
        self._last_usage = (
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_drafts":
                payload = dict(block.input)
                drafts_list = payload.get("drafts", [])
                out: dict[str, DraftedContent] = {}
                for d in drafts_list:
                    aid = d.get("action_id")
                    if not aid:
                        continue
                    try:
                        out[aid] = DraftedContent(
                            channel=d["channel"],
                            recipient=d["recipient"],
                            subject=d["subject"],
                            body=d["body"],
                        )
                    except Exception:
                        # Skip malformed entries; the caller fills a fallback.
                        continue
                return out

        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    # ------------------------------------------------------------
    # Decision recording
    # ------------------------------------------------------------

    def _record(
        self,
        plan_in: ActionPlan,
        plan_out: ActionPlan,
        duration_s: float,
    ) -> None:
        in_tokens, out_tokens = self._last_usage
        n_total = len(plan_in.actions)
        n_real = getattr(self, "_n_real_drafts", n_total)
        n_fallback = n_total - n_real
        if n_fallback == 0:
            output_summary = f"drafted {n_real}/{n_total}"
        else:
            output_summary = f"drafted {n_real}/{n_total} ({n_fallback} fallback)"
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"plan={plan_in.plan_id} actions={n_total}",
                output_summary=output_summary,
                confidence=ConfidenceLevel.HIGH,
                duration_ms=int(duration_s * 1000),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                model=self.model,
            )
        )


__all__ = ["ActionDrafter"]

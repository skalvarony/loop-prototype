"""ExecutiveReporter — final agent in the LOOP pipeline.

Takes the structured output of the upstream chain (cluster + impact + plan +
decision trail) and produces an ExecutiveMemo. The structured fields are
populated deterministically. Only the narrative `summary_markdown` block is
LLM-generated, because that is the part a human actually reads.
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
    ExecutiveMemo,
    Impact,
    ProposedAction,
    RootCauseCluster,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """\
You write the executive memo at the end of a LOOP run. The reader is an
operations leader who has 60 seconds to decide whether the routed actions
are appropriate. Your job is to produce a Markdown narrative that lets them
make that decision without scrolling.

Format requirements:
- Title (H1): one short imperative sentence describing the situation. e.g.
  "Pause merchant SP-2847 and correct 12 spa deals to halt redemption
  failures".
- "Why" (1-2 sentences): what the cluster is and why it matters.
- "Numbers" (bulleted): direct cost, blast radius, projected 30-day cost.
- "What happens automatically" (bullet): autonomous actions the system has
  triggered or will trigger without human input.
- "Awaiting approval" (bullet): actions queued for human sign-off and the
  reason approval is required.
- "Caveats" (1-2 sentences): the most important assumption or limitation a
  reviewer should keep in mind.

Action ordering and priority labels:
- The actions you receive are pre-sorted by descending priority (most
  urgent first). **Render them in the order received.**
- Each action carries a priority label: P0 (most critical) through P3
  (lowest). **Always include the priority label in your bullet**, e.g.
  "**P0** · merchant_pause on M-XXX — …".
- Within "What happens automatically" and "Awaiting approval", keep this
  order. The reader should be able to act on the top item without
  reading the rest.

Style:
- Plain English. No buzzwords.
- Cite specific IDs (cluster_id, deal_id, merchant_id) so the reader can
  drill down.
- If there are zero actions awaiting approval, omit that section entirely.
- Total length: under 250 words.
"""


class ExecutiveReporter:
    """Compose the final ExecutiveMemo for a single cluster."""

    name = "executive_reporter"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []

    def report(
        self,
        cluster: RootCauseCluster,
        impact: Impact,
        plan: ActionPlan,
        upstream_decisions: list[AgentDecision] | None = None,
    ) -> ExecutiveMemo:
        started = time.perf_counter()

        autonomous, awaiting = _split_actions(plan.actions)
        title, summary_markdown = self._compose_narrative(
            cluster, impact, plan, autonomous, awaiting
        )

        memo = ExecutiveMemo(
            memo_id=f"MEMO-{uuid.uuid4().hex[:8]}",
            generated_at=datetime.utcnow(),
            title=title,
            cluster=cluster,
            impact=impact,
            triggered_actions=autonomous,
            pending_human_approval=awaiting,
            summary_markdown=summary_markdown,
            decision_trail=list(upstream_decisions or []) + self.decisions,
        )
        self._record(memo, time.perf_counter() - started)
        return memo

    # ------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------

    def _compose_narrative(
        self,
        cluster: RootCauseCluster,
        impact: Impact,
        plan: ActionPlan,
        autonomous: list[ProposedAction],
        awaiting: list[ProposedAction],
    ) -> tuple[str, str]:
        tool = {
            "name": "submit_executive_memo",
            "description": "Submit the executive memo: a title and a Markdown narrative.",
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "summary_markdown"],
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short imperative title (one sentence).",
                    },
                    "summary_markdown": {
                        "type": "string",
                        "description": "Markdown body of the memo, under 250 words.",
                    },
                },
            },
        }

        user_text = (
            f"Cluster:\n"
            f"  cluster_id: {cluster.cluster_id}\n"
            f"  root_cause: {cluster.root_cause.value}\n"
            f"  severity: {cluster.severity.value}\n"
            f"  description: {cluster.description}\n\n"
            f"Impact:\n"
            f"  direct_cost_usd: ${impact.direct_cost_usd:,.2f}\n"
            f"  blast_radius_orders: {impact.blast_radius_orders}\n"
            f"  projected_30d_cost_usd: ${impact.projected_30d_cost_usd:,.0f}\n"
            f"  confidence: {impact.confidence.value}\n"
            f"  key_assumption: {(impact.assumptions[:1] or ['none provided'])[0]}\n\n"
            f"Plan rationale: {plan.rationale}\n\n"
            f"Autonomous actions ({len(autonomous)}):\n"
            + "\n".join(f"  - {_short(a)}" for a in autonomous)
            + f"\n\nAwaiting human approval ({len(awaiting)}):\n"
            + "\n".join(f"  - {_short(a)}" for a in awaiting)
            + "\n\nWrite the executive memo now."
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=900,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_executive_memo"},
            messages=[{"role": "user", "content": user_text}],
        )
        usage = getattr(response, "usage", None)
        self._last_usage = (
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_executive_memo":
                payload = dict(block.input)
                return payload["title"], payload["summary_markdown"]
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(self, memo: ExecutiveMemo, duration_s: float) -> None:
        in_tokens, out_tokens = getattr(self, "_last_usage", (0, 0))
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"cluster={memo.cluster.cluster_id}",
                output_summary=f"memo={memo.memo_id} title={memo.title!r}",
                confidence=ConfidenceLevel.HIGH,
                duration_ms=int(duration_s * 1000),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                model=self.model,
            )
        )


_RISK_WEIGHT = {"critical": 4.0, "high": 3.0, "medium": 2.0, "low": 1.0}
_CONF_WEIGHT = {"very_high": 2.0, "high": 1.5, "medium": 1.0, "low": 0.5}


def _priority_score(a: ProposedAction) -> float:
    """Composite priority score for ranking actions in the executive memo.

    Higher = more urgent. Combination of risk_level (severity if not acted on)
    and confidence (how sure the agent is). Optionally weighted by
    estimated_impact_usd when the agent provides it.
    """
    risk = _RISK_WEIGHT.get(a.risk_level.value, 1.0)
    conf = _CONF_WEIGHT.get(a.confidence.value, 1.0)
    impact_bump = 0.0
    if a.estimated_impact_usd and a.estimated_impact_usd > 0:
        # Logarithmic scaling so a $10K impact bumps more than a $100 one
        # without dominating the score for mega-impact actions.
        from math import log10

        impact_bump = log10(a.estimated_impact_usd + 10) / 5.0
    return (risk * conf) + impact_bump


def _priority_label(a: ProposedAction) -> str:
    """Human-readable priority bucket. Matches the badges shown in the memo."""
    score = _priority_score(a)
    if score >= 6.0:
        return "P0"  # critical · very_high or critical impact
    if score >= 4.0:
        return "P1"  # high or medium with strong signal
    if score >= 2.0:
        return "P2"
    return "P3"


def _split_actions(
    actions: list[ProposedAction],
) -> tuple[list[ProposedAction], list[ProposedAction]]:
    """Split into auto/awaiting buckets, each sorted by descending priority."""
    autonomous = sorted(
        [a for a in actions if not a.requires_human_approval],
        key=_priority_score,
        reverse=True,
    )
    awaiting = sorted(
        [a for a in actions if a.requires_human_approval],
        key=_priority_score,
        reverse=True,
    )
    return autonomous, awaiting


def _short(a: ProposedAction) -> str:
    return (
        f"[{_priority_label(a)}] {a.action_type.value} on {a.target_id} "
        f"(risk={a.risk_level.value}, conf={a.confidence.value})"
    )


__all__ = ["ExecutiveReporter"]

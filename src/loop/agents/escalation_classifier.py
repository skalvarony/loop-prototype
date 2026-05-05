"""EscalationClassifier — first agent in the LOOP pipeline.

Reads a raw escalation record (with free-text notes) and produces a structured
`EscalationAnalysis` with validated root cause, severity judgement, preventability
assessment, and a recommended next action that downstream agents consume.

Uses the Anthropic Messages API directly with tool_use to enforce JSON output
that matches the Pydantic schema. Sub-agent orchestration lives in the
CrossStreamRouter, where the L9 behaviour emerges; this agent is intentionally
single-task so the contract is easy to reason about and test.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

from anthropic import Anthropic

from loop.schemas import (
    AgentDecision,
    ConfidenceLevel,
    Escalation,
    EscalationAnalysis,
    RootCauseCategory,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """\
You are the EscalationClassifier inside LOOP, an agentic operational
intelligence system for an e-commerce marketplace. Your job is to read a
raw customer escalation record and produce a structured analysis that
downstream agents will consume.

## Root cause taxonomy (closed)

- `deal_misconfiguration` — a deal-level flag or setting is wrong. Use this
  when the issue traces to a specific fixable attribute on the deal (Final
  Sale flag set incorrectly, missing booking-window requirement, mismatched
  treatment description, conflicting flags). The fix is `deal_fix`.
- `policy_ambiguity` — policy wording itself is unclear or contradictory but
  no specific deal flag is wrong. Use this when the issue is the platform's
  policy language (cancellation policy worded differently across surfaces,
  gratuity inclusion not stated). The fix lives at the platform/policy layer.
- `merchant_not_honoring` — merchant refused to provide the service or
  altered terms unilaterally despite a valid voucher.
- `merchant_unresponsive` — merchant fails to reply, broken booking form,
  no fallback contact.
- `redemption_failure` — voucher status not syncing, QR/code rejected,
  booking confirmation never sent. Platform-side technical defect.
- `billing_error` — duplicate charge, promo code not applied, currency
  conversion incorrect.
- `agent_error` — a CS agent applied the wrong policy, transferred without
  resolution, or skipped the playbook.
- `unknown` — root cause not yet diagnosed, evidence is contradictory, or
  the issue spans multiple categories without a clear primary.

If both `deal_misconfiguration` and `policy_ambiguity` could apply, prefer
`deal_misconfiguration` when there is a specific flag or setting to fix
(it points to a concrete actionable target downstream).

## Severity

- Be conservative. Reserve `critical` for cases where the customer reached
  an executive channel or the issue is causing repeated losses. Most cases
  are `medium`.

## Preventability

- A case is preventable if a clear upstream fix (deal config, merchant
  action, policy clarification) would have stopped the problem.

## Recommended next action

- Prefer the upstream fix when obvious (`deal_fix`, `merchant_pause`,
  `merchant_outreach`).
- Use `alert_supply_team` for systemic merchant problems.
- Use `alert_product_team` for systemic policy or platform-technical issues
  (including redemption_failure).
- Use `no_op` only if no agentic action is appropriate (e.g. `agent_error`
  with no actionable systemic fix at hand).

## Output

- `short_summary`: one sentence.
- `reasoning`: at most two short sentences, citing evidence from notes.
- Do not invent facts. Reason from what the notes and metadata actually say.
"""


class EscalationClassifier:
    """Classify a single escalation into a structured analysis.

    Stateless except for the decision trail used for traceability.
    """

    name = "escalation_classifier"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.decisions: list[AgentDecision] = []

    def classify(self, escalation: Escalation) -> EscalationAnalysis:
        """Classify one escalation. Returns the structured analysis."""
        started = time.perf_counter()

        tool = {
            "name": "submit_classification",
            "description": "Submit the structured analysis of the escalation.",
            "input_schema": _strip_titles(EscalationAnalysis.model_json_schema()),
        }

        user_text = self._format_input(escalation)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_classification"},
            messages=[{"role": "user", "content": user_text}],
        )

        analysis = self._extract(response, expected_id=escalation.escalation_id)
        duration_ms = int((time.perf_counter() - started) * 1000)
        self._record(
            escalation, analysis, duration_ms,
            input_tokens=getattr(response.usage, "input_tokens", 0),
            output_tokens=getattr(response.usage, "output_tokens", 0),
        )
        return analysis

    # ------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------

    def _format_input(self, escalation: Escalation) -> str:
        """Render the escalation as a compact prompt for Claude."""
        return (
            "Classify this escalation:\n\n"
            f"escalation_id: {escalation.escalation_id}\n"
            f"severity_recorded: {escalation.severity}\n"
            f"is_repeat_root_cause_recorded: {escalation.is_repeat_root_cause}\n"
            f"is_preventable_recorded: {escalation.is_preventable}\n"
            f"opened_at: {escalation.opened_at.isoformat()}\n"
            f"order_id: {escalation.order_id}\n"
            f"customer_id: {escalation.customer_id}\n"
            f"notes: {escalation.notes!r}\n\n"
            "Treat the recorded fields as priors but reason from the notes. "
            "If your judgement disagrees with the recorded values, follow your judgement."
        )

    def _extract(self, response, *, expected_id: str) -> EscalationAnalysis:
        """Extract the tool_use payload and validate."""
        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_classification":
                payload = dict(block.input)
                payload.setdefault("escalation_id", expected_id)
                return EscalationAnalysis.model_validate(payload)
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(
        self,
        escalation: Escalation,
        analysis: EscalationAnalysis,
        duration_ms: int,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"Escalation {escalation.escalation_id} severity={escalation.severity}",
                output_summary=(
                    f"root_cause={analysis.root_cause} "
                    f"severity={analysis.severity_assessment} "
                    f"action={analysis.recommended_next_action}"
                ),
                confidence=analysis.confidence,
                duration_ms=duration_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=self.model,
            )
        )


def _strip_titles(schema: dict) -> dict:
    """Pydantic emits `title` fields that Anthropic's tool API does not need.

    Removing them keeps the tool schema compact and unambiguous.
    """
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    return schema


__all__ = ["EscalationClassifier", "DEFAULT_MODEL"]

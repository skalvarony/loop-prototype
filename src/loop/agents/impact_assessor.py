"""ImpactAssessor — third agent in the LOOP pipeline.

Given a RootCauseCluster, computes the business impact: direct cost already
incurred, blast radius (orders at risk over the next window), and a projected
30-day cost if no action is taken.

Like the ClusterDetector, this is a hybrid agent: SQL handles the deterministic
arithmetic (sums, counts, velocities), and Claude reasons about the projection
and writes the assumptions register entries that the executive memo will later
expose to a human reviewer.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timedelta

from anthropic import Anthropic

from loop.data.loader import Dataset
from loop.schemas import (
    AgentDecision,
    ConfidenceLevel,
    Impact,
    RootCauseCluster,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """\
You are the ImpactAssessor inside LOOP. You are given:

- A cluster of repeating escalations with their root cause and severity
- Deterministic measurements already computed by SQL (direct cost, blast
  radius, observed velocity in escalations per week)

Your job is to project the 30-day forward cost if no preventive action is
taken, and to list every assumption you used. The executive memo will surface
your assumptions verbatim, so be specific and honest.

Rules:
- Round projected_30d_cost_usd to whole dollars.
- You MUST list at least five assumptions. Cover (a) the velocity assumption,
  (b) the cost-per-escalation assumption, (c) the blast-radius interpretation,
  (d) a structural assumption about non-intervention, and (e) any other model
  choice that affects the number. Each assumption is one short sentence.
- confidence reflects how reliable the projection is. Use `low` if the
  cluster is small or the velocity is volatile, `high` if the volume is large
  and consistent, `medium` otherwise.
- Do not invent merchants or deals.
- If the cluster's velocity is zero (no recent escalations), still produce
  a baseline projection from the cumulative cost and label confidence `low`.
- Never return an empty assumptions array.
"""


class ImpactAssessor:
    """Compute business impact for a cluster: direct, blast radius, projection."""

    name = "impact_assessor"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []

    def assess(self, cluster: RootCauseCluster, dataset: Dataset) -> Impact:
        """Compute impact for the given cluster against the dataset."""
        started = time.perf_counter()

        direct_cost = self._direct_cost(dataset, cluster.escalation_ids)
        velocity_per_week = self._velocity(dataset, cluster.escalation_ids)
        blast_radius = self._blast_radius(
            dataset,
            merchant_ids=cluster.affected_merchant_ids,
            deal_ids=cluster.affected_deal_ids,
        )

        projection = self._project_with_llm(
            cluster=cluster,
            direct_cost=direct_cost,
            velocity_per_week=velocity_per_week,
            blast_radius=blast_radius,
        )

        impact = Impact(
            direct_cost_usd=direct_cost,
            blast_radius_orders=blast_radius,
            projected_30d_cost_usd=float(projection.get("projected_30d_cost_usd", 0.0)),
            confidence=ConfidenceLevel(projection.get("confidence", ConfidenceLevel.LOW.value)),
            assumptions=list(projection.get("assumptions", [])),
        )
        self._record(cluster, impact, time.perf_counter() - started)
        return impact

    # ------------------------------------------------------------
    # Deterministic measurements
    # ------------------------------------------------------------

    def _direct_cost(self, dataset: Dataset, escalation_ids: list[str]) -> float:
        if not escalation_ids:
            return 0.0
        placeholders = ",".join(["?"] * len(escalation_ids))
        rows = dataset.query(
            f"SELECT COALESCE(SUM(cost_usd), 0) AS total FROM escalations "
            f"WHERE escalation_id IN ({placeholders})",
            params=escalation_ids,
        )
        return float(rows[0]["total"])

    def _velocity(self, dataset: Dataset, escalation_ids: list[str]) -> float:
        """Escalations per week observed in the cluster's lifetime."""
        if not escalation_ids:
            return 0.0
        placeholders = ",".join(["?"] * len(escalation_ids))
        rows = dataset.query(
            f"""
            SELECT
                COUNT(*) AS n,
                MIN(opened_at) AS first_opened,
                MAX(opened_at) AS last_opened
            FROM escalations
            WHERE escalation_id IN ({placeholders})
            """,
            params=escalation_ids,
        )
        if not rows or rows[0]["n"] == 0:
            return 0.0
        first = rows[0]["first_opened"]
        last = rows[0]["last_opened"]
        if isinstance(first, str):
            first = datetime.fromisoformat(first)
        if isinstance(last, str):
            last = datetime.fromisoformat(last)
        span_days = max((last - first).days, 1)
        return rows[0]["n"] * 7.0 / span_days

    def _blast_radius(
        self, dataset: Dataset, *, merchant_ids: list[str], deal_ids: list[str]
    ) -> int:
        """Recent orders (last 30d) tied to affected merchants or deals.

        Uses the dataset's most recent purchase date as the reference "now",
        so the metric stays meaningful when the system runs against historical
        snapshots (where datetime.utcnow() would be later than the data).
        In production with live data, this collapses to the same window.
        """
        if not merchant_ids and not deal_ids:
            return 0

        ref_rows = dataset.query("SELECT MAX(purchased_at) AS max_date FROM orders")
        max_date = ref_rows[0]["max_date"] if ref_rows else None
        if max_date is None:
            return 0
        if isinstance(max_date, str):
            max_date = datetime.fromisoformat(max_date)
        cutoff = max_date - timedelta(days=30)

        clauses: list[str] = []
        params: list = []
        if merchant_ids:
            placeholders = ",".join(["?"] * len(merchant_ids))
            clauses.append(f"d.merchant_id IN ({placeholders})")
            params.extend(merchant_ids)
        if deal_ids:
            placeholders = ",".join(["?"] * len(deal_ids))
            clauses.append(f"o.deal_id IN ({placeholders})")
            params.extend(deal_ids)
        params.append(cutoff.isoformat())
        rows = dataset.query(
            f"""
            SELECT COUNT(*) AS n
            FROM orders o
            JOIN deals d ON d.deal_id = o.deal_id
            WHERE ({' OR '.join(clauses)})
              AND o.purchased_at >= ?
            """,
            params=params,
        )
        return int(rows[0]["n"])

    # ------------------------------------------------------------
    # LLM projection
    # ------------------------------------------------------------

    def _project_with_llm(
        self,
        *,
        cluster: RootCauseCluster,
        direct_cost: float,
        velocity_per_week: float,
        blast_radius: int,
    ) -> dict:
        tool = {
            "name": "submit_impact_projection",
            "description": "Submit the 30-day forward projection and assumptions.",
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["projected_30d_cost_usd", "confidence", "assumptions"],
                "properties": {
                    "projected_30d_cost_usd": {
                        "type": "number",
                        "description": "Projected dollar cost over the next 30 days if no action.",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": [c.value for c in ConfidenceLevel],
                    },
                    "assumptions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 5,
                        "description": "Every assumption used in the projection. Must contain at least five entries. One sentence each.",
                    },
                },
            },
        }

        avg_cost = direct_cost / max(len(cluster.escalation_ids), 1)
        user_text = (
            f"Cluster: {cluster.cluster_id}\n"
            f"Root cause: {cluster.root_cause.value}\n"
            f"Severity: {cluster.severity.value}\n"
            f"Confidence on cluster: {cluster.confidence.value}\n"
            f"Description: {cluster.description}\n\n"
            f"Deterministic measurements:\n"
            f"- Direct cost incurred: ${direct_cost:,.2f}\n"
            f"- Number of escalations in cluster: {len(cluster.escalation_ids)}\n"
            f"- Average cost per escalation: ${avg_cost:,.2f}\n"
            f"- Observed velocity: {velocity_per_week:.2f} escalations per week\n"
            f"- Blast radius (orders in last 30 days for affected entities): {blast_radius}\n"
            "\nProject the next-30-day cost if no preventive action is taken. "
            "Document every assumption."
        )

        # The schema requires 5 assumptions of one sentence each. With 600
        # max_tokens the model frequently got truncated mid-tool-call,
        # returning a partial projection number and an empty assumptions
        # array (silently — there's no minItems enforcement at the API
        # boundary). 1500 tokens gives comfortable headroom: a typical
        # response is ~700-900 output tokens.
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_impact_projection"},
            messages=[{"role": "user", "content": user_text}],
        )

        usage = getattr(response, "usage", None)
        self._last_usage = (
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_impact_projection":
                payload = dict(block.input)
                # Defensive: if the model truncated and somehow returned
                # fewer than the required 5 assumptions, surface a clear
                # error rather than silently shipping a degraded Impact.
                if response.stop_reason == "max_tokens" and len(payload.get("assumptions", [])) < 5:
                    raise RuntimeError(
                        f"ImpactAssessor LLM call hit max_tokens with "
                        f"{len(payload.get('assumptions', []))} assumptions. "
                        f"Bump `max_tokens` in impact_assessor.py."
                    )
                return payload
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(
        self, cluster: RootCauseCluster, impact: Impact, duration_s: float
    ) -> None:
        in_tokens, out_tokens = getattr(self, "_last_usage", (0, 0))
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=f"cluster={cluster.cluster_id}",
                output_summary=(
                    f"direct=${impact.direct_cost_usd:,.0f} "
                    f"blast={impact.blast_radius_orders} "
                    f"projected_30d=${impact.projected_30d_cost_usd:,.0f}"
                ),
                confidence=impact.confidence,
                duration_ms=int(duration_s * 1000),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                model=self.model,
            )
        )


__all__ = ["ImpactAssessor"]

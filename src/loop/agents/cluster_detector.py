"""ClusterDetector — second agent in the LOOP pipeline.

Identifies repeating patterns in escalations. This is a hybrid agent: the
detection itself is deterministic (DuckDB aggregation by root cause), and
the LLM is invoked only to enrich each candidate cluster with a narrative
description, a severity assessment, and to identify the affected merchants
and deals.

The deliberate split reflects a design principle worth defending in the
walkthrough: AI should add reasoning where rules fall short, not replace
SQL where rules already win. Counting and grouping are SQL's job.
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
    AgentDecision,
    ConfidenceLevel,
    RootCauseCategory,
    RootCauseCluster,
    Severity,
)

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

# Detection thresholds. Configurable later via env or CLI.
MIN_CLUSTER_SIZE = 3  # at least N escalations of the same root cause
MIN_REPEAT_RATIO = 0.40  # of those, at least X% must be flagged as repeat


SYSTEM_PROMPT = """\
You are the ClusterDetector inside LOOP. Candidate clusters of repeating
escalations have already been detected by deterministic aggregation. Your
job is to enrich each cluster with a narrative description, a severity
judgement, and a confidence assessment, based on the sample of escalations
provided.

Rules:
- description: 2 sentences max. Capture the operational pattern, not the
  human story. The reader is an executive who needs to decide whether to
  act, not a counsellor.
- severity: rate the pattern, not the worst individual case. A handful of
  exec-level escalations is `critical`; a wider but milder pattern is
  `medium` or `high` depending on cost.
- confidence: how reliable is the cluster as a single phenomenon? If the
  sample is internally consistent, `high`. If the cases share a root cause
  label but feel like distinct sub-issues, `medium` or `low`.
- Do not invent merchants or deals not present in the sample.
"""


class ClusterDetector:
    """Detect repeating root-cause patterns and enrich them with AI narrative."""

    name = "cluster_detector"

    def __init__(
        self,
        client: Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        min_cluster_size: int = MIN_CLUSTER_SIZE,
        min_repeat_ratio: float = MIN_REPEAT_RATIO,
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.min_cluster_size = min_cluster_size
        self.min_repeat_ratio = min_repeat_ratio
        self.decisions: list[AgentDecision] = []

    def detect(self, dataset: Dataset) -> list[RootCauseCluster]:
        """Run end-to-end detection. Returns enriched clusters ordered by severity."""
        candidates = self._find_candidates(dataset)
        clusters: list[RootCauseCluster] = []
        for c in candidates:
            sample = self._sample_escalations(dataset, c["root_cause"], limit=8)
            cluster = self._enrich(
                root_cause=RootCauseCategory(c["root_cause"]),
                escalation_ids=c["escalation_ids"],
                affected_merchant_ids=c["affected_merchant_ids"],
                affected_deal_ids=c["affected_deal_ids"],
                sample=sample,
                total_cost_usd=float(c["total_cost_usd"]),
                repeat_count=int(c["repeat_count"]),
            )
            clusters.append(cluster)
        clusters.sort(key=lambda c: _severity_rank(c.severity), reverse=True)
        return clusters

    # ------------------------------------------------------------
    # Deterministic detection
    # ------------------------------------------------------------

    def _find_candidates(self, dataset: Dataset) -> list[dict]:
        """SQL aggregation. Returns root causes whose volume + repeat ratio cross the threshold."""
        rows = dataset.query(
            f"""
            WITH joined AS (
                SELECT e.*, d.merchant_id, d.deal_id
                FROM escalations e
                LEFT JOIN orders o ON o.order_id = e.order_id
                LEFT JOIN deals d ON d.deal_id = o.deal_id
            )
            SELECT
                root_cause,
                COUNT(*) AS total,
                SUM(CASE WHEN is_repeat_root_cause THEN 1 ELSE 0 END) AS repeat_count,
                SUM(cost_usd) AS total_cost_usd,
                LIST(escalation_id) AS escalation_ids,
                LIST(DISTINCT merchant_id) FILTER (WHERE merchant_id IS NOT NULL) AS affected_merchant_ids,
                LIST(DISTINCT deal_id) FILTER (WHERE deal_id IS NOT NULL) AS affected_deal_ids
            FROM joined
            GROUP BY root_cause
            HAVING total >= {self.min_cluster_size}
                AND CAST(repeat_count AS DOUBLE) / total >= {self.min_repeat_ratio}
            ORDER BY total DESC
            """
        )
        return rows

    def _sample_escalations(
        self, dataset: Dataset, root_cause: str, limit: int = 8
    ) -> list[dict]:
        """Pull a small sample for LLM grounding."""
        return dataset.query(
            f"""
            SELECT escalation_id, severity, is_preventable, cost_usd, notes
            FROM escalations
            WHERE root_cause = ?
            ORDER BY opened_at DESC
            LIMIT {limit}
            """,
            params=[root_cause],
        )

    # ------------------------------------------------------------
    # LLM enrichment
    # ------------------------------------------------------------

    def _enrich(
        self,
        *,
        root_cause: RootCauseCategory,
        escalation_ids: list[str],
        affected_merchant_ids: list[str],
        affected_deal_ids: list[str],
        sample: list[dict],
        total_cost_usd: float,
        repeat_count: int,
    ) -> RootCauseCluster:
        """Ask Claude for description, severity, confidence based on the sample."""
        started = time.perf_counter()

        tool = {
            "name": "submit_cluster_assessment",
            "description": "Submit narrative description and assessment of the cluster.",
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "severity", "confidence"],
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Two-sentence operational summary.",
                    },
                    "severity": {
                        "type": "string",
                        "enum": [s.value for s in Severity],
                    },
                    "confidence": {
                        "type": "string",
                        "enum": [c.value for c in ConfidenceLevel],
                    },
                },
            },
        }

        user_text = (
            f"Cluster root cause: {root_cause.value}\n"
            f"Total escalations: {len(escalation_ids)}\n"
            f"Of which repeat root cause: {repeat_count}\n"
            f"Aggregate cost incurred: ${total_cost_usd:,.2f}\n"
            f"Distinct merchants affected: {len(affected_merchant_ids)}\n"
            f"Distinct deals affected: {len(affected_deal_ids)}\n\n"
            f"Sample of escalations (most recent {len(sample)}):\n"
            + "\n".join(
                f"- {row['escalation_id']} severity={row['severity']} "
                f"cost=${row['cost_usd']:.0f} preventable={row['is_preventable']} "
                f"notes={row['notes']!r}"
                for row in sample
            )
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_cluster_assessment"},
            messages=[{"role": "user", "content": user_text}],
        )

        payload = self._extract(response)
        usage = getattr(response, "usage", None)
        in_tokens = getattr(usage, "input_tokens", 0) if usage else 0
        out_tokens = getattr(usage, "output_tokens", 0) if usage else 0
        cluster_id = f"CL-{root_cause.value[:6]}-{uuid.uuid4().hex[:6]}"
        cluster = RootCauseCluster(
            cluster_id=cluster_id,
            root_cause=root_cause,
            escalation_ids=list(escalation_ids),
            affected_merchant_ids=list(affected_merchant_ids),
            affected_deal_ids=list(affected_deal_ids),
            severity=Severity(payload["severity"]),
            detected_at=datetime.utcnow(),
            description=payload["description"],
            confidence=ConfidenceLevel(payload["confidence"]),
        )
        self._record(cluster, time.perf_counter() - started, in_tokens, out_tokens)
        return cluster

    def _extract(self, response) -> dict:
        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_cluster_assessment":
                return dict(block.input)
        raise RuntimeError(
            "Model did not produce a tool call. Got:\n"
            + json.dumps([b.type for b in response.content])
        )

    def _record(
        self,
        cluster: RootCauseCluster,
        duration_s: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        self.decisions.append(
            AgentDecision(
                agent_name=self.name,
                decision_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                input_summary=(
                    f"root_cause={cluster.root_cause} "
                    f"n_escalations={len(cluster.escalation_ids)}"
                ),
                output_summary=(
                    f"severity={cluster.severity} "
                    f"confidence={cluster.confidence}"
                ),
                confidence=cluster.confidence,
                duration_ms=int(duration_s * 1000),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=self.model,
            )
        )


def _severity_rank(s: Severity) -> int:
    return {"low": 1, "medium": 2, "high": 3, "critical": 4}[s.value]


__all__ = ["ClusterDetector", "MIN_CLUSTER_SIZE", "MIN_REPEAT_RATIO"]

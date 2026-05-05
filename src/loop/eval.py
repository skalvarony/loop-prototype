"""Evaluation harness for LOOP agents.

Loads a hand-labelled golden set and runs the EscalationClassifier against it,
reporting accuracy per dimension (root_cause exact match, severity within an
acceptable range, is_preventable exact match, recommended_next_action within
an acceptable set).

The eval is the answer to "how do you know it works?" — the question a serious
operator asks before they trust the output. Currently scoped to the
EscalationClassifier because it is the most testable agent (one input, one
structured output). Cluster detection and routing are evaluated by hand from
the run artifacts; that can be folded into this harness later.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from loop.agents.escalation_classifier import EscalationClassifier
from loop.schemas import (
    ConfidenceLevel,
    Escalation,
    EscalationAnalysis,
    EscalationSeverity,
    RootCauseCategory,
)

# ============================================================
# Result types
# ============================================================


class CaseResult(BaseModel):
    case_id: str
    category: str
    expected_root_cause: RootCauseCategory
    predicted_root_cause: RootCauseCategory
    root_cause_match: bool
    severity_in_range: bool
    is_preventable_match: bool
    next_action_in_range: bool
    confidence: ConfidenceLevel
    duration_ms: int
    predicted_severity: str
    predicted_is_preventable: bool
    predicted_next_action: str
    notes_excerpt: str = Field(description="First 80 chars of the input notes for human inspection.")

    @property
    def all_correct(self) -> bool:
        return all(
            [
                self.root_cause_match,
                self.severity_in_range,
                self.is_preventable_match,
                self.next_action_in_range,
            ]
        )


class EvalReport(BaseModel):
    golden_set_path: str
    n_cases: int
    n_root_cause_correct: int
    n_severity_in_range: int
    n_is_preventable_correct: int
    n_next_action_in_range: int
    n_all_correct: int
    avg_duration_ms: float
    total_duration_s: float
    confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def root_cause_accuracy(self) -> float:
        return self.n_root_cause_correct / max(self.n_cases, 1)

    @property
    def severity_accuracy(self) -> float:
        return self.n_severity_in_range / max(self.n_cases, 1)

    @property
    def preventable_accuracy(self) -> float:
        return self.n_is_preventable_correct / max(self.n_cases, 1)

    @property
    def next_action_accuracy(self) -> float:
        return self.n_next_action_in_range / max(self.n_cases, 1)

    @property
    def overall_accuracy(self) -> float:
        return self.n_all_correct / max(self.n_cases, 1)


# ============================================================
# Runner
# ============================================================


def load_golden_set(path: Path) -> list[dict]:
    """Load the golden set JSON. Returns the list of cases."""
    payload = json.loads(Path(path).read_text())
    return payload.get("cases", [])


def case_to_escalation(case: dict) -> Escalation:
    """Build an Escalation record from a golden-set case."""
    inp = case["input"]
    now = datetime.utcnow()
    return Escalation(
        escalation_id=case["id"],
        contact_id=None,
        order_id=None,
        customer_id=f"CU-EVAL-{case['id'][-3:]}",
        severity=EscalationSeverity(inp["severity_recorded"]),
        # The classifier is told the recorded root cause but is meant to use its
        # own judgement. We seed with `unknown` to avoid leaking the answer.
        root_cause=RootCauseCategory.UNKNOWN,
        is_repeat_root_cause=bool(inp["is_repeat_root_cause_recorded"]),
        is_preventable=bool(inp["is_preventable_recorded"]),
        cost_usd=float(inp["cost_usd"]),
        opened_at=now,
        resolved_at=None,
        notes=inp["notes"],
    )


def evaluate(
    golden_set_path: Path,
    classifier: EscalationClassifier | None = None,
    limit: int | None = None,
) -> EvalReport:
    """Run the classifier against the golden set and produce a report."""
    cases = load_golden_set(golden_set_path)
    if limit is not None:
        cases = cases[:limit]
    classifier = classifier or EscalationClassifier()

    started = time.perf_counter()
    case_results: list[CaseResult] = []
    confusion: dict[str, dict[str, int]] = {}

    for case in cases:
        esc = case_to_escalation(case)
        analysis = classifier.classify(esc)

        result = _score_case(case, analysis, classifier.decisions[-1].duration_ms)
        case_results.append(result)

        # Update confusion matrix [expected][predicted] += 1
        expected_key = result.expected_root_cause.value
        predicted_key = result.predicted_root_cause.value
        confusion.setdefault(expected_key, {})
        confusion[expected_key][predicted_key] = confusion[expected_key].get(predicted_key, 0) + 1

    total_s = time.perf_counter() - started
    n = len(case_results)
    return EvalReport(
        golden_set_path=str(golden_set_path),
        n_cases=n,
        n_root_cause_correct=sum(1 for r in case_results if r.root_cause_match),
        n_severity_in_range=sum(1 for r in case_results if r.severity_in_range),
        n_is_preventable_correct=sum(1 for r in case_results if r.is_preventable_match),
        n_next_action_in_range=sum(1 for r in case_results if r.next_action_in_range),
        n_all_correct=sum(1 for r in case_results if r.all_correct),
        avg_duration_ms=sum(r.duration_ms for r in case_results) / max(n, 1),
        total_duration_s=total_s,
        confusion_matrix=confusion,
        cases=case_results,
    )


def _score_case(case: dict, analysis: EscalationAnalysis, duration_ms: int) -> CaseResult:
    expected = case["expected"]
    expected_root = RootCauseCategory(expected["root_cause"])
    expected_severities = set(expected["severity_assessment"])
    expected_actions = set(expected["recommended_next_action"])

    return CaseResult(
        case_id=case["id"],
        category=case.get("category", ""),
        expected_root_cause=expected_root,
        predicted_root_cause=analysis.root_cause,
        root_cause_match=analysis.root_cause == expected_root,
        severity_in_range=analysis.severity_assessment.value in expected_severities,
        is_preventable_match=analysis.is_preventable == bool(expected["is_preventable"]),
        next_action_in_range=analysis.recommended_next_action.value in expected_actions,
        confidence=analysis.confidence,
        duration_ms=duration_ms,
        predicted_severity=analysis.severity_assessment.value,
        predicted_is_preventable=analysis.is_preventable,
        predicted_next_action=analysis.recommended_next_action.value,
        notes_excerpt=case["input"]["notes"][:80],
    )


__all__ = ["EvalReport", "CaseResult", "evaluate", "load_golden_set", "case_to_escalation"]

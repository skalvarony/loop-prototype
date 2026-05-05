"""Streaming pipeline runner for the web UI.

Runs the same end-to-end pipeline as ``loop pipeline --max-clusters 1`` but
emits granular events as the agents execute, so the UI can visualise the
flow live.

The agents themselves are NOT modified. Tracing is achieved through:

- A ``LoggingAnthropic`` wrapper passed as the ``client`` parameter to each
  agent (replaces the raw ``anthropic.Anthropic`` instance).
- A ``TracingDataset`` wrapper around the ``Dataset`` instance.
- A ``contextvars`` token set around each agent invocation so the wrappers
  know which agent is currently active.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Callable

from loop.web.instrumentation import (
    EventBus,
    LoggingAnthropic,
    TracingDataset,
    now_ms,
    reset_current_agent,
    set_current_agent,
)


def run_pipeline_streaming(
    data_dir: Path,
    bus: EventBus,
    max_clusters: int = 1,
    output_dir: Path = Path("runs"),
) -> dict:
    """Execute the LOOP pipeline emitting observability events through ``bus``.

    Returns a small summary dict on success. On failure, emits an ``error``
    event and re-raises (so the caller can decide what to do).
    """
    from anthropic import Anthropic

    from loop.agents.action_drafter import ActionDrafter
    from loop.agents.cluster_detector import ClusterDetector
    from loop.agents.cross_stream_router import CrossStreamRouter
    from loop.agents.executive_reporter import ExecutiveReporter
    from loop.agents.impact_assessor import ImpactAssessor
    from loop.data.loader import Dataset

    emit = bus.emit

    # ------------------------------------------------------------
    # Pre-flight checks (fail fast with clear errors)
    # ------------------------------------------------------------
    if not os.environ.get("ANTHROPIC_API_KEY"):
        msg = (
            "ANTHROPIC_API_KEY is not set. Set it in prototype/.env or "
            "in your shell environment before launching the web UI."
        )
        emit({"type": "error", "ts": now_ms(), "where": "pre-flight", "message": msg})
        raise RuntimeError(msg)

    data_dir = Path(data_dir)
    if not data_dir.exists():
        msg = f"Data directory not found: {data_dir.resolve()}"
        emit({"type": "error", "ts": now_ms(), "where": "pre-flight", "message": msg})
        raise FileNotFoundError(msg)

    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    emit(
        {
            "type": "pipeline_start",
            "ts": now_ms(),
            "run_id": run_id,
            "run_dir": str(run_dir),
            "max_clusters": max_clusters,
        }
    )

    # ------------------------------------------------------------
    # Wire up the tracing client and dataset
    # ------------------------------------------------------------
    real_client = Anthropic()
    client = LoggingAnthropic(real_client, emit)

    summary: dict[str, Any] = {"run_id": run_id, "memos": []}

    try:
        with Dataset.open(data_dir) as raw_ds:
            ds = TracingDataset(raw_ds, emit)

            detector = ClusterDetector(client=client)
            assessor = ImpactAssessor(client=client)
            router = CrossStreamRouter(client=client)
            drafter = ActionDrafter(client=client)
            reporter = ExecutiveReporter(client=client)

            # Instrument the three sub-agents the router invokes so the UI
            # can show them firing as they happen (otherwise their LLM and
            # SQL events would all be attributed to "cross_stream_router").
            _wrap_subagent(router.deal_auditor, "audit", "deal_auditor", emit)
            _wrap_subagent(
                router.merchant_health_monitor, "monitor", "merchant_health_monitor", emit
            )
            _wrap_subagent(
                router.chatbot_intelligence, "analyze", "chatbot_intelligence", emit
            )

            # ----- Step 1: detect clusters -------------------------
            clusters = _run_agent(
                bus,
                "cluster_detector",
                input_summary="dataset (110K rows)",
                fn=lambda: detector.detect(ds),
                output_summary_fn=lambda result: f"{len(result)} cluster(s) detected",
            )

            if max_clusters > 0:
                clusters = clusters[:max_clusters]

            if not clusters:
                emit(
                    {
                        "type": "pipeline_complete",
                        "ts": now_ms(),
                        "run_id": run_id,
                        "memos": [],
                        "message": "No clusters detected — pipeline ended after step 1.",
                    }
                )
                return summary

            for cluster in clusters:
                emit(
                    {
                        "type": "cluster_selected",
                        "ts": now_ms(),
                        "cluster_id": cluster.cluster_id,
                        "root_cause": cluster.root_cause.value,
                        "severity": cluster.severity.value,
                        "description": cluster.description,
                        "n_escalations": len(cluster.escalation_ids),
                        "n_merchants": len(cluster.affected_merchant_ids),
                        "n_deals": len(cluster.affected_deal_ids),
                    }
                )

                # ----- Step 2: assess impact ------------------------
                impact = _run_agent(
                    bus,
                    "impact_assessor",
                    input_summary=f"cluster={cluster.cluster_id}",
                    fn=lambda: assessor.assess(cluster, ds),
                    output_summary_fn=lambda r: (
                        f"direct=${r.direct_cost_usd:,.0f} "
                        f"blast={r.blast_radius_orders} "
                        f"30d=${r.projected_30d_cost_usd:,.0f}"
                    ),
                )
                emit(
                    {
                        "type": "impact_computed",
                        "ts": now_ms(),
                        "cluster_id": cluster.cluster_id,
                        "direct_cost_usd": impact.direct_cost_usd,
                        "blast_radius_orders": impact.blast_radius_orders,
                        "projected_30d_cost_usd": impact.projected_30d_cost_usd,
                        "confidence": impact.confidence.value,
                        "assumptions": list(impact.assumptions),
                    }
                )

                # ----- Step 3: cross-stream routing (L9) ------------
                plan = _run_agent(
                    bus,
                    "cross_stream_router",
                    input_summary=f"cluster={cluster.cluster_id}",
                    fn=lambda: router.route(cluster, impact, ds),
                    output_summary_fn=lambda p: (
                        f"plan={p.plan_id} actions={len(p.actions)}"
                    ),
                )

                # ----- Step 3.5: draft concrete content per action --
                # ActionDrafter populates `drafted_content` on every
                # ProposedAction so the reviewer can see the actual
                # email / ticket / Slack message that would be sent.
                # Side effects remain mocked.
                plan = _run_agent(
                    bus,
                    "action_drafter",
                    input_summary=f"plan={plan.plan_id} actions={len(plan.actions)}",
                    fn=lambda: drafter.draft(plan, cluster, impact),
                    output_summary_fn=lambda p: (
                        f"drafted {sum(1 for a in p.actions if a.drafted_content)}/{len(p.actions)}"
                    ),
                )

                emit(
                    {
                        "type": "plan_finalized",
                        "ts": now_ms(),
                        "plan_id": plan.plan_id,
                        "cluster_id": plan.cluster_id,
                        "rationale": plan.rationale,
                        "n_actions": len(plan.actions),
                        "actions": [
                            {
                                "action_id": a.action_id,
                                "action_type": a.action_type.value,
                                "target_id": a.target_id,
                                "target_type": a.target_type,
                                "rationale": a.rationale,
                                "confidence": a.confidence.value,
                                "risk_level": a.risk_level.value,
                                "requires_human_approval": a.requires_human_approval,
                                "estimated_impact_usd": a.estimated_impact_usd,
                                "produced_by_agent": a.produced_by_agent,
                                "drafted_content": (
                                    {
                                        "channel": a.drafted_content.channel,
                                        "recipient": a.drafted_content.recipient,
                                        "subject": a.drafted_content.subject,
                                        "body": a.drafted_content.body,
                                    }
                                    if a.drafted_content
                                    else None
                                ),
                            }
                            for a in plan.actions
                        ],
                    }
                )

                # ----- Step 4: compose memo -------------------------
                decision_trail = (
                    detector.decisions
                    + assessor.decisions
                    + router.deal_auditor.decisions
                    + router.merchant_health_monitor.decisions
                    + router.chatbot_intelligence.decisions
                    + router.decisions
                    + drafter.decisions
                )
                memo = _run_agent(
                    bus,
                    "executive_reporter",
                    input_summary=f"cluster + impact + plan + {len(decision_trail)} decisions",
                    fn=lambda: reporter.report(
                        cluster, impact, plan,
                        upstream_decisions=decision_trail,
                    ),
                    output_summary_fn=lambda m: f"memo={m.memo_id}",
                )

                # Persist memo to disk
                memo_path = run_dir / f"{memo.memo_id}.md"
                memo_path.write_text(
                    f"# {memo.title}\n\n"
                    f"_Generated: {memo.generated_at.isoformat()}_  \n"
                    f"_Cluster: {memo.cluster.cluster_id}_  \n"
                    f"_Memo: {memo.memo_id}_\n\n"
                    f"{memo.summary_markdown}\n"
                )
                json_path = run_dir / f"{memo.memo_id}.json"
                json_path.write_text(
                    json.dumps(memo.model_dump(mode="json"), indent=2, default=str)
                )

                emit(
                    {
                        "type": "memo_written",
                        "ts": now_ms(),
                        "memo_id": memo.memo_id,
                        "title": memo.title,
                        "summary_markdown": memo.summary_markdown,
                        "memo_path": str(memo_path),
                        "json_path": str(json_path),
                        "n_triggered": len(memo.triggered_actions),
                        "n_pending": len(memo.pending_human_approval),
                    }
                )
                summary["memos"].append(
                    {"memo_id": memo.memo_id, "path": str(memo_path)}
                )

        # Compute total cost
        all_decisions = (
            detector.decisions
            + assessor.decisions
            + router.deal_auditor.decisions
            + router.merchant_health_monitor.decisions
            + router.chatbot_intelligence.decisions
            + router.decisions
            + drafter.decisions
            + reporter.decisions
        )
        total_in = sum(d.input_tokens for d in all_decisions)
        total_out = sum(d.output_tokens for d in all_decisions)
        # Per-million-token pricing per model. Mixed-model runs (Sonnet for
        # the reasoning agents + Haiku for ActionDrafter) require we price
        # each call separately, not the global token sum at a single rate.
        _pricing = {
            "claude-sonnet-4-6":         (3.0, 15.0),
            "claude-opus-4-7":           (15.0, 75.0),
            "claude-haiku-4-5":          (1.0, 5.0),
            "claude-haiku-4-5-20251001": (1.0, 5.0),
        }
        total_cost = 0.0
        for d in all_decisions:
            in_price, out_price = _pricing.get(d.model, (3.0, 15.0))
            total_cost += (d.input_tokens * in_price + d.output_tokens * out_price) / 1_000_000
        total_calls = len(all_decisions)

        emit(
            {
                "type": "pipeline_complete",
                "ts": now_ms(),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "memos": summary["memos"],
                "total_calls": total_calls,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "total_cost_usd": round(total_cost, 4),
            }
        )
        summary["total_cost_usd"] = round(total_cost, 4)
        return summary

    except Exception as exc:
        emit(
            {
                "type": "error",
                "ts": now_ms(),
                "where": "pipeline",
                "message": str(exc),
                "exception_type": type(exc).__name__,
            }
        )
        emit(
            {
                "type": "pipeline_complete",
                "ts": now_ms(),
                "run_id": run_id,
                "memos": summary["memos"],
                "failed": True,
                "error": str(exc),
            }
        )
        raise


def _wrap_subagent(
    agent: Any, method_name: str, label: str, emit: Callable[[dict], None]
) -> None:
    """Monkey-patch one method of a sub-agent instance to emit lifecycle events.

    Used for the three agents invoked by the L9 router. The wrapper:
    - emits ``sub_agent_invoked`` (so the UI can draw the parent→child arrow)
    - emits ``agent_start`` with an input summary (size of the input collection)
    - flips the contextvar so SQL/LLM events nested within carry the
      sub-agent label (not "cross_stream_router")
    - emits ``agent_complete`` with an output summary (number of actions)
    - emits ``agent_error`` if the call raises
    """
    original = getattr(agent, method_name)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        emit(
            {
                "type": "sub_agent_invoked",
                "ts": now_ms(),
                "parent": "cross_stream_router",
                "agent": label,
            }
        )
        # Build a friendly input summary based on the typical first argument.
        input_summary = ""
        if args:
            first = args[0]
            if isinstance(first, list):
                input_summary = f"{len(first)} item(s)"
                if first and isinstance(first[0], str):
                    input_summary += f" ({first[0]}…)"
            elif first is None:
                input_summary = "global analysis"
            elif type(first).__name__ in ("Dataset", "TracingDataset"):
                input_summary = "global analysis (full dataset)"
            else:
                input_summary = type(first).__name__
        emit(
            {
                "type": "agent_start",
                "ts": now_ms(),
                "agent": label,
                "input_summary": input_summary or "(no args)",
            }
        )
        token = set_current_agent(label)
        started = now_ms()
        try:
            result = original(*args, **kwargs)
        except Exception as exc:
            emit(
                {
                    "type": "agent_error",
                    "ts": now_ms(),
                    "agent": label,
                    "message": str(exc),
                    "exception_type": type(exc).__name__,
                }
            )
            raise
        finally:
            reset_current_agent(token)

        # Output summary
        if hasattr(result, "__len__"):
            output_summary = f"{len(result)} action(s)"
        else:
            output_summary = "ok"
        emit(
            {
                "type": "agent_complete",
                "ts": now_ms(),
                "agent": label,
                "duration_ms": now_ms() - started,
                "output_summary": output_summary,
            }
        )
        return result

    setattr(agent, method_name, wrapped)


def _run_agent(
    bus: EventBus,
    agent_name: str,
    *,
    input_summary: str,
    fn: Callable[[], Any],
    output_summary_fn: Callable[[Any], str],
) -> Any:
    """Wrap an agent call with start/complete events and contextvar setup."""
    bus.emit(
        {
            "type": "agent_start",
            "ts": now_ms(),
            "agent": agent_name,
            "input_summary": input_summary,
        }
    )
    token = set_current_agent(agent_name)
    started = now_ms()
    try:
        result = fn()
    except Exception as exc:
        bus.emit(
            {
                "type": "agent_error",
                "ts": now_ms(),
                "agent": agent_name,
                "message": str(exc),
                "exception_type": type(exc).__name__,
            }
        )
        raise
    finally:
        reset_current_agent(token)

    bus.emit(
        {
            "type": "agent_complete",
            "ts": now_ms(),
            "agent": agent_name,
            "duration_ms": now_ms() - started,
            "output_summary": output_summary_fn(result),
        }
    )
    return result

"""CLI entry point for LOOP.

Run with `uv run loop` after `uv sync`.
"""

from datetime import datetime
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

# Load .env if present so ANTHROPIC_API_KEY and friends are available without
# requiring the caller to export them by hand.
load_dotenv()

app = typer.Typer(
    name="loop",
    help="LOOP — agentic operational intelligence prototype.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def stats(
    data_dir: Path = typer.Option(Path("data"), help="Directory containing the CSVs."),
) -> None:
    """Show high-level dataset statistics and the screaming signals."""
    from loop.data.loader import Dataset

    with Dataset.open(data_dir) as ds:
        # Volume per table
        vol = Table(title="Dataset volume", show_header=True, header_style="bold magenta")
        vol.add_column("Table")
        vol.add_column("Rows", justify="right")
        for view in ["merchants", "deals", "orders", "cs_contacts", "escalations", "chatbot_sessions"]:
            n = ds.query(f"SELECT COUNT(*) AS n FROM {view}")[0]["n"]
            vol.add_row(view, f"{n:,}")
        console.print(vol)

        # Screaming signals
        sig = Table(title="Screaming signals", show_header=True, header_style="bold red")
        sig.add_column("Signal")
        sig.add_column("Value", justify="right")
        sig.add_column("Target")

        misconf = ds.query(
            """
            SELECT
              SUM(CASE WHEN is_final_sale THEN 1 ELSE 0 END) AS fs,
              SUM(CASE WHEN is_final_sale AND is_final_sale_misconfigured THEN 1 ELSE 0 END) AS bad
            FROM deals
            """
        )[0]
        pct = 100 * misconf["bad"] / max(misconf["fs"], 1)
        sig.add_row("Final Sale misconfiguration rate", f"{pct:.1f}%", "~79%")

        crit = ds.query(
            "SELECT COUNT(*) AS n FROM merchants "
            "WHERE quality_trajectory='critical' AND status='active'"
        )[0]["n"]
        sig.add_row("Critical merchants still active", f"{crit}", ">0")

        repeat = ds.query(
            """
            SELECT
              ROUND(100.0 * SUM(CASE WHEN is_repeat_root_cause THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct
            FROM escalations
            """
        )[0]["pct"]
        sig.add_row("Repeat root cause rate", f"{repeat}%", "~65%")

        cdpu = ds.query(
            "SELECT ROUND(100.0 * (SELECT COUNT(*) FROM cs_contacts) / "
            "(SELECT COUNT(*) FROM orders), 1) AS pct"
        )[0]["pct"]
        sig.add_row("Customer Defects Per Unit (CDPU)", f"{cdpu}%", "~12%")

        console.print(sig)


@app.command()
def pipeline(
    data_dir: Path = typer.Option(Path("data"), help="Directory containing the CSVs."),
    max_clusters: int = typer.Option(
        2,
        help="Process only the top-N most severe clusters. Use -1 for all clusters.",
    ),
    output_dir: Path = typer.Option(
        Path("runs"), help="Where to persist the run artifacts."
    ),
) -> None:
    """Run the full LOOP agent pipeline end-to-end on the dataset.

    Chains: ClusterDetector → ImpactAssessor → CrossStreamRouter (L9) →
    ActionDrafter → ExecutiveReporter. Persists each run under
    `runs/<timestamp>/` for audit.
    """
    import json as _json

    from loop.agents.action_drafter import ActionDrafter
    from loop.agents.cluster_detector import ClusterDetector
    from loop.agents.cross_stream_router import CrossStreamRouter
    from loop.agents.executive_reporter import ExecutiveReporter
    from loop.agents.impact_assessor import ImpactAssessor
    from loop.data.loader import Dataset

    run_id = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[dim]run_id:[/dim] {run_id}  [dim]→[/dim] {run_dir}\n")

    with Dataset.open(data_dir) as ds:
        detector = ClusterDetector()
        assessor = ImpactAssessor()
        router = CrossStreamRouter()
        drafter = ActionDrafter()
        reporter = ExecutiveReporter()

        console.print("[bold cyan]Step 1[/bold cyan] · detecting clusters...")
        clusters = detector.detect(ds)
        console.print(f"  found {len(clusters)} cluster(s)\n")

        if max_clusters > 0:
            clusters = clusters[:max_clusters]

        for c in clusters:
            console.rule(f"[bold]{c.cluster_id}[/bold]  [magenta]{c.root_cause.value}[/magenta]")
            console.print(f"[bold]Severity:[/bold] {c.severity}   [bold]Confidence:[/bold] {c.confidence}")
            console.print(f"[bold]Volume:[/bold] {len(c.escalation_ids)} escalations across "
                          f"{len(c.affected_merchant_ids)} merchants")
            console.print(f"\n[dim]Description:[/dim]")
            console.print(f"  {c.description}\n")

            console.print("[bold cyan]Step 2[/bold cyan] · assessing impact...")
            impact = assessor.assess(c, ds)
            tbl = Table(show_header=False, header_style="bold")
            tbl.add_column("metric", style="cyan")
            tbl.add_column("value", justify="right")
            tbl.add_row("Direct cost incurred", f"${impact.direct_cost_usd:,.2f}")
            tbl.add_row("Blast radius (orders in 30d)", f"{impact.blast_radius_orders:,}")
            tbl.add_row("Projected 30d cost (no action)", f"${impact.projected_30d_cost_usd:,.0f}")
            tbl.add_row("Confidence", str(impact.confidence))
            console.print(tbl)
            console.print()

            console.print("[bold cyan]Step 3[/bold cyan] · L9 cross-stream routing (agents calling agents)...")
            plan = router.route(c, impact, ds)
            console.print(f"  [bold]Plan {plan.plan_id}[/bold] — {len(plan.actions)} action(s)")
            console.print(f"  [dim]Rationale:[/dim] {plan.rationale}\n")

            if plan.actions:
                action_tbl = Table(show_header=True, header_style="bold magenta")
                action_tbl.add_column("Action")
                action_tbl.add_column("Target")
                action_tbl.add_column("Risk")
                action_tbl.add_column("Approval")
                action_tbl.add_column("Rationale", overflow="fold")
                for a in plan.actions:
                    action_tbl.add_row(
                        a.action_type.value,
                        a.target_id,
                        a.risk_level.value,
                        "human" if a.requires_human_approval else "auto",
                        a.rationale,
                    )
                console.print(action_tbl)
            console.print()

            console.print("[bold cyan]Step 3.5[/bold cyan] · drafting concrete content per action...")
            plan = drafter.draft(plan, c, impact)
            n_drafted = sum(1 for a in plan.actions if a.drafted_content)
            console.print(f"  drafted {n_drafted}/{len(plan.actions)} action(s)\n")

            console.print("[bold cyan]Step 4[/bold cyan] · composing executive memo...")
            decision_trail = (
                detector.decisions + assessor.decisions
                + router.deal_auditor.decisions
                + router.merchant_health_monitor.decisions
                + router.chatbot_intelligence.decisions
                + router.decisions
                + drafter.decisions
            )
            memo = reporter.report(
                c, impact, plan,
                upstream_decisions=decision_trail,
            )

            console.rule(f"[bold green]MEMO {memo.memo_id}[/bold green]")
            console.print(f"[bold]{memo.title}[/bold]\n")
            console.print(memo.summary_markdown)
            console.print()

            # Persist memo + structured payload
            memo_path = run_dir / f"{memo.memo_id}.md"
            memo_path.write_text(
                f"# {memo.title}\n\n"
                f"_Generated: {memo.generated_at.isoformat()}_  \n"
                f"_Cluster: {memo.cluster.cluster_id}_  \n"
                f"_Memo: {memo.memo_id}_\n\n"
                f"{memo.summary_markdown}\n"
            )
            (run_dir / f"{memo.memo_id}.json").write_text(
                _json.dumps(memo.model_dump(mode="json"), indent=2, default=str)
            )
            console.print(f"[dim]written:[/dim] {memo_path}\n")

    # Cost summary across all agents
    all_decisions = (
        detector.decisions + assessor.decisions
        + router.deal_auditor.decisions + router.merchant_health_monitor.decisions
        + router.chatbot_intelligence.decisions
        + router.decisions + drafter.decisions + reporter.decisions
    )
    _print_cost_summary(all_decisions)


def _print_cost_summary(decisions: list) -> None:
    """Aggregate token usage by agent and print a cost table.

    Pricing (per million tokens, USD):
      claude-sonnet-4-6: $3 input / $15 output
      claude-opus-4-7:   $15 input / $75 output
      claude-haiku-4-5:  $1 input / $5 output

    The same per-decision token / model data lives in
    `runs/<timestamp>/MEMO-*.json` under `decision_trail`, so we don't
    persist a separate `cost_summary.json` file — that would be a redundant
    artifact. This function only prints the table for immediate feedback.
    """
    if not decisions:
        return

    pricing = {
        "claude-sonnet-4-6": (3.0, 15.0),
        "claude-opus-4-7": (15.0, 75.0),
        "claude-haiku-4-5": (1.0, 5.0),
        "claude-haiku-4-5-20251001": (1.0, 5.0),
    }

    by_agent: dict[str, dict] = {}
    for d in decisions:
        e = by_agent.setdefault(
            d.agent_name,
            {"calls": 0, "in_tokens": 0, "out_tokens": 0, "duration_ms": 0, "model": d.model},
        )
        e["calls"] += 1
        e["in_tokens"] += d.input_tokens
        e["out_tokens"] += d.output_tokens
        e["duration_ms"] += d.duration_ms

    tbl = Table(title="Run cost summary", header_style="bold magenta")
    tbl.add_column("Agent", style="cyan")
    tbl.add_column("Calls", justify="right")
    tbl.add_column("In tokens", justify="right")
    tbl.add_column("Out tokens", justify="right")
    tbl.add_column("Latency (s)", justify="right")
    tbl.add_column("Cost", justify="right")

    total_cost = 0.0
    total_in = 0
    total_out = 0
    total_calls = 0
    total_ms = 0

    for name, e in by_agent.items():
        in_price, out_price = pricing.get(e["model"], (3.0, 15.0))
        cost = (e["in_tokens"] * in_price + e["out_tokens"] * out_price) / 1_000_000
        total_cost += cost
        total_in += e["in_tokens"]
        total_out += e["out_tokens"]
        total_calls += e["calls"]
        total_ms += e["duration_ms"]
        tbl.add_row(
            name,
            str(e["calls"]),
            f"{e['in_tokens']:,}",
            f"{e['out_tokens']:,}",
            f"{e['duration_ms']/1000:.1f}",
            f"${cost:.3f}",
        )

    tbl.add_row(
        "[bold]Total[/bold]",
        f"[bold]{total_calls}[/bold]",
        f"[bold]{total_in:,}[/bold]",
        f"[bold]{total_out:,}[/bold]",
        f"[bold]{total_ms/1000:.1f}[/bold]",
        f"[bold]${total_cost:.3f}[/bold]",
    )

    console.print()
    console.print(tbl)


@app.command()
def eval(
    golden_set: Path = typer.Option(
        Path("tests/eval/golden_set.json"),
        help="Path to the hand-labelled golden set JSON.",
    ),
    limit: int = typer.Option(
        -1, help="Run only the first N cases. Use -1 for all cases."
    ),
    save: Path = typer.Option(
        None,
        help="If set, save the EvalReport JSON to this path.",
    ),
) -> None:
    """Evaluate the EscalationClassifier against a golden set."""
    from loop.eval import evaluate

    if not golden_set.exists():
        console.print(f"[red]Golden set not found at {golden_set}[/red]")
        raise typer.Exit(code=1)

    n = None if limit < 0 else limit
    console.print(f"[bold cyan]LOOP eval[/bold cyan] — running on {golden_set}")
    if n:
        console.print(f"  limited to first {n} cases\n")
    else:
        console.print()

    report = evaluate(golden_set, limit=n)

    # Per-case table
    case_tbl = Table(show_header=True, header_style="bold magenta", title="Per-case results")
    case_tbl.add_column("Case", style="cyan", no_wrap=True)
    case_tbl.add_column("Expected", style="dim")
    case_tbl.add_column("Predicted")
    case_tbl.add_column("Sev", justify="center")
    case_tbl.add_column("Prev", justify="center")
    case_tbl.add_column("Action", justify="center")
    case_tbl.add_column("Notes excerpt", overflow="fold")

    def _mark(ok: bool) -> str:
        return "[green]✓[/green]" if ok else "[red]✗[/red]"

    for c in report.cases:
        case_tbl.add_row(
            c.case_id,
            c.expected_root_cause.value,
            f"{_mark(c.root_cause_match)} {c.predicted_root_cause.value}",
            _mark(c.severity_in_range),
            _mark(c.is_preventable_match),
            _mark(c.next_action_in_range),
            c.notes_excerpt + ("…" if len(c.notes_excerpt) >= 80 else ""),
        )
    console.print(case_tbl)
    console.print()

    # Aggregate metrics
    agg = Table(show_header=True, header_style="bold magenta", title="Aggregate accuracy")
    agg.add_column("Dimension")
    agg.add_column("Correct", justify="right")
    agg.add_column("Total", justify="right")
    agg.add_column("Accuracy", justify="right")

    def _row(label: str, num: int, denom: int) -> None:
        pct = 100 * num / max(denom, 1)
        color = "green" if pct >= 80 else ("yellow" if pct >= 60 else "red")
        agg.add_row(label, str(num), str(denom), f"[{color}]{pct:.1f}%[/{color}]")

    _row("Root cause exact match", report.n_root_cause_correct, report.n_cases)
    _row("Severity in range", report.n_severity_in_range, report.n_cases)
    _row("Is preventable exact match", report.n_is_preventable_correct, report.n_cases)
    _row("Next action in range", report.n_next_action_in_range, report.n_cases)
    _row("All four correct", report.n_all_correct, report.n_cases)
    console.print(agg)
    console.print()

    # Confusion matrix (compact)
    if report.confusion_matrix:
        cm = Table(show_header=True, header_style="bold magenta", title="Confusion matrix (rows = expected, cols = predicted)")
        # Collect all categories that appear
        all_cats = sorted(set(report.confusion_matrix.keys()) | {
            k for v in report.confusion_matrix.values() for k in v.keys()
        })
        cm.add_column("Expected ↓ / Predicted →", style="dim")
        for cat in all_cats:
            cm.add_column(cat[:6], justify="right")
        for expected_cat in all_cats:
            row = [expected_cat]
            for predicted_cat in all_cats:
                v = report.confusion_matrix.get(expected_cat, {}).get(predicted_cat, 0)
                if v == 0:
                    row.append("·")
                elif expected_cat == predicted_cat:
                    row.append(f"[green]{v}[/green]")
                else:
                    row.append(f"[red]{v}[/red]")
            cm.add_row(*row)
        console.print(cm)
        console.print()

    # Footer summary
    console.print(
        f"[bold]Latency:[/bold] avg {report.avg_duration_ms:,.0f} ms · "
        f"total {report.total_duration_s:,.1f} s · "
        f"approximate cost: ${report.n_cases * 0.005:.2f}"
    )

    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(report.model_dump_json(indent=2))
        console.print(f"[dim]report saved to {save}[/dim]")



if __name__ == "__main__":
    app()

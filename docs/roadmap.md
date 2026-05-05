# Roadmap — optional improvements

> Status: Tier 1 (eval framework, cost tracking) is complete. Tier 2 F
> (ChatbotIntelligenceAgent) is complete. Two features were built and
> later removed in the 2026-05-05 cleanup because they didn't fit a
> static-dataset review use case: cross-run memory (re-runs inflated the
> counters) and AnomalyDetection (the watchdog always reported 0%
> unknown / HEALTHY). Both are documented below as Tier 3 production
> roadmap items: they make sense alongside a live data stream, not
> against a fixed CSV. Everything else below is optional and
> self-contained.

---

## How to read this

For each item:

- **What it does** — the user-visible behaviour it adds.
- **Why it matters** — the differentiation it adds for an interview reviewer (Giovanni Lagasio's profile in particular).
- **Implementation approach** — concrete technical sketch.
- **Estimated effort** — a single contributor with the existing codebase loaded.
- **Risks** — common pitfalls to watch for.

---

# Tier 2 — Polish (each 2-4 hours)

These extend the existing surface without adding new architectural concepts.
Highest ROI per hour for an interview-stage prototype.

## D — Anomaly detection agent (built and removed)

**Status.** Implemented on 2026-05-05 and **removed the same evening**.
The watchdog ran a SQL query comparing the recent rate of
`unknown`-classified escalations against the 90-day baseline; if the
delta crossed +5pp it called Claude to propose new taxonomy categories
from sample notes. Against the static official EQT dataset (0%
`unknown`), it always reported HEALTHY with no LLM call — adding a
visible agent box, an artifact card and an endpoint that did literally
nothing operationally during demos. The defense for the 20% holdout
accuracy was reframed structurally (quarterly taxonomy review, runtime
drift as a Tier 3 production roadmap item).

**When to reintroduce.** Alongside the production deployment, where new
escalations arrive every day and `unknown` rates can genuinely shift.
Against a fixed dataset it is theatre; against a live stream it is
useful. If reintroduced:

1. Compute baseline from a rolling window (90 days) using the production
   warehouse, not the demo dataset.
2. Trigger the LLM step only when SQL detects ≥5pp drift, so the
   majority of healthy days stay free.
3. Output a Pydantic `TaxonomyDriftAlert` with proposed new categories;
   feed those into the next quarterly taxonomy review.

## E — Review CLI (`loop review`)

**What it does.** An interactive CLI command that loads pending actions
(those with `requires_human_approval=true` from previous runs) and lets the
user approve, reject, defer, or expand each.

**Why it matters.** The proposal says "approval routing" multiple times. The
prototype today only flags `requires_human_approval=true`. Wiring the actual
review loop closes the human-in-loop story end to end.

**Implementation approach.**
1. Add a small DuckDB store (`runs/pending_actions.duckdb` or similar)
   that the pipeline writes pending actions to with `status = 'pending'`
   on every invocation.
2. On every pipeline run, insert pending actions with their full context
   (rationale, drafted_content, cluster reference) so review is offline.
3. New CLI: `loop review` reads `status='pending'`, prints them one at a
   time with full context, accepts keystrokes:
   - `a` — approve (mark status approved, log timestamp + reason)
   - `r` — reject (mark status rejected, prompt for reason)
   - `d` — defer (skip for now)
   - `i` — show full detail (cluster description, related escalations)
   - `q` — quit
4. Use `typer` + `rich.prompt.Prompt` or plain `input()`.

**Estimated effort.** 3-4 hours. The terminal UX takes most of it.

**Risks.**
- Avoid scope creep into a full TUI. Keep it CLI-simple.
- Persist user identity (just a `--reviewer NAME` flag) so the audit trail
  is honest.

## F — ChatbotIntelligenceAgent ✅ DONE 2026-05-04

**What it does.** A new agent that processes `chatbot_sessions.csv` to detect
false deflections by intent type and feed signals to the CrossStreamRouter.

**Why it matters.** The case study explicitly lists chatbot deflection
quality as one of the data signals, and the official `data/README.md`
flags `is_false_deflection` directly: *"Chatbot sessions where
is_false_deflection = True — what intents fail?"*. Wiring it in:
- Demonstrates fluency with all six datasets, not just the obvious ones.
- Adds a real upstream signal to Stream 6 (escalation prevention).
- Gives the router a third sub-agent to invoke, deepening the L9 surface.

**Implementation (delivered 2026-05-04).**
1. ✅ `ChatbotIntelligenceAgent` in `src/loop/agents/chatbot_intelligence.py`.
2. ✅ SQL aggregation: per intent, count `is_false_deflection=true` rate,
   correlate with `escalations_after_false_deflection` (per-customer chain).
3. ✅ LLM enrichment: produces one `alert_product_team` action per failing
   intent, with rationale citing rate + count + post-deflection escalations.
4. ✅ `target_id = bot.intent.<intent_name>`, `target_type = "system"`.
5. ✅ Wired as fourth tool in `CrossStreamRouter`
   (`invoke_chatbot_intelligence`), no arguments needed.
6. ✅ Cluster-scoped analysis with global-fallback when customer_id overlap is
   sparse (real data has only 43 customers in both chatbot and escalations).

**Real-data validation.**
- 5 intents flagged with false-deflection rates 16.8%–18.3% (top:
  `voucher_question` at 18.3%, 302 false deflections).
- One LLM call, ~1.6k input / ~0.9k output tokens, ~$0.019 per invocation.
- Final pipeline run cost moved from $0.122 → $0.143 with the third
  sub-agent firing.
- Memo now explicitly cites *"chatbot loops trapping customers"* in the Why
  section, expanding the prevention narrative.

**Known limitations.**
- The synthetic-style customer_id structure of the dataset means
  cluster-scoped chatbot analysis is rare in practice (43 overlapping
  customers between chatbot_sessions and escalations). The agent falls back
  to global signal automatically.
- The `frustration_score` in real data is a discretised int 0–3, so the
  loader normalises to 0–1 floats; this slightly compresses signal range.

## G — Integration tests + GitHub Actions CI

**What it does.** A pytest suite that exercises the agents end-to-end on
the synthetic dataset with a mocked Anthropic client. A GitHub Actions
workflow runs the suite on every push.

**Why it matters.** Production-realism signal. Says "I do not ship code
without a green build." Reviewer can see the build badge in the README.

**Implementation approach.**
1. `tests/integration/test_pipeline.py` — runs `pipeline` with `--dry-run`
   or against a stub client.
2. Mock the `anthropic.Anthropic` client with deterministic canned responses
   so tests run in milliseconds and require no API key.
3. `.github/workflows/ci.yml` — installs uv, runs `uv sync` and `uv run pytest`.
4. README badge.

**Estimated effort.** 2-3 hours. Mocking the SDK is the tricky part.

**Risks.**
- Avoid integration tests that hit the real API on every push. Use an
  explicit `--integration-live` marker for those.

---

# Tier 3 — Ambitious additions (each 4-8 hours)

These add architectural capability rather than polish. Higher payoff but
larger surface area.

## H — RAG memory across real production runs (cluster similarity search)

**What it does.** In production (where each pipeline run sees *new*
escalations), retrieve the most similar past clusters from a historical
store and surface them in the executive memo. Memos become context-aware:
"this cluster is similar to CL-xxx from March, where the pause-and-outreach
resolution worked."

**Why it matters.** The case thesis is "we don't learn." Closing the
learning loop in production is a strategic differentiator.

**Why it's a Tier 3, not Tier 1.** A simpler DuckDB-based "remember every
prior cluster" version was implemented in May 2026 and removed shortly
after — the static-dataset use case made the feature contaminate the
numbers (re-runs inflated counts) and required a `simulate-history`
workaround that confused reviewers more than it helped. RAG memory only
makes sense when the inputs are genuinely distinct (new escalations every
day in production), so this should ship alongside the production
deployment, not as a prototype demo.

**Implementation approach (production).**
1. Persist every detected cluster to a DuckDB or Postgres table with a
   vector column. Use Anthropic's embeddings API or a local model
   (`sentence-transformers`).
2. Embed each cluster's description and store it on creation.
3. In `ImpactAssessor` or `ExecutiveReporter`, retrieve top-3 nearest
   neighbours by cosine similarity.
4. Surface in the memo as a "Prior incidents" section.

**Estimated effort.** 4-6 hours of code, plus the production-grade
infrastructure to feed it real (not synthetic) data.

**Risks.**
- Re-introducing it on a static demo dataset reproduces the contamination
  problem; build it only when there's a real stream of new incidents.
- Embedding cost adds up at production volumes. Cache aggressively.

## I — Streaming demo (`loop watch`)

**What it does.** A CLI command that simulates an event stream of new
escalations arriving and shows clusters forming in real time, with a Rich
live-updating dashboard.

**Why it matters.** Excellent for the Loom video and the live demo in the
walkthrough. Visual proof that the system reacts to data.

**Implementation approach.**
1. Replay `cs_contacts.csv` and `escalations.csv` ordered by `opened_at`.
2. Tick through events at a configurable speed (default 1 event per second
   or so).
3. Use `rich.live` to render a status panel: cluster count, recent
   escalations, latest decisions.
4. Optional: trigger the cluster detector at intervals to show clusters
   "emerging."

**Estimated effort.** 4-6 hours.

**Risks.**
- Resist the temptation to make it a real streaming pipeline (Kafka, etc).
  Keep it a CLI-rendered simulation. The case is a prototype.

## J — Real Slack / email integration

**What it does.** Replace the mocked side effects (logged to disk) with
real outgoing notifications to a Slack channel or email address.

**Why it matters.** Demonstrates the "execution" side of the action plane,
not just decision logic.

**Implementation approach.**
1. Add `loop/notifications/` module with `SlackSender` and `EmailSender`
   classes.
2. Configure via env vars (`SLACK_WEBHOOK_URL`, `SMTP_*`).
3. `MerchantOutreachAgent` writes the email content; `SlackSender` posts
   the executive memo to a channel.
4. Add a `--dry-run` global flag so the reviewer can run without
   credentials.

**Estimated effort.** 4-5 hours.

**Risks.**
- Spam protection. The case dataset has fake email addresses; never wire
  it to a real merchant database during development.
- Compliance — the proposal mentions GDPR. Mark all real-output runs as
  test mode.

## K — Web dashboard ✅ COMPLETE

A FastAPI + SSE single-page web UI ships with the prototype as
`loop-web`. See `prototype/src/loop/web/README.md` for the architecture.
Live observability of every agent, sub-agent invocation, SQL query and
LLM call; per-action drafted-content preview; per-agent cost breakdown;
latency timeline; Past runs drawer that reconstructs the full UI state
from any persisted memo on disk.

---

# Tier 4 — Production-grade (each 1-3 days)

These move the prototype from "demo" to "could actually be deployed." Out of
scope for the case study unless explicitly requested.

## L — Containerised deployment guide

**What it does.** Dockerfile + docker-compose + a one-page `DEPLOY.md` that
walks through running LOOP as a scheduled service.

**Why it matters.** Optional but compelling — shows the prototype is
deploy-ready, not just runnable.

**Implementation approach.**
1. Multi-stage Dockerfile (build with uv, runtime minimal).
2. `docker-compose.yml` with the prototype + a Postgres service for
   any persistent store needed in production.
3. A scheduled cron container that runs `loop pipeline` every hour.
4. Document in `DEPLOY.md`.

**Estimated effort.** 1 day.

**Risks.**
- Migrating from DuckDB to Postgres requires a small data-layer abstraction
  (today the loader assumes DuckDB).

## M — Multi-language support

**What it does.** Internationalises the system so it can process notes
written in multiple languages (Spanish, Portuguese, Italian, etc.) without
loss of accuracy. Groupon operates in 12 countries.

**Why it matters.** Real-world fit. The current prompts are English-only;
notes in other languages will silently degrade classification.

**Implementation approach.**
1. Add a language-detection step to `EscalationClassifier` (cheap LLM call
   or `langdetect` library).
2. If non-English, translate to English before classification (or rely on
   Sonnet's multilingual capability — measure on a test set).
3. Keep system prompts English (they instruct the model). Notes can be
   any language.
4. Extend the golden set with at least 4 cases per supported language.

**Estimated effort.** 1-2 days.

**Risks.**
- Sonnet handles 30+ languages natively. Often you do not need explicit
  translation, just an instruction to handle multilingual input. Test
  before adding the translation hop.

## N — Confidence-thresholded autonomous escalation

**What it does.** Make the human-approval boundary configurable per action
type. Specific action types (e.g. `merchant_outreach` for low-tier merchants)
become L10-eligible above a confidence threshold, while everything else
remains L8/L9.

**Why it matters.** Allows graduating specific action types to full
autonomy as confidence data accumulates. Roadmap from "always require
approval" to "approve below threshold" is the right product evolution.

**Implementation approach.**
1. Per-action-type config: `risk_policy.yaml` with thresholds and approval
   requirements.
2. Update `ProposedAction.requires_human_approval` to be computed from
   policy at runtime.
3. Loaded via env or a config file passed to the CLI.

**Estimated effort.** 1 day.

**Risks.**
- This is where L10 lives in your future. Do not enable without good
  baseline data on accuracy by action type.

## O — Production-grade observability

**What it does.** Structured logs (JSON), metrics emission (Prometheus or
Datadog), tracing (OpenTelemetry).

**Why it matters.** Production-deploy table stakes. Not interview-relevant
unless asked.

**Implementation approach.**
1. Replace the print statements with `structlog`.
2. Add `opentelemetry-api` instrumentation around each agent call.
3. Export metrics: tokens per minute, cost per minute, errors per agent.

**Estimated effort.** 2-3 days.

---

# Decision criteria

| If you have ... | Build ... |
|---|---|
| 2-3 hours and want one more bullet point | G (CI) — production-realism signal |
| 3-4 hours and want a story moment | E (review CLI) — closes the human-in-loop arc |
| 4-6 hours and want demo gold | I (streaming demo) — best for the Loom video |
| Tier 3 production work | H (RAG memory) and D (drift detection) — both removed from the prototype, redeploy alongside the production stream |

**Standing recommendation if you want one more thing:** **G** (Integration
tests + CI). Production-realism signal, README badge, no demo surface
area to risk.

---

# What NOT to build

- **A real fine-tuned model.** Sonnet 4.6 with tool_use is sufficient.
  Fine-tuning costs and complexity are wildly disproportionate to gains.
- **A custom orchestration framework.** The Anthropic SDK already does this
  cleanly. Wrapping it in your own DSL is anti-signal.
- **A frontend for the entire pipeline.** The CLI is the right interface
  for a prototype. A dashboard is a delight, but a full SPA is overkill.
- **Live integrations with Groupon's real systems.** That is the production
  scope, not the prototype scope. The case explicitly tests reasoning, not
  integration plumbing.

---

# Cost of running the optional tiers

If you run the eval after building each tier-2 item, expect:

| Action | Approx cost | Why |
|---|---|---|
| Run `loop eval` once | ~$0.10 | 20 LLM calls × Sonnet 4.6 |
| Run `loop pipeline` once with all clusters | ~$0.30 | 25 calls including L9 router |

So the total API spend to build and verify Tier 2 (D, E, F, G) is well
under $2. A new Anthropic account's $5 free credit covers everything in
this document.

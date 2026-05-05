# LOOP web UI

> A live observability dashboard for the LOOP agent pipeline.
> Single page, split layout. Left: agent flow diagram with state per agent.
> Right: live event log (SQL queries, LLM prompts, LLM responses, tool calls,
> agent start/complete, memo).

This module is **purely additive** — none of the existing agent code is
modified. Tracing is achieved through dependency-injected wrappers
([`instrumentation.py`](instrumentation.py)) that the streaming runner
([`pipeline_runner.py`](pipeline_runner.py)) passes to each agent.

If you ever want to drop the UI, delete this folder. Nothing in
`src/loop/agents/` or `src/loop/main.py` depends on it.

---

## Quick start

```bash
# from prototype/
uv sync --extra web                   # one-time, installs fastapi + uvicorn + sse-starlette
uv run loop-web                       # http://127.0.0.1:8000
```

Then open the URL in your browser and click **Run pipeline**.

Optional flags:

```bash
uv run loop-web --port 9000           # custom port
uv run loop-web --host 0.0.0.0        # bind all interfaces (LAN access)
```

---

## What you see

### Left pane — agent flow

A vertical diagram of the LOOP pipeline:

```
┌─────────────────────┐
│  ClusterDetector    │   Stream 6
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  ImpactAssessor     │   Stream 6 · SQL + LLM
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ CrossStreamRouter   │   L9
└──────────┬──────────┘
           │
   ┌───────┼───────┐
   ▼       ▼       ▼
[DealAud][Merch][ChatBot]   Streams 1, 2, 6
           │
           ▼
┌─────────────────────┐
│ ExecutiveReporter   │   meta · P0–P3 priority scoring
└─────────────────────┘
```

Each agent box has four states:

- **idle** — gray, dimmed
- **active** — terracotta border, pulsing animation
- **complete** — green border, with a check
- **error** — terracotta-filled if the agent raised

Below the diagram, a **cluster card** appears once a cluster is selected
(after ClusterDetector). At the very bottom, a **run footer** shows
running totals: number of LLM calls, tokens in/out, accumulated cost,
elapsed time.

### Right pane — live event log

Every event emitted by the pipeline becomes a card. Cards are color-coded
by event type:

| Tag | Meaning |
|---|---|
| `pipeline_start` | the run has begun |
| `agent_start` | an agent has started executing |
| `sql_query` | a DuckDB query was run, with rows returned and duration |
| `llm_prompt` | a Claude API call was issued — system, messages, tools |
| `llm_response` | the model responded — tokens, stop_reason, tool_uses |
| `cluster_selected` | a cluster was picked for the rest of the pipeline |
| `agent_complete` | an agent finished, with output summary and duration |
| `memo_written` | the executive memo is on disk |
| `pipeline_complete` | done — totals shown |
| `error` / `agent_error` | something failed |

Long fields (system prompts, messages, SQL bodies, response text) are
collapsed inside `<details>` tags. Click "view SQL" / "system prompt" /
"response text" to expand.

The header above the log lets you toggle between **Timeline** view (the
default chronological stream) and **Grouped** view (events bundled by
agent), and shows a running counter of total events.

When the pipeline completes, the **memo card** appears with the
executive memo's title and rendered markdown body. Action lines are
labelled `P0` / `P1` / `P2` / `P3` according to the ExecutiveReporter's
priority score, and the buckets are sorted by descending priority.

---

## How it works

### Architecture

```
Browser  ─── EventSource (SSE) ─→  FastAPI  ─→  Worker thread
                                      │           │
                                      │           ▼
                                      │      StreamingPipelineRunner
                                      │           │
                                      │           ├── LoggingAnthropic ──→ real Anthropic client
                                      │           ├── TracingDataset ───→ real Dataset
                                      │           └── _run_agent wrapper
                                      │                        │
                                      │                        ▼
                                      │                  EventBus (queue)
                                      ▼                        │
                                 SSE stream  ←─────────────────┘
```

- **Browser** opens an `EventSource` to `/api/run`.
- **FastAPI** spins up a worker thread that runs `run_pipeline_streaming()`.
- Inside the worker, agents are constructed with **`LoggingAnthropic`** as
  their `client` parameter and a **`TracingDataset`** wrapping the real
  `Dataset`. A contextvar tracks which agent is currently active.
- Every Anthropic call, every `Dataset.query`, every agent start/complete
  emits an event onto a thread-safe **`EventBus`**.
- The FastAPI handler drains the bus and pushes events out over **SSE**.
- The browser updates the DOM in `app.js`.

### Why this design

- **No agent code changes.** All tracing happens through the existing
  `client=` parameter and method delegation. If you delete `web/`, the
  agents keep working identically.
- **One run at a time.** A global `is_running` flag prevents accidental
  parallel runs (which would multiply API spend). Concurrent calls return
  HTTP 409.
- **Heartbeats every 1s.** Even when the pipeline is mid-LLM-call (silent
  for ~10s), the SSE stream stays alive so the browser doesn't reconnect.

---

## Files

```
web/
├── README.md            ← this file
├── __init__.py
├── cli.py               ← `loop-web` entry point (argparse)
├── server.py            ← FastAPI app: /, /api/health, /api/status, /api/run
├── pipeline_runner.py   ← StreamingPipelineRunner (instruments + runs the pipeline)
├── instrumentation.py   ← LoggingAnthropic, TracingDataset, EventBus
└── static/
    ├── index.html       ← single-page UI structure
    ├── styles.css       ← Inter font, charcoal + terracotta palette
    └── app.js           ← SSE consumer + DOM updates per event type
```

---

## Pre-flight requirements

The runner does explicit pre-flight checks before instantiating any agent:

1. **`ANTHROPIC_API_KEY`** must be set (`prototype/.env` or environment).
   Missing key → emits an `error` event with a clear message and aborts.
2. **`data/`** directory must exist. Missing → `error` event with the
   resolved path so you can see what was looked up.

Both checks happen in `run_pipeline_streaming()` before any LLM call, so
no money is spent on a misconfigured run.

---

## Cost notes

A run with `--max-clusters=1` makes ~11 LLM calls and costs **~$0.15**.
The UI itself adds **zero overhead** to the agents — events are pushed
into an in-memory queue.

If you trigger 10 runs in a session, you'll spend ~$1.50. Be mindful
when demoing.

---

## Past runs

The **Past runs** button (top-right of the live activity pane) opens a
drawer that lists every memo persisted under `runs/<run_id>/`. Clicking
a run reconstructs the full UI state from its memo JSON:

- The agent flow paints every box `complete`.
- All artifact cards (cluster, impact, plan with drafted actions, memo)
  populate from the persisted payload — actions remain clickable to
  inspect their drafted email/ticket/Slack content.
- The footer totals + per-agent cost breakdown + latency timeline
  recompute from the run's `decision_trail`.
- A black sticky banner at the top of the page reads `VIEWING PAST RUN`
  with the run id and a `✕ clear` button to return to a fresh idle state.
- Starting a new live run auto-clears the past-run banner — no risk of
  streaming events on top of historic data.

This means a reviewer can navigate any past run without re-paying for an
LLM run. Cost: **$0**.

---

## Limits / not implemented

- **No prompt editing.** The UI is read-only.
- **One cluster per run** (`max_clusters=1`). Hard-coded in the frontend
  for clarity. Easy to change in `app.js` if needed.
- **Mobile not supported.** Optimised for desktop.
- **No authentication.** Bind to 127.0.0.1 only, do not expose publicly.

---

## Troubleshooting

**The Run button does nothing.** Open the browser dev console — likely
an error from the `EventSource`. The most common cause is the FastAPI
process having crashed. Check the terminal where `loop-web` is running.

**The first event never arrives.** The runner's pre-flight checks block
on `ANTHROPIC_API_KEY`. Make sure `prototype/.env` has it set, OR
launch the server with the env var: `ANTHROPIC_API_KEY=sk-... uv run loop-web`.

**A request returns 409.** Another run is already in progress.
`/api/status` shows `is_running:true`. Wait for it to finish, or
restart the server.

**The agents fire but the diagram doesn't update.** Check that JavaScript
is enabled and that the browser supports `EventSource` (all modern
browsers do).

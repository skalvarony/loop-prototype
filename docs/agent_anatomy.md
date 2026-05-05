# Agent anatomy — how LOOP agents are built

> Reference document. Walk-through of every component that makes a LOOP agent
> work, from a plain Python class to the production-style observability layers
> we wired in. Every code snippet is real code from this repository.

---

## Table of contents

1. [Mental model: what is an agent?](#1-mental-model-what-is-an-agent)
2. [The three ingredients of every agent](#2-the-three-ingredients-of-every-agent)
3. [Anatomy of an agent class](#3-anatomy-of-an-agent-class)
4. [The `tool_use` pattern in detail](#4-the-tool_use-pattern-in-detail)
5. [Pydantic ↔ JSON Schema bridge](#5-pydantic--json-schema-bridge)
6. [Request and response over the wire](#6-request-and-response-over-the-wire)
7. [Pattern A — Single-turn agent](#7-pattern-a--single-turn-agent-escalationclassifier)
8. [Pattern B — Hybrid SQL + LLM agent](#8-pattern-b--hybrid-sql--llm-agent-clusterdetector)
9. [Pattern C — Multi-turn L9 agent](#9-pattern-c--multi-turn-l9-agent-crossstreamrouter)
10. [Common infrastructure](#10-common-infrastructure)
11. [Building a new agent step-by-step](#11-building-a-new-agent-step-by-step)
12. [Pitfalls and how to avoid them](#12-pitfalls-and-how-to-avoid-them)

---

## 1. Mental model: what is an agent?

An agent is **not magic**. It is:

```
A Python class that:
  - holds state (configuration, decision trail, cost counters)
  - exposes a method that wraps a call to the Claude API
  - declares its input and output as Pydantic types
```

There is no framework running in the background. There is no service. When
you instantiate an agent and call its main method, three things happen:

1. The method builds a prompt.
2. It calls `client.messages.create(...)` against `api.anthropic.com`.
3. It parses the response into a typed Pydantic object.

If you understand a Python class with a method that makes an HTTP request,
you understand an agent.

### What an agent is *not*

| Sometimes confused with | Actually |
|---|---|
| A long-running service | One-off function call. Returns and exits. |
| A model checkpoint | The agent uses Claude. Claude is the model. The agent is the wrapper. |
| A framework | Just a Python class. No abstractions hidden inside. |
| A chatbot | The classifier never talks back to a human. It produces structured data. |

---

## 2. The three ingredients of every agent

Every LOOP agent needs exactly three things. If you can write these three,
you can write any agent.

### Ingredient 1 — A Pydantic output type (the contract)

The structured data the agent will produce. Lives in `loop/schemas.py`.

```python
class EscalationAnalysis(BaseModel):
    escalation_id: str
    root_cause: RootCauseCategory          # closed taxonomy via Enum
    confidence: ConfidenceLevel
    severity_assessment: Severity
    is_preventable: bool
    short_summary: str = Field(description="One-sentence narrative.")
    recommended_next_action: ActionType
    reasoning: str
```

This is the **contract**. The agent guarantees that whatever it returns will
parse into this shape. Downstream agents can rely on the field names and
types.

### Ingredient 2 — A system prompt (the rules)

The instruction layer. Lives at the top of the agent file as a constant.

```python
SYSTEM_PROMPT = """\
You are the EscalationClassifier inside LOOP, an agentic operational
intelligence system for an e-commerce marketplace. Your job is to read a
raw customer escalation record and produce a structured analysis...

## Root cause taxonomy (closed)
- `deal_misconfiguration` — a deal-level flag or setting is wrong...
- `merchant_not_honoring` — merchant refused to provide the service...
...

## Severity
- Be conservative. Reserve `critical` for cases where...
"""
```

This is **business logic in natural language**. Editing the system prompt
changes the agent's behaviour without touching Python. It is where domain
expertise lives.

We measured this: changing the system prompt of `EscalationClassifier`
(adding a sharper distinction between `deal_misconfiguration` and
`policy_ambiguity`) lifted accuracy from **75% to 95%** on the eval suite.
No code change.

### Ingredient 3 — A method that calls Claude

The entry point. The verb the agent answers to.

```python
def classify(self, escalation: Escalation) -> EscalationAnalysis:
    ...
```

Input is a typed Pydantic object. Output is a typed Pydantic object. What
happens in between is an LLM call.

---

## 3. Anatomy of an agent class

Every agent in this codebase follows the same skeleton:

```python
class EscalationClassifier:
    """Classify a single escalation into a structured analysis."""

    name = "escalation_classifier"          # for the decision trail

    def __init__(
        self,
        client: Anthropic | None = None,    # the Anthropic SDK client
        model: str = DEFAULT_MODEL,         # which Claude model to use
        max_tokens: int = 1024,             # output budget
    ) -> None:
        self.client = client or Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.decisions: list[AgentDecision] = []   # decision trail

    def classify(self, escalation: Escalation) -> EscalationAnalysis:
        """Public entry point. Calls Claude, returns typed output."""
        ...

    def _format_input(self, escalation: Escalation) -> str:
        """Render the input as a prompt string."""
        ...

    def _extract(self, response, *, expected_id: str) -> EscalationAnalysis:
        """Pull the structured payload out of the response."""
        ...

    def _record(self, ...) -> None:
        """Append to self.decisions for auditability."""
        ...
```

### Why this shape

- **Class, not function.** State matters: the decision trail accumulates,
  the cost gets aggregated, the model can be swapped without re-importing.
- **`name` as a class attribute.** Used everywhere we display "which agent
  produced this." Naming is part of the API.
- **`client` injected.** In production we will pass a different client (with
  retries, fallbacks, observability). Keeping it injectable means tests and
  swappable implementations work cleanly.
- **`decisions` list.** Every public call appends one entry. This is the
  audit trail downstream consumers (the executive memo) read.
- **Public method named after the verb.** `classify`, `detect`, `assess`,
  `audit`, `monitor`, `route`, `report`. The verb is part of the agent's
  identity.
- **Private helpers with underscore.** Format input, extract output, record
  decision. Standard Python convention — these are implementation details
  callers should not depend on.

---

## 4. The `tool_use` pattern in detail

This is the heart of every agent. Three concepts.

### Concept 1 — `tools`

An array of "tools" the model can call. Each tool has a name, description,
and an `input_schema` (JSON Schema).

```python
tool = {
    "name": "submit_classification",
    "description": "Submit the structured analysis of the escalation.",
    "input_schema": EscalationAnalysis.model_json_schema(),
}
```

A "tool" in Anthropic's API is a function the model can request to call.
The model never executes the tool itself. It only emits a request saying
"I want to call this tool with this input." Our code decides what to do
with that request.

For agents that produce structured output, we use a tool as a "submit"
function that the model is forced to call exactly once.

### Concept 2 — `tool_choice`

Tells the API *which* tool the model must use.

```python
tool_choice={"type": "tool", "name": "submit_classification"}
```

Three options:
- `{"type": "auto"}` — model decides whether to call a tool or respond with text. Default.
- `{"type": "any"}` — model must call *some* tool.
- `{"type": "tool", "name": "X"}` — model **must** call tool X. This is what we use to force structured output.

### Concept 3 — Parsing the response

When the model calls a tool, the response contains a `tool_use` block:

```python
for block in response.content:
    if block.type == "tool_use" and block.name == "submit_classification":
        analysis = EscalationAnalysis.model_validate(block.input)
        return analysis
```

`block.input` is already a Python dict. Pydantic validates it directly —
no JSON parsing, no string manipulation.

### Why this pattern beats prompt engineering

If you instruct the model "respond with JSON", you have to:
- Strip markdown fences from the response
- Try to parse JSON, deal with malformed output
- Hope the schema matches
- Retry on failure

With `tool_use`:
- The model gets the schema as a structured contract
- The API enforces the schema before returning
- The output is a Python dict ready for Pydantic
- Failure modes are clear (Pydantic validation error)

This is why every serious LLM application in 2026 uses `tool_use` (or the
equivalent OpenAI "structured outputs") for typed I/O.

---

## 5. Pydantic ↔ JSON Schema bridge

Pydantic does the translation between Python types and JSON Schema for free.

### Pydantic class → JSON Schema

```python
class EscalationAnalysis(BaseModel):
    escalation_id: str
    root_cause: RootCauseCategory
    is_preventable: bool
    confidence: ConfidenceLevel
```

`.model_json_schema()` produces:

```json
{
  "type": "object",
  "properties": {
    "escalation_id": {"type": "string"},
    "root_cause": {
      "type": "string",
      "enum": ["deal_misconfiguration", "merchant_not_honoring", "..."]
    },
    "is_preventable": {"type": "boolean"},
    "confidence": {
      "type": "string",
      "enum": ["low", "medium", "high", "very_high"]
    }
  },
  "required": ["escalation_id", "root_cause", "is_preventable", "confidence"]
}
```

That JSON Schema goes directly into `tool.input_schema`. The model receives
it as the contract for its output.

### Why this matters

- **Single source of truth.** The Python type is the schema. They cannot drift.
- **Enums as constraints.** A `Severity` enum becomes an `enum` constraint
  in the schema. The model cannot return `"criticol"` (typo) — it would
  violate the schema and validation would fail.
- **Required vs optional.** Pydantic fields without defaults are `required`
  in the schema. The model is told what is mandatory.

### The `_strip_titles` helper

Pydantic emits `title` fields in its schemas. Anthropic's tool API does not
need them and they make the schema noisier:

```python
def _strip_titles(schema: dict) -> dict:
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    return schema
```

A small helper that recursively strips `title` fields. Cosmetic but worth
having.

---

## 6. Request and response over the wire

What actually crosses the wire when an agent calls Claude.

### Request body

```json
POST https://api.anthropic.com/v1/messages
Authorization: Bearer sk-ant-...
Content-Type: application/json

{
  "model": "claude-sonnet-4-6",
  "max_tokens": 1024,
  "system": "You are the EscalationClassifier inside LOOP...",
  "tools": [
    {
      "name": "submit_classification",
      "description": "Submit the structured analysis of the escalation.",
      "input_schema": {
        "type": "object",
        "properties": {
          "escalation_id": {"type": "string"},
          "root_cause": {
            "type": "string",
            "enum": ["deal_misconfiguration", "merchant_not_honoring", "..."]
          }
        },
        "required": ["..."]
      }
    }
  ],
  "tool_choice": {"type": "tool", "name": "submit_classification"},
  "messages": [
    {
      "role": "user",
      "content": "Classify this escalation:\n\nescalation_id: ES-000001\nseverity_recorded: medium\nnotes: 'Customer arrived...'..."
    }
  ]
}
```

### Response body

```json
{
  "id": "msg_01ABC...",
  "type": "message",
  "role": "assistant",
  "model": "claude-sonnet-4-6",
  "content": [
    {
      "type": "tool_use",
      "id": "toolu_01XYZ...",
      "name": "submit_classification",
      "input": {
        "escalation_id": "ES-000001",
        "root_cause": "merchant_not_honoring",
        "confidence": "high",
        "severity_assessment": "medium",
        "is_preventable": true,
        "short_summary": "Customer was refused service at the spa.",
        "recommended_next_action": "merchant_outreach",
        "reasoning": "Merchant refused service citing different terms..."
      }
    }
  ],
  "stop_reason": "tool_use",
  "usage": {
    "input_tokens": 512,
    "output_tokens": 187
  }
}
```

### Three things to notice

1. **`content` is a list of blocks.** Different block types: `text`,
   `tool_use`, `tool_result`. With `tool_choice` set, we always get exactly
   one `tool_use` block.
2. **`block.input` is a parsed dict.** No JSON to decode at our end.
3. **`usage` gives token counts.** `input_tokens` (prompt) and
   `output_tokens` (response). Cost = `(in × in_price + out × out_price) / 1M`.

---

## 7. Pattern A — Single-turn agent (`EscalationClassifier`)

Simplest pattern. One call in, one structured output. The classifier, the
impact assessor, the deal auditor, the merchant health monitor, and the
executive reporter all use this pattern.

### Full lifecycle of one call

```python
def classify(self, escalation: Escalation) -> EscalationAnalysis:
    started = time.perf_counter()                       # 1. start clock

    tool = {                                            # 2. build the tool
        "name": "submit_classification",
        "description": "Submit the structured analysis of the escalation.",
        "input_schema": _strip_titles(EscalationAnalysis.model_json_schema()),
    }

    user_text = self._format_input(escalation)          # 3. render input

    response = self.client.messages.create(             # 4. call Claude
        model=self.model,
        max_tokens=self.max_tokens,
        system=SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": "submit_classification"},
        messages=[{"role": "user", "content": user_text}],
    )

    analysis = self._extract(response,                  # 5. parse output
                             expected_id=escalation.escalation_id)

    duration_ms = int((time.perf_counter() - started) * 1000)
    self._record(                                       # 6. record decision
        escalation, analysis, duration_ms,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
    return analysis
```

Six steps. Always the same.

### Why this is enough for most agents

Most operational tasks fit this shape:
- Classify this thing.
- Score this entity.
- Compose this report.
- Audit this batch.

Each is "input → reasoning → structured output." No conversation, no
tools-calling-tools. Single-turn covers it.

---

## 8. Pattern B — Hybrid SQL + LLM agent (`ClusterDetector`)

Used when part of the work is deterministic (counting, grouping, joining)
and part is LLM-suited (writing a description, judging severity).

### Why hybrid is the right default

Spending tokens on counting is waste. SQL is faster and free.

The principle:

> AI where it adds reasoning. SQL where rules already win.

This is also a *defensible design choice* in front of a senior reviewer.
LLM-everywhere looks naive.

### How `ClusterDetector` splits the work

```python
def detect(self, dataset: Dataset) -> list[RootCauseCluster]:
    # 1. DETERMINISTIC. SQL aggregates escalations by root_cause.
    candidates = self._find_candidates(dataset)
    # candidates = [{"root_cause": "merchant_not_honoring", "total": 9, ...}, ...]

    clusters = []
    for c in candidates:
        # 2. DETERMINISTIC. SQL pulls a sample to ground the LLM.
        sample = self._sample_escalations(dataset, c["root_cause"], limit=8)

        # 3. LLM. Claude writes the description, judges severity and confidence.
        cluster = self._enrich(
            root_cause=c["root_cause"],
            sample=sample,
        )
        clusters.append(cluster)
    return clusters
```

The deterministic step uses DuckDB:

```sql
SELECT
    root_cause,
    COUNT(*) AS total,
    SUM(CASE WHEN is_repeat_root_cause THEN 1 ELSE 0 END) AS repeat_count,
    LIST(escalation_id) AS escalation_ids,
    LIST(DISTINCT merchant_id) FILTER (WHERE merchant_id IS NOT NULL) AS affected_merchant_ids
FROM joined
GROUP BY root_cause
HAVING total >= 3
   AND CAST(repeat_count AS DOUBLE) / total >= 0.40
ORDER BY total DESC
```

The LLM step is the same `tool_use` pattern as A.

### What lives where

| Concern | SQL | LLM |
|---|---|---|
| Counting | ✅ | ❌ |
| Grouping | ✅ | ❌ |
| Filtering by threshold | ✅ | ❌ |
| Joining tables | ✅ | ❌ |
| Writing a 2-sentence description | ❌ | ✅ |
| Judging severity from context | ❌ | ✅ |
| Spotting sub-themes within a cluster | ❌ | ✅ |

When in doubt, ask: *"Could a hand-written rule do this in less than 10
lines?"* If yes, SQL or Python. If no, LLM.

---

## 9. Pattern C — Multi-turn L9 agent (`CrossStreamRouter`)

The hardest and most interesting pattern. The model takes multiple turns,
calls other agents as tools, and assembles a plan from their outputs.

### Why multi-turn

Single-turn cannot dispatch work conditionally. The router needs to
*decide* whether to invoke the deal auditor, the merchant monitor, both,
or neither — based on what the cluster looks like.

That decision is exactly what a multi-turn loop with multiple available
tools is for.

### The agentic loop

```python
def route(self, cluster, impact, dataset) -> ActionPlan:
    tools = [
        {"name": "invoke_deal_auditor",            "input_schema": {"...": "..."}},
        {"name": "invoke_merchant_health_monitor", "input_schema": {"...": "..."}},
        {"name": "submit_action_plan",              "input_schema": {"...": "..."}},
    ]

    messages = [{"role": "user", "content": initial_user_message(cluster, impact)}]
    collected_actions = []
    final_payload = None

    for turn in range(MAX_TURNS):
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )

        # Append the model's response to the conversation history
        messages.append({"role": "assistant", "content": response.content})

        # Stop if the model decided not to call any more tools
        if response.stop_reason == "end_turn":
            break

        # Process whatever tool calls the model just emitted
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            if block.name == "invoke_deal_auditor":
                # Execute another agent
                actions = self.deal_auditor.audit(block.input["deal_ids"], dataset)
                collected_actions.extend(actions)
                tool_results.append(_tool_result_block(
                    block.id,
                    {"actions_returned": [a.model_dump() for a in actions]},
                ))
            elif block.name == "invoke_merchant_health_monitor":
                actions = self.merchant_health_monitor.monitor(
                    block.input["merchant_ids"], dataset
                )
                collected_actions.extend(actions)
                tool_results.append(_tool_result_block(block.id, {"...": "..."}))
            elif block.name == "submit_action_plan":
                final_payload = block.input
                tool_results.append(_tool_result_block(block.id, {"accepted": True}))

        if final_payload is not None:
            break

        # Feed the tool results back as the next user turn
        messages.append({"role": "user", "content": tool_results})

    return self._build_plan(cluster, collected_actions, final_payload)
```

### What is happening conceptually

The `messages` list is the conversation history with Claude. Each turn:

1. We send the current history.
2. Claude responds with one or more `tool_use` blocks (or finishes).
3. We execute the requested tools.
4. We append both Claude's response *and* the tool results to the history.
5. Loop.

Each tool call is **another agent invocation**. The DealAuditor inside its
own `audit` method makes its own `messages.create` call with its own system
prompt. Two LLM calls inside one `route` call. That is "agents calling
agents."

### Why it is L9 and not L8

L7 / L8: workflows are preprogrammed.

```python
if cluster.has_deals:
    audit_deals(cluster.deals)
if cluster.has_merchants:
    monitor_merchants(cluster.merchants)
```

L9: the model decides at runtime.

```python
# We give Claude the tools and the cluster context.
# Claude decides, turn by turn, which tools to invoke and with what arguments.
```

Same input can produce different routing on different runs (even for the
same cluster, with different recent history). The flow is emergent.

### Termination conditions

Three ways the loop ends:
1. `stop_reason == "end_turn"` — the model decided it has nothing more to say.
2. The model calls `submit_action_plan` and we break out.
3. `MAX_TURNS` is hit — safety limit (we set it to 6).

`MAX_TURNS` is a defence against infinite tool-calling loops. If the model
gets stuck, we exit and accept whatever was collected.

### Safety: capping batch size

The router can pass up to 8 IDs per sub-agent invocation:

```python
deal_ids = tool_input.get("deal_ids", [])[:8]
```

This prevents the model from passing the entire affected set at once,
which would explode tokens in the sub-agent.

---

## 10. Common infrastructure

Things every agent shares.

### Decision trail (`AgentDecision`)

Every public method appends one record to `self.decisions`:

```python
class AgentDecision(BaseModel):
    agent_name: str
    decision_id: str
    timestamp: datetime
    input_summary: str
    output_summary: str
    confidence: ConfidenceLevel
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
```

The pipeline aggregates decisions across all agents and exposes them in:

- `ExecutiveMemo.decision_trail` — embedded in the Markdown memo
- `runs/<ts>/MEMO-*.json` — full structured payload
- The cost-summary table at the end of `loop pipeline`

This is the prototype-grade equivalent of distributed tracing.

### Token tracking

After every Anthropic call:

```python
response = self.client.messages.create(...)
usage = getattr(response, "usage", None)
in_tokens = getattr(usage, "input_tokens", 0) if usage else 0
out_tokens = getattr(usage, "output_tokens", 0) if usage else 0
```

Stored in `AgentDecision.input_tokens` and `output_tokens`. The pipeline
aggregates by agent and prints a cost table.

For the multi-turn router, we accumulate across all turns:

```python
accumulated_in = 0
accumulated_out = 0
for turn in range(MAX_TURNS):
    response = ...
    accumulated_in += response.usage.input_tokens
    accumulated_out += response.usage.output_tokens
```

### Eval framework

`loop/eval.py` runs the EscalationClassifier against a hand-labelled
golden set and reports accuracy. Without eval, accuracy claims are vapor.

---

## 11. Building a new agent step-by-step

Recipe for adding any new agent. 30-90 minutes depending on complexity.
The walkthrough below uses a hypothetical `AnomalyDetector` as the
worked example. (An earlier version of the prototype actually shipped
this agent; it was removed because against a static dataset it produced
no observable signal. The example survives here as a teaching aid.)

### Step 1 — Define the output type in `schemas.py`

```python
class TaxonomyDriftAlert(BaseModel):
    drift_detected: bool
    unknown_rate: float
    suggested_categories: list[str]
    confidence: ConfidenceLevel
    reasoning: str
```

Pick field names that downstream agents will consume. Use enums for
constrained vocabularies. Use `Field(description=...)` for fields where the
description guides the model.

### Step 2 — Create the agent file

```python
# src/loop/agents/anomaly_detector.py
import os
from anthropic import Anthropic
from loop.schemas import AgentDecision, ConfidenceLevel, TaxonomyDriftAlert

DEFAULT_MODEL = os.getenv("LOOP_MODEL", "claude-sonnet-4-6")

SYSTEM_PROMPT = """\
You are the AnomalyDetector inside LOOP. You receive the rate of
unclassified escalations across the recent dataset. Your job is to flag
whether this constitutes taxonomy drift and, if so, to propose new
candidate categories.

Rules:
- drift_detected: true if unknown_rate > 0.10 (10%).
- suggested_categories: 0-3 short snake_case names.
- confidence: low if sample is small, high if pattern is clear.
"""


class AnomalyDetectorAgent:
    name = "anomaly_detector"

    def __init__(self, client=None, model=DEFAULT_MODEL):
        self.client = client or Anthropic()
        self.model = model
        self.decisions: list[AgentDecision] = []

    def detect(self, dataset) -> TaxonomyDriftAlert:
        unknown_rate = dataset.query(
            "SELECT 1.0 * SUM(CASE WHEN root_cause='unknown' THEN 1 ELSE 0 END) / COUNT(*) AS rate FROM escalations"
        )[0]["rate"]

        tool = {
            "name": "submit_drift_alert",
            "input_schema": _strip_titles(TaxonomyDriftAlert.model_json_schema()),
        }

        response = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_drift_alert"},
            messages=[{
                "role": "user",
                "content": f"Unknown rate observed: {unknown_rate:.2%}. Detect drift?",
            }],
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_drift_alert":
                return TaxonomyDriftAlert.model_validate(block.input)
        raise RuntimeError("Model did not produce a tool call.")
```

### Step 3 — Wire into the CLI

```python
# src/loop/main.py
@app.command()
def anomaly(
    data_dir: Path = typer.Option(Path("data")),
) -> None:
    """Detect taxonomy drift in escalations."""
    from loop.agents.anomaly_detector import AnomalyDetectorAgent
    from loop.data.loader import Dataset

    with Dataset.open(data_dir) as ds:
        agent = AnomalyDetectorAgent()
        alert = agent.detect(ds)
    console.print(alert.model_dump_json(indent=2))
```

### Step 4 — Add to the eval framework (optional but recommended)

If the agent has a clear ground truth (yes/no, classification), add a
golden-set entry and extend `loop/eval.py` to score it.

### Step 5 — Wire into the pipeline (if it should run automatically)

If it should run during `loop pipeline`:
- Call it from `pipeline()` in `main.py`
- If it produces actions, add them to the `ActionPlan`
- If the L9 router should be able to invoke it, add a tool definition to the
  `CrossStreamRouter` and an `elif` branch in the dispatch loop

That is the recipe. Same shape regardless of complexity.

---

## 12. Pitfalls and how to avoid them

### Pitfall 1 — The model omits a `required` field

**Symptom.** Pydantic validation fails. The dict has 6 fields when the
schema required 7.

**Cause.** Anthropic does not 100% enforce `required` for arrays or
sometimes deeply nested fields. Especially when `tool_choice` is set, the
model produces *something* even if it had to skip a field.

**Fix.** Defensive defaults and a sharper system prompt:

```python
# Defensive
projected = float(payload.get("projected_30d_cost_usd") or 0.0)

# Sharper schema with constraints
"assumptions": {
    "type": "array",
    "items": {"type": "string"},
    "minItems": 5,
    "description": "MUST contain at least five entries."
}
```

We hit this on the `ImpactAssessor`. After hardening (minItems + stronger
prompt), it stopped happening.

### Pitfall 2 — Hallucinated enum values

**Symptom.** The model returns `"criticol"` instead of `"critical"`.

**Cause.** Typo from the model. Rare but happens.

**Fix.** Pydantic enum validation will fail loudly. Catch it, log it, retry
once with a cleaner prompt. In production, you would add metrics and alerts.

### Pitfall 3 — The multi-turn loop never terminates

**Symptom.** `MAX_TURNS` is hit without `submit_action_plan` ever being
called.

**Cause.** The model is stuck calling the same sub-agent over and over.

**Fix.**
- Hard `MAX_TURNS` cap (we use 6).
- System prompt explicitly tells the model when to call `submit_action_plan`.
- Cap arguments to sub-agents (we cap at 8 IDs) so each call advances the
  conversation rather than rehashing it.

### Pitfall 4 — Token explosion

**Symptom.** A run that should cost $0.10 costs $5.

**Cause.** You stuffed an entire CSV into the prompt. Or the multi-turn
loop accumulated huge tool_results that kept being resent in subsequent
turns.

**Fix.**
- Always pre-aggregate with SQL before sending to the LLM.
- For multi-turn, summarise tool_results before re-sending them.
- Cap input token budgets. Set `max_tokens` per call.

### Pitfall 5 — The model "thinks" in text before calling the tool

**Symptom.** `response.content` contains a `text` block followed by a
`tool_use` block.

**Cause.** Standard Claude behaviour for some prompts. Not an error.

**Fix.** Skip non-tool_use blocks in the extractor:

```python
for block in response.content:
    if block.type == "tool_use" and block.name == "...":
        return ...
```

We already do this everywhere.

### Pitfall 6 — `null` values for typed fields

**Symptom.** `TypeError: float() argument must be a string or a real number, not 'NoneType'`.

**Cause.** The model returned `null` for a numeric field instead of a number.

**Fix.** Use `or` with a default rather than `.get(key, default)`:

```python
estimated_impact_usd=float(item.get("estimated_impact_usd") or 0.0),
```

`item.get(key)` returns `None` if key exists with `null` value. `or` short-circuits to the default for any falsy value (including `None`).

### Pitfall 7 — Forgetting to track tokens

**Symptom.** Cost summary shows $0.00 even though the run took 90 seconds.

**Cause.** The agent is not capturing `response.usage` and propagating it
to the `AgentDecision`.

**Fix.** Every agent's `_record` method must accept `input_tokens` and
`output_tokens` and store them. Repetitive but explicit; fine for a
prototype.

---

## Closing thought

Every agent in this codebase is **less code than you would expect**. The
classifier is 217 lines. The router (the L9 jewel) is 256 lines.

The complexity does not live in the framework. It lives in:
- The Pydantic schemas (the contracts).
- The system prompts (the rules in natural language).
- The decision-trail / cost-tracking / history layers (the operational
  realism).

Master those three and you can write an agent for anything in an afternoon.

# Assumptions Register

> Status: **v0.2 — validated against the official EQT dataset on 2026-05-04.**

This document lists every assumption made in the prototype and marks each one
against the official EQT dataset (`data/`, 110K rows) provided by the hiring
manager on 2026-05-04. The schema deltas are absorbed by SQL views in
[`loop/data/loader.py`](../src/loop/data/loader.py); agents and Pydantic
schemas are untouched.

Legend for the **Status** column:

- ✅ **validated** — name and semantics match the official data
- 🟡 **partial** — the concept exists but column name, type, or scale needed translation
- ❌ **wrong / missing** — the assumed column does not exist; the view derives or stubs it
- ⭐ **bonus** — official dataset provides extra signal we did not anticipate

---

## 0. Validation pass — top-line verdict

The prototype's strategic bet was correct. Every screaming signal we built
into the synthetic dataset shows up in the official one, with the exact field
names we anticipated for the most important ones (`is_final_sale_misconfigured`,
`is_repeat_root_cause`, `was_preventable`, `quality_trajectory`,
`is_false_deflection`). The translation work was mechanical and lives in one
file (`loader.py`), not in the agents.

| Signal | Synthetic | Real | Case target | Verdict |
|---|---|---|---|---|
| Final Sale misconfiguration rate | 78.3% | **79.8%** | ~79% | ✅ matches case exactly |
| Critical merchants still active | 3 of 5 | **111 / 2000** | "anomaly" | ✅ scale much larger than synthetic |
| Repeat root cause rate | 75.6% | **76.6%** | ~65% | ✅ real is worse than case stated |
| FCR (resolved first contact) | 47% | **31.9%** | <50% | ✅ real is worse than case stated |
| Chatbot deflection rate | ~68% | **68.0%** | ~68% | ✅ exact match |
| Chatbot false deflection rate | (varies) | **16.7%** | "concentrated" | ✅ clear signal, ~2.5K sessions |
| Preventable escalations | (not measured) | **83.3%** | (no target) | ⭐ bonus — strengthens prevention narrative |
| Order refund rate | ~12% | **20.7%** | ~11% | 🟡 real is roughly 2× higher |

**Pipeline runs cleanly end-to-end on the real data.** `uv run loop pipeline --max-clusters 1`
generates a memo with $266K direct cost across 541 deals and 478 merchants, vs
the synthetic's $1,464 across 9 merchants. Unit economics scale.

**Tier 2 F (ChatbotIntelligenceAgent) implemented** the same evening
(2026-05-04). The L9 router now invokes three sub-agents at runtime
(DealAuditor, MerchantHealthMonitor, ChatbotIntelligenceAgent). Real data
shows 5 chatbot intents with 16.8%–18.3% false-deflection rates, all
surfaced as `alert_product_team` actions in the latest memo. Pipeline cost
moves from $0.122 → $0.143 per top-cluster run with the third sub-agent
firing.

**Bugs found and fixed (2026-05-05):**

1. ✅ **`Impact.blast_radius_orders = 0` — FIXED.** The root cause was the cutoff
   date filter, not the join path. The original code used
   `cutoff = datetime.utcnow() - 30 days`, but on a historical dataset
   (Oct 2025 → Mar 2026) the cutoff (2026-04-05) was after the latest
   `purchased_at` (2026-03-31), so zero rows passed. Fix: use
   `MAX(purchased_at)` from the dataset as the reference "now". After fix,
   `blast_radius_orders = 2,802` on the same cluster. Robust both for
   historical snapshots and live data.
2. ✅ **30-day projection underestimation — RESOLVED IMPLICITLY.** With the
   blast_radius_orders signal now correct, the LLM produces $61,888 vs the
   prior $13,840. The model adds a 40% uplift for the 78% repeat rate (cited
   explicitly in the assumptions). Projection is now defensible.

---

## 1. Schema assumptions

The case PDF describes each CSV in one sentence and names a handful of column
flags. The official `data/README.md` confirms the data dictionary in detail.
Each row below is annotated with the validation status.

### `merchants.csv`

| Column (prototype) | Real column | Status | Notes |
|---|---|---|---|
| `merchant_id` | `merchant_id` | ✅ | Format `M-XXXXXXXX`, 8 hex chars |
| `name` | `merchant_name` | 🟡 | Renamed in view |
| `country` | `country` | ✅ | ISO 2-letter as expected |
| `category` | `category` | ✅ | Real categories: Travel, Food & Drink, Fitness, Personal Services, Home & Garden, Retail, Education, Automotive |
| `status` | `status` | 🟡 | Real values are `{active, warning, probation, suspended, churned}` not `{active, paused, suspended, offboarded}`. Mapped: warning→active, probation→paused, churned→offboarded |
| `quality_trajectory` | `quality_trajectory` | ✅ | All 4 values exact match |
| `contact_rate` | `contact_rate_per_order` | 🟡 | Real is per-order (0–1 float). View multiplies by 100 to preserve "per 100 orders" semantic |
| `response_time_business_days` | `avg_response_days` | 🟡 | Renamed |
| `onboarding_date` | (derived) | ❌ | Not in real data. View derives as `2026-04-01 - INTERVAL months_on_platform MONTH` |
| `last_updated` | (constant) | ❌ | Not in real data. View uses `2026-04-01` reference |
| (extras) | `active_deals`, `avg_rating`, `review_count`, `refund_rate_per_order`, `redemption_rate`, `months_on_platform` | ⭐ | Available via `merchants_raw` view if needed |

### `deals.csv`

| Column (prototype) | Real column | Status | Notes |
|---|---|---|---|
| `deal_id` | `deal_id` | ✅ | Format `D-XXXXXXXX` |
| `merchant_id` | `merchant_id` | ✅ | |
| `title` | `deal_title` | 🟡 | Renamed |
| `category` | `category` | ✅ | |
| `is_final_sale` | (derived from `sale_policy`) | 🟡 | Real has 4-value enum `{final_sale, refundable, partial_refund, bucks_only}`. View derives as `sale_policy = 'final_sale'` |
| `is_final_sale_misconfigured` | `is_final_sale_misconfigured` | ✅ | Exact match. 79.8% of final-sale deals are misconfigured |
| `defect_score` | `defect_probability_score` | 🟡 | Renamed. Real range 0.014–0.6 |
| `has_ai_review_summary` | `has_ai_review_summary` | ✅ | Exact match |
| `customer_review_count` | `review_count` | 🟡 | Renamed |
| `status` | (derived from `units_sold_30d`) | ❌ | Not in real. View derives `active` if `units_sold_30d > 0` else `paused` |
| `created_at` | `created_date` | 🟡 | Date in real, cast to timestamp |
| `last_updated` | (constant) | ❌ | Not in real |
| (extras) | `country`, `price_usd`, `units_sold_30d` | ⭐ | `price_usd` enables more precise blast-radius math; `units_sold_30d` enables velocity-based prioritisation |

### `orders.csv`

| Column (prototype) | Real column | Status | Notes |
|---|---|---|---|
| `order_id` | `order_id` | ✅ | Format `O-XXXXXXXXXX` (10 hex) |
| `deal_id` | `deal_id` | ✅ | |
| `customer_id` | `customer_id` | ✅ | |
| `purchase_value_usd` | `order_amount_usd` | 🟡 | Renamed. **Real AOV is $119, vs our synthetic $35** — material for sizing |
| `purchased_at` | `order_date` | 🟡 | Date type, cast to timestamp |
| `status` | (derived) | ❌ | Not in real. View derives from `is_refunded` / `is_redeemed` bools |
| `refund_amount_usd` | `refund_amount_usd` | ✅ | Exact match |
| `refunded_at` | (NULL) | ❌ | Not in real. View stubs as NULL |
| `redeemed_at` | `redemption_date` | 🟡 | Renamed |
| (extras) | `merchant_id`, `category`, `country`, `is_refunded`, `refund_type`, `is_redeemed`, `sale_policy`, `is_final_sale_misconfigured` | ⭐ | `refund_type` enum (`{full_cash, partial_cash, groupon_bucks, denied, partial_bucks}`) is rich; `is_final_sale_misconfigured` denormalised to order level is convenient |

### `cs_contacts.csv`

| Column (prototype) | Real column | Status | Notes |
|---|---|---|---|
| `contact_id` | `contact_id` | ✅ | Format `CT-XXXXXXXX` |
| `order_id` | `order_id` | ✅ | |
| `customer_id` | `customer_id` | ✅ | |
| `channel` | `channel` | ✅ | All 3 values exact match |
| `category` | `contact_type` | 🟡 | Real has 3 values `{deal_quality, merchant_quality, redemption}` vs our 5. View maps `merchant_quality → merchant_issue` |
| `opened_at` | `contact_date` | 🟡 | Renamed |
| `closed_at` | (NULL) | ❌ | Not in real |
| `resolution_outcome` | `resolution_outcome` + `was_reopened` | 🟡 | Real has 5 values `{resolved_first_contact, transferred, escalated, unresolved, auto_resolved}`. View maps: `transferred→resolved_after_transfer`, `escalated→unresolved`, `auto_resolved→resolved_first_contact`. `was_reopened=true` overrides to `reopened` |
| `transfers` | `internal_transfers` | 🟡 | Renamed |
| `csat_score` | `csat_score` | ✅ | 1–5 scale match |
| `agent_id` | `agent_id` | ✅ | |
| (extras) | `merchant_id`, `deal_id`, `category`, `country`, `contact_reason` (free string), `handling_time_minutes`, `was_reopened` | ⭐ | `contact_reason` is high-signal free text; `handling_time_minutes` enables agent-time costing |

### `escalations.csv`

| Column (prototype) | Real column | Status | Notes |
|---|---|---|---|
| `escalation_id` | `escalation_id` | ✅ | Format `ESC-XXXXXXXX` (3-letter prefix vs our 2) |
| `contact_id` | `contact_id` | ✅ | |
| `order_id` | `order_id` | ✅ | |
| `customer_id` | `customer_id` | ✅ | |
| `severity` | (derived from `escalation_type`) | ❌ | Real has 2-value enum `{executive, ctsr}` instead. View maps: `executive→exec`, `ctsr→medium` |
| `root_cause` | `root_cause` (free string) | ❌ | Real is **free string with 15 distinct values**, not enum. View maps via CASE to our 8-cat enum. Original string preserved in `notes` |
| `is_repeat_root_cause` | `is_repeat_root_cause` | ✅ | Exact match. 76.6% in real |
| `is_preventable` | `was_preventable` | 🟡 | Renamed. 83.3% preventable |
| `cost_usd` | (derived) | ❌ | Not in real. View derives: `refund_amount + 300 (ctsr) | 1000 (executive)`. **Worth revisiting** for sizing precision |
| `opened_at` | `escalation_date` | 🟡 | Renamed |
| `resolved_at` | (derived) | ❌ | Not in real. View derives: `escalation_date + resolution_days` |
| `notes` | (uses real `root_cause` string) | 🟡 | Repurposed: stores the real free-string root cause for traceability |
| (extras) | `merchant_id`, `category`, `country`, `escalation_type`, `resolution_action`, `customer_retained` | ⭐ | `customer_retained` is golden for ROI sizing (preventable churn). `resolution_action` enum mirrors our `ActionType` |

#### Real `root_cause` distribution (15 values mapped to 8 enum)

| Real free string | n | preventable% | Mapped to enum |
|---|---|---|---|
| Merchant closed — no refund path | 471 | 100% | `merchant_unresponsive` |
| Booking system sync failure | 468 | 100% | `redemption_failure` |
| Voucher expired — policy ambiguity | 460 | 100% | `policy_ambiguity` |
| Final Sale misconfiguration | 453 | 100% | `deal_misconfiguration` |
| Duplicate charge — payment gateway | 447 | 100% | `billing_error` |
| Deal pulled mid-validity | 85 | 0% | `deal_misconfiguration` |
| Gift voucher not transferable | 79 | 0% | `policy_ambiguity` |
| Merchant overbooking | 77 | 0% | `merchant_not_honoring` |
| Agent applied wrong policy | 74 | 100% | `agent_error` |
| Refund processed to wrong method | 70 | 0% | `billing_error` |
| Account merge lost vouchers | 69 | 0% | `billing_error` |
| CS unreachable — chatbot loop | 69 | 100% | `redemption_failure` |
| Price discrepancy post-purchase | 62 | 0% | `billing_error` |
| International redemption blocked | 59 | 0% | `redemption_failure` |
| Merchant refused valid voucher | 57 | 100% | `merchant_not_honoring` |

The top 5 (cumulative ~76% of escalations) are all **100% preventable** — this is the cleanest argument the data makes for the prevention engine.

### `chatbot_sessions.csv`

| Column (prototype) | Real column | Status | Notes |
|---|---|---|---|
| `session_id` | `session_id` | ✅ | Format `BOT-XXXXXXXX` |
| `customer_id` | `customer_id` | ✅ | |
| `intent` | `intent_detected` | 🟡 | Renamed. Real has 9 intents (vs our 6) |
| `deflected` | `was_deflected` | 🟡 | Renamed |
| `is_false_deflection` | `is_false_deflection` | ✅ | Exact match. 16.7% rate in real |
| `frustration_score` | `frustration_signals` | 🟡 | Real is int 0–3. View normalises to 0–1 by dividing by 3 |
| `duration_seconds` | (derived from `conversation_turns`) | ❌ | Not in real. View approximates as `conversation_turns × 30` |
| `started_at` | `session_date` | 🟡 | Renamed |
| (extras) | `escalated_to_human`, `escalated_to_executive`, `resolution_confidence` | ⭐ | `escalated_to_executive` is gold — traces chatbot → exec escalation pathway |

---

## 2. Behavioural assumptions baked into the synthetic generator

| Signal | Synthetic | Real | Case target | Status |
|---|---|---|---|---|
| Final Sale misconfiguration rate | 78.3% | 79.8% | ~79% | ✅ validated |
| Critical merchants still active | 3 of 5 | 111 / 2000 | "anomaly" | ✅ validated, scale much larger |
| Repeat root cause rate | 75.6% | 76.6% | ~65% | ✅ validated, worse than case stated |
| CDPU (contacts per order) | 12% | 70% | ~12% | 🟡 different framing in real (35K/50K = 70%) |
| Refund rate (overall) | ~12% | 20.7% | ~11% | 🟡 real ~2× higher |
| FCR (resolved first contact) | 47% | 31.9% | <50% | ✅ validated, worse than case stated |
| Reopen rate | ~22% | (not directly tracked) | ~22% | 🟡 needs `was_reopened` aggregation |
| Chatbot deflection rate | ~68% | 68.0% | ~68% | ✅ exact match |
| False deflection rate | (varies) | 16.7% | "concentrated" | ✅ validated |

### Modelling choices

- **Average order value (AOV).** Synthetic $35, real **$119 average / $108 median**. Sizing math should re-anchor on $119.
- **Average escalation cost.** Synthetic / sizing $150. View now derives $300 ctsr / $1,000 executive based on resolution intensity. Case sizing should consider raising the per-escalation cost.
- **Refund $ over 6 months in real data.** $925,516 across 50K orders. Annualised: **$1.85M just in direct refunds**. This is a hard floor for the addressable savings argument.
- **Defect score ↔ trajectory correlation.** Holds in real data: `defect_probability_score` clusters higher in declining/critical merchants.

---

## 3. Business case sizing assumptions

| Assumption | Old value | Real-data check | Action |
|---|---|---|---|
| Cost per CS contact (loaded) | $8 | n/a (not in dataset) | Keep; document as benchmark |
| Cost per executive escalation | $150 | View now uses $1,000 for executive, $300 for ctsr | Consider raising to $400 weighted average |
| AOV | $35 | $119 actual | **Update sizing** if it relies on per-order economics |
| Annualised direct refund cost | (not anchored) | $1.85M | Use as floor for addressable savings |
| Reduction in misconfigured deals after Stream 1 | 70% | (forward-looking) | Keep |
| Reduction in merchant-issue contacts after Stream 2 | 25% | (forward-looking) | Keep |
| Reduction in repeat root cause rate after Stream 6 | 50% (65% → 32%) | Real is 76.6%, so 50% reduction lands at 38% | Keep mechanism, anchor on 76.6% |
| FCR uplift | 47% → 60% | Baseline is 31.9%, not 47% | Restate as 31.9% → 50% (still <50% after lift) |
| Programme cost | $850K / year | (forward-looking) | Keep |

The $11–13M total addressable opportunity in `proposal.md` is **directionally
defensible** but the bridge needs refresh: anchor on $1.85M refunds + agent
handling cost on 70K contacts/year + LTV-protected churn from preventable
escalations. A conservative range of **$8–12M** is more easily defended in
front of a senior operator who lived through Klarna.

---

## 4. Architectural assumptions

Unchanged after validation. All four held up:

- **Anthropic Claude as the model layer.** Sonnet 4.6 + Haiku 4.5 split works.
  `loop pipeline --max-clusters 1` measured at $0.122 per run on real data.
- **Sub-agents as the L9 primitive.** CrossStreamRouter ran cleanly with the
  real cluster, invoking DealAuditor and MerchantHealthMonitor as designed.
- **Mocked side effects.** No change.
- **DuckDB as the data plane.** Loads 110K rows in milliseconds. Views
  abstract the schema delta cleanly.

---

## 5. Migration completed (2026-05-04)

| Step | Status |
|---|---|
| 1. Drop official CSVs into `data/` | ✅ done (symlinked from `../dataset/`) |
| 2. Read official `data/README.md` | ✅ done |
| 3. Run `uv run loop stats` against real data | ✅ done, all 4 screaming signals surface |
| 4. Diff schemas + adjust | ✅ done in [`loader.py`](../src/loop/data/loader.py) only; `schemas.py` and agents untouched |
| 5. Walk this register, mark each entry | ✅ done (this revision) |
| 6. Re-run `uv run loop pipeline --max-clusters 1` | ✅ done, memo at `runs/20260504-182144/MEMO-1388b610.md` |

The synthetic dataset generator and its fallback fixtures were removed
during the late-cleanup pass: the official EQT dataset is the only
supported input now. The agent layer still validates against the schema
contract regardless of source.

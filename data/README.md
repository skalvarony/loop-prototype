# Dataset folder

The pipeline expects six CSV files in this folder. The CSVs themselves are
**gitignored** — clone the repo, then drop the dataset here.

## Expected files

| File | Rows | Description |
|---|---|---|
| `merchants.csv` | ~2,000 | Merchant profiles + quality signals (status, trajectory, response time) |
| `deals.csv` | ~5,000 | Deal catalog (price, sale policy, Final Sale misconfiguration flag, defect score) |
| `orders.csv` | ~50,000 | 6 months of order transactions (purchase / redemption / refund) |
| `cs_contacts.csv` | ~35,000 | Customer support contacts (channel, category, resolution, transfers, CSAT) |
| `escalations.csv` | ~3,000 | Escalations (severity tier, root_cause, repeat flag, resolution days) |
| `chatbot_sessions.csv` | ~15,000 | Chatbot conversations (intent, deflection flag, false-deflection flag) |

## Schema

The full data dictionary (column names, types, enum values, notes) lives
with the case study materials. The loader at
[`../src/loop/data/loader.py`](../src/loop/data/loader.py) declares two
layers of DuckDB views:

1. **`*_raw`** — the CSVs as-is, no renaming. Useful for ad-hoc queries.
2. **Contract views** — `merchants`, `deals`, `orders`, `cs_contacts`,
   `escalations`, `chatbot_sessions`. Built on top of the raw views with
   column renames, enum coercion, and derived fields. The agents and the
   Pydantic schemas only consume these.

If the source CSVs change shape, the contract views are the only thing
that needs updating — agent code stays untouched.

## Quick check after dropping the files

```bash
uv run loop stats
```

Should print the dataset volume and the four screaming signals.

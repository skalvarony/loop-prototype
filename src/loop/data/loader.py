"""Data layer for LOOP.

Wraps a DuckDB connection and registers the six CSVs as views. Exposes both
raw SQL access (for agents that need flexibility) and typed accessors that
return Pydantic-validated records (for callers that want type safety).

Two layers of views are registered:

1. ``*_raw`` views — the CSVs as-is, no renaming. Useful when you need a
   field that the prototype contract does not expose (e.g. ``avg_rating``,
   ``escalation_type``, ``customer_retained``).

2. The standard view names (``merchants``, ``deals``, ``orders``,
   ``cs_contacts``, ``escalations``, ``chatbot_sessions``) — these are the
   contract the agents and the rest of the code consume. Built on top of the
   raw views with column renames, enum coercion, and derived fields so the
   official EQT dataset looks identical to what the prototype was designed
   for. See ``docs/assumptions.md`` for the full mapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import duckdb
from pydantic import BaseModel

from loop.schemas import (
    CSContact,
    ChatbotSession,
    Deal,
    Escalation,
    Merchant,
    Order,
)

T = TypeVar("T", bound=BaseModel)

CSV_FILES: dict[str, str] = {
    "merchants": "merchants.csv",
    "deals": "deals.csv",
    "orders": "orders.csv",
    "cs_contacts": "cs_contacts.csv",
    "escalations": "escalations.csv",
    "chatbot_sessions": "chatbot_sessions.csv",
}

REFERENCE_DATE = "TIMESTAMP '2026-04-01 00:00:00'"


# ============================================================
# View definitions: real columns -> prototype contract
# ============================================================
#
# These SELECTs translate the official EQT dataset into the column names,
# enums, and types the prototype was designed for. The agents and the rest
# of the code stay untouched.

VIEW_DEFS: dict[str, str] = {
    "merchants": f"""
        SELECT
            merchant_id,
            merchant_name AS name,
            country,
            category,
            CASE
                WHEN status = 'warning'   THEN 'active'
                WHEN status = 'probation' THEN 'paused'
                WHEN status = 'churned'   THEN 'offboarded'
                ELSE status
            END AS status,
            quality_trajectory,
            contact_rate_per_order * 100.0 AS contact_rate,
            avg_response_days AS response_time_business_days,
            CAST({REFERENCE_DATE} - INTERVAL (months_on_platform) MONTH AS TIMESTAMP) AS onboarding_date,
            CAST({REFERENCE_DATE} AS TIMESTAMP) AS last_updated
        FROM merchants_raw
    """,

    "deals": f"""
        SELECT
            deal_id,
            merchant_id,
            deal_title AS title,
            category,
            (sale_policy = 'final_sale') AS is_final_sale,
            is_final_sale_misconfigured,
            defect_probability_score AS defect_score,
            has_ai_review_summary,
            review_count AS customer_review_count,
            CASE WHEN units_sold_30d > 0 THEN 'active' ELSE 'paused' END AS status,
            CAST(created_date AS TIMESTAMP) AS created_at,
            CAST({REFERENCE_DATE} AS TIMESTAMP) AS last_updated
        FROM deals_raw
    """,

    "orders": """
        SELECT
            order_id,
            deal_id,
            customer_id,
            order_amount_usd AS purchase_value_usd,
            CAST(order_date AS TIMESTAMP) AS purchased_at,
            CASE
                WHEN is_refunded THEN 'refunded'
                WHEN is_redeemed THEN 'redeemed'
                ELSE 'purchased'
            END AS status,
            COALESCE(refund_amount_usd, 0.0) AS refund_amount_usd,
            CAST(NULL AS TIMESTAMP) AS refunded_at,
            CAST(redemption_date AS TIMESTAMP) AS redeemed_at
        FROM orders_raw
    """,

    "cs_contacts": """
        SELECT
            contact_id,
            order_id,
            customer_id,
            channel,
            CASE
                WHEN contact_type = 'merchant_quality' THEN 'merchant_issue'
                ELSE contact_type
            END AS category,
            CAST(contact_date AS TIMESTAMP) AS opened_at,
            CAST(NULL AS TIMESTAMP) AS closed_at,
            CASE
                WHEN was_reopened                            THEN 'reopened'
                WHEN resolution_outcome = 'transferred'      THEN 'resolved_after_transfer'
                WHEN resolution_outcome = 'escalated'        THEN 'unresolved'
                WHEN resolution_outcome = 'auto_resolved'    THEN 'resolved_first_contact'
                ELSE resolution_outcome
            END AS resolution_outcome,
            internal_transfers AS transfers,
            csat_score,
            agent_id
        FROM cs_contacts_raw
    """,

    "escalations": """
        SELECT
            e.escalation_id,
            e.contact_id,
            e.order_id,
            e.customer_id,
            CASE WHEN e.escalation_type = 'executive' THEN 'exec' ELSE 'medium' END AS severity,
            CASE
                WHEN e.root_cause = 'Final Sale misconfiguration'         THEN 'deal_misconfiguration'
                WHEN e.root_cause = 'Deal pulled mid-validity'            THEN 'deal_misconfiguration'
                WHEN e.root_cause = 'Merchant refused valid voucher'      THEN 'merchant_not_honoring'
                WHEN e.root_cause = 'Merchant overbooking'                THEN 'merchant_not_honoring'
                WHEN e.root_cause = 'Merchant closed — no refund path'    THEN 'merchant_unresponsive'
                WHEN e.root_cause = 'Booking system sync failure'         THEN 'redemption_failure'
                WHEN e.root_cause = 'International redemption blocked'    THEN 'redemption_failure'
                WHEN e.root_cause = 'CS unreachable — chatbot loop'       THEN 'redemption_failure'
                WHEN e.root_cause = 'Voucher expired — policy ambiguity'  THEN 'policy_ambiguity'
                WHEN e.root_cause = 'Gift voucher not transferable'       THEN 'policy_ambiguity'
                WHEN e.root_cause = 'Duplicate charge — payment gateway'  THEN 'billing_error'
                WHEN e.root_cause = 'Refund processed to wrong method'    THEN 'billing_error'
                WHEN e.root_cause = 'Account merge lost vouchers'         THEN 'billing_error'
                WHEN e.root_cause = 'Price discrepancy post-purchase'     THEN 'billing_error'
                WHEN e.root_cause = 'Agent applied wrong policy'          THEN 'agent_error'
                ELSE 'unknown'
            END AS root_cause,
            e.is_repeat_root_cause,
            e.was_preventable AS is_preventable,
            COALESCE(o.refund_amount_usd, 0.0)
                + CASE WHEN e.escalation_type = 'executive' THEN 1000.0 ELSE 300.0 END
                AS cost_usd,
            CAST(e.escalation_date AS TIMESTAMP) AS opened_at,
            CAST(e.escalation_date AS TIMESTAMP) + INTERVAL (CAST(e.resolution_days AS INTEGER)) DAY AS resolved_at,
            e.root_cause AS notes
        FROM escalations_raw e
        LEFT JOIN orders_raw o ON o.order_id = e.order_id
    """,

    "chatbot_sessions": """
        SELECT
            session_id,
            customer_id,
            intent_detected AS intent,
            was_deflected AS deflected,
            is_false_deflection,
            LEAST(CAST(frustration_signals AS DOUBLE) / 3.0, 1.0) AS frustration_score,
            conversation_turns * 30 AS duration_seconds,
            CAST(session_date AS TIMESTAMP) AS started_at
        FROM chatbot_sessions_raw
    """,
}


class Dataset:
    """DuckDB-backed view of the six CSVs.

    Use ``Dataset.open(data_dir)`` to load. The connection stays open until
    ``close()`` or context manager exit.
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
        self.con = con
        self.data_dir = data_dir

    @classmethod
    def open(cls, data_dir: Path) -> Dataset:
        data_dir = Path(data_dir)
        missing = [f for f in CSV_FILES.values() if not (data_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing CSVs in {data_dir}: {', '.join(missing)}. "
                f"Drop the official EQT CSVs into {data_dir} (or symlink to dataset/)."
            )
        con = duckdb.connect()
        for view_name, filename in CSV_FILES.items():
            path = (data_dir / filename).resolve()
            con.execute(
                f"CREATE VIEW {view_name}_raw AS "
                f"SELECT * FROM read_csv_auto('{path}', header=true)"
            )
        for view_name, definition in VIEW_DEFS.items():
            con.execute(f"CREATE VIEW {view_name} AS {definition}")
        return cls(con, data_dir)

    def __enter__(self) -> Dataset:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------
    # Raw access
    # ------------------------------------------------------------

    def query(self, sql: str, params: list | None = None) -> list[dict]:
        """Run a SQL query and return rows as dicts. Column names preserved."""
        cur = self.con.execute(sql, params or [])
        if cur.description is None:
            return []
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def query_typed(self, sql: str, model: type[T], params: list | None = None) -> list[T]:
        """Run a SQL query and validate rows into Pydantic models."""
        return [model.model_validate(row) for row in self.query(sql, params)]

    # ------------------------------------------------------------
    # Typed convenience accessors (most common patterns)
    # ------------------------------------------------------------

    def all_merchants(self) -> list[Merchant]:
        return self.query_typed("SELECT * FROM merchants", Merchant)

    def all_deals(self) -> list[Deal]:
        return self.query_typed("SELECT * FROM deals", Deal)

    def all_orders(self) -> list[Order]:
        return self.query_typed("SELECT * FROM orders", Order)

    def all_contacts(self) -> list[CSContact]:
        return self.query_typed("SELECT * FROM cs_contacts", CSContact)

    def all_escalations(self) -> list[Escalation]:
        return self.query_typed("SELECT * FROM escalations", Escalation)

    def all_chatbot_sessions(self) -> list[ChatbotSession]:
        return self.query_typed("SELECT * FROM chatbot_sessions", ChatbotSession)

    # ------------------------------------------------------------
    # Targeted queries for known signals (used by agents and CLI)
    # ------------------------------------------------------------

    def critical_merchants_still_active(self) -> list[Merchant]:
        """Anomaly: merchants flagged as critical but still accepting orders."""
        return self.query_typed(
            "SELECT * FROM merchants WHERE quality_trajectory = 'critical' AND status = 'active'",
            Merchant,
        )

    def misconfigured_final_sale_deals(self) -> list[Deal]:
        """The Final Sale misconfiguration cohort referenced in the case."""
        return self.query_typed(
            "SELECT * FROM deals WHERE is_final_sale = true AND is_final_sale_misconfigured = true",
            Deal,
        )

    def repeat_root_cause_escalations(self) -> list[Escalation]:
        """Escalations whose root cause has been seen before."""
        return self.query_typed(
            "SELECT * FROM escalations WHERE is_repeat_root_cause = true",
            Escalation,
        )

    def escalations_for_merchant(self, merchant_id: str) -> list[dict]:
        """Pull escalations linked to a merchant via order → deal → merchant."""
        return self.query(
            """
            SELECT e.*
            FROM escalations e
            JOIN orders o ON o.order_id = e.order_id
            JOIN deals d ON d.deal_id = o.deal_id
            WHERE d.merchant_id = ?
            """,
            params=[merchant_id],
        )

    def root_cause_distribution(self) -> list[dict]:
        """Aggregate escalations by root cause for cluster detection."""
        return self.query(
            """
            SELECT root_cause,
                   COUNT(*) AS total,
                   SUM(CASE WHEN is_repeat_root_cause THEN 1 ELSE 0 END) AS repeats,
                   SUM(cost_usd) AS total_cost_usd
            FROM escalations
            GROUP BY root_cause
            ORDER BY total DESC
            """
        )

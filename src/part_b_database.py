"""Part B: Build SQLite database, reconcile row/FK/billing integrity, and build ML feature table."""
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd


def build_database(base_dir: Path | str = ".") -> dict:
    base = Path(base_dir)
    data_dir = base / "data"
    out_dir = base / "outputs"
    db_path = data_dir / "care.db"

    schema_sql = (base / "sql" / "schema.sql").read_text(encoding="utf-8")
    plans = pd.read_csv(data_dir / "plans.csv")
    agents = pd.read_csv(data_dir / "agents.csv")
    subs = pd.read_csv(out_dir / "clean_subscribers.csv")
    usage = pd.read_csv(data_dir / "monthly_usage.csv")
    with (out_dir / "tickets_ingested.json").open("r", encoding="utf-8") as f:
        tickets = pd.DataFrame(json.load(f))

    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)
        plans.to_sql("plans", conn, if_exists="append", index=False)
        agents.to_sql("agents", conn, if_exists="append", index=False)
        subs.to_sql("subscribers", conn, if_exists="append", index=False)
        usage.to_sql("monthly_usage", conn, if_exists="append", index=False)
        tickets.to_sql("tickets", conn, if_exists="append", index=False)

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        counts = {
            tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
            for tbl in ("plans", "agents", "subscribers", "monthly_usage", "tickets")
        }
        billing_mismatch = conn.execute(
            "SELECT COUNT(*) FROM subscribers WHERE total_billed_inr != tenure_months * monthly_charges_inr;"
        ).fetchone()[0]
        retired_plan_subs = conn.execute(
            "SELECT COUNT(*) FROM subscribers WHERE plan_id = 'P08';"
        ).fetchone()[0]

    reconcile = {
        "table_counts": counts,
        "foreign_key_violations": len(fk_violations),
        "billing_mismatches_in_db": int(billing_mismatch),
        "retired_plan_P08_subscribers": int(retired_plan_subs),
    }
    with (out_dir / "db_reconciliation.json").open("w", encoding="utf-8") as f:
        json.dump(reconcile, f, indent=2)

    # Execute named queries in queries.sql matching run_queries.py contract
    q_text = (base / "queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", q_text, flags=re.M)
    q_count = 0
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        for name, sql in zip(parts[1::2], parts[2::2]):
            qdf = pd.read_sql_query(sql.strip().rstrip(";"), conn)
            qdf.to_csv(out_dir / f"sql_{name}.csv", index=False)
            q_count += 1
    reconcile["queries_executed"] = q_count
    return reconcile


def build_feature_table(base_dir: Path | str = ".") -> dict:
    """Create leakage-free subscriber feature table outputs/features.csv."""
    base = Path(base_dir)
    out_dir = base / "outputs"
    db_path = base / "data" / "care.db"

    with sqlite3.connect(db_path) as conn:
        subs = pd.read_sql_query(
            """
            SELECT
                s.subscriber_id,
                s.city,
                s.plan_id,
                p.line,
                p.monthly_price_inr,
                p.data_cap_gb,
                s.contract,
                s.tenure_months,
                s.monthly_charges_inr,
                s.total_billed_inr,
                s.support_calls_30d,
                CASE WHEN s.autopay = 'Yes' THEN 1 ELSE 0 END AS autopay_flag,
                s.churned
            FROM subscribers s
            JOIN plans p ON s.plan_id = p.plan_id
            ORDER BY s.subscriber_id
            """,
            conn,
        )
        usage_agg = pd.read_sql_query(
            """
            SELECT
                subscriber_id,
                AVG(data_gb) AS avg_data_gb,
                MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS last_month_gb,
                AVG(CASE WHEN month < '2026-10' THEN data_gb END) AS prev_5m_avg_gb
            FROM monthly_usage
            GROUP BY subscriber_id
            """,
            conn,
        )
        ticket_agg = pd.read_sql_query(
            """
            SELECT
                subscriber_id,
                COUNT(*) AS ticket_count_90d,
                SUM(CASE WHEN priority = 'High' THEN 1 ELSE 0 END) AS high_priority_tickets,
                SUM(CASE WHEN category = 'billing' THEN 1 ELSE 0 END) AS billing_tickets,
                SUM(CASE WHEN category = 'router' THEN 1 ELSE 0 END) AS router_tickets,
                SUM(CASE WHEN category = 'cancellation' THEN 1 ELSE 0 END) AS cancellation_tickets,
                AVG(COALESCE(resolution_hours, 24.0)) AS avg_ticket_res_hours
            FROM tickets
            GROUP BY subscriber_id
            """,
            conn,
        )

    feat = subs.merge(usage_agg, on="subscriber_id", how="left").merge(ticket_agg, on="subscriber_id", how="left")
    for col in ("ticket_count_90d", "high_priority_tickets", "billing_tickets", "router_tickets", "cancellation_tickets"):
        feat[col] = feat[col].fillna(0).astype(int)
    feat["avg_ticket_res_hours"] = feat["avg_ticket_res_hours"].fillna(0.0)
    feat["usage_drop_ratio"] = (feat["last_month_gb"] / feat["prev_5m_avg_gb"].replace(0, pd.NA)).fillna(1.0)
    feat["cap_utilization"] = feat["avg_data_gb"] / feat["data_cap_gb"].replace(0, pd.NA)
    feat["charge_premium_inr"] = feat["monthly_charges_inr"] - feat["monthly_price_inr"]

    feat_path = out_dir / "features.csv"
    feat.to_csv(feat_path, index=False)
    return {"rows": int(len(feat)), "columns": list(feat.columns), "path": str(feat_path)}


def run_part_b(base_dir: Path | str = ".") -> dict:
    rec = build_database(base_dir)
    feat = build_feature_table(base_dir)
    return {"reconciliation": rec, "features": feat}


if __name__ == "__main__":
    print(json.dumps(run_part_b("."), indent=2))

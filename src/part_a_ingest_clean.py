"""Part A: Paginated/rate-limited ticket ingest and subscriber data cleaning."""
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from mock_api import MockTicketAPI

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

REFERENCE_DATE = date(2026, 10, 31)
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "not available"}


def _is_missing(val) -> bool:
    if pd.isna(val):
        return True
    return str(val).strip().lower() in MISSING_TOKENS


def _parse_num(val) -> float | None:
    if _is_missing(val):
        return None
    try:
        return float(str(val).strip())
    except ValueError:
        return None


def normalize_name(val: str) -> str:
    return " ".join(str(val).strip().split()).title()


def normalize_phone(val: str) -> str:
    digits = re.sub(r"\D", "", str(val))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def normalize_contract(val: str) -> str:
    s = re.sub(r"[\s\-_]+", " ", str(val).strip().lower())
    if "month" in s or "mnth" in s:
        return "month-to-month"
    if "one" in s:
        return "one-year"
    if "two" in s:
        return "two-year"
    return s.replace(" ", "-")


def ingest_tickets(data_dir: Path, out_dir: Path) -> dict:
    """Ingest all tickets via paginated MockTicketAPI (handling 401/429/Timeout/page>=8 overlap)."""
    api = MockTicketAPI(path=str(data_dir / "ticket_store.json"))
    headers = {"Authorization": f"Bearer {api.TOKEN}"}
    per_page = 100
    page = 1
    seen: dict[str, dict] = {}
    raw_received = 0
    retries_429 = 0
    retries_timeout = 0

    while True:
        while True:
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                retries_timeout += 1
                continue
            if resp.status_code == 429:
                retries_429 += 1
                time.sleep(min(float(resp.headers.get("Retry-After", 1)), 0.05))
                continue
            if not resp.ok:
                raise RuntimeError(f"API error {resp.status_code}: {resp.json()}")
            break

        items = resp.json()
        if not items:
            break
        raw_received += len(items)
        for item in items:
            seen[item["ticket_id"]] = item
        if len(items) < per_page:
            break
        page += 1

    tickets = sorted(seen.values(), key=lambda t: t["ticket_id"])
    out_path = out_dir / "tickets_ingested.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2)
    return {
        "tickets_ingested": len(tickets),
        "raw_rows_received": raw_received,
        "overlap_duplicates_removed": raw_received - len(tickets),
        "api_calls": api.calls,
        "retries_429": retries_429,
        "retries_timeout": retries_timeout,
        "output_path": str(out_path),
    }


def clean_subscribers(data_dir: Path, out_dir: Path) -> dict:
    """Clean raw_subscribers.csv into outputs/clean_subscribers.csv with full audit counts."""
    raw = pd.read_csv(data_dir / "raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv(data_dir / "plans.csv")
    plan_price = dict(zip(plans["plan_id"], plans["monthly_price_inr"]))
    valid_plans = set(plans["plan_id"])

    report: dict[str, int] = {
        "raw_rows": int(len(raw)),
    }

    # Normalize text fields before deduplication
    raw["name"] = raw["name"].apply(normalize_name)
    raw["phone"] = raw["phone"].apply(normalize_phone)
    raw["city"] = raw["city"].apply(lambda x: " ".join(str(x).strip().split()).title())
    raw["contract"] = raw["contract"].apply(normalize_contract)
    raw["autopay"] = raw["autopay"].apply(lambda x: str(x).strip().title())

    # Exact duplicates
    exact_dups = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    report["exact_duplicates_removed"] = exact_dups

    # Stale duplicates (keep latest last_updated per subscriber_id)
    df["_last_upd_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(["subscriber_id", "_last_upd_dt"], ascending=[True, False])
    stale_dups = int(df.duplicated(subset=["subscriber_id"], keep="first").sum())
    df = df.drop_duplicates(subset=["subscriber_id"], keep="first").drop(columns=["_last_upd_dt"]).copy()
    report["stale_duplicates_removed"] = stale_dups
    report["unique_subscribers"] = int(len(df))

    # Numeric conversions & anomaly tracking
    df["churned"] = df["churned"].astype(int)
    df["retention_offer_declined"] = df["retention_offer_declined"].astype(int)

    parsed_charges = df["monthly_charges_inr"].apply(_parse_num)
    parsed_tenure = df["tenure_months"].apply(_parse_num)
    parsed_calls = df["support_calls_30d"].apply(_parse_num)
    parsed_billed = df["total_billed_inr"].apply(_parse_num)

    missing_charges = int(parsed_charges.isna().sum())
    neg_charges = int(((parsed_charges.dropna() < 1) | (parsed_charges.dropna() > 3000)).sum())
    missing_tenure = int(parsed_tenure.isna().sum())
    bad_tenure = int(((parsed_tenure.dropna() < 1) | (parsed_tenure.dropna() > 72)).sum())
    missing_calls = int(parsed_calls.isna().sum())

    report["missing_charges"] = missing_charges
    report["nonpositive_charges"] = neg_charges
    report["missing_tenure"] = missing_tenure
    report["impossible_tenure"] = bad_tenure
    report["missing_support_calls"] = missing_calls

    # Fix plan_id orphans / missing keys
    orphan_plans = int((~df["plan_id"].isin(valid_plans) & (df["plan_id"].str.strip() != "")).sum())
    missing_plans = int((df["plan_id"].str.strip() == "").sum())
    report["orphan_plan_ids"] = orphan_plans
    report["missing_plan_ids"] = missing_plans

    # First fix charges where plan_id is known
    charges_clean = parsed_charges.copy()
    bad_charge_mask = charges_clean.isna() | (charges_clean < 1) | (charges_clean > 3000)
    median_charge = float(charges_clean[~bad_charge_mask].median())
    for idx in df.index[bad_charge_mask]:
        pid = df.at[idx, "plan_id"]
        charges_clean.at[idx] = float(plan_price.get(pid, median_charge))
    df["monthly_charges_inr"] = charges_clean.round(0).astype(int)

    # Now infer missing/orphan plan_ids from closest plan monthly_price_inr
    df["plan_was_fixed"] = (~df["plan_id"].isin(valid_plans)).astype(int)
    active_plans = plans[plans["plan_id"] != "P08"]
    for idx in df.index[df["plan_was_fixed"] == 1]:
        chg = df.at[idx, "monthly_charges_inr"]
        # Match plan with base price <= chg and closest
        diffs = (active_plans["monthly_price_inr"] - chg).abs()
        best_idx = diffs.idxmin()
        df.at[idx, "plan_id"] = active_plans.at[best_idx, "plan_id"]

    # Fix tenure_months: use total_billed / monthly_charges if plausible, else contract median
    tenure_clean = parsed_tenure.copy()
    bad_tenure_mask = tenure_clean.isna() | (tenure_clean < 1) | (tenure_clean > 72)
    valid_tenures = df.loc[~bad_tenure_mask].assign(t=tenure_clean[~bad_tenure_mask])
    contract_med_tenure = valid_tenures.groupby("contract")["t"].median().to_dict()
    global_med_tenure = float(tenure_clean[~bad_tenure_mask].median())

    for idx in df.index[bad_tenure_mask]:
        tb = parsed_billed.at[idx]
        mc = df.at[idx, "monthly_charges_inr"]
        if tb is not None and mc > 0 and 1 <= round(tb / mc) <= 72:
            tenure_clean.at[idx] = round(tb / mc)
        else:
            tenure_clean.at[idx] = round(contract_med_tenure.get(df.at[idx, "contract"], global_med_tenure))
    df["tenure_months"] = tenure_clean.round(0).astype(int)

    # Fix support_calls_30d
    calls_clean = parsed_calls.copy()
    bad_calls_mask = calls_clean.isna() | (calls_clean < 0)
    valid_calls = df.loc[~bad_calls_mask].assign(c=calls_clean[~bad_calls_mask])
    contract_med_calls = valid_calls.groupby("contract")["c"].median().to_dict()
    for idx in df.index[bad_calls_mask]:
        calls_clean.at[idx] = round(contract_med_calls.get(df.at[idx, "contract"], 0))
    df["support_calls_30d"] = calls_clean.round(0).astype(int)

    # Flag and reconcile total_billed_inr
    expected_billed = df["tenure_months"] * df["monthly_charges_inr"]
    billed_mismatch = parsed_billed.isna() | ((parsed_billed - expected_billed).abs() > 1e-6)
    df["billing_mismatch_flag"] = billed_mismatch.astype(int)
    report["billing_inconsistencies_fixed"] = int(billed_mismatch.sum())
    df["total_billed_inr"] = expected_billed.astype(int)

    # Fix unparseable signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    bad_date_mask = parsed_dates.isna()
    report["unparseable_signup_dates"] = int(bad_date_mask.sum())
    for idx in df.index[bad_date_mask]:
        t_m = int(df.at[idx, "tenure_months"])
        df.at[idx, "signup_date"] = (REFERENCE_DATE - timedelta(days=int(t_m * 30.4))).isoformat()

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    out_path = out_dir / "clean_subscribers.csv"
    df.to_csv(out_path, index=False)

    report_path = out_dir / "cleaning_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def run_part_a(base_dir: Path | str = ".") -> dict:
    base = Path(base_dir)
    data_dir = base / "data"
    out_dir = base / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ticket_info = ingest_tickets(data_dir, out_dir)
    clean_info = clean_subscribers(data_dir, out_dir)
    return {"ingest": ticket_info, "cleaning": clean_info}


if __name__ == "__main__":
    res = run_part_a(".")
    print(json.dumps(res, indent=2))

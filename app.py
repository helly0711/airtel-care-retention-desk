"""Streamlit Dashboard: Airtel Care & Retention Desk."""
import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.part_e_care_assistant import CareAssistant, extract_ticket_with_retry

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR / "data"

st.set_page_config(page_title="Airtel Care & Retention Desk", layout="wide")
st.title("Airtel Care & Retention Desk")
st.caption("Churn Prediction, Cost-Optimized Retention Targeting & Grounded Care Assistant")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


stats_summary = load_json(OUT_DIR / "stats_summary.json")
churn_metrics = load_json(OUT_DIR / "churn_model_metrics.json")
ext_metrics = load_json(OUT_DIR / "extraction_metrics.json")
guard_eval = load_json(OUT_DIR / "guard_eval.json")
rag_eval = load_json(OUT_DIR / "rag_eval.json")
priority_queue = pd.read_csv(OUT_DIR / "priority_queue.csv")
scored_subs = pd.read_csv(OUT_DIR / "scored_subscribers.csv")

tab_overview, tab_queue, tab_assistant, tab_diagnostics = st.tabs(
    ["Executive Overview", "Retention Priority Queue", "Grounded Care Assistant", "SQL & Model Diagnostics"]
)

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Subscribers", f"{stats_summary['total_subscribers']:,}", f"Churn {stats_summary['overall_churn_rate']*100:.2f}%")
    best_name = churn_metrics["best_model"]
    best_m = churn_metrics["models"][best_name]
    c2.metric(f"Best Model ({best_name})", f"ROC-AUC {best_m['roc_auc']:.3f}", f"PR-AUC {best_m['pr_auc']:.3f}")
    opt = churn_metrics["optimal_threshold"]
    c3.metric("Optimal Threshold Net Savings", f"INR {opt['net_savings_inr']:,.0f}", f"Threshold {opt['threshold']:.2f}")
    c4.metric("Care Assistant Quality", f"Guard {guard_eval['correct']}/{guard_eval['total']}", f"OOS Fallback {rag_eval['oos_fallback_accuracy']*100:.0f}%")

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(str(OUT_DIR / "charts" / "churn_by_contract_city.png"), use_container_width=True)
        st.image(str(OUT_DIR / "charts" / "ticket_resolution_by_category_channel.png"), use_container_width=True)
    with col_b:
        st.image(str(OUT_DIR / "charts" / "usage_trajectory_churn_vs_retained.png"), use_container_width=True)
        st.image(str(OUT_DIR / "charts" / "agent_before_after_resolution.png"), use_container_width=True)

with tab_queue:
    st.subheader("Prioritized Care & Retention Queue")
    f1, f2, f3 = st.columns(3)
    city_opt = ["All"] + sorted(priority_queue["city"].dropna().unique().tolist())
    sel_city = f1.selectbox("City", city_opt)
    urg_opt = ["All", "urgent", "normal", "low"]
    sel_urg = f2.selectbox("Extracted Urgency", urg_opt)
    min_prob = f3.slider("Min Churn Probability", 0.0, 1.0, 0.45, 0.05)

    filtered = priority_queue[priority_queue["churn_probability"] >= min_prob].copy()
    if sel_city != "All":
        filtered = filtered[filtered["city"] == sel_city]
    if sel_urg != "All":
        filtered = filtered[filtered["ext_urgency"] == sel_urg]

    st.write(f"Showing **{len(filtered)}** prioritized tickets (sorted by combined churn + urgency + issue score).")
    cols = [
        "ticket_id", "subscriber_id", "city", "contract", "monthly_charges_inr",
        "churn_probability", "ext_issue_type", "ext_urgency", "refund_requested",
        "amount_inr", "priority_score", "recommended_action", "text",
    ]
    st.dataframe(filtered[cols].head(200), use_container_width=True)

with tab_assistant:
    st.subheader("Grounded Telecom Care Assistant")
    user_q = st.text_input("Ask a customer care question:", value="How long does a refund of a double charge take?")
    if st.button("Ask Assistant"):
        assistant = CareAssistant(kb_path=DATA_DIR / "kb_articles.csv", min_sim=0.22)
        res = assistant.answer(user_q, top_k=2)
        st.write(f"**Guardrail Decision:** `{res['guard_decision']}`")
        st.success(res["answer"]) if res["grounded"] else st.warning(res["answer"])
        if res["retrieved"]:
            st.write("**Retrieved Knowledge Base Articles:**")
            st.dataframe(pd.DataFrame(res["retrieved"])[["article_id", "title", "similarity", "text"]], use_container_width=True)

    st.divider()
    st.subheader("Structured Ticket Extraction (with Validation & Retry)")
    sample_id = st.text_input("Ticket ID (for deterministic fault simulation, e.g. T0003, T0005, T0013):", value="T0003")
    sample_msg = st.text_area(
        "Ticket Message:",
        value="Hi, I'm Priya Sharma. I was charged INR 599 twice on my bill this month. Please refund the extra amount.",
    )
    if st.button("Run Extraction"):
        ext_res = extract_ticket_with_retry(sample_id, sample_msg)
        st.json(ext_res)

with tab_diagnostics:
    st.subheader("Churn Model Comparison & Cost Threshold")
    d1, d2 = st.columns(2)
    with d1:
        st.image(str(OUT_DIR / "charts" / "roc_pr_curves.png"), use_container_width=True)
    with d2:
        st.image(str(OUT_DIR / "charts" / "cost_threshold_curve.png"), use_container_width=True)

    st.subheader("Extraction & Guardrail Summary")
    st.json({"extraction_metrics": ext_metrics, "guard_eval": guard_eval, "rag_eval": rag_eval})

    st.subheader("SQLite Query Explorer")
    q_name = st.selectbox("Select precomputed SQL query result:", [
        "churn_by_contract",
        "churn_by_city",
        "ticket_sla_by_category_channel",
        "agent_before_after_summary",
        "usage_vs_plan_cap",
        "top_at_risk_cities_by_tickets",
    ])
    q_csv = OUT_DIR / f"sql_{q_name}.csv"
    if q_csv.exists():
        st.dataframe(pd.read_csv(q_csv), use_container_width=True)

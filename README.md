# Airtel Care & Retention Desk: Churn Model & Grounded Care Assistant

End-to-end data engineering, statistical analysis, churn prediction, and grounded care assistant pipeline built on synthetic Airtel-style subscriber, usage, ticket, and knowledge-base data.

## Project Structure

- `generate_data.py` — Synthetic dataset generator (`2450 3582 8 30 16 40 14`).
- `mock_api.py` — Paginated, rate-limited ticket API adapter (`MockTicketAPI`, `fetch_all_tickets`).
- `mock_llm.py` — Deterministic offline LLM (`mock_extract`, `mock_answer`) and `hash_embed`.
- `run_queries.py` — Executes named queries from `sql/queries.sql` against `outputs/airtel_care.db`.
- `sql/schema.sql` & `sql/queries.sql` — Normalized SQLite schema and analytical queries.
- `src/part_a_ingest_clean.py` — Ticket ingest + messy subscriber cleaning & audit report.
- `src/part_b_database.py` — SQLite load, foreign-key/billing reconciliation, and leakage-free feature table.
- `src/part_c_eda_stats.py` — Statistical hypothesis tests and EDA visualizations.
- `src/part_d_churn_model.py` — Model comparison, leakage verification, and INR cost-based threshold optimization.
- `src/part_e_care_assistant.py` — Strict JSON extraction with retry, input guardrails, grounded RAG, and priority queue.
- `app.py` — Interactive Streamlit dashboard.
- `tests/test_pipeline.py` — Automated `pytest` verification suite.

## Quickstart

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python run_all.py
pytest
streamlit run app.py
```

## Measured Results (from `outputs/`)

- **Ingest & Cleaning (Part A):**
  - `3,582` tickets ingested across `17` paginated API calls (with 429 retry handling).
  - `2,450` raw subscriber rows cleaned to `2,400` unique subscribers (`30` exact duplicates and `20` stale duplicates removed; `60` missing charges, `8` negative charges, `90` missing tenures, `6` impossible tenures, `25` missing support calls, `7` orphan `P99` plans, `5` missing plan IDs, `110` billing mismatches, and `18` unparseable signup dates resolved).
- **Database & Reconciliation (Part B):**
  - SQLite database `outputs/airtel_care.db` loaded with `0` foreign-key violations and `0` billing mismatches.
- **Statistical Findings (Part C):**
  - Overall churn rate: `13.83%` (`332 / 2,400`).
  - Contract type vs churn: `chi2 = 109.8606`, `p = 1.39e-24`.
  - Last-month usage drop ratio (`last_month_gb / prev_5m_avg_gb`): churned mean `0.7673` vs retained mean `0.9710` (`p = 5.61e-105`).
  - Agent resolution time improvement: `27.763` hrs before vs `25.297` hrs after (`-2.467` hrs, paired `p = 4.19e-05`).
- **Churn Model & INR Cost Optimization (Part D):**
  - Strict leakage guard excludes `cancellation_reason` and `retention_offer_declined`.
  - Best model on 20% test set (`n = 480`): `logistic_balanced` (**ROC-AUC `0.9188`**, **PR-AUC `0.7194`**).
  - Under `offer_cost = INR 150`, `retention_success_rate = 0.45`, `value_saved = INR 1,800` (`+660 INR` net TP gain, `-150 INR` FP cost), optimal threshold `0.48` targets `113` subscribers (`55 TP`, `58 FP`, `11 FN`) for **INR `27,600`** net savings on the test set.
- **Care Assistant & Extraction (Part E):**
  - Ticket extraction: `2,734` valid on attempt 1, `760` recovered on retry, `88` permanent `prose` failures (`97.54%` overall success).
  - Input guardrails: `14 / 14` (`100%`) accuracy on `data/guard_tests.csv`.
  - Grounded RAG: `83.33%` hit@2 on in-scope questions (`Q01`–`Q30`) and `100%` fallback accuracy on out-of-scope questions (`Q31`–`Q40`).

## Trade-off Ledger

1. **Deduplication Policy:** Sorted by `last_updated` descending before dropping duplicate `subscriber_id`s rather than arbitrary `keep='first'`, ensuring stale `2026-09-15` records never overwrite current `2026-10-31` records.
2. **Billing Reconciliation:** Flagged `billing_mismatch_flag` before recomputing `total_billed_inr = tenure_months * monthly_charges_inr` so downstream audits preserve anomaly visibility while SQLite invariants hold.
3. **Cost-Based Threshold vs 0.50 Default:** Lowering the classification threshold from `0.50` to `0.48` increases net test-set savings from `INR 27,540` to `INR 27,600` by capturing an additional true churner (`55` vs `54` TP) because the `+660 INR` expected gain per TP outweighs the `150 INR` offer cost per FP.
4. **RAG Similarity Cutoff (`min_sim = 0.22`):** Using a cosine similarity floor prevents `hash_embed` noise from passing unrelated KB sentences to `mock_answer`, achieving `100%` out-of-scope fallback accuracy while keeping `83.33%` in-scope hit@2.

## Decision Memo

- **Deploy `logistic_balanced` at threshold `0.48`** for monthly retention targeting, prioritizing `month-to-month` subscribers with high `support_calls_30d`, high `monthly_charges_inr`, and a sharp `usage_drop_ratio` dip.
- **Route Care Desk tickets via `outputs/priority_queue.csv`**, combining churn probability with `mock_extract` urgency and `cancellation`/`billing` issue flags so high-value at-risk customers receive immediate human intervention.
- **Keep `guard_input` + `FACTS:` grounding active** in front of all customer chat queries to block prompt-injection attempts and prevent hallucinated offers on out-of-scope questions.

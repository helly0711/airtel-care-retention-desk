"""End-to-end pipeline runner for Airtel Care & Retention Desk."""
import json
from pathlib import Path

from generate_data import main as generate_data_main
from src.part_a_ingest_clean import run_part_a
from src.part_b_database import run_part_b
from src.part_c_eda_stats import run_part_c
from src.part_d_churn_model import run_part_d
from src.part_e_care_assistant import run_part_e


def main() -> None:
    generate_data_main()
    a = run_part_a(".")
    b = run_part_b(".")
    c = run_part_c(".")
    d = run_part_d(".")
    e = run_part_e(".")
    summary = {
        "part_a": a,
        "part_b": b,
        "part_c_churn_rate": c["overall_churn_rate"],
        "part_d_best_model": d["best_model"],
        "part_d_optimal_threshold": d["optimal_threshold"],
        "part_e": e,
    }
    Path("outputs/pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Pipeline complete. Best model:", d["best_model"], "Net savings INR:", d["optimal_threshold"]["net_savings_inr"])


if __name__ == "__main__":
    main()

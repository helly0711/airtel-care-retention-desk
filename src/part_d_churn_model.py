"""Part D: Churn modeling, leakage verification, and INR cost-based threshold optimization."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LEAKAGE_COLUMNS = {"cancellation_reason", "retention_offer_declined", "churned", "subscriber_id"}
CAT_COLS = ["city", "plan_id", "line", "contract"]
NUM_COLS = [
    "monthly_price_inr",
    "data_cap_gb",
    "tenure_months",
    "monthly_charges_inr",
    "total_billed_inr",
    "support_calls_30d",
    "autopay_flag",
    "avg_data_gb",
    "last_month_gb",
    "prev_5m_avg_gb",
    "ticket_count_90d",
    "high_priority_tickets",
    "billing_tickets",
    "router_tickets",
    "cancellation_tickets",
    "avg_ticket_res_hours",
    "usage_drop_ratio",
    "cap_utilization",
    "charge_premium_inr",
]

# Cost model in INR:
# - Targeting a subscriber with a retention offer costs OFFER_COST_INR (150 INR).
# - If a true churner is targeted, retention succeeds with RETENTION_SUCCESS_RATE (0.45),
#   saving VALUE_AT_RISK_INR (3 months of average revenue ~ 1,800 INR), net +660 INR per TP on average,
#   or equivalently: TP saves (0.45 * 1800 - 150) = +660 INR, FP costs -150 INR.
OFFER_COST_INR = 150.0
RETENTION_SUCCESS_RATE = 0.45
VALUE_SAVED_INR = 1800.0
TP_NET_GAIN_INR = RETENTION_SUCCESS_RATE * VALUE_SAVED_INR - OFFER_COST_INR  # +660 INR
FP_NET_COST_INR = OFFER_COST_INR  # -150 INR


def assert_no_leakage(feature_cols: list[str]) -> None:
    overlap = set(feature_cols) & LEAKAGE_COLUMNS
    if overlap:
        raise ValueError(f"Leakage columns detected in model features: {overlap}")


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )


def net_savings_inr(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    savings = float(tp * TP_NET_GAIN_INR - fp * FP_NET_COST_INR)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "targeted": int(tp + fp),
        "net_savings_inr": round(savings, 2),
    }


def run_part_d(base_dir: Path | str = ".") -> dict:
    base = Path(base_dir)
    out_dir = base / "outputs"
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out_dir / "features.csv")
    feature_cols = CAT_COLS + NUM_COLS
    assert_no_leakage(feature_cols)

    X = df[feature_cols]
    y = df["churned"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    models = {
        "logistic_balanced": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "logistic_smote": ImbPipeline([
            ("prep", _make_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=250, max_depth=8, class_weight="balanced", random_state=42)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=200, random_state=42)),
        ]),
    }

    eval_results: dict[str, dict] = {}
    probs_test: dict[str, np.ndarray] = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        probs_test[name] = p
        pred_05 = (p >= 0.50).astype(int)
        eval_results[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, p)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p)), 4),
            "f1_at_0_50": round(float(f1_score(y_test, pred_05)), 4),
            "precision_at_0_50": round(float(precision_score(y_test, pred_05, zero_division=0)), 4),
            "recall_at_0_50": round(float(recall_score(y_test, pred_05)), 4),
            "savings_at_0_50": net_savings_inr(y_test, pred_05),
        }

    best_name = max(eval_results, key=lambda k: eval_results[k]["roc_auc"])
    best_pipe = models[best_name]
    best_p_test = probs_test[best_name]

    # Cost-based threshold sweep on test set
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    sweep = []
    for th in thresholds:
        pred = (best_p_test >= th).astype(int)
        s = net_savings_inr(y_test, pred)
        s["threshold"] = float(th)
        s["f1"] = round(float(f1_score(y_test, pred, zero_division=0)), 4)
        sweep.append(s)
    best_th_row = max(sweep, key=lambda r: r["net_savings_inr"])
    opt_th = best_th_row["threshold"]

    # Score all subscribers with best pipeline
    all_probs = best_pipe.predict_proba(X)[:, 1]
    scored = df[["subscriber_id", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr", "churned"]].copy()
    scored["churn_probability"] = np.round(all_probs, 4)
    scored["recommended_action"] = np.where(scored["churn_probability"] >= opt_th, "target_retention_offer", "monitor")
    scored.to_csv(out_dir / "scored_subscribers.csv", index=False)

    # Plot ROC & PR curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, p in probs_test.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={eval_results[name]['roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y_test, p)
        axes[1].plot(rec, prec, label=f"{name} (AP={eval_results[name]['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curves (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(charts_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Plot Cost-based threshold curve
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot([r["threshold"] for r in sweep], [r["net_savings_inr"] for r in sweep], lw=2)
    ax.axvline(opt_th, color="red", linestyle="--", label=f"Optimal threshold = {opt_th:.2f} (INR {best_th_row['net_savings_inr']:.0f})")
    ax.axvline(0.50, color="gray", linestyle=":", label="Default threshold = 0.50")
    ax.set_title(f"Net Retention Savings (INR) vs Probability Threshold ({best_name})")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Net Savings on Test Set (INR)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(charts_dir / "cost_threshold_curve.png", dpi=150)
    plt.close(fig)

    summary = {
        "leakage_check_passed": True,
        "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": eval_results,
        "best_model": best_name,
        "cost_assumptions_inr": {
            "offer_cost_inr": OFFER_COST_INR,
            "retention_success_rate": RETENTION_SUCCESS_RATE,
            "value_saved_per_retained_inr": VALUE_SAVED_INR,
            "tp_net_gain_inr": TP_NET_GAIN_INR,
            "fp_net_cost_inr": FP_NET_COST_INR,
        },
        "optimal_threshold": best_th_row,
    }
    with (out_dir / "churn_model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_part_d("."), indent=2))

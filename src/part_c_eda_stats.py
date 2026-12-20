"""Part C: Exploratory Data Analysis, statistical hypothesis tests, and charts."""
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats


def run_part_c(base_dir: Path | str = ".") -> dict:
    base = Path(base_dir)
    out_dir = base / "outputs"
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    db_path = base / "data" / "care.db"

    sns.set_theme(style="whitegrid", palette="deep")

    with sqlite3.connect(db_path) as conn:
        feat = pd.read_csv(out_dir / "features.csv")
        usage = pd.read_sql_query(
            """
            SELECT u.month, s.churned, AVG(u.data_gb) AS avg_gb
            FROM monthly_usage u
            JOIN subscribers s ON u.subscriber_id = s.subscriber_id
            GROUP BY u.month, s.churned
            ORDER BY u.month, s.churned
            """,
            conn,
        )
        tickets = pd.read_sql_query("SELECT * FROM tickets", conn)
        agents = pd.read_sql_query("SELECT * FROM agents", conn)

    # 1. Statistical tests
    # Chi-square: contract vs churned
    ct = pd.crosstab(feat["contract"], feat["churned"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)

    # Mann-Whitney U & Welch t-test for numeric drivers
    churned_grp = feat[feat["churned"] == 1]
    retained_grp = feat[feat["churned"] == 0]
    numeric_tests = {}
    for col in ("tenure_months", "monthly_charges_inr", "support_calls_30d", "usage_drop_ratio", "ticket_count_90d"):
        u_stat, p_u = stats.mannwhitneyu(churned_grp[col], retained_grp[col], alternative="two-sided")
        t_stat, p_t = stats.ttest_ind(churned_grp[col], retained_grp[col], equal_var=False)
        numeric_tests[col] = {
            "churned_mean": round(float(churned_grp[col].mean()), 4),
            "retained_mean": round(float(retained_grp[col].mean()), 4),
            "mannwhitney_u": round(float(u_stat), 2),
            "mannwhitney_p": float(p_u),
            "welch_t": round(float(t_stat), 4),
            "welch_p": float(p_t),
        }

    # Agent paired t-test: hours_before vs hours_after
    t_ag, p_ag = stats.ttest_rel(agents["hours_before"], agents["hours_after"])
    w_ag, pw_ag = stats.wilcoxon(agents["hours_before"], agents["hours_after"])

    # Kruskal-Wallis: ticket resolution_hours across categories
    t_valid = tickets.dropna(subset=["resolution_hours"])
    cat_groups = [g["resolution_hours"].values for _, g in t_valid.groupby("category")]
    kw_stat, kw_p = stats.kruskal(*cat_groups)

    stats_summary = {
        "overall_churn_rate": round(float(feat["churned"].mean()), 4),
        "total_subscribers": int(len(feat)),
        "churned_subscribers": int(feat["churned"].sum()),
        "chi2_contract_vs_churn": {
            "chi2": round(float(chi2), 4),
            "dof": int(dof),
            "p_value": float(p_chi),
        },
        "churn_driver_tests": numeric_tests,
        "agent_before_after_test": {
            "mean_before": round(float(agents["hours_before"].mean()), 3),
            "mean_after": round(float(agents["hours_after"].mean()), 3),
            "mean_improvement_hours": round(float((agents["hours_before"] - agents["hours_after"]).mean()), 3),
            "paired_t": round(float(t_ag), 4),
            "paired_p": float(p_ag),
            "wilcoxon_p": float(pw_ag),
        },
        "ticket_resolution_by_category_kruskal": {
            "h_stat": round(float(kw_stat), 4),
            "p_value": float(kw_p),
        },
    }
    with (out_dir / "stats_summary.json").open("w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2)

    # 2. Charts
    # Chart 1: Churn by contract & city
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    c_rate = feat.groupby("contract")["churned"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=c_rate.index, y=c_rate.values, ax=axes[0], hue=c_rate.index, legend=False)
    axes[0].set_title("Churn Rate (%) by Contract Type")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Contract")

    city_rate = feat.groupby("city")["churned"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=city_rate.values, y=city_rate.index, ax=axes[1], hue=city_rate.index, legend=False)
    axes[1].set_title("Churn Rate (%) by City")
    axes[1].set_xlabel("Churn Rate (%)")
    axes[1].set_ylabel("City")
    plt.tight_layout()
    fig.savefig(charts_dir / "churn_by_contract_city.png", dpi=150)
    plt.close(fig)

    # Chart 2: Usage trajectory churned vs retained
    fig, ax = plt.subplots(figsize=(8, 4.5))
    usage["status"] = usage["churned"].map({0: "Retained", 1: "Churned"})
    sns.lineplot(data=usage, x="month", y="avg_gb", hue="status", marker="o", ax=ax)
    ax.set_title("Average Monthly Data Usage (GB): Churned vs Retained")
    ax.set_ylabel("Average Data Usage (GB)")
    ax.set_xlabel("Month")
    plt.tight_layout()
    fig.savefig(charts_dir / "usage_trajectory_churn_vs_retained.png", dpi=150)
    plt.close(fig)

    # Chart 3: Ticket resolution by category & channel
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.boxplot(data=t_valid, x="category", y="resolution_hours", hue="channel", showfliers=False, ax=ax)
    ax.set_title("Ticket Resolution Hours by Category & Channel")
    ax.set_ylabel("Resolution Hours")
    ax.set_xlabel("Category")
    plt.tight_layout()
    fig.savefig(charts_dir / "ticket_resolution_by_category_channel.png", dpi=150)
    plt.close(fig)

    # Chart 4: Agent before vs after resolution hours
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ag_melt = agents.melt(id_vars=["agent_id", "city"], value_vars=["hours_before", "hours_after"],
                          var_name="period", value_name="hours")
    ag_melt["period"] = ag_melt["period"].map({"hours_before": "Before", "hours_after": "After"})
    sns.boxplot(data=ag_melt, x="period", y="hours", hue="period", legend=False, ax=ax)
    ax.set_title("Agent Resolution Hours: Before vs After AI Assistant")
    ax.set_ylabel("Resolution Hours")
    ax.set_xlabel("")
    plt.tight_layout()
    fig.savefig(charts_dir / "agent_before_after_resolution.png", dpi=150)
    plt.close(fig)

    return stats_summary


if __name__ == "__main__":
    print(json.dumps(run_part_c("."), indent=2))

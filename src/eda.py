"""Step 3: Exploratory Data Analysis (EDA) and visualization generation."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CLEANED_DATA_PATH, FIGURES_DIR, METRICS_DIR, NUMERIC_COLS, TARGET_COL, ensure_directories

sns.set_theme(style="whitegrid", palette="deep")
PALETTE = {"No": "#64748b", "Yes": "#2563eb"}


def run_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics and save core EDA charts."""
    ensure_directories()

    summary: dict[str, Any] = {
        "row_count": int(len(df)),
        "unique_colleges": int(df["College_ID"].nunique()),
        "placement_rate_pct": round(100.0 * (df[TARGET_COL] == "Yes").mean(), 2),
        "numeric_summary": df[NUMERIC_COLS].describe().round(3).to_dict(),
        "placement_rate_by_internship_pct": (
            df.groupby("Internship_Experience")[TARGET_COL]
            .apply(lambda s: round(100.0 * (s == "Yes").mean(), 2))
            .to_dict()
        ),
        "placement_rate_by_projects_pct": (
            df.groupby("Projects_Completed")[TARGET_COL]
            .apply(lambda s: round(100.0 * (s == "Yes").mean(), 2))
            .to_dict()
        ),
    }

    # Add binary target temporarily for correlation analysis.
    corr_df = df[NUMERIC_COLS].copy()
    corr_df["Internship_Binary"] = (df["Internship_Experience"] == "Yes").astype(int)
    corr_df["Placement_Binary"] = (df[TARGET_COL] == "Yes").astype(int)
    corr_matrix = corr_df.corr()

    summary["target_correlations"] = (
        corr_matrix["Placement_Binary"]
        .drop("Placement_Binary")
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df[TARGET_COL].value_counts()
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[k] for k in counts.index], width=0.55)
    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / len(df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 140,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Student Placement Outcome Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Placement Status")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Numeric Feature Distributions by Placement
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, col in enumerate(NUMERIC_COLS):
        sns.histplot(
            data=df,
            x=col,
            hue=TARGET_COL,
            kde=True,
            stat="density",
            common_norm=False,
            palette=PALETTE,
            alpha=0.45,
            ax=axes[i],
        )
        axes[i].set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
        axes[i].set_xlabel("")
    axes[-1].axis("off")
    fig.suptitle("Feature Distributions by Placement Outcome", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 7.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (including Placement)", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 4. Placement Rate by Key Categorical / Discrete Drivers
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    intern_rate = df.groupby("Internship_Experience")[TARGET_COL].apply(lambda s: 100 * (s == "Yes").mean())
    bars0 = axes[0].bar(intern_rate.index, intern_rate.values, color=["#94a3b8", "#2563eb"], width=0.5)
    for bar, val in zip(bars0, intern_rate.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[0].set_title("Placement Rate by Internship", fontweight="bold")
    axes[0].set_ylabel("Placement Rate (%)")
    axes[0].set_ylim(0, max(intern_rate.values) + 8)

    proj_rate = df.groupby("Projects_Completed")[TARGET_COL].apply(lambda s: 100 * (s == "Yes").mean())
    axes[1].bar(proj_rate.index.astype(str), proj_rate.values, color="#0ea5e9", width=0.6)
    for idx, val in enumerate(proj_rate.values):
        axes[1].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_title("Placement Rate by Projects Completed", fontweight="bold")
    axes[1].set_xlabel("Projects Completed")
    axes[1].set_ylim(0, max(proj_rate.values) + 8)

    comm_rate = df.groupby("Communication_Skills")[TARGET_COL].apply(lambda s: 100 * (s == "Yes").mean())
    axes[2].plot(comm_rate.index, comm_rate.values, marker="o", linewidth=2.5, color="#1d4ed8")
    axes[2].fill_between(comm_rate.index, comm_rate.values, alpha=0.15, color="#1d4ed8")
    axes[2].set_title("Placement Rate by Communication Skills", fontweight="bold")
    axes[2].set_xlabel("Communication Skills (1-10)")
    axes[2].set_xticks(range(1, 11))
    axes[2].set_ylim(0, max(comm_rate.values) + 10)

    fig.suptitle("Key Placement Drivers", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_placement_drivers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Boxplots of Top Academic & Cognitive Features
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    for ax, col in zip(axes, ["CGPA", "IQ", "Communication_Skills"]):
        sns.boxplot(data=df, x=TARGET_COL, y=col, hue=TARGET_COL, palette=PALETTE, legend=False, ax=ax)
        ax.set_title(f"{col.replace('_', ' ')} vs Placement", fontweight="bold")
        ax.set_xlabel("Placement Status")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_key_feature_boxplots.png", dpi=150)
    plt.close(fig)

    summary_path = METRICS_DIR / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    data = pd.read_csv(CLEANED_DATA_PATH)
    eda_summary = run_eda(data)
    print(json.dumps(eda_summary["target_correlations"], indent=2))

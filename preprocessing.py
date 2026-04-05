from __future__ import annotations

from collections import defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoTokenizer


# ── Clause filtering ──────────────────────────────────────────────────────────

def filter_clauses(
    cuad_df: pd.DataFrame,
    min_positives: int = 20,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop clause types with fewer than min_positives positive examples.

    Returns (filtered_df, excluded_dict) where excluded_dict maps
    clause_type → positive_count for every excluded type.
    """
    positive_counts = (
        cuad_df[cuad_df["has_answer"]]
        .groupby("clause_type")
        .size()
    )
    excluded = {
        clause: int(count)
        for clause, count in positive_counts.items()
        if count < min_positives
    }
    # Also exclude clause types with zero positives (not in positive_counts at all)
    all_types = set(cuad_df["clause_type"].unique())
    for clause in all_types:
        if clause not in positive_counts.index:
            excluded[clause] = 0

    keep = all_types - set(excluded.keys())
    filtered = cuad_df[cuad_df["clause_type"].isin(keep)].copy()

    if excluded:
        print(f"Excluded {len(excluded)} clause types (below min_positives={min_positives}):")
        for c, n in sorted(excluded.items(), key=lambda x: x[1]):
            print(f"  {c}: {n} positives")

    return filtered, excluded


def plot_clause_frequency(cuad_df: pd.DataFrame, save_path: str | None = None) -> None:
    """Bar chart: positive rate per clause type, sorted descending."""
    summary = (
        cuad_df.groupby("clause_type")["has_answer"]
        .agg(positive_rate="mean", positive_count="sum", total="count")
        .sort_values("positive_rate", ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.barplot(data=summary, x="positive_rate", y="clause_type", ax=ax, palette="crest")
    ax.set_title("Positive Rate per Clause Type (CUAD)")
    ax.set_xlabel("Positive Rate")
    ax.set_ylabel("")
    ax.axvline(x=0.2, color="red", linestyle="--", alpha=0.6, label="20% threshold")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return summary

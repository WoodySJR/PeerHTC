"""Evaluation metrics for Hierarchical Text Classification (Section 5.1)."""

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import f1_score

from .data import get_level_slices


def compute_htc_metrics(
    targets: np.ndarray,
    probs: np.ndarray,
    level_sizes: Sequence[int],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute overall and per-level Micro-F1, Macro-F1, and Exact-Match Accuracy."""
    y_true = (np.asarray(targets) > 0.5).astype(np.int32)
    y_pred = (np.asarray(probs) > threshold).astype(np.int32)

    metrics: Dict[str, float] = {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(np.all(y_true == y_pred, axis=1).mean()),
    }

    for lvl_idx, (start, end) in enumerate(get_level_slices(level_sizes), start=1):
        yt_lvl = y_true[:, start:end]
        yp_lvl = y_pred[:, start:end]
        metrics[f"level_{lvl_idx}_micro_f1"] = float(
            f1_score(yt_lvl, yp_lvl, average="micro", zero_division=0)
        )
        metrics[f"level_{lvl_idx}_macro_f1"] = float(
            f1_score(yt_lvl, yp_lvl, average="macro", zero_division=0)
        )
        metrics[f"level_{lvl_idx}_accuracy"] = float(np.all(yt_lvl == yp_lvl, axis=1).mean())

    return metrics

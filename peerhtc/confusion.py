"""Label confusion metric and sample importance weighting (Section 4.2, Equations 5 & 6)."""

import numpy as np


def compute_label_confusion(
    true_labels: np.ndarray,
    pred_probs: np.ndarray,
    min_threshold: float = 0.0,
) -> np.ndarray:
    """Compute the asymmetric label confusion matrix C = [c_kj] (Section 4.2.1).

    For D_kj = {d : 1 <= d <= M, k in L(d), j not in L(d)},
        c_kj = (1 / |D_kj|) * sum_{d in D_kj} p_dj.

    Args:
        true_labels: Binary ground-truth label matrix Y of shape (M, K).
        pred_probs: Estimated label probabilities P of shape (M, K).
        min_threshold: Optional noise cutoff; entries strictly below min_threshold are set to 0.

    Returns:
        Confusion matrix C of shape (K, K) with zero diagonal and entries in [0, 1].
    """
    y = (np.asarray(true_labels, dtype=np.float64) > 0.5).astype(np.float64)
    p = np.asarray(pred_probs, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError(f"Shape mismatch between true_labels {y.shape} and pred_probs {p.shape}")

    not_y = 1.0 - y
    counts = y.T @ not_y  # |D_kj| of shape (K, K)
    prob_sums = y.T @ (not_y * p)  # sum_{d in D_kj} p_dj

    safe_counts = np.where(counts > 0.0, counts, 1.0)
    confusion = np.where(counts > 0.0, prob_sums / safe_counts, 0.0)
    np.fill_diagonal(confusion, 0.0)

    if min_threshold > 0.0:
        confusion = np.where(confusion >= min_threshold, confusion, 0.0)

    return confusion.astype(np.float32)


def compute_sample_weights(
    true_labels: np.ndarray,
    confusion_matrix: np.ndarray,
    tau: float = 1.2,
) -> np.ndarray:
    """Compute per-document, per-label importance weights beta_dk (Section 4.2.2, Equation 6).

    If k not in L(d): beta_dk = 1.
    If k in L(d):     beta_dk = 1 + sum_{j not in L(d)} {exp(tau * c_kj) - 1}.

    Args:
        true_labels: Binary ground-truth label matrix Y of shape (M, K).
        confusion_matrix: Confusion matrix C = [c_kj] of shape (K, K).
        tau: Temperature hyperparameter controlling weighting strength (default 1.2, Section 5.1).

    Returns:
        Sample weight matrix B = [beta_dk] of shape (M, K), dtype float32, with values >= 1.0.
    """
    y = (np.asarray(true_labels, dtype=np.float64) > 0.5).astype(np.float64)
    c = np.asarray(confusion_matrix, dtype=np.float64)
    k = y.shape[1]
    if c.shape != (k, k):
        raise ValueError(f"Expected confusion_matrix of shape ({k}, {k}), got {c.shape}")

    exp_term = np.exp(tau * c) - 1.0  # E_kj = exp(tau * c_kj) - 1
    np.fill_diagonal(exp_term, 0.0)
    not_y = 1.0 - y

    # For k in L(d), sum_{j not in L(d)} E_kj = ((1 - Y) @ E^T)_{dk}
    weights = 1.0 + y * (not_y @ exp_term.T)
    return weights.astype(np.float32)

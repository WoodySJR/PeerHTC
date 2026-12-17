"""Peer-label latent relevancy measures and GCN adjacency initialization (Section 4.1.2)."""

from typing import Optional, Sequence

import numpy as np
from scipy.stats import rankdata

from .data import get_level_slices


def _row_normalize_off_diagonal(sim_block: np.ndarray) -> np.ndarray:
    """Row-normalize non-negative off-diagonal entries and keep unit diagonal (Section 4.1.2)."""
    n = sim_block.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n == 1:
        return np.ones((1, 1), dtype=np.float32)

    off = np.abs(np.asarray(sim_block, dtype=np.float64)).copy()
    np.fill_diagonal(off, 0.0)
    row_sums = off.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
    normed = np.where(row_sums > 1e-12, off / safe_sums, 0.0)
    normed += np.eye(n, dtype=np.float64)
    return normed.astype(np.float32)


def normalize_peer_adjacency(
    sim_matrix: np.ndarray,
    level_sizes: Sequence[int],
    gcn_mode: str = "whole_hierarchy",
) -> np.ndarray:
    """Normalize a (K, K) similarity matrix for either whole-hierarchy or level-wise GCN."""
    k = sum(level_sizes)
    if sim_matrix.shape != (k, k):
        raise ValueError(f"Expected similarity matrix shape ({k}, {k}), got {sim_matrix.shape}")

    if gcn_mode == "whole_hierarchy":
        return _row_normalize_off_diagonal(sim_matrix)
    if gcn_mode == "level_wise":
        adj = np.zeros((k, k), dtype=np.float32)
        for start, end in get_level_slices(level_sizes):
            adj[start:end, start:end] = _row_normalize_off_diagonal(sim_matrix[start:end, start:end])
        return adj
    if gcn_mode == "none":
        return np.eye(k, dtype=np.float32)
    raise ValueError(f"Unsupported gcn_mode '{gcn_mode}'")


def initialize_random_adjacency(
    level_sizes: Sequence[int],
    gcn_mode: str = "whole_hierarchy",
    seed: Optional[int] = None,
) -> np.ndarray:
    """Randomly initialize the warm-up GCN adjacency matrix A (Algorithm 1, Step 1)."""
    k = sum(level_sizes)
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.0, 1.0, size=(k, k))
    raw = 0.5 * (raw + raw.T)
    return normalize_peer_adjacency(raw, level_sizes=level_sizes, gcn_mode=gcn_mode)


def compute_rank_relevancy(probs: np.ndarray) -> np.ndarray:
    """Compute absolute Spearman Rank Correlation Coefficient matrix |rho^rank_kj| (Equation 3).

    Args:
        probs: Estimated label probabilities P of shape (M, K) across M documents and K labels.

    Returns:
        Symmetric similarity matrix of shape (K, K) with values in [0, 1] and unit diagonal.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"probs must be 2D (M >= 2, K), got shape {arr.shape}")

    ranks = rankdata(arr, method="average", axis=0)  # (M, K)
    centered = ranks - ranks.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True)
    valid = norms > 1e-12
    safe_norms = np.where(valid, norms, 1.0)
    unit = np.where(valid, centered / safe_norms, 0.0)

    corr = np.abs(unit.T @ unit)
    corr = np.clip(corr, 0.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def compute_embedding_relevancy(label_embeddings: np.ndarray) -> np.ndarray:
    """Compute absolute cosine similarity matrix |rho^emb_kj| from H* (Equation 4).

    Args:
        label_embeddings: Final label representations H* of shape (K, d_v).

    Returns:
        Symmetric similarity matrix of shape (K, K) with values in [0, 1] and unit diagonal.
    """
    emb = np.asarray(label_embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"label_embeddings must be 2D (K, d_v), got shape {emb.shape}")

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    valid = norms > 1e-12
    safe_norms = np.where(valid, norms, 1.0)
    unit = np.where(valid, emb / safe_norms, 0.0)

    sim = np.abs(unit @ unit.T)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def build_stage2_adjacency(
    adj_source: str,
    gcn_mode: str,
    level_sizes: Sequence[int],
    train_probs: Optional[np.ndarray] = None,
    eval_probs: Optional[np.ndarray] = None,
    label_embeddings: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build Arank-train, Arank-test, or Aemb for Stage-2 GCN initialization (Section 5.2.2)."""
    if adj_source == "rank_train":
        if train_probs is None:
            raise ValueError("train_probs is required when adj_source='rank_train'")
        sim = compute_rank_relevancy(train_probs)
    elif adj_source == "rank_test":
        if eval_probs is None:
            raise ValueError("eval_probs is required when adj_source='rank_test'")
        sim = compute_rank_relevancy(eval_probs)
    elif adj_source == "emb":
        if label_embeddings is None:
            raise ValueError("label_embeddings is required when adj_source='emb'")
        sim = compute_embedding_relevancy(label_embeddings)
    else:
        raise ValueError(f"Unknown adj_source '{adj_source}'. Expected rank_train, rank_test, or emb.")

    return normalize_peer_adjacency(sim, level_sizes=level_sizes, gcn_mode=gcn_mode)

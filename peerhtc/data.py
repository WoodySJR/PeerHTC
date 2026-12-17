"""Hierarchy graph structures and dataset loaders for PeerHTC."""

from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


def get_level_slices(level_sizes: Sequence[int]) -> List[Tuple[int, int]]:
    """Return (start, end) index slices for each level in the category hierarchy."""
    slices: List[Tuple[int, int]] = []
    offset = 0
    for size in level_sizes:
        slices.append((offset, offset + int(size)))
        offset += int(size)
    return slices


@dataclass
class HierarchyGraph:
    """Category hierarchy representation gamma = (C, prec) (Section 3, Definition 1).

    Attributes:
        level_sizes: Number of categories at each hierarchical level [|C^1|, ..., |C^H|].
        parent_to_child: Directed incidence matrix (K, K) where entry [p, c] = 1 iff p prec c
            is a direct parent-child edge in the hierarchy.
        child_freq: Conditional co-occurrence matrix (K, K) where entry [p, c] = P(c | p)
            normalized across children c of parent p (used in bottom-up Tree-LSTM aggregation).
        label_names: Optional flat list of K category names ordered level by level.
    """

    level_sizes: List[int]
    parent_to_child: np.ndarray
    child_freq: np.ndarray
    label_names: Optional[List[str]] = None

    @property
    def num_levels(self) -> int:
        return len(self.level_sizes)

    @property
    def num_labels(self) -> int:
        return sum(self.level_sizes)

    @property
    def level_slices(self) -> List[Tuple[int, int]]:
        return get_level_slices(self.level_sizes)


def compute_conditional_child_freq(
    parent_to_child: np.ndarray,
    train_labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute P(child | parent) along hierarchy edges for bottom-up Tree-LSTM propagation."""
    k = parent_to_child.shape[0]
    p2c = (parent_to_child > 0).astype(np.float32)
    freq = np.zeros((k, k), dtype=np.float32)

    if train_labels is not None:
        y = (np.asarray(train_labels) > 0.5).astype(np.float32)
        co_counts = y.T @ y  # (K, K)
        masked_counts = co_counts * p2c
    else:
        masked_counts = p2c.copy()

    for p in range(k):
        children = np.where(p2c[p] > 0)[0]
        if len(children) == 0:
            continue
        row_sum = float(masked_counts[p, children].sum())
        if row_sum > 0.0:
            freq[p, children] = masked_counts[p, children] / row_sum
        else:
            freq[p, children] = 1.0 / float(len(children))
    return freq


def build_hierarchy_from_edges(
    level_labels: Sequence[Sequence[str]],
    edge_lines: Iterable[str],
    train_labels: Optional[np.ndarray] = None,
) -> HierarchyGraph:
    """Construct a HierarchyGraph from per-level label lists and 'parent\\tchild' lines."""
    level_sizes = [len(lvl) for lvl in level_labels]
    flat_labels: List[str] = []
    label_to_idx: Dict[str, int] = {}
    idx_to_level: Dict[int, int] = {}

    for lvl_idx, lvl in enumerate(level_labels):
        for name in lvl:
            clean = name.strip()
            if clean not in label_to_idx:
                idx = len(flat_labels)
                label_to_idx[clean] = idx
                idx_to_level[idx] = lvl_idx
                flat_labels.append(clean)
            else:
                flat_labels.append(clean)

    k = len(flat_labels)
    p2c = np.zeros((k, k), dtype=np.float32)
    for raw_line in edge_lines:
        line = raw_line.strip()
        if not line or "\t" not in line:
            continue
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        for u_name, v_name in zip(parts[:-1], parts[1:]):
            if u_name in label_to_idx and v_name in label_to_idx:
                u = label_to_idx[u_name]
                v = label_to_idx[v_name]
                if idx_to_level[u] < idx_to_level[v]:
                    p2c[u, v] = 1.0
                elif idx_to_level[v] < idx_to_level[u]:
                    p2c[v, u] = 1.0

    child_freq = compute_conditional_child_freq(p2c, train_labels=train_labels)
    return HierarchyGraph(
        level_sizes=level_sizes,
        parent_to_child=p2c,
        child_freq=child_freq,
        label_names=flat_labels,
    )


def build_hierarchy_from_mask(
    level_sizes: Sequence[int],
    mask: np.ndarray,
    train_labels: Optional[np.ndarray] = None,
    label_names: Optional[List[str]] = None,
) -> HierarchyGraph:
    """Extract parent-to-child directed edges from a binary hierarchy adjacency mask."""
    sizes = [int(s) for s in level_sizes]
    k = sum(sizes)
    arr = (np.asarray(mask, dtype=np.float32) > 0).astype(np.float32)
    if arr.shape != (k, k):
        raise ValueError(f"Expected mask shape ({k}, {k}), got {arr.shape}")

    slices = get_level_slices(sizes)
    p2c = np.zeros((k, k), dtype=np.float32)
    for h_p, (ps, pe) in enumerate(slices):
        for h_c in range(h_p + 1, len(slices)):
            cs, ce = slices[h_c]
            block = np.maximum(arr[ps:pe, cs:ce], arr[cs:ce, ps:pe].T)
            p2c[ps:pe, cs:ce] = block

    child_freq = compute_conditional_child_freq(p2c, train_labels=train_labels)
    return HierarchyGraph(
        level_sizes=sizes,
        parent_to_child=p2c,
        child_freq=child_freq,
        label_names=label_names,
    )


def load_bundled_bgc_hierarchy(
    repo_root: Optional[Path] = None,
    train_labels: Optional[np.ndarray] = None,
) -> HierarchyGraph:
    """Load the bundled 4-level BGC taxonomy (146 categories: 7 / 46 / 77 / 16)."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    labels_path = root / "data" / "bgc" / "labels.json"
    hier_path = root / "data" / "bgc" / "hierarchy.txt"

    with open(labels_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_levels = int(meta["num_levels"])
    level_labels = [meta["levels"][f"level_{i + 1}"] for i in range(num_levels)]

    with open(hier_path, "r", encoding="utf-8") as f:
        edge_lines = f.readlines()

    return build_hierarchy_from_edges(level_labels, edge_lines, train_labels=train_labels)


class HierarchicalTextDataset(Dataset):
    """PyTorch Dataset yielding tokenized inputs, binary label vectors, and sample weights."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> None:
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids, dtype=torch.long)
        else:
            input_ids = input_ids.long()

        if not isinstance(labels, torch.Tensor):
            labels = torch.as_tensor(labels, dtype=torch.float32)
        else:
            labels = labels.float()

        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (N, seq_len), got shape {tuple(input_ids.shape)}")
        if labels.ndim != 2 or labels.shape[0] != input_ids.shape[0]:
            raise ValueError(
                f"labels shape {tuple(labels.shape)} incompatible with input_ids {tuple(input_ids.shape)}"
            )

        if attention_mask is None:
            attention_mask = (input_ids > 0).long()
        else:
            attention_mask = torch.as_tensor(attention_mask, dtype=torch.long)

        if sample_weights is None:
            sample_weights = torch.ones_like(labels, dtype=torch.float32)
        else:
            sample_weights = torch.as_tensor(sample_weights, dtype=torch.float32)
            if sample_weights.shape != labels.shape:
                raise ValueError(
                    f"sample_weights shape {tuple(sample_weights.shape)} != labels shape {tuple(labels.shape)}"
                )

        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels
        self.sample_weights = sample_weights

    def set_sample_weights(self, weights: Union[np.ndarray, torch.Tensor]) -> None:
        w = torch.as_tensor(weights, dtype=torch.float32)
        if w.shape != self.labels.shape:
            raise ValueError(f"Expected weights of shape {tuple(self.labels.shape)}, got {tuple(w.shape)}")
        self.sample_weights = w

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
            "sample_weights": self.sample_weights[index],
        }


def _load_tensor_file(path: str) -> torch.Tensor:
    if path.endswith(".npy"):
        return torch.from_numpy(np.load(path))
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        return obj
    return torch.as_tensor(obj)


def _find_split_file(data_dir: str, patterns: Sequence[str]) -> str:
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(data_dir, pat)))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find any file matching {patterns} in directory '{data_dir}'."
    )


def load_tokenized_dataset_dir(
    data_dir: str,
    level_sizes: Sequence[int],
) -> Tuple[HierarchicalTextDataset, HierarchicalTextDataset, HierarchicalTextDataset, HierarchyGraph]:
    """Load preprocessed train/val/test tensors and hierarchy metadata from a directory."""
    train_x = _load_tensor_file(_find_split_file(data_dir, ["train_x.*", "*_train_x.*"]))
    train_y = _load_tensor_file(_find_split_file(data_dir, ["train_y.*", "*_train_y.*"]))
    val_x = _load_tensor_file(_find_split_file(data_dir, ["val_x.*", "*_val_x.*"]))
    val_y = _load_tensor_file(_find_split_file(data_dir, ["val_y.*", "*_val_y.*"]))
    test_x = _load_tensor_file(_find_split_file(data_dir, ["test_x.*", "*_test_x.*"]))
    test_y = _load_tensor_file(_find_split_file(data_dir, ["test_y.*", "*_test_y.*"]))

    k = sum(level_sizes)
    if train_y.shape[1] != k:
        raise ValueError(
            f"Loaded labels have {train_y.shape[1]} columns, but sum(level_sizes)={k} ({list(level_sizes)})."
        )

    train_y_np = train_y.float().numpy()
    labels_json = os.path.join(data_dir, "labels.json")
    hier_txt = os.path.join(data_dir, "hierarchy.txt")
    mask_matches = sorted(glob.glob(os.path.join(data_dir, "*mask*.pt")) + glob.glob(os.path.join(data_dir, "*mask*.npy")))

    if os.path.isfile(labels_json) and os.path.isfile(hier_txt):
        with open(labels_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        num_levels = int(meta["num_levels"])
        level_labels = [meta["levels"][f"level_{i + 1}"] for i in range(num_levels)]
        with open(hier_txt, "r", encoding="utf-8") as f:
            edge_lines = f.readlines()
        hierarchy = build_hierarchy_from_edges(level_labels, edge_lines, train_labels=train_y_np)
    elif mask_matches:
        mask_tensor = _load_tensor_file(mask_matches[0]).float().numpy()
        hierarchy = build_hierarchy_from_mask(level_sizes, mask_tensor, train_labels=train_y_np)
    else:
        raise FileNotFoundError(
            f"Directory '{data_dir}' must contain either (labels.json + hierarchy.txt) or a hierarchy *mask*.pt/.npy file."
        )

    return (
        HierarchicalTextDataset(train_x, train_y),
        HierarchicalTextDataset(val_x, val_y),
        HierarchicalTextDataset(test_x, test_y),
        hierarchy,
    )


def generate_demo_splits(
    hierarchy: HierarchyGraph,
    num_train: int = 192,
    num_val: int = 64,
    num_test: int = 64,
    seq_len: int = 32,
    vocab_size: int = 2000,
    multi_path: bool = True,
    seed: int = 42,
) -> Tuple[HierarchicalTextDataset, HierarchicalTextDataset, HierarchicalTextDataset, HierarchyGraph]:
    """Create a deterministic hierarchical dataset aligned with a real HierarchyGraph for smoke runs."""
    rng = np.random.default_rng(seed)
    k = hierarchy.num_labels
    slices = hierarchy.level_slices
    p2c = hierarchy.parent_to_child

    # Assign 4 characteristic vocabulary tokens per category (avoiding special IDs 0, 101, 102)
    usable_vocab = np.arange(105, max(vocab_size, 105 + 4 * k))
    cat_tokens = np.stack([rng.choice(usable_vocab, size=4, replace=False) for _ in range(k)], axis=0)

    def _sample_split(n_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.zeros((n_samples, seq_len), dtype=np.int64)
        ys = np.zeros((n_samples, k), dtype=np.float32)

        r_start, r_end = slices[0]
        roots = np.arange(r_start, r_end)

        for i in range(n_samples):
            n_paths = int(rng.integers(1, 3)) if multi_path else 1
            chosen_roots = rng.choice(roots, size=min(n_paths, len(roots)), replace=False)
            active: List[int] = []
            for r in chosen_roots:
                curr = int(r)
                active.append(curr)
                while True:
                    children = np.where(p2c[curr] > 0)[0]
                    if len(children) == 0:
                        break
                    curr = int(rng.choice(children))
                    active.append(curr)
            ys[i, active] = 1.0

            toks: List[int] = [101]  # [CLS]
            for cat in active:
                toks.extend(rng.choice(cat_tokens[cat], size=3, replace=True).tolist())
            while len(toks) < seq_len - 3:
                toks.append(int(rng.choice(usable_vocab)))
            toks = toks[: seq_len - 1] + [102]  # [SEP]
            xs[i, : len(toks)] = toks

        return torch.from_numpy(xs), torch.from_numpy(ys)

    train_x, train_y = _sample_split(num_train)
    val_x, val_y = _sample_split(num_val)
    test_x, test_y = _sample_split(num_test)

    updated_freq = compute_conditional_child_freq(p2c, train_labels=train_y.numpy())
    updated_hierarchy = HierarchyGraph(
        level_sizes=list(hierarchy.level_sizes),
        parent_to_child=p2c.copy(),
        child_freq=updated_freq,
        label_names=hierarchy.label_names,
    )
    return (
        HierarchicalTextDataset(train_x, train_y),
        HierarchicalTextDataset(val_x, val_y),
        HierarchicalTextDataset(test_x, test_y),
        updated_hierarchy,
    )

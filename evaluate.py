#!/usr/bin/env python3
"""Evaluate a trained PeerHTC checkpoint and visualize peer-label adjacency heatmaps (Figure 2)."""

import argparse
import json
import os
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from peerhtc.config import PeerHTCConfig, get_dataset_preset
from peerhtc.data import (
    generate_demo_splits,
    get_level_slices,
    load_bundled_bgc_hierarchy,
    load_tokenized_dataset_dir,
)
from peerhtc.metrics import compute_htc_metrics
from peerhtc.model import PeerHTC
from peerhtc.trainer import predict_dataset


def plot_level_adjacency_heatmap(
    adj_matrix: np.ndarray,
    level_sizes: Sequence[int],
    level: int = 1,
    label_names: Optional[Sequence[str]] = None,
    out_path: str = "peer_adjacency_level1.png",
    title: Optional[str] = None,
) -> None:
    """Plot the peer-label relevancy adjacency heatmap for a selected level (Section 5.2.1, Fig. 2)."""
    slices = get_level_slices(level_sizes)
    if not (1 <= level <= len(slices)):
        raise ValueError(f"level must be between 1 and {len(slices)}, got {level}")

    start, end = slices[level - 1]
    sub = np.asarray(adj_matrix[start:end, start:end], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=200)
    im = ax.imshow(sub, cmap="magma", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if label_names is not None and len(label_names) >= end and (end - start) <= 25:
        names = list(label_names[start:end])
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    if title:
        ax.set_title(title, fontsize=11)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PeerHTC checkpoint and plot peer adjacency.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to saved .pt checkpoint.")
    parser.add_argument("--dataset", type=str, default="bgc", help="Dataset preset (bgc, wos, goods).")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with preprocessed test_x/y.pt.")
    parser.add_argument("--demo", action="store_true", help="Evaluate on the deterministic BGC demo split.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--adjacency-npy", type=str, default=None, help="Path to peer_adjacency.npy to plot.")
    parser.add_argument("--plot-level", type=int, default=1, help="1-indexed hierarchy level to visualize.")
    parser.add_argument("--plot-out", type=str, default=None, help="Output PNG path for adjacency heatmap.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON output path for test metrics.")
    args = parser.parse_args()

    preset = get_dataset_preset(args.dataset)
    level_sizes = list(preset.level_sizes)
    label_names = None

    if args.demo:
        base_hier = load_bundled_bgc_hierarchy()
        _, _, test_dataset, hierarchy = generate_demo_splits(base_hier, multi_path=True)
        level_sizes = list(hierarchy.level_sizes)
        label_names = hierarchy.label_names
    elif args.data_dir:
        _, _, test_dataset, hierarchy = load_tokenized_dataset_dir(args.data_dir, level_sizes)
        label_names = hierarchy.label_names
    else:
        test_dataset = None
        hierarchy = load_bundled_bgc_hierarchy() if args.dataset.lower() == "bgc" else None
        if hierarchy is not None:
            label_names = hierarchy.label_names

    if args.adjacency_npy and args.plot_out:
        adj = np.load(args.adjacency_npy)
        plot_level_adjacency_heatmap(
            adj_matrix=adj,
            level_sizes=level_sizes,
            level=args.plot_level,
            label_names=label_names,
            out_path=args.plot_out,
            title=f"{preset.name} Level-{args.plot_level} Peer Adjacency",
        )
        print(f"Saved peer adjacency heatmap to {args.plot_out}")

    if args.checkpoint:
        if test_dataset is None or hierarchy is None:
            raise ValueError("Provide --data-dir or --demo when evaluating a --checkpoint.")

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(args.checkpoint, map_location=device)
        cfg_dict = ckpt.get("config", {})
        config = PeerHTCConfig(**cfg_dict) if cfg_dict else PeerHTCConfig(
            dataset=args.dataset,
            level_sizes=level_sizes,
            pretrained_model=preset.pretrained_model,
        )

        model = PeerHTC(config=config, hierarchy=hierarchy)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)

        probs, targets, _ = predict_dataset(model, test_dataset, batch_size=args.batch_size, device=device)
        metrics = compute_htc_metrics(targets, probs, level_sizes=config.level_sizes, threshold=args.threshold)

        print(
            f"Test Results | Micro-F1: {metrics['micro_f1'] * 100:.2f}% | "
            f"Macro-F1: {metrics['macro_f1'] * 100:.2f}% | "
            f"Exact-Match Acc: {metrics['accuracy'] * 100:.2f}%"
        )
        for lvl in range(1, len(config.level_sizes) + 1):
            print(
                f"  Level {lvl} | Micro-F1: {metrics[f'level_{lvl}_micro_f1'] * 100:.2f}% | "
                f"Macro-F1: {metrics[f'level_{lvl}_macro_f1'] * 100:.2f}%"
            )

        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

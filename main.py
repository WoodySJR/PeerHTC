#!/usr/bin/env python3
"""Main CLI entrypoint for PeerHTC two-stage training and ablation studies (ACL 2023)."""

import argparse
import os
import torch

from peerhtc.config import DATASET_PRESETS, PeerHTCConfig, get_dataset_preset
from peerhtc.data import (
    generate_demo_splits,
    load_bundled_bgc_hierarchy,
    load_tokenized_dataset_dir,
)
from peerhtc.trainer import run_two_stage_training


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PeerHTC: Peer-Label Assisted Hierarchical Text Classification (ACL 2023)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="bgc",
        choices=sorted(list(DATASET_PRESETS) + ["custom"]),
        help="Benchmark dataset preset (bgc: 7/46/77/16, wos: 7/134, goods: 20/80/125, or custom).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing preprocessed train/val/test .pt tensors and hierarchy files.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run end-to-end two-stage verification on a synthetic split over the bundled 146-label BGC hierarchy.",
    )
    parser.add_argument(
        "--level-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Custom category counts per hierarchical level (e.g., --level-sizes 7 46 77 16).",
    )
    parser.add_argument(
        "--encoder-type",
        type=str,
        default="bert",
        choices=["bert", "bilstm"],
        help="Document text encoder architecture (default: bert, Section 5.1).",
    )
    parser.add_argument(
        "--pretrained-model",
        type=str,
        default=None,
        help="Pretrained HuggingFace model name or local path (defaults to dataset preset).",
    )

    # PeerHTC & Table 3 ablation controls
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=["none", "opl", "na"],
        help=(
            "Table 3 ablation variant: 'none' = full PeerHTC (peer GCN + sample weights); "
            "'opl' = Only Peer Labels (peer GCN without sample weights); "
            "'na' = Naive hierarchy-only baseline (no peer GCN, no sample weights)."
        ),
    )
    parser.add_argument(
        "--gcn-mode",
        type=str,
        default="whole_hierarchy",
        choices=["whole_hierarchy", "level_wise"],
        help="Peer GCN strategy: whole-hierarchy (Eq. 2) or level-wise (Eq. 1).",
    )
    parser.add_argument(
        "--adj-source",
        type=str,
        default="rank_train",
        choices=["rank_train", "rank_test", "emb"],
        help="Stage-2 peer adjacency source: Arank-train, Arank-test (Eq. 3), or Aemb (Eq. 4).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=1.2,
        help="Temperature hyperparameter tau for sample importance weights (Eq. 6, default: 1.2).",
    )
    parser.add_argument(
        "--confusion-threshold",
        type=float,
        default=0.0,
        help="Optional minimum cutoff on label confusion entries c_kj (default: 0.0).",
    )

    # Section 5.1 optimization & model hyperparameters
    parser.add_argument("--label-dim", type=int, default=256, help="Label embedding dimension d_v (default: 256).")
    parser.add_argument("--max-length", type=int, default=100, help="Max token length (default: 100).")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability (default: 0.1).")
    parser.add_argument("--lr", type=float, default=1e-5, help="Adam learning rate (default: 1e-5).")
    parser.add_argument("--weight-decay", type=float, default=1e-7, help="Weight decay (default: 1e-7).")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default: 64).")
    parser.add_argument("--warmup-epochs", type=int, default=30, help="Max epochs in Stage-1 warm-up.")
    parser.add_argument("--second-epochs", type=int, default=30, help="Max epochs in Stage-2 training.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience on validation Micro-F1.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Multi-label tagging threshold (default: 0.5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g., cuda:0 or cpu).")
    parser.add_argument("--output-dir", type=str, default="outputs/peerhtc", help="Run output directory.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.dataset != "custom":
        preset = get_dataset_preset(args.dataset)
        level_sizes = list(args.level_sizes) if args.level_sizes else list(preset.level_sizes)
        pretrained_model = args.pretrained_model or preset.pretrained_model
        multi_path = preset.multi_path
    else:
        if not args.level_sizes:
            raise ValueError("--level-sizes is required when --dataset custom is selected.")
        level_sizes = list(args.level_sizes)
        pretrained_model = args.pretrained_model or "bert-base-uncased"
        multi_path = True

    if args.ablation == "na":
        gcn_mode = "none"
        use_sample_weights = False
    elif args.ablation == "opl":
        gcn_mode = args.gcn_mode
        use_sample_weights = False
    else:
        gcn_mode = args.gcn_mode
        use_sample_weights = True

    encoder_type = args.encoder_type
    if args.demo and args.encoder_type == "bert" and args.pretrained_model is None:
        # Use lightweight BiLSTM encoder by default in offline --demo smoke mode unless BERT is requested
        encoder_type = "bilstm"

    config = PeerHTCConfig(
        dataset=args.dataset,
        level_sizes=level_sizes,
        pretrained_model=pretrained_model,
        encoder_type=encoder_type,
        vocab_size=3000 if args.demo and encoder_type == "bilstm" else 30522,
        label_dim=args.label_dim,
        max_length=args.max_length,
        dropout=args.dropout,
        gcn_mode=gcn_mode,
        adj_source=args.adj_source,
        use_sample_weights=use_sample_weights,
        tau=args.tau,
        confusion_threshold=args.confusion_threshold,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        warmup_epochs=args.warmup_epochs,
        second_epochs=args.second_epochs,
        patience=args.patience,
        threshold=args.threshold,
        seed=args.seed,
    )

    if args.demo:
        base_hierarchy = load_bundled_bgc_hierarchy()
        train_ds, val_ds, test_ds, hierarchy = generate_demo_splits(
            hierarchy=base_hierarchy,
            multi_path=multi_path,
            seed=args.seed,
        )
    elif args.data_dir:
        train_ds, val_ds, test_ds, hierarchy = load_tokenized_dataset_dir(
            data_dir=args.data_dir,
            level_sizes=config.level_sizes,
        )
    else:
        raise ValueError("Specify --data-dir <PROCESSED_DIR> (or pass --demo for a smoke test).")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        f"Running PeerHTC ({result_label(config)}) on dataset='{args.dataset.upper()}' "
        f"levels={config.level_sizes} (K={config.num_labels}) | device={device}"
    )

    summary = run_two_stage_training(
        config=config,
        hierarchy=hierarchy,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        output_dir=args.output_dir,
        device=device,
        verbose=True,
    )

    tm = summary["test_metrics"]
    print("\n=== Final Test Evaluation ===")
    print(
        f"Overall | Micro-F1: {tm['micro_f1'] * 100:.2f}% | "
        f"Macro-F1: {tm['macro_f1'] * 100:.2f}% | "
        f"Exact-Match Acc: {tm['accuracy'] * 100:.2f}%"
    )
    for lvl in range(1, config.num_levels + 1):
        print(
            f"Level {lvl} | Micro-F1: {tm[f'level_{lvl}_micro_f1'] * 100:.2f}% | "
            f"Macro-F1: {tm[f'level_{lvl}_macro_f1'] * 100:.2f}%"
        )
    print(f"Artifacts saved to: {os.path.abspath(args.output_dir)}")


def result_label(cfg: PeerHTCConfig) -> str:
    if cfg.gcn_mode == "none":
        return "NA ablation"
    tag = "Full PeerHTC" if cfg.use_sample_weights else "OPL ablation"
    return f"{tag}, {cfg.gcn_mode}, {cfg.adj_source}"


if __name__ == "__main__":
    main()

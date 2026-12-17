"""Two-stage warm-up and sample-weighted training procedure for PeerHTC (Section 4.3, Algorithm 1)."""

import copy
import json
import os
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import PeerHTCConfig
from .confusion import compute_label_confusion, compute_sample_weights
from .data import HierarchicalTextDataset, HierarchyGraph
from .metrics import compute_htc_metrics
from .model import PeerHTC
from .relevancy import build_stage2_adjacency, initialize_random_adjacency


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def weighted_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample-importance weighted binary cross-entropy loss (Section 4.2.2).

    Computes L = -(1 / |B|) sum_{d in B} sum_{k in C} beta_dk [y_dk log p_dk + (1 - y_dk) log(1 - p_dk)]
    using numerically stable log-sigmoid formulation.
    """
    per_elem = F.binary_cross_entropy_with_logits(
        logits,
        targets.float(),
        weight=sample_weights.float() if sample_weights is not None else None,
        reduction="none",
    )
    return per_elem.sum(dim=1).mean()


@torch.no_grad()
def predict_dataset(
    model: PeerHTC,
    dataset: HierarchicalTextDataset,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run deterministic inference on a dataset split, returning (probs, targets, avg_loss)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    total_loss = 0.0
    total_count = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        weights = batch["sample_weights"].to(device)

        logits, probs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = weighted_bce_with_logits(logits, labels, weights)

        bs = input_ids.shape[0]
        total_loss += float(loss.item()) * bs
        total_count += bs
        all_probs.append(probs.cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    avg_loss = total_loss / max(total_count, 1)
    return probs_np, targets_np, avg_loss


def train_single_stage(
    model: PeerHTC,
    train_dataset: HierarchicalTextDataset,
    val_dataset: HierarchicalTextDataset,
    config: PeerHTCConfig,
    num_epochs: int,
    device: torch.device,
    stage_name: str,
    save_checkpoint_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one stage of PeerHTC with Adam, weight decay, and validation Micro-F1 early stopping."""
    model.to(device)
    optimizer = Adam(
        model.parameters(),
        lr=config.lr,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    best_micro_f1 = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, float] = {}
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        iterator = tqdm(train_loader, desc=f"[{stage_name}] Epoch {epoch}/{num_epochs}", leave=False, disable=not verbose)
        for batch in iterator:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            weights = batch["sample_weights"].to(device)

            optimizer.zero_grad()
            logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = weighted_bce_with_logits(logits, labels, weights)
            loss.backward()
            optimizer.step()

            bs = input_ids.shape[0]
            running_loss += float(loss.item()) * bs
            seen += bs
            iterator.set_postfix(loss=f"{running_loss / max(seen, 1):.4f}")

        train_loss = running_loss / max(seen, 1)
        val_probs, val_targets, val_loss = predict_dataset(
            model=model,
            dataset=val_dataset,
            batch_size=config.eval_batch_size,
            device=device,
        )
        val_metrics = compute_htc_metrics(
            targets=val_targets,
            probs=val_probs,
            level_sizes=config.level_sizes,
            threshold=config.threshold,
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics,
        }
        history.append(record)

        if verbose:
            print(
                f"[{stage_name}] Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
                f"val_micro_f1={val_metrics['micro_f1'] * 100:.2f}% | "
                f"val_macro_f1={val_metrics['macro_f1'] * 100:.2f}%"
            )

        if val_metrics["micro_f1"] > best_micro_f1:
            best_micro_f1 = val_metrics["micro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if save_checkpoint_path is not None:
                os.makedirs(os.path.dirname(save_checkpoint_path), exist_ok=True)
                torch.save(
                    {
                        "stage": stage_name,
                        "epoch": epoch,
                        "config": config.__dict__,
                        "model_state_dict": best_state,
                        "val_metrics": best_val_metrics,
                    },
                    save_checkpoint_path,
                )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                if verbose:
                    print(
                        f"[{stage_name}] Early stopping at epoch {epoch} "
                        f"(best epoch={best_epoch}, val_micro_f1={best_micro_f1 * 100:.2f}%)."
                    )
                break

    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "history": history,
    }


def run_two_stage_training(
    config: PeerHTCConfig,
    hierarchy: HierarchyGraph,
    train_dataset: HierarchicalTextDataset,
    val_dataset: HierarchicalTextDataset,
    test_dataset: HierarchicalTextDataset,
    output_dir: str = "outputs/peerhtc_run",
    device: Optional[torch.device] = None,
    backbone_factory: Optional[Callable[[], torch.nn.Module]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute Algorithm 1: Warm-up training -> Arank/Aemb & beta_dk -> Second-round training.

    Also natively supports the two ablation modes reported in Section 5.2.3 (Table 3):
      - NA  (config.gcn_mode == 'none' and not config.use_sample_weights): single-stage baseline;
      - OPL (config.gcn_mode != 'none' and not config.use_sample_weights): two-stage peer-GCN without sample weights;
      - Full PeerHTC (config.gcn_mode != 'none' and config.use_sample_weights): full Algorithm 1.
    """
    config.validate()
    set_random_seed(config.seed)
    os.makedirs(output_dir, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reset Stage-1 sample weights to uniform ones (Algorithm 1, Step 1)
    train_dataset.set_sample_weights(torch.ones_like(train_dataset.labels))

    init_adj = (
        initialize_random_adjacency(config.level_sizes, gcn_mode=config.gcn_mode, seed=config.seed)
        if config.gcn_mode != "none"
        else None
    )
    stage1_backbone = backbone_factory() if backbone_factory is not None else None
    stage1_model = PeerHTC(
        config=config,
        hierarchy=hierarchy,
        init_adj=init_adj,
        backbone=stage1_backbone,
    )

    # Single-stage NA ablation shortcut
    if config.gcn_mode == "none" and not config.use_sample_weights:
        na_ckpt = os.path.join(output_dir, "na_best.pt")
        stage1_summary = train_single_stage(
            model=stage1_model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=config,
            num_epochs=config.warmup_epochs,
            device=device,
            stage_name="NA-Baseline",
            save_checkpoint_path=na_ckpt,
            verbose=verbose,
        )
        test_probs, test_targets, _ = predict_dataset(
            stage1_model, test_dataset, config.eval_batch_size, device
        )
        test_metrics = compute_htc_metrics(
            targets=test_targets,
            probs=test_probs,
            level_sizes=config.level_sizes,
            threshold=config.threshold,
        )
        result = {
            "mode": "NA",
            "stage1": stage1_summary,
            "test_metrics": test_metrics,
        }
        with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result

    # Stage 1: Warm-up training (Algorithm 1, Steps 1-2)
    stage1_ckpt = os.path.join(output_dir, "stage1_warmup_best.pt")
    stage1_summary = train_single_stage(
        model=stage1_model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        num_epochs=config.warmup_epochs,
        device=device,
        stage_name="Stage1-Warmup",
        save_checkpoint_path=stage1_ckpt,
        verbose=verbose,
    )

    stage1_test_probs, stage1_test_targets, _ = predict_dataset(
        stage1_model, test_dataset, config.eval_batch_size, device
    )
    stage1_test_metrics = compute_htc_metrics(
        targets=stage1_test_targets,
        probs=stage1_test_probs,
        level_sizes=config.level_sizes,
        threshold=config.threshold,
    )

    # Harvest Stage-1 estimated probabilities and label embeddings H*
    train_probs, train_targets, _ = predict_dataset(
        stage1_model, train_dataset, config.eval_batch_size, device
    )
    with torch.no_grad():
        stage1_model.eval()
        h_star = stage1_model.compute_label_representations().detach().cpu().numpy()

    # Algorithm 1, Step 3: Compute Arank-train, Arank-test, or Aemb
    if config.gcn_mode != "none":
        stage2_adj = build_stage2_adjacency(
            adj_source=config.adj_source,
            gcn_mode=config.gcn_mode,
            level_sizes=config.level_sizes,
            train_probs=train_probs,
            eval_probs=stage1_test_probs,
            label_embeddings=h_star,
        )
        np.save(os.path.join(output_dir, "peer_adjacency.npy"), stage2_adj)
    else:
        stage2_adj = None

    # Algorithm 1, Step 4: Compute label confusion c_kj and sample weights beta_dk
    confusion_matrix = compute_label_confusion(
        true_labels=train_targets,
        pred_probs=train_probs,
        min_threshold=config.confusion_threshold,
    )
    np.save(os.path.join(output_dir, "label_confusion.npy"), confusion_matrix)

    if config.use_sample_weights:
        sample_weights = compute_sample_weights(
            true_labels=train_targets,
            confusion_matrix=confusion_matrix,
            tau=config.tau,
        )
        train_dataset.set_sample_weights(sample_weights)
    else:
        sample_weights = np.ones_like(train_targets, dtype=np.float32)
        train_dataset.set_sample_weights(sample_weights)

    # Stage 2: Re-initialize model with updated peer adjacency and sample weights
    set_random_seed(config.seed + 1)
    stage2_backbone = backbone_factory() if backbone_factory is not None else None
    stage2_model = PeerHTC(
        config=config,
        hierarchy=hierarchy,
        init_adj=stage2_adj,
        backbone=stage2_backbone,
    )

    stage2_ckpt = os.path.join(output_dir, "stage2_final_best.pt")
    stage2_summary = train_single_stage(
        model=stage2_model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        num_epochs=config.second_epochs,
        device=device,
        stage_name="Stage2-PeerHTC" if config.use_sample_weights else "Stage2-OPL",
        save_checkpoint_path=stage2_ckpt,
        verbose=verbose,
    )

    final_test_probs, final_test_targets, _ = predict_dataset(
        stage2_model, test_dataset, config.eval_batch_size, device
    )
    final_test_metrics = compute_htc_metrics(
        targets=final_test_targets,
        probs=final_test_probs,
        level_sizes=config.level_sizes,
        threshold=config.threshold,
    )

    result = {
        "mode": "PeerHTC" if config.use_sample_weights else "OPL",
        "gcn_mode": config.gcn_mode,
        "adj_source": config.adj_source,
        "tau": config.tau if config.use_sample_weights else 0.0,
        "sample_weight_stats": {
            "min": float(sample_weights.min()),
            "mean": float(sample_weights.mean()),
            "max": float(sample_weights.max()),
        },
        "stage1": stage1_summary,
        "stage1_test_metrics": stage1_test_metrics,
        "stage2": stage2_summary,
        "test_metrics": final_test_metrics,
    }
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result

"""Unit and end-to-end integration tests for PeerHTC (ACL 2023)."""

import os
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn

from peerhtc.config import PeerHTCConfig, get_dataset_preset
from peerhtc.confusion import compute_label_confusion, compute_sample_weights
from peerhtc.data import (
    build_hierarchy_from_mask,
    generate_demo_splits,
    load_bundled_bgc_hierarchy,
)
from peerhtc.metrics import compute_htc_metrics
from peerhtc.model import PeerHTC
from peerhtc.relevancy import (
    build_stage2_adjacency,
    compute_embedding_relevancy,
    compute_rank_relevancy,
    normalize_peer_adjacency,
)
from peerhtc.trainer import run_two_stage_training


class DummyBertBackbone(nn.Module):
    """Lightweight BERT-compatible encoder stub for fast deterministic testing."""

    def __init__(self, vocab_size: int = 1000, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        x = torch.tanh(self.proj(self.emb(input_ids)))
        return SimpleNamespace(last_hidden_state=x)


class TestPeerHTC(unittest.TestCase):
    def test_bundled_bgc_taxonomy_matches_paper_table1(self) -> None:
        preset = get_dataset_preset("bgc")
        self.assertEqual(preset.level_sizes, (7, 46, 77, 16))
        self.assertEqual(preset.num_labels, 146)

        hierarchy = load_bundled_bgc_hierarchy()
        self.assertEqual(hierarchy.level_sizes, [7, 46, 77, 16])
        self.assertEqual(hierarchy.num_labels, 146)
        self.assertEqual(hierarchy.parent_to_child.shape, (146, 146))
        # Anti-reflexivity & DAG top-down ordering
        self.assertEqual(float(np.trace(hierarchy.parent_to_child)), 0.0)
        self.assertGreater(float(hierarchy.parent_to_child.sum()), 100.0)

        # Conditional child frequencies sum to 1 for every parent that has children
        for p in range(hierarchy.num_labels):
            if hierarchy.parent_to_child[p].sum() > 0:
                self.assertAlmostEqual(float(hierarchy.child_freq[p].sum()), 1.0, places=5)

    def test_spearman_rank_relevancy_matches_scipy_eq3(self) -> None:
        rng = np.random.default_rng(7)
        probs = rng.uniform(0.0, 1.0, size=(40, 9))
        # Inject ties and a constant column to verify edge-case robustness
        probs[:5, 2] = 0.5
        probs[:, 8] = 0.25

        mat = compute_rank_relevancy(probs)
        self.assertEqual(mat.shape, (9, 9))
        self.assertFalse(np.isnan(mat).any())
        np.testing.assert_allclose(np.diag(mat), np.ones(9), atol=1e-6)

        for k in range(8):
            for j in range(8):
                if k != j:
                    ref = abs(float(spearmanr(probs[:, k], probs[:, j]).statistic))
                    self.assertAlmostEqual(float(mat[k, j]), ref, places=5)
        # Constant column has zero off-diagonal rank correlation
        np.testing.assert_allclose(mat[8, :8], np.zeros(8), atol=1e-6)

    def test_embedding_relevancy_and_row_normalization_eq4(self) -> None:
        rng = np.random.default_rng(11)
        emb = rng.normal(size=(12, 16))
        sim = compute_embedding_relevancy(emb)
        self.assertEqual(sim.shape, (12, 12))

        for k in range(12):
            for j in range(12):
                ref = abs(float(np.dot(emb[k], emb[j]) / (np.linalg.norm(emb[k]) * np.linalg.norm(emb[j]))))
                self.assertAlmostEqual(float(sim[k, j]), ref, places=5)

        adj_whole = normalize_peer_adjacency(sim, level_sizes=[3, 4, 5], gcn_mode="whole_hierarchy")
        np.testing.assert_allclose(np.diag(adj_whole), np.ones(12), atol=1e-6)
        # Off-diagonal row sum = 1 -> total row sum = 2
        np.testing.assert_allclose(adj_whole.sum(axis=1), np.full(12, 2.0), atol=1e-5)

        adj_lvl = normalize_peer_adjacency(sim, level_sizes=[3, 4, 5], gcn_mode="level_wise")
        np.testing.assert_allclose(np.diag(adj_lvl), np.ones(12), atol=1e-6)
        np.testing.assert_allclose(adj_lvl.sum(axis=1), np.full(12, 2.0), atol=1e-5)
        # Cross-level blocks must be strictly zero in level-wise GCN
        self.assertEqual(float(np.abs(adj_lvl[:3, 3:]).sum()), 0.0)
        self.assertEqual(float(np.abs(adj_lvl[3:7, 7:]).sum()), 0.0)

    def test_confusion_and_sample_weights_match_paper_eq5_eq6(self) -> None:
        rng = np.random.default_rng(19)
        m, k = 30, 8
        y = (rng.uniform(size=(m, k)) > 0.65).astype(np.float64)
        p = rng.uniform(0.01, 0.99, size=(m, k))
        tau = 1.2

        c_vec = compute_label_confusion(y, p)
        c_ref = np.zeros((k, k), dtype=np.float64)
        for ki in range(k):
            for ji in range(k):
                if ki == ji:
                    continue
                mask = (y[:, ki] == 1.0) & (y[:, ji] == 0.0)
                if mask.sum() > 0:
                    c_ref[ki, ji] = p[mask, ji].mean()
        np.testing.assert_allclose(c_vec, c_ref, atol=1e-6)

        w_vec = compute_sample_weights(y, c_vec, tau=tau)
        w_ref = np.ones((m, k), dtype=np.float64)
        for d in range(m):
            for ki in range(k):
                if y[d, ki] == 1.0:
                    not_in_ld = y[d] == 0.0
                    w_ref[d, ki] = 1.0 + np.sum(np.exp(tau * c_vec[ki, not_in_ld]) - 1.0)
        np.testing.assert_allclose(w_vec, w_ref, atol=1e-5)
        self.assertTrue(np.all(w_vec >= 1.0))

    def test_dynamic_hierarchy_levels_forward_and_backward(self) -> None:
        # Test 2-level (WOS-like), 3-level (Goods-like), and 4-level (BGC-like) hierarchies
        for level_sizes in ([3, 8], [4, 6, 10], [3, 5, 7, 4]):
            k = sum(level_sizes)
            mask = np.eye(k, dtype=np.float32)
            # Connect consecutive levels
            offset = 0
            for h in range(len(level_sizes) - 1):
                s1, s2 = level_sizes[h], level_sizes[h + 1]
                for c in range(s2):
                    p = c % s1
                    mask[offset + p, offset + s1 + c] = 1.0
                offset += s1
            hier = build_hierarchy_from_mask(level_sizes, mask)

            for gcn_mode in ("whole_hierarchy", "level_wise", "none"):
                cfg = PeerHTCConfig(
                    dataset="bgc",
                    level_sizes=list(level_sizes),
                    encoder_type="bert",
                    label_dim=32,
                    gcn_mode=gcn_mode,
                    seed=123,
                )
                model = PeerHTC(config=cfg, hierarchy=hier, backbone=DummyBertBackbone(vocab_size=500, hidden_size=48))
                x = torch.randint(1, 400, (4, 16))
                x[:, 0] = 101
                x[:, -1] = 102
                logits, probs = model(x)
                self.assertEqual(logits.shape, (4, k))
                self.assertEqual(probs.shape, (4, k))
                self.assertFalse(torch.isnan(probs).any())
                loss = logits.sum()
                loss.backward()
                self.assertIsNotNone(model.label_embeddings.grad)

    def test_end_to_end_two_stage_pipeline_and_ablations(self) -> None:
        level_sizes = [3, 5, 6]
        k = sum(level_sizes)
        mask = np.zeros((k, k), dtype=np.float32)
        for c in range(5):
            mask[c % 3, 3 + c] = 1.0
        for c in range(6):
            mask[3 + (c % 5), 8 + c] = 1.0
        base_hier = build_hierarchy_from_mask(level_sizes, mask)
        train_ds, val_ds, test_ds, hier = generate_demo_splits(
            base_hier, num_train=24, num_val=8, num_test=8, seq_len=16, vocab_size=300, seed=9
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for mode_name, gcn_mode, adj_src, use_w in [
                ("full_rank_train", "whole_hierarchy", "rank_train", True),
                ("opl_level_emb", "level_wise", "emb", False),
                ("opl_rank_test", "whole_hierarchy", "rank_test", False),
                ("na_baseline", "none", "rank_train", False),
            ]:
                cfg = PeerHTCConfig(
                    level_sizes=level_sizes,
                    encoder_type="bert",
                    label_dim=24,
                    gcn_mode=gcn_mode,
                    adj_source=adj_src,
                    use_sample_weights=use_w,
                    batch_size=8,
                    eval_batch_size=8,
                    warmup_epochs=2,
                    second_epochs=2,
                    patience=5,
                    lr=1e-3,
                    seed=5,
                )
                out_sub = os.path.join(tmpdir, mode_name)
                summary = run_two_stage_training(
                    config=cfg,
                    hierarchy=hier,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    test_dataset=test_ds,
                    output_dir=out_sub,
                    device=torch.device("cpu"),
                    backbone_factory=lambda: DummyBertBackbone(vocab_size=400, hidden_size=32),
                    verbose=False,
                )
                self.assertIn("test_metrics", summary)
                self.assertTrue(os.path.isfile(os.path.join(out_sub, "metrics.json")))
                if gcn_mode != "none":
                    self.assertTrue(os.path.isfile(os.path.join(out_sub, "peer_adjacency.npy")))
                    self.assertTrue(os.path.isfile(os.path.join(out_sub, "stage2_final_best.pt")))

        metrics = compute_htc_metrics(
            targets=np.array([[1, 0, 1], [0, 1, 0]]),
            probs=np.array([[0.8, 0.2, 0.9], [0.1, 0.9, 0.1]]),
            level_sizes=[1, 2],
        )
        self.assertAlmostEqual(metrics["micro_f1"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

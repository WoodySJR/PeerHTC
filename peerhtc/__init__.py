"""PeerHTC: Peer-Label Assisted Hierarchical Text Classification (ACL 2023)."""

from .config import DATASET_PRESETS, PeerHTCConfig, get_dataset_preset
from .confusion import compute_label_confusion, compute_sample_weights
from .data import HierarchicalTextDataset, HierarchyGraph, build_hierarchy_from_edges
from .metrics import compute_htc_metrics
from .model import BidirectionalTreeLSTM, PeerGCN, PeerHTC
from .relevancy import (
    build_stage2_adjacency,
    compute_embedding_relevancy,
    compute_rank_relevancy,
    initialize_random_adjacency,
    normalize_peer_adjacency,
)
from .trainer import run_two_stage_training

__all__ = [
    "DATASET_PRESETS",
    "PeerHTCConfig",
    "get_dataset_preset",
    "HierarchyGraph",
    "HierarchicalTextDataset",
    "build_hierarchy_from_edges",
    "BidirectionalTreeLSTM",
    "PeerGCN",
    "PeerHTC",
    "initialize_random_adjacency",
    "compute_rank_relevancy",
    "compute_embedding_relevancy",
    "normalize_peer_adjacency",
    "build_stage2_adjacency",
    "compute_label_confusion",
    "compute_sample_weights",
    "compute_htc_metrics",
    "run_two_stage_training",
]

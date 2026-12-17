"""Dataset presets and hyperparameter configuration for PeerHTC (Section 5.1)."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DatasetPreset:
    """Metadata for standard HTC benchmarks reported in Table 1 of the paper."""

    name: str
    level_sizes: Tuple[int, ...]
    pretrained_model: str
    multi_path: bool
    description: str

    @property
    def num_levels(self) -> int:
        return len(self.level_sizes)

    @property
    def num_labels(self) -> int:
        return sum(self.level_sizes)


DATASET_PRESETS: Dict[str, DatasetPreset] = {
    "bgc": DatasetPreset(
        name="BGC",
        level_sizes=(7, 46, 77, 16),
        pretrained_model="bert-base-uncased",
        multi_path=True,
        description="BlurbGenreCollection (146 categories across 4 levels; English book blurbs)",
    ),
    "wos": DatasetPreset(
        name="WOS",
        level_sizes=(7, 134),
        pretrained_model="bert-base-uncased",
        multi_path=False,
        description="Web-of-Science (141 categories across 2 levels; English paper abstracts)",
    ),
    "goods": DatasetPreset(
        name="Goods",
        level_sizes=(20, 80, 125),
        pretrained_model="bert-base-chinese",
        multi_path=False,
        description="Goods (225 categories across 3 levels; Chinese retailing product titles)",
    ),
}


def get_dataset_preset(name: str) -> DatasetPreset:
    key = name.strip().lower()
    if key not in DATASET_PRESETS:
        valid = ", ".join(sorted(DATASET_PRESETS))
        raise ValueError(f"Unknown dataset preset '{name}'. Available presets: {valid}")
    return DATASET_PRESETS[key]


@dataclass
class PeerHTCConfig:
    """Configuration aligned with Section 4 and Section 5.1 of Song et al. (ACL 2023)."""

    dataset: str = "bgc"
    level_sizes: List[int] = field(default_factory=lambda: [7, 46, 77, 16])
    pretrained_model: str = "bert-base-uncased"
    encoder_type: str = "bert"  # {"bert", "bilstm"}
    vocab_size: int = 30522
    word_embed_dim: int = 300
    lstm_hidden_dim: int = 256

    # Model architecture (Section 4.1 & Section 5.1)
    label_dim: int = 256
    max_length: int = 100
    dropout: float = 0.1
    gcn_mode: str = "whole_hierarchy"  # {"whole_hierarchy", "level_wise", "none"}
    adj_source: str = "rank_train"  # {"rank_train", "rank_test", "emb"}
    trainable_adj: bool = False

    # Sample importance learning (Section 4.2, Eq. 6)
    use_sample_weights: bool = True
    tau: float = 1.2
    confusion_threshold: float = 0.0

    # Optimization & evaluation (Section 5.1)
    lr: float = 1e-5
    betas: Tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-7
    batch_size: int = 64
    eval_batch_size: int = 64
    warmup_epochs: int = 30
    second_epochs: int = 30
    patience: int = 10
    threshold: float = 0.5
    seed: int = 42

    @property
    def num_labels(self) -> int:
        return sum(self.level_sizes)

    @property
    def num_levels(self) -> int:
        return len(self.level_sizes)

    def validate(self) -> None:
        if not self.level_sizes or any(s <= 0 for s in self.level_sizes):
            raise ValueError(f"level_sizes must contain positive integers, got {self.level_sizes}")
        if self.encoder_type not in {"bert", "bilstm"}:
            raise ValueError(f"encoder_type must be 'bert' or 'bilstm', got '{self.encoder_type}'")
        if self.gcn_mode not in {"whole_hierarchy", "level_wise", "none"}:
            raise ValueError(
                f"gcn_mode must be 'whole_hierarchy', 'level_wise', or 'none', got '{self.gcn_mode}'"
            )
        if self.adj_source not in {"rank_train", "rank_test", "emb"}:
            raise ValueError(
                f"adj_source must be 'rank_train', 'rank_test', or 'emb', got '{self.adj_source}'"
            )
        if self.label_dim <= 0:
            raise ValueError(f"label_dim must be positive, got {self.label_dim}")
        if not (0.0 < self.threshold < 1.0):
            raise ValueError(f"threshold must lie in (0, 1), got {self.threshold}")
        if self.tau < 0.0:
            raise ValueError(f"tau must be non-negative, got {self.tau}")

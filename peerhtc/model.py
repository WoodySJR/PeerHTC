"""PeerHTC neural architecture (Section 4.1, Equations 1-2 & Section 4.1.3)."""

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel

from .config import PeerHTCConfig
from .data import HierarchyGraph, get_level_slices
from .relevancy import initialize_random_adjacency


class BidirectionalTreeLSTM(nn.Module):
    """Hierarchy-aware Bidirectional Child-Sum Tree-LSTM structure encoder (Section 4.1.1).

    Computes top-down (H^down) and bottom-up (H^up) hierarchy representations across an
    arbitrary H-level category hierarchy gamma = (C, prec) and concatenates them into
    H^vertical = H^up (+) H^down of shape (K, 2 * d_v).
    """

    def __init__(self, hierarchy: HierarchyGraph, hidden_dim: int) -> None:
        super().__init__()
        self.level_sizes = list(hierarchy.level_sizes)
        self.level_slices = get_level_slices(self.level_sizes)
        self.hidden_dim = hidden_dim

        p2c = torch.as_tensor(hierarchy.parent_to_child, dtype=torch.float32)
        c_freq = torch.as_tensor(hierarchy.child_freq, dtype=torch.float32)
        parent_counts = p2c.sum(dim=0, keepdim=True).clamp(min=1.0)
        parent_norm = p2c / parent_counts

        self.register_buffer("parent_to_child", p2c)
        self.register_buffer("child_freq", c_freq)
        self.register_buffer("parent_norm", parent_norm)

        # Top-down Tree-LSTM parameters
        self.wi_down = nn.Linear(hidden_dim, hidden_dim)
        self.ui_down = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wf_down = nn.Linear(hidden_dim, hidden_dim)
        self.uf_down = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wo_down = nn.Linear(hidden_dim, hidden_dim)
        self.uo_down = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wu_down = nn.Linear(hidden_dim, hidden_dim)
        self.uu_down = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Bottom-up Tree-LSTM parameters
        self.wi_up = nn.Linear(hidden_dim, hidden_dim)
        self.ui_up = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wf_up = nn.Linear(hidden_dim, hidden_dim)
        self.uf_up = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wo_up = nn.Linear(hidden_dim, hidden_dim)
        self.uo_up = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wu_up = nn.Linear(hidden_dim, hidden_dim)
        self.uu_up = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, label_embeddings: torch.Tensor) -> torch.Tensor:
        # 1. Top-down pass (level 1 -> level H)
        h_down_levels: List[torch.Tensor] = []
        c_down_levels: List[torch.Tensor] = []

        for lvl_idx, (start, end) in enumerate(self.level_slices):
            v_curr = label_embeddings[start:end]
            if lvl_idx == 0:
                h_tilde = torch.zeros_like(v_curr)
                forget_cell = torch.zeros_like(v_curr)
            else:
                h_anc = torch.cat(h_down_levels, dim=0)
                c_anc = torch.cat(c_down_levels, dim=0)
                p_norm_block = self.parent_norm[:start, start:end]
                h_tilde = p_norm_block.t() @ h_anc

                p_mask_block = self.parent_to_child[:start, start:end]
                edge_idx = torch.nonzero(p_mask_block > 0, as_tuple=False)
                forget_cell = torch.zeros_like(v_curr)
                if edge_idx.numel() > 0:
                    p_idx = edge_idx[:, 0]
                    c_rel_idx = edge_idx[:, 1]
                    f_gate = torch.sigmoid(
                        self.wf_down(v_curr[c_rel_idx]) + self.uf_down(h_anc[p_idx])
                    )
                    forget_cell.index_add_(0, c_rel_idx, f_gate * c_anc[p_idx])

            i_gate = torch.sigmoid(self.wi_down(v_curr) + self.ui_down(h_tilde))
            o_gate = torch.sigmoid(self.wo_down(v_curr) + self.uo_down(h_tilde))
            u_cell = torch.tanh(self.wu_down(v_curr) + self.uu_down(h_tilde))
            c_curr = i_gate * u_cell + forget_cell
            h_curr = o_gate * torch.tanh(c_curr)

            h_down_levels.append(h_curr)
            c_down_levels.append(c_curr)

        h_down = torch.cat(h_down_levels, dim=0)

        # 2. Bottom-up pass (level H -> level 1)
        num_levels = len(self.level_slices)
        h_up_rev: List[torch.Tensor] = []
        c_up_rev: List[torch.Tensor] = []

        for rev_step, lvl_idx in enumerate(range(num_levels - 1, -1, -1)):
            start, end = self.level_slices[lvl_idx]
            v_curr = label_embeddings[start:end]
            if rev_step == 0:
                h_tilde = torch.zeros_like(v_curr)
                forget_cell = torch.zeros_like(v_curr)
            else:
                h_desc = torch.cat(list(reversed(h_up_rev)), dim=0)
                c_desc = torch.cat(list(reversed(c_up_rev)), dim=0)
                freq_block = self.child_freq[start:end, end:]
                h_tilde = freq_block @ h_desc

                c_mask_block = self.parent_to_child[start:end, end:]
                edge_idx = torch.nonzero(c_mask_block > 0, as_tuple=False)
                forget_cell = torch.zeros_like(v_curr)
                if edge_idx.numel() > 0:
                    p_rel_idx = edge_idx[:, 0]
                    c_desc_idx = edge_idx[:, 1]
                    f_gate = torch.sigmoid(
                        self.wf_up(v_curr[p_rel_idx]) + self.uf_up(h_desc[c_desc_idx])
                    )
                    forget_cell.index_add_(0, p_rel_idx, f_gate * c_desc[c_desc_idx])

            i_gate = torch.sigmoid(self.wi_up(v_curr) + self.ui_up(h_tilde))
            o_gate = torch.sigmoid(self.wo_up(v_curr) + self.uo_up(h_tilde))
            u_cell = torch.tanh(self.wu_up(v_curr) + self.uu_up(h_tilde))
            c_curr = i_gate * u_cell + forget_cell
            h_curr = o_gate * torch.tanh(c_curr)

            h_up_rev.append(h_curr)
            c_up_rev.append(c_curr)

        h_up = torch.cat(list(reversed(h_up_rev)), dim=0)
        return torch.cat([h_up, h_down], dim=-1)


class PeerGCN(nn.Module):
    """Peer-label latent relevancy encoder via level-wise or whole-hierarchy GCN (Eq. 1 & Eq. 2)."""

    def __init__(
        self,
        level_sizes: Sequence[int],
        hidden_dim: int,
        gcn_mode: str = "whole_hierarchy",
        init_adj: Optional[np.ndarray] = None,
        trainable_adj: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if gcn_mode not in {"whole_hierarchy", "level_wise"}:
            raise ValueError(f"PeerGCN requires gcn_mode in {{'whole_hierarchy', 'level_wise'}}, got '{gcn_mode}'")

        self.level_sizes = [int(s) for s in level_sizes]
        self.level_slices = get_level_slices(self.level_sizes)
        self.num_labels = sum(self.level_sizes)
        self.hidden_dim = hidden_dim
        self.gcn_mode = gcn_mode
        self.trainable_adj = trainable_adj

        if init_adj is None:
            init_adj = initialize_random_adjacency(self.level_sizes, gcn_mode=gcn_mode, seed=seed)
        adj_tensor = torch.as_tensor(init_adj, dtype=torch.float32)
        if adj_tensor.shape != (self.num_labels, self.num_labels):
            raise ValueError(
                f"Expected init_adj of shape ({self.num_labels}, {self.num_labels}), got {tuple(adj_tensor.shape)}"
            )

        if trainable_adj:
            self.adj = nn.Parameter(adj_tensor)
        else:
            self.register_buffer("adj", adj_tensor)

        if gcn_mode == "whole_hierarchy":
            self.linear = nn.Linear(hidden_dim, hidden_dim, bias=True)
        else:
            self.level_linears = nn.ModuleList(
                [nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in self.level_sizes]
            )

    def set_adjacency(self, adj_matrix: Union[np.ndarray, torch.Tensor]) -> None:
        adj_tensor = torch.as_tensor(adj_matrix, dtype=torch.float32, device=self.adj.device)
        if adj_tensor.shape != (self.num_labels, self.num_labels):
            raise ValueError(
                f"Expected adjacency shape ({self.num_labels}, {self.num_labels}), got {tuple(adj_tensor.shape)}"
            )
        with torch.no_grad():
            self.adj.copy_(adj_tensor)

    def forward(self, label_embeddings: torch.Tensor) -> torch.Tensor:
        if self.gcn_mode == "whole_hierarchy":
            # Equation (2): H^peer = ReLU(A @ V^T @ W + b)
            return F.relu(self.linear(self.adj @ label_embeddings))

        # Equation (1): H_(h)^peer = ReLU(A_(h) @ V_(h)^T @ W_(h) + b_(h))
        outputs: List[torch.Tensor] = []
        for (start, end), proj in zip(self.level_slices, self.level_linears):
            a_block = self.adj[start:end, start:end]
            v_block = label_embeddings[start:end]
            outputs.append(F.relu(proj(a_block @ v_block)))
        return torch.cat(outputs, dim=0)


class BiLSTMTextEncoder(nn.Module):
    """Single-layer bidirectional LSTM text encoder fallback/baseline (Section 5.1)."""

    def __init__(self, vocab_size: int, embed_dim: int = 300, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = 2 * hidden_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        emb = self.dropout(self.embedding(input_ids))
        seq_out, _ = self.lstm(emb)
        return seq_out


class PeerHTC(nn.Module):
    """Peer-Label Assisted Hierarchical Text Classification model (Song et al., ACL 2023)."""

    def __init__(
        self,
        config: PeerHTCConfig,
        hierarchy: HierarchyGraph,
        init_adj: Optional[np.ndarray] = None,
        backbone: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        config.validate()
        if hierarchy.num_labels != config.num_labels:
            raise ValueError(
                f"Hierarchy has {hierarchy.num_labels} labels, but config expects {config.num_labels}"
            )

        self.config = config
        self.num_labels = config.num_labels
        self.label_dim = config.label_dim
        self.gcn_mode = config.gcn_mode

        # Initial trainable label embeddings V (K, d_v)
        self.label_embeddings = nn.Parameter(torch.empty(self.num_labels, self.label_dim))

        # Parent-child structure encoder (Tree-LSTM) -> H^vertical (K, 2 * d_v)
        self.structure_encoder = BidirectionalTreeLSTM(hierarchy=hierarchy, hidden_dim=self.label_dim)

        # Peer-label GCN encoder -> H^peer (K, d_v) (omitted in 'NA' ablation when gcn_mode == 'none')
        if self.gcn_mode != "none":
            self.peer_gcn: Optional[PeerGCN] = PeerGCN(
                level_sizes=config.level_sizes,
                hidden_dim=self.label_dim,
                gcn_mode=self.gcn_mode,
                init_adj=init_adj,
                trainable_adj=config.trainable_adj,
                seed=config.seed,
            )
            fusion_in_dim = 3 * self.label_dim
        else:
            self.peer_gcn = None
            fusion_in_dim = 2 * self.label_dim

        # Label representation fusion: H* = ReLU(W* (H^vertical (+) H^peer) + b*)
        self.label_fusion = nn.Linear(fusion_in_dim, self.label_dim)

        # Document text encoder (BERT by default, Section 5.1)
        if backbone is not None:
            self.text_encoder = backbone
            text_out_dim = int(getattr(backbone, "out_dim", getattr(getattr(backbone, "config", None), "hidden_size", 768)))
        elif config.encoder_type == "bert":
            self.text_encoder = AutoModel.from_pretrained(config.pretrained_model)
            text_out_dim = int(self.text_encoder.config.hidden_size)
        else:
            self.text_encoder = BiLSTMTextEncoder(
                vocab_size=config.vocab_size,
                embed_dim=config.word_embed_dim,
                hidden_dim=config.lstm_hidden_dim,
                dropout=config.dropout,
            )
            text_out_dim = self.text_encoder.out_dim

        self.text_projection = nn.Linear(text_out_dim, self.label_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(self.num_labels * self.label_dim, self.num_labels)

        self._init_non_pretrained_weights()

    def _init_non_pretrained_weights(self) -> None:
        """Apply Xavier uniform initialization to newly added HTC parameters (Section 5.1)."""
        nn.init.xavier_uniform_(self.label_embeddings)

        modules_to_init: List[nn.Module] = [
            self.structure_encoder,
            self.label_fusion,
            self.text_projection,
            self.classifier,
        ]
        if self.peer_gcn is not None:
            modules_to_init.append(self.peer_gcn)
        if self.config.encoder_type == "bilstm" and isinstance(self.text_encoder, BiLSTMTextEncoder):
            modules_to_init.append(self.text_encoder)

        for mod in modules_to_init:
            for name, param in mod.named_parameters():
                if name.endswith("adj"):
                    continue
                if param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                elif param.dim() == 1:
                    nn.init.zeros_(param)
        if isinstance(self.text_encoder, BiLSTMTextEncoder):
            with torch.no_grad():
                self.text_encoder.embedding.weight[0].zero_()

    def set_peer_adjacency(self, adj_matrix: Union[np.ndarray, torch.Tensor]) -> None:
        if self.peer_gcn is None:
            raise RuntimeError("Cannot set peer adjacency when gcn_mode='none' (NA ablation).")
        self.peer_gcn.set_adjacency(adj_matrix)

    def compute_label_representations(self) -> torch.Tensor:
        """Compute final hierarchy- and peer-aware label embeddings H* of shape (K, d_v)."""
        h_vertical = self.structure_encoder(self.label_embeddings)
        if self.peer_gcn is not None:
            h_peer = self.peer_gcn(self.label_embeddings)
            h_concat = torch.cat([h_vertical, h_peer], dim=-1)
        else:
            h_concat = h_vertical
        return F.relu(self.label_fusion(h_concat))

    def _encode_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.text_encoder, BiLSTMTextEncoder):
            hidden = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return self.dropout(torch.tanh(self.text_projection(hidden)))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits, probabilities) of shape (batch_size, K)."""
        if attention_mask is None:
            attention_mask = (input_ids > 0).long()

        word_repr = self._encode_tokens(input_ids, attention_mask)  # (B, N_d, d_v)
        h_star = self.compute_label_representations()  # (K, d_v)

        # Section 4.1.3: Multi-label attention alpha_kn = softmax_n(s_dn^T h_k)
        att_scores = torch.einsum("bnd,kd->bkn", word_repr, h_star)  # (B, K, N_d)

        valid_tokens = attention_mask.bool()
        if self.config.encoder_type == "bert":
            content_tokens = valid_tokens & (input_ids != 101) & (input_ids != 102)
            has_content = content_tokens.any(dim=1, keepdim=True)
            valid_tokens = torch.where(has_content, content_tokens, valid_tokens)

        # Ensure every sample has at least one unmasked position to prevent softmax NaNs
        row_has_any = valid_tokens.any(dim=1, keepdim=True)
        if not bool(row_has_any.all()):
            fallback = torch.zeros_like(valid_tokens)
            fallback[:, 0] = True
            valid_tokens = torch.where(row_has_any, valid_tokens, fallback)

        att_scores = att_scores.masked_fill(~valid_tokens.unsqueeze(1), -1e9)
        att_weights = torch.softmax(att_scores, dim=-1)  # (B, K, N_d)

        # Label-wise text features u_k^(d) = sum_n alpha_kn s_dn
        label_features = torch.bmm(att_weights, word_repr)  # (B, K, d_v)
        flat_features = self.dropout(label_features.reshape(input_ids.shape[0], -1))
        logits = self.classifier(flat_features)
        probs = torch.sigmoid(logits)
        return logits, probs

# PeerHTC: Peer-Label Assisted Hierarchical Text Classification

[![Conference](https://img.shields.io/badge/ACL-2023-1f6feb.svg)](https://aclanthology.org/2023.acl-long.207/)
[![DOI](https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2023.acl--long.207-8c1b13.svg)](https://doi.org/10.18653/v1/2023.acl-long.207)
[![Framework](https://img.shields.io/badge/PyTorch-%3E%3D1.12-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official PyTorch & HuggingFace Transformers implementation of the **ACL 2023** paper:

> **Peer-Label Assisted Hierarchical Text Classification**  
> Junru Song, Feifei Wang\*, Yang Yang  
> *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 3747–3758, 2023*  
> [[ACL Anthology]](https://aclanthology.org/2023.acl-long.207/) [[PDF]](https://aclanthology.org/2023.acl-long.207.pdf) [[BibTeX]](CITATION.bib)

---

## Overview

<p align="center">
  <img src="assets/architecture.png" alt="PeerHTC Two-Stage Architecture" width="76%"/>
</p>

> **Figure 1 (Paper Fig. 1):** Overall architecture of **PeerHTC**. In **Stage 1 (Warm-up Training)**, a Bidirectional Tree-LSTM structure encoder and a randomly initialized peer-label GCN jointly encode parent–child hierarchy structure and peer-label representations, from which warm-up predicted probabilities and label embeddings $H^*$ are harvested to estimate **latent peer relevancy** ($A^{\text{rank}}$ / $A^{\text{emb}}$) and **label confusion** ($c_{kj}$). In **Stage 2 (Second-round Training)**, the GCN adjacency matrix is re-initialized with the learned peer relevancy structure and training documents are weighted via **Sample Importance Learning** ($\beta_{dk}$) for final hierarchical classification.

Existing hierarchical text classification (HTC) methods primarily model explicit parent–child edges in the taxonomy while overlooking **latent semantic relevancy among peer labels** at the same or across hierarchical branches (e.g., *"World History"* under *"History"* and *"Travel: Asia"* under *"Travel"* in BGC). **PeerHTC** captures and regulates this peer effect through three tightly coupled mechanisms:

1. **Peer-Aware & Hierarchy-Aware Label Encoding (Section 4.1.1, Eqs. 1–2)**: Combines a Bidirectional Tree-LSTM over the explicit taxonomy ($H^{\updownarrow} = H^{\uparrow} \oplus H^{\downarrow}$) with a **level-wise** or **whole-hierarchy** Graph Convolutional Network ($H^{\leftrightarrow}$) to reinforce feature sharing across related peer labels via multi-label attention:
   $$H^* = \operatorname{ReLU}\!\left(W^* \cdot \left(H^{\updownarrow} \oplus H^{\leftrightarrow}\right)\right)$$
2. **Data-Driven Peer Adjacency Discovery (Section 4.1.2, Eqs. 3–4)**: Estimates the latent peer relevancy matrix $A$ from Stage-1 soft predictions using either the non-parametric **Spearman Rank Correlation Coefficient** ($A^{\text{rank-train}}$, $A^{\text{rank-test}}$) or **label-embedding cosine similarity** ($A^{\text{emb}}$), with row-wise off-diagonal normalization and unit self-loops.
3. **Label Confusion & Sample Importance Learning (Section 4.2, Eqs. 5–6)**: Quantifies asymmetric confusion $c_{kj} = \frac{1}{|D_{kj}|}\sum_{d \in D_{kj}} p_{dj}$ over documents with $k \in \mathcal{L}(d), j \notin \mathcal{L}(d)$, and assigns document–label importance weights to counteract over-smoothing between confusable categories:
   $$\beta_{dk} = 1 + \sum_{j \notin \mathcal{L}(d)} \left\{\exp(\tau c_{kj}) - 1\right\} \quad \text{for } k \in \mathcal{L}(d), \qquad \beta_{dk} = 1 \quad \text{for } k \notin \mathcal{L}(d)$$

---

## Experimental Highlights

### 1. Empirical Evidence of Peer-Label Relevancy

<p align="center">
  <img src="assets/peer_adjacency.png" alt="First-level peer adjacency matrices on BGC and WOS" width="68%"/>
</p>

> **Figure 2 (Paper Fig. 2):** Learned peer-label adjacency matrices ($A^{\text{rank-train}}$) among first-level categories on **(a) BGC** and **(b) WOS**, revealing strong off-diagonal semantic affinity between peer categories such as *"Classics"* and *"Poetry"* in BGC and *"Mechanical Aerospace Engineering (MAE)"* and *"Civil Engineering"* in WOS.

**Table 1: Benchmark dataset statistics** (70% train / 15% validation / 15% test split; Paper Table 1):

| Statistic | BGC | WOS | Goods |
| :--- | :---: | :---: | :---: |
| Total categories ($K$) | 146 | 141 | 225 |
| Categories per level | 7 / 46 / 77 / 16 | 7 / 134 | 20 / 80 / 125 |
| Hierarchical levels ($H$) | 4 | 2 | 3 |
| Avg. categories per instance | 3.01 (multi-path) | 2.00 (single-path) | 3.00 (single-path) |
| Avg. tokens per instance | 157.5 | 250.0 | 12.9 |
| Train / Val / Test instances | 64,324 / 13,784 / 13,784 | 32,889 / 7,048 / 7,048 | 10,478 / 2,245 / 2,246 |

---

### 2. Main Comparison Results

**Table 2: Classification performance (%) across three HTC benchmarks** (`F1(c)` = Micro-F1, `F1(a)` = Macro-F1; Paper Table 2):

| Category | Model | BGC `F1(c)` | BGC `F1(a)` | WOS `F1(c)` | WOS `F1(a)` | Goods `F1(c)` | Goods `F1(a)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Naive* | LSTM | 48.08 | 26.49 | 49.23 | 33.80 | 88.29 | 75.91 |
| *Naive* | TextRCNN | 58.76 | 38.46 | 68.75 | 60.14 | 89.50 | 77.95 |
| *Naive* | BERT | 68.19 | 48.12 | 66.47 | 58.29 | 91.29 | 79.59 |
| *HTC* | HMCN | 63.77 | 43.02 | 70.31 | 61.62 | 89.24 | 77.73 |
| *HTC* | HARNN | 63.92 | 43.31 | 70.46 | 62.10 | 87.68 | 75.21 |
| *HTC* | HiAGM-LA | 67.62 | 48.65 | 72.44 | 63.21 | 89.87 | 78.27 |
| *HTC* | HTCInfoMax | 68.48 | 48.02 | 73.90 | 64.49 | 88.98 | 78.29 |
| *HTC + BERT* | HMCN (BERT) | 76.46 | 61.72 | 73.13 | 64.97 | 91.21 | 80.31 |
| *HTC + BERT* | HARNN (BERT) | 75.92 | 59.98 | 72.60 | 65.45 | 91.89 | 81.06 |
| *HTC + BERT* | HiAGM-LA (BERT) | 76.35 | 62.09 | 73.22 | 65.48 | 91.43 | 80.91 |
| *HTC + BERT* | HTCInfoMax (BERT) | 76.66 | 61.11 | 73.54 | 65.08 | **92.79** | **82.41** |
| **Ours** | **PeerHTC** | **77.47** | **63.54** | **74.24** | **67.38** | 92.61 | 82.10 |

---

### 3. Ablation Study on Peer Adjacency Strategies & Sample Importance Learning

**Table 3: Ablation study (%) across GCN strategies, adjacency initializations, and sample weighting** (`NA` = without peer GCN or sample weights; `OPL` = Only Peer Labels without sample weights; Paper Table 3):

| Variant | GCN Strategy | Adjacency $A$ | BGC `F1(c)` | BGC `F1(a)` | WOS `F1(c)` | WOS `F1(a)` | Goods `F1(c)` | Goods `F1(a)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NA` | — | — | 76.35 | 62.09 | 73.22 | 65.48 | 91.43 | 80.91 |
| `OPL` | Whole-hierarchy | $A^{\text{rank-train}}$ | 77.18 | 63.23 | 74.24 | 66.12 | 92.02 | 81.65 |
| `OPL` | Whole-hierarchy | $A^{\text{rank-test}}$ | 76.98 | 62.74 | 73.55 | 65.91 | 92.21 | **82.51** |
| `OPL` | Whole-hierarchy | $A^{\text{emb}}$ | 76.99 | 62.75 | 73.05 | 66.04 | 92.33 | 81.84 |
| `OPL` | Level-wise | $A^{\text{rank-train}}$ | 77.06 | 62.81 | 73.72 | 66.84 | 92.14 | 81.72 |
| `OPL` | Level-wise | $A^{\text{rank-test}}$ | 76.62 | 62.57 | 73.54 | 66.97 | 92.19 | 82.03 |
| `OPL` | Level-wise | $A^{\text{emb}}$ | 77.09 | 62.71 | 73.99 | 66.59 | 92.22 | 81.95 |
| **PeerHTC** | **Best + Sample Weights** | $\beta_{dk}$ ($\tau = 1.2$) | **77.47** | **63.54** | **74.24** | **67.38** | **92.61** | 82.10 |

---

## Repository Structure

```text
PeerHTC/
├── main.py                       # Unified CLI for Algorithm 1 two-stage training & Table 3 ablations
├── preprocess.py                 # Raw BGC / WOS / Goods preprocessor (70/15/15 split & BERT tokenization)
├── evaluate.py                   # Checkpoint evaluation & peer adjacency heatmap plotter (Fig. 2)
├── peerhtc/
│   ├── config.py                 # Dataset presets (BGC, WOS, Goods) & Section 5.1 default hyperparameters
│   ├── data.py                   # HierarchyGraph (DAG/tree), conditional child frequencies & dataset loaders
│   ├── model.py                  # Dynamic H-level Bidirectional Tree-LSTM, PeerGCN (Eqs. 1-2) & Multi-Label Attention
│   ├── relevancy.py              # Vectorized Spearman rank (Eq. 3) & cosine (Eq. 4) peer adjacency builders
│   ├── confusion.py              # Vectorized label confusion c_kj (Eq. 5) & sample weights beta_dk (Eq. 6)
│   ├── metrics.py                # Overall and per-level Micro-F1, Macro-F1 & Exact-Match Accuracy
│   └── trainer.py                # Two-stage warm-up + weighted second-round trainer (Algorithm 1)
├── data/bgc/                     # Bundled 4-level BGC taxonomy (146 categories) & parent-child hierarchy.txt
├── assets/                       # Paper architecture & peer-adjacency figures
├── tests/                        # Unit & end-to-end two-stage integration test suite
├── requirements.txt              # Python package dependencies
├── CITATION.bib                  # Official ACL 2023 BibTeX entry
└── LICENSE                       # MIT License
```

---

## Installation

```bash
git clone https://github.com/WoodySJR/PeerHTC.git
cd PeerHTC

conda create -n peerhtc python=3.10 -y
conda activate peerhtc
pip install -r requirements.txt
```

---

## Data Preparation

### 1. Quick End-to-End Smoke Verification (No External Download Required)

Using the bundled 146-category 4-level BGC taxonomy (`data/bgc/labels.json` & `data/bgc/hierarchy.txt`), you can verify the complete Algorithm 1 two-stage training and evaluation loop immediately:

```bash
python main.py --demo --warmup-epochs 3 --second-epochs 3 --output-dir outputs/demo_bgc
```

### 2. Preprocessing Benchmark Datasets (Section 5.1)

- **BlurbGenreCollection (BGC)**: Obtain the official raw files from [Universität Hamburg Language Technology](https://www.inf.uni-hamburg.de/en/inst/ab/lt/resources/data/blurb-genre-collection.html), then run:

  ```bash
  python preprocess.py \
      --dataset bgc \
      --format bgc \
      --input-file /path/to/BlurbGenreCollection_EN_all.txt \
      --labels-json data/bgc/labels.json \
      --hierarchy-file data/bgc/hierarchy.txt \
      --max-length 100 \
      --output-dir data/bgc_processed
  ```

- **Web-of-Science (WOS) / Goods / Custom Hierarchies**: Format documents as JSONL lines `{"text": "...", "levels": [["CS"], ["NLP"]]}` and run:

  ```bash
  # English WOS (2 levels: 7 / 134, bert-base-uncased)
  python preprocess.py --dataset wos --format jsonl --input-file /path/to/wos.jsonl --output-dir data/wos_processed

  # Chinese Goods (3 levels: 20 / 80 / 125, bert-base-chinese)
  python preprocess.py --dataset goods --format jsonl --input-file /path/to/goods.jsonl --output-dir data/goods_processed
  ```

---

## Running Experiments

### 1. Full Two-Stage PeerHTC Training (Section 4.3, Algorithm 1)

All default hyperparameters match **Section 5.1** (`label_dim=256`, `max_length=100`, `lr=1e-5`, `betas=(0.9, 0.999)`, `weight_decay=1e-7`, `dropout=0.1`, `batch_size=64`, `threshold=0.5`, `tau=1.2`):

```bash
# BGC (whole-hierarchy GCN + Arank-train + sample importance weights)
python main.py \
    --dataset bgc \
    --data-dir data/bgc_processed \
    --gcn-mode whole_hierarchy \
    --adj-source rank_train \
    --tau 1.2 \
    --output-dir outputs/bgc_peerhtc

# WOS (level-wise GCN + Arank-train + sample importance weights)
python main.py \
    --dataset wos \
    --data-dir data/wos_processed \
    --gcn-mode level_wise \
    --adj-source rank_train \
    --tau 1.2 \
    --output-dir outputs/wos_peerhtc

# Goods (Chinese BERT backbone)
python main.py \
    --dataset goods \
    --data-dir data/goods_processed \
    --gcn-mode whole_hierarchy \
    --adj-source emb \
    --tau 1.2 \
    --output-dir outputs/goods_peerhtc
```

### 2. Reproducing All Ablation Variants (Section 5.2.3, Table 3)

```bash
# NA: Hierarchy-aware Tree-LSTM baseline without peer GCN or sample weights
python main.py --dataset bgc --data-dir data/bgc_processed --ablation na --output-dir outputs/bgc_na

# OPL (Only Peer Labels): 2 x 3 = 6 peer adjacency choices without sample importance weights
python main.py --dataset bgc --data-dir data/bgc_processed --ablation opl --gcn-mode whole_hierarchy --adj-source rank_train
python main.py --dataset bgc --data-dir data/bgc_processed --ablation opl --gcn-mode whole_hierarchy --adj-source rank_test
python main.py --dataset bgc --data-dir data/bgc_processed --ablation opl --gcn-mode whole_hierarchy --adj-source emb
python main.py --dataset bgc --data-dir data/bgc_processed --ablation opl --gcn-mode level_wise      --adj-source rank_train
python main.py --dataset bgc --data-dir data/bgc_processed --ablation opl --gcn-mode level_wise      --adj-source rank_test
python main.py --dataset bgc --data-dir data/bgc_processed --ablation opl --gcn-mode level_wise      --adj-source emb
```

### 3. Checkpoint Evaluation & Peer Adjacency Visualization (Figure 2)

```bash
python evaluate.py \
    --checkpoint outputs/bgc_peerhtc/stage2_final_best.pt \
    --dataset bgc \
    --data-dir data/bgc_processed \
    --adjacency-npy outputs/bgc_peerhtc/peer_adjacency.npy \
    --plot-level 1 \
    --plot-out outputs/bgc_peerhtc/level1_adjacency.png
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you find **PeerHTC** useful in your research, please cite our ACL 2023 paper:

```bibtex
@inproceedings{song-etal-2023-peer,
  title     = {Peer-Label Assisted Hierarchical Text Classification},
  author    = {Song, Junru and Wang, Feifei and Yang, Yang},
  booktitle = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  month     = jul,
  year      = {2023},
  address   = {Toronto, Canada},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.acl-long.207/},
  doi       = {10.18653/v1/2023.acl-long.207},
  pages     = {3747--3758}
}
```

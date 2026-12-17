#!/usr/bin/env python3
"""Preprocess raw HTC datasets (BGC XML/txt or WOS/Goods/custom JSONL) into tokenized tensors."""

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from peerhtc.config import DATASET_PRESETS


def parse_bgc_raw_file(path: str) -> List[Dict[str, object]]:
    """Parse an official BlurbGenreCollection_EN_*.txt file with <title>, <body>, and <d0>..<d3>."""
    re_title = re.compile(r"<title>(.*?)</title>")
    re_body = re.compile(r"<body>(.*?)</body>")
    re_levels = [re.compile(rf"<d{lvl}>(.*?)</d{lvl}>") for lvl in range(4)]

    records: List[Dict[str, object]] = []
    curr_title = ""
    curr_body = ""

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        m_title = re_title.search(line)
        if m_title:
            curr_title = m_title.group(1).strip()
        m_body = re_body.search(line)
        if m_body:
            curr_body = m_body.group(1).strip()
        if line.strip() == "<topics>" and i + 1 < len(lines):
            topic_line = lines[i + 1]
            per_level = [rx.findall(topic_line) for rx in re_levels]
            text = f"{curr_title} {curr_body}".strip()
            if text and any(per_level):
                records.append({"text": text, "levels": per_level})
            curr_title = ""
            curr_body = ""
            i += 1
        i += 1
    return records


def parse_jsonl_file(path: str, num_levels: Optional[int] = None) -> List[Dict[str, object]]:
    """Parse JSONL records of the form {'text': '...', 'levels': [[...], [...]]}."""
    records: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj["text"]).strip()
            if "levels" in obj:
                levels = [list(x) for x in obj["levels"]]
            else:
                if num_levels is None:
                    lvl_keys = sorted([k for k in obj if k.startswith("level_")])
                    levels = [[obj[k]] if isinstance(obj[k], str) else list(obj[k]) for k in lvl_keys]
                else:
                    levels = [
                        [obj[f"level_{h + 1}"]]
                        if isinstance(obj[f"level_{h + 1}"], str)
                        else list(obj.get(f"level_{h + 1}", []))
                        for h in range(num_levels)
                    ]
            records.append({"text": text, "levels": levels})
    return records


def build_taxonomy_from_records(
    records: Sequence[Dict[str, object]],
    existing_labels_json: Optional[str] = None,
) -> Tuple[List[List[str]], Dict[str, int]]:
    """Build or load level-ordered category vocabularies and flat index map."""
    if existing_labels_json and os.path.isfile(existing_labels_json):
        with open(existing_labels_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        num_levels = int(meta["num_levels"])
        level_labels = [list(meta["levels"][f"level_{h + 1}"]) for h in range(num_levels)]
    else:
        num_levels = max(len(r["levels"]) for r in records)
        seen = [set() for _ in range(num_levels)]
        level_labels = [[] for _ in range(num_levels)]
        for rec in records:
            for h, names in enumerate(rec["levels"]):
                for name in names:
                    clean = str(name).strip()
                    if clean and clean not in seen[h]:
                        seen[h].add(clean)
                        level_labels[h].append(clean)

    label_to_idx: Dict[str, int] = {}
    offset = 0
    for lvl in level_labels:
        for name in lvl:
            label_to_idx[name] = offset
            offset += 1
    return level_labels, label_to_idx


def encode_split(
    records: Sequence[Dict[str, object]],
    tokenizer,
    label_to_idx: Dict[str, int],
    max_length: int = 100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize texts (truncated to max_length tokens + [CLS]/[SEP], Section 5.1) and multi-hot labels."""
    num_labels = len(label_to_idx)
    texts = [str(r["text"]) for r in records]

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].long()

    labels = torch.zeros((len(records), num_labels), dtype=torch.float32)
    for idx, rec in enumerate(records):
        for lvl_names in rec["levels"]:
            for name in lvl_names:
                clean = str(name).strip()
                if clean in label_to_idx:
                    labels[idx, label_to_idx[clean]] = 1.0

    return input_ids, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw HTC data for PeerHTC.")
    parser.add_argument("--dataset", type=str, default="bgc", choices=sorted(list(DATASET_PRESETS) + ["custom"]))
    parser.add_argument("--format", type=str, default="bgc", choices=["bgc", "jsonl"])
    parser.add_argument("--input-file", type=str, default=None, help="Single raw dataset file to split 70/15/15.")
    parser.add_argument("--train-file", type=str, default=None, help="Explicit raw training split file.")
    parser.add_argument("--val-file", type=str, default=None, help="Explicit raw validation split file.")
    parser.add_argument("--test-file", type=str, default=None, help="Explicit raw test split file.")
    parser.add_argument("--hierarchy-file", type=str, default=None, help="Path to parent\\tchild hierarchy.txt.")
    parser.add_argument("--labels-json", type=str, default=None, help="Optional existing labels.json taxonomy.")
    parser.add_argument("--pretrained-model", type=str, default=None, help="HuggingFace tokenizer name or path.")
    parser.add_argument("--max-length", type=int, default=100, help="Maximum token sequence length (Section 5.1).")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write processed .pt tensors.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pretrained = args.pretrained_model
    if pretrained is None:
        pretrained = DATASET_PRESETS[args.dataset].pretrained_model if args.dataset in DATASET_PRESETS else "bert-base-uncased"

    parse_fn = parse_bgc_raw_file if args.format == "bgc" else parse_jsonl_file

    if args.train_file and args.val_file and args.test_file:
        train_records = parse_fn(args.train_file)
        val_records = parse_fn(args.val_file)
        test_records = parse_fn(args.test_file)
        all_records = train_records + val_records + test_records
    elif args.input_file:
        all_records = parse_fn(args.input_file)
        # 70% train / 15% validation / 15% test split (Section 5.1)
        train_records, temp_records = train_test_split(all_records, test_size=0.30, random_state=args.seed)
        val_records, test_records = train_test_split(temp_records, test_size=0.50, random_state=args.seed)
    else:
        raise ValueError("Provide either --input-file or all three of (--train-file, --val-file, --test-file).")

    level_labels, label_to_idx = build_taxonomy_from_records(all_records, existing_labels_json=args.labels_json)
    os.makedirs(args.output_dir, exist_ok=True)

    labels_meta = {
        "dataset": args.dataset.upper(),
        "num_levels": len(level_labels),
        "level_sizes": [len(lvl) for lvl in level_labels],
        "num_labels": len(label_to_idx),
        "levels": {f"level_{i + 1}": level_labels[i] for i in range(len(level_labels))},
    }
    with open(os.path.join(args.output_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels_meta, f, indent=2, ensure_ascii=False)

    if args.hierarchy_file and os.path.isfile(args.hierarchy_file):
        with open(args.hierarchy_file, "r", encoding="utf-8") as src, open(
            os.path.join(args.output_dir, "hierarchy.txt"), "w", encoding="utf-8"
        ) as dst:
            dst.write(src.read())
    else:
        # Infer observed parent-child edges between adjacent levels from co-occurring path annotations
        edges = set()
        for rec in all_records:
            lvls = rec["levels"]
            for h in range(len(lvls) - 1):
                for p in lvls[h]:
                    for c in lvls[h + 1]:
                        edges.add((str(p).strip(), str(c).strip()))
        with open(os.path.join(args.output_dir, "hierarchy.txt"), "w", encoding="utf-8") as dst:
            for p, c in sorted(edges):
                dst.write(f"{p}\t{c}\n")

    print(f"Loading tokenizer '{pretrained}'...")
    tokenizer = AutoTokenizer.from_pretrained(pretrained)

    for split_name, split_records in tqdm(
        [("train", train_records), ("val", val_records), ("test", test_records)],
        desc="Tokenizing splits",
    ):
        x, y = encode_split(split_records, tokenizer, label_to_idx, max_length=args.max_length)
        torch.save(x, os.path.join(args.output_dir, f"{split_name}_x.pt"))
        torch.save(y, os.path.join(args.output_dir, f"{split_name}_y.pt"))
        print(f"Saved {split_name}: X={tuple(x.shape)}, Y={tuple(y.shape)}")


if __name__ == "__main__":
    main()

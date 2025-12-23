#!/usr/bin/env python3
"""
Merge minival and train datasets into a single evaluation dataset
"""
import json
import gzip
import sys

def load_dataset(path):
    """Load a gzipped JSON dataset"""
    with gzip.open(path, 'rt') as f:
        return json.load(f)

def save_dataset(data, path):
    """Save a gzipped JSON dataset"""
    with gzip.open(path, 'wt') as f:
        json.dump(data, f)

if __name__ == "__main__":
    minival_path = "/home/husrcf/Code/P3/data/datasets/pointnav/social-hm3d/minival/minival.json.gz"
    train_path = "/home/husrcf/Code/P3/data/datasets/pointnav/social-hm3d/train/train.json.gz"
    output_path = "/home/husrcf/Code/P3/data/datasets/pointnav/social-hm3d/eval_full.json.gz"

    print(f"Loading minival from {minival_path}...")
    minival_data = load_dataset(minival_path)

    print(f"Loading train from {train_path}...")
    train_data = load_dataset(train_path)

    # Merge episodes
    print(f"Minival episodes: {len(minival_data.get('episodes', []))}")
    print(f"Train episodes: {len(train_data.get('episodes', []))}")

    # Combine episodes from both datasets
    merged_data = train_data.copy()
    merged_data['episodes'] = train_data.get('episodes', []) + minival_data.get('episodes', [])

    print(f"Total merged episodes: {len(merged_data['episodes'])}")

    print(f"Saving merged dataset to {output_path}...")
    save_dataset(merged_data, output_path)

    print("✅ Done! Merged dataset saved.")
    print(f"\nUse this in your config:")
    print(f"  data_path: {output_path}")

#!/usr/bin/env python3
"""
Merge all episodes from minival and train content directories into a single dataset
"""
import json
import gzip
import os

def load_episodes_from_content(content_dir):
    """Load all episodes from a content directory"""
    episodes = []
    files = sorted([f for f in os.listdir(content_dir) if f.endswith('.json.gz')])

    for filename in files:
        filepath = os.path.join(content_dir, filename)
        try:
            with gzip.open(filepath, 'rt') as f:
                data = json.load(f)
                if 'episodes' in data and len(data['episodes']) > 0:
                    episodes.extend(data['episodes'])
        except Exception as e:
            print(f"Warning: Failed to load {filename}: {e}")

    return episodes

if __name__ == "__main__":
    # Paths
    minival_content = "/home/husrcf/Code/P3/data/datasets/pointnav/social-hm3d/minival/content"
    train_content = "/home/husrcf/Code/P3/data/datasets/pointnav/social-hm3d/train/content_back"
    output_path = "/home/husrcf/Code/P3/data/datasets/pointnav/social-hm3d/eval_full.json.gz"

    print("Loading episodes from minival content...")
    minival_episodes = load_episodes_from_content(minival_content)
    print(f"  Found {len(minival_episodes)} episodes")

    print("Loading episodes from train content_back...")
    train_episodes = load_episodes_from_content(train_content)
    print(f"  Found {len(train_episodes)} episodes")

    # Merge all episodes
    all_episodes = minival_episodes + train_episodes
    print(f"\nTotal episodes: {len(all_episodes)}")

    # Create dataset structure
    dataset = {"episodes": all_episodes}

    # Save merged dataset
    print(f"\nSaving merged dataset to {output_path}...")
    with gzip.open(output_path, 'wt') as f:
        json.dump(dataset, f)

    print("✅ Done! Merged evaluation dataset created.")
    print(f"\nDataset statistics:")
    print(f"  Minival: {len(minival_episodes)} episodes")
    print(f"  Train: {len(train_episodes)} episodes")
    print(f"  Total: {len(all_episodes)} episodes")
    print(f"\nUse this in config:")
    print(f"  data_path: data/datasets/pointnav/social-hm3d/eval_full.json.gz")

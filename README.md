# DSNavi - Dual-Stream Social Navigation

A deep reinforcement learning framework for socially-aware robot navigation using dual-stream RGB-D perception with Feature Pyramid Networks (FPN) and Squeeze-and-Excitation attention.

[![License](https://img.shields.io/badge/License-Apache%202.0-yellow)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Habitat](https://img.shields.io/badge/Habitat-3.0-green)](https://aihabitat.org/)

## 📋 Overview

This project implements an advanced social navigation system based on the **Falcon** framework, featuring:

- **Dual-Stream Visual Encoder**: Separate ResNet50 backbones for RGB and Depth processing
- **Feature Pyramid Network (FPN)**: Multi-scale feature extraction for robust perception
- **SE-Attention Fusion**: Adaptive channel-wise weighting of RGB-D features
- **Dynamic Social Penalty Curriculum**: Progressive learning schedule (0.5→1.0→3.0× multiplier)
- **Hesitation-Aware Policy**: Allows socially-appropriate waiting near humans (2.5m threshold)
- **ImageNet Pretrained Weights**: Transfer learning for faster convergence

## 🏗️ Architecture

### Dual-Stream FPN Encoder

```
RGB Stream (ResNet50 + FPN)               Depth Stream (ResNet50)
┌──────────────────────────┐            ┌──────────────────────┐
│ Input: 224×224×3         │            │ Input: 224×224×1     │
│ ↓ ResNet50 Backbone      │            │ ↓ ResNet50 Backbone  │
│ ├─ c2 (256 ch)           │            │ ├─ d2 (256 ch)       │
│ ├─ c3 (512 ch)           │            │ ├─ d3 (512 ch)       │
│ ├─ c4 (1024 ch)          │            │ ├─ d4 (1024 ch)      │
│ └─ c5 (2048 ch)          │            │ └─ d5 (2048 ch)      │
│ ↓ FPN (Top-down)         │            │ ↓ Global Pool        │
│ ├─ p5 → p4 → p3 → p2     │            │   2048-D vector      │
│ └─ All 256 ch            │            └──────────────────────┘
│ ↓ Multi-scale Pool       │                      ↓
│   4×256 = 1024-D         │                      ↓
└──────────────────────────┘                      ↓
             ↓                                    ↓
             └──────────────┬─────────────────────┘
                           ↓
                ┌──────────────────────┐
                │ SE-Attention Fusion  │
                │ • Concatenate: 3072D │
                │ • Squeeze: 3072→1024 │
                │ • Excite: 1024→1024  │
                │ • FC Out: 1024→512   │
                └──────────────────────┘
                           ↓
                    ┌──────────────┐
                    │ 2-Layer LSTM │
                    │ Hidden: 512  │
                    └──────────────┘
                           ↓
                    ┌──────────────┐
                    │ Actor-Critic │
                    │ Actions: 4   │
                    └──────────────┘
```

## 📚 Key Features

### 1. **Reward Policy Components**

- **Enhanced Distance-to-Goal**: 1.5× multiplier for navigation efficiency
- **Exponential Personal Space Penalty**: `exp(-distance/1.0m)` decay
- **Time-Weighted Trajectory Penalty**: Prevents crossing predicted human paths
- **Hesitation Penalty with Human-Aware Gating**: 2.5m safe distance threshold
- **Dynamic Social Penalty Curriculum**: 3-phase progressive schedule

### 2. **Training Optimizations**

- **FP16/AMP Training**: 1.5-2× faster training with automatic mixed precision
- **DD-PPO**: Distributed training across multiple GPUs
- **Warmup + Cosine LR Schedule**: Better convergence than linear decay
- **Gradient Checkpointing**: Memory-efficient training

### 3. **Model Configurations**

| Configuration | Backbone | Hidden Size | VRAM | Training Time |
|--------------|----------|-------------|------|---------------|
| **Full** | ResNet50 + FPN | 512 | 24GB+ | ~36 hours (1066 updates) |
| **Mini** | ResNet18 | 128 | 6GB+ | ~20 hours |

## 🚀 Quick Start

### Prerequisites

```bash
# System requirements
- Ubuntu 18.04+ or macOS
- Python 3.9+
- CUDA 11.0+ (for GPU training)
- Docker (recommended)
```

### Installation

```bash
# Clone repository
git clone https://github.com/HUSRCF/DSNavi.git
cd DSNavi/Falcon

# Using Docker (recommended)
docker pull zeyinggong/robosense_socialnav:v0.7
docker run --name dsnavi -it --gpus all --network host \
  --runtime=nvidia \
  -w /app/Falcon \
  -v /path/to/data:/app/Falcon/data \
  -v $(pwd):/app/Falcon \
  zeyinggong/robosense_socialnav:v0.7

# Activate environment
source activate falcon
```

### Training

```bash
# Full model (2× V100 32GB)
bash train_2v100_fixed.sh

# Mini model (single GPU)
python -u -m habitat_baselines.run \
  --config-name=social_nav_v2/falcon_hm3d_train_mini.yaml
```

### Evaluation

```bash
# Process checkpoint for evaluation
python process_ckp_for_eval.py \
  evaluation/falcon/hm3d_2v100_optimized/checkpoints/ckpt.52.pth \
  evaluation/falcon/hm3d_2v100_optimized/checkpoints/eval_ckpt52.pth

# Evaluate on minival (GPU 1)
CUDA_VISIBLE_DEVICES=1 python -u -m habitat_baselines.run \
  --config-name=social_nav_v2/falcon_hm3d_2v100_eval.yaml \
  habitat.dataset.data_path=data/datasets/pointnav/social-hm3d/minival/minival.json.gz \
  habitat_baselines.eval_ckpt_path_dir=evaluation/falcon/hm3d_2v100_optimized/checkpoints \
  habitat_baselines.num_environments=4 \
  habitat_baselines.test_episode_count=-1

# Evaluate on train set (300 episodes)
python -u -m habitat_baselines.run \
  --config-name=social_nav_v2/falcon_hm3d_eval_train.yaml \
  habitat_baselines.eval_ckpt_path_dir=evaluation/falcon/hm3d_2v100_optimized/checkpoints \
  habitat_baselines.num_environments=8 \
  habitat_baselines.test_episode_count=300
```

## 📊 Performance Metrics

### Evaluation Metrics

- **Success Rate (SR)**: Percentage of successful goal reaches
- **SPL**: Success weighted by path length efficiency
- **PSC (Personal Space Compliance)**: Percentage of steps maintaining >1.0m distance from humans
- **Human Collision Rate**: Percentage of episodes with human collisions

### Expected Performance

| Metric | Baseline | Our Model | Target |
|--------|----------|-----------|--------|
| Success Rate | 79.4% | 85-88% | >85% |
| SPL | 0.719 | 0.82-0.87 | >0.80 |
| PSC | 0.938 | 0.950-0.965 | >0.95 |
| H-Collision | 15.6% | <5% | <10% |

## 📁 Project Structure

```
DSNavi/
├── Falcon/                                    # Main codebase
│   ├── habitat-baselines/                    # Training & evaluation
│   │   ├── habitat_baselines/
│   │   │   ├── rl/ppo/                       # PPO implementation
│   │   │   │   ├── ppo.py                    # Smoothness loss: 0.0005
│   │   │   │   └── single_agent_access_mgr.py  # LR scheduler
│   │   │   ├── rl/ddppo/policy/
│   │   │   │   └── resnet_policy.py          # Dual-stream FPN encoder
│   │   │   └── config/social_nav_v2/
│   │   │       ├── falcon_hm3d_train_2v100_optimized.yaml  # Training config
│   │   │       ├── falcon_hm3d_2v100_eval.yaml             # Eval config
│   │   │       ├── falcon_hm3d_eval_train.yaml             # Train set eval
│   │   │       └── falcon_hm3d_eval_val.yaml               # Val set eval
│   ├── falcon/                               # Reward & auxiliary tasks
│   │   ├── additional_metric.py              # Reward policy (hesitation: 2.5m)
│   │   └── auxiliary_tasks.py                # People counting, position, trajectory
│   ├── train_2v100_fixed.sh                  # Training script (FP16/AMP)
│   └── process_ckp_for_eval.py               # Checkpoint processing
├── data/                                      # Dataset (excluded from git)
│   ├── datasets/pointnav/social-hm3d/
│   │   ├── train/                            # 790 episodes
│   │   ├── minival/                          # ~10 episodes
│   │   └── val/                              # Test set (private)
│   └── scene_datasets/hm3d/                  # Scene meshes
├── FALCON_TRAINING_MODIFICATIONS_SUMMARY.md  # Technical documentation
├── FALCON_TRAINING_MODIFICATIONS_SUMMARY2.md # Policy comparison analysis
└── README.md                                  # This file
```

## 🔬 Technical Details

### Dual-Stream Architecture Support

Our implementation is based on the following research:

1. **Feature Pyramid Networks for Object Detection** (Lin et al., CVPR 2017)
   - ArXiv: https://arxiv.org/abs/1612.03144
   - Used for multi-scale RGB feature extraction

2. **Squeeze-and-Excitation Networks** (Hu et al., CVPR 2018)
   - ArXiv: https://arxiv.org/abs/1709.01507
   - ILSVRC 2017 winner, used for adaptive RGB-D fusion

3. **Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots** (Puig et al., ICLR 2024)
   - ArXiv: https://arxiv.org/html/2310.13724
   - Social navigation task platform

4. **Multi-modal Sensor Fusion Survey** (2024-2025)
   - Comprehensive reviews on RGB-D fusion for robotics
   - Feature-level and decision-level fusion taxonomies

See [`FALCON_TRAINING_MODIFICATIONS_SUMMARY.md`](FALCON_TRAINING_MODIFICATIONS_SUMMARY.md) for complete architecture details and [`FALCON_TRAINING_MODIFICATIONS_SUMMARY2.md`](FALCON_TRAINING_MODIFICATIONS_SUMMARY2.md) for policy comparison analysis.

## 🎯 Key Modifications

### From Baseline

1. ✅ **Smoothness loss reduced to 1/20** (0.01 → 0.0005) - Balance responsiveness and smooth paths
2. ✅ **Hesitation threshold increased** (1.0m → 2.5m) - Allow socially-appropriate waiting
3. ✅ **Dynamic social penalty curriculum** - Progressive scaling (0.5→1.0→3.0×)
4. ✅ **FP16/AMP training enabled** - 1.5-2× faster training
5. ✅ **Extended training duration** - 1066 updates (vs 711 baseline)
6. ✅ **Dual-stream FPN architecture** - Separate RGB + Depth processing with SE-attention

### Configuration Alignment

| Component | Training | Evaluation | Status |
|-----------|----------|------------|--------|
| Backbone | `dual_stream_fpn` | `dual_stream_fpn` | ✅ Match |
| RGB Input | ✅ Enabled | ✅ Enabled | ✅ Match |
| Depth Input | ✅ Enabled | ✅ Enabled | ✅ Match |
| Hidden Size | 512 | 512 | ✅ Match |
| RNN Type | LSTM | LSTM | ✅ Match |
| RNN Layers | 2 | 2 | ✅ Match |

## 📖 Documentation

- **Architecture Guide**: [`FALCON_TRAINING_MODIFICATIONS_SUMMARY.md`](FALCON_TRAINING_MODIFICATIONS_SUMMARY.md)
  - Complete reward policy components
  - Dual-stream FPN architecture breakdown
  - SE-attention fusion mechanism
  - Training script modifications
  - 9 potential issues analysis

- **Policy Comparison**: [`FALCON_TRAINING_MODIFICATIONS_SUMMARY2.md`](FALCON_TRAINING_MODIFICATIONS_SUMMARY2.md)
  - Comparison with alternative approaches
  - Elliptical vs circular personal space
  - Smoothness loss trade-offs
  - Academic references

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for:

- Bug fixes
- Performance improvements
- Documentation enhancements
- New reward policy components

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

This project is based on:
- **Falcon**: "From Cognition to Precognition: A Future-Aware Framework for Social Navigation" (ICRA 2025)
- **Habitat 3.0**: Embodied AI simulation platform (Meta AI)
- **HM3D Dataset**: Large-scale 3D scene dataset

## 📧 Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact: HUSRCF

## 📚 Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{gong2025cognition,
  title={From cognition to precognition: A future-aware framework for social navigation},
  author={Gong, Zeying and Hu, Tianshuai and Qiu, Ronghe and Liang, Junwei},
  booktitle={2025 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={9122--9129},
  year={2025},
  organization={IEEE}
}
```

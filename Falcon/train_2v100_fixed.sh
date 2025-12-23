#!/bin/bash
# Training script for 2x V100 GPUs with DD-PPO
# FIXED VERSION - Uses the patched configuration
# 修复版本 - 使用修复后的配置文件

set -e

echo "=========================================="
echo "Falcon Training on 2x V100 GPUs (FIXED)"
echo "=========================================="
echo ""

# Check GPU availability
echo "Checking available GPUs..."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

# Set environment variables for optimal performance
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export VECLIB_MAXIMUM_THREADS=8
export NUMEXPR_NUM_THREADS=8

# PyTorch optimizations for FP16/AMP training speed
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDNN_BENCHMARK=1

# Set random seeds for reproducibility
export PYTHONHASHSEED=42
export HABITAT_SEED=42
export CUDA_LAUNCH_BLOCKING=1  # For better error reporting

# Enable NCCL optimizations for V100
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1  # Disable InfiniBand if not available
export NCCL_SOCKET_IFNAME=lo  # Use loopback for single-node
export GLOO_SOCKET_IFNAME=lo  # GLOO backend also needs interface specified

# PyTorch distributed settings
export MASTER_ADDR=localhost
export MASTER_PORT=29500

echo "Environment variables set:"
echo "  OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "  PYTHONHASHSEED=$PYTHONHASHSEED"
echo "  HABITAT_SEED=$HABITAT_SEED"
echo "  NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME"
echo "  GLOO_SOCKET_IFNAME=$GLOO_SOCKET_IFNAME"
echo ""

echo "Starting distributed training with 2 GPUs..."
echo "Config: social_nav_v2/falcon_hm3d_train_2v100_optimized.yaml (OPTIMIZED)"
echo ""
echo "Optimizations:"
echo "  ✓ num_environments: 16 (balanced performance and stability)"
echo "  ✓ num_mini_batch: 8"
echo "  ✓ FP16/AMP training enabled (use_amp: True)"
echo "  ✓ CUDNN benchmark mode enabled"
echo "  ✓ Dynamic social penalty system enabled"
echo "  ✓ Warmup+cosine LR schedule with eta_min"
echo "  ✓ Best checkpoint: Save only when success rate improves (>1%)"
echo ""
echo "Fixes applied:"
echo "  ✓ Removed sigmoid from auxiliary losses"
echo "  ✓ Added hesitation penalty (-0.01)"
echo "  ✓ Reduced auxiliary loss scale (0.1 -> 0.05)"
echo "  ✓ Enabled learning rate decay"
echo "  ✓ Increased gradient clipping (0.2 -> 0.5)"
echo ""

# Pre-download ResNet50 ImageNet weights to avoid duplicate downloads
echo "Pre-downloading ResNet50 ImageNet weights..."
python3 -c "
import torch
import torchvision.models as models
print('Downloading ResNet50 pretrained weights...')
_ = models.resnet50(pretrained=True)
print('✓ ResNet50 weights cached successfully')
"
echo ""

# Create timestamped log file for Docker monitoring
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="/app/Falcon/training_${TIMESTAMP}.log"
ERROR_LOG="/app/Falcon/training_error_${TIMESTAMP}.log"

echo "🔄 开始训练，所有输出将记录到日志文件..."
echo "📝 标准输出日志: $LOG_FILE"
echo "📝 错误输出日志: $ERROR_LOG"
echo "   使用 'tail -f $LOG_FILE' 查看训练进度"
echo "   使用 'tail -f $ERROR_LOG' 查看错误信息"
echo ""

# Launch DD-PPO training with 2 processes (one per GPU)
# Using torchrun (recommended) instead of deprecated torch.distributed.launch
# 使用 tee 命令同时输出到终端和日志文件
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=2 \
    --master_port=$MASTER_PORT \
    -m habitat_baselines.run \
    --config-name=social_nav_v2/falcon_hm3d_train_2v100_optimized.yaml \
    2> >(tee "$ERROR_LOG" >&2) | tee "$LOG_FILE"

# 检查训练是否成功完成
TRAIN_EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "=========================================="
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "✅ 训练成功完成!"
    echo "📊 查看TensorBoard: tensorboard --logdir=evaluation/falcon/hm3d_2v100_optimized/tb"
else
    echo "❌ 训练异常退出 (退出码: $TRAIN_EXIT_CODE)"
    echo "🔍 查看详细错误信息:"
    echo "   tail -100 $ERROR_LOG"
    echo "🔍 查看最后的训练日志:"
    echo "   tail -100 $LOG_FILE"
fi
echo "📝 完整日志已保存:"
echo "   标准输出: $LOG_FILE"
echo "   错误输出: $ERROR_LOG"
echo "=========================================="

# 保留退出码供Docker检查
exit $TRAIN_EXIT_CODE

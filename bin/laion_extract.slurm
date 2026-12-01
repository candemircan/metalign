#!/bin/bash
#SBATCH --account=hai_1149
#SBATCH --nodes=1
#SBATCH --partition=booster
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=logs/laion_extract_%j.out

# LAION shared-image backbone features for the 4 backbones (one GPU each).
# Requires bin/prefetch_laion.py to have run on the login node first (compute nodes have no internet).
module load CUDA-Python/13
export OMP_NUM_THREADS=8
unset PYTHONPATH
export TRITON_CACHE_DIR="$PWD/../.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/../.cache/inductor"
export HF_HOME="$PWD/../.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute has no internet; use the login-warmed cache
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$HF_HOME"

srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=4 uv run bin/extract_backbone.py laion timm/vit_base_patch16_dinov3.lvd1689m &
srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=4 uv run bin/extract_backbone.py laion timm/vit_base_patch16_siglip_256.v2_webli &
srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=4 uv run bin/extract_backbone.py laion webssl/webssl_mae300m_full2b_224 &
srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=4 uv run bin/extract_sae.py laion Prisma-Multimodal/sae-top_k-64-cls_only-layer_11-hook_resid_post &
wait

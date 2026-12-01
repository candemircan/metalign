#!/bin/bash
#SBATCH --account=hai_1149
#SBATCH --nodes=1
#SBATCH --output=logs/train_%j.out
#SBATCH --time=05:00:00
#SBATCH --partition=booster
#SBATCH --gres=gpu:4

config_file="$1"

if [[ -z "$config_file" ]]; then
    echo "Usage: sbatch bin/train.slurm <config_file>"
    exit 1
fi

module load CUDA-Python/13
export OMP_NUM_THREADS=8
unset PYTHONPATH

# these caches default to $HOME, whose quota is too small to hold the triton kernels torch.compile emits
export TRITON_CACHE_DIR="$PWD/../.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/../.cache/inductor"
export WANDB_CACHE_DIR="$PWD/../.cache/wandb"
export HF_HOME="$PWD/../.cache/huggingface"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$WANDB_CACHE_DIR" "$HF_HOME"

# compute nodes have no internet; use the login-node .venv without resolving against pypi
uv run --no-sync --offline torchrun --nproc_per_node=4 bin/train.py --config_file "$config_file"

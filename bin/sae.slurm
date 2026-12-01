#!/bin/bash
#SBATCH --account=hai_1149
#SBATCH --nodes=1
#SBATCH --output=logs/sae_%j.out
#SBATCH --time=04:00:00
#SBATCH --partition=booster
#SBATCH --gres=gpu:4

module load CUDA-Python/13
export OMP_NUM_THREADS=8
unset PYTHONPATH

# these caches default to $HOME, whose quota is too small to hold the model weights timm downloads
export TRITON_CACHE_DIR="$PWD/../.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/../.cache/inductor"
export WANDB_CACHE_DIR="$PWD/../.cache/wandb"
export HF_HOME="$PWD/../.cache/huggingface"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$WANDB_CACHE_DIR" "$HF_HOME"

set -eo pipefail

layer=${1:-11}  # 11 is the final block and the main task distribution, 6 the mid-level one

encoder="timm/vit_base_patch16_dinov3.lvd1689m"
acts="vit_base_patch16_dinov3.lvd1689m_l${layer}_clsavg"
name="dinov3-sae-top_k-64-clsavg-layer_${layer}"

# bare `wait` reports success even when a child failed, so wait on each pid and let set -e stop the run
wait_all () { for pid in "$@"; do wait "$pid"; done; }

# imagenet activations for fitting the sae, train and val split. image decoding is the bottleneck, so split across all four gpus
pids=()
for shard in 0 1 2 3; do
    srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=12 uv run bin/extract_acts.py imagenet --repo_id $encoder --layer $layer --tokens clsavg --shard $shard --n_shards 4 &
    pids+=($!)
done
wait_all "${pids[@]}"

# a step is two matrix multiplications over data already resident on the gpu, so one gpu is enough
srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=8 uv run bin/train_sae.py --acts imagenet_train_${acts} --name $name --expansion 32

# activations for the image sets the tasks and evaluations are defined over
pids=()
for data in coco things levels; do
    srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=12 uv run bin/extract_acts.py $data --repo_id $encoder --layer $layer --tokens clsavg &
    pids+=($!)
done
wait_all "${pids[@]}"

# --force because this script always fits a new autoencoder, so any existing encoding is stale
pids=()
for data in coco things levels; do
    srun --exclusive -n 1 --gres=gpu:1 --cpus-per-task=4 uv run bin/encode_sae.py $data $name --acts $acts --force &
    pids+=($!)
done
wait_all "${pids[@]}"

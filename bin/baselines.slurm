#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --nice=10000
#SBATCH --output=logs/baselines_%j.out

# Fit the reference-control checkpoints for the 4 backbones. pca/whiten/randproj are rank-matched
# to the [main] embed effective rank; probe/nearestconcept need the CLIP SAE target h5 (fetched below if on HF);
# saedirect runs the CLIP SAE from HF (vit_prisma). fit_baselines skips existing checkpoints, so a resubmit only
# fills the gaps. A control whose input is missing fails loudly but does not stop the others.
SAE_TARGET="coco_train_sae-top_k-64-cls_only-layer_11-hook_resid_post"
uv run bin/get_artifacts.py --patterns "data/sae/${SAE_TARGET}.h5" || true   # probe/nearestconcept targets, if published
declare -A RANK=( [clip]=599 [siglip2]=594 [dinov3]=586 [mae]=639 )
for BB in clip siglip2 dinov3 mae; do
  for S in pca whiten randproj; do uv run bin/fit_baselines.py "$S" "$BB" --rank "${RANK[$BB]}"; done
  for S in probe nearestconcept; do uv run bin/fit_baselines.py "$S" "$BB" --features "$SAE_TARGET"; done
  uv run bin/fit_baselines.py saedirect "$BB" --sae_source prisma --sae "Prisma-Multimodal/sae-top_k-64-cls_only-layer_11-hook_resid_post"
done

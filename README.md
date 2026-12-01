# metalign

> Meta-learning human-like visual representations

This repository holds the code of the paper "Meta-learning human-like visual representations". A causal Transformer meta-learns, in context, tasks that are defined by the latents of a sparse autoencoder (SAE). Its learned input projection gives a static representation of each image. The scripts compare this representation and the base encoder features with human similarity judgements, category and reward learning, and fMRI responses.

The code of the first submission of the paper is on the branch `initial-submission`.

## Installation

```bash
git clone https://github.com/candemircan/metalign.git
cd metalign
./setup.sh
```

`setup.sh` installs `uv` if it is absent, syncs the pinned dependencies (with the `cuda` extra when a GPU is present), installs the pre-commit hooks, and installs `jq`. Run every script from the repository root with `uv run`.

**Typical install time:** a few minutes on a normal desktop, most of it spent on downloading PyTorch.

## Data

- **Source datasets** (THINGS, THINGS odd-one-out, THINGS-fMRI, the category- and reward-learning data, COCO, Levels, ImageNet, and the encoder weights) go to `data/external/`:

  ```bash
  bash bin/get_data.sh
  ```

  LAION-fMRI is read through the [`laion_fmri`](https://github.com/ViCCo-Group/LAION-fMRI) package. Its stimulus images need a data use agreement; `bin/prefetch_laion.py` downloads them.

- **Derived artifacts** (extracted features, SAE tasks, checkpoints, evaluation outputs and figures) are in the Hugging Face dataset [`candemircan/metalign`](https://huggingface.co/datasets/candemircan/metalign). They download to the same relative paths that the scripts read:

  ```bash
  uv run bin/get_artifacts.py                                  # everything
  uv run bin/get_artifacts.py --patterns "data/evals/**"        # a subset
  ```

With the derived artifacts in place, every comparison, table and figure can be made again without a GPU.

## Pipeline

The `*.slurm` and `*.sh` wrappers reflect our SLURM setup and may need changes for another cluster. Each wrapper calls the Python scripts below, which also run directly with `uv run`.

1. **Features.** `bin/extract.slurm` runs `bin/extract_backbone.py` (encoder features) and `bin/extract_sae.py` (CLIP SAE latents and raw CLIP activations) on COCO, THINGS and Levels. `bin/laion_extract.slurm` does the same for the LAION-fMRI images, after `bin/prefetch_laion.py`.
2. **DINOv3 SAE tasks.** `bin/sae.slurm` runs `bin/extract_acts.py`, `bin/train_sae.py` and `bin/encode_sae.py`.
3. **Training.** `uv run bin/generate_configs.py` writes one config per setup and encoder to `data/configs/`. `bash bin/train.sh` submits `bin/train.slurm`, which runs `bin/train.py`. `uv run bin/select_runs.py` writes `data/checkpoints/best_models.json`.
4. **Reference controls.** `bin/baselines.slurm` runs `bin/fit_baselines.py` (SAE latents, linear probe, nearest concept, PCA, whitening, random projection).
5. **Evaluations.** `bash bin/eval.sh` submits `bin/eval.slurm` for the odd-one-out (`bin/eval_o1o.py`), category-learning (`bin/eval_categorylearning.py`), reward-learning (`bin/eval_rewardlearning.py`) and in-context learning (`bin/eval_icl.py`) evaluations, and with the argument `brainrsa` for the THINGS-fMRI RSA (`bin/eval_brain_rsa.py`). `bin/laion_rsa.slurm` runs the LAION-fMRI RSA (`bin/eval_brain_rsa_laion.py`). The other analyses are single scripts: `bin/eval_o1o_ceiling.py`, `bin/build_cka_null.py`, `bin/diagnose_projection.py`, `bin/eval_f2_overlap.py` and `bin/eval_f3_within.py`.
6. **Comparisons.** `bash bin/compare.sh` runs `bin/compare_o1o.py`, `bin/compare_learning.py` and `bin/compare_multitask.py` (group Bayesian model comparison).
7. **Figures and tables.** `bash bin/plot.sh` runs every `bin/plot_*.py` with its defaults. The table below gives the exact call for each item of the paper.

| Paper item | Command |
| --- | --- |
| Fig. 2 | `uv run bin/plot_evals.py` |
| Fig. 3 | `uv run bin/plot_ablations.py` |
| Fig. 4 | `uv run bin/plot_brain_rsa.py --centre` |
| Fig. 5, Supplementary Figs. on CKA controls and on structure within categories | `uv run bin/plot_geom.py` |
| Supplementary Figs. on reference controls, matched task counts, DINOv3 SAE tasks, Muon, one head per task (behaviour) | `uv run bin/plot_behaviour_new_ablations.py` |
| Supplementary Fig. on reference controls (brain) | `uv run bin/plot_brain_rsa.py --kind supp --centre` |
| Supplementary Fig. on DINOv3 SAE tasks (brain) | `uv run bin/plot_brain_rsa.py --sae dino --centre` |
| Supplementary Fig. on THINGS-fMRI | `uv run bin/plot_brain_rsa.py --dataset things --centre` |
| Supplementary Fig. on task overlap | `uv run bin/plot_f2f3.py` |
| Supplementary Fig. on in-context learning | `uv run bin/plot_icl.py` |
| Supplementary Fig. on architectures | `uv run bin/plot_architecture.py` |
| Supplementary Table of RSA tests | `uv run bin/table_brain_rsa.py` |
| Supplementary Table of voxel thresholds | `uv run bin/table_brain_rsa.py --threshold 0.1005` and `--threshold 0.2294` |
| Noise ceiling of the odd-one-out data (Methods) | `uv run bin/eval_o1o_ceiling.py` |
| Rank and condition number of the projection (Supplementary Information) | `uv run bin/diagnose_projection.py` |

## Repository structure

```text
bin/       extraction, training, evaluation, comparison and plotting scripts
data/      configs; derived artifacts and external data are downloaded here
figures/   generated figures
logs/      job logs
metalign/  package code, each module with a test harness
```

## System requirements

- **Python** 3.12.5. Dependencies are pinned in `uv.lock`.
- **Operating systems:** macOS and Linux. The wrappers are bash scripts; Windows needs WSL. Tested on macOS 15 (Apple Silicon) for evaluation, comparison and plotting, and on Linux (SLURM clusters) for feature extraction and training.
- **Hardware:** an NVIDIA CUDA GPU for feature extraction and training. Evaluation, comparison and plotting run on CPU.

## Tests

Each module in `metalign/` has a test harness on small synthetic tensors. It needs no data and no GPU:

```bash
bash bin/run_tests.sh metalign/*.py   # all modules
uv run -m metalign.model              # one module
```

A run that passes exits with status 0 within a few seconds per module. The pre-commit hooks run these tests and `ruff`.

## Citation

```bibtex
@article{demircan2026meta,
  title={Meta-learning as a principle for human-like visual representations},
  author={Demircan, Can and Binz, Marcel and Modirshanechi, Alireza and Schulz, Eric},
  journal={arXiv preprint arXiv:2606.28399},
  year={2026}
}
```

## License

Released under the [MIT License](LICENSE).

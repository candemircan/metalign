"""Generate Figure 5: t-SNE visualizations and class separation analysis."""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from scipy.spatial import procrustes
from sklearn.manifold import TSNE
from tqdm import tqdm

from metalign.data import Things, load_backbone, prepare_things_spose
from metalign.model import get_model
from metalign.utils import (
    calc_cka,
    calc_class_separation,
    calc_within_category_discriminability,
    cka_null_draws,
    fix_state_dict,
)

ORDER = ["SigLIP2", "MAE", "DINOv3", "CLIP"]

BACKBONES = {
    "SigLIP2": "things_vit_base_patch16_siglip_256.v2_webli.h5",
    "DINOv3": "things_vit_base_patch16_dinov3.lvd1689m.h5",
    "MAE": "things_webssl_mae300m_full2b_224.h5",
    "CLIP": "things_CLIP-ViT-B-32-DataComp.XL-s13B-b90K_sae-top_k-64-cls_only-layer_11-hook_resid_post_raw.h5"
}

CATEGORY_COLUMNS = ["animal", "clothing", "food", "furniture", "musical instrument",
                    "sports equipment", "vehicle", "body part", "plant"]

# reference points on the CKA panel. label -> setup, resolving data/checkpoints/[<setup>]_<backbone>.
# `None` is the encoder features directly; the baseline checkpoints come from bin/fit_baselines.py.
CKA_SETUPS = {"base": None, "meta-learned": "main", "te-full": "tefull",
              "SAE latents": "saedirect", "linear probe": "probe", "nearest concept": "nearestconcept",
              "PCA": "pca", "whitening": "whiten", "random projection": "randproj"}

# "SAE latents" come straight from the task SAE's stored THINGS activations, so the DINOv3 SAE (clsavg input,
# not the DINOv3 eval reps) can be included alongside the CLIP SAE.
SAE_LATENTS = {"CLIP": "things_sae-top_k-64-cls_only-layer_11-hook_resid_post.h5",
               "DINOv3": "things_dinov3-sae-top_k-64-clsavg-layer_11.h5"}
N_LATENTS = 49152

# t-SNE is qualitative only; the Methods of the paper report these parameters.
TSNE_PARAMS = dict(n_components=2, perplexity=30, learning_rate="auto", init="pca", max_iter=1000, random_state=1234)

# CKA null of spectrum-matched random projections. The draws are taken at run time from a seeded pool
# (one CKA value per draw) that bin/build_cka_null.py saves to data/cache/cka_null_<backbone>.npy.
N_NULL_DRAWS = 100
NULL_SEED = 0

N_BOOTSTRAP = 100

_ = torch.set_grad_enabled(False)

def bootstrap_class_sep(X, y, n=N_BOOTSTRAP, desc="bootstrap class_sep"):
    "Bootstrap class separation by resampling observations"
    N = X.shape[0]
    results = []
    for _ in tqdm(range(n), desc=desc):
        idx = torch.randint(0, N, (N,))
        results.append(calc_class_separation(X[idx], y[idx]))
    return results

def bootstrap_cka(X, spose, n=N_BOOTSTRAP):
    "Bootstrap CKA by resampling observations — one draw at a time so high-dim setups fit in memory"
    X, spose = X.squeeze(0), spose.squeeze(0)       # (N, features), (N, k)
    N = X.shape[0]
    return [calc_cka(X[idx].unsqueeze(0), spose[idx].unsqueeze(0)).item()
            for idx in (torch.randint(0, N, (N,)) for _ in range(n))]

def bootstrap_within(X, fine, coarse, n=N_BOOTSTRAP, desc="bootstrap within"):
    "Bootstrap within-category discriminability by resampling observations"
    N = X.shape[0]
    results = []
    for _ in tqdm(range(n), desc=desc):
        idx = torch.randint(0, N, (N,))
        results.append(calc_within_category_discriminability(X[idx], fine[idx], coarse[idx]))
    return results

def top_up_cka(df_cka):
    """Add the CKA_SETUPS rows that a cached frame lacks.

    A setup whose checkpoint is absent is skipped, so a cache can be filled in as setups finish training.
    "SAE latents" is only defined for the backbones in SAE_LATENTS.

    Args:
        df_cka (pd.DataFrame): cached CKA draws with columns model, type, cka.

    Returns:
        pd.DataFrame: the input plus the missing bootstrap draws.
    """
    have = set(map(tuple, df_cka[["model", "type"]].drop_duplicates().values))
    rows = {"model": [], "type": [], "cka": []}
    for backbone in ORDER:
        spose = None
        for label, setup in CKA_SETUPS.items():
            if (backbone, label) in have: continue
            if setup == "saedirect" and backbone not in SAE_LATENTS: continue
            if setup not in (None, "saedirect") and not Path(f"data/checkpoints/[{setup}]_{backbone.lower()}/model.pt").exists(): continue
            if spose is None: category_reps, spose = prepare_things_spose(load_backbone(f"data/backbone_reps/{BACKBONES[backbone]}"))
            reps_s = sae_category_latents(SAE_LATENTS[backbone]) if setup == "saedirect" else encode_setup(category_reps, setup, backbone)
            rows["model"].extend([backbone] * N_BOOTSTRAP)
            rows["type"].extend([label] * N_BOOTSTRAP)
            rows["cka"].extend(bootstrap_cka(reps_s.unsqueeze(0), spose.unsqueeze(0)))
            print(f"cka top-up: {backbone} {label}")
    return pd.concat([df_cka, pd.DataFrame(rows)], ignore_index=True) if rows["model"] else df_cka

def save_cache(cache_file, df_fine, df_coarse, df_within, df_cka):
    "Write the four metric frames to the npz cache."
    np.savez_compressed(cache_file,
                       fine_model=df_fine['model'].values, fine_type=df_fine['type'].values, fine_r2=df_fine['r2'].values,
                       coarse_model=df_coarse['model'].values, coarse_type=df_coarse['type'].values, coarse_r2=df_coarse['r2'].values,
                       within_model=df_within['model'].values, within_type=df_within['type'].values, within_r2=df_within['r2'].values,
                       cka_model=df_cka['model'].values, cka_type=df_cka['type'].values, cka_cka=df_cka['cka'].values)

def load_setup(checkpoint_path):
    "Load a saved checkpoint (meta-learner or baseline) via get_model"
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    m = get_model(checkpoint['config'])
    m.load_state_dict(fix_state_dict(checkpoint['state_dict']))
    m.eval()
    return m

def encode_setup(x, setup, backbone):
    "Encode reps through a setup's checkpoint; setup None returns the encoder features unchanged"
    if setup is None: return x
    return load_setup(f"data/checkpoints/[{setup}]_{backbone.lower()}/model.pt").encode(x)

def sae_category_latents(h5_name):
    "Dense task-SAE latents of the first image per THINGS category, in unique_id order (categories, latents)"
    parents = [p.parent.name for p in sorted(Path("data/external/THINGS").glob("*/*.jpg"))]
    idx = [parents.index(u.strip()) for u in open("data/external/unique_id.txt")]
    out = torch.zeros(len(idx), N_LATENTS)
    with h5py.File(f"data/sae/{h5_name}") as f:
        for r, k in enumerate(idx): out[r, f[str(k)]["indices"][:]] = torch.from_numpy(f[str(k)]["activations"][:])
    return out

def load_metalign_reps(backbone_path, checkpoint_path):
    "Load backbone reps and transform through MetAlign model"
    reps = load_backbone(backbone_path)
    category_reps, spose = prepare_things_spose(reps)
    reps = torch.from_numpy(reps)

    m = load_setup(checkpoint_path)

    return reps, m.encode(reps), category_reps, m.encode(category_reps), spose

def get_category_colors(md):
    "Assign colors based on category membership"
    colors = []
    for _, row in md.iterrows():
        cats = [col for col in CATEGORY_COLUMNS if row[col] == 1]
        colors.append(cats[0] if cats else 'uncategorised')
    return colors

def compute_metrics():
    "Compute class separation and CKA metrics across backbones with bootstrapped error bars"
    md = pd.read_table("data/external/THINGS_metadata.tsv")
    md_array = torch.from_numpy(md.to_numpy())

    imgs = [str(x).split("/")[-2] for x in Things().images]
    label_map = {label: idx for idx, label in enumerate(sorted(set(imgs)))}
    labels = torch.tensor([label_map[label] for label in imgs])

    # per-image coarse category membership, via the unique_id order that md_array is aligned to (prepare_things_spose)
    unique_ids = [line.strip() for line in open("data/external/unique_id.txt")]
    uid_to_cat = dict(zip(unique_ids, md_array))
    img_cat = torch.stack([uid_to_cat[c] for c in imgs])

    class_sep_fine = {"model": [], "type": [], "r2": []}
    class_sep_coarse = {"model": [], "type": [], "r2": []}
    within_rows = {"model": [], "type": [], "r2": []}
    cka_rows = {"model": [], "type": [], "cka": []}

    for backbone_name, backbone_file in BACKBONES.items():
        backbone_path = f"data/backbone_reps/{backbone_file}"
        ckpt_path = f"data/checkpoints/[main]_{backbone_name.lower()}/model.pt"

        reps, metalign_reps, category_reps, metalign_category_reps, spose = load_metalign_reps(backbone_path, ckpt_path)

        # Bootstrap fine-grained class separation
        fine_base = bootstrap_class_sep(reps, labels, desc=f"{backbone_name} fine base")
        fine_meta = bootstrap_class_sep(metalign_reps, labels, desc=f"{backbone_name} fine meta")
        for b, m in [(fine_base, "base"), (fine_meta, "meta-learned")]:
            class_sep_fine["model"].extend([backbone_name] * N_BOOTSTRAP)
            class_sep_fine["type"].extend([m] * N_BOOTSTRAP)
            class_sep_fine["r2"].extend(b)

        # Bootstrap coarse-grained (between-category) class separation over the concepts with exactly one category:
        # uncategorised concepts add to the total but not the within-class sum, and multi-category ones count twice in it
        one = md_array.sum(1) == 1
        coarse_base = bootstrap_class_sep(category_reps[one], md_array[one], desc=f"{backbone_name} coarse base")
        coarse_meta = bootstrap_class_sep(metalign_category_reps[one], md_array[one], desc=f"{backbone_name} coarse meta")
        for b, m in [(coarse_base, "base"), (coarse_meta, "meta-learned")]:
            class_sep_coarse["model"].extend([backbone_name] * N_BOOTSTRAP)
            class_sep_coarse["type"].extend([m] * N_BOOTSTRAP)
            class_sep_coarse["r2"].extend(b)

        # within-category discriminability, reported separately from class separation
        within_base = bootstrap_within(reps, labels, img_cat, desc=f"{backbone_name} within base")
        within_meta = bootstrap_within(metalign_reps, labels, img_cat, desc=f"{backbone_name} within meta")
        for b, m in [(within_base, "base"), (within_meta, "meta-learned")]:
            within_rows["model"].extend([backbone_name] * N_BOOTSTRAP)
            within_rows["type"].extend([m] * N_BOOTSTRAP)
            within_rows["r2"].extend(b)

        # CKA between each setup's reps and Hebart et al.
        spose_b = spose.unsqueeze(0)
        for label, setup in CKA_SETUPS.items():
            if setup == "saedirect":
                if backbone_name not in SAE_LATENTS: continue
                reps_s = sae_category_latents(SAE_LATENTS[backbone_name])
            else: reps_s = encode_setup(category_reps, setup, backbone_name)
            cka_rows["model"].extend([backbone_name] * N_BOOTSTRAP)
            cka_rows["type"].extend([label] * N_BOOTSTRAP)
            cka_rows["cka"].extend(bootstrap_cka(reps_s.unsqueeze(0), spose_b))

    return pd.DataFrame(class_sep_fine), pd.DataFrame(class_sep_coarse), pd.DataFrame(within_rows), pd.DataFrame(cka_rows)

def plot_cka(df_cka):
    "CKA reference points, one panel per backbone in one row, with the spectrum-matched random-projection null band."
    order = list(CKA_SETUPS.keys())
    c = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    # colours as in bin/plot_brain_rsa.py: base red, meta-learned purple, multitask magenta, then the controls
    palette = dict(zip(order, [c[0], c[1], c[7], "0.45", c[2], c[3], c[4], c[5], c[6]]))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=True)
    for ax, backbone in zip(axes, ORDER):
        # the tasks of every backbone come from the CLIP SAE, so its latents are the reference in every panel
        sub = pd.concat([df_cka[(df_cka["model"] == backbone) & (df_cka["type"] != "SAE latents")], df_cka[(df_cka["model"] == "CLIP") & (df_cka["type"] == "SAE latents")]])
        sns.barplot(data=sub, x="type", y="cka", order=order, hue="type", hue_order=order, palette=palette, legend=False, ax=ax, errorbar="se",
                    alpha=0.8, edgecolor="black", linewidth=1, saturation=1)
        draws = cka_null_draws(torch.from_numpy(np.load(f"data/cache/cka_null_{backbone.lower()}.npy")), N_NULL_DRAWS, NULL_SEED)
        ax.axhspan(draws.quantile(0.025).item(), draws.quantile(0.975).item(), color="grey", alpha=0.25)
        ax.set_title(backbone)
        ax.set_xlabel(""); ax.set_ylabel("CKA with human similarity")
        ax.set_xticks(range(len(order)), ["multitask" if t == "te-full" else t for t in order])  # te-full is the multitask model everywhere
        ax.tick_params(axis="x", rotation=90)
    plt.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        plt.savefig(f"figures/geom_cka.{ext}", bbox_inches="tight")

def plot_tradeoff(df_coarse, df_within):
    "The between- vs within-category change of separation, and the within-category CKA with the human embedding."
    c = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    between = df_coarse.groupby(["model", "type"])["r2"].mean().rename("between")
    within = df_within.groupby(["model", "type"])["r2"].mean().rename("within")
    pts = pd.concat([between, within], axis=1).reset_index()
    for backbone in ORDER:
        b = pts[(pts["model"] == backbone) & (pts["type"] == "base")]
        m = pts[(pts["model"] == backbone) & (pts["type"] == "meta-learned")]
        x, y = m["within"].item() - b["within"].item(), m["between"].item() - b["between"].item()
        axes[0].scatter(x, y, marker="s", s=60, color=c[1], edgecolor="black", linewidth=1)
        axes[0].annotate(backbone, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    lim = max(abs(v) for v in axes[0].get_xlim() + axes[0].get_ylim())
    axes[0].plot([0, lim], [0, lim], color="grey", lw=0.8, ls="--")  # equal gain on both axes; above it between-category gains dominate
    axes[0].set_xlim(-0.01, lim); axes[0].set_ylim(-0.01, lim); axes[0].set_aspect("equal")  # same scale and ticks on both axes
    for axis in (axes[0].xaxis, axes[0].yaxis): axis.set_major_locator(MultipleLocator(0.05))
    axes[0].axhline(0, color="k", lw=0.5); axes[0].axvline(0, color="k", lw=0.5)
    axes[0].set_xlabel("$\\Delta$ within-category discriminability\n(meta-learned $-$ base)")
    axes[0].set_ylabel("$\\Delta$ between-category separation\n(meta-learned $-$ base)")

    f3 = pd.read_csv("data/evals/f3_within_main.csv")
    f3 = f3[f3.metric == "cka_within"].set_index("backbone").loc[[k.lower() for k in ORDER]]
    xb, w = np.arange(len(ORDER)), 0.38
    axes[1].bar(xb - w / 2, f3.base, w, color=c[0], alpha=0.8, edgecolor="black", linewidth=1, label="base")
    axes[1].bar(xb + w / 2, f3.value, w, color=c[1], alpha=0.8, edgecolor="black", linewidth=1, label="meta-learned")
    for x, v, p in zip(xb, f3.value, f3.p_wilcoxon):
        axes[1].text(x + w / 2, v + .005, "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "", ha="center", fontsize=9)
    axes[1].set_xticks(xb, ORDER); axes[1].set_ylabel("Within-category CKA\nwith human similarity embedding")
    axes[1].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    for ax, l in zip(axes, "AB"): ax.text(-0.18, 1.08, l, transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", ha="right")
    plt.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        plt.savefig(f"figures/geom_tradeoff.{ext}", bbox_inches="tight")

def main():
    # Load SigLIP2 for t-SNE visualization
    backbone_path = f"data/backbone_reps/{BACKBONES['SigLIP2']}"
    ckpt_path = "data/checkpoints/[main]_siglip2/model.pt"

    reps = load_backbone(backbone_path)
    category_reps, spose = prepare_things_spose(reps)

    m = load_setup(ckpt_path)

    metalign_reps = m.encode(category_reps).detach().cpu().numpy()
    category_reps = category_reps.numpy()
    spose = spose.numpy()

    md = pd.read_table("data/external/THINGS_metadata.tsv")
    colors = get_category_colors(md)

    # Filter to categorised items
    categorised_mask = np.array([c != 'uncategorised' for c in colors])
    cat_reps = category_reps[categorised_mask]
    cat_metalign = metalign_reps[categorised_mask]
    cat_spose = spose[categorised_mask]
    cat_colors = [c for c, m in zip(colors, categorised_mask) if m]

    unique_colors = sorted(set(cat_colors))
    tab20 = plt.colormaps['tab20'].colors
    color_map = {cat: tab20[i % 20] for i, cat in enumerate(unique_colors)}
    point_colors = [color_map[c] for c in cat_colors]

    # t-SNE (qualitative only; parameters in TSNE_PARAMS)
    tsne = TSNE(**TSNE_PARAMS)
    tsne_reps = tsne.fit_transform(cat_reps)
    tsne_metalign = tsne.fit_transform(cat_metalign)
    tsne_spose = tsne.fit_transform(cat_spose)
    _, aligned_tsne_metalign, _ = procrustes(tsne_reps, tsne_metalign)
    _, aligned_tsne_spose, _ = procrustes(tsne_reps, tsne_spose)

    # Metrics (cached)
    cache = Path("data/cache")
    cache.mkdir(parents=True, exist_ok=True)
    cache_file = cache / "geom.npz"
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=True)
        df_fine = pd.DataFrame({'model': d['fine_model'], 'type': d['fine_type'], 'r2': d['fine_r2']})
        df_coarse = pd.DataFrame({'model': d['coarse_model'], 'type': d['coarse_type'], 'r2': d['coarse_r2']})
        df_within = pd.DataFrame({'model': d['within_model'], 'type': d['within_type'], 'r2': d['within_r2']})
        df_cka = pd.DataFrame({'model': d['cka_model'], 'type': d['cka_type'], 'cka': d['cka_cka']})
    else:
        df_fine, df_coarse, df_within, df_cka = compute_metrics()

    n_cka = len(df_cka)
    df_cka = top_up_cka(df_cka)
    if len(df_cka) != n_cka or not cache_file.exists(): save_cache(cache_file, df_fine, df_coarse, df_within, df_cka)

    # Plot: 2 rows x 3 columns
    fig, axes = plt.subplots(2, 3, figsize=(18, 10),
                             gridspec_kw={"hspace": 0.15})

    bar_kw = dict(alpha=0.8, edgecolor="black", linewidth=1, saturation=1, errorbar="se")

    # Row 1: t-SNE plots
    for ax, data, title in zip(axes[0], [tsne_reps, aligned_tsne_metalign, aligned_tsne_spose],
                                ["base", "meta-learned", "human similarity embedding (Hebart et al.)"]):
        ax.scatter(data[:, 0], data[:, 1], c=point_colors, alpha=0.8, edgecolor="black", linewidth=0.1)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Row 2: bar plots. The CKA panel here shows base and meta; the baseline reference points
    # and the null band are in the dedicated CKA figure.
    df_cka_main = df_cka[df_cka["type"].isin(["base", "meta-learned"])]
    sns.barplot(data=df_cka_main, x="model", y="cka", hue="type", ax=axes[1, 0], order=ORDER, **bar_kw)
    axes[1, 0].set_ylabel("CKA with human similarity embedding")
    axes[1, 0].set_xlabel("")
    axes[1, 0].get_legend().remove()

    sns.barplot(data=df_coarse, x="model", y="r2", hue="type", ax=axes[1, 1], order=ORDER, **bar_kw)
    axes[1, 1].set_ylabel("Between-Category Class Separation")
    axes[1, 1].set_xlabel("")
    axes[1, 1].get_legend().remove()

    sns.barplot(data=df_fine, x="model", y="r2", hue="type", ax=axes[1, 2], order=ORDER, **bar_kw)
    axes[1, 2].set_ylabel("Fine-Grained Class Separation")
    axes[1, 2].set_xlabel("")

    # Bar plot legend (from last barplot)
    handles, labels = axes[1, 2].get_legend_handles_labels()
    axes[1, 2].get_legend().remove()
    fig.legend(handles, labels, loc='upper center',
               bbox_to_anchor=(0.53, 0.52), ncol=2, frameon=False)

    # Panel labels
    panel_labels = [['A', 'B', 'C'], ['D', 'E', 'F']]
    for i in range(2):
        for j in range(3):
            axes[i, j].text(-0.1, 1.1, panel_labels[i][j], transform=axes[i, j].transAxes,
                            fontsize=18, fontweight='bold', va='top', ha='right')

    plt.tight_layout(h_pad=0.2)

    # t-SNE legend above first row, after tight_layout so positions are final
    legend_elements = [
        Patch(facecolor=color_map[cat], edgecolor="black", linewidth=0.1, alpha=0.8, label=cat)
        for cat in unique_colors
    ]
    x_center = (axes[0, 0].get_position().x0 + axes[0, 2].get_position().x1) / 2
    tsne_top = max(axes[0, j].get_position().y1 for j in range(3)) + 0.04
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(x_center, tsne_top),
               ncol=len(unique_colors), title="", frameon=False)

    Path("figures").mkdir(exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        plt.savefig(f"figures/geom.{ext}", bbox_inches='tight')

    plot_cka(df_cka)
    plot_tradeoff(df_coarse, df_within)

if __name__ == "__main__":
    main()

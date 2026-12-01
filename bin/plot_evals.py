import string
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from groupBMC import GroupBMC
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter


def get_summary_data():
    backbone_map = {'clip': 'CLIP', 'dinov3': 'DINOv3', 'mae': 'MAE', 'siglip2': 'SigLIP2'}
    eval_paths = {
        "things": ("data/evals/thingso1o", 3),
        "levels": ("data/evals/levelso1o", 3),
        "rewardlearning": ("data/evals/rewardlearning", 2),
        "categorylearning": ("data/evals/categorylearning", 2),
    }

    def _by_subset(_df, _col, _null):
        "McFadden's R2 (mean, sem) for one model column, overall and per triplet_type"
        _r2 = 1 - _df[_col].values / _null
        _sub = {"all": _r2}
        if "triplet_type" in _df.columns:
            for _tt, _idx in _df.groupby("triplet_type").groups.items():
                _sub[_tt] = _r2[_idx.values if hasattr(_idx, 'values') else np.array(_idx)]
        return {_k: (_v.mean(), _v.std() / np.sqrt(len(_v))) for _k, _v in _sub.items()}

    def _pxp(_df, _mt_df):
        "PXP of meta-learned in one group comparison with base and multitask on per-participant NLL, overall and per triplet_type"
        _out = {}
        for _k in ["all"] + (sorted(_df.triplet_type.unique()) if "triplet_type" in _df.columns else []):
            _a, _b = (_df, _mt_df) if _k == "all" else (_df[_df.triplet_type == _k], _mt_df[_mt_df.triplet_type == _k])
            _nll = _a.groupby("participant_id")[["base_nll", "meta_nll"]].sum().join(_b.groupby("participant_id").meta_nll.sum().rename("mt_nll"))
            _out[_k] = GroupBMC(-_nll[["base_nll", "mt_nll", "meta_nll"]].values.T).get_result().protected_exceedance_probability[2]
        return _out

    rows = []
    for _dataset, (_dir, _n_choices) in eval_paths.items():
        _null_nll = np.log(_n_choices)
        for _bb, _label in backbone_map.items():
            _main = Path(f"{_dir}/main_{_bb}_trials.h5")
            if not _main.exists(): continue
            _df = pd.read_hdf(_main, "trials")
            _base, _meta = _by_subset(_df, "base_nll", _null_nll), _by_subset(_df, "meta_nll", _null_nll)
            _mt_df = pd.read_hdf(f"{_dir}/tefull_{_bb}_trials.h5", "trials")                                    # non-episodic multitask control
            _mt, _p = _by_subset(_mt_df, "meta_nll", _null_nll), _pxp(_df, _mt_df)
            for _subset, (_bm, _bs) in _base.items():
                _mm, _ms = _meta[_subset]
                _row = dict(dataset=_dataset, backbone=_label, subset=_subset,
                            base_r2_mean=_bm, base_r2_sem=_bs, meta_r2_mean=_mm, meta_r2_sem=_ms, meta_pxp=_p[_subset])
                _row["multitask_r2_mean"], _row["multitask_r2_sem"] = _mt[_subset]
                rows.append(_row)
    return pd.DataFrame(rows)

def _add_img(ax, path, bounds):
    """Add image to ax using inset_axes with bounds [x, y, w, h] in axes coords."""
    _imax = ax.inset_axes(bounds, transform=ax.transAxes)
    _imax.imshow(mpimg.imread(path)); _imax.set_axis_off()


def draw_category_schematic(ax, things_dir, sel_color):
    """Draw category learning task schematic: image -> F/J keys -> feedback."""
    ax.set_xlim(0, 14); ax.set_ylim(0, 20); ax.set_axis_off(); ax.set_aspect('equal')

    # top panel
    ax.add_patch(Rectangle((0.3, 10), 13.4, 9.5, lw=1.5, ec='grey', fc='white'))
    _add_img(ax, things_dir / "bread.jpg", [0.2, 0.62, 0.6, 0.28])
    # F and J keys
    for _x, _lbl, _c in [(4.5, "F", "grey"), (8, "J", sel_color)]:
        ax.add_patch(Rectangle((_x, 10.5), 1.4, 1.4, lw=1.5, ec='grey', fc='white'))
        ax.text(_x + 0.7, 11.1, _lbl, ha='center', va='center', fontsize=18, fontweight='bold', color=_c)

    # bottom panel (feedback)
    ax.add_patch(Rectangle((0.3, 0.3), 13.4, 9, lw=1.5, ec='grey', fc='white'))
    ax.text(7, 6.2, "Correct!", ha='center', va='center', fontsize=20, fontweight='bold', color='olive')
    ax.text(7, 3.5, "Folty loves the image!", ha='center', va='center', fontsize=14, color='grey')


def draw_reward_schematic(ax, things_dir, sel_color):
    """Draw reward learning task schematic: two images -> arrows -> reward feedback."""
    ax.set_xlim(0, 14); ax.set_ylim(0, 20); ax.set_axis_off(); ax.set_aspect('equal')
    _imgs = [things_dir / "screw.jpg", things_dir / "soy_sauce.jpg"]

    # top panel
    ax.add_patch(Rectangle((0.3, 10), 13.4, 9.5, lw=1.5, ec='grey', fc='white'))
    _add_img(ax, _imgs[0], [0.05, 0.62, 0.38, 0.28])
    _add_img(ax, _imgs[1], [0.57, 0.62, 0.38, 0.28])
    # arrow boxes + arrows
    for _x, _dx, _c in [(4.5, -1.2, sel_color), (7.8, 1.2, 'grey')]:
        ax.add_patch(Rectangle((_x, 10.5), 2.0, 1.4, lw=1.5, ec='grey', fc='white', zorder=0))
        ax.annotate("", xy=(_x + 1.0 + _dx * 0.5, 11.2), xytext=(_x + 1.0 - _dx * 0.5, 11.2),
                     arrowprops=dict(arrowstyle="-|>", color=_c, lw=3, mutation_scale=25))

    # bottom panel (feedback with rewards)
    ax.add_patch(Rectangle((0.3, 0.3), 13.4, 9, lw=1.5, ec='grey', fc='white'))
    _add_img(ax, _imgs[0], [0.05, 0.15, 0.38, 0.28])
    _add_img(ax, _imgs[1], [0.57, 0.15, 0.38, 0.28])
    ax.text(3.3, 1.5, "93", ha='center', va='center', fontsize=18, fontweight='bold', color=sel_color)
    ax.text(10.7, 1.5, "8", ha='center', va='center', fontsize=18, fontweight='bold', color='grey')


def plot_r2_bar(summary, dataset, subset, ax, title, show_yticks=True, show_xlabel=True, xlim_pad=0):
    _w = 0.27
    _colors = [c['color'] for c in plt.rcParams['axes.prop_cycle']]

    _df = summary[(summary.dataset == dataset) & (summary.subset == subset)].copy()
    _bbs = sorted(_df.backbone.unique())
    _has_mt = "multitask_r2_mean" in _df.columns and _df["multitask_r2_mean"].notna().any()


    _y = np.arange(len(_bbs))
    _models = [("base", _w, _colors[0], "base"), ("meta", -_w, _colors[1], "meta-learned")]
    if _has_mt: _models.insert(1, ("multitask", 0.0, _colors[7], "multitask"))

    _drawn = {}
    for _name, _off, _c, _lbl in _models:
        _m = np.array([_df[_df.backbone == _bb][f"{_name}_r2_mean"].iloc[0] for _bb in _bbs])
        _e = np.array([_df[_df.backbone == _bb][f"{_name}_r2_sem"].iloc[0] for _bb in _bbs])
        ax.barh(_y + _off, _m, _w, xerr=_e, capsize=3, alpha=0.8, color=_c, edgecolor="black", linewidth=1, label=_lbl)
        _drawn[_name] = (_m, _e, _off)

    _m, _e, _off = _drawn["meta"]
    for _i, _bb in enumerate(_bbs):
        _p = _df[_df.backbone == _bb]["meta_pxp"].iloc[0]
        ax.text(_m[_i] + _e[_i] + 0.005, _y[_i] + _off, "PXP>.99" if _p >= 0.995 else f"PXP={_p:.2f}", ha="left", va="center", fontsize=9)

    ax.set_yticks(_y)
    ax.set_yticklabels(_bbs if show_yticks else [])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    if xlim_pad > 0 and len(_bbs):
        _max_val = max((_m + _e).max() for _m, _e, _ in _drawn.values())
        ax.set_xlim(0, _max_val + xlim_pad)

    ax.set_title(title, y=.95)
    ax.set_xlabel("McFadden's $R^2$" if show_xlabel else "")
    return _bbs

def main():
    trial_summary = get_summary_data()
    sel_color = [c['color'] for c in plt.rcParams['axes.prop_cycle']][4]
    things_dir = Path("data/external/THINGSplus")
    
    example_images = {
        "THINGS": ["lamp.jpg", "seahorse.jpg", "dog.jpg"],
        "Levels Within Class": ["rooster.jpg", "bird.jpg", "parrot.jpg"],
        "Levels Between Class": ["television.jpg", "whipped_cream.jpg", "keyboard.jpg"],
        "Levels Class Border": ["gum.jpg", "gumball.jpg", "hippopotamus.jpg"],
    }
    selected_idx = {"THINGS": 0, "Levels Within Class": 1, "Levels Between Class": 1, "Levels Class Border": 2}
    o1o_subplots = [("things", "all", "THINGS"), ("levels", "within_class", "Levels Within Class"),
                    ("levels", "between_class", "Levels Between Class"), ("levels", "class_border", "Levels Class Border")]

    fig = plt.figure(figsize=(20, 10))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[4, 3], hspace=0.2)
    gs_top = gs_outer[0].subgridspec(2, 4, height_ratios=[1, 3], hspace=0.12, wspace=0.2)

    _first_ax = None
    for col, (ds, sub, title) in enumerate(o1o_subplots):
        imgs, sel = example_images[title], selected_idx[title]
        gs_img = gs_top[0, col].subgridspec(1, len(imgs), wspace=0.05)
        for j, img_path in enumerate(imgs):
            ax_img = fig.add_subplot(gs_img[0, j])
            ax_img.imshow(mpimg.imread(things_dir / img_path))
            ax_img.set_axis_off()
            if j == sel:
                ax_img.add_patch(Rectangle((0, 0), 1, 1, linewidth=5, edgecolor=sel_color, facecolor="none", transform=ax_img.transAxes, clip_on=False))
            if j == 0:
                ax_img.text(-0.25 if col == 0 else -0.1, 1.1, string.ascii_uppercase[col], transform=ax_img.transAxes, fontsize=18, fontweight='bold', va='top', ha='right')

        ax = fig.add_subplot(gs_top[1, col])
        plot_r2_bar(trial_summary, ds, sub, ax, title, show_yticks=(col == 0), xlim_pad=0.1)
        if col == 0: _first_ax = ax

    handles, labels = _first_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, .93), ncol=3, frameon=False)

    gs_bot = gs_outer[1].subgridspec(1, 4, wspace=0.2, width_ratios=[1, 2, 1, 2])
    for i, (col, draw_fn, title) in enumerate([(0, draw_category_schematic, "Category Learning"), (2, draw_reward_schematic, "Reward Learning")]):
        ax = fig.add_subplot(gs_bot[0, col])
        draw_fn(ax, things_dir, sel_color)
        ax.set_title(title, y=.98)
        ax.text(-0.1, 1.05, string.ascii_uppercase[4 + i], transform=ax.transAxes, fontsize=18, fontweight='bold', va='top', ha='right')

    for i, (ds, sub, title) in enumerate([("categorylearning", "all", "Category Learning"), ("rewardlearning", "all", "Reward Learning")]):
        ax = fig.add_subplot(gs_bot[0, i * 2 + 1])
        plot_r2_bar(trial_summary, ds, sub, ax, "", show_yticks=False, xlim_pad=0.05)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("figures/evals.png", dpi=300, bbox_inches='tight')
    fig.savefig("figures/evals.pdf", bbox_inches='tight')
    plt.savefig("figures/evals.svg", bbox_inches='tight')

if __name__ == "__main__":
    main()

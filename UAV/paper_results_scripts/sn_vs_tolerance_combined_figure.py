#!/usr/bin/env python
"""SN vs tolerance ablation figure for the paper.

Writes two PDFs:
  (a) fuselage smoothness (z_F,0 -> dihedral_angle_rear)
  (b)-(d) per-constraint feasibility vs tolerance: C_wx, C_di, C_lift

Usage:
    python -m UAV.paper_results_scripts.sn_vs_tolerance_combined_figure [--no-show] [--refresh]
"""
import argparse
import os
import sys
import copy
import json

if "--no-show" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec

script_dir = os.path.dirname(os.path.abspath(__file__))
uav_root = os.path.abspath(os.path.join(script_dir, ".."))
proj_root = os.path.abspath(os.path.join(uav_root, ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.experiments_postprocess.experiment import Experiment
from UAV.experiments_postprocess.latex_params import rc_params, text_width
from UAV.opti_params import equality_constraint_tol
from UAV.subsystems.fuselage_model.fuselage_ae import VAE, LATENT_DIM, IO_DIM

figures_path = os.path.join(uav_root, "figures", "ablation")
os.makedirs(figures_path, exist_ok=True)

fuselage_model_dir = os.path.join(uav_root, "subsystems", "fuselage_model")


WANDB_PROJECT = "SN_vs_tolerance_ablation"
TOL_MULTIPLIERS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
SN_CONFIGS = ["SN_ON", "SN_OFF"]
N_SAMPLES = 1000

DEFAULT_TOL = copy.deepcopy(equality_constraint_tol)
TOL_KEYS = ("wx", "di1", "di2", "lift")

# plot styling
SN_COLOR = "#000000"
NOSN_COLOR = "#E69F00"
COLORS = {"SN_ON": SN_COLOR, "SN_OFF": NOSN_COLOR}
LABELS = {"SN_ON": "SN", "SN_OFF": "No SN"}
MARKERS = {"SN_ON": "o", "SN_OFF": "s"}
LINESTYLES = {"SN_ON": "-", "SN_OFF": "-"}

CM_TO_INCH = 1 / 2.54


def apply_tol_multiplier(multiplier: float):
    for key in TOL_KEYS:
        equality_constraint_tol[key] = DEFAULT_TOL[key] * multiplier


def restore_default_tol():
    for key in TOL_KEYS:
        equality_constraint_tol[key] = DEFAULT_TOL[key]


def evaluate_all(refresh: bool = False):
    """Evaluate all (SN, tol_multiplier) combos."""
    results = []

    for sn_label in SN_CONFIGS:
        for tol_mult in TOL_MULTIPLIERS:
            group_name = f"SN_tol_ablation-{sn_label}-tol_{tol_mult}x"
            print(f"\n  Evaluating: {group_name}")

            experiment = Experiment(
                type="joint_model",
                wandb_project=WANDB_PROJECT,
                group_name=group_name,
                refresh=refresh,
                legacy_cargo_mass=True,
                legacy_box_placement=True,
                legacy_fuselage_norm_params=True,
            )

            try:
                load_ok = experiment.sampleCoordinationModel(n_samples=N_SAMPLES)
                if not load_ok:
                    print(f"  FAILED to load model for {group_name}, skipping.")
                    continue
            except Exception as e:
                print(f"  SKIPPING {group_name}: {e}")
                continue

            apply_tol_multiplier(tol_mult)
            o_and_c = experiment.getOandC()
            restore_default_tol()

            C_wx_tol = o_and_c["C_wx_tol"].cpu().numpy()
            C_di_tol = o_and_c["C_di_tol"].cpu().numpy()
            C_lift_tol = o_and_c["C_lift_tol"].cpu().numpy()
            C_bb = o_and_c["C_bb"].cpu().numpy()
            C_box_pl = o_and_c["C_box_pl"].cpu().numpy()
            O_mass = o_and_c["O_mass"].cpu().numpy()

            eps = tol_mult * 1e-3
            total_samples = len(C_wx_tol)
            n_seeds = total_samples // N_SAMPLES

            seed_stats = {m: [] for m in ["C_wx", "C_di", "C_lift", "C_bb", "C_box_pl", "overall", "O_mass"]}
            for s in range(n_seeds):
                sl = slice(s * N_SAMPLES, (s + 1) * N_SAMPLES)
                wx_f = float((C_wx_tol[sl] <= eps).mean()) * 100
                di_f = float((C_di_tol[sl] <= eps).mean()) * 100
                li_f = float((C_lift_tol[sl] <= eps).mean()) * 100
                bb_f = float((C_bb[sl] <= eps).mean()) * 100
                bp_f = float((C_box_pl[sl] <= eps).mean()) * 100
                all_f = float(
                    (
                        (C_wx_tol[sl] <= eps)
                        & (C_di_tol[sl] <= eps)
                        & (C_lift_tol[sl] <= eps)
                        & (C_bb[sl] <= eps)
                        & (C_box_pl[sl] <= eps)
                    ).mean()
                ) * 100
                seed_stats["C_wx"].append(wx_f)
                seed_stats["C_di"].append(di_f)
                seed_stats["C_lift"].append(li_f)
                seed_stats["C_bb"].append(bb_f)
                seed_stats["C_box_pl"].append(bp_f)
                seed_stats["overall"].append(all_f)
                seed_stats["O_mass"].append(float(O_mass[sl].mean()))

            result = {"sn": sn_label, "tol_mult": tol_mult, "n_seeds": n_seeds}
            for m in seed_stats:
                vals = np.array(seed_stats[m])
                result[f"{m}_mean"] = float(vals.mean())
                result[f"{m}_std"] = float(vals.std())
            results.append(result)

            print(
                f"  n_seeds={n_seeds}  "
                f"overall={result['overall_mean']:.1f}%  "
                f"C_wx={result['C_wx_mean']:.1f}%  "
                f"C_di={result['C_di_mean']:.1f}%  "
                f"C_lift={result['C_lift_mean']:.1f}%"
            )

    return results


def plot_smoothness_subplot(ax):
    """Plot fuselage decoder mapping z_F,0 -> dihedral_angle_rear on given axes."""
    output_idx = 9  # dihedral_angle_rear
    latent_idx = 0
    n_points = 500000
    latent_range = [-3.5, 3.5]

    latent_values = torch.linspace(latent_range[0], latent_range[1], n_points)
    base_latent = torch.zeros(n_points, LATENT_DIM)
    base_latent[:, latent_idx] = latent_values

    models = [
        ("SN", "fuselage_vae.pth", "fuselage_norm_params.json", SN_COLOR, "-"),
        ("No SN", "fuselage_vae_noSN.pth", "fuselage_norm_params_noSN.json", NOSN_COLOR, "-"),
    ]

    # Disable path simplification so fine-scale oscillations in the No-SN curve are preserved
    plt.rcParams['path.simplify'] = False
    plt.rcParams['path.simplify_threshold'] = 0.0

    for label, model_file, norm_file, color, ls in models:
        model_path = os.path.join(fuselage_model_dir, model_file)
        norm_path = os.path.join(fuselage_model_dir, norm_file)

        use_sn = label == "SN"
        model = VAE(input_dim=IO_DIM, latent_dim=LATENT_DIM, use_spectral_norm=use_sn)
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        model.eval()

        with open(norm_path) as f:
            norm_params = json.load(f)
        data_mean = torch.tensor(norm_params["mean"], dtype=torch.float32)
        data_std = torch.tensor(norm_params["std"], dtype=torch.float32)

        with torch.no_grad():
            outputs = model.decode(base_latent)
            outputs_denorm = outputs * data_std + data_mean
            output_values = outputs_denorm[:, output_idx].numpy()

        ax.plot(latent_values.numpy(), output_values, color=color, linestyle=ls, label=label, linewidth=0.8)

    ax.set_xlabel("$z_{F,0}$")
    ax.set_ylabel("Dihedral Angle Rear [°]")
    ax.legend(frameon=False, loc="upper left", handlelength=1.5)


MAJOR_TOLS = [0.1, 1, 10, 50]
MAJOR_LABELS = ["0.1", "1", "10", "50"]
MINOR_TOLS = [t for t in TOL_MULTIPLIERS if t not in MAJOR_TOLS]


def plot_tolerance_subplot(ax, data, metric_key, title, show_ylabel=False, show_legend=False):
    """Plot a single feasibility-vs-tolerance subplot."""
    for sn_label in SN_CONFIGS:
        x = data[sn_label]["tol_mults"]
        y = data[sn_label][f"{metric_key}_mean"]
        yerr = data[sn_label][f"{metric_key}_std"]
        ax.errorbar(
            x, y, yerr=yerr,
            color=COLORS[sn_label],
            marker=MARKERS[sn_label],
            linestyle=LINESTYLES[sn_label],
            label=LABELS[sn_label],
            linewidth=0.8,
            markersize=1.5,
            capsize=1.5,
            elinewidth=0.6,
        )
        # Special symbol at tol=1× links to the table row
        tol1_idx = x.index(1.0)
        if sn_label == "SN_ON":
            ax.plot(x[tol1_idx], y[tol1_idx], marker="*",
                    color=COLORS[sn_label], markersize=7,
                    linestyle="none", zorder=5)
        else:
            ax.plot(x[tol1_idx], y[tol1_idx], marker="^",
                    color=COLORS[sn_label], markersize=5.5,
                    linestyle="none", zorder=5)

    ax.set_xscale("log")
    # major ticks 0.1, 1, 10, 50 with explicit labels, otherwise "10.0" / "50.0" overlap
    ax.set_xticks(MAJOR_TOLS)
    ax.set_xticklabels(MAJOR_LABELS)
    ax.xaxis.set_major_formatter(mticker.FixedFormatter(MAJOR_LABELS))
    # Minor ticks: 0.5, 2, 5, 20 (unlabeled tick marks only)
    ax.set_xticks(MINOR_TOLS, minor=True)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=2)
    ax.set_xlim(0.07, 75)
    ax.set_ylim(-5, 105)

    if show_ylabel:
        ax.set_ylabel("Feasibility [%]")
    if show_legend:
        ax.legend(frameon=False, loc="lower right", handlelength=1.5)


def _rc_update():
    """Apply paper font sizes."""
    fig_rc = {**rc_params}
    fig_rc.update({
        "font.size": 7.5,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
    })
    plt.rcParams.update(fig_rc)


def save_smoothness_figure(show: bool = True):
    """(a) smoothness subplot, tall so it matches constraints+table height."""
    _rc_update()

    # sized to match right column height (no \resizebox needed)
    fig_w = 0.24 * text_width * CM_TO_INCH
    fig_h = 4.53 * CM_TO_INCH

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    plot_smoothness_subplot(ax)
    ax.legend(frameon=False, loc="lower right", handlelength=1.2)

    plt.tight_layout(pad=0.4)

    out = os.path.join(figures_path, "sn_vs_tolerance_smoothness.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, format="pdf")
    print(f"Saved: {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def save_constraints_figure(results: list, show: bool = True):
    """(b)-(d) the three constraint subplots."""
    _rc_update()

    data = {}
    for sn_label in SN_CONFIGS:
        runs = sorted([r for r in results if r["sn"] == sn_label], key=lambda r: r["tol_mult"])
        data[sn_label] = {"tol_mults": [r["tol_mult"] for r in runs]}
        for m in ["C_wx", "C_di", "C_lift"]:
            data[sn_label][f"{m}_mean"] = [r[f"{m}_mean"] for r in runs]
            data[sn_label][f"{m}_std"] = [r[f"{m}_std"] for r in runs]

    # 0.62 textwidth x 3.3 cm, w_pad=1.5 for more space between plots
    fig_w = 0.62 * text_width * CM_TO_INCH
    fig_h = 3.3 * CM_TO_INCH

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1])

    ax_cwx = fig.add_subplot(gs[0, 0])
    ax_cdi = fig.add_subplot(gs[0, 1], sharey=ax_cwx)
    ax_clift = fig.add_subplot(gs[0, 2], sharey=ax_cwx)

    constraint_specs = [
        (ax_cwx, "C_wx", "$C_{wx}$ (wing pos.)"),
        (ax_cdi, "C_di", "$C_{di}$ (dihedral)"),
        (ax_clift, "C_lift", "$C_{lift}$ (lift)"),
    ]
    for i, (ax, key, title) in enumerate(constraint_specs):
        show_ylabel = (i == 0)
        plot_tolerance_subplot(ax, data, key, title, show_ylabel=show_ylabel, show_legend=False)
        if i > 0:
            plt.setp(ax.get_yticklabels(), visible=False)

    ax_cdi.set_xlabel("Tolerance multiplier")

    plt.tight_layout(pad=0.3, w_pad=2.0)

    out = os.path.join(figures_path, "sn_vs_tolerance_constraints.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, format="pdf")
    print(f"Saved: {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--no-show", action="store_true", help="Suppress matplotlib windows")
    parser.add_argument("--refresh", action="store_true", help="Re-download from wandb")
    args = parser.parse_args()

    results = evaluate_all(refresh=args.refresh)

    if results:
        print(f"\n{'='*80}")
        print("Summary")
        print(f"{'='*80}")
        header = f"{'SN':<8} {'Tol':>5} {'#s':>3}  {'Overall':>12} {'C_wx':>12} {'C_di':>12} {'C_lift':>12} {'C_bb':>12} {'C_box_pl':>12} {'O_mass':>8}"
        print(header)
        print("-" * len(header))
        for r in results:
            print(
                f"{r['sn']:<8} {r['tol_mult']:>5.1f} {r['n_seeds']:>3}  "
                f"{r['overall_mean']:>5.1f}±{r['overall_std']:>4.1f}% "
                f"{r['C_wx_mean']:>5.1f}±{r['C_wx_std']:>4.1f}% "
                f"{r['C_di_mean']:>5.1f}±{r['C_di_std']:>4.1f}% "
                f"{r['C_lift_mean']:>5.1f}±{r['C_lift_std']:>4.1f}% "
                f"{r['C_bb_mean']:>5.1f}±{r['C_bb_std']:>4.1f}% "
                f"{r['C_box_pl_mean']:>5.1f}±{r['C_box_pl_std']:>4.1f}% "
                f"{r['O_mass_mean']:>7.2f}"
            )

        save_smoothness_figure(show=not args.no_show)
        save_constraints_figure(results, show=not args.no_show)
    else:
        print("No results to plot.")

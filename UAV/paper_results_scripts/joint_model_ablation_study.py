#!/usr/bin/env python
"""Joint-model ablation study plots and tables.

Tasks:
  fuselage_smoothness   Compare SN / noSN fuselage mapping z->x
  mode_collapse         Effect of tolerance'd equality constraints
  spectral_norm         Effect of fuselage model spectral normalization
  alm_growth_rates      Compare ALM growth rates and caps
  arch_diversity        Architecture ablation, diversity vs optimality sweep
  arch_losses           Architecture ablation, training losses
"""
import argparse
import os
import sys
from pathlib import Path

# set backend before matplotlib gets imported
if "--no-show" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
import warnings

script_dir = os.path.dirname(os.path.abspath(__file__))
uav_root   = os.path.abspath(os.path.join(script_dir, ".."))
proj_root  = os.path.abspath(os.path.join(uav_root, ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)


from UAV.experiments_postprocess.experiment import (
    Experiment,
    run_optimality_eval,
    run_opt_vs_compute,
    run_opt_vs_diversity,
    makeConstraintSatisfactionTable,
)
from UAV.subsystems.forward.forward import scale_params
from UAV.experiments_postprocess.plot_architecture_ablation_losses import plot_architecture_ablation

figures_path = os.path.join(uav_root, "figures")
os.makedirs(figures_path, exist_ok=True)


def dpp_score(x, sigma=0.05, eps=1e-2):
    """Determinantal point process diversity score."""
    D2 = torch.cdist(x, x).pow(2)
    K = torch.exp(-D2 / (2 * sigma**2))
    L = K + torch.eye(K.size(0), device=K.device) * eps
    _sign, logabs = torch.linalg.slogdet(L)
    return -2 * logabs


def print_df(df, formatters=None):
    """Print df with optional per-column formats."""
    if formatters:
        fmt_funcs = {
            col: (lambda x, f=fmt: f.format(x))
            for col, fmt in formatters.items()
            if col in df.columns
        }
        print(df.to_string(index=False, formatters=fmt_funcs))
    else:
        print(df.to_string(index=False))


def fuselage_smoothness(show=False):
    """Compare SN and noSN fuselage mapping z->x."""
    fuselage_dir = os.path.join(uav_root, "subsystems", "fuselage_model")
    if fuselage_dir not in sys.path:
        sys.path.insert(0, fuselage_dir)

    from plot_model_smootheness import plot_fuselage_smoothness

    fig, ax = plot_fuselage_smoothness(
        output="dihedral_angle_rear",
        latent="0",
        model_type="both",
        figsize=(2.4, 1.6),
        show_plot=show,
        save_plot=False,
    )
    import matplotlib.pyplot as plt
    ablation_dir = os.path.join(figures_path, "ablation")
    os.makedirs(ablation_dir, exist_ok=True)
    out = os.path.join(ablation_dir, "fuselage_smoothness.pdf")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved: {out}")
    if not show:
        plt.close(fig)


def mode_collapse(show=False):
    """Effect of tolerance'd equality constraints on mode collapse."""
    experiments = {
        "No Zero ReLU": Experiment(
            type="joint_model", wandb_project="JM Ablation Study",
            group_name="Mode Collapse Variant 6.2 - 1opt, ReLU for eqC, zero tolerance (case 1b)",
            refresh=False,
            legacy_cargo_mass=True,
            legacy_box_placement=True,
            legacy_fuselage_norm_params=True,
        ),
        "Yes Normal Huber": Experiment(
            type="joint_model", wandb_project="JM Ablation Study",
            group_name="Mode Collapse Variant 1 - 2opt, normal tolerance (case 1b)",
            refresh=False,
            legacy_cargo_mass=True,
            legacy_box_placement=True,
            legacy_fuselage_norm_params=True,
        ),
        "Yes Zero Huber": Experiment(
            type="joint_model", wandb_project="JM Ablation Study",
            group_name="Mode Collapse Variant 5 - 2opt, zero tolerance (case 1b)",
            refresh=False,
            legacy_cargo_mass=True,
            legacy_box_placement=True,
            legacy_fuselage_norm_params=True,
        ),
        "Yes Zero ReLU": Experiment(
            type="joint_model", wandb_project="JM Ablation Study",
            group_name="Mode Collapse Variant 6.3 - 2opt, ReLU for eqC, zero tolerance (case 1b)",
            refresh=False,
            legacy_cargo_mass=True,
            legacy_box_placement=True,
            legacy_fuselage_norm_params=True,
        ),
        "No Normal Huber": Experiment(
            type="joint_model", wandb_project="JM Ablation Study",
            group_name="Mode Collapse Variant 2 - 1opt, normal tolerance (case 1b)",
            refresh=False,
            legacy_cargo_mass=True,
            legacy_box_placement=True,
            legacy_fuselage_norm_params=True,
        ),
        "No Normal ReLU": Experiment(
            type="joint_model", wandb_project="JM Ablation Study",
            group_name="Mode Collapse Variant 6.1 - 1opt, ReLU for eqC, normal tolerance (case 1b)",
            refresh=False,
            legacy_cargo_mass=True,
            legacy_box_placement=True,
            legacy_fuselage_norm_params=True,
        ),
    }

    results = []
    for name, experiment in experiments.items():
        load_ok = experiment.sampleCoordinationModel(n_samples=1000)
        assert load_ok, f"Failed to load optimization variables for {name}."

        o_and_c, dpp_stats = experiment.getOandC(get_diversity=True, dpp_sigma=0.5, dpp_on="x_visual")
        zF = experiment.merged_optim_vars["z_F"]
        dpp_zF = dpp_score(zF)
        print("zF dpp score:", dpp_zF)

        O_mass_np    = o_and_c["O_mass"].cpu().detach().numpy()
        C_box_pl_np  = o_and_c["C_box_pl"].cpu().detach().numpy()
        C_bb_np      = o_and_c["C_bb"].cpu().detach().numpy()
        C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
        C_wx_tol_np  = o_and_c["C_wx_tol"].cpu().detach().numpy()
        C_di_tol_np  = o_and_c["C_di_tol"].cpu().detach().numpy()

        mask = ((C_box_pl_np <= 1e-4) & (C_bb_np <= 1e-4) &
                (C_lift_tol_np <= 1e-4) & (C_wx_tol_np <= 1e-4) & (C_di_tol_np <= 1e-4))
        feas_score = float(mask.mean())

        results.append({
            "Name": name,
            "case_name": experiment.checkCase(),
            "wandb_group": experiment.group_name,
            "O_mass": float(O_mass_np.mean()),
            "feas_perc": feas_score * 100,
            "dpp_score_x_sig0.5": float(dpp_stats["avg"].item()),
            "dpp_score_zF_sig0.05": float(dpp_zF.item()),
        })

    df = pd.DataFrame(results, columns=[
        "Name", "case_name", "wandb_group", "O_mass", "feas_perc",
        "dpp_score_x_sig0.5", "dpp_score_zF_sig0.05",
    ])
    print_df(df, {
        "O_mass": "{:.2f}", "feas_perc": "{:.2f}",
        "dpp_score_x_sig0.5": "{:.0f}", "dpp_score_zF_sig0.05": "{:.0f}",
    })


def spectral_norm(show=False):
    """Effect of fuselage model spectral normalization."""
    experiments = {
        "A": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="SN Test - without spectral norm, 1opt",
                        refresh=False, plot_index=1,
                        legacy_cargo_mass=True,
                        legacy_box_placement=True,
                        legacy_fuselage_norm_params=True),
        "B": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="SN Test - without spectral norm, 2opt",
                        refresh=False, plot_index=2,
                        legacy_cargo_mass=True,
                        legacy_box_placement=True,
                        legacy_fuselage_norm_params=True),
        "C": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="SN Test - with spectral norm, 1opt",
                        refresh=False, plot_index=3,
                        legacy_cargo_mass=True,
                        legacy_box_placement=True,
                        legacy_fuselage_norm_params=True),
        "D": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="SN Test - with spectral norm, 2opt",
                        refresh=False, plot_index=4,
                        legacy_cargo_mass=True,
                        legacy_box_placement=True,
                        legacy_fuselage_norm_params=True),
    }

    results = []
    for name, experiment in experiments.items():
        load_ok = experiment.sampleCoordinationModel(n_samples=1000)
        assert load_ok, f"Failed to load optimization variables for {name}."

        o_and_c, dpp_stats = experiment.getOandC(get_diversity=True, dpp_sigma=0.5, dpp_on="x_visual")
        zF = experiment.merged_optim_vars["z_F"]
        dpp_zF = dpp_score(zF)

        O_mass_np    = o_and_c["O_mass"].cpu().detach().numpy()
        C_box_pl_np  = o_and_c["C_box_pl"].cpu().detach().numpy()
        C_bb_np      = o_and_c["C_bb"].cpu().detach().numpy()
        C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
        C_wx_tol_np  = o_and_c["C_wx_tol"].cpu().detach().numpy()
        C_di_tol_np  = o_and_c["C_di_tol"].cpu().detach().numpy()

        feas_mask = ((C_box_pl_np <= 1e-4) & (C_bb_np <= 1e-4) &
                     (C_lift_tol_np <= 1e-4) & (C_wx_tol_np <= 1e-4) & (C_di_tol_np <= 1e-4))
        feas_score = float(feas_mask.mean())

        results.append({
            "Name": name,
            "case_name": experiment.checkCase(),
            "wandb_group": experiment.group_name,
            "O_mass": float(O_mass_np.mean()),
            "feas_perc": feas_score * 100,
            "dpp_score_x_sig0.5": float(dpp_stats["avg"].item()),
            "dpp_score_zF_sig0.05": float(dpp_zF.item()),
            "C_wx_tol %":  float((C_wx_tol_np   <= 1e-4).mean()) * 100,
            "C_di_tol %":  float((C_di_tol_np   <= 1e-4).mean()) * 100,
            "C_lift_tol %": float((C_lift_tol_np <= 1e-4).mean()) * 100,
            "C_bb %":      float((C_bb_np        <= 1e-4).mean()) * 100,
            "C_box_pl %":  float((C_box_pl_np    <= 1e-4).mean()) * 100,
        })

    df = pd.DataFrame(results, columns=[
        "Name", "case_name", "wandb_group", "O_mass",
        "C_wx_tol %", "C_di_tol %", "C_lift_tol %", "C_bb %", "C_box_pl %",
        "feas_perc", "dpp_score_x_sig0.5", "dpp_score_zF_sig0.05",
    ])
    print_df(df, {
        "O_mass": "{:.2f}", "feas_perc": "{:.1f}",
        "C_wx_tol %": "{:.1f}", "C_di_tol %": "{:.1f}", "C_lift_tol %": "{:.1f}",
        "C_bb %": "{:.1f}", "C_box_pl %": "{:.1f}",
        "dpp_score_x_sig0.5": "{:.0f}", "dpp_score_zF_sig0.05": "{:.0f}",
    })


def alm_growth_rates(show=False):
    """Compare ALM growth rates and caps (appendix)."""
    experiments = {
        "a": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="ALM gamma 5e-2, c_cap 5",  refresh=False, plot_index=1),
        "b": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="ALM gamma 5e-3, c_cap 5",  refresh=False, plot_index=2),
        "c": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="ALM gamma 5e-4, c_cap 5",  refresh=False, plot_index=3),
        "d": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="ALM gamma 5e-2, c_cap 20", refresh=False, plot_index=4),
        "e": Experiment(type="joint_model", wandb_project="JM Ablation Study",
                        group_name="ALM gamma 5e-3, c_cap 20", refresh=False, plot_index=5),
    }

    results = []
    for name, experiment in experiments.items():
        load_ok = experiment.sampleCoordinationModel(n_samples=1000)
        assert load_ok, f"Failed to load optimization variables for {name}."

        o_and_c, dpp_stats = experiment.getOandC(get_diversity=True, dpp_sigma=0.5, dpp_on="x_visual")
        zF = experiment.merged_optim_vars["z_F"]
        dpp_zF = dpp_score(zF)

        O_mass_np    = o_and_c["O_mass"].cpu().detach().numpy()
        C_box_pl_np  = o_and_c["C_box_pl"].cpu().detach().numpy()
        C_bb_np      = o_and_c["C_bb"].cpu().detach().numpy()
        C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
        C_wx_tol_np  = o_and_c["C_wx_tol"].cpu().detach().numpy()
        C_di_tol_np  = o_and_c["C_di_tol"].cpu().detach().numpy()

        mask = ((C_box_pl_np <= 1e-4) & (C_bb_np <= 1e-4) &
                (C_lift_tol_np <= 1e-4) & (C_wx_tol_np <= 1e-4) & (C_di_tol_np <= 1e-4))
        feas_score = float(mask.mean())

        results.append({
            "Name": name,
            "case_name": experiment.checkCase(),
            "wandb_group": experiment.group_name,
            "O_mass": float(O_mass_np.mean()),
            "feas_perc": feas_score * 100,
            "dpp_score_x_sig0.5": float(dpp_stats["avg"].item()),
            "dpp_score_zF_sig0.05": float(dpp_zF.item()),
        })

    df = pd.DataFrame(results, columns=[
        "Name", "case_name", "wandb_group", "O_mass", "feas_perc",
        "dpp_score_x_sig0.5", "dpp_score_zF_sig0.05",
    ])
    print_df(df, {
        "O_mass": "{:.2f}", "feas_perc": "{:.2f}",
        "dpp_score_x_sig0.5": "{:.0f}", "dpp_score_zF_sig0.05": "{:.0f}",
    })


def arch_diversity(show=False):
    """Architecture ablation: diversity vs optimality sweep (λ_opt = 0.1)."""
    experiments = {
        # Arch-1 (default architecture)
        "jm-opt10-x0.1":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.1",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x0.2":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.2",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x0.25":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.25",  refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x0.3":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.3",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x0.4":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.4",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x0.5":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.5",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x1.0":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x1.0",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x2.0":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x2.0",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x5.0":   Experiment(type="joint_model", group_name="1b-opt-0.1-div-x5.0",   refresh=False, label="Arch-1", color="#4863E0"),
        "jm-opt10-x10.0":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x10.0",  refresh=False, label="Arch-1", color="#4863E0"),
        # Arch-2 (no custom weight init)
        "noinit-1": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x0.0", refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-2": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x0.2", refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-3": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x0.4", refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-4": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x0.8", refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-5": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x1",   refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-6": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x2",   refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-7": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x5",   refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        "noinit-8": Experiment(type="joint_model", group_name="1b-no-custom-init-0.1-div-x10",  refresh=False, color="#AA4499", marker=">", linestyle="-.", label="Arch-2"),
        # Arch-3 (capacity in Wing + Fuselage latent blocks)
        "arch3-2": Experiment(type="joint_model", group_name="arch3-test-0.1-div-x0.25", refresh=False, color="#44AA99", marker="<", linestyle=":", label="Arch-3"),
        "arch3-3": Experiment(type="joint_model", group_name="arch3-test-0.1-div-x0.5",  refresh=False, color="#44AA99", marker="<", linestyle=":", label="Arch-3"),
        "arch3-4": Experiment(type="joint_model", group_name="arch3-test-0.1-div-x1",    refresh=False, color="#44AA99", marker="<", linestyle=":", label="Arch-3"),
        "arch3-5": Experiment(type="joint_model", group_name="arch3-test-0.1-div-x5",    refresh=False, color="#44AA99", marker="<", linestyle=":", label="Arch-3"),
        # Arch-4 (DeepMLP with fewer skip connections)
        "arch4-1": Experiment(type="joint_model", group_name="arch4-test-0.1-div-x0",    refresh=False, color="#DDCC77", marker="v", linestyle=":", label="Arch-4"),
        "arch4-2": Experiment(type="joint_model", group_name="arch4-test-0.1-div-x0.25", refresh=False, color="#DDCC77", marker="v", linestyle=":", label="Arch-4"),
        "arch4-3": Experiment(type="joint_model", group_name="arch4-test-0.1-div-x0.5",  refresh=False, color="#DDCC77", marker="v", linestyle=":", label="Arch-4"),
        "arch4-4": Experiment(type="joint_model", group_name="arch4-test-0.1-div-x1",    refresh=False, color="#DDCC77", marker="v", linestyle=":", label="Arch-4"),
        "arch4-5": Experiment(type="joint_model", group_name="arch4-test-0.1-div-x5",    refresh=False, color="#DDCC77", marker="v", linestyle=":", label="Arch-4"),
    }

    cm_to_inch = 1 / 2.54
    fig_height_inches = 7 * cm_to_inch

    opt_vs_diversity_plot, metadata, case_name = run_opt_vs_diversity(
        experiments, figures_path, textwidth_factor=1.0,
        mass=True, drag=False, lift=False, box_pl=True, bb=True,
        wx=False, di=False, lift_tol=True, wx_tol=True, di_tol=True,
        compact=True, legend_loc="left_plot",
        dpp_sigma=0.5, dpp_on="x",
        fig_height_inches=fig_height_inches,
        optimality_lims=(1.5, 18),
    )

    import matplotlib.pyplot as plt
    ablation_dir = os.path.join(figures_path, "ablation")
    os.makedirs(ablation_dir, exist_ok=True)
    out = os.path.join(ablation_dir, "arch_diversity.pdf")
    opt_vs_diversity_plot.savefig(out, bbox_inches="tight", pad_inches=0.01, format="pdf")
    print(f"Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close(opt_vs_diversity_plot)


def arch_losses(show=False):
    """Architecture ablation: training losses (λ_opt=0.1, λ_DPP=1.0)."""
    data_dir = Path(uav_root) / "experiments_postprocess" / "architecture_ablation_losses"

    custom_styles = {
        "arch1": {"color": "#4863E0", "linestyle": "--", "label": "Arch-1"},
        "arch2": {"color": "#AA4499", "linestyle": "-.", "label": "Arch-2"},
        "arch3": {"color": "#44AA99", "linestyle": ":",  "label": "Arch-3"},
        "arch4": {"color": "#DDCC77", "linestyle": ":",  "label": "Arch-4"},
    }

    fig, axes = plot_architecture_ablation(
        data_dir=data_dir,
        height_cm=12,
        smoothing_window=100,
        linewidth=0.8,
        show_minmax_lines=False,
        arch_styles=custom_styles,
    )

    import matplotlib.pyplot as plt
    ablation_dir = os.path.join(figures_path, "ablation")
    os.makedirs(ablation_dir, exist_ok=True)
    out = os.path.join(ablation_dir, "arch_losses.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01, format="pdf")
    print(f"Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close(fig)


TASKS = {f.__name__: f for f in [
    fuselage_smoothness, mode_collapse, spectral_norm,
    alm_growth_rates, arch_diversity, arch_losses,
]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "tasks", nargs="*", default=list(TASKS),
        help="Tasks to run (default: all). Choices: " + ", ".join(TASKS),
    )
    parser.add_argument("--no-show", action="store_true", help="Suppress matplotlib windows")
    args = parser.parse_args()

    for name in args.tasks:
        if name not in TASKS:
            parser.error(f"Unknown task '{name}'. Choose from: {', '.join(TASKS)}")

    for name in args.tasks:
        print(f"\n{'='*60}\n  Running: {name}\n{'='*60}")
        TASKS[name](show=not args.no_show)

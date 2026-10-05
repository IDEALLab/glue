#!/usr/bin/env python
"""Comparison grid plots for UAV experiments.

Tasks:
  grid_plot        Random sample grids per experiment
  wing_sweep       Wing model random examples
  fuselage_sweep   Fuselage model sweep
  sn_ablation      Spectral normalization ablation study
"""
import argparse
import os
import subprocess
import sys
import warnings

# set backend before matplotlib gets imported
if "--no-show" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import numpy as np
import torch

script_dir = os.path.dirname(os.path.abspath(__file__))
uav_root   = os.path.abspath(os.path.join(script_dir, ".."))
proj_root  = os.path.abspath(os.path.join(uav_root, ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from dotenv import load_dotenv
load_dotenv(os.path.join(proj_root, "config.env"))

from UAV.experiments_postprocess.experiment import (
    Experiment,
    run_optimality_eval,
    run_opt_vs_compute,
    run_opt_vs_diversity,
    makeConstraintSatisfactionTable,
)
from UAV.subsystems.forward.forward import scale_params
from UAV.subsystems.airfoil_model.wing_sweep import plot_wing_sweep

figures_path = os.path.join(uav_root, "figures")
os.makedirs(figures_path, exist_ok=True)


def grid_plot(show=False):
    """Random sample grids per experiment.

    Seed is tuned to highlight the ALM-GD local minimum / blocked-boxes issue.
    """
    experiments = {
        "bayesopt_turbo_best2": Experiment(
            type="bayesopt", group_name="case-1b",
            refresh=False, plot_index=1, data_perc=2, subsample_method="best",
            label="TuRBO Best 2%",
        ),
        "alm_gd": Experiment(
            type="alm_gd", group_name="case-1b",
            refresh=False, label="ALM-GD 100%", plot_index=7,
        ),
        "ddpm_100":   Experiment(type="ddpm",    group_name="case-1b-100", refresh=False, label="DDPM"),
        "mdd_gan_80": Experiment(type="mdd_gan", group_name="case-1b-80",  refresh=False, label="MDD-GAN"),
        "ot_gan_100": Experiment(type="ot_gan",  group_name="case-1b-100", refresh=False, label="OT-GAN"),
        "cVAE_100":   Experiment(type="cvae",    group_name="case-1b-100", refresh=False, label="cVAE"),
        "jm-opt25-0": Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.0",
                                 refresh=False, label="Data-Free JM A", color="#00239E"),
    }

    seed = 56
    grid_dir = os.path.join(figures_path, "grid_plots")
    os.makedirs(grid_dir, exist_ok=True)
    for key, exp in experiments.items():
        print(exp.label)
        out = os.path.join(grid_dir, f"{exp.type}_{exp.group_name}_random_1x5.png")
        exp.getPlot(n_rows=1, n_cols=5, selection="random", seed=seed,
                    print_constraints=False, dpi=1000, show=show,
                    output_file=out)


def wing_sweep(show=False):
    """Wing model random examples."""
    import matplotlib.pyplot as plt

    fig = plot_wing_sweep(seed=2, figsize_height=7, n_rows=5, n_cols=5)
    sweep_dir = os.path.join(figures_path, "submodel_sweeps")
    os.makedirs(sweep_dir, exist_ok=True)
    out = os.path.join(sweep_dir, "wing_sweep.pdf")
    fig.savefig(out)
    print(f"Saved: {out}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def fuselage_sweep(show=False):
    """Fuselage model sweep, saves to figures/submodel_sweeps/."""
    from UAV.subsystems.fuselage_model.fuselage_sweep import plot_fuselage_sweep

    plot_fuselage_sweep(
        n_rows=4, n_cols=5, latent_scale=3.5,
        view_azim=-45, view_elev=20, view_roll=0,
        output_filename="fuselage_sweep.pdf", dpi=1000,
        show=show,
    )
    print("Saved: figures/submodel_sweeps/fuselage_sweep.pdf")


def sn_ablation(show=False):
    """SN ablation aircraft grid plots."""
    runs = [
        ("winter-deluge-394", "case_1_b", 0, 1),
        ("sage-pine-396",     "case_1_b", 0, 1),
    ]

    for run_name, case, i1, i2 in runs:
        output_path = os.path.join(
            figures_path, "ablation", "sn_grid", f"aircraft_grid_{run_name}_z{i1}_z{i2}.png"
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        print(f"--- Running for {run_name} ---")
        cmd = [
            sys.executable,
            os.path.join(uav_root, "III_train_DF_coordination", "plotting_and_analysis", "generate_grid_plot.py"),
            "--run_name", run_name,
            "--opti_case", case,
            "--i1", str(i1), "--i2", str(i2),
            "--output_file", output_path,
            "--mesh_res", "30",
            "--dpi", "800",
            "--n_grid", "4",
        ]
        subprocess.run(cmd, check=True)

        if os.path.exists(output_path):
            print(f"Saved: {output_path}")
        else:
            print(f"Error: Plot file {output_path} was not created.")


TASKS = {f.__name__: f for f in [grid_plot, wing_sweep, fuselage_sweep, sn_ablation]}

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

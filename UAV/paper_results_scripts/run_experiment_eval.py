#!/usr/bin/env python
"""Main results plots and tables.

Tasks:
  opt_vs_compute    Optimality / constraints vs compute
  opt_vs_diversity  Optimality / constraints / diversity
  runtime_stats     Runtime statistics table
  summary_case1     Summary statistics, case 1
  summary_case2     Summary statistics, case 2
  summary_case3     Summary statistics, case 3
"""
import argparse
import os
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
    get_summary_stats_table,
)
from UAV.subsystems.forward.forward import scale_params
from UAV.experiments_postprocess.runtime_stats import get_runtime_stats_table

figures_path = os.path.join(uav_root, "figures")
os.makedirs(figures_path, exist_ok=True)


def opt_vs_compute(show=False):
    """Compact optimality / constraints vs compute."""
    experiments = {
        # I. Optimization Algorithms
        "alm_gd": Experiment(type="alm_gd", group_name="case-1b", refresh=False, label="ALM-GD 100%", plot_index=7),

        # II. Data-Driven Joint Models
        "ddpm_05":  Experiment(type="ddpm", group_name="wide-res-case-1b-5",   refresh=False, label="DDPM"),
        "ddpm_10":  Experiment(type="ddpm", group_name="wide-res-case-1b-10",  refresh=False, label="DDPM"),
        "ddpm_20":  Experiment(type="ddpm", group_name="wide-res-case-1b-20",  refresh=False, label="DDPM"),
        "ddpm_40":  Experiment(type="ddpm", group_name="wide-res-case-1b-40",  refresh=False, label="DDPM"),
        "ddpm_60":  Experiment(type="ddpm", group_name="wide-res-case-1b-60",  refresh=False, label="DDPM"),
        "ddpm_80":  Experiment(type="ddpm", group_name="wide-res-case-1b-80",  refresh=False, label="DDPM"),
        "ddpm_100": Experiment(type="ddpm", group_name="wide-res-case-1b-100", refresh=False, label="DDPM"),

        "cVAE_05":  Experiment(type="cvae", group_name="case-1b-5",   refresh=False, label="cVAE"),
        "cVAE_10":  Experiment(type="cvae", group_name="case-1b-10",  refresh=False, label="cVAE"),
        "cVAE_20":  Experiment(type="cvae", group_name="case-1b-20",  refresh=False, label="cVAE"),
        "cVAE_40":  Experiment(type="cvae", group_name="case-1b-40",  refresh=False, label="cVAE"),
        "cVAE_60":  Experiment(type="cvae", group_name="case-1b-60",  refresh=False, label="cVAE"),
        "cVAE_80":  Experiment(type="cvae", group_name="case-1b-80",  refresh=False, label="cVAE"),
        "cVAE_100": Experiment(type="cvae", group_name="case-1b-100", refresh=False, label="cVAE"),

        "mdd_gan_10":  Experiment(type="mdd_gan", group_name="case-1b-10",  refresh=False, label="MDD-GAN"),
        "mdd_gan_20":  Experiment(type="mdd_gan", group_name="case-1b-20",  refresh=False, label="MDD-GAN"),
        "mdd_gan_40":  Experiment(type="mdd_gan", group_name="case-1b-40",  refresh=False, label="MDD-GAN"),
        "mdd_gan_60":  Experiment(type="mdd_gan", group_name="case-1b-60",  refresh=False, label="MDD-GAN"),
        "mdd_gan_80":  Experiment(type="mdd_gan", group_name="case-1b-80",  refresh=False, label="MDD-GAN"),
        "mdd_gan_100": Experiment(type="mdd_gan", group_name="case-1b-100", refresh=False, label="MDD-GAN"),

        "ot_gan_05":  Experiment(type="ot_gan", group_name="case-1b-5",   refresh=False, label="OT-GAN"),
        "ot_gan_10":  Experiment(type="ot_gan", group_name="case-1b-10",  refresh=False, label="OT-GAN"),
        "ot_gan_20":  Experiment(type="ot_gan", group_name="case-1b-20",  refresh=False, label="OT-GAN"),
        "ot_gan_40":  Experiment(type="ot_gan", group_name="case-1b-40",  refresh=False, label="OT-GAN"),
        "ot_gan_60":  Experiment(type="ot_gan", group_name="case-1b-60",  refresh=False, label="OT-GAN"),
        "ot_gan_80":  Experiment(type="ot_gan", group_name="case-1b-80",  refresh=False, label="OT-GAN"),
        "ot_gan_100": Experiment(type="ot_gan", group_name="case-1b-100", refresh=False, label="OT-GAN"),

        # III. Data-Free Joint Model
        "jm_05":   Experiment(type="joint_model", group_name="1b-nodiv-0.5kE-profile",   refresh=False, label="DF-GLUE"),
        "jm_0625": Experiment(type="joint_model", group_name="1b-nodiv-0.625kE-profile", refresh=False, label="DF-GLUE"),
        "jm_08":   Experiment(type="joint_model", group_name="1b-nodiv-0.8kE-profile",   refresh=False, label="DF-GLUE"),
        "jm_10":   Experiment(type="joint_model", group_name="1b-nodiv-1.0kE-profile",   refresh=False, label="DF-GLUE"),
        "jm_15":   Experiment(type="joint_model", group_name="1b-nodiv-1.5kE-profile",   refresh=False, label="DF-GLUE"),
        "jm_20":   Experiment(type="joint_model", group_name="1b-nodiv-2.0kE-profile",   refresh=False, label="DF-GLUE"),
        "jm_25":   Experiment(type="joint_model", group_name="1b-nodiv-2.5kE-profile",   refresh=False, label="DF-GLUE"),
    }

    fig, metadata, case_name = run_opt_vs_compute(
        experiments, figures_path,
        textwidth_factor=1.08, height=3,
        mass=True, drag=False,
        lift=False, box_pl=True, bb=True, wx=False, di=False,
        lift_tol=True, wx_tol=True, di_tol=True,
        compact=True,
    )

    fig_save_dir = os.path.join(figures_path, "opt_vs_compute", case_name)
    os.makedirs(fig_save_dir, exist_ok=True)
    out = os.path.join(fig_save_dir, "opt_vs_compute.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01, format="pdf")
    print(f"Saved: {out}")

    import matplotlib.pyplot as plt
    if show:
        plt.show()
    else:
        plt.close(fig)


def opt_vs_diversity(show=False):
    """Optimality / constraints / diversity."""
    experiments = {
        # Optimization Algorithms
        "bayesopt_turbo_best1": Experiment(
            type="bayesopt", group_name="case-1b",
            refresh=False, plot_index=1, data_perc=1, subsample_method="best",
            label="TuRBO-iGD Top 1%",
        ),
        "alm_gd": Experiment(type="alm_gd", group_name="case-1b", refresh=False, label="ALM-GD 100%"),

        # Data-Free Joint Model A (λ_opt = 0.25)
        "jm-opt25-x0.1":  Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.1",  refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x0.15": Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.15", refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x0.25": Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.25", refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x0.35": Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.35", refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x0.5":  Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.5",  refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x0.75": Experiment(type="joint_model", group_name="1b-opt-0.25-div-x0.75", refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x1.0":  Experiment(type="joint_model", group_name="1b-opt-0.25-div-x1.0",  refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x2.0":  Experiment(type="joint_model", group_name="1b-opt-0.25-div-x2.0",  refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x5.0":  Experiment(type="joint_model", group_name="1b-opt-0.25-div-x5.0",  refresh=False, label="DF-GLUE A", color="#00239E"),
        "jm-opt25-x10.0": Experiment(type="joint_model", group_name="1b-opt-0.25-div-x10.0", refresh=False, label="DF-GLUE A", color="#00239E"),

        # Data-Free Joint Model B (λ_opt = 0.10)
        "jm-opt10-x0.1":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.1",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x0.2":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.2",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x0.25": Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.25", refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x0.3":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.3",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x0.4":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.4",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x0.5":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x0.5",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x1.0":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x1.0",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x2.0":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x2.0",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x5.0":  Experiment(type="joint_model", group_name="1b-opt-0.1-div-x5.0",  refresh=False, label="DF-GLUE B", color="#4863E0"),
        "jm-opt10-x10.0": Experiment(type="joint_model", group_name="1b-opt-0.1-div-x10.0", refresh=False, label="DF-GLUE B", color="#4863E0"),

        # Data-Free Joint Model C (λ_opt = 0.05)
        "jm-opt05-x0.05": Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.05", refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.1":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.1",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.15": Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.15", refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.2":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.2",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.25": Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.25", refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.3":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.3",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.4":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.4",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x0.5":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.5",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x1.0":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x1.0",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x2.0":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x2.0",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),
        "jm-opt05-x5.0":  Experiment(type="joint_model", group_name="1b-opt-0.05-div-x5.0",  refresh=False, label="DF-GLUE C", color="#6EA8FE"),

        # Data-Driven Methods
        "ddpm_100":   Experiment(type="ddpm",    group_name="wide-res-case-1b-100", refresh=False, label="DDPM"),
        "mdd_gan_80": Experiment(type="mdd_gan", group_name="case-1b-80",           refresh=False, label="MDD-GAN"),
        "ot_gan_100": Experiment(type="ot_gan",  group_name="case-1b-100",          refresh=False, label="OT-GAN"),
        "cVAE_100":   Experiment(type="cvae",    group_name="case-1b-100",          refresh=False, label="cVAE"),
    }

    cm_to_inch = 1 / 2.54
    fig_height_inches = 7 * cm_to_inch

    fig, metadata, case_name = run_opt_vs_diversity(
        experiments, figures_path, textwidth_factor=1.035,
        mass=True, drag=False, lift=False, box_pl=True, bb=True,
        wx=False, di=False, lift_tol=True, wx_tol=True, di_tol=True,
        compact=True,
        dpp_sigma=0.5, dpp_on="x",
        fig_height_inches=fig_height_inches,
        legend_mode="leftaligned",
    )

    fig_save_dir = os.path.join(figures_path, "opt_vs_diversity", case_name)
    os.makedirs(fig_save_dir, exist_ok=True)
    out = os.path.join(fig_save_dir, "opt_vs_diversity.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01, format="pdf")
    print(f"Saved: {out}")

    import matplotlib.pyplot as plt
    if show:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            plt.show()
    else:
        plt.close(fig)


def runtime_stats(show=False):
    """Runtime stats table. Pulls directly from W&B (no cache)."""
    experiments = {
        "ddpm_100": Experiment(type="ddpm", group_name="wide-res-case-1b-100", refresh=False, label="DDPM"),
        # Uncomment as needed:
        # "bayesopt_turbo": Experiment(type="bayesopt", group_name="case-1b", refresh=False, plot_index=1),
        # "alm_gd": Experiment(type="alm_gd", group_name="case-1b", refresh=False, plot_index=2),
        # "data-free-jm": Experiment(type="joint_model", group_name="1b-nodiv-2.5kE-profile", refresh=False, label="Data-Free JM C", color="#6EA8FE"),
        # "mdd_gan_100": Experiment(type="mdd_gan", group_name="case-1b-100", refresh=False, label="MDD-GAN"),
        # "ot_gan_100": Experiment(type="ot_gan", group_name="case-1b-100", refresh=False, label="OT-GAN"),
        # "cVAE_100": Experiment(type="cvae", group_name="case-1b-100", refresh=False, label="cVAE"),
    }

    runtime_df, runtime_latex = get_runtime_stats_table(experiments)

    print("\n" + "=" * 80)
    print("RUNTIME STATISTICS TABLE")
    print("=" * 80 + "\n")
    print(runtime_df.to_string(index=False))
    print("\n" + "=" * 80)


def summary_case1(show=False):
    """Summary stats, case 1."""
    experiments = {
        "bayesopt_turbo_best1": Experiment(type="bayesopt", group_name="case-1b", refresh=False,
                                           data_perc=1, subsample_method="best", label="TuRBO-iGD Top 1%"),
        "alm_gd":       Experiment(type="alm_gd", group_name="case-1b", refresh=False, label="ALM-GD 100%"),
        "data-free-jm": Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.25",
                                   refresh=False, label="DFJM lambda-opt 0.05 lambda-DPP 0.25", color="#6EA8FE"),
        "data-free-jm-2": Experiment(type="joint_model", group_name="1b-opt-0.05-div-x0.0",
                                     refresh=False, label="DFJM lambda-opt 0.05 lambda-DPP 0.0"),
        "ddpm_100":     Experiment(type="ddpm",    group_name="wide-res-case-1b-100", refresh=False, label="DDPM"),
        "mdd_gan_80":   Experiment(type="mdd_gan", group_name="case-1b-80",           refresh=False, label="MDD-GAN 80%"),
        "ot_gan_100":   Experiment(type="ot_gan",  group_name="case-1b-100",          refresh=False, label="OT-GAN"),
        "cVAE_100":     Experiment(type="cvae",    group_name="case-1b-100",          refresh=False, label="cVAE"),
    }
    summary_df = get_summary_stats_table(experiments, dpp_sigma=0.5, dpp_on="x")
    print(summary_df.to_string(index=False))


def summary_case2(show=False):
    """Summary stats, case 2."""
    experiments = {
        "bayesopt_turbo_best1": Experiment(type="bayesopt", group_name="case-2b", refresh=False,
                                           data_perc=1, subsample_method="best", label="TuRBO-iGD Top 1%"),
        "alm_gd":       Experiment(type="alm_gd", group_name="case-2b", refresh=False, label="ALM-GD 100%"),
        "ddpm_100":     Experiment(type="ddpm",    group_name="case-2b-100",  refresh=False, label="DDPM"),
        "mdd_gan_100":  Experiment(type="mdd_gan", group_name="case-2b-100",  refresh=False, label="MDD-GAN 100%"),
        "ot_gan_100":   Experiment(type="ot_gan",  group_name="case-2b-100",  refresh=False, label="OT-GAN"),
        "cVAE_100":     Experiment(type="cvae",    group_name="case-2b-100",  refresh=False, label="cVAE"),
        "jm-opt10-x0.2": Experiment(type="joint_model", group_name="2b-opt-0.1-div-x0.2",
                                    refresh=False, label="DFJM lambda opt 0.1, lambda div 0.2", color="pink"),
    }
    summary_df = get_summary_stats_table(experiments, dpp_sigma=0.5, dpp_on="x")
    print(summary_df.to_string(index=False))


def summary_case3(show=False):
    """Summary stats, case 3."""
    experiments = {
        "bayesopt_turbo_best1": Experiment(type="bayesopt", group_name="case-3b", refresh=False,
                                           data_perc=1, subsample_method="best", label="TuRBO-iGD Top 1%"),
        "alm_gd":       Experiment(type="alm_gd", group_name="case-3b", refresh=False, label="ALM-GD 100%",
                                   skip_bxi_flops=True),
        "ddpm_100":     Experiment(type="ddpm",    group_name="case-3b-100", refresh=False, label="DDPM",
                                   skip_bxi_flops=True),
        "mdd_gan_100":  Experiment(type="mdd_gan", group_name="case-3b-100", refresh=False, label="MDD-GAN",
                                   skip_bxi_flops=True),
        "ot_gan_100":   Experiment(type="ot_gan",  group_name="case-3b-100", refresh=False, label="OT-GAN",
                                   skip_bxi_flops=True),
        "cVAE_100":     Experiment(type="cvae",    group_name="case-3b-100", refresh=False, label="cVAE",
                                   skip_bxi_flops=True),
        "jm-opt0.1-x0.75": Experiment(type="joint_model", group_name="3b-opt-0.1-div-x0.75",
                                      refresh=False, label="DFJM lambda opt 0.1, lambda div 0.75", color="pink"),
    }
    summary_df = get_summary_stats_table(experiments, dpp_sigma=0.5, dpp_on="x")
    print(summary_df.to_string(index=False))


TASKS = {f.__name__: f for f in [
    opt_vs_compute, opt_vs_diversity, runtime_stats,
    summary_case1, summary_case2, summary_case3,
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

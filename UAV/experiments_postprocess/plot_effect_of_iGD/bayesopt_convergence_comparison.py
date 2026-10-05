#!/usr/bin/env python
"""BayesOpt convergence comparison, effect of iGD on convergence.

Tasks:
  convergence_raw     Quick exploratory convergence plot
  convergence_styled  Paper version of the convergence plot
"""
import argparse
import os
import sys

# switch backend before pyplot gets imported
if "--no-show" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import torch

script_dir = os.path.dirname(os.path.abspath(__file__))
uav_dir = os.path.abspath(os.path.join(script_dir, "..", ".."))
figures_path = os.path.join(uav_dir, "figures", "bayesopt_convergence")
os.makedirs(figures_path, exist_ok=True)


def extract(df):
    """Extract mean / min / max convergence curves from a W&B CSV export."""
    df = df.copy()
    df["Step"] = pd.to_numeric(df["Step"], errors="coerce")
    df = df.dropna(subset=["Step"]).sort_values("Step")

    raw = [c for c in df.columns if "best_obj_feasible" in c and "__" not in c]
    if raw:  # per-run columns available
        df[raw] = df[raw].fillna(40)
        mean, lo, hi = df[raw].mean(1), df[raw].min(1), df[raw].max(1)
    else:  # aggregated columns
        lo = df.filter(like="best_obj_feasible__MIN").min(1)
        hi = df.filter(like="best_obj_feasible__MAX").max(1)
        mean = df.filter(like="best_obj_feasible__MEAN")
        mean = (mean.iloc[:, 0] if not mean.empty else (lo + hi) / 2).fillna(40)
        lo, hi = lo.fillna(40), hi.fillna(40)

    return df["Step"].to_numpy(), mean.to_numpy(), lo.to_numpy(), hi.to_numpy()


def convergence_raw(show=False):
    """Quick exploratory convergence plot."""
    x1, m1, lo1, hi1 = extract(pd.read_csv(os.path.join(script_dir, "2constraints.csv")))
    x2, m2, lo2, hi2 = extract(pd.read_csv(os.path.join(script_dir, "3constraints.csv")))

    plt.figure(figsize=(12, 5))
    plt.plot(x1, m1, color="darkblue",  label="2 constraints (mean)")
    plt.fill_between(x1, lo1, hi1, alpha=0.3, color="darkblue")
    plt.plot(x2, m2, color="darkgreen", label="3 constraints (mean)")
    plt.fill_between(x2, lo2, hi2, alpha=0.3, color="darkgreen")

    plt.xlabel("Iteration Step")
    plt.ylabel("Objective Value (best feasible)")
    plt.title("Bayesian Optimization with Constraints")
    plt.legend()

    out_png = os.path.join(figures_path, "bo_constraints_comparison.png")
    out_pdf = os.path.join(figures_path, "bo_constraints_comparison.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")

    if show:
        plt.show()
    else:
        plt.close()


def convergence_styled(show=False):
    """Paper version of the convergence plot."""
    # Font setup
    font_family = "Helvetica" if torch.backends.mps.is_available() else [
        "Helvetica", "DejaVu Sans", "Arial", "Liberation Sans", "sans-serif",
    ]
    mpl.rcParams.update({
        "font.family": font_family,
        "font.size": 11,
        "axes.labelsize": 8,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

    x1, m1, lo1, hi1 = extract(pd.read_csv(os.path.join(script_dir, "2constraints.csv")))
    x2, m2, lo2, hi2 = extract(pd.read_csv(os.path.join(script_dir, "3constraints.csv")))

    plt.figure(figsize=(4, 2))
    plt.plot(x1, m1, color="darkblue",  label="TuRBO-iGD3", linewidth=1)
    plt.fill_between(x1, lo1, hi1, alpha=0.3, color="darkblue",  linewidth=0.01)
    plt.plot(x2, m2, color="darkgreen", label="TuRBO-iGD2", linewidth=1)
    plt.fill_between(x2, lo2, hi2, alpha=0.3, color="darkgreen", linewidth=0.01)

    plt.xlabel("Step")
    plt.ylabel(r"Objective ($\downarrow$)")
    plt.legend(frameon=False)

    out_png = os.path.join(figures_path, "bo_constraints_comparison.png")
    out_pdf = os.path.join(figures_path, "bo_constraints_comparison.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")

    if show:
        plt.show()
    else:
        plt.close()


TASKS = {f.__name__: f for f in [convergence_raw, convergence_styled]}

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

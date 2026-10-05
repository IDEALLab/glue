"""
Generate Table 2: Compute cost and wall-clock times.

Reads all data from local cache files (no W&B API access needed).

Usage:
    python generate_table2.py [--dry-run]
"""

import torch
import numpy as np
import os

CACHE_BASE = os.path.join(os.path.dirname(__file__), "wandb_cache")
PAPER_TABLE_PATH = os.path.join(os.path.dirname(__file__), "runtime_stats.tex")


def load_cache(subdir):
    """Load cached_vars.pt for a given experiment subdirectory."""
    path = os.path.join(CACHE_BASE, subdir, "cached_vars.pt")
    return torch.load(path, map_location="cpu", weights_only=False)


def fmt_time(sec, force_seconds=False):
    """Convert seconds to human-readable string. Rounds to minutes if >= 10 min unless force_seconds."""
    total_seconds = int(sec)
    total_minutes = total_seconds // 60
    hours = total_minutes // 60
    minutes = total_minutes % 60
    seconds = total_seconds % 60
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    elif total_minutes >= 10 and not force_seconds:
        rounded_min = round(total_seconds / 60)
        return f"{rounded_min}m"
    elif minutes > 0:
        return f"{minutes}m{seconds:02d}s"
    else:
        return f"{seconds}s"


def fmt_tflop(value):
    """Convert raw value to TFLOP string with 2 significant figures. Raw values / 1e6 = TFLOP."""
    tflops = value / 1e6
    if abs(tflops) < 1e-12:
        return "0"
    elif abs(tflops) >= 100:
        return f"{tflops:.0f}"
    elif abs(tflops) >= 10:
        return f"{tflops:.1f}"
    elif abs(tflops) >= 1:
        return f"{tflops:.1f}"
    elif abs(tflops) >= 0.1:
        return f"{tflops:.2f}"
    elif abs(tflops) >= 0.01:
        return f"{tflops:.2f}"
    elif abs(tflops) >= 0.001:
        return f"{tflops:.4f}"
    else:
        return f"{tflops:.6f}"


def fmt_bxi(bxi):
    """Format BXI with k/M suffix, no scientific notation."""
    if abs(bxi) < 1e-12:
        return "0"
    if abs(bxi) >= 1e6:
        v = bxi / 1e6
        return f"{v:.1f}M" if v < 100 else f"{v:.0f}M"
    elif abs(bxi) >= 1e3:
        v = bxi / 1e3
        return f"{v:.1f}k" if v < 100 else f"{v:.0f}k"
    else:
        return f"{bxi:.0f}"


def mean_pm_sd(values, formatter, zero_threshold=0.01):
    """Format mean ± SD. Shows ± 0 when SD is negligible relative to mean."""
    arr = np.array(values, dtype=float)
    arr = arr[arr > 0]
    if len(arr) == 0:
        return "---"
    mean = arr.mean()
    sd = arr.std()
    # Show ± 0 if SD is tiny relative to mean
    if sd / (abs(mean) + 1e-30) < 0.001:
        return f"{formatter(mean)} $\\pm$ 0"
    # Format SD with same decimal places as mean string
    mean_str = formatter(mean)
    stripped = mean_str.rstrip('kM')
    if '.' in stripped:
        n_dec = len(stripped.split('.')[1])
    else:
        n_dec = 0
    if formatter == fmt_tflop:
        sd_val = sd / 1e6
        while n_dec < 6 and round(sd_val, n_dec) == 0:
            n_dec += 1
        sd_str = f"{sd_val:.{n_dec}f}"
    elif formatter == fmt_bxi:
        if mean_str.endswith('M'):
            sd_str = f"{sd / 1e6:.{n_dec}f}M" if sd > 0 else "0"
        elif mean_str.endswith('k'):
            sd_str = f"{sd / 1e3:.{n_dec}f}k" if sd > 0 else "0"
        else:
            sd_str = f"{sd:.{n_dec}f}"
    else:
        sd_str = formatter(sd)
    return f"{mean_str} $\\pm$ {sd_str}"


def time_mean_pm_sd(runtimes, force_seconds=False):
    """Format wall-clock as mean ± SD."""
    arr = np.array(runtimes, dtype=float)
    return f"{fmt_time(arr.mean(), force_seconds=force_seconds)} $\\pm$ {fmt_time(arr.std(), force_seconds=force_seconds)}"


def get_alm_gd_stats():
    """ALM-GD: per-sample stats from cache."""
    cache = load_cache("alm_gd/case-1b")
    avg_total_gflops = cache["avg_total_gflops"]  # total across all samples
    bxi_per_sample = cache["bxi_per_sample"].float().numpy()  # [N_samples] = iterations per sample
    batch_size = cache["batch_size"]

    # per-sample cost ~ iterations * gflops/iter (no per-sample gflops logged)
    mean_bxi = bxi_per_sample.mean()
    gflops_per_iter = avg_total_gflops / bxi_per_sample.sum()  # gflops per geometry eval
    gflops_per_sample = gflops_per_iter * bxi_per_sample  # per-sample gflops

    print(f"  ALM-GD: avg_total_gflops={avg_total_gflops:.0f}, batch_size={batch_size}")
    print(f"  bxi_per_sample: mean={bxi_per_sample.mean():.1f}, std={bxi_per_sample.std():.1f}")
    print(f"  gflops_per_sample: mean={gflops_per_sample.mean():.1f}, std={gflops_per_sample.std():.1f}")

    # Runtime from cache (per W&B run, batch_size=5)
    runtime_per_run = cache["runtime_per_run"]
    wallclock = time_mean_pm_sd(runtime_per_run.numpy())

    return {
        "tflop": mean_pm_sd(gflops_per_sample, fmt_tflop),
        "bxi": mean_pm_sd(bxi_per_sample, fmt_bxi),
        "wallclock": wallclock,
    }


def get_turbo_stats():
    """TuRBO: wall-clock from cache, no compute metrics logged."""
    cache = load_cache("bayesopt/case-1b")
    rt = cache["runtime_per_run"].numpy()
    wallclock = time_mean_pm_sd(rt)

    return {
        "tflop": "---",
        "bxi": "---",
        "wallclock": wallclock,
    }


def get_dd_glue_stats(cache_subdir, label):
    """Data-Driven GLUE with data gen / training split from cache."""
    cache = load_cache(cache_subdir)

    data_gflops = cache["data_gflops_per_run"].numpy()
    train_gflops = cache["train_gflops_per_run"].numpy()
    bxi = cache["bxi_per_run"].numpy()
    runtimes = cache["runtime_per_run"].numpy()

    print(f"  {label}: data_gflops={data_gflops.mean():.0f}±{data_gflops.std():.0f}, "
          f"train_gflops={train_gflops.mean():.0f}±{train_gflops.std():.0f}, "
          f"bxi={bxi.mean():.0f}±{bxi.std():.0f}")

    return {
        "data_gen_tflop": mean_pm_sd(data_gflops, fmt_tflop),
        "data_gen_bxi": mean_pm_sd(bxi, fmt_bxi),
        "train_tflop": mean_pm_sd(train_gflops, fmt_tflop),
        "wallclock": time_mean_pm_sd(runtimes, force_seconds=True),
    }


def get_df_glue_stats():
    """Data-Free GLUE from cache (2.5kE profiled run)."""
    cache = load_cache("joint_model/1b-nodiv-2.5kE-profile")
    avg_total_gflops = cache["avg_total_gflops"]
    total_bxi = cache["total_bxi"]

    # Per-run data if available
    gflops_per_run = cache.get("gflops_per_run")
    bxi_per_run = cache.get("bxi_per_run")
    runtime_per_run = cache.get("runtime_per_run")

    if gflops_per_run is not None and len(gflops_per_run) > 0:
        tflop_str = mean_pm_sd(gflops_per_run.numpy(), fmt_tflop)
    else:
        tflop_str = f"{fmt_tflop(avg_total_gflops)} $\\pm$ 0"

    if bxi_per_run is not None and len(bxi_per_run) > 0:
        bxi_str = mean_pm_sd(bxi_per_run.numpy(), fmt_bxi)
    else:
        bxi_str = f"{fmt_bxi(float(total_bxi))} $\\pm$ 0"

    wallclock_str = time_mean_pm_sd(runtime_per_run.numpy(), force_seconds=True)

    print(f"  DF-GLUE: avg_total_gflops={avg_total_gflops:.0f}, total_bxi={total_bxi:.0f}")

    return {
        "tflop": tflop_str,
        "bxi": bxi_str,
        "wallclock": wallclock_str,
    }


def generate_latex(alm, turbo, dd_stats, df):
    """Generate the LaTeX table string.

    7 columns: Method | Hardware | A | B | C | D | Wall-clock
    A = Data Gen Geom. Evals, B = Data Gen TFLOP
    C = Train/Optimize Geom. Evals, D = Train/Optimize TFLOP
    Section I:  A,B empty, C,D = optimize
    Section II: A,B = data gen, C empty, D = training TFLOP
    Section III: A,B empty, C,D = training
    """
    latex = r"""\begin{table*}[!hb]
    \centering
    \caption[Compute and wall-clock time comparison]{Compute cost and wall-clock times across three method categories. TFLOP values are profiled via PyTorch profiler \cite{paszkePyTorchImperativeStyle2019} (matrix-multiply operations). Inference cost is not included.}
    \label{tab:runtime-stats}
    \footnotesize
    \begin{tabular}{lcccccc}
    \toprule
    \multicolumn{7}{l}{\textbf{I. Optimization (Per Run)}} \\
    \cmidrule(r){1-7}
    Method & Hardware & & & Geom.\ Evals (Avg $\pm$ SD) & TFLOP (Avg $\pm$ SD) & Wall-clock (Avg $\pm$ SD) \\
    \midrule
"""
    latex += f"    \\ac{{TuRBO}}-\\ac{{iGD}} & 2 \\acs{{CPU}}, 2GB & & & {turbo['bxi']} & {turbo['tflop']} & {turbo['wallclock']} \\\\\n"
    latex += f"    \\ac{{ALM}}-\\ac{{GD}} & 1 \\acs{{CPU}}, 4GB & & & {alm['bxi']} & {alm['tflop']} & {alm['wallclock']} \\\\\n"

    latex += r"""    \midrule
    \multicolumn{7}{l}{\textbf{II. Data-Driven \ac{GLUE} (Data Generation + Model Training)}} \\
    \cmidrule(r){1-7}
    Method & Hardware & Data Gen Geom.\ Evals & Data Gen TFLOP & & Training TFLOP & Wall-clock \\
    \midrule
"""

    dd_methods = [
        ("\\ac{DDPM}", "ddpm"),
        ("\\ac{MDD-GAN}", "mdd_gan"),
        ("\\acs{OT-GAN}", "ot_gan"),
        ("\\ac{cVAE}", "cvae"),
    ]

    for label, key in dd_methods:
        s = dd_stats[key]
        latex += f"    {label} & RTX 4090 & {s['data_gen_bxi']} & {s['data_gen_tflop']} & & {s['train_tflop']} & {s['wallclock']} \\\\\n"

    latex += r"""    \midrule
    \multicolumn{7}{l}{\textbf{III. Data-Free \ac{GLUE} (Training Only)}} \\
    \cmidrule(r){1-7}
    Method & Hardware & & & Training Geom.\ Evals & Training TFLOP & Wall-clock \\
    \midrule
"""
    latex += f"    \\acs{{DF}}-\\acs{{GLUE}} & RTX 4090 & & & {df['bxi']} & {df['tflop']} & {df['wallclock']} \\\\\n"

    latex += r"""    \bottomrule
    \end{tabular}
\end{table*}
"""
    return latex


def main(dry_run=False):
    print("Generating Table 2: compute cost and wall-clock times")

    print("\n--- ALM-GD ---")
    alm = get_alm_gd_stats()

    print("\n--- TuRBO ---")
    turbo = get_turbo_stats()

    print("\n--- Data-Driven GLUE ---")
    dd_stats = {
        "ddpm": get_dd_glue_stats("ddpm/case-1b-100", "DDPM"),
        "mdd_gan": get_dd_glue_stats("mdd_gan/case-1b-100", "MDD-GAN"),
        "ot_gan": get_dd_glue_stats("ot_gan/case-1b-100", "OT-GAN"),
        "cvae": get_dd_glue_stats("cvae/case-1b-100", "cVAE"),
    }

    print("\n--- Data-Free GLUE ---")
    df = get_df_glue_stats()

    print("\n" + "=" * 60)
    latex = generate_latex(alm, turbo, dd_stats, df)
    print(latex)

    if not dry_run:
        with open(PAPER_TABLE_PATH, "w") as f:
            f.write(latex)
        print(f"\nWritten to {PAPER_TABLE_PATH}")
    else:
        print("\n[DRY RUN] Not writing to file.")


if __name__ == "__main__":
    import sys
    dry_run = "--dry-run" in sys.argv
    main(dry_run=dry_run)

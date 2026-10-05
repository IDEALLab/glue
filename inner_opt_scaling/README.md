# Inner-optimizer scaling (Appendix G)

Toy experiment for the appendix "Scalability Ablation of the Inner Optimizer".
It tests how the inner optimizer behaves when m equality constraints share
p slack degrees of freedom.

## Setup

- Trunk MLP maps the latent to z, a frozen subsystem maps z to y (y_dim=64).
- A detached slack head outputs s in R^p.
- m equalities: `h_j = (A s)_j - phi_j(y)`. A is sparse (2 nonzeros per row),
  or the identity when m = p.
- `phi_j(y) = 0.8 * tanh(2 * (w_j . y) + b_j)` plus a small non-smooth term
  from a frozen random ReLU network (amplitude 0.03).
- Objective, DPP diversity loss and two linear inequalities act on y.
- Training: zero tolerance, L1 violation, adaptive ALM, 60k steps.
  Evaluation: feasibility at 2% of the phi range. 10 seeds per cell.
- `--method inner` stops the constraint gradient at the slack head and trains
  it with its own optimizer. `--method baseline` lets the gradient reach the trunk.

## Files

- `toy.py`: the full experiment (train, or `--certify` to check feasibility).
- `submit_hr.sh`, `submit_pow.sh`, `submit_pow2.sh`: Slurm arrays for the
  9x9 grid (p, m in {1, 2, 4, ..., 256}). They also train some m > p cells,
  which the figure leaves out.
- `results_hr/`, `results_pow/`, `results_pow2/`: per-run JSON results.
- Other `submit_*.sh`: earlier probe and `--certify` sweeps. Their results are
  not included and are not used for the paper figure.
- `plot_phase.py`: makes the paper figure `fig_phase_combined.{pdf,png}` and
  `tab_scaling.tex` from the results (plus single-panel and preview files).
- `fig_setup.tex`: TikZ source of the setup diagram.

## Reproduce

One run:

    python toy.py --method inner --m 4 --p 8 --phi-gain 2 \
      --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
      --y-dim 64 --s-hidden 128 --seed 0 --steps 60000

Add `--identity-a` when m = p.

Full grid on a Slurm cluster, then the figure:

    mkdir -p logs
    sbatch submit_hr.sh && sbatch submit_pow.sh && sbatch submit_pow2.sh
    python plot_phase.py

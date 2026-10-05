# I_turbo_igd

TuRBO-iGD baseline: TuRBO over latent codes and internals placement, with an inner gradient descent (`inner_grad_desc_solver.py`) that solves the wing placement, dihedral and lift equality constraints at every step. `good_seeds.py` gives a few feasible starting designs. `turbo/` is the TuRBO code from https://github.com/uber-research/TuRBO.

```bash
cd UAV/I_turbo_igd
python optimize.py --case-name case_1_b --seed 1 --wing2-lift-fixed --epochs 8000 --wandb-group case-1b
```

The best design and the last 200 feasible designs are logged to W&B. Browse them with `UAV/interactive/turbo_igd_results.py`.

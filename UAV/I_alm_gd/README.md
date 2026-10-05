# I_alm_gd

ALM-GD baseline: batched gradient descent on the design variables with an adaptive augmented Lagrangian (`lagrange.py`). Settings used on the cluster (`cluster/I_optimization_algorithms/almgdarray.slurm`):

```bash
cd UAV/I_alm_gd
python optimize.py --case-name case_1_b --seed 1 --wing2-lift-fixed --batchsize 5 \
  --max-epochs 10000 --lr_primal 2e-3 --gamma 1e-2 --lr-decay 0.99 --c_cap -1 \
  --patience 50 --min-delta 0.02 --use-wandb --wandb-group case-1b
```

Results are logged to W&B as `.npz` artifacts. Browse them with `UAV/interactive/alm_gd_results.py`.

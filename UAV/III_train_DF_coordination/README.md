# III_train_DF_coordination

Data-free coordination model, the method proposed in the paper. `train.py` trains `coordination_model.py` directly through the differentiable forward pass (`UAV/subsystems/forward/forward.py`), so no dataset is needed. `plotting_and_analysis/` holds the grid plot and video scripts.

```bash
cd UAV/III_train_DF_coordination
python train.py --case-name case_1_b --sampling-mode latin_hypercube --weights-mode pooled_ALM \
  --batchsize 1296 --epochs 2500 --alm-c-cap 5.0 --lambda-mi-start 8.0 --lambda-mi-end 0.2 --sigma-dpp 0.3
```

Add `--no-wandb --output-dir <dir>` to run without W&B. The ablation settings are in `cluster/III_data_free/`.

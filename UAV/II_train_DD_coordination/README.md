# II_train_DD_coordination

Data-driven baselines (cVAE, VAE, MDD-GAN, DO-GAN, OT-GAN, DDPM in `sota_models/`) trained on ALM-GD results. The training data is pulled from the ALM-GD runs in W&B (`--alm_group`), which takes hours the first time. Later runs use the local cache (`--refresh_cache` forces a new pull).

```bash
cd UAV/II_train_DD_coordination
python train.py --model_type DDPM --alm_group case-1b --case_name case_1_b \
  --data_percentage 100 --subsampling_mode random --seed 101 --latent_dim 4
```

`hpo_ax.py` runs Ax hyperparameter search on Slurm (see `cluster/II_data_driven/distsotahpo.slurm`). `worker_cli.py` is its per-trial worker.

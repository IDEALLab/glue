# Legacy flags

The spectral norm and mode collapse ablation runs were trained in September 2025. Three code changes came after that, so these runs must be evaluated with three legacy flags. `joint_model_ablation_study.py` already sets them, so

    python -m UAV.paper_results_scripts.joint_model_ablation_study mode_collapse spectral_norm --no-show

reproduces the tables. To retrain these runs, pass the same flags to `UAV/III_train_DF_coordination/train.py` (see `cluster/III_data_free/sn_ablation.slurm` and `mc_ablation.slurm`).

`--legacy-cargo-mass` (changed Oct 9, 2025): cargo mass range [10, 200] kg instead of [50, 200] kg. This changes the normalization of the cargo mass input.

`--legacy-box-placement` (changed Oct 5, 2025): box placement margin of a fixed 0.02 m instead of 7.5% of the box edge. This changes the C_box_pl constraint.

`--legacy-fuselage-norm-params` (changed Dec 15, 2025): uses `fuselage_norm_params_legacy.json`. The fuselage VAE weights are the same, but the old train/test split was unseeded, so the denormalization mean and std differ (mostly the rear dihedral angle).

Which runs need which flag:

| Trained | cargo mass | box placement | fuselage norm |
|---|---|---|---|
| before Oct 5, 2025 (both ablations) | yes | yes | yes |
| Oct 5 to Oct 8 | yes | no | yes |
| Oct 10 to Dec 14 | no | no | yes |
| from Dec 15 | no | no | no |

# Paper scripts

Run from the repository root. Each script runs all its tasks by default, or only the ones you name (`sn_vs_tolerance_combined_figure.py` has no tasks). `--no-show` saves figures without opening windows, `-h` lists the tasks.

    python -m UAV.paper_results_scripts.run_experiment_eval opt_vs_compute --no-show

`run_experiment_eval.py` (main comparison)
- `opt_vs_compute`: optimality and constraints vs compute, `figures/opt_vs_compute/<case>/`
- `opt_vs_diversity`: optimality, constraints and diversity, `figures/opt_vs_diversity/<case>/`
- `runtime_stats`: runtime table, printed
- `summary_case1`, `summary_case2`, `summary_case3`: summary tables per case, printed

`joint_model_ablation_study.py` (ablations)
- `mode_collapse`, `spectral_norm`: ablation tables, printed (see `legacy_modes_explainer.md`)
- `alm_growth_rates`: ALM growth rate table, printed
- `fuselage_smoothness`: SN vs no SN fuselage mapping
- `arch_diversity`, `arch_losses`: architecture ablation plots

`comparison_grid_plots.py` (design grids)
- `grid_plot`: random sample grids per experiment
- `wing_sweep`, `fuselage_sweep`: latent sweeps
- `sn_ablation`: SN ablation grids, `figures/SN_Ablation/`

`sn_vs_tolerance_combined_figure.py`: SN vs tolerance figure, two PDFs in `figures/ablation/`

`../experiments_postprocess/plot_effect_of_iGD/bayesopt_convergence_comparison.py`: BayesOpt convergence with and without iGD (`convergence_styled` is the paper version)

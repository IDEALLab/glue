import wandb
import numpy as np
import pandas as pd
from datetime import timedelta


def get_runtime_stats_table(experiments, entity="glue-coordination"):
    """Runtime stats per experiment from W&B. Returns (df, latex_table)."""
    
    def fmt(sec):
        """Convert seconds to human-readable timedelta string"""
        return str(timedelta(seconds=int(sec)))
    
    table_data = []
    
    for exp_name, experiment in experiments.items():
        print(f"\nProcessing experiment: {exp_name}")
        print(f"  Type: {experiment.type}, Group: {experiment.group_name}")
        
        # Map experiment type to W&B project
        project_map = {
            "alm_gd": "I_ALM_GD",
            "bayesopt": "I_TuRBO_iGD",
            "joint_model": "III_Data_Free",
            "do_gan": "II_DO_GAN",
            "mdd_gan": "II_MDD_GAN",
            "vae": "II_VAE",
            "cvae": "II_cVAE",
            "ot_gan": "II_OT_GAN",
            "ddpm": "II_DDPM",
        }
        
        project = experiment.wandb_project if experiment.wandb_project else project_map.get(experiment.type)
        
        if not project:
            print(f"  Skipping - unknown project for type {experiment.type}")
            continue
            
        api = wandb.Api()
        runs = api.runs(f"{entity}/{project}", filters={"group": experiment.group_name})
        
        runtimes = [r.summary.get("_runtime", 0) for r in runs if "_runtime" in r.summary]
        
        if not runtimes:
            print(f"  No runtime data found")
            table_data.append({
                "Experiment": exp_name,
                "Type": experiment.type,
                "Group": experiment.group_name,
                "Runs": 0,
                "Min": "-",
                "Mean": "-",
                "Std": "-",
                "Max": "-"
            })
            continue
            
        runtimes = np.array(runtimes)
        
        mean_t, std_t = runtimes.mean(), runtimes.std()
        min_t, max_t = runtimes.min(), runtimes.max()
        
        print(f"  Runs analyzed: {len(runtimes)}")
        print(f"  Min: {fmt(min_t)}, Mean: {fmt(mean_t)}, Std: {fmt(std_t)}, Max: {fmt(max_t)}")
        
        table_data.append({
            "Experiment": exp_name,
            "Type": experiment.type,
            "Group": experiment.group_name,
            "Runs": len(runtimes),
            "Min": fmt(min_t),
            "Mean": fmt(mean_t),
            "Std": fmt(std_t),
            "Max": fmt(max_t)
        })
    
    df = pd.DataFrame(table_data)
    
    latex_table = df.to_latex(index=False, escape=False)
    
    return df, latex_table


# Standalone script functionality
if __name__ == "__main__":
    import os
    import sys
    
    # Example usage with manual configuration
    entity = "taebersold-eth-zurich"
    project = "uav-genAI-opti"
    group = "alm-gd"
    run_name = None  # or e.g. "run-123abc"
    
    # --- FETCH --- #
    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}", filters={"group": group})
    
    if run_name:
        runs = [r for r in runs if r.name == run_name]
    
    runtimes = [r.summary.get("_runtime", 0) for r in runs if "_runtime" in r.summary]
    runtimes = np.array(runtimes)
    
    # --- STATS --- #
    mean_t, std_t = runtimes.mean(), runtimes.std()
    min_t, max_t = runtimes.min(), runtimes.max()
    
    def fmt(sec):
        return str(timedelta(seconds=int(sec)))
    
    print(f"Runs analyzed: {len(runtimes)}")
    print(f"Min:  {fmt(min_t)}")
    print(f"Mean: {fmt(mean_t)}")
    print(f"Std:  {fmt(std_t)}")
    print(f"Max:  {fmt(max_t)}")


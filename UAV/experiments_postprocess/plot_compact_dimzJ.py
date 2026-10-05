import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import torch
from UAV.experiments_postprocess.latex_params import text_width, rc_params

plt.rcParams.update(rc_params)

def plot_compact_dimzJ(obj_and_constr_results, textwidth_factor=1, height=8, mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False, gap_between_data_and_models=0.5, opt_ylims=[None, None], violin_bw_method=0.5):

    from collections import defaultdict
    grouped_data = defaultdict(list)
    for name, item in obj_and_constr_results.items():
        model_type = item['type']
        grouped_data[model_type].append(item)
    
    for model_type in grouped_data:
        grouped_data[model_type] = sorted(grouped_data[model_type], key=lambda x: x.get('latent_dim', 0))
    
    # Define colors and markers for different model types
    model_type_styles = {
        'joint_model': {'color': 'C0', 'marker': 'o', 'label': 'Joint Model', 'linestyle': '-'},
        'cvae': {'color': 'C1', 'marker': 's', 'label': 'cVAE', 'linestyle': '--'},
        'vae': {'color': 'C2', 'marker': '^', 'label': 'VAE', 'linestyle': '--'},
        'do_gan': {'color': 'C3', 'marker': 'D', 'label': 'DO-GAN', 'linestyle': '--'},
        'mdd_gan': {'color': 'C4', 'marker': 'v', 'label': 'MDD-GAN', 'linestyle': '--'},
        'ot_gan': {'color': 'C5', 'marker': '<', 'label': 'OT-GAN', 'linestyle': '--'},
        'ddpm': {'color': 'C6', 'marker': '>', 'label': 'DDPM', 'linestyle': '--'},
    }
    
    constraint_keys = ['C_di_tol', 'C_wx_tol', 'C_bb', 'C_box_pl', 'C_lift_tol']
    tol = 1e-4
    
    # Find max violations across ALL experiments
    all_items = [item for items in grouped_data.values() for item in items]
    max_violations = {c: 1.0 for c in constraint_keys}
    for item in all_items:
        for c_key in constraint_keys:
            if c_key in item and item[c_key].size > 0:
                max_val = np.max(item[c_key])
                if max_val > max_violations[c_key]:
                    max_violations[c_key] = max_val
    
    from opti_params import get_opti_case
    case_name = all_items[0]['case']
    λ_mass, λ_drag, *_ = get_opti_case(case_name)
    
    # --- Plotting ---
    text_width_inches = text_width / 2.54 * textwidth_factor
    fig = plt.figure(figsize=(text_width_inches, height), constrained_layout=True)
    gs = GridSpec(4, 1, height_ratios=[1, 1, 1, 1], hspace=0.18)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    
    # Collect all latent dimensions for x-axis ticks
    all_latent_dims = set()
    
    for model_type, items in grouped_data.items():
        style = model_type_styles.get(model_type, {'color': 'gray', 'marker': 'o', 'label': model_type, 'linestyle': '-'})
        
        latent_dims = [item['latent_dim'] for item in items]
        all_latent_dims.update(latent_dims)
        dpp_scores = [item['dpp_avg'] for item in items]
        
        feasibility_perc = []
        avg_constraint_violation = []
        avg_constraint_violation_std = []
        optimality_scores = []
        optimality_means = []
        optimality_stds = []
        
        for item in items:
            # Feasibility
            total_samples = len(item['O_mass'])
            if total_samples > 0:
                valid_mask = np.ones(total_samples, dtype=bool)
                for c_key in constraint_keys:
                    if c_key in item:
                        valid_mask &= (item[c_key] <= tol)
                num_feasible = np.sum(valid_mask)
                feasibility_perc.append((num_feasible / total_samples) * 100)
            else:
                feasibility_perc.append(0)
            
            # Relative Constraint Violation
            if total_samples > 0:
                all_norm_violations = np.array([(np.maximum(0, item[c] - tol)) / max_violations[c] for c in constraint_keys if c in item])
                if all_norm_violations.size > 0:
                    mean_violations_per_sample = np.mean(all_norm_violations, axis=0)
                    avg_constraint_violation.append(np.mean(mean_violations_per_sample))
                    avg_constraint_violation_std.append(np.std(mean_violations_per_sample))
                else:
                    avg_constraint_violation.append(0)
                    avg_constraint_violation_std.append(0)
            else:
                avg_constraint_violation.append(0)
                avg_constraint_violation_std.append(0)
            
            # Optimality
            O_mass = item['O_mass']
            O_drag = item['O_drag']
            valid_mask = np.ones(len(O_mass), dtype=bool)
            for c_key in constraint_keys:
                if c_key in item:
                    valid_mask &= (item[c_key] <= tol)
            
            final_obj = λ_mass * O_mass + λ_drag * O_drag
            if np.any(valid_mask):
                opt_scores = final_obj[valid_mask]
                optimality_scores.append(opt_scores)
                optimality_means.append(np.nanmean(opt_scores))
                optimality_stds.append(np.nanstd(opt_scores))
            else:
                optimality_scores.append(np.array([np.nan]))
                optimality_means.append(np.nan)
                optimality_stds.append(0)
        
        # Plot 1: DPP Score
        ax1.plot(latent_dims, dpp_scores, marker=style['marker'], linestyle=style['linestyle'], 
                color=style['color'], markersize=5, label=style['label'], zorder=3)
        ax1.scatter(latent_dims, dpp_scores, marker=style['marker'], color=style['color'], s=35, zorder=4)
        
        # Plot 2: Optimality (line + error bars, skip violins for clarity with multiple curves)
        ax2.plot(latent_dims, optimality_means, marker=style['marker'], linestyle=style['linestyle'], 
                color=style['color'], zorder=3)
        ax2.errorbar(latent_dims, optimality_means, yerr=optimality_stds, fmt='none', 
                    ecolor=style['color'], elinewidth=1, capsize=3, alpha=0.7, zorder=3)
        ax2.scatter(latent_dims, optimality_means, marker=style['marker'], color=style['color'], s=35, zorder=4)
        
        # Plot 3: Feasibility
        ax3.plot(latent_dims, feasibility_perc, marker=style['marker'], linestyle=style['linestyle'], 
                color=style['color'], zorder=3)
        ax3.scatter(latent_dims, feasibility_perc, marker=style['marker'], color=style['color'], s=35, zorder=4)
        
        # Plot 4: Relative Avg Constraint Violation
        ax4.plot(latent_dims, avg_constraint_violation, marker=style['marker'], linestyle=style['linestyle'], 
                color=style['color'], zorder=3)
        ax4.errorbar(latent_dims, avg_constraint_violation, yerr=avg_constraint_violation_std, 
                    fmt='none', ecolor=style['color'], elinewidth=1, capsize=3, alpha=0.7, zorder=3)
        ax4.scatter(latent_dims, avg_constraint_violation, marker=style['marker'], color=style['color'], s=35, zorder=4)
    
    ax1.set_ylabel('DPP Score')
    ax1.legend(loc='best', frameon=True, fontsize=8)
    
    ax2.set_ylabel('Objective')
    
    ax3.set_ylabel('Feasible (\%)')
    ax3.set_ylim(0, 105)
    
    ax4.axhline(y=0, color='green', alpha=0.5, zorder=1, linestyle='-', linewidth=2)
    ax4.set_ylabel('Rel. Constr. Viol.')
    ax4.set_xlabel(r'Latent Dimension, dim($z$)')
    ax4.set_ylim(bottom=-0.001)
    
    sorted_dims = sorted(all_latent_dims)
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_xticks(sorted_dims)
    
    for ax in [ax1, ax2, ax3]:
        ax.tick_params(axis='x', which='both', labelbottom=False)
    
    ax4.set_xticklabels([str(d) for d in sorted_dims])
    
    fig.align_ylabels([ax1, ax2, ax3, ax4])
    
    return fig, {}

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import os
import json
from UAV.experiments_postprocess.latex_params import text_width, rc_params, color_map, get_experiment_label, marker_map, line_map
from UAV.opti_params import get_opti_case
from adjustText import adjust_text
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch
import matplotlib.transforms as transforms

local_rc_params = rc_params.copy()

def create_errorbar_marker():
    """Create a custom marker using an H rotated 90 degrees clockwise"""
    # Create text path for H (9pt, normal weight)
    text_path = TextPath((0, 0), 'H', size=4, prop={'weight': 'light'})
    
    bbox = text_path.get_extents()
    
    text_path = TextPath((-bbox.width/2, -bbox.height/2), 'H', size=4, prop={'weight': 'light'})
    
    # Rotate 90 degrees clockwise (-90 degrees)
    rotation = transforms.Affine2D().rotate_deg(-90)
    text_path = rotation.transform_path(text_path)
    
    return text_path

def plot_compact_opt_vs_diversity(obj_and_constr_results, 
                           textwidth_factor,
                           mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False,
                           gap_between_data_and_models=0.1, compact=False,
                           fig_width_inches=None, fig_height_inches=None,
                           optimality_lims=(1.5, 16), legend_loc="above", fill=False, legend_mode=None):
    
    plt.rcParams.update(local_rc_params)
    
    data_to_plot = []
    
    dpp_values = {}
    for exp_name, exp_results in obj_and_constr_results.items():
        if 'dpp_avg' in exp_results:
            dpp_values[exp_name] = exp_results['dpp_avg']

    metrics_config = {
        'Mass': {'enabled': mass, 'key': 'mass'},
        'Drag': {'enabled': drag, 'key': 'drag'},
        'Adequate Lift': {'enabled': lift, 'key': 'lift'},
        'Internals Placement': {'enabled': box_pl, 'key': 'box_pl'},
        'Bounding Box': {'enabled': bb, 'key': 'bb'},
        'Wings XYZ': {'enabled': wx, 'key': 'wx'},
        'Wings Dihedral': {'enabled': di, 'key': 'di'},
        'Lift Tolerance': {'enabled': lift_tol, 'key': 'lift_tol'},
        'Wings XYZ Tolerance': {'enabled': wx_tol, 'key': 'wx_tol'},
        'Wings Dihedral Tolerance': {'enabled': di_tol, 'key': 'di_tol'}
    }

    active_metrics = {label: config for label, config in metrics_config.items() if config['enabled']}

    n_valid_per_exp = {}
    # Threshold for considering constraints "valid" (numerical tolerance)
    valid_threshold = 1e-3
    
    # Assume 10 runs with 1000 samples each
    n_runs = 10
    samples_per_run = 1000
    
    for exp_name, exp_results in obj_and_constr_results.items():
        required_constraints = ['C_di_tol', 'C_wx_tol', 'C_bb', 'C_lift_tol', 'C_box_pl']
        if all(key in exp_results for key in required_constraints):
            C_di_tol = exp_results['C_di_tol']
            C_wx_tol = exp_results['C_wx_tol'] 
            C_bb = exp_results['C_bb']
            C_lift_tol = exp_results['C_lift_tol']
            C_box_pl = exp_results['C_box_pl']
            
            valid_mask = (C_di_tol <= valid_threshold) & (C_wx_tol <= valid_threshold) & (C_bb <= valid_threshold) & (C_lift_tol <= valid_threshold) & (C_box_pl <= valid_threshold)
            n_valid = np.sum(valid_mask)
            total_samples = len(C_di_tol)
            
            per_run_feasibility = []
            if total_samples == n_runs * samples_per_run:
                for run_idx in range(n_runs):
                    start_idx = run_idx * samples_per_run
                    end_idx = start_idx + samples_per_run
                    run_valid_mask = valid_mask[start_idx:end_idx]
                    run_feasibility = (np.sum(run_valid_mask) / samples_per_run * 100)
                    per_run_feasibility.append(run_feasibility)
                
                best_run_feasibility = np.max(per_run_feasibility)
                worst_run_feasibility = np.min(per_run_feasibility)
            else:
                best_run_feasibility = None
                worst_run_feasibility = None
                per_run_feasibility = []
            
            n_valid_per_exp[exp_name] = {
                'n_valid': n_valid,
                'total_samples': total_samples,
                'percentage': (n_valid / total_samples * 100) if total_samples > 0 else 0,
                'best_run_percentage': best_run_feasibility,
                'worst_run_percentage': worst_run_feasibility,
                'all_run_percentages': per_run_feasibility,
                'threshold': valid_threshold
            }
        else:
            n_valid_per_exp[exp_name] = {
                'n_valid': 0,
                'total_samples': 0,
                'percentage': 0,
                'best_run_percentage': None,
                'worst_run_percentage': None,
                'all_run_percentages': [],  # Empty list for missing data
                'threshold': valid_threshold
            }

    print("Feasibility percentages per experiment:")
    for exp_name, data in n_valid_per_exp.items():
        print(f"  {exp_name}: {data['percentage']:.2f}% ({data['n_valid']}/{data['total_samples']})")

    # Track insertion order for legend ordering
    insertion_order = {}
    for idx, exp_name in enumerate(obj_and_constr_results.keys()):
        insertion_order[exp_name] = idx

    for exp_name, exp_results in obj_and_constr_results.items():
        case = exp_results.get('case')
        custom_label = exp_results.get('label')
        if custom_label is not None:
            exp_label = custom_label
        else:
            exp_label = get_experiment_label(exp_name, case, None)
        plot_index = exp_results.get('plot_index')
        model_type = exp_results.get('type') # <-- get model type
        color = exp_results.get('color')
        marker = exp_results.get('marker')
        linestyle = exp_results.get('linestyle')
        dpp_avg = exp_results.get('dpp_avg', 0)
        
        for metric_label, config in active_metrics.items():
            if config['key'] in exp_results:
                result = exp_results[config['key']]
                # Support either (values, unit) tuples or raw values
                if isinstance(result, tuple) and len(result) >= 1:
                    values = result[0]
                else:
                    values = result
                if hasattr(values, '__iter__') and not isinstance(values, str):
                    for value in values:
                        data_to_plot.append({
                            'Experiment': exp_label,
                            'ExperimentKey': exp_name,  # internal key for color
                            'ModelType': model_type, # <-- pass model type
                            'Metric': metric_label,
                            'Value': value,
                            'PlotIndex': plot_index,
                            'Color': color,
                            'Marker': marker,
                            'Linestyle': linestyle,
                            'DppAvg': dpp_avg,
                            'InsertionOrder': insertion_order[exp_name]
                        })

    if not data_to_plot:
        print("No data to plot for the selected metrics.")
        return plt.figure(), {}

    df = pd.DataFrame(data_to_plot)
    
    n_metrics = len(active_metrics)
    text_width_inches = text_width / 2.54 * textwidth_factor # Convert cm to inches
    if fig_width_inches is not None:
        text_width_inches = fig_width_inches
    
    if compact:
        if fig_height_inches is not None:
            height = fig_height_inches
        else:
            height = 2.5 # Decreased default height for side-by-side layout

        fig = plt.figure(figsize=(text_width_inches, height))
        
        from matplotlib.gridspec import GridSpec
        
        # Main GridSpec: 1 row, 2 columns with proper spacing, and top margin for legend
        gs_main = GridSpec(1, 2, figure=fig, width_ratios=[1, 1], wspace=0.25, top=0.88, bottom=0.2, left=0.08, right=0.98)
        
        ax_diversity = fig.add_subplot(gs_main[0, 0])       # Left: Optimality vs Diversity
        ax_constraints = fig.add_subplot(gs_main[0, 1])     # Right: Feasibility vs Diversity
        
        exp_info = df[['Experiment', 'ExperimentKey', 'ModelType', 'PlotIndex', 'DppAvg', 'Color', 'Marker', 'Linestyle', 'InsertionOrder']].drop_duplicates('ExperimentKey').sort_values('InsertionOrder')
        
        # --- Data Prep ---
        active_metric_keys = list(active_metrics.keys())
        metric_label = active_metric_keys[0]  # Use the first metric (usually Mass)
        
        means_by_key = {}
        dpp_by_key = {}
        labels_by_key = {}
        model_types_by_key = {}
        colors_by_key = {}
        markers_by_key = {}
        linestyles_by_key = {}
        percentiles_by_key = {}
        for _, exp_row in exp_info.iterrows():
            exp_key = exp_row['ExperimentKey']
            exp_label = exp_row['Experiment']
            model_type = exp_row['ModelType']
            dpp_avg = exp_row['DppAvg']
            color = exp_row['Color']
            marker = exp_row['Marker']
            linestyle = exp_row['Linestyle']
            dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Value'].dropna()
            if not dataset.empty:
                mean_val = np.mean(dataset)
                quantiles = np.percentile(dataset, [5, 95])
                means_by_key[exp_key] = mean_val
                percentiles_by_key[exp_key] = {'q5': quantiles[0], 'q95': quantiles[1]}
                dpp_by_key[exp_key] = dpp_avg
                labels_by_key[exp_key] = exp_label
                model_types_by_key[exp_key] = model_type
                colors_by_key[exp_key] = color
                markers_by_key[exp_key] = marker
                linestyles_by_key[exp_key] = linestyle

        label_groups = {}
        for exp_key, label in labels_by_key.items():
            if label not in label_groups:
                label_groups[label] = []
            label_groups[label].append(exp_key)

        import matplotlib.ticker as mticker
        
        # --- Plot 1: Optimality vs Diversity (Left) ---
        ax_diversity.set_xlabel('DPP Score ($\\downarrow$)', fontsize=rc_params['axes.labelsize'])
        ax_diversity.set_ylabel('Performance ($\\downarrow$)', fontsize=rc_params['axes.labelsize'], labelpad=0)
        ax_diversity.set_yscale('log')
        
        ax_diversity.set_ylim(optimality_lims[0], optimality_lims[1])
        yticks = [2, 3, 4, 6, 10]
        ax_diversity.set_yticks(yticks)
        formatter = mticker.ScalarFormatter()
        formatter.set_scientific(False)
        ax_diversity.yaxis.set_major_formatter(formatter)
        ax_diversity.yaxis.set_minor_formatter(mticker.NullFormatter())
        
        legend_elements = []
        legend_labels = []
        legend_model_types = []
        seen_label_symbol_combos = set()

        for label, exp_keys in label_groups.items():
            dpps = [dpp_by_key[k] for k in exp_keys]
            means = [means_by_key[k] for k in exp_keys]
            
            sorted_pairs = sorted(zip(dpps, means))
            dpps_sorted, means_sorted = zip(*sorted_pairs) if sorted_pairs else ([], [])

            first_key = exp_keys[0]
            model_type = model_types_by_key[first_key]
            custom_color = colors_by_key.get(first_key)
            custom_marker = markers_by_key.get(first_key)
            custom_linestyle = linestyles_by_key.get(first_key)

            if custom_color is not None:
                color = custom_color
            else:
                color = color_map.get(model_type, 'black')
            
            if custom_marker is not None:
                marker = custom_marker
            elif 'alm_gd' in model_type.lower() and '100' in label:
                marker = '*'
            else:
                marker = marker_map.get(model_type, 'o')
            
            if custom_linestyle is not None:
                line = custom_linestyle
            else:
                line = line_map.get(model_type, '-')

            if len(dpps_sorted) > 1:
                ax_diversity.plot(dpps_sorted, means_sorted, linestyle=line, color=color, zorder=3, linewidth=1, alpha=0.7)
                
                # Add thin lines for P5 and P95 for joint model
                if 'joint_model' in model_type.lower():
                    q5_values = [percentiles_by_key[k]['q5'] for k in exp_keys]
                    q95_values = [percentiles_by_key[k]['q95'] for k in exp_keys]
                    sorted_q5 = [q5_values[i] for i in sorted(range(len(dpps)), key=lambda i: dpps[i])]
                    sorted_q95 = [q95_values[i] for i in sorted(range(len(dpps)), key=lambda i: dpps[i])]
                    ax_diversity.plot(dpps_sorted, sorted_q5, linestyle=line, color=color, linewidth=0.5, alpha=0.5, zorder=2)
                    ax_diversity.plot(dpps_sorted, sorted_q95, linestyle=line, color=color, linewidth=0.5, alpha=0.5, zorder=2)

            for i, exp_key in enumerate(exp_keys):
                dpp = dpp_by_key[exp_key]
                mean = means_by_key[exp_key]
                q5 = percentiles_by_key[exp_key]['q5']
                q95 = percentiles_by_key[exp_key]['q95']
                
                if 'alm_gd' in model_type.lower():
                    # ALM-GD: show full 5-95 error bars
                    yerr = [[mean - q5], [q95 - mean]]
                    ax_diversity.errorbar(dpp, mean, yerr=yerr, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)
                elif 'joint_model' in model_type.lower():
                    # Joint model: show error bar only for single points, otherwise lines are shown
                    if len(exp_keys) == 1:
                        yerr = [[mean - q5], [q95 - mean]]
                        ax_diversity.errorbar(dpp, mean, yerr=yerr, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)
                else:
                    # SOTA models: show 5-95 error bars
                    yerr = [[mean - q5], [q95 - mean]]
                    ax_diversity.errorbar(dpp, mean, yerr=yerr, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)

                scatter_point = ax_diversity.scatter(dpp, mean, marker=marker, color=color, s=20, zorder=4, label=label)

                if i == 0:
                    label_symbol_combo = (label, model_type)
                    if label_symbol_combo not in seen_label_symbol_combos:
                        legend_elements.append(scatter_point)
                        legend_labels.append(label)
                        legend_model_types.append(model_type)
                        seen_label_symbol_combos.add(label_symbol_combo)
        
        from matplotlib.lines import Line2D
        jm_color = color_map.get('joint_model', '#1f77b4')
        jm_line = line_map.get('joint_model', '--')
        almgd_color = color_map.get('alm_gd', 'purple')
        errorbar_marker = create_errorbar_marker()
        
        perf_legend_elements = [
            Line2D([0], [0], color='gray', linestyle='', marker=errorbar_marker, markersize=6, 
                   markerfacecolor='gray', markeredgecolor='none', label='$P_{5}$–$P_{95}$'),
            Line2D([0], [0], color=jm_color, linestyle=jm_line, linewidth=0.5, alpha=0.5, 
                   label='$P_{5}$–$P_{95}$')
        ]
        # Only show legend now if it's going above (not inside plots)
        if legend_loc == "above":
            ax_diversity.legend(handles=perf_legend_elements, loc='upper right', fontsize=6, frameon=False)
        
        # --- Plot 2: Feasibility vs Diversity (Right) ---
        ax_constraints.set_xlabel('DPP Score ($\\downarrow$)', fontsize=rc_params['axes.labelsize'])
        ax_constraints.set_ylabel('Feasibility ($\\uparrow$)', fontsize=rc_params['axes.labelsize'], labelpad=0)
 
        # Format feasibility axis with percentages (values are already in percentage, so decimals=0)
        ax_constraints.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))

        # Group data by label AND color for line plotting (to separate DFJM A, B, C)
        feas_dpp_by_label = {}
        for exp_key, exp_label in labels_by_key.items():
            if exp_key in n_valid_per_exp and exp_key in dpp_by_key:
                color_key = colors_by_key.get(exp_key)
                marker_key = markers_by_key.get(exp_key)
                linestyle_key = linestyles_by_key.get(exp_key)
                group_key = (exp_label, color_key)
                
                if group_key not in feas_dpp_by_label:
                    feas_dpp_by_label[group_key] = {
                        'label': exp_label,
                        'dpps': [],
                        'percentages': [],
                        'best_percentages': [],
                        'worst_percentages': [],
                        'all_seeds_percentages': [],  # Store all seed data for each experiment
                        'exp_keys': [],
                        'model_type': model_types_by_key[exp_key],
                        'color': color_key,
                        'marker': marker_key,
                        'linestyle': linestyle_key
                    }
                feas_dpp_by_label[group_key]['dpps'].append(dpp_by_key[exp_key])
                feas_dpp_by_label[group_key]['percentages'].append(n_valid_per_exp[exp_key]['percentage'])
                feas_dpp_by_label[group_key]['best_percentages'].append(n_valid_per_exp[exp_key].get('best_run_percentage'))
                feas_dpp_by_label[group_key]['worst_percentages'].append(n_valid_per_exp[exp_key].get('worst_run_percentage'))
                feas_dpp_by_label[group_key]['all_seeds_percentages'].append(n_valid_per_exp[exp_key].get('all_run_percentages', []))
                feas_dpp_by_label[group_key]['exp_keys'].append(exp_key)

        for group_key, data in feas_dpp_by_label.items():
            label = data['label']
            dpps = data['dpps']
            percentages = data['percentages']
            best_percentages = data['best_percentages']
            worst_percentages = data['worst_percentages']
            exp_keys = data['exp_keys']
            model_type = data['model_type']
            custom_color = data['color']
            custom_marker = data['marker']
            custom_linestyle = data['linestyle']
            
            sorted_indices = np.argsort(dpps)
            dpps_sorted = [dpps[i] for i in sorted_indices]
            percentages_sorted = [percentages[i] for i in sorted_indices]
            
            color = custom_color if custom_color is not None else color_map.get(model_type, 'black')
            
            if custom_marker is not None:
                marker = custom_marker
            elif 'alm_gd' in model_type.lower() and '100' in label:
                marker = '*'
            else:
                marker = marker_map.get(model_type, 'o')
            
            if custom_linestyle is not None:
                line = custom_linestyle
            else:
                line = line_map.get(model_type, '-')
            
            if len(dpps_sorted) > 1:
                ax_constraints.plot(dpps_sorted, percentages_sorted, linestyle=line, color=color, zorder=3, linewidth=1, alpha=0.7)
                
                # Plot thin lines for best/worst seeds for joint model
                if 'joint_model' in model_type.lower():
                    
                    # Filter out None values and keep track of valid indices
                    valid_indices = [i for i in range(len(best_percentages)) 
                                   if best_percentages[i] is not None and worst_percentages[i] is not None]
                    
                    if len(valid_indices) > 1:
                        valid_dpps = [dpps[i] for i in valid_indices]
                        valid_best = [best_percentages[i] for i in valid_indices]
                        valid_worst = [worst_percentages[i] for i in valid_indices]
                        
                        valid_sorted_indices = np.argsort(valid_dpps)
                        valid_dpps_sorted = [valid_dpps[i] for i in valid_sorted_indices]
                        valid_best_sorted = [valid_best[i] for i in valid_sorted_indices]
                        valid_worst_sorted = [valid_worst[i] for i in valid_sorted_indices]
                        
                        ax_constraints.plot(valid_dpps_sorted, valid_best_sorted, linestyle=line, 
                                          color=color, linewidth=0.5, alpha=0.5, zorder=2)
                        ax_constraints.plot(valid_dpps_sorted, valid_worst_sorted, linestyle=line, 
                                          color=color, linewidth=0.5, alpha=0.5, zorder=2)
                        
            
            for i in range(len(dpps)):
                dpp = dpps[i]
                perc = percentages[i]
                best_perc = best_percentages[i]
                worst_perc = worst_percentages[i]
                
                # Add error bars for SOTA models and single-point joint models
                if not ('alm_gd' in model_type.lower()):
                    # For joint model with single point, or any SOTA model
                    if best_perc is not None and worst_perc is not None:
                        # Only show error bar if not already showing as lines (i.e., single point)
                        if not ('joint_model' in model_type.lower() and len(dpps_sorted) > 1):
                            yerr = [[perc - worst_perc], [best_perc - perc]]
                            ax_constraints.errorbar(dpp, perc, yerr=yerr, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)
                
                ax_constraints.scatter(dpp, perc, color=color, marker=marker, s=20, zorder=4)
        
        # Add legend to bottom plot - dynamically build based on which groups have lines
        errorbar_marker = create_errorbar_marker()
        feas_legend_elements = []
        
        # Add legend entry for joint model best/worst lines (just one entry, not per group)
        has_jm_lines = any('joint_model' in data['model_type'].lower() and len(data['dpps']) > 1 
                          for data in feas_dpp_by_label.values())
        if has_jm_lines:
            jm_color = color_map.get('joint_model', '#1f77b4')
            jm_line = line_map.get('joint_model', '--')
            feas_legend_elements.append(
                Line2D([0], [0], color=jm_color, linestyle=jm_line, linewidth=0.5, alpha=0.5, 
                       label='Best/Worst Seed')
            )
        
        has_sota = any('joint_model' not in data['model_type'].lower() and 'alm_gd' not in data['model_type'].lower() 
                       for data in feas_dpp_by_label.values())
        if has_sota:
            feas_legend_elements.append(
                Line2D([0], [0], color='gray', linestyle='', marker=errorbar_marker, markersize=6, 
                       markerfacecolor='gray', markeredgecolor='none', label='Best/Worst Seed (Data-Driven)')
            )
        
        # Only show legend now if it's going above (not inside plots)
        if feas_legend_elements and legend_loc == "above":
            ax_constraints.legend(handles=feas_legend_elements, loc='lower right', fontsize=6, frameon=False)
        
        
    else:
        # Original non-compact plot behavior
        ncols = 3
        nrows = (n_metrics + ncols - 1) // ncols

        if fig_height_inches is not None:
            height = fig_height_inches
        else:
            height = nrows * 3

        fig, axes_grid = plt.subplots(nrows, ncols, figsize=(text_width_inches, height), sharey=False, squeeze=False, constrained_layout=True)
        axes = axes_grid.flatten()

        exp_info = df[['Experiment', 'ExperimentKey', 'ModelType', 'PlotIndex', 'DppAvg', 'Color', 'Marker', 'Linestyle', 'InsertionOrder']].drop_duplicates('ExperimentKey').sort_values('InsertionOrder')

        active_metric_keys = list(active_metrics.keys())
        for i, ax in enumerate(axes):
            if i >= n_metrics:
                ax.axis('off')
                continue

            metric_label = active_metric_keys[i]
            
            ax.set_title(metric_label)
            # No units for raw constraints/objects
            ax.set_ylabel('')
            ax.set_xlabel('Diversity (DPP)')
            
            means_by_key = {}
            p5_by_key = {}
            p95_by_key = {}
            dpp_by_key = {}
            labels_by_key = {}
            model_types_by_key = {}
            colors_by_key = {}
            markers_by_key = {}
            linestyles_by_key = {}
            for _, exp_row in exp_info.iterrows():
                exp_key = exp_row['ExperimentKey']
                exp_label = exp_row['Experiment']
                model_type = exp_row['ModelType']
                dpp_avg = exp_row['DppAvg']
                color = exp_row['Color']
                marker = exp_row['Marker']
                linestyle = exp_row['Linestyle']
                dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Value'].dropna()
                if not dataset.empty:
                    mean_val = np.mean(dataset)
                    p5_val = np.percentile(dataset, 5)
                    p95_val = np.percentile(dataset, 95)
                    means_by_key[exp_key] = mean_val
                    p5_by_key[exp_key] = p5_val
                    p95_by_key[exp_key] = p95_val
                    dpp_by_key[exp_key] = dpp_avg
                    labels_by_key[exp_key] = exp_label
                    model_types_by_key[exp_key] = model_type
                    colors_by_key[exp_key] = color
                    markers_by_key[exp_key] = marker
                    linestyles_by_key[exp_key] = linestyle

            legend_elements = []
            legend_labels = []
            seen_label_symbol_combos = set()

            label_groups = {}
            for exp_key, label in labels_by_key.items():
                if label not in label_groups:
                    label_groups[label] = []
                label_groups[label].append(exp_key)

            for label, exp_keys in label_groups.items():
                dpps = [dpp_by_key[k] for k in exp_keys]
                means = [means_by_key[k] for k in exp_keys]
                p5s = [p5_by_key[k] for k in exp_keys]
                p95s = [p95_by_key[k] for k in exp_keys]
            
                sorted_pairs = sorted(zip(dpps, means, p5s, p95s))
                if sorted_pairs:
                    dpps_sorted, means_sorted, p5s_sorted, p95s_sorted = zip(*sorted_pairs)
                else:
                    dpps_sorted, means_sorted, p5s_sorted, p95s_sorted = [], [], [], []

                first_key = exp_keys[0]
                model_type = model_types_by_key[first_key]
                custom_color = colors_by_key.get(first_key)
                custom_marker = markers_by_key.get(first_key)
                custom_linestyle = linestyles_by_key.get(first_key)

                if custom_color is not None:
                    color = custom_color
                else:
                    color = color_map.get(model_type, 'black')
                
                if custom_marker is not None:
                    marker = custom_marker
                else:
                    marker = marker_map.get(model_type, 'o')
                
                if custom_linestyle is not None:
                    line = custom_linestyle
                else:
                    line = line_map.get(model_type, '-')

                if fill and len(dpps_sorted) > 1:
                    ax.fill_between(dpps_sorted, p5s_sorted, p95s_sorted, color=color, alpha=0.1, zorder=2)

                if len(dpps_sorted) > 1:
                    ax.plot(dpps_sorted, means_sorted, linestyle=line, color=color, zorder=3, linewidth=1, alpha=0.7)

                scatter = ax.scatter(dpps, means, marker=marker, color=color, s=20, zorder=4, label=label)
                label_symbol_combo = (label, model_type)
                if label_symbol_combo not in seen_label_symbol_combos:
                    legend_elements.append(scatter)
                    legend_labels.append(label)
                    seen_label_symbol_combos.add(label_symbol_combo)

        
        # Add diversity guide at the top of the second subplot
        if n_metrics > 1:
            second_ax = axes[1]
            second_ax.text(0.03, 0.8, r'$\leftarrow$ High Diversity', ha='left', va='center', fontsize=7, transform=second_ax.transAxes)
            second_ax.text(0.97, 0.8, r'Low Diversity $\rightarrow$', ha='right', va='center', fontsize=7, transform=second_ax.transAxes)

    # Extract case name from obj_and_constr_results data (which is a dict of a fresh forward pass of experiment optimized parameters)
    case_name = None
    for exp_results in obj_and_constr_results.values():
        if 'case' in exp_results:
            case_name = exp_results['case']
            break
    
    sample_data = {}
    if case_name:
        (λ_mass, λ_drag, cargo_mass_const, volume_requirements_const, 
            V_const, alt_const, train_joint_on_opti_case_only) = get_opti_case(case_name)
        
        sample_data = {
            "case_name": case_name,
            "case_type": case_name.split('_')[1] if '_' in case_name else case_name,  # Extract 'a' or 'b' from case_1_a, case_1_b, etc.
            "methods": {},
            "total_samples": 0,
            "n_valid_per_exp": n_valid_per_exp
        }
        
        sample_data["case_parameters"] = {
            "lambda_mass": float(λ_mass),
            "lambda_drag": float(λ_drag),
            "train_joint_on_opti_case_only": bool(train_joint_on_opti_case_only)
        }
        
        # Add specific constraints for case b scenarios
        case_type = sample_data["case_type"]
        if case_type == 'b' or train_joint_on_opti_case_only:
            sample_data["case_parameters"].update({
                "cargo_mass_const": float(cargo_mass_const),
                "V_const": float(V_const),
                "alt_const": float(alt_const),
                "volume_requirements_const": np.round(1000*volume_requirements_const, 0).tolist() if hasattr(volume_requirements_const, 'tolist') else list(volume_requirements_const)
            })
        
        total_samples = 0
        for exp_name, exp_results in obj_and_constr_results.items():
            # Get sample count from the length of any data array (using mass as reference)
            if 'mass' in exp_results:
                sample_count = len(exp_results['mass'][0])  # [0] to get the values array, not the unit
                exp_label = get_experiment_label(exp_name, case_name, exp_results.get('label'))
                sample_data["methods"][exp_label] = sample_count
                total_samples += sample_count
        
        sample_data["total_samples"] = total_samples

    if n_metrics > 0 and 'legend_elements' in locals() and legend_elements:
        if compact and legend_loc in ["left_plot", "right_plot"]:
            # Place legend inside one of the plots, combining with performance/feasibility legends
            if legend_loc == "left_plot":
                # Combine main experiment legend with performance legend (P5-P95)
                combined_handles = legend_elements + perf_legend_elements
                combined_labels = legend_labels + [elem.get_label() for elem in perf_legend_elements]
                ax_diversity.legend(combined_handles, combined_labels, loc='best', fontsize=6, frameon=False)
                # Still show feasibility legend in right plot independently
                if feas_legend_elements:
                    ax_constraints.legend(handles=feas_legend_elements, loc='lower right', fontsize=6, frameon=False)
            else:  # legend_loc == "right_plot"
                # Combine main experiment legend with feasibility legend (Best/Worst Seed)
                combined_handles = legend_elements + feas_legend_elements
                combined_labels = legend_labels + [elem.get_label() for elem in feas_legend_elements]
                ax_constraints.legend(combined_handles, combined_labels, loc='best', fontsize=6, frameon=False)
                # Still show performance legend in left plot independently
                ax_diversity.legend(handles=perf_legend_elements, loc='upper right', fontsize=6, frameon=False)
        else:
            # Default behavior: place legend above the figure
            import math
            
            base_y = 0.9 if compact else 1.0
            
            # Calculate row height offset in figure coordinates
            # Assume ~0.16 inches per row for 6pt font with padding
            row_height_inches = 0.16
            fig_height = fig.get_figheight()
            row_offset = row_height_inches / fig_height
            
            if legend_mode == 'leftaligned':
                # Sort into 3 rows by model type
                # Row 1 (top): ALM-GD, BayesOpt
                # Row 2 (middle): cVAE, DDPM, GAN types, VAE
                # Row 3 (bottom): Joint Model
                
                row1_elems, row1_labels = [], []
                row2_elems, row2_labels = [], []
                row3_elems, row3_labels = [], []
                
                for elem, label, mtype in zip(legend_elements, legend_labels, legend_model_types):
                    mtype_lower = mtype.lower()
                    if 'alm_gd' in mtype_lower or 'bayesopt' in mtype_lower:
                        row1_elems.append(elem)
                        row1_labels.append(label)
                    elif 'joint_model' in mtype_lower:
                        row3_elems.append(elem)
                        row3_labels.append(label)
                    else:  # cvae, ddpm, mdd_gan, do_gan, ot_gan, vae, etc.
                        row2_elems.append(elem)
                        row2_labels.append(label)
                
                # Place legends centered at 0.28 (bottom to top)
                if row3_elems:
                    fig.legend(row3_elems, row3_labels, loc='lower center', ncol=len(row3_labels), 
                              bbox_to_anchor=(0.28, base_y), frameon=False, fontsize=6)
                if row2_elems:
                    fig.legend(row2_elems, row2_labels, loc='lower center', ncol=len(row2_labels), 
                              bbox_to_anchor=(0.28, base_y + row_offset), frameon=False, fontsize=6)
                if row1_elems:
                    fig.legend(row1_elems, row1_labels, loc='lower center', ncol=len(row1_labels), 
                              bbox_to_anchor=(0.28, base_y + 2*row_offset), frameon=False, fontsize=6)
            else:
                # Original 2-row centered layout
                n_items = len(legend_labels)
                ncol = math.ceil(n_items / 2)
                
                # Split items to center each row independently
                elems1 = legend_elements[:ncol]
                labs1 = legend_labels[:ncol]
                elems2 = legend_elements[ncol:]
                labs2 = legend_labels[ncol:]
                
                if elems2:
                    # Two rows - plot independently to center both
                    # Bottom row
                    fig.legend(elems2, labs2, loc='lower center', ncol=len(labs2), 
                              bbox_to_anchor=(0.5, base_y), frameon=False, fontsize=6)
                    # Top row
                    fig.legend(elems1, labs1, loc='lower center', ncol=len(labs1), 
                              bbox_to_anchor=(0.5, base_y + row_offset), frameon=False, fontsize=6)
                else:
                    # Single row
                    fig.legend(elems1, labs1, loc='lower center', ncol=len(labs1), 
                              bbox_to_anchor=(0.5, base_y), frameon=False, fontsize=6)
    
    return fig, sample_data

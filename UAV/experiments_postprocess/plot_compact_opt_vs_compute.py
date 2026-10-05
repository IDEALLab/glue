import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import os
import json
import matplotlib.ticker as mticker
from UAV.experiments_postprocess.latex_params import text_width, rc_params, color_map, get_experiment_label, marker_map, line_map
from UAV.opti_params import get_opti_case
import warnings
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

def plot_compact_opt_vs_compute(obj_and_constr_results, 
                          textwidth_factor, height,
                          mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False,
                          gap_between_data_and_models=0.1, compact=True, opt_ylims=[None, None], legend_mode=None):
    
    plt.rcParams.update(local_rc_params)
    
    data_to_plot = []
    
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
            
            # Count samples where all constraints are valid (within threshold)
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
                # If total samples don't match expected, set None
                best_run_feasibility = None
                worst_run_feasibility = None
            
            n_valid_per_exp[exp_name] = {
                'n_valid': n_valid,
                'total_samples': total_samples,
                'percentage': (n_valid / total_samples * 100) if total_samples > 0 else 0,
                'best_run_percentage': best_run_feasibility,
                'worst_run_percentage': worst_run_feasibility,
                'threshold': valid_threshold
            }
        else:
            n_valid_per_exp[exp_name] = {
                'n_valid': 0,
                'total_samples': 0,
                'percentage': 0,
                'best_run_percentage': None,
                'worst_run_percentage': None,
                'threshold': valid_threshold
            }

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
        avg_total_gflops = exp_results.get('avg_total_gflops')
        avg_gflops_per_sample = exp_results.get('avg_gflops_per_sample')
        epochs = exp_results.get('epochs')
        total_bxi = exp_results.get('total_bxi')
        
        for metric_label, config in active_metrics.items():
            if config['key'] in exp_results:
                result = exp_results[config['key']]
                # Support either (values, unit) tuples or raw values
                if isinstance(result, tuple) and len(result) >= 1:
                    values = result[0]
                else:
                    values = result
                # We expect values to be an array/tensor, not a scalar
                if not hasattr(values, '__iter__') or isinstance(values, str):
                    raise ValueError(f"Expected array/tensor for experiment '{exp_name}' with key '{config['key']}', got scalar value")
                if total_bxi is None:
                    raise ValueError(f"TotalBxi data is missing for experiment '{exp_name}'")

                for i, value in enumerate(values):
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
                        'AvgTotalGflops': avg_total_gflops,
                        'AvgGflopsPerSample': avg_gflops_per_sample,
                        'TotalBxi': float(total_bxi) if not hasattr(total_bxi, 'item') else total_bxi.item(),
                        'Epochs': epochs
                    })

    if not data_to_plot:
        print("No data to plot for the selected metrics.")
        return plt.figure(), {}

    df = pd.DataFrame(data_to_plot)
    
    n_metrics = len(active_metrics)
    text_width_inches = text_width / 2.54 * textwidth_factor # Convert cm to inches
    
    if compact:
        if height is None:
            height = 4.5

        fig = plt.figure(figsize=(text_width_inches, height))
        
        from matplotlib.gridspec import GridSpec
        
        # Main GridSpec: 2 rows, 2 columns with top margin for legend
        gs_main = GridSpec(2, 2, figure=fig, width_ratios=[1, 1], wspace=0.12, 
                          height_ratios=[1, 1], hspace=0.25, top=0.88, bottom=0.12, left=0.12, right=0.95)
        
        # Create the four axes, sharing x-axes within columns
        ax_constraints_tflops = fig.add_subplot(gs_main[1, 0])
        ax_constraints_bxi = fig.add_subplot(gs_main[1, 1])
        ax_optimality_tflops = fig.add_subplot(gs_main[0, 0], sharex=ax_constraints_tflops)
        ax_optimality_bxi = fig.add_subplot(gs_main[0, 1], sharex=ax_constraints_bxi)
                
        # --- Aggregation function for BXI ---
        def calculate_total_bxi(series):
            return float(series.iloc[0])

        exp_info = df.groupby('ExperimentKey').agg(
            Experiment=('Experiment', 'first'),
            ModelType=('ModelType', 'first'),
            PlotIndex=('PlotIndex', 'first'),
            Color=('Color', 'first'),
            Marker=('Marker', 'first'),
            Linestyle=('Linestyle', 'first'),
            AvgTotalGflops=('AvgTotalGflops', 'first'),
            TotalBxi=('TotalBxi', calculate_total_bxi)
        ).reset_index()

        print("\n--- Aggregated Experiment Info ---")
        print(exp_info[['Experiment', 'AvgTotalGflops', 'TotalBxi']])
        print("---------------------------------\n")

        # --- Helper function for plotting a single axis ---
        def plot_axis(ax, x_axis_key, x_label, is_tflops=False, show_xlabel=True, show_xticklabels=True):
            if is_tflops:
                exp_info_sorted = exp_info.sort_values('AvgTotalGflops').copy()
                exp_info_sorted['x_values'] = exp_info_sorted['AvgTotalGflops'] / 1000  # Convert to TFLOPs
            else:
                exp_info_sorted = exp_info.sort_values('TotalBxi').copy()
                exp_info_sorted['x_values'] = exp_info_sorted['TotalBxi']

            if show_xlabel:
                ax.set_xlabel(x_label, fontsize=rc_params['axes.labelsize'])
            if not show_xticklabels:
                ax.tick_params(labelbottom=False)
            ax.set_xscale('log')

            metric_label = list(active_metrics.keys())[0]  # Assuming first metric for optimality

            means_by_key = {}
            stds_by_key = {}
            quantiles_by_key = {}
            x_vals_by_key = {}
            labels_by_key = {}
            model_types_by_key = {}
            colors_by_key = {}
            markers_by_key = {}
            linestyles_by_key = {}

            for _, exp_row in exp_info_sorted.iterrows():
                exp_key = exp_row['ExperimentKey']
                x_val = exp_row['x_values']
                if pd.isna(x_val):
                    continue
                
                dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Value'].dropna()
                if not dataset.empty:
                    means_by_key[exp_key] = np.mean(dataset)
                    stds_by_key[exp_key] = np.std(dataset)
                    quantiles = np.percentile(dataset, [5, 25, 75, 95])
                    quantiles_by_key[exp_key] = {'q5': quantiles[0], 'q25': quantiles[1], 'q75': quantiles[2], 'q95': quantiles[3]}
                    x_vals_by_key[exp_key] = x_val
                    labels_by_key[exp_key] = exp_row['Experiment']
                    model_types_by_key[exp_key] = exp_row['ModelType']
                    colors_by_key[exp_key] = exp_row['Color']
                    markers_by_key[exp_key] = exp_row['Marker']
                    linestyles_by_key[exp_key] = exp_row['Linestyle']

            label_groups = {}
            for exp_key, label in labels_by_key.items():
                if label not in label_groups:
                    label_groups[label] = []
                label_groups[label].append(exp_key)
        
            legend_elements = []
            legend_labels = []
            legend_model_types = []
            seen_label_symbol_combos = set()

            for label, exp_keys in label_groups.items():
                exp_keys_sorted = sorted(exp_keys, key=lambda k: x_vals_by_key[k])
            
                x_values_group = [x_vals_by_key[k] for k in exp_keys_sorted]
                y_values_group = [means_by_key[k] for k in exp_keys_sorted]
                y_errors_group = [stds_by_key[k] for k in exp_keys_sorted]
                q5_values_group = [quantiles_by_key[k]['q5'] for k in exp_keys_sorted]
                q25_values_group = [quantiles_by_key[k]['q25'] for k in exp_keys_sorted]
                q75_values_group = [quantiles_by_key[k]['q75'] for k in exp_keys_sorted]
                q95_values_group = [quantiles_by_key[k]['q95'] for k in exp_keys_sorted]
            
                custom_color = colors_by_key[exp_keys_sorted[0]]
                custom_marker = markers_by_key[exp_keys_sorted[0]]
                custom_linestyle = linestyles_by_key[exp_keys_sorted[0]]
                model_type = model_types_by_key[exp_keys_sorted[0]] # need this for marker and line
                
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
            
                if len(x_values_group) > 1:
                    ax.plot(x_values_group, y_values_group, linestyle=line, color=color, linewidth=1, alpha=0.7, zorder=3)
                
                if len(x_values_group) > 0:
                    # Quantiles (5-95)
                    ax.plot(x_values_group, q5_values_group, color=color, linestyle=line, linewidth=0.5, alpha=0.5, zorder=1)
                    ax.plot(x_values_group, q95_values_group, color=color, linestyle=line, linewidth=0.5, alpha=0.5, zorder=1)
                
                for i in range(len(x_values_group)):
                    x = x_values_group[i]
                    y = y_values_group[i]
                    exp_key = exp_keys_sorted[i]

                    # For single points, plot error bars for 5-95 percentile
                    if len(x_values_group) == 1:
                        dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Value'].dropna()
                        if len(dataset) > 1:
                            q5 = quantiles_by_key[exp_key]['q5']
                            q95 = quantiles_by_key[exp_key]['q95']
                            y_err = [[max(0, y - q5)], [max(0, q95 - y)]]
                            ax.errorbar(x, y, yerr=y_err, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)

                    legend_label = labels_by_key[exp_key]
                    scatter = ax.scatter(x, y, marker=marker, color=color, s=20, zorder=4, label=legend_label)
                    
                    model_type = model_types_by_key[exp_key]
                    label_symbol_combo = (legend_label, model_type)
                    if is_tflops and label_symbol_combo not in seen_label_symbol_combos:
                        legend_elements.append(scatter)
                        legend_labels.append(legend_label)
                        legend_model_types.append(model_type)
                        seen_label_symbol_combos.add(label_symbol_combo)
        
            return legend_elements, legend_labels, legend_model_types

        # --- Plot Optimality ---
        legend_elements, legend_labels, legend_model_types = plot_axis(ax_optimality_tflops, 'AvgTotalGflops', 'TFLOP', is_tflops=True, show_xlabel=False, show_xticklabels=False)
        ax_optimality_tflops.set_ylabel('Performance ($\\downarrow$)', fontsize=rc_params['axes.labelsize'])
        plot_axis(ax_optimality_bxi, 'TotalBxi', 'Number of Geometry Evaluations', show_xlabel=False, show_xticklabels=False)
        ax_optimality_bxi.tick_params(axis='y', labelleft=False)

        if opt_ylims[0] is not None or opt_ylims[1] is not None:
            ax_optimality_tflops.set_ylim(bottom=opt_ylims[0], top=opt_ylims[1])
            ax_optimality_bxi.set_ylim(bottom=opt_ylims[0], top=opt_ylims[1])

        ax_optimality_tflops.set_yscale('log')
        ax_optimality_bxi.set_yscale('log')

        yticks = [2, 3, 4, 6, 10]
        ax_optimality_tflops.set_yticks(yticks)
        ax_optimality_bxi.set_yticks(yticks)
        
        formatter = mticker.ScalarFormatter()
        formatter.set_scientific(False)
        ax_optimality_tflops.yaxis.set_major_formatter(formatter)
        ax_optimality_tflops.yaxis.set_minor_formatter(mticker.NullFormatter())
        
        # Add pseudo-legend for optimality plots
        from matplotlib.lines import Line2D
        # Use joint model style (blue with cross marker and dashed line)
        jm_color = color_map.get('joint_model', '#1f77b4')
        jm_marker = marker_map.get('joint_model', 'x')
        jm_line = line_map.get('joint_model', '--')
        almgd_color = color_map.get('alm_gd', 'purple')
        errorbar_marker = create_errorbar_marker()
        
        opt_legend_elements = [
            Line2D([0], [0], color=jm_color, linestyle=jm_line, linewidth=1, 
                   marker=jm_marker, markersize=5, label='Mean'),
            Line2D([0], [0], color=jm_color, linestyle=jm_line, linewidth=0.5,
                   alpha=0.5, label='$P_{5}$–$P_{95}$'),
            Line2D([0], [0], color=almgd_color, linestyle='', marker=errorbar_marker, markersize=6, 
                   markerfacecolor=almgd_color, markeredgecolor='none', 
                   label='$P_{5}$–$P_{95}$ (ALM-GD)')
        ]
        ax_optimality_tflops.legend(handles=opt_legend_elements, loc='upper center', fontsize=6, 
                                   frameon=False, ncol=3, columnspacing=1.0, bbox_to_anchor=(0.55, 1.0))

        # --- Helper for Constraints and Violations ---
        def plot_secondary_axes(ax_left, ax_right, y_label, y_stats_func, show_xlabel=True, show_xticklabels_left=True, show_xticklabels_right=True, yscale='linear', show_best_worst=False):
            # Left axis (TFLOPs)
            exp_info_tflops = exp_info.sort_values('AvgTotalGflops').copy()
            exp_info_tflops['x_values'] = exp_info_tflops['AvgTotalGflops'] / 1000

            y_values_tflops = []
            y_quantiles_tflops = []
            x_values_tflops = []
            colors_tflops_raw = []
            markers_tflops = []
            model_types_tflops = []
            labels_tflops = []
            datasets_tflops = []
            best_values_tflops = []
            worst_values_tflops = []

            for _, row in exp_info_tflops.iterrows():
                exp_key = row['ExperimentKey']
                stats = y_stats_func(exp_key)
                if stats is not None and not pd.isna(row['x_values']):
                    if show_best_worst and len(stats) == 6:
                        y_mean, y_std, quantiles, dataset, best_val, worst_val = stats
                    else:
                        y_mean, y_std, quantiles, dataset = stats[:4]
                        best_val = None
                        worst_val = None
                    
                    if y_mean is not None:
                        y_values_tflops.append(y_mean)
                        y_quantiles_tflops.append(quantiles)
                        datasets_tflops.append(dataset)
                        best_values_tflops.append(best_val)
                        worst_values_tflops.append(worst_val)
                        x_values_tflops.append(row['x_values'])
                        model_types_tflops.append(row['ModelType'])
                        labels_tflops.append(row['Experiment'])
                        colors_tflops_raw.append(row['Color'])
                        markers_tflops.append(marker_map.get(row['ModelType'], 'o'))

            label_groups = {}
            for i, label in enumerate(labels_tflops):
                if label not in label_groups: label_groups[label] = []
                label_groups[label].append(i)

            for label, indices in label_groups.items():
                group_x = [x_values_tflops[i] for i in indices]
                group_y = [y_values_tflops[i] for i in indices]
                group_quantiles = [y_quantiles_tflops[i] for i in indices] if y_quantiles_tflops else None
                group_datasets = [datasets_tflops[i] for i in indices]
                group_best = [best_values_tflops[i] for i in indices] if show_best_worst else None
                group_worst = [worst_values_tflops[i] for i in indices] if show_best_worst else None
                model_type = model_types_tflops[indices[0]]
                custom_color = colors_tflops_raw[indices[0]]
                
                if custom_color is not None:
                    color = custom_color
                else:
                    color = color_map.get(model_type, 'black')
                marker = marker_map.get(model_type, 'o')
                line = line_map.get(model_type, '-')

                if len(indices) > 1:
                    sorted_indices = np.argsort(group_x)
                    ax_left.plot(np.array(group_x)[sorted_indices], np.array(group_y)[sorted_indices],
                               linestyle=line, color=color, linewidth=1, alpha=0.7, zorder=3)
                
                if show_best_worst and group_best and group_worst and all(v is not None for v in group_best) and all(v is not None for v in group_worst):
                    if len(group_x) > 1:
                        sorted_indices = np.argsort(group_x)
                        ax_left.plot(np.array(group_x)[sorted_indices], np.array(group_best)[sorted_indices],
                                   linestyle=line, color=color, linewidth=0.5, alpha=0.5, zorder=2)
                        ax_left.plot(np.array(group_x)[sorted_indices], np.array(group_worst)[sorted_indices],
                                   linestyle=line, color=color, linewidth=0.5, alpha=0.5, zorder=2)

                if group_quantiles and all(q is not None for q in group_quantiles):
                    q5 = [q['q5'] for q in group_quantiles]
                    q25 = [q['q25'] for q in group_quantiles]
                    q75 = [q['q75'] for q in group_quantiles]
                    q95 = [q['q95'] for q in group_quantiles]
                    
                    if len(group_x) > 0:
                        ax_left.plot(group_x, q5, color=color, linestyle=line, linewidth=0.5, alpha=0.5, zorder=1)
                        ax_left.plot(group_x, q95, color=color, linestyle=line, linewidth=0.5, alpha=0.5, zorder=1)

                for i, (x, y, dataset) in enumerate(zip(group_x, group_y, group_datasets)):
                    # For single points, plot error bars to show distribution
                    if len(indices) == 1 and dataset is not None and len(dataset) > 1:
                        quantiles = group_quantiles[i]
                        q5 = quantiles['q5']
                        q95 = quantiles['q95']
                        
                        show_lower_bar = 'C_k' not in y_label
                        lower_err = max(0, y - q5) if show_lower_bar else 0.0
                        upper_err = max(0, q95 - y)
                        y_err = [[lower_err], [upper_err]]

                        ax_left.errorbar(x, y, yerr=y_err, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)
                    ax_left.scatter(x, y, color=color, marker=marker, s=20, zorder=4)

            if show_xlabel:
                ax_left.set_xlabel('TFLOP', fontsize=rc_params['axes.labelsize'])
            if not show_xticklabels_left:
                ax_left.tick_params(labelbottom=False)
            ax_left.set_xscale('log')
            ax_left.set_yscale(yscale)
            ax_left.set_ylabel(y_label, fontsize=rc_params['axes.labelsize'])
            if 'Feasibility' in y_label:
                ax_left.yaxis.set_major_formatter(mticker.PercentFormatter())

            # Right axis (BXI)
            exp_info_bxi = exp_info.sort_values('TotalBxi').copy()
            exp_info_bxi['x_values'] = exp_info_bxi['TotalBxi']

            y_values_bxi = []
            y_quantiles_bxi = []
            x_values_bxi = []
            colors_bxi_raw = []
            markers_bxi = []
            model_types_bxi = []
            labels_bxi = []
            datasets_bxi = []
            best_values_bxi = []
            worst_values_bxi = []

            for _, row in exp_info_bxi.iterrows():
                exp_key = row['ExperimentKey']
                stats = y_stats_func(exp_key)
                if stats and not pd.isna(row['x_values']):
                    if show_best_worst and len(stats) == 6:
                        y_mean, y_std, quantiles, dataset, best_val, worst_val = stats
                    else:
                        y_mean, y_std, quantiles, dataset = stats[:4]
                        best_val = None
                        worst_val = None
                    
                    if y_mean is not None:
                        y_values_bxi.append(y_mean)
                        y_quantiles_bxi.append(quantiles)
                        datasets_bxi.append(dataset)
                        best_values_bxi.append(best_val)
                        worst_values_bxi.append(worst_val)
                        x_values_bxi.append(row['x_values'])
                        model_types_bxi.append(row['ModelType'])
                        labels_bxi.append(row['Experiment'])
                        colors_bxi_raw.append(row['Color'])
                        markers_bxi.append(marker_map.get(row['ModelType'], 'o'))

            label_groups_bxi = {}
            for i, label in enumerate(labels_bxi):
                if label not in label_groups_bxi: label_groups_bxi[label] = []
                label_groups_bxi[label].append(i)

            for label, indices in label_groups_bxi.items():
                group_x = [x_values_bxi[i] for i in indices]
                group_y = [y_values_bxi[i] for i in indices]
                group_quantiles = [y_quantiles_bxi[i] for i in indices] if y_quantiles_bxi else None
                group_datasets = [datasets_bxi[i] for i in indices]
                group_best = [best_values_bxi[i] for i in indices] if show_best_worst else None
                group_worst = [worst_values_bxi[i] for i in indices] if show_best_worst else None
                model_type = model_types_bxi[indices[0]]
                custom_color = colors_bxi_raw[indices[0]]

                if custom_color is not None:
                    color = custom_color
                else:
                    color = color_map.get(model_type, 'black')
                marker = marker_map.get(model_type, 'o')
                line = line_map.get(model_type, '-')

                if len(indices) > 1:
                    sorted_indices = np.argsort(group_x)
                    ax_right.plot(np.array(group_x)[sorted_indices], np.array(group_y)[sorted_indices],
                               linestyle=line, color=color, linewidth=1, alpha=0.7, zorder=3)
                
                if show_best_worst and group_best and group_worst and all(v is not None for v in group_best) and all(v is not None for v in group_worst):
                    if len(group_x) > 1:
                        sorted_indices = np.argsort(group_x)
                        ax_right.plot(np.array(group_x)[sorted_indices], np.array(group_best)[sorted_indices],
                                    linestyle=line, color=color, linewidth=0.5, alpha=0.5, zorder=2)
                        ax_right.plot(np.array(group_x)[sorted_indices], np.array(group_worst)[sorted_indices],
                                    linestyle=line, color=color, linewidth=0.5, alpha=0.5, zorder=2)
                
                if group_quantiles and all(q is not None for q in group_quantiles):
                    q5 = [q['q5'] for q in group_quantiles]
                    q25 = [q['q25'] for q in group_quantiles]
                    q75 = [q['q75'] for q in group_quantiles]
                    q95 = [q['q95'] for q in group_quantiles]

                    if len(group_x) > 0:
                        ax_right.plot(group_x, q5, color=color, linestyle=line, linewidth=0.5, alpha=0.5, zorder=1)
                        ax_right.plot(group_x, q95, color=color, linestyle=line, linewidth=0.5, alpha=0.5, zorder=1)

                for i, (x, y, dataset) in enumerate(zip(group_x, group_y, group_datasets)):
                    if len(indices) == 1 and dataset is not None and len(dataset) > 1:
                        quantiles = group_quantiles[i]
                        q5 = quantiles['q5']
                        q95 = quantiles['q95']

                        show_lower_bar = 'C_k' not in y_label
                        lower_err = max(0, y - q5) if show_lower_bar else 0.0
                        upper_err = max(0, q95 - y)
                        y_err = [[lower_err], [upper_err]]

                        ax_right.errorbar(x, y, yerr=y_err, color=color, capsize=2, elinewidth=0.8, marker='', linestyle='', alpha=0.5, zorder=3)
                    ax_right.scatter(x, y, color=color, marker=marker, s=20, zorder=4)

            if show_xlabel:
                ax_right.set_xlabel('Number of Geometry Evaluations', fontsize=rc_params['axes.labelsize'])
            if not show_xticklabels_right:
                ax_right.tick_params(labelbottom=False)
            ax_right.set_xscale('log')
            ax_right.set_yscale(yscale)
            ax_right.tick_params(axis='y', labelleft=False)
            
            # Sync Y-axis
            y_lim_left = ax_left.get_ylim()
            y_lim_right = ax_right.get_ylim()
            min_y = min(y_lim_left[0], y_lim_right[0])
            max_y = max(y_lim_left[1], y_lim_right[1])
            ax_left.set_ylim(min_y, max_y)
            ax_right.set_ylim(min_y, max_y)

        # --- Plot % Constraints ---
        def get_feasibility_stats(exp_key):
            exp_data = n_valid_per_exp.get(exp_key, {})
            mean_feasibility = exp_data.get('percentage')
            best_feasibility = exp_data.get('best_run_percentage')
            worst_feasibility = exp_data.get('worst_run_percentage')
            return mean_feasibility, 0, None, None, best_feasibility, worst_feasibility
        
        plot_secondary_axes(ax_constraints_tflops, ax_constraints_bxi, 'Feasibility ($\\uparrow$)',
                            get_feasibility_stats, show_best_worst=True)
        
        # Add pseudo-legend for feasibility plots (seed range)
        feasibility_legend_elements = [
            Line2D([0], [0], color=color_map.get('joint_model', '#1f77b4'), 
                   linestyle=line_map.get('joint_model', '--'), linewidth=0.5,
                   alpha=0.5, label='Worst/Best Seed')
        ]
        ax_constraints_tflops.legend(handles=feasibility_legend_elements, loc='upper right', fontsize=6, 
                                    frameon=False, bbox_to_anchor=(0.8, 1.0))

        # --- Set common X-limits for each column ---
        # TFLOPs axis
        all_tflops_x = exp_info.loc[exp_info['AvgTotalGflops'].notna(), 'AvgTotalGflops'] / 1000
        if not all_tflops_x.empty:
            min_x_tflops = all_tflops_x.min()
            max_x_tflops = all_tflops_x.max()
            ax_constraints_tflops.set_xlim(min_x_tflops * 0.85, max_x_tflops * 1.2)

        # BXI axis
        all_bxi_x = exp_info.loc[exp_info['TotalBxi'].notna(), 'TotalBxi']
        if not all_bxi_x.empty:
            min_x_bxi = all_bxi_x.min()
            max_x_bxi = all_bxi_x.max()
            ax_constraints_bxi.set_xlim(min_x_bxi * 0.85, max_x_bxi * 1.2)

        # --- Force-hide x tick labels on upper axes (both major and minor) ---
        for _ax in [ax_optimality_tflops, ax_optimality_bxi]:
            _ax.tick_params(axis='x', which='both', labelbottom=False)
        for _ax in [ax_constraints_tflops, ax_constraints_bxi]:
            _ax.tick_params(axis='x', which='both', labelbottom=True)

        fig.align_ylabels()
        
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
            
            # Calculate row height offset in figure coordinates
            row_height_inches = 0.16
            fig_height = fig.get_figheight()
            row_offset = row_height_inches / fig_height
            base_y = 0.9
            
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
            fig.legend(legend_elements, legend_labels, loc='lower center', ncol=len(legend_labels), 
                      bbox_to_anchor=(0.5, 0.89), frameon=False, fontsize=6)

    else: # non-compact part
        # Original non-compact plot behavior (similar to plot_opt_vs_compute.py)
        ncols = 1
        nrows = (n_metrics + ncols - 1) // ncols

        if height is None:
            height = nrows * 3

        fig, axes_grid = plt.subplots(nrows, ncols, figsize=(text_width_inches, height), sharey=False, squeeze=False, constrained_layout=True)
        axes = axes_grid.flatten()

        exp_info = df[['Experiment', 'ExperimentKey', 'ModelType', 'PlotIndex', 'AvgTotalGflops', 'Color']].drop_duplicates('ExperimentKey').sort_values('AvgTotalGflops')

        active_metric_keys = list(active_metrics.keys())
        for i, ax in enumerate(axes):
            if i >= n_metrics:
                ax.axis('off')
                continue

            metric_label = active_metric_keys[i]
            
            ax.set_title(metric_label)
            ax.set_ylabel('')
            ax.set_xlabel('Compute (GFLOPs)')
            ax.set_xscale('log')
            
            means_by_key = {}
            gflops_by_key = {}
            labels_by_key = {}
            model_types_by_key = {}
            for _, exp_row in exp_info.iterrows():
                exp_key = exp_row['ExperimentKey']
                exp_label = exp_row['Experiment']
                model_type = exp_row['ModelType']
                gflops = exp_row['AvgTotalGflops']
                if pd.isna(gflops):
                    print(f"Warning: Skipping experiment '{exp_label}' for metric '{metric_label}' due to missing GFLOPs value.")
                    continue
                dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Value'].dropna()
                if not dataset.empty:
                    mean_val = np.mean(dataset)
                    means_by_key[exp_key] = mean_val
                    gflops_by_key[exp_key] = gflops
                    labels_by_key[exp_key] = exp_label
                    model_types_by_key[exp_key] = model_type

            # Group by model type for line connections
            model_type_groups = {}
            for exp_key, model_type in model_types_by_key.items():
                if model_type not in model_type_groups:
                    model_type_groups[model_type] = []
                model_type_groups[model_type].append(exp_key)
            
            legend_elements = []
            legend_labels = []
            seen_label_symbol_combos = set()
            
            def get_color(exp_key, model_type):
                custom_color = exp_info.loc[exp_info['ExperimentKey'] == exp_key, 'Color'].iloc[0]
                if custom_color is not None:
                    return custom_color
                return color_map.get(model_type, 'black')

            for model_type, exp_keys in model_type_groups.items():
                exp_keys_sorted = sorted(exp_keys, key=lambda k: gflops_by_key[k])
                
                x_values = [gflops_by_key[k] for k in exp_keys_sorted]
                y_values = [means_by_key[k] for k in exp_keys_sorted]
                
                color = get_color(exp_keys_sorted[0], model_type)
                marker = marker_map.get(model_type, 'o')
                line = line_map.get(model_type, '-')
                
                if len(x_values) > 1:
                    ax.plot(x_values, y_values, linestyle=line, color=color, linewidth=1, alpha=0.7, zorder=3)
                
                for i, (x, y) in enumerate(zip(x_values, y_values)):
                    exp_key = exp_keys_sorted[i]
                    label = labels_by_key[exp_key]
                    point_color = get_color(exp_key, model_type)
                    scatter = ax.scatter(x, y, marker=marker, color=point_color, s=20, zorder=4, label=label)
                    
                    label_symbol_combo = (label, model_type)
                    if label_symbol_combo not in seen_label_symbol_combos:
                        legend_elements.append(scatter)
                        legend_labels.append(label)
                        seen_label_symbol_combos.add(label_symbol_combo)

            if i == 0:
                ax.legend(legend_elements, legend_labels, loc='best', fontsize=6, frameon=False)

    # Extract case name from obj_and_constr_results data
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

    return fig, sample_data

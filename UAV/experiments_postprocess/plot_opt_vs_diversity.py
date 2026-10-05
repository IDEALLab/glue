import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import os
import json
from UAV.experiments_postprocess.latex_params import text_width, rc_params, color_map, get_experiment_label, marker_map, line_map
from UAV.opti_params import get_opti_case

local_rc_params = rc_params.copy()
plt.rcParams.update(local_rc_params)

def plot_opt_vs_diversity(obj_and_constr_results, 
                           textwidth_factor, height,
                           mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False,
                           gap_between_data_and_models=0.1,
                           fig_width_inches=None, fig_height_inches=None, legend_loc="above", fill=False, legend_mode=None):

    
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
                            'DppAvg': dpp_avg
                        })

    if not data_to_plot:
        print("No data to plot for the selected metrics.")
        return plt.figure(), {}

    df = pd.DataFrame(data_to_plot)
    
    n_metrics = len(active_metrics)
    text_width_inches = text_width / 2.54 * textwidth_factor # Convert cm to inches
    if fig_width_inches is not None:
        text_width_inches = fig_width_inches
    
    ncols = 3
    nrows = (n_metrics + ncols - 1) // ncols

    if height is None:
        height = nrows * 3
    if fig_height_inches is not None:
        height = fig_height_inches

    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(text_width_inches, height), sharey=False, squeeze=False)
    axes = axes_grid.flatten()

    exp_info = df[['Experiment', 'ExperimentKey', 'ModelType', 'PlotIndex', 'DppAvg', 'Color', 'Marker', 'Linestyle']].drop_duplicates('ExperimentKey').sort_values('DppAvg')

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

            scatter = ax.scatter(dpps, means, marker=marker, color=color, s=45, zorder=4, label=label)

            # Legend logic
            label_symbol_combo = (label, model_type)
            if label_symbol_combo not in seen_label_symbol_combos:
                legend_elements.append(scatter)
                legend_labels.append(label)
                seen_label_symbol_combos.add(label_symbol_combo)

        # Add legend based on legend_loc parameter
        show_legend = False
        if legend_loc == "above" or legend_loc == "left_plot":
            # Place legend in the first subplot (leftmost)
            show_legend = (i == 0)
        elif legend_loc == "right_plot":
            # Place legend in the second subplot (rightmost of first row)
            show_legend = (i == 1)
        
        if show_legend and legend_elements:
            ax.legend(legend_elements, legend_labels, loc='best', fontsize=8, frameon=False)

    plt.tight_layout()
    
    # Add diversity guide at the top of the second subplot (skip if legend is placed there)
    if n_metrics > 1 and legend_loc != "right_plot":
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
            "total_samples": 0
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
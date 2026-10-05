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

def plot_opt_vs_compute(obj_and_constr_results, 
                           textwidth_factor, height,
                           mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False, save_sample_counts=True, 
                           figures_path=None, gap_between_data_and_models=0.1):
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

    for exp_name, exp_results in obj_and_constr_results.items():
        case = exp_results.get('case')
        exp_label = get_experiment_label(exp_name, case, exp_results.get('label'))
        plot_index = exp_results.get('plot_index')
        model_type = exp_results.get('type') # <-- get model type
        color = exp_results.get('color')
        marker = exp_results.get('marker')
        linestyle = exp_results.get('linestyle')
        avg_total_gflops = exp_results.get('avg_total_gflops')
        avg_gflops_per_sample = exp_results.get('avg_gflops_per_sample')
        epochs = exp_results.get('epochs')
        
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
                            'AvgTotalGflops': avg_total_gflops,
                            'AvgGflopsPerSample': avg_gflops_per_sample,
                            'Epochs': epochs
                        })

    if not data_to_plot:
        print("No data to plot for the selected metrics.")
        return plt.figure(), {}

    df = pd.DataFrame(data_to_plot)
    
    n_metrics = len(active_metrics)
    text_width_inches = text_width / 2.54 * textwidth_factor # Convert cm to inches
    
    ncols = 1
    nrows = (n_metrics + ncols - 1) // ncols

    if height is None:
        height = nrows * 3

    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(text_width_inches, height), sharey=False, squeeze=False)
    axes = axes_grid.flatten()

    exp_info = df[['ExperimentKey', 'Experiment', 'PlotIndex', 'ModelType', 'Color', 'Marker', 'Linestyle']].drop_duplicates(subset='ExperimentKey').sort_values('PlotIndex')
    experiment_keys = exp_info['ExperimentKey'].tolist()
    experiment_labels = exp_info['Experiment'].tolist()
    modeltype_by_key = dict(zip(exp_info['ExperimentKey'], exp_info['ModelType']))
    color_by_key = dict(zip(exp_info['ExperimentKey'], exp_info['Color']))
    marker_by_key = dict(zip(exp_info['ExperimentKey'], exp_info['Marker']))
    linestyle_by_key = dict(zip(exp_info['ExperimentKey'], exp_info['Linestyle']))
    
    # Use color_map from latex_params.py, fallback to tab20 if not found
    cmap = plt.get_cmap('tab20')
    colors = cmap.colors

    # Create a stable color mapping for all unique experiment keys.
    all_unique_exp_keys = df['ExperimentKey'].unique()
    stable_color_map = {}
    
    for i, key in enumerate(all_unique_exp_keys):
        custom_color = color_by_key.get(key)
        if custom_color is not None:
            stable_color_map[key] = custom_color
        else:
            if 'joint_model' in key:
                stable_color_map[key] = color_map.get('joint_model_full', colors[i % len(colors)])
            else:
                # Use the original color mapping or fallback
                stable_color_map[key] = color_map.get(key, colors[i % len(colors)])

    active_metric_keys = list(active_metrics.keys())
    for i, ax in enumerate(axes):
        if i >= n_metrics:
            ax.axis('off')
            continue

        metric_label = active_metric_keys[i]
        
        ax.set_title(metric_label)
        # No units for raw constraints/objects
        ax.set_ylabel('')
        
        datasets = []
        labels_for_metric = []
        exp_keys_for_metric = []
        model_types_for_metric = [] # <-- store model types
        markers_for_metric = []
        linestyles_for_metric = []
        gflops_for_metric = []
        epochs_for_metric = []
        for exp_key, exp_label in zip(experiment_keys, experiment_labels):
            dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Value'].dropna()
            if not dataset.empty:
                gflops = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['AvgTotalGflops'].iloc[0]
                
                if pd.isna(gflops):
                    print(f"Warning: Skipping experiment '{exp_label}' for metric '{metric_label}' due to missing GFLOPs value.")
                    continue

                datasets.append(dataset)
                labels_for_metric.append(exp_label)
                exp_keys_for_metric.append(exp_key)
                model_type = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['ModelType'].iloc[0]
                model_types_for_metric.append(model_type)
                markers_for_metric.append(marker_by_key.get(exp_key))
                linestyles_for_metric.append(linestyle_by_key.get(exp_key))
                gflops_for_metric.append(gflops)
                epochs = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == exp_key)]['Epochs'].iloc[0]
                epochs_for_metric.append(epochs)

        if not datasets:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        # Use internal experiment key for color lookup
        exp_colors = [stable_color_map[key] for key in exp_keys_for_metric]
        # compute x-positions based on GFLOPs
        positions = gflops_for_metric

        # For log scale, widths should be proportional to their position to appear constant
        violin_width_factor = 0.5  # Adjust for desired thickness
        widths = [p * violin_width_factor for p in positions]

        # draw violins at custom positions
        violin_parts = ax.violinplot(
            datasets,
            positions=positions,
            widths=widths,
            showmeans=True,
            showmedians=False,
            showextrema=False,
        )

        for idx, (pc, color) in enumerate(zip(violin_parts['bodies'], exp_colors)):
            pc.set_facecolor(color)
            pc.set_edgecolor(color)
            pc.set_alpha(0.1)
            pc.set_linewidth(1) 
            path = pc.get_paths()[0]
            patch = plt.Polygon(path.vertices, closed=True, fill=False, edgecolor=color, linewidth=1, alpha=0.5, zorder=1)
            ax.add_patch(patch)

        if 'cmeans' in violin_parts:
            violin_parts['cmeans'].set_visible(False)

        # plot means
        means_dict = {
            'y': [],
            'x': [],
            'type': [],
            'label': [],
            'marker': [],
            'linestyle': []
        }

        for j, dataset in enumerate(datasets):
            mean_val = np.mean(dataset)
            position_val = positions[j]
            type  = model_types_for_metric[j]
            label = labels_for_metric[j]
            marker = markers_for_metric[j]
            linestyle = linestyles_for_metric[j]
            means_dict['y'].append(mean_val)
            means_dict['x'].append(position_val)
            means_dict['type'].append(type)
            means_dict['label'].append(label)
            means_dict['marker'].append(marker)
            means_dict['linestyle'].append(linestyle)

        for label in set(means_dict['label']):
            label_indices = [i for i, l in enumerate(means_dict['label']) if l == label]
            type_x = [means_dict['x'][i] for i in label_indices]
            type_y = [means_dict['y'][i] for i in label_indices]
            
            # Color and model type should be consistent across the same label
            type_colors = [exp_colors[i] for i in label_indices]
            model_type = means_dict['type'][label_indices[0]]
            custom_marker = means_dict['marker'][label_indices[0]]
            custom_linestyle = means_dict['linestyle'][label_indices[0]]

            # sort x and y by x
            type_x, type_y = zip(*sorted(zip(type_x, type_y)))
            
            if custom_marker is not None:
                marker = custom_marker
            else:
                # Map model types to marker_map keys
                marker_key = model_type
                if model_type == "joint_model":
                    marker_key = "joint_model_spec"
                marker = marker_map.get(marker_key, 'o')
            
            if custom_linestyle is not None:
                line = custom_linestyle
            else:
                # Map model types to line_map keys
                line_key = model_type
                if model_type == "joint_model":
                    line_key = "joint_model_spec"
                line = line_map.get(line_key, '-')
            
            ax.plot(
                type_x,
                type_y,
                marker=marker,
                linestyle=line,
                color=type_colors[0] if type_colors else 'black',
                alpha=1,
                linewidth=0.75,
                markersize=5,
                zorder=15,
                label=label
            )

        ax.set_xlabel('GFLOPs')
        ax.set_xscale('log')
        # set x‐ticks at those positions
        ax.set_xticks(positions)
        
        new_labels = [f"{p:.1f}" for p in positions]
        ax.set_xticklabels(new_labels, ha="center", rotation=45)


    if n_metrics > 0:
        axes[0].legend(frameon=False)

    plt.tight_layout()
   
    
    return fig
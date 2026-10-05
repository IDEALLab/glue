import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import os
import json
from UAV.experiments_postprocess.latex_params import text_width, rc_params, color_map, get_experiment_label, marker_map
from UAV.opti_params import get_opti_case

local_rc_params = rc_params.copy()
plt.rcParams.update(local_rc_params)

def plot_optimality_violin(obj_and_constr_results, 
                           textwidth_factor, height,
                           mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False,
                           gap_between_data_and_models=0.1, opt_ylims=[None, None]):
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
                            'Color': color
                        })

    if not data_to_plot:
        print("No data to plot for the selected metrics.")
        return plt.figure(), {}

    df = pd.DataFrame(data_to_plot)
    
    n_metrics = len(active_metrics)
    text_width_inches = text_width / 2.54 * textwidth_factor # Convert cm to inches
    
    ncols = 3
    nrows = (n_metrics + ncols - 1) // ncols
    
    if height is None:
        height = nrows * 3
        
    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(text_width_inches, height), sharey=False, squeeze=False)
    axes = axes_grid.flatten()

    exp_info = df[['ExperimentKey', 'Experiment', 'PlotIndex', 'ModelType', 'Color']].drop_duplicates(subset='ExperimentKey').sort_values('PlotIndex')
    experiment_keys = exp_info['ExperimentKey'].tolist()
    experiment_labels = exp_info['Experiment'].tolist()
    modeltype_by_key = dict(zip(exp_info['ExperimentKey'], exp_info['ModelType']))
    color_by_key = dict(zip(exp_info['ExperimentKey'], exp_info['Color']))
    
    # Use color_map from latex_params.py, fallback to tab20 if not found
    cmap = plt.get_cmap('tab20')
    colors = cmap.colors
    color_map_fallback = {key: color_map.get(key, colors[i % len(colors)]) for i, key in enumerate(experiment_keys)}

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
        model_types_for_metric = []
        for key, label in zip(experiment_keys, experiment_labels):
            dataset = df[(df['Metric'] == metric_label) & (df['ExperimentKey'] == key)]['Value'].dropna()
            if not dataset.empty:
                datasets.append(dataset)
                labels_for_metric.append(label)
                exp_keys_for_metric.append(key)
                model_types_for_metric.append(modeltype_by_key[key])


        if not datasets:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        # Use internal experiment key for color lookup
        exp_colors = []
        for key in exp_keys_for_metric:
            custom_color = color_by_key.get(key)
            if custom_color is not None:
                exp_colors.append(custom_color)
            else:
                exp_colors.append(color_map_fallback.get(key))

        # compute x-positions with gap for certain models
        special = {'alm_vae', 'joint_model'}
        positions = [
            idx+1 + (gap_between_data_and_models if model_type in special else 0)
            for idx, model_type in enumerate(model_types_for_metric)
        ]

        # draw violins at custom positions
        violin_parts = ax.violinplot(
            datasets,
            positions=positions,
            showmeans=True,
            showmedians=False,
            showextrema=False
        )

        if metric_label in ['Mass', 'Drag']:
            if opt_ylims[0] is not None:
                ax.set_ylim(bottom=opt_ylims[0])
            if opt_ylims[1] is not None:
                ax.set_ylim(top=opt_ylims[1])

        for idx, (pc, color) in enumerate(zip(violin_parts['bodies'], exp_colors)):
            pc.set_facecolor(color)
            pc.set_edgecolor(color)
            pc.set_alpha(0.3)
            pc.set_linewidth(1.2)  # Thinner edge
            path = pc.get_paths()[0]
            patch = plt.Polygon(path.vertices, closed=True, fill=False, edgecolor=color, linewidth=1.2, alpha=0.8, zorder=3)
            ax.add_patch(patch)

        if 'cmeans' in violin_parts:
            violin_parts['cmeans'].set_visible(False)

        # plot means at the same shifted positions
        for j, dataset in enumerate(datasets):
            mean_val = np.mean(dataset)
            ax.scatter(
                positions[j],     # shifted x
                mean_val,
                marker='*',
                color=exp_colors[j],
                s=70,
                zorder=4
            )

        # set x‐ticks at those positions
        ax.set_xticks(positions)
        ax.set_xticklabels(labels_for_metric, rotation=45, ha="right")

    plt.tight_layout()
    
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
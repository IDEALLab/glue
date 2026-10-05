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

def plot_compact_optimality(obj_and_constr_results, 
                           textwidth_factor, height,
                           mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False,
                           gap_between_data_and_models=0.1, opt_ylims=[None, None],
                           violin_bw_method=None):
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
    valid_threshold = 1e-4
    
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
            n_valid_per_exp[exp_name] = {
                'n_valid': n_valid,
                'total_samples': total_samples,
                'percentage': (n_valid / total_samples * 100) if total_samples > 0 else 0,
                'threshold': valid_threshold
            }
        else:
            n_valid_per_exp[exp_name] = {
                'n_valid': 0,
                'total_samples': 0,
                'percentage': 0,
                'threshold': valid_threshold
            }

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
    
    # Create 2-column layout: objective on left, constraints on right
    objective_metrics = ['Mass', 'Drag']
    constraint_metrics = [label for label, config in active_metrics.items() if label not in objective_metrics]
    
    enabled_objective = None
    for obj_metric in objective_metrics:
        if obj_metric in active_metrics and active_metrics[obj_metric]['enabled']:
            enabled_objective = obj_metric
            break
    
    n_constraints = len(constraint_metrics)
    
    if height is None:
        height = 4

    # Create subplot grid: 1 column for objective, n_constraints rows for constraints
    fig = plt.figure(figsize=(text_width_inches, height), )
    
    from matplotlib.gridspec import GridSpec
    
    # Main GridSpec: 1 row, 2 columns for objective and constraints sections
    gs_main = GridSpec(1, 2, figure=fig, width_ratios=[1.5, 1])

    # --- Left Column: Objective Plot ---
    if enabled_objective:
        ax_objective = fig.add_subplot(gs_main[0, 0])
    else:
        ax_objective = None

    # --- Right Column: Constraint Plots ---
    # Create a sub-gridspec to separate the main title from the plots 
    gs_right_column = gs_main[0, 1].subgridspec(2, 1, height_ratios=[0.05, 1], hspace=0.1)     # hspace is distance between title and plots

    # Main title for constraints in the top row of the sub-grid
    ax_constraints_title = fig.add_subplot(gs_right_column[0, 0])
    ax_constraints_title.axis('off')
    title_fontsize = rc_params.get('axes.titlesize', 11)
    ax_constraints_title.set_title("Rel. Constraint Violations", fontsize=title_fontsize)

    # Nested GridSpec for the actual constraint plots in the bottom row
    gs_constraints = gs_right_column[1, 0].subgridspec(n_constraints, 1, hspace=0.4)            # hspace is distance between plots
    axes_constraints = []
    for i in range(n_constraints):
        ax = fig.add_subplot(gs_constraints[i, 0])
        axes_constraints.append(ax)

    all_axes = [ax_objective] + axes_constraints if ax_objective else axes_constraints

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

    constraint_name_map = {
        'Adequate Lift': 'C_lift',
        'Internals Placement': 'C_box_pl',
        'Bounding Box': 'C_bb',
        'Wings XYZ': 'C_wx',
        'Wings Dihedral': 'C_di',
        'Lift Tolerance': 'C_lift_tol',
        'Wings XYZ Tolerance': 'C_wx_tol',
        'Wings Dihedral Tolerance': 'C_di_tol',
    }

    for i, ax in enumerate(all_axes):
        if i >= len(active_metric_keys):
            ax.axis('off')
            continue

        metric_label = active_metric_keys[i]
        if metric_label in ['Mass', 'Drag']:
            ax.set_title(f"{metric_label} Objective")
        else:
            c_name = constraint_name_map.get(metric_label, metric_label)
            ax.set_title(f"{c_name}", fontsize=8)
        
        is_constraint_plot = metric_label not in ['Mass', 'Drag']
        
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

        # compute positions with gap for certain models
        special = {'alm_vae', 'joint_model'}
        positions = [
            idx+1 + (gap_between_data_and_models if model_type in special else 0)
            for idx, model_type in enumerate(model_types_for_metric)
        ]

        if is_constraint_plot:
            # For constraint plots: horizontal violins (y-axis = experiment names, x-axis = constraint values)
            
            # draw violins at custom positions (horizontal)
            violin_parts = ax.violinplot(
                datasets,
                positions=positions,
                vert=False,  # Horizontal violins
                showmeans=True,
                showmedians=False,
                showextrema=False,
                bw_method=violin_bw_method
            )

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

            # plot means at the same shifted positions (horizontal)
            for j, dataset in enumerate(datasets):
                mean_val = np.mean(dataset)
                ax.scatter(
                    mean_val,     # x = constraint value
                    positions[j], # y = experiment position
                    marker='*',
                    color=exp_colors[j],
                    s=70,
                    zorder=4
                )

            # set y-ticks at those positions (experiment names on y-axis)
            ax.set_yticks(positions)
            ax.set_yticklabels(labels_for_metric)
            ax.set_xticks([])  # No x-axis ticks for constraint values
            
            # Remove top, right, and bottom spines for constraint plots
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            
            # Add vertical line at x=0 (green)
            ax.axvline(x=0, color='green', alpha=0.5,zorder=3, linestyle='-', linewidth=2)
            
        else:
            # For objective plots: vertical violins (original behavior)
            # draw violins at custom positions
            violin_parts = ax.violinplot(
                datasets,
                positions=positions,
                showmeans=True,
                showmedians=False,
                showextrema=False
            )

            for idx, (pc, color) in enumerate(zip(violin_parts['bodies'], exp_colors)):
                pc.set_facecolor(color)
                pc.set_edgecolor(color)
                pc.set_alpha(0.3)
                pc.set_linewidth(1.2)  # Thinner edge
                path = pc.get_paths()[0]
                patch = plt.Polygon(path.vertices, closed=True, fill=False, edgecolor=color, linewidth=1.2, alpha=0.8, zorder=3)
                ax.add_patch(patch)

            if not is_constraint_plot:
                if opt_ylims[0] is not None:
                    ax.set_ylim(bottom=opt_ylims[0])
                if opt_ylims[1] is not None:
                    ax.set_ylim(top=opt_ylims[1])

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
                
                # Add n_valid percentage text for the objective plot (Mass)
                if metric_label == 'Mass':
                    exp_key = exp_keys_for_metric[j]
                    if exp_key in n_valid_per_exp:
                        valid_info = n_valid_per_exp[exp_key]
                        percentage_text = f"{valid_info['percentage']:.1f}%"
                        
                        violin_data = violin_parts['bodies'][j].get_paths()[0].vertices
                        violin_ymin = violin_data[:, 1].min()
                        violin_ymax = violin_data[:, 1].max()
                        
                        max_violin_height = max(
                            violin_parts['bodies'][k].get_paths()[0].vertices[:, 1].max()
                            for k in range(len(violin_parts['bodies']))
                        )
                        
                        y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
                        vertical_offset = 0.02 * y_range  # 2% of plot height
                        
                        # If this is the highest violin, place text below with extra spacing
                        if violin_ymax == max_violin_height:
                            text_y = violin_ymin - 2*vertical_offset  # More spacing below
                            va = 'top'
                        else:
                            # Otherwise place text above with extra spacing
                            text_y = violin_ymax + vertical_offset  # More spacing above
                            va = 'bottom'
                        
                        x_offset = 0.05  # Small right offset
                        ax.text(positions[j] + x_offset, text_y, percentage_text, 
                               ha='center', va=va, color=exp_colors[j], 
                                                               fontsize=10, fontweight=900)

            # set x‐ticks at those positions
            ax.set_xticks(positions)
            ax.set_xticklabels(labels_for_metric, rotation=45, ha="right")

            # Add separation indicators if we have both generative and non-generative models
            generative_models = {'joint_model'}
            non_generative_models = {'alm_gd', 'bayesopt', 'turbo'}
            
            has_generative = any(model_type in generative_models for model_type in model_types_for_metric)
            has_non_generative = any(model_type in non_generative_models for model_type in model_types_for_metric)
            
            if has_generative and has_non_generative:
                # Find the gap position (between last non-generative and first generative)
                non_gen_positions = [pos for pos, mt in zip(positions, model_types_for_metric) 
                                  if mt in non_generative_models]
                gen_positions = [pos for pos, mt in zip(positions, model_types_for_metric) 
                               if mt in generative_models]
                
                if non_gen_positions and gen_positions:
                    gap_center = (max(non_gen_positions) + min(gen_positions)) / 2
                    
                    ylims = ax.get_ylim()
                    yrange = ylims[1] - ylims[0]
                    # Vertical line from 10% to ~80% of plot height
                    line_top = ylims[0] + yrange * 0.8  # Top point stays at 80%
                    line_bottom = ylims[0] + yrange * 0.1  # Bottom point at 10%
                    ax.plot([gap_center, gap_center], 
                           [line_bottom, line_top], 
                           '-', linewidth=0.25, alpha=1, color='black')
                    
                    # Add text with math arrows
                    text_y = line_top - 0.1 * yrange  # Text slightly above the line top
                    
                    # Left text with arrow
                    ax.text(gap_center - 0.2, text_y, 
                           'Datasets of\nOpt. Designs\n' + r'$\leftarrow$', 
                           ha='right', va='top', fontsize=7)
                    
                    # Right text with arrow
                    ax.text(gap_center + 0.2, text_y, 
                           'Generative\nModels\n' + r'$\rightarrow$',
                           ha='left', va='top', fontsize=7)

    plt.tight_layout()
    
    # Add legend to the bottom-most constraint plot
    if axes_constraints:
        legend_handles = []
        # Add the green line for "Constraint Fulfilled"
        legend_handles.append(plt.Line2D([0], [0], color='green', alpha=0.5, linestyle='-', linewidth=2, label='Constraint Fulfilled'))
        # Add white star with black edge for "Mean"
        legend_handles.append(plt.Line2D([0], [0], marker='*', color='white', markeredgecolor='black', 
                                       markeredgewidth=0.5, linestyle='None', markersize=10, label='Mean'))
        
        # Position legend relative to the entire figure
        fig.legend(handles=legend_handles, 
                  loc='lower right',
                  bbox_to_anchor=(0.95, 0.1),  # x=0.92 for right, y=0.02 for bottom
                  ncol=2,  # Arrange entries horizontally
                  frameon=False)
    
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

    return fig, sample_data
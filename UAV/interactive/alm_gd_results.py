import os
import sys
import traceback
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, RadioButtons
import torch
import torch.nn as nn
import wandb
from datetime import datetime

# Ensure repository root is on sys.path so `import UAV` works when run directly
script_dir = os.path.dirname(os.path.abspath(__file__))
proj_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)
parent_dir = os.path.join(proj_root, 'UAV')

# Import Geometry Classes
from UAV.geometry.fuselage import Fuselage
from UAV.geometry.aircraft import Aircraft
from UAV.geometry.mission import Mission
from UAV.geometry.bezwing import BezWing
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.internals import Internals

# Import subsystem inference
from UAV.subsystems.forward.subsystem_inference import fuselage_inference, wing_inference, internals_inference_batched, load_subsystem_models

# Import fuselage constants and train_columns for parsing fuselage_x
from UAV.subsystems.fuselage_model.fuselage_ae import fuselage_constants, train_columns

# Monkey-patch the device in cebgan_inference to force CPU usage for plotting
from UAV.subsystems.airfoil_model import cebgan_inference
cebgan_inference.device = torch.device('cpu')

from UAV.opti_params import internals_n_boxes
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims

# --- W&B Configuration ---
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "taebersold-eth-zurich")
WANDB_PROJECT = "I_ALM_GD"
WANDB_GROUP = ""  # set your W&B group here (small groups, < 20 runs, load faster)
ARTIFACT_TYPE = "optimizer_output"

GRAVITY = 9.81  # Acceleration due to gravity (m/s^2)


device = torch.device('cpu')

def to_torch_tensors(np_array_dict, device):
    """Converts a dictionary of numpy arrays from a loaded npz file to a dictionary of torch tensors."""
    return {k: torch.from_numpy(v).to(device) for k, v in np_array_dict.item().items()}

def safe_convert_to_float(tensor_value):
    """Tensor/array/number to a Python float."""
    if isinstance(tensor_value, torch.Tensor):
        tensor_value = tensor_value.detach().cpu()
        return float(tensor_value.numpy())
    elif isinstance(tensor_value, np.ndarray):
        return float(tensor_value)
    else:
        return float(tensor_value)

def inspect_optimized_results():
    
    # --- Run Fetching ---
    all_runs = []
    
    def get_file_timestamp(file_path):
        """Get file modification timestamp"""
        try:
            return os.path.getmtime(file_path)
        except:
            return 0
    
    # Fetch W&B runs
    try:
        print(f"Fetching runs from W&B project: {WANDB_ENTITY}/{WANDB_PROJECT}...")
        api = wandb.Api(timeout=19)
        
        # Filter runs by group if WANDB_GROUP is specified
        if WANDB_GROUP:
            print(f"Filtering runs by group: {WANDB_GROUP}")
            runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"group": WANDB_GROUP})
        else:
            runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}")
            
        for run in runs:
            for art in run.logged_artifacts():
                if art.type == ARTIFACT_TYPE:
                    display_name = f"{run.name} ({run.state})"
                    
                    # If display_name is not unique, append part of run_id
                    if any(r['display_name'] == display_name for r in all_runs):
                        display_name = f"{run.name} ({run.id[-6:]}, {run.state})"
                        
                    try:
                        timestamp = datetime.strptime(run.created_at, "%Y-%m-%dT%H:%M:%S.%fZ").timestamp()
                    except ValueError:
                        timestamp = datetime.strptime(run.created_at, "%Y-%m-%dT%H:%M:%SZ").timestamp()

                    all_runs.append({
                        "display_name": display_name,
                        "timestamp": timestamp,
                        "type": "wandb",
                        "id": run.id,
                        "artifact_full_name": art.name
                    })
                    break
        if any(r['type'] == 'wandb' for r in all_runs):
            print(f"Found {len([r for r in all_runs if r['type'] == 'wandb'])} W&B runs with suitable artifacts.")
    except Exception as e:
        print(f"Warning: Could not fetch W&B runs. {e}")

    # Fetch local runs
    optim_vars_dir = os.path.join(script_dir, "optim_vars")
    if os.path.isdir(optim_vars_dir):
        print(f"Searching for local runs in: {optim_vars_dir}")
        local_files = [f for f in os.listdir(optim_vars_dir) if f.endswith(".npz")]
        for f in local_files:
            file_path = os.path.join(optim_vars_dir, f)
            display_name = f"[LOCAL] {os.path.splitext(f)[0]}"
            all_runs.append({
                "display_name": display_name,
                "timestamp": get_file_timestamp(file_path),
                "type": "local",
                "id": file_path
            })
        if local_files:
            print(f"Found {len(local_files)} local runs.")

    # Fetch merged files
    merged_files_dir = os.path.join(script_dir, "merged_files")
    if os.path.isdir(merged_files_dir):
        print(f"Searching for merged files in: {merged_files_dir}")
        merged_files = [f for f in os.listdir(merged_files_dir) if f.endswith(".npz")]
        for f in merged_files:
            file_path = os.path.join(merged_files_dir, f)
            display_name = f"[MERGED] {os.path.splitext(f)[0]}"
            all_runs.append({
                "display_name": display_name,
                "timestamp": get_file_timestamp(file_path),
                "type": "merged",
                "id": file_path
            })
        if merged_files:
            print(f"Found {len(merged_files)} merged files.")

    # Sort all runs by timestamp (newest first)
    all_runs.sort(key=lambda x: x['timestamp'], reverse=True)

    # Create data map and display names from the sorted list
    wandb_runs_data = {run['display_name']: run for run in all_runs}
    run_display_names = ["No Run Selected"] + [run['display_name'] for run in all_runs]

    if all_runs:
        print("\nFiles sorted by date (newest first):")
        for run in all_runs:
            date_str = datetime.fromtimestamp(run['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
            print(f"{date_str}: {run['display_name']}")
    else:
        run_display_names = ["No suitable W&B or local runs found"]


    models = load_subsystem_models(device, parent_dir)

    # --- Main Figure Setup ---
    fig = plt.figure(figsize=(30, 20))
    ax = fig.add_subplot(111, projection='3d')
    ax.grid(False)
    fig.patch.set_facecolor('white')
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')

    plt.subplots_adjust(left=0.02, right=0.98, bottom=0.15, top=0.98)
    param_text = fig.text(0.5, 0.95, 'Select an optimization result file to begin.', fontsize=9, ha='center', va='top')

    sliders = {}
    
    # --- State Variables ---
    loaded_data = {'optim_vars': None, 'constant_vars': None, 'batch_size': 0}
    file_loaded_flag = [False]
    
    # --- Slider Setup ---
    def add_main_slider(name, label, valmin, valmax, valinit, valstep=1):
        s_ax = fig.add_axes([0.25, 0.05, 0.5, 0.02])
        slider_obj = Slider(ax=s_ax, label=label, valmin=valmin, valmax=valmax, valinit=valinit, valstep=valstep)
        sliders[name] = slider_obj
        return slider_obj
    
    batch_slider = add_main_slider('batch_index', 'Batch Index', 0, 0, 0)

    fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}

    def load_run_data(selected_run_display_name):
        file_loaded_flag[0] = False
        ax.clear(); ax.grid(False); ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
        limit = 1.8; ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
        ax.set_box_aspect([1, 1, 1])

        if "No Run Selected" in selected_run_display_name or "No suitable" in selected_run_display_name:
            param_text.set_text("Select a run to view results.")
            fig.canvas.draw_idle()
            return

        if selected_run_display_name not in wandb_runs_data:
            param_text.set_text(f"Error: Run data for '{selected_run_display_name}' not found.")
            fig.canvas.draw_idle()
            return

        run_info = wandb_runs_data[selected_run_display_name]
        param_text.set_text(f"Loading: {selected_run_display_name}..."); fig.canvas.draw_idle()
        
        try:
            if run_info['type'] == 'wandb':
                artifact = api.artifact(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{run_info['artifact_full_name']}", type=ARTIFACT_TYPE)
                download_dir = os.path.join(script_dir, "wandb_models", run_info['id'])
                artifact_path = artifact.download(root=download_dir)
                npz_files = [f for f in os.listdir(artifact_path) if f.endswith(".npz")]
                if not npz_files:
                    raise FileNotFoundError(f"No .npz file found in artifact directory '{artifact_path}'")
                data_path = os.path.join(artifact_path, npz_files[0])
            elif run_info['type'] in ['local', 'merged']:
                data_path = run_info['id']
            else:
                raise ValueError(f"Unknown run type: {run_info.get('type')}")

            data = np.load(data_path, allow_pickle=True)
            
            loaded_data['optim_vars'] = to_torch_tensors(data['optim_vars'], device)
            loaded_data['constant_vars'] = to_torch_tensors(data['constant_vars'], device)

            batch_size = loaded_data['optim_vars']['z_w1'].shape[0]
            loaded_data['batch_size'] = batch_size
            
            batch_slider.valmax = batch_size - 1
            batch_slider.ax.set_xlim(0, batch_size - 1)
            batch_slider.set_val(0)
            
            param_text.set_text(f"Loaded: {selected_run_display_name}. Use slider to browse batch.")
            file_loaded_flag[0] = True
            update(0)
        except Exception as e:
            print(f"Error loading data for {selected_run_display_name}: {e}"); traceback.print_exc()
            param_text.set_text(f"Failed to load {selected_run_display_name}: {e}")
        fig.canvas.draw_idle()

    # --- W&B Run Selector Window ---
    # minimal selector UI, separate from aircraft plots
    selector_fig = plt.figure("Select optimisation run")
    
    # Calculate number of columns needed (3-5 columns, max 30 per column)
    max_per_column = 30
    n_columns = max(3, min(5, (len(run_display_names) + max_per_column - 1) // max_per_column))
    
    # Split labels into columns (newest first, going down then across)
    labels_per_column = []
    for col_idx in range(n_columns):
        col_labels = []
        for row_idx in range(max_per_column):
            global_idx = row_idx * n_columns + col_idx
            if global_idx < len(run_display_names):
                col_labels.append(run_display_names[global_idx])
        labels_per_column.append(col_labels)  # Always add the column, even if empty
    
    radio_buttons = []
    for col_idx, col_labels in enumerate(labels_per_column):
        col_width = 0.8 / n_columns  # Use 80% of figure width, divided by total columns
        col_left = 0.1 + col_idx * col_width  # Start at 10% from left
        
        ax_radio = plt.axes([col_left, 0.1, col_width * 0.8, 0.8])  # [left, bottom, width, height]
        radio = RadioButtons(ax_radio, col_labels)
        
        ax_radio.spines['top'].set_visible(False)
        ax_radio.spines['right'].set_visible(False)
        ax_radio.spines['bottom'].set_visible(False)
        ax_radio.spines['left'].set_visible(False)
        
        radio_buttons.append(radio)

    # Connect all radio button groups to the same handler
    for radio in radio_buttons:
        radio.on_clicked(load_run_data)
    
    plt.show(block=False)

    def update(_):
        if not file_loaded_flag[0]:
            param_text.set_text("Select a W&B run from the other window to load data.")
            fig.canvas.draw_idle()
            return
            
        try:
            idx = int(batch_slider.val)
            
            optim_vars = {k: v[idx:idx+1] for k, v in loaded_data['optim_vars'].items()}
            constant_vars = {k: v[idx:idx+1] for k, v in loaded_data['constant_vars'].items()}
            
            # single values for this index
            V_val_tensor = constant_vars['V_samples']
            alt_val_tensor = constant_vars['alt_samples']
            cargo_mass_tensor = constant_vars['cargo_mass_samples']
            internals_vol_req_tensor = constant_vars['cargo_vols_samples']

            z_fuselage = optim_vars['z_F']
            z_wing1 = optim_vars['z_w1']
            z_wing2 = optim_vars['z_w2']
            lift1_requirements = optim_vars['l1_req']
            lift2_requirements = optim_vars['l2_req']
            z_internals = optim_vars['z_I']

            # Interface parameters
            x_interface1 = optim_vars['pl_w1']
            x_interface2 = optim_vars['pl_w2']
            internalsbase_xyz_tensor = optim_vars['pl_I']
            
            with torch.no_grad():
                xyz_I_tensor, lwh_I_tensor = internals_inference_batched(models['internals_generator'], z_internals, internals_vol_req_tensor)
                fuselage_x = fuselage_inference(models['fuselage_VAE'], models['fuselage_norm_std'], models['fuselage_norm_mean'], z_fuselage, enable_gradients=False)
                
                chord1_tensor, span1_tensor, Cl1_tensor, airfoil_points1_tensor, aoas1_tensor = wing_inference(
                    models['wing_generator'], models['airfoil_generator'], models['airfoil_data_mean'], models['airfoil_data_std'], models['cz'],
                    z_wing1, V_val_tensor, alt_val_tensor, lift1_requirements
                )
                chord2_tensor, span2_tensor, Cl2_tensor, airfoil_points2_tensor, aoas2_tensor = wing_inference(
                    models['wing_generator'], models['airfoil_generator'], models['airfoil_data_mean'], models['airfoil_data_std'], models['cz'],
                    z_wing2, V_val_tensor, alt_val_tensor, lift2_requirements
                )

                mission = Mission(safe_convert_to_float(V_val_tensor), safe_convert_to_float(alt_val_tensor))
                rho, mu, a = mission.getDensityViscositySpeedofSound()
                rho_tensor = torch.tensor([rho], dtype=torch.float32, device=device)
                mu_tensor = torch.tensor([mu], dtype=torch.float32, device=device)
                a_tensor = torch.tensor([a], dtype=torch.float32, device=device)
                
                Re1_tensor = rho_tensor * V_val_tensor * chord1_tensor / mu_tensor
                Ma1_tensor = V_val_tensor / a_tensor
                Re2_tensor = rho_tensor * V_val_tensor * chord2_tensor / mu_tensor
                Ma2_tensor = V_val_tensor / a_tensor

            # --- Convert to numpy for plotting ---
            fuselage_params_np = fuselage_x[0].cpu().detach().numpy()
            x_interface1_np = x_interface1[0].cpu().detach().numpy()
            x_interface2_np = x_interface2[0].cpu().detach().numpy()
            internals_xyz_np = xyz_I_tensor[0].cpu().detach().numpy()
            internals_lwh_np = lwh_I_tensor[0].cpu().detach().numpy()
            internalsbase_xyz_np = internalsbase_xyz_tensor[0].cpu().detach().numpy()
            
            airfoil_points1_np = airfoil_points1_tensor[0]; aoa1_np = aoas1_tensor[0]
            span1 = safe_convert_to_float(span1_tensor[0]); chord1 = safe_convert_to_float(chord1_tensor[0])
            Cl1 = safe_convert_to_float(Cl1_tensor[0]); aoa1 = float(aoa1_np.item())
            
            airfoil_points2_np = airfoil_points2_tensor[0]; aoa2_np = aoas2_tensor[0]
            span2 = safe_convert_to_float(span2_tensor[0]); chord2 = safe_convert_to_float(chord2_tensor[0])
            Cl2 = safe_convert_to_float(Cl2_tensor[0]); aoa2 = float(aoa2_np.item())

            lift1_req_val = safe_convert_to_float(lift1_requirements[0])
            lift2_req_val = safe_convert_to_float(lift2_requirements[0])

            # --- Create geometry objects ---
            wing1_obj = BezWing(airfoil_points1_np, aoa1, chord1, span1, Cl1)
            wing2_obj = BezWing(airfoil_points2_np, aoa2, chord2, span2, Cl2)
            
            # Fuselage Segments
            bb_b_front = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_front']])
            bb_a_front = bb_b_front / fuselage_constants['aspect_ratio_front']
            primary_segment1 = PrimarySegment(
                [bb_a_front, bb_b_front], 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_front']]), 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_front']]),
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_front']]), 
                [fuselage_constants['wingbase_x_front'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_front']]), fuselage_constants['wingbase_z_front']],
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']])
            )
            bb_b_rear = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_rear']])
            bb_a_rear = bb_b_rear / fuselage_constants['aspect_ratio_rear']
            primary_segment2 = PrimarySegment(
                [bb_a_rear, bb_b_rear], 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_rear']]), 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_rear']]),
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_rear']]), 
                [safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_x_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_z_rear']])],
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']]) # Using front's grad multiplier
            )
            nose_obj = NoseTailSegment(
                primary_segment1.upper_bezier_curve, primary_segment1.lower_bezier_curve, primary_segment1.boundingbox_curve,
                primary_segment1.boundingbox_dimensions[1], primary_segment1.wingbase_xyz[0],
                fuselage_constants['grad_multiplier_x_1_nose'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_x_tip_nose']]),
                fuselage_constants['delta_z_tip_nose'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_z_top_bulge_nose']]),
                fuselage_constants['delta_z_bottom_bulge_nose'], fuselage_constants['delta_y_bulge_nose'], dir=1, bulge_factor=fuselage_constants['bulge_factor_nose']
            )
            fuselage_obj = Fuselage(primary_segment1, primary_segment2, nose_obj, fuselage_constants['grad_multiplier_x1_bridge'], fuselage_constants['grad_multiplier_x2_bridge'])
            internals_obj = Internals(internals_xyz_np, internals_lwh_np)
            
            # Aircraft
            aircraft = Aircraft(
                wing1_obj, wing2_obj, fuselage_obj, internals_obj,
                safe_convert_to_float(x_interface1_np[1]), # dihedral1
                safe_convert_to_float(x_interface2_np[3]), # dihedral2
                [0.0, safe_convert_to_float(x_interface1_np[0]), 0.0], # wingbase_xyz1
                [safe_convert_to_float(x_interface2_np[0]), safe_convert_to_float(x_interface2_np[1]), safe_convert_to_float(x_interface2_np[2])], # wingbase_xyz2
                internalsbase_xyz_np, mission
            )

            # --- Calculate performance and info text ---
            V_float = safe_convert_to_float(V_val_tensor)
            n_tess_points = 15 # Fixed resolution for performance calculation
            fuselage_max_cross_section_area, fuselage_area, fuselage_volume = aircraft.fuselage.getSurfaceAreaAndVolumeTesselation(n_tess_points)
            
            wing1_mass = aircraft.wing1.getWingMass(V_float, rho)
            wing2_mass = aircraft.wing2.getWingMass(V_float, rho)
            wing1_actual_lift = aircraft.wing1.getNormalizedLift() * 0.5 * rho * V_float**2
            wing2_actual_lift = aircraft.wing2.getNormalizedLift() * 0.5 * rho * V_float**2
            fuselage_mass = aircraft.fuselage.getFirstOrderFuselageMass(wing1_actual_lift, wing2_actual_lift, fuselage_area)
            
            total_mass = fuselage_mass + wing1_mass + wing2_mass + safe_convert_to_float(cargo_mass_tensor)
            required_gravity_lift = GRAVITY * total_mass
            
            # This is the lift requested by the optimizer
            total_model_lift_requirement = np.cos(np.radians(aircraft.dihedral_angle1)) * lift1_req_val + np.cos(np.radians(aircraft.dihedral_angle2)) * lift2_req_val

            # This is the total actual lift from the wings, accounting for dihedral
            total_actual_lift_vertical = np.cos(np.radians(aircraft.dihedral_angle1)) * wing1_actual_lift + np.cos(np.radians(aircraft.dihedral_angle2)) * wing2_actual_lift
            lift_deficit = required_gravity_lift - total_actual_lift_vertical

            # --- Drawing ---
            ax.clear(); ax.grid(False); ax.patch.set_facecolor('white')
            ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')
            ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
            limit = 1.8; ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
            ax.set_box_aspect([1, 1, 1]); ax.set_proj_type('ortho')
            
            res = 20 # Plotting resolution
            figure_width = fig.get_figwidth()
            aircraft.fuselage.getFuselageSurface(ax, res=res, figure_width=figure_width)
            aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'L'); aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'R')
            aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'L'); aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'R')
            aircraft.internals.getBoxSurfaces(ax, aircraft.internalsbase_xyz, figure_width)

            # Constraint Violations
            bb_offset_quality = aircraft.checkBoundingBoxSizeAgreement()
            wingplacement_quality = aircraft.checkWingPlacementAgreement()
            box_inside_quality = aircraft.checkIfInternalsInsideSurface(res=res)

            # --- Text Output ---
            def format_tensor(t, precision=3): return str(np.round(t.detach().cpu().numpy(), precision))
            
            optim_vars_text = (
                f"Optim Vars: z_w1={format_tensor(optim_vars['z_w1'])}, z_w2={format_tensor(optim_vars['z_w2'])}, z_F={format_tensor(optim_vars['z_F'])}, z_I={format_tensor(optim_vars['z_I'])}\n"
                f"l1_req={lift1_req_val:.1f}, l2_req={lift2_req_val:.1f}, pl_w1={format_tensor(optim_vars['pl_w1'])}, pl_w2={format_tensor(optim_vars['pl_w2'])}, pl_I={format_tensor(optim_vars['pl_I'])}"
            )
            constant_vars_text = (
                f"Constant Vars: cargo_mass={safe_convert_to_float(cargo_mass_tensor):.2f}kg, V={V_float:.1f}m/s, alt={safe_convert_to_float(alt_val_tensor):.0f}m\n"
                f"cargo_vols={format_tensor(internals_vol_req_tensor)}"
            )
            perf_text = (
                f"Masses(kg): Total={total_mass:.2f} (W1={wing1_mass:.2f}, W2={wing2_mass:.2f}, Fus={fuselage_mass:.2f}, Cargo={safe_convert_to_float(cargo_mass_tensor):.2f})\n"
                f"Lift(N): Required(Grav)={required_gravity_lift:.1f}, Actual(Aero)={total_actual_lift_vertical:.1f}, Deficit={lift_deficit:.1f}\n"
                f"Lift(N) Comparison: Optimizer Req={total_model_lift_requirement:.1f}\n"
                f"Constraints Violations: BoundingBox={bb_offset_quality:.4f}, WingPlacement={wingplacement_quality:.4f}, InternalsInside={box_inside_quality:.4f}"
            )

            param_text.set_text(f"{optim_vars_text}\n{constant_vars_text}\n---\n{perf_text}")
            fig.canvas.draw_idle()

        except Exception as e:
            print(f"Error in update function: {str(e)}"); traceback.print_exc()
            param_text.set_text(f"Error in update: {str(e)}\nSee console for details.")
            fig.canvas.draw_idle()

    batch_slider.on_changed(update)

    plt.show()

if __name__ == "__main__":
    inspect_optimized_results()


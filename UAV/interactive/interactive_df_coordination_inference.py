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

# Add path to the parent directory
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)  # UAV directory
root_dir = os.path.dirname(parent_dir)  # repository root
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

experiments_dir = os.path.join(parent_dir, "experiments_postprocess")
sys.path.append(experiments_dir)

from UAV.geometry.fuselage import Fuselage
from UAV.geometry.aircraft import Aircraft
from UAV.geometry.mission import Mission
from UAV.geometry.bezwing import BezWing
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.internals import Internals

from UAV.subsystems.forward.subsystem_inference import fuselage_inference, wing_inference, internals_inference_batched, load_subsystem_models

from UAV.III_train_DF_coordination.coordination_model import CoordinationModel, internals_box_volume_limits
from UAV.opti_params import cargo_mass_lim, internals_n_boxes, get_opti_case, equality_constraint_tol
from UAV.subsystems.wing_model.wing_generator import Generator as WingGenerator, V_lims, alt_lims
from UAV.subsystems.fuselage_model.fuselage_ae import VAE as FuselageVAE, fuselage_constants, train_columns
from UAV.subsystems.internals_model.autoregressive_generator import AutoRegressiveBoxGenerator as InternalsGenerator
from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator
from UAV.subsystems.forward.forward import forward as batch_forward
import json

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# ------------------------------------------------------------------------------------------------
# W&B Configuration 
# ------------------------------------------------------------------------------------------------

WANDB_ENTITY = os.getenv("WANDB_ENTITY", "glue-coordination")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "III_Data_Free")  # or "JM Ablation Study"
WANDB_GROUP = "1b-test-gamma1e-1-opt-0.1-div-x10"
ARTIFACT_NAME = "coordination_model" # This is the prefix for the artifact's name (e.g., coordination_model:v0)
ARTIFACT_TYPE = "model"       # This is the type logged in the training script
MODEL_FILENAME = "coordination_model.pth" # Assuming the model file in artifact is 'coordination_model.pth'

# ------------------------------------------------------------------------------------------------


GRAVITY = 9.81 # Acceleration due to gravity (m/s^2)

def safe_convert_to_float(tensor_value):
    """Tensor/array/number to a Python float."""
    if isinstance(tensor_value, torch.Tensor):
        tensor_value = tensor_value.detach()
        tensor_value = tensor_value.cpu()
        numpy_value = tensor_value.numpy()
        return float(numpy_value)
    elif isinstance(tensor_value, np.ndarray):
        return float(tensor_value)
    else:
        return float(tensor_value)

def create_coordination_model_inference():
    models_dir = os.path.dirname(os.path.abspath(__file__))
    # Initialize with a safe default zj_dim; will be replaced after selecting a W&B run
    coordination_model = CoordinationModel(zj_dim=2, device=device).to(device)
    coordination_model.eval()

    # --- Case selection (controls which sliders are shown) ---
    opti_case = os.getenv("OPTI_CASE", "case_1_a")
    λ_mass, λ_drag, case_cargo_mass, case_volume_requirements, case_V, case_alt, selected_training_condition = get_opti_case(opti_case)
    # Prepare case defaults for when sliders are hidden
    case_defaults = {
        'V': float(case_V),
        'alt': float(case_alt),
        'cargo_mass': float(case_cargo_mass),
        'internals_vols': [float(v) for v in case_volume_requirements.tolist()],
    }

    # --- Load Subsystem Models ---
    # Subsystem models will be loaded dynamically based on the selected W&B run.
    subsystem_models = {}

    # --- Main Figure Setup (Plot and Sliders) ---
    fig = plt.figure(figsize=(30, 20))  
    ax = fig.add_subplot(111, projection='3d')
    ax.grid(False)
    fig.patch.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')

    # --- Parameter Table Figure Setup ---
    table_fig, table_ax = plt.subplots(figsize=(16, 9))
    table_fig.canvas.manager.set_window_title('Aircraft Parameters')
    table_ax.axis('off')

    # Adjust layout for a larger plot and more compact sliders
    current_zj_dim = 2  # default until a model is loaded; updated from W&B run config
    total_sliders = current_zj_dim + 4 + internals_n_boxes  # z_joints + V + alt + cargo_mass + box_volumes + resolution
    slider_height_each = 0.012  # height per slider
    slider_vspace_increment = 0.018  # vertical step per slider
    
    sliders_total_vertical_span = total_sliders * slider_vspace_increment
    plot_bottom_margin = 0.02 + sliders_total_vertical_span

    plt.subplots_adjust(left=0.02, right=0.98, bottom=plot_bottom_margin, top=0.98)

    param_text = fig.text(0.5, 0.95, 'Initializing...', fontsize=9, ha='center', va='top')

    sliders = {}
    slider_axes_list = []

    slider_width = 0.50
    slider_x_pos = (1 - slider_width) / 2 # Centered
    
    # Sliders will be placed from y=0.03 upwards, within the space defined by sliders_total_vertical_span
    current_slider_y = 0.03 # Starting y position for the first (bottom-most) slider

    def add_main_slider(name, label, valmin, valmax, valinit, valstep=None):
        nonlocal current_slider_y
        s_ax = fig.add_axes([slider_x_pos, current_slider_y, slider_width, slider_height_each])
        slider_obj = Slider(ax=s_ax, label=label, valmin=valmin, valmax=valmax, valinit=valinit, valstep=valstep)
        sliders[name] = slider_obj
        slider_axes_list.append(s_ax)
        current_slider_y += slider_vspace_increment
        return slider_obj

    # Constants from W&B run (None means use sliders)
    constants = {
        'V': None,
        'alt': None,
        'cargo_mass': None,
        'internals_vols': None,  # should be list[float] of length internals_n_boxes
    }

    def rebuild_sliders(zj_dim: int):
        nonlocal sliders, slider_axes_list, current_slider_y, total_sliders, current_zj_dim
        # Remove existing slider axes from the figure
        for s_ax in slider_axes_list:
            try:
                s_ax.remove()
            except Exception:
                pass
        sliders = {}
        slider_axes_list = []
        current_slider_y = 0.03
        current_zj_dim = int(zj_dim)
        # Decide which physical sliders to show based on training condition
        show_V = selected_training_condition == "full_range"
        show_alt = selected_training_condition == "full_range"
        show_boxes = selected_training_condition in ("full_range", "fixed_except_boxes")
        show_cargo = selected_training_condition in ("full_range", "fixed_except_boxes")

        # Count only shown sliders
        n_phys = 0
        n_phys += 1 if show_cargo else 0
        n_phys += 1 if show_alt else 0
        n_phys += 1 if show_V else 0
        n_box = internals_n_boxes if show_boxes else 0
        total_sliders = current_zj_dim + n_phys + n_box + 1  # +1 for resolution
        sliders_total_vertical_span = total_sliders * slider_vspace_increment
        plot_bottom_margin = 0.02 + sliders_total_vertical_span
        try:
            plt.subplots_adjust(left=0.02, right=0.98, bottom=plot_bottom_margin, top=0.98)
        except Exception:
            pass

        # Create sliders (order determines their stacking, from bottom up)
        if show_cargo:
            cargo_init = (constants['cargo_mass'] if constants['cargo_mass'] is not None else case_defaults['cargo_mass'])
            add_main_slider('cargo_mass', 'Cargo Mass [kg]', cargo_mass_lim[0], cargo_mass_lim[1], cargo_init)
        if show_boxes:
            for i in range(internals_n_boxes):
                vol_init = (constants['internals_vols'][i] if isinstance(constants['internals_vols'], (list, tuple)) and len(constants['internals_vols']) == internals_n_boxes else case_defaults['internals_vols'][i])
                add_main_slider(f'internals_vol_req_{i}', f'Box {i} Vol [m³]', internals_box_volume_limits[0], internals_box_volume_limits[1], vol_init)
        if show_alt:
            alt_init = (constants['alt'] if constants['alt'] is not None else case_defaults['alt'])
            add_main_slider('alt', 'Alt [m]', alt_lims[0], alt_lims[1], alt_init)
        if show_V:
            V_init = (constants['V'] if constants['V'] is not None else case_defaults['V'])
            add_main_slider('V', 'V [m/s]', V_lims[0], V_lims[1], V_init)
        for i in reversed(range(current_zj_dim)):
            add_main_slider(f'z_joint_{i}', f'z_joint[{i}]', -3.5, 3.5, 0.0)
        add_main_slider('resolution', 'Resolution', 4, 30, 10, 1)

        # Re-bind callbacks to use the updated sliders
        for slider_widget in sliders.values():
            slider_widget.on_changed(update)

    # Sliders will be created after update() is defined to safely bind callbacks

    fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}
    model_loaded_flag = [False]

    # --- W&B Run Fetching (common for selector window) ---
    wandb_runs_data = {}
    # Temporary list for actual run display names to allow sorting/reversing
    collected_run_display_items = [] 

    try:
        group_msg = f", group '{WANDB_GROUP}'" if WANDB_GROUP else ""
        print(f"Fetching runs from W&B project: {WANDB_ENTITY}/{WANDB_PROJECT}{group_msg}...")
        api = wandb.Api(timeout=19)
        # Use group filter if provided to avoid listing all runs in the project
        runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"group": WANDB_GROUP} if WANDB_GROUP else None)
        for run in runs:
            has_model_artifact = False
            for art in run.logged_artifacts():
                if art.type == ARTIFACT_TYPE and art.name.startswith(ARTIFACT_NAME + ":"):
                    # Fetch zj_dim from run config if present; default to 2
                    try:
                        cfg = getattr(run, 'config', {})
                        zj_dim = int(cfg.get('zj_dim', 2))
                    except Exception:
                        zj_dim = 2
                    # Read potential constants
                    def _safe_float(x):
                        try:
                            return float(x)
                        except Exception:
                            return None
                    def _safe_list(x):
                        try:
                            if isinstance(x, (list, tuple)):
                                return [float(v) for v in x]
                            return None
                        except Exception:
                            return None
                    V_const_cfg = _safe_float(cfg.get('V_const'))
                    alt_const_cfg = _safe_float(cfg.get('alt_const'))
                    cargo_mass_const_cfg = _safe_float(cfg.get('cargo_mass_const'))
                    vols_const_cfg = _safe_list(cfg.get('volume_requirements_const'))
                    wandb_runs_data[run.name] = {
                        "id": run.id,
                        "version": art.version,
                        "artifact_full_name": art.name,
                        "zj_dim": zj_dim,
                        "V_const": V_const_cfg,
                        "alt_const": alt_const_cfg,
                        "cargo_mass_const": cargo_mass_const_cfg,
                        "volume_requirements_const": vols_const_cfg,
                        "no_fuselage_spectral_normalization": cfg.get('no_fuselage_spectral_normalization', False),
                        "use_dedicated_optimizer": cfg.get('dedicated_equality_constraint_optimizer', False),
                        "architecture": cfg.get("architecture", "wide-res"),
                        "n_resblocks": cfg.get("n_resblocks", 3),
                        "resblock_width_multiplier": cfg.get("resblock_width_multiplier", 2),
                        "depth": cfg.get("depth", 40),
                        "width": cfg.get("width", 488),
                    }
                    collected_run_display_items.append(f"{run.name} ({run.state})")
                    has_model_artifact = True
                    break
            if not has_model_artifact:
                print(f"Run {run.name} (ID: {run.id}, State: {run.state}) skipped, no artifact of type '{ARTIFACT_TYPE}' named '{ARTIFACT_NAME}:...' found.")
        
        # Reverse the collected run items so newest appears first in the list
        collected_run_display_items.reverse()

        run_display_names = ["No Model Loaded"]
        run_display_names.extend(collected_run_display_items)

        if not wandb_runs_data:
            print(f"No runs found with artifact type '{ARTIFACT_TYPE}' named '{ARTIFACT_NAME}:...' in project '{WANDB_ENTITY}/{WANDB_PROJECT}'.")
            run_display_names.append("No suitable W&B runs found")
        else:
            print(f"Found {len(wandb_runs_data)} runs with suitable artifacts. Displaying newest first.")
            
    except Exception as e:
        print(f"Error fetching W&B runs: {e}"); traceback.print_exc()
        if 'run_display_names' not in locals():
            run_display_names = ["No Model Loaded"]
        run_display_names.append("Error fetching W&B runs")

    # --- Model Loading Function (called by selector window) ---
    def load_model_from_wandb(selected_run_display_name):
        nonlocal coordination_model, subsystem_models
        model_loaded_flag[0] = False
        ax.clear(); ax.grid(False); ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
        limit = 1.8; ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
        ax.set_box_aspect([1,1,1])

        if selected_run_display_name == "No Model Loaded" or "Error fetching" in selected_run_display_name or "No suitable" in selected_run_display_name:
            param_text.set_text("No W&B model selected or error during fetch.")
            table_ax.clear(); table_ax.axis('off')
            table_ax.text(0.5, 0.5, "No model loaded.", ha='center', va='center', fontsize=12)
            table_fig.canvas.draw_idle()
            fig.canvas.draw_idle()
            return

        actual_run_name = selected_run_display_name.split(" (")[0]
        if actual_run_name not in wandb_runs_data:
            param_text.set_text(f"Error: Run data for '{actual_run_name}' not found.")
            print(f"Selected run '{actual_run_name}' not in {wandb_runs_data.keys()}")
            fig.canvas.draw_idle()
            return

        run_info = wandb_runs_data[actual_run_name]
        
        # Dynamically load subsystem models based on run config
        use_no_sn = run_info.get('no_fuselage_spectral_normalization', False)
        print(f"Loading subsystem models with no_fuselage_spectral_normalization={use_no_sn}...")
        subsystem_models = load_subsystem_models(device, parent_dir, use_no_sn_fuselage=use_no_sn)
        print("Subsystem models loaded.")

        param_text.set_text(f"Loading: {actual_run_name}..."); fig.canvas.draw_idle()
        try:
            artifact = api.artifact(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{run_info['artifact_full_name']}", type=ARTIFACT_TYPE)
            download_dir = os.path.join(models_dir, "wandb_models", run_info['id'])
            if not os.path.exists(download_dir): os.makedirs(download_dir)
            artifact_download_path = artifact.download(root=download_dir)
            model_file_path = os.path.join(artifact_download_path, MODEL_FILENAME)
            if not os.path.exists(model_file_path):
                pth_files = [f for f in os.listdir(artifact_download_path) if f.endswith(".pth")]
                if len(pth_files) == 1: model_file_path = os.path.join(artifact_download_path, pth_files[0])
                else: raise FileNotFoundError(f"Could not locate '{MODEL_FILENAME}' or unique .pth in '{artifact_download_path}'")
            
            # Re-initialize model before loading new weights to clear old ones, if any
            zj_dim_selected = int(run_info.get('zj_dim', 2))
            use_dedicated_opt = run_info.get('use_dedicated_optimizer', False)
            
            # Architecture parameters
            architecture = run_info.get('architecture', 'wide-res')
            n_resblocks = int(run_info.get('n_resblocks', 3))
            resblock_width_multiplier = int(run_info.get('resblock_width_multiplier', 2))
            depth = int(run_info.get('depth', 40))
            width = int(run_info.get('width', 488))
            
            # Update constants from selected run
            constants['V'] = run_info.get('V_const', None)
            constants['alt'] = run_info.get('alt_const', None)
            constants['cargo_mass'] = run_info.get('cargo_mass_const', None)
            vols = run_info.get('volume_requirements_const', None)
            if isinstance(vols, list) and len(vols) == internals_n_boxes:
                constants['internals_vols'] = vols
            else:
                constants['internals_vols'] = None
            
            coordination_model = CoordinationModel(
                zj_dim=zj_dim_selected, 
                device=device, 
                use_dedicated_optimizer=use_dedicated_opt,
                architecture=architecture,
                n_resblocks=n_resblocks,
                resblock_width_multiplier=resblock_width_multiplier,
                depth=depth,
                width=width
            ).to(device) 
            coordination_model.load_state_dict(torch.load(model_file_path, map_location=device))
            coordination_model.eval()
            param_text.set_text(f"Loaded: {actual_run_name}. Adjust sliders.")
            model_loaded_flag[0] = True
            # Rebuild sliders according to selected zj_dim
            rebuild_sliders(zj_dim_selected)
            update(None)
        except Exception as e:
            print(f"Error loading model from W&B: {e}"); traceback.print_exc()
            param_text.set_text(f"Failed to load {actual_run_name}: {e}")
        fig.canvas.draw_idle()

    # --- W&B Run Selector Window ---
    selector_fig_height = max(3.5, len(run_display_names) * 0.30) 
    selector_fig = plt.figure(figsize=(7, selector_fig_height))
    selector_fig.canvas.manager.set_window_title('Select W&B Run')
    selector_ax = selector_fig.add_axes([0.1, 0.05, 0.85, 0.9])
    wandb_run_selector = RadioButtons(selector_ax, run_display_names, active=0)
    for label in wandb_run_selector.labels:
        label.set_fontsize(11)
    wandb_run_selector.on_clicked(load_model_from_wandb)
    # selector_fig.tight_layout() # This can cause warnings with manually placed axes
    plt.show(block=False)

    # --- Main Update Function (for main figure) ---
    def update(_):
        if not model_loaded_flag[0]:
            if wandb_run_selector.value_selected == "No Model Loaded":
                param_text.set_text("Select a W&B run from the other window to load a model.")
                table_ax.clear(); table_ax.axis('off')
                table_ax.text(0.5, 0.5, "Select a W&B run to begin.", ha='center', va='center', fontsize=12)
                table_fig.canvas.draw_idle()
            # If a run is selected but not loaded, the loading function shows progress.
            # We don't need to do anything here for the table, as it will be updated upon successful load.
            fig.canvas.draw_idle()
            return
        try:
            selected_run_display_name = wandb_run_selector.value_selected
            actual_run_name = selected_run_display_name.split(" (")[0]

            latent_values = [sliders[f'z_joint_{i}'].val for i in range(current_zj_dim)]
            V_val = (sliders['V'].val if 'V' in sliders else (constants['V'] if constants['V'] is not None else case_defaults['V']))
            alt_val = (sliders['alt'].val if 'alt' in sliders else (constants['alt'] if constants['alt'] is not None else case_defaults['alt']))
            cargo_mass_val = (sliders['cargo_mass'].val if 'cargo_mass' in sliders else (constants['cargo_mass'] if constants['cargo_mass'] is not None else case_defaults['cargo_mass']))
            if 'internals_vol_req_0' in sliders:
                internals_vol_req_vals = [sliders[f'internals_vol_req_{i}'].val for i in range(internals_n_boxes)]
            else:
                internals_vol_req_vals = (constants['internals_vols'] if isinstance(constants['internals_vols'], list) and len(constants['internals_vols']) == internals_n_boxes else case_defaults['internals_vols'])

            # Convert to PyTorch tensors (single batch)
            z_joint = torch.tensor([latent_values], dtype=torch.float32).to(device)
            cargo_mass_tensor = torch.tensor([cargo_mass_val], dtype=torch.float32).to(device)
            V_tensor = torch.tensor([V_val], dtype=torch.float32).to(device)
            alt_tensor = torch.tensor([alt_val], dtype=torch.float32).to(device)
            internals_vol_req_tensor = torch.tensor([internals_vol_req_vals], dtype=torch.float32).to(device)

            # Generate aircraft parameters using the joint model
            with torch.no_grad():
                z_fuselage, z_wing1, z_wing2, lift1_requirements, lift2_requirements, x_interface1, x_interface2, z_internals, internalsbase_xyz_tensor, _, _, _ = coordination_model.forward(z_joint, cargo_mass_tensor, internals_vol_req_tensor, V_tensor, alt_tensor)
                
                xyz_I_tensor, lwh_I_tensor = internals_inference_batched(subsystem_models['internals_generator'], z_internals, internals_vol_req_tensor)
                
                fuselage_x = fuselage_inference(
                    subsystem_models['fuselage_VAE'], subsystem_models['fuselage_norm_std'], 
                    subsystem_models['fuselage_norm_mean'], z_fuselage, enable_gradients=False
                )
                try:
                    chord1_tensor, span1_tensor, Cl1_tensor, airfoil_points1_tensor, aoas1_tensor = wing_inference(
                        subsystem_models['wing_generator'], subsystem_models['airfoil_generator'], 
                        subsystem_models['airfoil_data_mean'], subsystem_models['airfoil_data_std'], 
                        subsystem_models['cz'], z_wing1, V_tensor, alt_tensor, lift1_requirements
                    )
                    chord2_tensor, span2_tensor, Cl2_tensor, airfoil_points2_tensor, aoas2_tensor = wing_inference(
                        subsystem_models['wing_generator'], subsystem_models['airfoil_generator'], 
                        subsystem_models['airfoil_data_mean'], subsystem_models['airfoil_data_std'], 
                        subsystem_models['cz'], z_wing2, V_tensor, alt_tensor, lift2_requirements
                    )
                except Exception as e:
                    print(f"Error during wing_inference: {e}"); traceback.print_exc()
                    param_text.set_text(f"Error in wing_inference: {str(e)}")
                    fig.canvas.draw_idle()
                    return
                mission = Mission(V_val, alt_val)
                rho, mu, a = mission.getDensityViscositySpeedofSound()
                rho_tensor = torch.tensor([rho], dtype=torch.float32).to(device)
                mu_tensor = torch.tensor([mu], dtype=torch.float32).to(device)
                a_tensor = torch.tensor([a], dtype=torch.float32).to(device)
                Re1_tensor = rho_tensor * V_tensor * chord1_tensor / mu_tensor
                Ma1_tensor = V_tensor / a_tensor
                Re2_tensor = rho_tensor * V_tensor * chord2_tensor / mu_tensor
                Ma2_tensor = V_tensor / a_tensor

            fuselage_params_np = fuselage_x[0].cpu().detach().numpy()
            x_interface1_np = x_interface1[0].cpu().detach().numpy()
            x_interface2_np = x_interface2[0].cpu().detach().numpy()

            internals_xyz_np = xyz_I_tensor[0].cpu().detach().numpy()
            internals_lwh_np = lwh_I_tensor[0].cpu().detach().numpy()
            internalsbase_xyz_np = internalsbase_xyz_tensor[0].cpu().detach().numpy()
            
            airfoil_points1_np = airfoil_points1_tensor[0]
            aoa1_np = aoas1_tensor[0]
            span1 = safe_convert_to_float(span1_tensor[0])
            chord1 = safe_convert_to_float(chord1_tensor[0])
            Cl1 = safe_convert_to_float(Cl1_tensor[0])
            aoa1 = float(aoa1_np.item())
            airfoil_points2_np = airfoil_points2_tensor[0]
            aoa2_np = aoas2_tensor[0]
            span2 = safe_convert_to_float(span2_tensor[0])
            chord2 = safe_convert_to_float(chord2_tensor[0])
            Cl2 = safe_convert_to_float(Cl2_tensor[0])
            aoa2 = float(aoa2_np.item())
            z_fuselage_np = z_fuselage[0].cpu().detach().numpy()
            z_wing1_np = z_wing1[0].cpu().detach().numpy()
            z_wing2_np = z_wing2[0].cpu().detach().numpy()
            lift1_req_val = safe_convert_to_float(lift1_requirements[0])
            lift2_req_val = safe_convert_to_float(lift2_requirements[0])
            wing1_obj = BezWing(airfoil_points1_np, aoa1, chord1, span1, Cl1)
            wing2_obj = BezWing(airfoil_points2_np, aoa2, chord2, span2, Cl2)
            bb_b_front = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_front']])
            bb_a_front = bb_b_front / fuselage_constants['aspect_ratio_front']
            fus_seg1_boundingbox_dimensions = [bb_a_front, bb_b_front]
            fus_seg1_Z_roof = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_front']])
            fus_seg1_Z_floor = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_front']])
            fus_seg1_dihedral_angle = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_front']])
            fus_seg1_wingbase_xyz = [
                fuselage_constants['wingbase_x_front'],
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_front']]),
                fuselage_constants['wingbase_z_front']
            ]
            fus_seg1_grad_multiplier = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']])
            primary_segment1 = PrimarySegment(
                fus_seg1_boundingbox_dimensions, fus_seg1_Z_roof, fus_seg1_Z_floor,
                fus_seg1_dihedral_angle, fus_seg1_wingbase_xyz, fus_seg1_grad_multiplier
            )
            bb_b_rear = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_rear']])
            bb_a_rear = bb_b_rear / fuselage_constants['aspect_ratio_rear']
            fus_seg2_boundingbox_dimensions = [bb_a_rear, bb_b_rear]
            fus_seg2_Z_roof = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_rear']])
            fus_seg2_Z_floor = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_rear']])
            fus_seg2_dihedral_angle = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_rear']])
            fus_seg2_wingbase_xyz = [
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_x_rear']]),
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_rear']]),
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_z_rear']])
            ]
            fus_seg2_grad_multiplier = fus_seg1_grad_multiplier
            primary_segment2 = PrimarySegment(
                fus_seg2_boundingbox_dimensions, fus_seg2_Z_roof, fus_seg2_Z_floor,
                fus_seg2_dihedral_angle, fus_seg2_wingbase_xyz, fus_seg2_grad_multiplier
            )
            nose_delta_x_tip = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_x_tip_nose']])
            nose_delta_z_top_bulge = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_z_top_bulge_nose']])
            nose_obj = NoseTailSegment(
                primary_segment1.upper_bezier_curve, primary_segment1.lower_bezier_curve,
                primary_segment1.boundingbox_curve,
                primary_segment1.boundingbox_dimensions[1],
                primary_segment1.wingbase_xyz[0],
                fuselage_constants['grad_multiplier_x_1_nose'],
                nose_delta_x_tip,
                fuselage_constants['delta_z_tip_nose'],
                nose_delta_z_top_bulge,
                fuselage_constants['delta_z_bottom_bulge_nose'],
                fuselage_constants['delta_y_bulge_nose'],
                dir=1,
                bulge_factor=fuselage_constants['bulge_factor_nose']
            )
            fuselage_obj = Fuselage(
                primary_segment1, primary_segment2, nose_obj,
                fuselage_constants['grad_multiplier_x1_bridge'],
                fuselage_constants['grad_multiplier_x2_bridge']
            )
            aircraft_wingbase_xyz1_val = [0.0, safe_convert_to_float(x_interface1_np[0]), 0.0]
            aircraft_dihedral_angle1_val = safe_convert_to_float(x_interface1_np[1])
            aircraft_wingbase_xyz2_val = [safe_convert_to_float(x_interface2_np[0]), safe_convert_to_float(x_interface2_np[1]), safe_convert_to_float(x_interface2_np[2])]
            aircraft_dihedral_angle2_val = safe_convert_to_float(x_interface2_np[3])
            
            internals_obj = Internals(internals_xyz_np, internals_lwh_np)

            aircraft = Aircraft(
                wing1_obj, wing2_obj, fuselage_obj, internals_obj,
                aircraft_dihedral_angle1_val, aircraft_dihedral_angle2_val,
                aircraft_wingbase_xyz1_val, aircraft_wingbase_xyz2_val,
                internalsbase_xyz_np, mission
            )
            # Calculate actual lift forces from wings
            V_float = safe_convert_to_float(V_tensor[0])
            wing1_normalized_lift = safe_convert_to_float(aircraft.wing1.getNormalizedLift())
            wing2_normalized_lift = safe_convert_to_float(aircraft.wing2.getNormalizedLift())
            wing1_actual_lift = wing1_normalized_lift * 0.5 * rho * V_float**2
            wing2_actual_lift = wing2_normalized_lift * 0.5 * rho * V_float**2
            n_tess_points = int(round(sliders['resolution'].val))  # Use resolution for tessellation
            fuselage_max_cross_section_area, fuselage_area, fuselage_volume = aircraft.fuselage.getSurfaceAreaAndVolumeTesselation(n_tess_points)
            fuselage_frontal_area = aircraft.fuselage.getFrontalArea(n_points=n_tess_points)
            area_info = f"Fuselage Area: {fuselage_area:.2f}m² (n={n_tess_points})   Fuselage Volume: {fuselage_volume:.2f}m³ (n={n_tess_points})   Fuselage Frontal Area: {fuselage_frontal_area:.2f}m² Fuselage Max Cross Section Area: {fuselage_max_cross_section_area:.2f}m²"
            wing1_info = f"Wing1: Chd={chord1:.3f}m, Spn={span1:.3f}m, Cl={Cl1:.3f}, AoA={aoa1:.3f}°, LiftReq={lift1_req_val:.1f}N, LiftAct={wing1_actual_lift:.1f}N"
            wing2_info = f"Wing2: Chd={chord2:.3f}m, Spn={span2:.3f}m, Cl={Cl2:.3f}, AoA={aoa2:.3f}°, LiftReq={lift2_req_val:.1f}N, LiftAct={wing2_actual_lift:.1f}N"
            mission_info = f"Mission: Ma={safe_convert_to_float(Ma1_tensor[0]):.3f}, Re1={safe_convert_to_float(Re1_tensor[0]):.2e}, Re2={safe_convert_to_float(Re2_tensor[0]):.2e}"

            wing1_mass_val = safe_convert_to_float(aircraft.wing1.getWingMass(V_float, rho))
            wing2_mass_val = safe_convert_to_float(aircraft.wing2.getWingMass(V_float, rho))
            fuselage_mass_val = safe_convert_to_float(aircraft.fuselage.getFirstOrderFuselageMass(wing1_actual_lift, wing2_actual_lift, fuselage_area))
            mass_info = f"Masses: W1={wing1_mass_val:.2f}kg, W2={wing2_mass_val:.2f}kg, Fus={fuselage_mass_val:.2f}kg"
            D, D_n, CD0_fus, S_wet, S_ref = aircraft.fuselage.getDrag(rho, mu, V_float, fuselage_frontal_area, fuselage_area)
            drag_info = f"Fuselage: CD0={CD0_fus:.5f}, D={D:.1f}N, S_wet={S_wet:.2f}m², S_ref={S_ref:.2f}m²"
            total_mass = fuselage_mass_val + wing1_mass_val + wing2_mass_val + cargo_mass_val
            required_gravity_lift = GRAVITY * total_mass
            total_model_lift_requirement = np.cos(np.radians(aircraft.dihedral_angle1)) * lift1_req_val + np.cos(np.radians(aircraft.dihedral_angle2)) * lift2_req_val
            lift_deficit = required_gravity_lift - total_model_lift_requirement
            if total_model_lift_requirement != 0: relative_lift_deficit_percent = (lift_deficit / total_model_lift_requirement) * 100
            else: relative_lift_deficit_percent = float('inf')
            lift_deficit_info = f"Required Lift 1+2: {total_model_lift_requirement:.1f}N, Req. Gravity Lift: {required_gravity_lift:.1f}N, Deficit: {lift_deficit:.1f}N ({relative_lift_deficit_percent:+.2f}%)"
            ax.clear(); ax.grid(False); ax.patch.set_facecolor('white')
            ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')
            ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
            # fixed limits right after clearing
            limit = 1.8; ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
            ax.set_box_aspect([1,1,1]); ax.set_proj_type('ortho')
            res = int(round(sliders['resolution'].val))
            try:
                figure_width = fig.get_figwidth()
                aircraft.fuselage.getFuselageSurface(ax, res=res, figure_width=figure_width)
                aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'L')
                aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'R')
                aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'L')
                aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'R')
                aircraft.internals.getBoxSurfaces(ax, aircraft.internalsbase_xyz, figure_width)

                # Build placement tensors for batch forward (batch_size=1)
                pl_w1 = torch.tensor([[aircraft_wingbase_xyz1_val[1], aircraft_dihedral_angle1_val]], dtype=torch.float32, device=device)
                pl_w2 = torch.tensor([[aircraft_wingbase_xyz2_val[0], aircraft_wingbase_xyz2_val[1], aircraft_wingbase_xyz2_val[2], aircraft_dihedral_angle2_val]], dtype=torch.float32, device=device)
                pl_I = torch.tensor([aircraft.internalsbase_xyz], dtype=torch.float32, device=device)

                # Compute constraints/objectives via real forward()
                outputs = batch_forward(
                    batch_size=1,
                    z_w1=z_wing1, z_w2=z_wing2, z_F=z_fuselage, z_I=z_internals,
                    cargo_mass=cargo_mass_tensor, V=V_tensor, alt=alt_tensor, cargo_vols=internals_vol_req_tensor,
                    l1_req=lift1_requirements.view(-1), l2_req=lift2_requirements.view(-1),
                    pl_w1=pl_w1, pl_w2=pl_w2, pl_I=pl_I,
                    wing_generator=subsystem_models['wing_generator'], fuselage_VAE=subsystem_models['fuselage_VAE'], internals_generator=subsystem_models['internals_generator'],
                    fuselage_norm_std=subsystem_models['fuselage_norm_std'], fuselage_norm_mean=subsystem_models['fuselage_norm_mean'],
                    airfoil_batch_generator=subsystem_models['airfoil_batch_generator'], airfoil_data_mean_batch=subsystem_models['airfoil_data_mean_batch'], airfoil_data_std_batch=subsystem_models['airfoil_data_std_batch'], cz_batch=subsystem_models['cz_batch'],
                    mode='measure'
                )

                (O_mass_t, O_drag_t, C_lift_t, C_box_pl_t, C_bb_t, C_wx_t, C_di_t, C_lift_tol_t, C_wx_tol_t, C_di_tol_t) = outputs
                def t2f(t):
                    try:
                        return float(t.reshape(-1)[0].item())
                    except Exception:
                        return float(t)
                O_mass_s = t2f(O_mass_t)
                O_drag_s = t2f(O_drag_t)
                C_bb_s = t2f(C_bb_t)
                C_box_pl_s = t2f(C_box_pl_t)
                C_di_tol_s = t2f(C_di_tol_t)
                C_wx_tol_s = t2f(C_wx_tol_t)
                C_lift_tol_s = t2f(C_lift_tol_t)

                # --- Check for constraint violations ---
                violation_threshold = 1e-4
                violations = []
                constraint_values = {
                    'C_lift_tol': C_lift_tol_s,
                    'C_box_pl': C_box_pl_s,
                    'C_bb': C_bb_s,
                    'C_wx_tol': C_wx_tol_s,
                    'C_di_tol': C_di_tol_s,
                }
                
                for constraint_name, constraint_value in constraint_values.items():
                    if constraint_value >= violation_threshold:
                        violations.append((constraint_name, constraint_value))
                        print(f"Violation {constraint_name}: {constraint_value:.3e}")
                
                # --- Update Parameter Display ---
                table_ax.clear()
                table_ax.axis('off')
                
                violation_text = ""
                if violations:
                    violation_text = "CONSTRAINT VIOLATIONS\n"
                    for constraint_name, constraint_value in violations:
                        violation_text += f"  Violation {constraint_name}: {constraint_value:.3e}\n"
                    violation_text += "\n"
                    table_ax.text(0.5, 0.98, violation_text, ha='center', va='top', 
                                 fontsize=11, fontfamily='monospace', 
                                 bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8),
                                 color='red', weight='bold')
                
                # Data sections
                sections = {
                    "Mission & Performance": [
                        ("V (m/s)", f"{V_val:.2f}"),
                        ("Altitude (m)", f"{alt_val:.0f}"),
                        ("Mach", f"{safe_convert_to_float(Ma1_tensor[0]):.3f}"),
                        ("Reynolds (Wing1)", f"{safe_convert_to_float(Re1_tensor[0]):.2e}"),
                        ("Reynolds (Wing2)", f"{safe_convert_to_float(Re2_tensor[0]):.2e}"),
                    ],
                    "Mass (kg)": [
                        ("Cargo", f"{cargo_mass_val:.2f}"),
                        ("Wing 1", f"{wing1_mass_val:.2f}"),
                        ("Wing 2", f"{wing2_mass_val:.2f}"),
                        ("Fuselage", f"{fuselage_mass_val:.2f}"),
                        ("Total", f"{total_mass:.2f}"),
                    ],
                    "Lift (N)": [
                        ("Required (Gravity)", f"{required_gravity_lift:.1f}"),
                        ("Supplied (Aero)", f"{total_model_lift_requirement:.1f}"),
                        ("Deficit", f"{lift_deficit:.1f} ({relative_lift_deficit_percent:+.2f}%)"),
                    ],
                    "Drag (N)": [
                        ("Fuselage", f"{D:.1f}"),
                    ],
                    "Objectives & Constraints": [
                        ("O_mass", f"{O_mass_s:.3f}"),
                        ("O_drag", f"{O_drag_s:.4f}"),
                        ("C_lift_tol", f"{C_lift_tol_s:.4f}"),
                        ("C_box_pl", f"{C_box_pl_s:.4f}"),
                        ("C_bb", f"{C_bb_s:.4f}"),
                        ("C_wx_tol", f"{C_wx_tol_s:.4f}"),
                        ("C_di_tol", f"{C_di_tol_s:.4f}"),
                    ],
                    "Wing 1": [
                        ("Chord (m)", f"{chord1:.3f}"),
                        ("Span (m)", f"{span1:.3f}"),
                        ("CL", f"{Cl1:.3f}"),
                        ("AoA (°)", f"{aoa1:.3f}"),
                        ("Lift Req. (N)", f"{lift1_req_val:.1f}"),
                        ("Lift Actual (N)", f"{wing1_actual_lift:.1f}"),
                    ],
                    "Wing 2": [
                        ("Chord (m)", f"{chord2:.3f}"),
                        ("Span (m)", f"{span2:.3f}"),
                        ("CL", f"{Cl2:.3f}"),
                        ("AoA (°)", f"{aoa2:.3f}"),
                        ("Lift Req. (N)", f"{lift2_req_val:.1f}"),
                        ("Lift Actual (N)", f"{wing2_actual_lift:.1f}"),
                    ],
                    "Fuselage": [
                        ("Surface Area (m²)", f"{fuselage_area:.2f}"),
                        ("Volume (m³)", f"{fuselage_volume:.2f}"),
                        ("Frontal Area (m²)", f"{fuselage_frontal_area:.2f}"),
                        ("CD0", f"{CD0_fus:.5f}"),
                    ]
                }

                # Add fuselage latent codes to a new section
                fuselage_latent_data = []
                for i, z_val in enumerate(z_fuselage_np):
                    fuselage_latent_data.append((f"z_fus[{i}]", f"{z_val:.3f}"))
                sections["Fuselage Latents"] = fuselage_latent_data

                # Define column layout
                column_layout = [
                    ["Mission & Performance", "Mass (kg)"],
                    ["Lift (N)", "Drag (N)", "Objectives & Constraints"],
                    ["Wing 1", "Wing 2"],
                    ["Fuselage", "Fuselage Latents"]
                ]
                
                x_positions = [0.02, 0.27, 0.52, 0.77]
                # Adjust starting y-position based on whether violations are shown
                y_start = 0.88 if violations else 0.95
                for i, column_sections in enumerate(column_layout):
                    column_text = ""
                    for section_name in column_sections:
                        if section_name in sections:
                            column_text += f"--- {section_name} ---\n"
                            for label, value in sections[section_name]:
                                column_text += f"{label:<22}: {value}\n"
                            column_text += "\n"
                    table_ax.text(x_positions[i], y_start, column_text, ha='left', va='top', fontsize=9, fontfamily='monospace')

                table_fig.canvas.draw_idle()

                param_text.set_text(f"Displaying: {actual_run_name}. V={V_val:.1f} m/s, Alt={alt_val:.0f} m")

            except Exception as e:
                print(f"Error drawing aircraft components: {str(e)}"); traceback.print_exc()
                param_text.set_text("Error drawing components")
            
            del z_fuselage, z_wing1, z_wing2, lift1_requirements, lift2_requirements, x_interface1, x_interface2, z_internals, internalsbase_xyz_tensor
            del fuselage_x, airfoil_points1_tensor, aoas1_tensor, airfoil_points2_tensor, aoas2_tensor, xyz_I_tensor, lwh_I_tensor
            del aircraft, wing1_obj, wing2_obj, fuselage_obj, nose_obj, primary_segment1, primary_segment2, internals_obj, mission
            fig.canvas.draw_idle()
        except Exception as e:
            print(f"Error in update function: {str(e)}"); traceback.print_exc()
            try: param_text.set_text(f"Error in update: {str(e)}\nSee console for details."); fig.canvas.draw_idle()
            except Exception: pass
            return

    # Create initial sliders now that update() exists
    rebuild_sliders(current_zj_dim)
    for slider_widget in sliders.values():
        slider_widget.on_changed(update)

    # Initial message for the main plot
    if not model_loaded_flag[0]:
        param_text.set_text("Select a W&B run from the 'Select W&B Run' window to load a model.")
        ax.clear(); ax.grid(False); ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
        limit = 1.8; ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
        ax.set_box_aspect([1,1,1]); fig.canvas.draw_idle()
        # Initial message for the table
        table_ax.clear(); table_ax.axis('off')
        table_ax.text(0.5, 0.5, "Select a W&B run to begin.", ha='center', va='center', fontsize=12)
        table_fig.canvas.draw_idle()

    plt.show() # This will show the main figure and block until it's closed.

if __name__ == "__main__":
    create_coordination_model_inference()


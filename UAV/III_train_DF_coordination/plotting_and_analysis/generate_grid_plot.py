import os
import sys
import argparse
import traceback
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import wandb
from tqdm import tqdm
import glob
import imageio

# path setup
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(script_dir))
root_dir = os.path.dirname(parent_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

experiments_dir = os.path.join(parent_dir, "experiments_postprocess")
sys.path.append(experiments_dir)
from latex_params import text_width, rc_params

from UAV.opti_params import get_opti_case, cargo_mass_lim, internals_n_boxes
from UAV.geometry.fuselage import Fuselage
from UAV.geometry.aircraft import Aircraft
from UAV.geometry.mission import Mission
from UAV.geometry.bezwing import BezWing
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.internals import Internals

# subsystem and coordination model imports
from UAV.subsystems.forward.subsystem_inference import fuselage_inference, wing_inference, internals_inference_batched, load_subsystem_models
from UAV.III_train_DF_coordination.coordination_model import CoordinationModel, internals_box_volume_limits
from UAV.subsystems.wing_model.wing_generator import Generator as WingGenerator, V_lims, alt_lims
from UAV.subsystems.fuselage_model.fuselage_ae import VAE as FuselageVAE, fuselage_constants, train_columns
from UAV.subsystems.internals_model.autoregressive_generator import AutoRegressiveBoxGenerator as InternalsGenerator
from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator
import json

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# w&b configuration
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "taebersold-eth-zurich")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "III_Data_Free")
ARTIFACT_NAME_PREFIX = "coordination_model"
ARTIFACT_TYPE = "model"
MODEL_FILENAME = "coordination_model.pth"

# constants
GRAVITY = 9.81

def safe_convert_to_float(tensor_value):
    if isinstance(tensor_value, torch.Tensor):
        return tensor_value.detach().cpu().item()
    elif isinstance(tensor_value, np.ndarray):
        return tensor_value.item()
    else:
        return float(tensor_value)

def load_model_from_wandb(run_name):
    """Loads a model from a specific W&B run by its display name."""
    print(f"Attempting to load model from run with display name: '{run_name}'")
    api = wandb.Api(timeout=19)
    
    runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}")
    target_run = None
    for r in runs:
        if r.name == run_name:
            target_run = r
            print(f"Found matching run: ID={target_run.id}, State={target_run.state}")
            break
    
    if not target_run:
        raise ValueError(f"Run with display name '{run_name}' not found in project '{WANDB_ENTITY}/{WANDB_PROJECT}'.")

    run = target_run
    artifact_found = None
    for art in run.logged_artifacts():
        if art.type == ARTIFACT_TYPE and art.name.startswith(ARTIFACT_NAME_PREFIX + ":"):
            artifact_found = art
            break

    if not artifact_found:
        raise FileNotFoundError(f"No model artifact with prefix '{ARTIFACT_NAME_PREFIX}' found for run '{run_name}'")

    print(f"Found artifact: {artifact_found.name}. Downloading...")
    models_dir = os.path.dirname(os.path.abspath(__file__))
    download_dir = os.path.join(models_dir, "wandb_models", run.id)
    if not os.path.exists(download_dir):
        os.makedirs(download_dir)

    artifact_download_path = artifact_found.download(root=download_dir)
    model_file_path = os.path.join(artifact_download_path, MODEL_FILENAME)

    if not os.path.exists(model_file_path):
        # else take the only .pth in the artifact
        pth_files = [f for f in os.listdir(artifact_download_path) if f.endswith(".pth")]
        if len(pth_files) == 1:
            model_file_path = os.path.join(artifact_download_path, pth_files[0])
            print(f"Found model file: {pth_files[0]}")
        else:
            raise FileNotFoundError(f"Could not locate '{MODEL_FILENAME}' or a unique .pth file in '{artifact_download_path}'")

    # Retrieve zj_dim from run config if available
    try:
        cfg = run.config
        zj_dim = cfg.get('zj_dim', 2)
        no_sn_fuselage = cfg.get('no_fuselage_spectral_normalization', False)
        use_dedicated_optimizer = cfg.get('dedicated_equality_constraint_optimizer', False)
    except Exception:
        zj_dim = 2
        no_sn_fuselage = False
        use_dedicated_optimizer = False
    model = CoordinationModel(
        zj_dim=zj_dim, 
        device=device, 
    ).to(device)
    model.load_state_dict(torch.load(model_file_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")
    return model, zj_dim, no_sn_fuselage, use_dedicated_optimizer

def load_local_model(model_path, zj_dim, device, no_sn_fuselage=False, use_dedicated_optimizer=False):
    """Loads a model from a local file path."""
    print(f"Loading model from local path: {model_path}")
    model = CoordinationModel(zj_dim=zj_dim, device=device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")
    return model

def main(args):
    plt.rcParams.update(rc_params)

    # argument validation
    if args.mode == 'box-latent' and args.i2 is not None:
        raise ValueError("Cannot provide i2 when mode is 'box-latent'.")
    if args.mode == 'latent-latent' and args.i2 is None:
        raise ValueError("Must provide i2 when mode is 'latent-latent'.")

    if args.opti_case:
        print(f"Case '{args.opti_case}' specified --> Overriding V, alt, cargo mass and cargo volume inputs.")
        _, _, cargo_mass, internals_vols, V, alt, _ = get_opti_case(args.opti_case)
        args.V = V
        args.alt = alt
        args.cargo_mass = cargo_mass
        args.internals_vols = internals_vols

    if args.output_file is None:
        plot_dir = os.path.join(parent_dir, "figures", "SN_Ablation")
        os.makedirs(plot_dir, exist_ok=True)
        args.output_file = os.path.join(plot_dir, f"aircraft_grid_{args.run_name}_z{args.i1}_z{args.i2}.{args.format}")

    # load model
    try:
        if hasattr(args, 'local_model_path') and args.local_model_path and os.path.exists(args.local_model_path):
            # Load local model
            if args.zj_dim is None:
                raise ValueError("zj_dim must be provided when loading a local model.")
            
            no_sn_fuselage = getattr(args, 'no_sn_fuselage', False)
            use_dedicated_optimizer = getattr(args, 'use_dedicated_optimizer', False)
            
            coordination_model = load_local_model(args.local_model_path, args.zj_dim, device, no_sn_fuselage, use_dedicated_optimizer)
            zj_dim_loaded = args.zj_dim
        else:
            coordination_model, zj_dim_loaded, no_sn_fuselage, use_dedicated_optimizer = load_model_from_wandb(args.run_name)
            # Prefer W&B-configured zj_dim if not explicitly overridden
            if args.zj_dim is None:
                args.zj_dim = zj_dim_loaded
    except (ValueError, FileNotFoundError, wandb.errors.CommError) as e:
        print(f"Error loading model: {e}")
        return None

    if args.mode == 'latent-latent' and args.opti_case in ('case_1_a', 'case_1_c'):
        print(f"Warning: Using latent-latent plot with non-fixed case '{args.opti_case}'. Plot will be generated with {args.opti_case} default values for V, alt, etc., not the full range.")
    if args.mode == 'latent-latent' and args.zj_dim > 2:
        print(f"Warning: Latent dimension is {args.zj_dim} > 2. All latent dimensions other than i1 and i2 will be set to zero.")


    # load subsystem models
    subsystem_models = load_subsystem_models(device, parent_dir, use_no_sn_fuselage=no_sn_fuselage)
    
    # latent dim check
    if args.i1 >= args.zj_dim or (args.i2 is not None and args.i2 >= args.zj_dim):
        print(f"Warning: i1 ({args.i1}) or i2 ({args.i2}) is out of bounds for latent dimension {args.zj_dim}.")
    if args.mode == 'latent-latent' and args.zj_dim < 2:
        print(f"Warning: Latent dimension is {args.zj_dim}, which is less than 2. Cannot create a 2D latent-latent grid plot.")

    # prepare inputs
    V_tensor = torch.tensor([args.V], dtype=torch.float32).to(device)
    alt_tensor = torch.tensor([args.alt], dtype=torch.float32).to(device)
    cargo_mass_tensor = torch.tensor([args.cargo_mass], dtype=torch.float32).to(device)
    
    if args.internals_vols is not None:
        if isinstance(args.internals_vols, torch.Tensor):
            internals_vol_req_vals = args.internals_vols.cpu().tolist()
        else:
            internals_vol_req_vals = args.internals_vols

        if len(internals_vol_req_vals) != internals_n_boxes:
            print(f"Error: Provided {len(internals_vol_req_vals)} values for --internals_vols, but model requires {internals_n_boxes}.")
            sys.exit(1)
    else:
        internals_vol_req_vals = [0.05] * internals_n_boxes
    internals_vol_req_tensor = torch.tensor([internals_vol_req_vals], dtype=torch.float32).to(device)

    # grid generation
    x_grid_vals = np.linspace(-3.5, 3.5, args.n_grid) # This is always latent i1
    
    if args.mode == 'latent-latent':
        y_grid_vals = np.linspace(3.5, -3.5, args.n_grid) # Flipped for standard image coords (top-left)
    elif args.mode == 'box-latent':
        min_vol, max_vol = internals_box_volume_limits
        min_mass, max_mass = cargo_mass_lim

        vol_vals = np.linspace(max_vol, min_vol, args.n_grid) # Flipped
        mass_vals = np.linspace(max_mass, min_mass, args.n_grid) # Flipped

        y_grid_vals = [
            (torch.full((internals_n_boxes,), v, dtype=torch.float32), m)
            for v, m in zip(vol_vals, mass_vals)
        ]
    else:
        raise ValueError(f"Invalid mode: {args.mode}")

    # plotting setup
    fig, axes = plt.subplots(args.n_grid, args.n_grid, figsize=(text_width/2.54, text_width/2.54), subplot_kw={'projection': '3d'})
    fig.patch.set_facecolor('none')
    fig.patch.set_alpha(0.0)
    
    fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}

    # main loop
    for r in tqdm(range(args.n_grid), desc="Rows", ncols=80):
        for c in tqdm(range(args.n_grid), desc="Cols", leave=False, ncols=40):
            ax = axes[r, c]
            
            z_coordination = torch.zeros(1, args.zj_dim, device=device)
            z_coordination[0, args.i1] = x_grid_vals[c]

            current_y_val = y_grid_vals[r]
            
            if args.mode == 'latent-latent':
                z_coordination[0, args.i2] = current_y_val
                current_internals_vol_req = internals_vol_req_tensor
    
            elif args.mode == 'box-latent':
                vol_tensor, mass_val = current_y_val
                current_internals_vol_req = vol_tensor.unsqueeze(0).to(device)
                cargo_mass_tensor = torch.tensor([mass_val], dtype=torch.float32).to(device)
            
            try:
                # inference
                with torch.no_grad():
                    outputs = coordination_model.forward(z_coordination, cargo_mass_tensor, current_internals_vol_req, V_tensor, alt_tensor)
                    z_fuselage, z_wing1, z_wing2, lift1_requirements, lift2_requirements, x_interface1, x_interface2, z_internals, internalsbase_xyz_tensor = outputs[:9]
                    
                    xyz_I_tensor, lwh_I_tensor = internals_inference_batched(subsystem_models['internals_generator'], z_internals, current_internals_vol_req)
                    fuselage_x = fuselage_inference(
                        subsystem_models['fuselage_VAE'], subsystem_models['fuselage_norm_std'], 
                        subsystem_models['fuselage_norm_mean'], z_fuselage, enable_gradients=False
                    )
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

                # data conversion for geometry classes
                fuselage_params_np = fuselage_x[0].cpu().detach().numpy()
                x_interface1_np = x_interface1[0].cpu().detach().numpy()
                x_interface2_np = x_interface2[0].cpu().detach().numpy()
                internals_xyz_np = xyz_I_tensor[0].cpu().detach().numpy()
                internals_lwh_np = lwh_I_tensor[0].cpu().detach().numpy()
                internalsbase_xyz_np = internalsbase_xyz_tensor[0].cpu().detach().numpy()
                
                airfoil_points1_np = airfoil_points1_tensor[0]
                aoa1, span1, chord1, Cl1 = map(safe_convert_to_float, [aoas1_tensor[0], span1_tensor[0], chord1_tensor[0], Cl1_tensor[0]])
                airfoil_points2_np = airfoil_points2_tensor[0]
                aoa2, span2, chord2, Cl2 = map(safe_convert_to_float, [aoas2_tensor[0], span2_tensor[0], chord2_tensor[0], Cl2_tensor[0]])

                # create geometry objects
                wing1_obj = BezWing(airfoil_points1_np, aoa1, chord1, span1, Cl1)
                wing2_obj = BezWing(airfoil_points2_np, aoa2, chord2, span2, Cl2)
                
                bb_b_front = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_front']])
                fus_seg1_boundingbox_dimensions = [bb_b_front / fuselage_constants['aspect_ratio_front'], bb_b_front]
                primary_segment1 = PrimarySegment(fus_seg1_boundingbox_dimensions, safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_front']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_front']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_front']]), [fuselage_constants['wingbase_x_front'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_front']]), fuselage_constants['wingbase_z_front']], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']]))
                bb_b_rear = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_rear']])
                fus_seg2_boundingbox_dimensions = [bb_b_rear / fuselage_constants['aspect_ratio_rear'], bb_b_rear]
                primary_segment2 = PrimarySegment(fus_seg2_boundingbox_dimensions, safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_rear']]), [safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_x_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_z_rear']])], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']]))
                nose_obj = NoseTailSegment(primary_segment1.upper_bezier_curve, primary_segment1.lower_bezier_curve, primary_segment1.boundingbox_curve, primary_segment1.boundingbox_dimensions[1], primary_segment1.wingbase_xyz[0], fuselage_constants['grad_multiplier_x_1_nose'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_x_tip_nose']]), fuselage_constants['delta_z_tip_nose'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_z_top_bulge_nose']]), fuselage_constants['delta_z_bottom_bulge_nose'], fuselage_constants['delta_y_bulge_nose'], dir=1, bulge_factor=fuselage_constants['bulge_factor_nose'])
                fuselage_obj = Fuselage(primary_segment1, primary_segment2, nose_obj, fuselage_constants['grad_multiplier_x1_bridge'], fuselage_constants['grad_multiplier_x2_bridge'])
                internals_obj = Internals(internals_xyz_np, internals_lwh_np)
                mission = Mission(args.V, args.alt)
                aircraft = Aircraft(wing1_obj, wing2_obj, fuselage_obj, internals_obj, safe_convert_to_float(x_interface1_np[1]), safe_convert_to_float(x_interface2_np[3]), [0.0, safe_convert_to_float(x_interface1_np[0]), 0.0], [safe_convert_to_float(x_interface2_np[0]), safe_convert_to_float(x_interface2_np[1]), safe_convert_to_float(x_interface2_np[2])], internalsbase_xyz_np, mission)

                # plotting
                ax.clear()
                # Transparent axes background
                ax.patch.set_facecolor('none')
                ax.axis('off')
                # Ensure 3D panes don't fill
                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                
                # Calculate figure width for linewidth scaling
                figure_width = fig.get_figwidth() / args.n_grid

                aircraft.fuselage.getFuselageSurface(ax, res=args.mesh_res, figure_width=figure_width)
                aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'L', res=args.mesh_res)
                aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'R', res=args.mesh_res)
                aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'L', res=args.mesh_res)
                aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'R', res=args.mesh_res)
                aircraft.internals.getBoxSurfaces(ax, aircraft.internalsbase_xyz, figure_width)
                
                # Enforce consistent plot limits and aspect across all subplots
                ax.set_xlabel('X [m]')
                ax.set_ylabel('Y [m]')
                ax.set_zlabel('Z [m]')
                
                limit = 1.5
                ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
                ax.set_box_aspect([1,1,1])
                ax.set_proj_type('ortho')
                
                # cleanup
                del aircraft, wing1_obj, wing2_obj, fuselage_obj, nose_obj, primary_segment1, primary_segment2, internals_obj, mission
            
            except Exception as e:
                print(f"Error during plot generation at grid ({r},{c}): {e}")
                traceback.print_exc()
                continue # Skip to next plot

    # finalize and save plot
    plt.subplots_adjust(wspace=0, hspace=0)
    fig.supxlabel(rf"$\longleftarrow \zeta_{{J, {args.i1}}} \longrightarrow$", fontsize=11, y=0.08)
    
    if args.mode == 'latent-latent':
        fig.supylabel(rf"$\longleftarrow \zeta_{{J, {args.i2}}} \longrightarrow$", fontsize=11, x=0.08)
    elif args.mode == 'box-latent':
        fig.supylabel(rf"$\mathrm{{V, m}}_{{min}} \longrightarrow \mathrm{{V, m}}_{{max}}$", fontsize=11, x=0.08)
    
    plt.savefig(args.output_file, dpi=args.dpi, bbox_inches='tight', pad_inches=0.02, transparent=True)
    
    print(f"Grid plot saved to {args.output_file}")
    plt.close(fig)
    return args.output_file


def generate_evolution_grid_plot(coordination_model, fixed_grid_latents, epoch, output_path, 
                                  V, alt, cargo_mass, internals_vol_req, n_rows, n_cols,
                                  wing_generator, fuselage_VAE, internals_generator,
                                  fuselage_norm_std, fuselage_norm_mean,
                                  airfoil_batch_generator, airfoil_data_mean_batch, 
                                  airfoil_data_std_batch, cz_batch, device):
    """Generate evolution grid plot for a fixed set of latent vectors."""
    
    # Convert inputs to tensors
    V_tensor = torch.tensor([V], dtype=torch.float32).to(device)
    alt_tensor = torch.tensor([alt], dtype=torch.float32).to(device)
    cargo_mass_tensor = torch.tensor([cargo_mass], dtype=torch.float32).to(device)
    internals_vol_req_tensor = internals_vol_req.unsqueeze(0).to(device) if isinstance(internals_vol_req, torch.Tensor) else torch.tensor([internals_vol_req], dtype=torch.float32).to(device)
    
    # Setup figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 12), subplot_kw={'projection': '3d'})
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    fig.patch.set_facecolor('white')
    fig.patch.set_alpha(1.0)
    
    fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}
    
    # Main loop over grid
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            z_coordination = fixed_grid_latents[r * n_cols + c].unsqueeze(0).to(device)
            
            try:
                # Inference
                with torch.no_grad():
                    outputs = coordination_model.forward(z_coordination, cargo_mass_tensor, internals_vol_req_tensor, V_tensor, alt_tensor)
                    z_fuselage, z_wing1, z_wing2, lift1_requirements, lift2_requirements, x_interface1, x_interface2, z_internals, internalsbase_xyz_tensor = outputs[:9]
                    
                    xyz_I_tensor, lwh_I_tensor = internals_inference_batched(internals_generator, z_internals, internals_vol_req_tensor)
                    fuselage_x = fuselage_inference(
                        fuselage_VAE, fuselage_norm_std, 
                        fuselage_norm_mean, z_fuselage, enable_gradients=False
                    )
                    chord1_tensor, span1_tensor, Cl1_tensor, airfoil_points1_tensor, aoas1_tensor = wing_inference(
                        wing_generator, airfoil_batch_generator, 
                        airfoil_data_mean_batch, airfoil_data_std_batch, 
                        cz_batch, z_wing1, V_tensor, alt_tensor, lift1_requirements
                    )
                    chord2_tensor, span2_tensor, Cl2_tensor, airfoil_points2_tensor, aoas2_tensor = wing_inference(
                        wing_generator, airfoil_batch_generator, 
                        airfoil_data_mean_batch, airfoil_data_std_batch, 
                        cz_batch, z_wing2, V_tensor, alt_tensor, lift2_requirements
                    )
                
                # Data conversion
                fuselage_params_np = fuselage_x[0].cpu().detach().numpy()
                x_interface1_np = x_interface1[0].cpu().detach().numpy()
                x_interface2_np = x_interface2[0].cpu().detach().numpy()
                internals_xyz_np = xyz_I_tensor[0].cpu().detach().numpy()
                internals_lwh_np = lwh_I_tensor[0].cpu().detach().numpy()
                internalsbase_xyz_np = internalsbase_xyz_tensor[0].cpu().detach().numpy()
                
                airfoil_points1_np = airfoil_points1_tensor[0]
                aoa1, span1, chord1, Cl1 = map(safe_convert_to_float, [aoas1_tensor[0], span1_tensor[0], chord1_tensor[0], Cl1_tensor[0]])
                airfoil_points2_np = airfoil_points2_tensor[0]
                aoa2, span2, chord2, Cl2 = map(safe_convert_to_float, [aoas2_tensor[0], span2_tensor[0], chord2_tensor[0], Cl2_tensor[0]])
                
                # Create geometry objects
                wing1_obj = BezWing(airfoil_points1_np, aoa1, chord1, span1, Cl1)
                wing2_obj = BezWing(airfoil_points2_np, aoa2, chord2, span2, Cl2)
                
                bb_b_front = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_front']])
                fus_seg1_boundingbox_dimensions = [bb_b_front / fuselage_constants['aspect_ratio_front'], bb_b_front]
                primary_segment1 = PrimarySegment(fus_seg1_boundingbox_dimensions, safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_front']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_front']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_front']]), [fuselage_constants['wingbase_x_front'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_front']]), fuselage_constants['wingbase_z_front']], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']]))
                bb_b_rear = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_rear']])
                fus_seg2_boundingbox_dimensions = [bb_b_rear / fuselage_constants['aspect_ratio_rear'], bb_b_rear]
                primary_segment2 = PrimarySegment(fus_seg2_boundingbox_dimensions, safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_rear']]), [safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_x_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_z_rear']])], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']]))
                nose_obj = NoseTailSegment(primary_segment1.upper_bezier_curve, primary_segment1.lower_bezier_curve, primary_segment1.boundingbox_curve, primary_segment1.boundingbox_dimensions[1], primary_segment1.wingbase_xyz[0], fuselage_constants['grad_multiplier_x_1_nose'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_x_tip_nose']]), fuselage_constants['delta_z_tip_nose'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_z_top_bulge_nose']]), fuselage_constants['delta_z_bottom_bulge_nose'], fuselage_constants['delta_y_bulge_nose'], dir=1, bulge_factor=fuselage_constants['bulge_factor_nose'])
                fuselage_obj = Fuselage(primary_segment1, primary_segment2, nose_obj, fuselage_constants['grad_multiplier_x1_bridge'], fuselage_constants['grad_multiplier_x2_bridge'])
                internals_obj = Internals(internals_xyz_np, internals_lwh_np)
                mission = Mission(V, alt)
                aircraft = Aircraft(wing1_obj, wing2_obj, fuselage_obj, internals_obj, safe_convert_to_float(x_interface1_np[1]), safe_convert_to_float(x_interface2_np[3]), [0.0, safe_convert_to_float(x_interface1_np[0]), 0.0], [safe_convert_to_float(x_interface2_np[0]), safe_convert_to_float(x_interface2_np[1]), safe_convert_to_float(x_interface2_np[2])], internalsbase_xyz_np, mission)
                
                # Plotting
                ax.clear()
                ax.patch.set_facecolor('white')
                ax.axis('off')
                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                
                figure_width = fig.get_figwidth() / n_cols
                mesh_res = 30
                
                aircraft.fuselage.getFuselageSurface(ax, res=mesh_res, figure_width=figure_width)
                aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'L', res=mesh_res)
                aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'R', res=mesh_res)
                aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'L', res=mesh_res)
                aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'R', res=mesh_res)
                aircraft.internals.getBoxSurfaces(ax, aircraft.internalsbase_xyz, figure_width)
                
                limit = 1.5
                ax.set_xlim(-limit, limit)
                ax.set_ylim(-limit, limit)
                ax.set_zlim(-limit, limit)
                ax.set_box_aspect([1,1,1])
                ax.set_proj_type('ortho')
                
                del aircraft, wing1_obj, wing2_obj, fuselage_obj, nose_obj, primary_segment1, primary_segment2, internals_obj, mission
                
            except Exception as e:
                print(f"Error during evolution grid plot generation at grid ({r},{c}): {e}")
                traceback.print_exc()
                continue
    
    # Set title (epoch number) and remove axis labels
    fig.suptitle(f"Epoch {epoch}", fontsize=16)
    plt.subplots_adjust(wspace=0, hspace=0)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.02, transparent=False, facecolor='white')
    plt.close(fig)
    return output_path


def compile_evogrid_video(evogrid_dir, use_wandb=False):
    """Compile evolution grid plots into a video and upload to wandb."""
    if not evogrid_dir or not os.path.exists(evogrid_dir):
        print("Evolution grid directory not found, skipping video compilation.")
        return None
    
    print("\nCompiling evolution grid video...")
    try:
        # Collect all grid plot images sorted by epoch
        frame_files = sorted(glob.glob(os.path.join(evogrid_dir, "epoch_*.png")))
        if not frame_files:
            print("No evolution grid plots found, skipping video compilation.")
            return None
        
        print(f"Found {len(frame_files)} evolution grid plots.")
        
        # Read images and determine target size (use first image as reference)
        images = []
        first_image = imageio.imread(frame_files[0])
        target_height, target_width = first_image.shape[:2]
        
        # Make dimensions divisible by 16 for video codec compatibility
        target_height = ((target_height + 15) // 16) * 16
        target_width = ((target_width + 15) // 16) * 16
        
        print(f"Resizing all frames to {target_width}x{target_height} for video compatibility.")
        
        from PIL import Image
        for filename in frame_files:
            img = Image.open(filename)
            img_resized = img.resize((target_width, target_height), Image.LANCZOS)
            images.append(np.array(img_resized))
        
        # Save video
        video_path = os.path.join(evogrid_dir, "evolution_grid.mp4")
        imageio.mimsave(video_path, images, fps=15)
        print(f"Evolution grid video saved to {video_path}")
        
        # Upload to wandb
        if use_wandb:
            import wandb
            print(f"Uploading evolution grid video to W&B run '{wandb.run.name}'...")
            try:
                wandb.log({"plots/evolution_grid_video": wandb.Video(video_path, fps=15, format="mp4")})
                print("Evolution grid video uploaded successfully.")
            except Exception as e:
                print(f"Failed to upload evolution grid video to W&B: {e}")
        
        return video_path
        
    except Exception as e:
        print(f"Could not compile evolution grid video: {e}")
        traceback.print_exc()
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a grid of aircraft geometries from a trained model.")
    parser.add_argument("--run_name", type=str, required=True, help="Display name of the W&B run to use (e.g., 'vivid-leaf-123').")
    parser.add_argument("--mode", type=str, default='latent-latent', choices=['latent-latent', 'box-latent'], help="What to vary on the grid axes.")
    parser.add_argument("--i1", type=int, required=True, help="Index of the latent dimension for the x-axis.")
    parser.add_argument("--i2", type=int, default=None, help="Index of the latent dimension for the y-axis (required for 'latent-latent' mode).")
    parser.add_argument("--n_grid", type=int, default=5, help="Number of points for the grid (n_grid x n_grid).")
    parser.add_argument("--V", type=float, default=140.0, help="Velocity (m/s).")
    parser.add_argument("--alt", type=float, default=5000.0, help="Altitude (m).")
    parser.add_argument("--cargo_mass", type=float, default=105.0, help="Cargo mass (kg).")
    parser.add_argument("--internals_vols", nargs='*', type=float, help=f"List of volumes for each of the {internals_n_boxes} internal boxes. Defaults to 0.05 for each if not provided.")
    parser.add_argument("--output_file", type=str, default=None, help="Output plot file name.")
    parser.add_argument("--opti_case", type=str, default=None, help="Optimization case from opti_params.py to use for V, alt, cargo_mass, and internals_vols.")
    parser.add_argument("--format", type=str, default='png', choices=['png', 'pdf', 'svg'], help="Output plot format.")
    parser.add_argument("--zj-dim", type=int, default=2, help="Dimensionality of coordination latent z_J. Defaults to W&B run config if available.")
    parser.add_argument("--dpi", type=int, default=400, help="DPI for the output image.")
    parser.add_argument("--mesh_res", type=int, default=30, help="Resolution for the 3D mesh surfaces.")
    parser.add_argument("--use-dedicated-optimizer", action='store_true', help="Use dedicated optimizer model architecture (dual-block).")
    
    args = parser.parse_args()
    main(args)

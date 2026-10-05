import os
import sys
import argparse
import traceback
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import wandb
import imageio
import glob
import shutil
from tqdm import tqdm
from scipy.stats import qmc

# path setup
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(script_dir))
root_dir = os.path.dirname(parent_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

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
from UAV.opti_params import cargo_mass_lim, internals_n_boxes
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
    model = CoordinationModel(zj_dim=zj_dim, device=device).to(device)
    model.load_state_dict(torch.load(model_file_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")
    return model, zj_dim, no_sn_fuselage, run

def load_local_model(model_path, zj_dim, device, no_sn_fuselage=False, use_dedicated_optimizer=False):
    """Loads a model from a local file path."""
    print(f"Loading model from local path: {model_path}")
    model = CoordinationModel(zj_dim=zj_dim, device=device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")
    return model

def sample_extreme_values_sobol(num_keyframes, z_dim, border=3.5, edge_width=1.0, seed=None):
    """Sample keyframes near the borders of the latent space using Sobol sequences for better distribution."""
    # Initialize Sobol sequence generator
    sampler = qmc.Sobol(d=z_dim, scramble=True, seed=seed)
    
    # Generate Sobol sequence samples in [0, 1] range
    sobol_samples = sampler.random(n=num_keyframes)
    
    # Transform to our desired range and structure
    keyframes = np.empty((num_keyframes, z_dim), dtype=np.float32)
    for i in range(num_keyframes):
        for j in range(z_dim):
            # Use Sobol value to determine position
            # If Sobol value > 0.5, use positive border, else negative border
            if sobol_samples[i, j] > 0.5:
                # Map from [0.5, 1.0] to [border-edge_width, border]
                normalized = (sobol_samples[i, j] - 0.5) * 2  # Map to [0, 1]
                keyframes[i, j] = (border - edge_width) + normalized * edge_width
            else:
                # Map from [0.0, 0.5] to [-border, -border+edge_width]
                normalized = sobol_samples[i, j] * 2  # Map to [0, 1]
                keyframes[i, j] = -border + normalized * edge_width
    
    # Compute pairwise distances to verify distribution
    min_distance = float('inf')
    for i in range(num_keyframes):
        for j in range(i+1, num_keyframes):
            dist = np.linalg.norm(keyframes[i] - keyframes[j])
            min_distance = min(min_distance, dist)
    
    print(f"Minimum distance between any two keyframes: {min_distance:.4f}")
    return keyframes

def sample_extreme_values(num_keyframes, z_dim, border=3.5, edge_width=1.0):
    """old name, unused"""
    return sample_extreme_values_sobol(num_keyframes, z_dim, border, edge_width)

def generate_z_path(num_keyframes, num_steps_between, z_dim, loop=True, border=3.5, edge_width=1.0, seed=None):
    """Generates a smooth path through the latent space `z` using linear interpolation between extreme keyframes."""
    keyframes = sample_extreme_values_sobol(num_keyframes, z_dim, border=border, edge_width=edge_width, seed=seed)

    path = []
    
    num_segments = num_keyframes if loop else num_keyframes - 1

    for i in range(num_segments):
        start_z = keyframes[i]
        end_z = keyframes[(i + 1) % num_keyframes]
        
        for step in range(num_steps_between):
            alpha = step / num_steps_between
            interp_z = (1 - alpha) * start_z + alpha * end_z
            path.append(interp_z)
            
    # Return as float32 to avoid creating float64 tensors on MPS
    return np.array(path, dtype=np.float32)


def generate_combined_path(num_keyframes, num_steps_between, z_dim, loop=True, border=3.5, seed=None):
    """Generates a path through a combined latent and volume requirement space."""
    
    combined_dim = z_dim + internals_n_boxes + 1
    
    # Define bounds for each dimension
    l_bounds = [-border] * z_dim + [internals_box_volume_limits[0]] * internals_n_boxes + [cargo_mass_lim[0]]
    u_bounds = [border] * z_dim + [internals_box_volume_limits[1]] * internals_n_boxes + [cargo_mass_lim[1]]
    
    # Use Sobol sampler for the combined space
    sampler = qmc.Sobol(d=combined_dim, scramble=True, seed=seed)
    keyframes_01 = sampler.random(n=num_keyframes)
    keyframes = qmc.scale(keyframes_01, l_bounds, u_bounds)

    path = []
    num_segments = num_keyframes if loop else num_keyframes - 1

    for i in range(num_segments):
        start_vec = keyframes[i]
        end_vec = keyframes[(i + 1) % num_keyframes]
        
        for step in range(num_steps_between):
            alpha = step / num_steps_between
            interp_vec = (1 - alpha) * start_vec + alpha * end_vec
            
            # Separate into latent and volume parts
            z_part = interp_vec[:z_dim]
            vol_part = interp_vec[z_dim:z_dim+internals_n_boxes]
            mass_part = interp_vec[z_dim+internals_n_boxes:]
            path.append((z_part, vol_part, mass_part))
            
    return path


def main(args):
    # Set random seeds for reproducibility
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
            
    if args.output_file is None:
        video_dir = os.path.join(script_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        args.output_file = os.path.join(video_dir, f"aircraft_morph_{args.run_name}.mp4")

    frame_dir = os.path.join(script_dir, f"temp_frames_video_{args.run_name}")
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir)
    os.makedirs(frame_dir)

    # load model
    run = None
    try:
        if hasattr(args, 'local_model_path') and args.local_model_path and os.path.exists(args.local_model_path):
            # Load local model
            if args.zj_dim is None:
                raise ValueError("zj_dim must be provided when loading a local model.")
            
            # Determine no_sn_fuselage (default to False if not provided, or pass explicitly)
            no_sn_fuselage = getattr(args, 'no_sn_fuselage', False)
            use_dedicated_optimizer = getattr(args, 'use_dedicated_optimizer', False)
            
            coordination_model = load_local_model(args.local_model_path, args.zj_dim, device, no_sn_fuselage, use_dedicated_optimizer)
            zj_dim_loaded = args.zj_dim
            # run remains None
        else:
            # Load from W&B
            coordination_model, zj_dim_loaded, no_sn_fuselage, run = load_model_from_wandb(args.run_name)
            if args.zj_dim is None:
                args.zj_dim = zj_dim_loaded
    except (ValueError, FileNotFoundError, wandb.errors.CommError) as e:
        print(f"Error loading model: {e}")
        return None

    # unset args: take from run config, else defaults
    cfg = run.config if run else {}
    
    if args.V is None:
        args.V = cfg.get('V_const')
        if args.V is None: args.V = 140.0
        print(f"Using V={args.V} (from config/default)")
    
    if args.alt is None:
        args.alt = cfg.get('alt_const')
        if args.alt is None: args.alt = 5000.0
        print(f"Using alt={args.alt} (from config/default)")

    if args.cargo_mass is None:
        args.cargo_mass = cfg.get('cargo_mass_const')
        if args.cargo_mass is None: args.cargo_mass = 105.0
        print(f"Using cargo_mass={args.cargo_mass} (from config/default)")

    if args.internals_vols is None:
        vols = cfg.get('volume_requirements_const')
        if vols is not None:
            args.internals_vols = vols
            print(f"Using internals_vols from config: {args.internals_vols}")
        else:
            args.internals_vols = [0.05] * internals_n_boxes
            print(f"Using default internals_vols: {args.internals_vols}")

    # load subsystem models
    subsystem_models = load_subsystem_models(device, parent_dir, use_no_sn_fuselage=no_sn_fuselage)

    # prepare inputs
    V_tensor = torch.tensor([args.V], dtype=torch.float32).to(device)
    alt_tensor = torch.tensor([args.alt], dtype=torch.float32).to(device)
    cargo_mass_tensor = torch.tensor([args.cargo_mass], dtype=torch.float32).to(device)
    
    if args.internals_vols is not None:
        # If it's a tensor, convert it to a list of floats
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

    # generate path
    num_steps = int(4.0 / args.delta_z)
    if args.interpolate_mode == 'latent':
        path = generate_z_path(args.num_keyframes, num_steps, args.zj_dim, border=args.border, edge_width=args.edge_width, seed=args.seed)
    elif args.interpolate_mode == 'latent_volume': # 'latent_volume'
        path = generate_combined_path(args.num_keyframes, num_steps, args.zj_dim, border=args.border, seed=args.seed)
    elif args.interpolate_mode == 'latent_box':
        path = generate_combined_path(args.num_keyframes, num_steps, args.zj_dim, border=args.border, seed=args.seed)
    else:
        raise ValueError(f"Invalid interpolate mode: {args.interpolate_mode}")
    print(f"Generated a path of {len(path)} points to create the video.")

    # plotting setup
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}

    # main loop
    for i in tqdm(range(len(path)), ncols=100):
        if args.interpolate_mode == 'latent':
            z_vals = path[i]
            current_vols = internals_vol_req_tensor
            current_mass = cargo_mass_tensor
        elif args.interpolate_mode == 'latent_volume': 
            z_vals, vol_vals = path[i]
            current_vols = torch.from_numpy(vol_vals).unsqueeze(0).to(device, dtype=torch.float32)
            current_mass = cargo_mass_tensor
        else: # 'latent_box'
            z_vals, vol_vals, mass_vals = path[i]
            current_vols = torch.from_numpy(vol_vals).unsqueeze(0).to(device, dtype=torch.float32)
            current_mass = torch.from_numpy(mass_vals).to(device, dtype=torch.float32)

        # Ensure float32 on device (MPS does not support float64)
        z_coordination = torch.from_numpy(z_vals.astype(np.float32)).unsqueeze(0).to(device, dtype=torch.float32)
        
        try:
            # inference
            with torch.no_grad():
                outputs = coordination_model.forward(z_coordination, current_mass, current_vols, V_tensor, alt_tensor)
                z_fuselage, z_wing1, z_wing2, lift1_requirements, lift2_requirements, x_interface1, x_interface2, z_internals, internalsbase_xyz_tensor = outputs[:9]
                
                xyz_I_tensor, lwh_I_tensor = internals_inference_batched(subsystem_models['internals_generator'], z_internals, current_vols)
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
            ax.grid(False)
            ax.patch.set_facecolor('white')
            ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')
            ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')

            limit = 2.0
            ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
            ax.set_box_aspect([1,1,1])
            ax.set_proj_type('ortho')
            
            res = 30 # Fixed resolution for video
            figure_width = fig.get_figwidth()

            aircraft.fuselage.getFuselageSurface(ax, res=res, figure_width=figure_width)
            aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'L', res=res)
            aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'R', res=res)
            aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'L', res=res)
            aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'R', res=res)
            aircraft.internals.getBoxSurfaces(ax, aircraft.internalsbase_xyz, figure_width)
            
            if args.print_z:
                z_str = ", ".join([f"{z:.2f}" for z in z_vals])
                ax.set_title(f"$\\zeta_J$: [{z_str}]", fontsize=12)

            # save frame
            frame_path = os.path.join(frame_dir, f"frame_{i:04d}.png")
            plt.savefig(frame_path, dpi=args.dpi, bbox_inches='tight', pad_inches=0.1)
            plt.close(fig) # prevent displaying figure
            fig = plt.figure(figsize=(8, 8)) # re-create for next frame
            ax = fig.add_subplot(111, projection='3d')


            # cleanup
            del aircraft, wing1_obj, wing2_obj, fuselage_obj, nose_obj, primary_segment1, primary_segment2, internals_obj, mission
        
        except Exception as e:
            print(f"Error during frame {i} generation: {e}")
            traceback.print_exc()
            plt.close(fig) # ensure figure is closed on error
            fig = plt.figure(figsize=(8, 8)) # re-create for next frame
            ax = fig.add_subplot(111, projection='3d')
            continue # Skip to next frame

    # video compilation
    plt.close('all') # close final figure
    print("Compiling video...")
    images = []
    
    frame_files = sorted(glob.glob(os.path.join(frame_dir, "*.png")))
    if not frame_files:
        print("No frames were generated. Aborting video compilation.")
        if not args.keep_frames:
            shutil.rmtree(frame_dir)
        return None

    for filename in frame_files:
        images.append(imageio.imread(filename))
    
    imageio.mimsave(args.output_file, images, fps=args.fps)
    print(f"Video saved to {args.output_file}")

    # cleanup
    if not args.keep_frames:
        shutil.rmtree(frame_dir) 
        print("Cleaned up temporary frame directory.")
    else:
        print(f"Kept temporary frames in: {frame_dir}")
    return args.output_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a video of aircraft geometries from a trained model.")
    parser.add_argument("--run_name", type=str, required=True, help="Display name of the W&B run to use (e.g., 'vivid-leaf-123').")
    parser.add_argument("--V", type=float, default=None, help="Velocity (m/s). Fetched from run config if not provided.")
    parser.add_argument("--alt", type=float, default=None, help="Altitude (m). Fetched from run config if not provided.")
    parser.add_argument("--cargo_mass", type=float, default=None, help="Cargo mass (kg). Fetched from run config if not provided.")
    parser.add_argument("--internals_vols", nargs='*', type=float, default=None, help=f"List of volumes for each of the {internals_n_boxes} internal boxes. Fetched from run config if not provided.")
    parser.add_argument("--delta_z", type=float, default=0.2, help="Average step size in latent space for smooth transitions. Smaller is smoother but more frames.")
    parser.add_argument("--num_keyframes", type=int, default=20, help="Number of random latent vectors to interpolate between.")
    parser.add_argument("--border", type=float, default=3.5, help="Border value for latent space sampling.")
    parser.add_argument("--edge_width", type=float, default=1.0, help="Edge width for latent space sampling.")
    parser.add_argument("--output_file", type=str, default=None, help="Output video file name.")
    parser.add_argument("--zj-dim", type=int, default=None, help="Dimensionality of coordination latent z_J. Defaults to W&B run config if available.")
    parser.add_argument("--interpolate-mode", type=str, default='latent', choices=['latent', 'latent_volume', 'latent_box'], help="What to interpolate over for the video.")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for output frames (default: 300).")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second for output video (default: 15).")
    parser.add_argument("--keep-frames", action='store_true', help="Keep temporary frame directory after video creation.")
    parser.add_argument("--print-z", action='store_true', help="Print the latent code vector (zeta_J) at the top of each frame.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--use-dedicated-optimizer", action='store_true', help="Use dedicated optimizer model architecture (dual-block).")
    
    args = parser.parse_args()
    main(args)   
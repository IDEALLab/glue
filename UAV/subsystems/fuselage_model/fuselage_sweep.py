import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
uav_dir = os.path.dirname(os.path.dirname(script_dir))
project_root = os.path.dirname(uav_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from UAV.subsystems.forward.subsystem_inference import load_subsystem_models, fuselage_inference
from UAV.subsystems.fuselage_model.fuselage_ae import train_columns, fuselage_constants, LATENT_DIM
from UAV.geometry.fuselage import Fuselage
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def safe_convert_to_float(val):
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().item()
    elif isinstance(val, np.ndarray):
        return val.item()
    else:
        return float(val)

def plot_fuselage_sweep(
    n_rows=4,
    n_cols=5,
    latent_scale=3.5,
    view_azim=-45,
    view_elev=20,
    view_roll=0,
    output_filename="fuselage_sweep.pdf",
    dpi=300,
    mesh_res=20,
    show=True,
    row_titles=None
):
    """Grid of fuselages, one latent dim swept per row over [-latent_scale, latent_scale]."""
    
    models = load_subsystem_models(device, uav_dir)
    fuselage_vae = models['fuselage_VAE']
    fuselage_norm_std = models['fuselage_norm_std']
    fuselage_norm_mean = models['fuselage_norm_mean']

    experiments_dir = os.path.join(uav_dir, "experiments_postprocess")
    if experiments_dir not in sys.path:
        sys.path.append(experiments_dir)
    from latex_params import text_width, rc_params
    
    plt.rcParams.update(rc_params)
    
    # text_width is in cm
    fig_width_inch = text_width / 2.54
    fig_height_inch = fig_width_inch * (n_rows / n_cols)
    
    fig = plt.figure(figsize=(fig_width_inch, fig_height_inch))
    
    fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}
    
    sweep_vals = np.linspace(-latent_scale, latent_scale, n_cols)
    
    if n_rows > LATENT_DIM:
        print(f"Warning: n_rows ({n_rows}) > LATENT_DIM ({LATENT_DIM}). Truncating to {LATENT_DIM}.")
        n_rows = LATENT_DIM

    if row_titles is None:
        row_titles = [
            "Latent 1: Tail Dihedral",
            "Latent 2: Tail Location",
            "Latent 3: Main Section Width",
            "Latent 4: Isotropic Scaling"
        ]
        
    for r in range(n_rows):
        for c in range(n_cols):
            ax = fig.add_subplot(n_rows, n_cols, r * n_cols + c + 1, projection='3d')
            
            z_val = sweep_vals[c]
            z_vec = torch.zeros(1, LATENT_DIM, device=device)
            z_vec[0, r] = z_val
            
            with torch.no_grad():
                fuselage_x = fuselage_inference(
                    fuselage_vae, fuselage_norm_std, fuselage_norm_mean, z_vec, enable_gradients=False
                )
            
            fuselage_params_np = fuselage_x[0].cpu().detach().numpy()
            
            bb_b_front = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_front']])
            fus_seg1_boundingbox_dimensions = [bb_b_front / fuselage_constants['aspect_ratio_front'], bb_b_front]
            primary_segment1 = PrimarySegment(
                fus_seg1_boundingbox_dimensions, 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_front']]), 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_front']]), 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_front']]), 
                [fuselage_constants['wingbase_x_front'], safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_front']]), fuselage_constants['wingbase_z_front']], 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']])
            )
            
            bb_b_rear = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_rear']])
            fus_seg2_boundingbox_dimensions = [bb_b_rear / fuselage_constants['aspect_ratio_rear'], bb_b_rear]
            primary_segment2 = PrimarySegment(
                fus_seg2_boundingbox_dimensions, 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_rear']]), 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_rear']]), 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_rear']]), 
                [safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_x_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_rear']]), safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_z_rear']])], 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']]) # front multiplier for rear too, same as the grid plot
            )
            
            nose_obj = NoseTailSegment(
                primary_segment1.upper_bezier_curve, primary_segment1.lower_bezier_curve, primary_segment1.boundingbox_curve, 
                primary_segment1.boundingbox_dimensions[1], primary_segment1.wingbase_xyz[0], 
                fuselage_constants['grad_multiplier_x_1_nose'], 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_x_tip_nose']]), 
                fuselage_constants['delta_z_tip_nose'], 
                safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_z_top_bulge_nose']]), 
                fuselage_constants['delta_z_bottom_bulge_nose'], 
                fuselage_constants['delta_y_bulge_nose'], 
                dir=1, bulge_factor=fuselage_constants['bulge_factor_nose']
            )
            
            fuselage_obj = Fuselage(
                primary_segment1, primary_segment2, nose_obj, 
                fuselage_constants['grad_multiplier_x1_bridge'], fuselage_constants['grad_multiplier_x2_bridge']
            )
            
            # for linewidth scaling
            figure_width = fig.get_figwidth() / n_cols
            
            fuselage_obj.getFuselageSurface(ax, res=mesh_res, figure_width=figure_width)
            
            ax.set_xlabel('X [m]')
            ax.set_ylabel('Y [m]')
            ax.set_zlabel('Z [m]')
            limit = 1.0
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_zlim(-limit, limit)
            ax.set_box_aspect([1,1,1])
            ax.set_proj_type('ortho')
            ax.view_init(elev=view_elev, azim=view_azim, roll=view_roll)
            ax.axis('off')
        
            z_vec_list = z_vec[0].cpu().numpy()
            z_str = f"$z_F$ = [{', '.join([f'{x:.2f}' for x in z_vec_list])}]"
            ax.text2D(0.5, 0, z_str, transform=ax.transAxes, 
                      ha='center', va='top', fontsize=4)
            
            if c == n_cols // 2 and r < len(row_titles):
                label_fontsize = 8
                ax.text2D(0.5, 1.1, row_titles[r], transform=ax.transAxes, 
                          rotation=0, va='center', ha='center', fontsize=label_fontsize, fontweight='bold')

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.6)
    
    save_dir = os.path.join(uav_dir, "figures", "submodel_sweeps")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, output_filename)
    
    plt.savefig(save_path, dpi=dpi, transparent=True, bbox_inches='tight', pad_inches=0.1)
    print(f"Saved fuselage sweep plot to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)

if __name__ == "__main__":
    plot_fuselage_sweep()

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator
from UAV.geometry.bezwing import BezWing
from UAV.experiments_postprocess.latex_params import rc_params, text_width
from UAV.subsystems.wing_model.wing_generator import Generator as WingGenerator, Z_WING_DIM, V_lims, alt_lims, lift_req_lims
from UAV.geometry.mission import BatchMission
from UAV.utils.lh_sampler import LatinHypercubeSampler

def load_wing_model(device):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    wing_model_dir = os.path.join(os.path.dirname(current_dir), 'wing_model')
    model_path = os.path.join(wing_model_dir, 'wing_generator.pth')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Wing model not found at {model_path}")

    model = WingGenerator(device=device).to(device)
    # strict=False, missing buffers
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.eval()
    return model

def plot_wing_sweep(
    n_rows=5,
    n_cols=5,
    v_range=None,        # Default to full range if None
    alt_range=None,      # Default to full range if None
    lift_req_range=None, # Default to full range if None
    view_elev=10,
    view_azim=-95,
    view_roll=0,
    figsize_height=5,
    seed=None
):
    """Grid of wings from LHS samples of (L_req, V, alt, z_w). Ranges in N, m/s, m."""
    if v_range is None: v_range = V_lims
    if alt_range is None: alt_range = alt_lims
    if lift_req_range is None: 
        # Lowest 20th of the training range
        min_l = lift_req_lims[0]
        max_l = lift_req_lims[1]
        twentieth_l = (max_l - min_l) * 0.05
        lift_req_range = [min_l, min_l + twentieth_l]

    if seed is None:
        seed = 42
        
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    plt.rcParams.update(rc_params)
    
    af_generator, af_data_mean, af_data_std, af_cz = initialize_cebgan_generator()
    device = next(af_generator.parameters()).device
    
    wing_model = load_wing_model(device)
    
    # text_width is in cm
    width_inch = text_width / 2.54
    
    fig = plt.figure(figsize=(width_inch, figsize_height))
    
    total_samples = n_rows * n_cols
    
    dim = 5 # L_req, V, alt, z_w1, z_w2
    sub = 2 # 2^5 = 32
    batch_size_lhs = sub**dim
    
    z_w_limit = 3.0
    borders = torch.tensor([
        [lift_req_range[0], lift_req_range[1]],
        [v_range[0], v_range[1]],
        [alt_range[0], alt_range[1]],
        [-z_w_limit, z_w_limit],
        [-z_w_limit, z_w_limit]
    ], device=device)
    
    sampler = LatinHypercubeSampler(batchsize=batch_size_lhs, dim=dim, borders=borders, device=device)
    
    samples_lhs = sampler.getSample(0, seed)
    
    # shuffle, LHS order is structured
    perm = torch.randperm(batch_size_lhs, device=device)
    samples_lhs = samples_lhs[perm]
    
    samples_to_use = samples_lhs[:total_samples]
    
    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx >= samples_to_use.shape[0]: break
            
            sample = samples_to_use[idx]
            
            lift_req_val = sample[0].item()
            V_val = sample[1].item()
            alt_val = sample[2].item()
            z_wing_vals = sample[3:5] # z_w1, z_w2
            
            V_tensor = torch.tensor([V_val], dtype=torch.float, device=device)
            alt_tensor = torch.tensor([alt_val], dtype=torch.float, device=device)
            lift_req_tensor = torch.tensor([lift_req_val], dtype=torch.float, device=device)
            z_wing = z_wing_vals.unsqueeze(0) # [1, 2]
            
            ax = fig.add_subplot(n_rows, n_cols, idx + 1, projection='3d')
            
            with torch.no_grad():
                # (chord, span, Cl)
                wing_out = wing_model(z_wing, V_tensor, alt_tensor, lift_req_tensor)
                chord_val = wing_out[0, 0].item()
                span_val = wing_out[0, 1].item()
                cl_val = wing_out[0, 2].item()

            mission = BatchMission(V_tensor, alt_tensor)
            rho, mu, a = mission.getDensityViscositySpeedofSound()
            
            re_val = (rho * V_tensor * chord_val / mu).item()
            ma_val = (V_tensor / a).item()
            
            z_af = torch.rand([1, af_cz[0]], device=device, dtype=torch.float) 
 
            input_vec = np.array([[ma_val, re_val, cl_val]])
            input_normalized = (input_vec - af_data_mean) / af_data_std
            input_tensor = torch.tensor(input_normalized, dtype=torch.float, device=device)
            
            with torch.no_grad():
                pred = af_generator(z_af, input_tensor)[0]
                airfoil_points = pred[0].cpu().numpy().transpose(0, 2, 1)[0]
                aoa = pred[1].item()

            wing = BezWing(xy_raw=airfoil_points, alpha=aoa, chord=chord_val, span=span_val, Cl=cl_val)
            
            wingbase_xyz = np.array([0, 0, 0])
            wing.getWingSurfaces(wingbase_xyz, 0, ax, width_inch, side='L')
            
            adj_elev = view_elev *  span_val
            try:
                ax.view_init(elev=view_elev, azim=view_azim, roll=view_roll)
            except TypeError:
                ax.view_init(elev=view_elev, azim=view_azim)
            
            # tight crop
            margin_x = 1.0
            margin_y = 1.0
            
            limit_x = chord_val * margin_x
            limit_y = span_val * margin_y
            
            thickness_factor = 0.2 # enough for thickness + camber
            limit_z_tight = chord_val * thickness_factor
            
            center_x = 0
            center_y = span_val / 2
            center_z = 0
            
            ax.set_xlim(center_x - limit_x/2, center_x + limit_x/2)
            ax.set_ylim(center_y - limit_y/2, center_y + limit_y/2)
            ax.set_zlim(center_z - limit_z_tight/2, center_z + limit_z_tight/2)
            
            # 1:1 aspect
            ax.set_box_aspect((limit_x, limit_y, limit_z_tight))
            ax.set_proj_type('ortho')
            ax.axis('off')
            
            z_wing_np = z_wing.cpu().numpy()[0]
            z_str = np.array2string(z_wing_np, precision=2, separator=',', suppress_small=True)
            
            title_text = f"z_W: {z_str}\nL_req: {lift_req_val:.0f}N\nV: {V_val:.0f}m/s, h: {alt_val:.0f}m"
            ax.set_title(title_text, fontsize=6, y=0.8) 
            
            info_text = f"Ma: {ma_val:.2f}, Re: {re_val:.1e}, Cl: {cl_val:.2f}\nc: {chord_val:.2f}m, b: {span_val:.2f}m"
            ax.text2D(0.5, 0.1, info_text, transform=ax.transAxes, ha='center', fontsize=6)

    plt.tight_layout()
    return fig

if __name__ == "__main__":
    plot_wing_sweep()
    plt.show()

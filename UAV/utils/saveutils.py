import torch
from UAV.subsystems.forward.forward import wing_latent_dim, fuselage_latent_dim, internals_latent_dim, wing_latent_scale, fuselage_latent_scale, internals_latent_scale



# Define parameter structure and sizes
param_sizes = {
    'pl_w1': 2,           # wingbase1 y, dihedral1        --> placement of wing1
    'pl_w2': 4,           # wingbase2 x, y, z, dihedral2  --> placement of wing2
    'pl_I': 2,            # internals x, z placement
    'z_F': fuselage_latent_dim,        # fuselage latent codes
    'z_I': internals_latent_dim,      # internals latent codes
    'z_w1': wing_latent_dim,          # wing1 latent codes
    'z_w2': wing_latent_dim,          # wing2 latent codes
}

pl_w1_dim = 2
pl_w2_dim = 4
pl_I_dim = 2

def tensor_to_dict(x_tensor):
    """Convert flattened parameter tensor(s) to aircraft dictionary format
    
    Args:
        x_tensor: Shape (batch_size, total_params) or (total_params,)
    
    Returns:
        Dictionary with batched tensors for aircraft parameters
    """
    if x_tensor.dim() == 1:
        x_tensor = x_tensor.unsqueeze(0)

    x_dict = {}
    idx = 0
    x_dict['z_w1'] = x_tensor[:, idx:idx+wing_latent_dim]
    idx += wing_latent_dim
    x_dict['z_w2'] = x_tensor[:, idx:idx+wing_latent_dim]
    idx += wing_latent_dim
    x_dict['z_F'] = x_tensor[:, idx:idx+fuselage_latent_dim]
    idx += fuselage_latent_dim
    x_dict['z_I'] = x_tensor[:, idx:idx+internals_latent_dim]
    idx += internals_latent_dim
    x_dict['l1_req'] = x_tensor[:, idx:idx+1]
    idx += 1
    x_dict['l2_req'] = x_tensor[:, idx:idx+1]
    idx += 1
    x_dict['pl_w1'] = x_tensor[:, idx:idx+pl_w1_dim]
    idx += pl_w1_dim
    x_dict['pl_w2'] = x_tensor[:, idx:idx+pl_w2_dim]
    idx += pl_w2_dim
    
    x_pos = x_tensor[:, idx:idx+1]
    z_pos = x_tensor[:, idx+1:idx+2]
    y_zeros = torch.zeros_like(x_pos)
    x_dict['pl_I'] = torch.cat([x_pos, y_zeros, z_pos], dim=1)
    idx += pl_I_dim
    
    return x_dict


def save_results(save_dict, method, epochs, save_dir='runs'):
    """Save optimization results to save_dir/{method}_e{epochs}_{time}.npz."""
    import numpy as np
    import os
    from datetime import datetime

    # tensors -> numpy
    for key, value in save_dict.items():
        if isinstance(value, torch.Tensor):
            save_dict[key] = value.detach().cpu().numpy()
        elif isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, torch.Tensor):
                    value[k] = v.detach().cpu().numpy()

    now = datetime.now()
    time_str = now.strftime("%Y%m%d_%H%M%S")
    filename = f'{method}_e{epochs}_{time_str}.npz'
    
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    
    np.savez(save_path, **save_dict)
    print(f"Saved optimization results to {save_path}")
    return save_path 
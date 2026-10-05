
# provide some example of aircraft with satisfied constraints to botorch solver --> overcome initial difficulty for cei to find a single valid design to center trust region around

import torch
import os
import pandas as pd

def _load_examples(args):
    """Loads good examples from the correct Excel file based on arguments."""
    base_dir = os.path.dirname(__file__)
    case_name = args.case_name
    wing_config = "wing2-fixed" if args.wing2_lift_fixed else "wing2-free"
    
    excel_path = os.path.join(base_dir, "good_seeds", case_name, wing_config, "good_seeds.xlsx")

    if not os.path.isfile(excel_path):
        raise ValueError(f"Required good seeds file not found at '{excel_path}'")

    try:
        df = pd.read_excel(excel_path)
    except Exception as ex:
        raise ValueError(f"Failed to read Excel file at '{excel_path}': {ex}")

    if df.empty:
        raise ValueError(f"The good seeds file at '{excel_path}' is empty.")

    examples = []
    required_cols = [
        # wing latents
        "z_w1_1", "z_w1_2",
        "z_w2_1", "z_w2_2",
        # fuselage latents (4)
        "z_F_1", "z_F_2", "z_F_3", "z_F_4",
        # internals latents (4)
        "z_I_1", "z_I_2", "z_I_3", "z_I_4",
        # lift requirements
        "l1_req", "l2_req",
        # placements (only internals needed for BO now)
        "pl_I_1", "pl_I_2", "pl_I_3",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if len(missing) > 0:
        raise ValueError(f"Good seeds Excel file at '{excel_path}' is missing required columns: {missing}")

    for _, row in df.iterrows():
        e = {
            "z_w1": [float(row["z_w1_1"]), float(row["z_w1_2"])],
            "z_w2": [float(row["z_w2_1"]), float(row["z_w2_2"])],
            "z_F":  [float(row["z_F_1"]), float(row["z_F_2"]), float(row["z_F_3"]), float(row["z_F_4"])],
            "z_I":  [float(row["z_I_1"]), float(row["z_I_2"]), float(row["z_I_3"]), float(row["z_I_4"])],
            "l1_req": float(row["l1_req"]),
            "l2_req": float(row["l2_req"]),
            "pl_I":  [float(row["pl_I_1"]), float(row["pl_I_2"]), float(row["pl_I_3"])],
        }
        examples.append(e)
    
    return examples

def get_good_examples(args, device, dtype, zF_idx_opt, zI_idx_opt, bounds):
    _EXAMPLES = _load_examples(args)

    xs = []
    for e in _EXAMPLES:
        z_w1 = torch.tensor(e["z_w1"], device=device, dtype=dtype)
        z_w2 = torch.tensor(e["z_w2"], device=device, dtype=dtype)

        zF_opt = torch.tensor(e["z_F"], device=device, dtype=dtype)
        
        zI_full = torch.tensor(e["z_I"], device=device, dtype=dtype)
        zI_opt  = zI_full[zI_idx_opt]

        # Ensure lift requirements are 1D tensors to allow concatenation
        if getattr(args, "wing2_lift_fixed", False):
            # Only wing1 lift requirement is used; make it 1D
            lift = torch.tensor([e["l1_req"]], device=device, dtype=dtype)
        else:
            # Both wing lift requirements as a 1D tensor of length 2
            lift = torch.tensor([e["l1_req"], e["l2_req"]], device=device, dtype=dtype)

        pl_Ix = torch.tensor([e["pl_I"][0]], device=device, dtype=dtype)
        pl_Iz = torch.tensor([e["pl_I"][2]], device=device, dtype=dtype)
        pl_I  = torch.cat([pl_Ix, pl_Iz])

        # Wing placements are implicit from fuselage; only include internals placement
        x = torch.cat([z_w1, z_w2, zF_opt, zI_opt, lift, pl_I]).view(1, -1)
        
        xs.append(x)
    
    return torch.cat(xs, dim=0) if xs else None


def sample_around_good_points(good_points, n_samples, bounds, diversity_factor, seed=None):
    """Sample around good points. good_points (n_good, d), bounds (2, d), diversity_factor in [0, 1]."""
    if seed is not None:
        torch.manual_seed(seed)
    
    device = good_points.device
    dtype = good_points.dtype
    n_good = good_points.shape[0]
    d = good_points.shape[1]
    
    # Compute bounds width for scaling
    bounds_width = bounds[1] - bounds[0]
    
    # Scale diversity factor to reasonable standard deviation range (e.g., 5% - 50% of bounds width)
    min_std = 0.05  # 5% of bounds width
    max_std = 0.5   # 50% of bounds width
    std_scale = min_std + (max_std - min_std) * float(diversity_factor)
    
    # Generate samples for each good point
    samples_per_point = n_samples // n_good
    remaining_samples = n_samples % n_good
    
    samples = []
    for i in range(n_good):
        center = good_points[i]
        n = samples_per_point + (1 if i < remaining_samples else 0)
        if n == 0:
            continue
        
        # Generate random normal samples
        noise = torch.randn(n, d, device=device, dtype=dtype)
        
        # Scale noise by bounds width and diversity factor
        scaled_noise = noise * (bounds_width.view(1, -1) * std_scale)
        
        # Add to center point and clip to bounds
        point_samples = center.view(1, -1) + scaled_noise
        point_samples = torch.max(torch.min(point_samples, bounds[1]), bounds[0])
        
        samples.append(point_samples)
    
    # Combine all samples
    return torch.cat(samples, dim=0) if samples else torch.empty(0, d, device=device, dtype=dtype)
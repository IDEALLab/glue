

import torch
import os
import sys
import numpy as np
import warnings
from tqdm import tqdm

# Add project root to path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.forward.forward import forward, get_DPP_loss, load_models_and_data
from UAV.experiments_postprocess.experiment import Experiment
from UAV.opti_params import fuselage_latent_scale, wing_latent_scale, internals_latent_scale, get_opti_case

# ------------------------------------------------------------
#   Normalization/Denormalization Helper Functions
# ------------------------------------------------------------

def normalize_data(pos_var_data: torch.Tensor,
                    pos_cond_data: torch.Tensor,
                    neg_var_data: torch.Tensor | None = None,
                    neg_cond_data: torch.Tensor | None = None,
                    override_stats: dict = None):
    eps = 1e-4

    if override_stats:
        var_mean = override_stats['var_mean']
        var_std = override_stats['var_std']
        cond_mean = override_stats['cond_mean']
        cond_std = override_stats['cond_std']
    else:
        # Shared VAR scale across pos and neg
        var_stack = pos_var_data if neg_var_data is None else torch.cat([pos_var_data, neg_var_data], dim=0)
        var_mean = var_stack.mean(dim=0, keepdim=True)
        var_std = var_stack.std(dim=0, unbiased=False, keepdim=True)
        # Shared COND scale across pos and neg
        cond_stack = pos_cond_data if neg_cond_data is None else torch.cat([pos_cond_data, neg_cond_data], dim=0)
        cond_mean = cond_stack.mean(dim=0, keepdim=True)
        cond_std = cond_stack.std(dim=0, unbiased=False, keepdim=True)

    # Use torch.where to handle features with zero or very small variance
    pos_var_norm = torch.where(var_std > eps, (pos_var_data - var_mean) / var_std, torch.zeros_like(pos_var_data))
    neg_var_norm = None if neg_var_data is None else torch.where(var_std > eps, (neg_var_data - var_mean) / var_std, torch.zeros_like(neg_var_data))

    # Shared COND scale across pos and neg
    pos_cond_norm = torch.where(cond_std > eps, (pos_cond_data - cond_mean) / cond_std, torch.zeros_like(pos_cond_data))
    neg_cond_norm = None if neg_cond_data is None else torch.where(cond_std > eps, (neg_cond_data - cond_mean) / cond_std, torch.zeros_like(neg_cond_data))

    stats = {
        'var_mean': var_mean,
        'var_std': var_std.clamp_min(eps),
        'cond_mean': cond_mean,
        'cond_std': cond_std.clamp_min(eps),
    }

    return pos_var_norm, pos_cond_norm, neg_var_norm, neg_cond_norm, stats


def denormalize_data(normalized_pos_var_data: torch.Tensor,
                     normalized_pos_cond_data: torch.Tensor,
                     normalized_neg_var_data: torch.Tensor | None = None,
                     normalized_neg_cond_data: torch.Tensor | None = None,
                     norm_stats: dict = None):

    if norm_stats is None:
        raise ValueError("norm_stats is required for denormalization!")

    var_mean = norm_stats['var_mean']
    var_std = norm_stats['var_std']
    cond_mean = norm_stats['cond_mean']
    cond_std = norm_stats['cond_std']

    pos_var_denorm = normalized_pos_var_data * norm_stats['var_std'] + norm_stats['var_mean']
    pos_cond_denorm = normalized_pos_cond_data * norm_stats['cond_std'] + norm_stats['cond_mean']

    if normalized_neg_var_data is not None:
        neg_var_denorm = normalized_neg_var_data * norm_stats['var_std'] + norm_stats['var_mean']
        neg_cond_denorm = normalized_neg_cond_data * norm_stats['cond_std'] + norm_stats['cond_mean']
    
    return pos_var_denorm, pos_cond_denorm, neg_var_denorm, neg_cond_denorm
    

# ------------------------------------------------------------
#             Dataset: ALM-GD runs from wandb
# ------------------------------------------------------------

class Dataset:
    def __init__(self, type, group_name, data_percentage=100.0, seed=None, subsampling_mode=None, wandb_project=None, artifact_download_dir=None, refresh_cache=False, skip_bxi_flops=False):
        self.group_name = group_name
        self.type = type
        self.data_percentage = data_percentage
        self.seed = seed
        self.subsampling_mode = subsampling_mode

        assert type in ["alm_gd"]
        assert subsampling_mode in ['random', 'best', 'diversity', None]

        if subsampling_mode is None:
            assert data_percentage == 100.0, "Data percentage must be 100% if subsampling mode is None"
        
        # Use Experiment class to handle data loading and processing
        self.experiment = Experiment(type=self.type, group_name=self.group_name, refresh=refresh_cache, 
                                     wandb_project=wandb_project, artifact_download_dir=artifact_download_dir,
                                     skip_bxi_flops=skip_bxi_flops)

    def checkCase(self):
        return self.experiment.checkCase()

    def getOptimVars(self):
        # Use the experiment class to load the data from its cache or wandb
        load_success = self.experiment.getOptimVars()
        
        if not load_success:
            print("Failed to load optimization variables via Experiment class.")
            return False

        # Load 
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        OC = self.experiment.getOandC(chunk = 8192 if device == "cuda" else 512)

        valid_indices = (OC['C_lift_tol'] <= 1e-4) & \
                        (OC['C_wx_tol'] <= 1e-4) & \
                        (OC['C_di_tol'] <= 1e-4) & \
                        (OC['C_box_pl'] <= 1e-4) & \
                        (OC['C_bb'] <= 1e-4)

        if valid_indices.sum() != len(OC['C_wx_tol']):
            print(f"Warning: Number of valid samples ({valid_indices.sum()}) does not match number of samples ({len(OC['C_wx_tol'])}).")
            print("Non-feasible samples (one constraint violated: > 1e-4) will be removed.")

        valid_indices_cpu = valid_indices.cpu()
        
        # Store ORIGINAL total BXI before any filtering (this is what we inherit from ALM-GD)
        if hasattr(self.experiment, 'total_bxi') and self.experiment.total_bxi is not None:
            if torch.is_tensor(self.experiment.total_bxi):
                if self.experiment.total_bxi.numel() > 1:
                    self.original_total_bxi = self.experiment.total_bxi.float().sum().item()
                else:
                    self.original_total_bxi = self.experiment.total_bxi.item()
            else:
                self.original_total_bxi = float(self.experiment.total_bxi)
            print(f"Inherited ALM-GD BXI: {self.original_total_bxi:,.0f}")
        else:
            self.original_total_bxi = 0.0
            warnings.warn("Could not find total_bxi on experiment object. Setting to 0.0")
        
        self.merged_optim_vars = {key: val[valid_indices_cpu] for key, val in self.experiment.merged_optim_vars.items()}
        self.merged_constant_vars = {key: val[valid_indices_cpu] for key, val in self.experiment.merged_constant_vars.items()}
        if hasattr(self.experiment, 'bxi_per_sample') and self.experiment.bxi_per_sample is not None:
            self.bxi_per_sample = self.experiment.bxi_per_sample[valid_indices_cpu]
        self.batch_size = valid_indices.sum()
        
        # Eliminate duplicate samples
        if self.merged_optim_vars:
            current_device = next(iter(self.merged_optim_vars.values())).device
            all_optim_vars = torch.cat([v.view(v.shape[0], -1) for v in self.merged_optim_vars.values()], dim=1)
            
            # Use rounding to find unique samples within a tolerance
            tolerance = 1e-4
            quantized_vars = (all_optim_vars / tolerance).round()

            # Use numpy to get indices of unique rows
            _, unique_indices_np = np.unique(quantized_vars.cpu().numpy(), axis=0, return_index=True)
            unique_indices = torch.from_numpy(unique_indices_np).to(current_device).sort()[0]

            num_samples = len(all_optim_vars)
            num_unique_samples = len(unique_indices)
            
            if num_unique_samples < num_samples:
                num_duplicates = num_samples - num_unique_samples
                print(f"Found and removed {num_duplicates} duplicate samples (tolerance {tolerance}).")
                
                # Filter all relevant data structures
                self.merged_optim_vars = {key: val[unique_indices] for key, val in self.merged_optim_vars.items()}
                self.merged_constant_vars = {key: val[unique_indices] for key, val in self.merged_constant_vars.items()}
                if hasattr(self, 'bxi_per_sample') and self.bxi_per_sample is not None:
                    self.bxi_per_sample = self.bxi_per_sample[unique_indices]
                
                self.batch_size = num_unique_samples
        
        # Store original batch size before any subsampling
        self.original_batch_size = self.batch_size
        # Note: original_total_bxi is already set above from self.experiment.total_bxi (before filtering)
        
        # Get GFLOPS from Experiment class (already calculated there)
        self.total_gflops = getattr(self.experiment, 'avg_total_gflops', 0) or 0

        # If data_percentage is less than 100, subsample the loaded data
        if self.data_percentage < 100:
            print(f"Subsampling to {self.data_percentage}% of the data using '{self.subsampling_mode}' mode.")
            self._subsample_data()

        # Scale BXI based on data percentage used (not batch size!)
        downscaled_alm_bxi = self.original_total_bxi * (self.data_percentage / 100.0)
        
        # Store the downscaled BXI for now (augmentation will be added in getData function)
        self.scaled_total_bxi = downscaled_alm_bxi

        return True
    

    def _subsample_data(self):

        full_batch_size = self.batch_size
        num_samples_to_use = int(full_batch_size * self.data_percentage / 100)

        if self.subsampling_mode == 'random':
            rng = np.random.default_rng(self.seed)
            indices = rng.choice(full_batch_size, num_samples_to_use, replace=False)
            indices = torch.from_numpy(indices)
        
        elif self.subsampling_mode == 'best':

            print("Calculating objectives and constraints for 'best' subsampling...")
            o_and_c = self.experiment.getOandC()

            case_name = self.checkCase()
            if not case_name:
                raise ValueError("Could not determine case name for objective calculation.")
            
            λ_mass, λ_drag, _, _, _, _, _ = get_opti_case(case_name)
            
            # Note: getOandC returns tensors on the device, move to CPU for numpy operations if needed
            final_obj = (λ_mass * o_and_c['O_mass'] + λ_drag * o_and_c['O_drag']).cpu()
            
            final_C_lift_tol = o_and_c['C_lift_tol'].cpu()
            final_C_wx_tol = o_and_c['C_wx_tol'].cpu()
            final_C_di_tol = o_and_c['C_di_tol'].cpu()
            final_C_box_pl = o_and_c['C_box_pl'].cpu()
            final_C_bb = o_and_c['C_bb'].cpu()

            constraint_mask = (final_C_lift_tol < 1e-4) & \
                              (final_C_wx_tol < 1e-4) & \
                              (final_C_di_tol < 1e-4) & \
                              (final_C_box_pl < 1e-4) & \
                              (final_C_bb < 1e-4)
            
            feasible_indices = torch.where(constraint_mask)[0]
                        
            if len(feasible_indices) < num_samples_to_use:
                print(f"Warning: Only found {len(feasible_indices)} feasible samples, but requested {num_samples_to_use}. Using all feasible samples.")
                num_samples_to_use = len(feasible_indices)

            if num_samples_to_use == 0:
                raise ValueError("No feasible samples found for 'best' subsampling mode.")

            feasible_obj = final_obj[feasible_indices]
            
            _, top_indices_in_feasible = torch.topk(feasible_obj, num_samples_to_use, largest=False)
            indices = feasible_indices[top_indices_in_feasible]
            
        elif self.subsampling_mode == 'diversity':
                        
            device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
            print("Loading models for diversity calculation...")
            (wing_generator, fuselage_VAE, internals_generator, 
            norm_params_fuselage, airfoil_batch_generator, 
            airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch) = load_models_and_data(device)

            # Get all z vectors
            optim_vars_full = {key: val.to(device) for key, val in self.merged_optim_vars.items()}
            z_w1 = optim_vars_full['z_w1']
            z_w2 = optim_vars_full['z_w2']
            z_F = optim_vars_full['z_F']
            z_I = optim_vars_full['z_I']
            z_stacked = torch.cat([z_F, z_I, z_w1, z_w2], dim=1)

            n_points = z_stacked.shape[0]
            num_restarts = 20

            print(f"Finding most diverse subset of size {num_samples_to_use} using Farthest Point Sampling with {num_restarts} restarts...")

            best_indices = None
            lowest_dpp = float('inf')
            
            rng = np.random.default_rng(self.seed)

            for _ in tqdm(range(num_restarts), ncols=100, desc="FPS Restarts"):
                # 1. Pick a random starting point
                first_idx = rng.choice(n_points)
                
                selected_indices = [first_idx]
                selected_mask = torch.zeros(n_points, dtype=torch.bool, device=device)
                selected_mask[first_idx] = True

                min_dists_sq = torch.full((n_points,), float('inf'), device=device)

                # 2. Iteratively select farthest points
                for _ in range(num_samples_to_use - 1):
                    last_added_idx = selected_indices[-1]
                    dist_sq_to_last = torch.cdist(z_stacked[last_added_idx:last_added_idx+1], z_stacked).pow(2).squeeze(0)
                    
                    min_dists_sq = torch.minimum(min_dists_sq, dist_sq_to_last)
                    
                    # Exclude already selected points before finding the max
                    temp_min_dists_sq = min_dists_sq.clone()
                    temp_min_dists_sq[selected_mask] = -1.0
                    
                    next_idx = torch.argmax(temp_min_dists_sq).item()
                    
                    selected_indices.append(next_idx)
                    selected_mask[next_idx] = True

                # 3. Evaluate DPP of the current subset
                current_subset_indices = torch.tensor(selected_indices, device='cpu')
                
                optim_vars_subset = {key: val[current_subset_indices].to(device) for key, val in self.merged_optim_vars.items()}
                constant_vars_subset = {key: val[current_subset_indices].to(device) for key, val in self.merged_constant_vars.items()}

                z_w1_sub = optim_vars_subset['z_w1']
                z_w2_sub = optim_vars_subset['z_w2']
                z_F_sub = optim_vars_subset['z_F']
                z_I_sub = optim_vars_subset['z_I']
                l1_req = optim_vars_subset['l1_req'].squeeze(-1)
                l2_req = optim_vars_subset['l2_req'].squeeze(-1)
                pl_w1 = optim_vars_subset['pl_w1']
                pl_w2 = optim_vars_subset['pl_w2']
                pl_I = optim_vars_subset['pl_I']

                cargo_mass = constant_vars_subset['cargo_mass_samples']
                V = constant_vars_subset['V_samples']
                alt = constant_vars_subset['alt_samples']
                cargo_vols = constant_vars_subset['cargo_vols_samples']

                with torch.no_grad():
                    _, _, _, _, _, _, _, _, _, _, dpp_avg = forward(
                        num_samples_to_use,
                        z_w1_sub, z_w2_sub, z_F_sub, z_I_sub,
                        cargo_mass, V, alt, cargo_vols,
                        l1_req, l2_req, pl_w1, pl_w2, pl_I,
                        wing_generator, fuselage_VAE, internals_generator,
                        norm_params_fuselage['std'], norm_params_fuselage['mean'],
                        airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                        mode='measure', dpp_on='z', dpp_batch=z_w1_sub.shape[0], dpp_evals=1, dpp_sigma=0.5
                    )
                
                if dpp_avg < lowest_dpp:
                    lowest_dpp = dpp_avg
                    best_indices = current_subset_indices
                    print(f"New best diversity subset found with DPP: {lowest_dpp:.4f}")

            indices = best_indices
            
        # Apply subsampling
        self.merged_optim_vars = {key: val[indices] for key, val in self.merged_optim_vars.items()}
        self.merged_constant_vars = {key: val[indices] for key, val in self.merged_constant_vars.items()}
        if hasattr(self, 'bxi_per_sample') and self.bxi_per_sample is not None:
            self.bxi_per_sample = self.bxi_per_sample[indices]
        
        self.batch_size = num_samples_to_use
        
        if full_batch_size > 0:
            self.total_gflops = self.total_gflops * (self.batch_size / full_batch_size)



# ---------------------------------------------------------------------------
#   Get Data from Experiment Class (Wandb) and Augment with Negative Data
# ---------------------------------------------------------------------------

def getData(alm_group: str, data_percentage: float, subsampling_mode: str, augment_data: bool, case_name: str, seed: int, device, noise_scale: float = 0.01, sample_batch_size_factor: int = 1, max_chunk_size: int = 1024, wandb_project_alm: str = None, artifact_download_dir: str = None, refresh_cache: bool = False, skip_bxi_flops: bool = False) -> torch.Tensor:

    # Input: Various settings for loading positive data from wandb ALM-GD optimization runs, and creating negative data.
    # Output: Returns normalized positive and negative test & train data, plus normalization stats (mean and var)
    
    torch.manual_seed(seed)
    np.random.seed(seed)

    if augment_data:     # models only needed here to assess if additional sampled data is positive (all constraints feasible) or negative (some constraints violated)

        print("Loading models for negative data generation...")
        (wing_generator, fuselage_VAE, internals_generator, 
        norm_params_fuselage, airfoil_batch_generator, 
        airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch) = load_models_and_data(device)


    # load the dataset
    dataset = Dataset(type = "alm_gd", group_name = alm_group, data_percentage=data_percentage, seed=seed, 
                     subsampling_mode=subsampling_mode, wandb_project=wandb_project_alm, 
                     artifact_download_dir=artifact_download_dir, refresh_cache=refresh_cache, skip_bxi_flops=skip_bxi_flops)
    optim_vars_success = dataset.getOptimVars()
    assert optim_vars_success, "Failed to load optim vars from dataset!"
    assert dataset.checkCase() == case_name, f"Case name mismatch: {dataset.checkCase()} vs. {case_name}"


    # Optimized Variables
    z_w1_pos = dataset.merged_optim_vars["z_w1"].to(device)
    z_w2_pos = dataset.merged_optim_vars["z_w2"].to(device)
    z_F_pos = dataset.merged_optim_vars["z_F"].to(device)
    z_I_pos = dataset.merged_optim_vars["z_I"].to(device)
    l1_req_pos = dataset.merged_optim_vars["l1_req"].to(device)
    l2_req_pos = dataset.merged_optim_vars["l2_req"].to(device)
    # Ensure 1D shape if provided as (N,1)
    if l1_req_pos.dim() == 2 and l1_req_pos.shape[-1] == 1:
        l1_req_pos = l1_req_pos.squeeze(-1)
    if l2_req_pos.dim() == 2 and l2_req_pos.shape[-1] == 1:
        l2_req_pos = l2_req_pos.squeeze(-1)
    pl_w1_pos = dataset.merged_optim_vars["pl_w1"].to(device)
    pl_w2_pos = dataset.merged_optim_vars["pl_w2"].to(device)
    pl_I_pos = dataset.merged_optim_vars["pl_I"].to(device)
    
    # Use existing column shape if already (N,1), otherwise unsqueeze
    l1_col = l1_req_pos if (l1_req_pos.dim() == 2 and l1_req_pos.shape[-1] == 1) else l1_req_pos.unsqueeze(1)
    l2_col = l2_req_pos if (l2_req_pos.dim() == 2 and l2_req_pos.shape[-1] == 1) else l2_req_pos.unsqueeze(1)
    pos_var_data = torch.cat([z_w1_pos, z_w2_pos, z_F_pos, z_I_pos, l1_col, l2_col, pl_w1_pos, pl_w2_pos, pl_I_pos], dim = 1)

    # Environmental Variables + Cargo Requirements   --> Condition Variables
    alt_pos = dataset.merged_constant_vars["alt_samples"].to(device)
    V_pos = dataset.merged_constant_vars["V_samples"].to(device)
    cargo_mass_pos = dataset.merged_constant_vars["cargo_mass_samples"].to(device)
    volume_requirements_pos = dataset.merged_constant_vars["cargo_vols_samples"].to(device)

    pos_cond_data = torch.cat([alt_pos.unsqueeze(1), V_pos.unsqueeze(1), cargo_mass_pos.unsqueeze(1), volume_requirements_pos], dim = 1)

    # Standardize dtype/device early for stability
    if isinstance(device, str):
        target_device = torch.device(device)
    else:
        target_device = device
    def _to_f32(t: torch.Tensor):
        return t.to(device=target_device, dtype=torch.float32)
    pos_var_data = _to_f32(pos_var_data)
    pos_cond_data = _to_f32(pos_cond_data)

    # Store count BEFORE additional cleaning (this is what augmentation will be based on)
    pos_count_for_augmentation_bxi = z_w1_pos.shape[0]

    # data cleaning: drop infeasible samples, then duplicates
    
    # --- 1. Feasibility Check ---
    # We need to run a forward pass to check constraints. This requires loading the models.
    print("Loading models for feasibility check...")
    (wing_generator, fuselage_VAE, internals_generator, 
    norm_params_fuselage, airfoil_batch_generator, 
    airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch) = load_models_and_data(device)

    print("Performing forward pass to check feasibility of initial data...")
    box_pl_list, bb_list, lift_tol_list, wx_tol_list, di_tol_list = [], [], [], [], []
    initial_sample_count = z_w1_pos.shape[0]
    chunk = min(max_chunk_size, initial_sample_count)

    for i in tqdm(range(0, initial_sample_count, chunk), desc="Feasibility Check", ncols=100):
        with torch.no_grad():
            _, _, _, C_box_pl_c, C_bb_c, _, _, C_lift_tol_c, C_wx_tol_c, C_di_tol_c = forward(
                z_w1_pos[i:i+chunk].shape[0],
                z_w1_pos[i:i+chunk], z_w2_pos[i:i+chunk], z_F_pos[i:i+chunk], z_I_pos[i:i+chunk],
                cargo_mass_pos[i:i+chunk], V_pos[i:i+chunk], alt_pos[i:i+chunk], volume_requirements_pos[i:i+chunk],
                l1_req_pos[i:i+chunk], l2_req_pos[i:i+chunk], pl_w1_pos[i:i+chunk], pl_w2_pos[i:i+chunk], pl_I_pos[i:i+chunk],
                wing_generator, fuselage_VAE, internals_generator,
                norm_params_fuselage['std'], norm_params_fuselage['mean'],
                airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                mode='measure'
            )
        box_pl_list.append(C_box_pl_c)
        bb_list.append(C_bb_c)
        lift_tol_list.append(C_lift_tol_c)
        wx_tol_list.append(C_wx_tol_c)
        di_tol_list.append(C_di_tol_c)

    C_box_pl = torch.cat(box_pl_list, dim=0)
    C_bb = torch.cat(bb_list, dim=0)
    C_lift_tol = torch.cat(lift_tol_list, dim=0)
    C_wx_tol = torch.cat(wx_tol_list, dim=0)
    C_di_tol = torch.cat(di_tol_list, dim=0)

    infeasible_mask = (C_lift_tol > 1e-4) | (C_wx_tol > 1e-4) | (C_di_tol > 1e-4) | (C_box_pl > 1e-4) | (C_bb > 1e-4)
    feasible_mask = ~infeasible_mask
    
    num_infeasible = infeasible_mask.sum().item()
    print(f"Feasibility Check: Found {num_infeasible} non-feasible samples out of {initial_sample_count}.")

    neg_var_data = pos_var_data[infeasible_mask] if num_infeasible > 0 else None
    neg_cond_data = pos_cond_data[infeasible_mask] if num_infeasible > 0 else None

    # Filter all data tensors to keep only feasible samples
    pos_var_data = pos_var_data[feasible_mask]
    pos_cond_data = pos_cond_data[feasible_mask]
    z_w1_pos, z_w2_pos, z_F_pos, z_I_pos = z_w1_pos[feasible_mask], z_w2_pos[feasible_mask], z_F_pos[feasible_mask], z_I_pos[feasible_mask]
    l1_req_pos, l2_req_pos = l1_req_pos[feasible_mask], l2_req_pos[feasible_mask]
    pl_w1_pos, pl_w2_pos, pl_I_pos = pl_w1_pos[feasible_mask], pl_w2_pos[feasible_mask], pl_I_pos[feasible_mask]
    alt_pos, V_pos, cargo_mass_pos = alt_pos[feasible_mask], V_pos[feasible_mask], cargo_mass_pos[feasible_mask]
    volume_requirements_pos = volume_requirements_pos[feasible_mask]

    # --- 2. Duplicate Removal (on feasible data) ---
    count_before_dedup = pos_var_data.shape[0]
    if count_before_dedup > 0:
        combined_data = torch.cat([pos_var_data, pos_cond_data], dim=1)
        # Discretize data to tolerance, convert to numpy for efficient unique row finding
        rounded_data = (combined_data / 1e-3).round()
        _, unique_indices = np.unique(rounded_data.cpu().numpy(), axis=0, return_index=True)
        
        num_duplicates = count_before_dedup - len(unique_indices)
        print(f"Duplicate Removal: Found and removed {num_duplicates} duplicate samples.")
        
        unique_indices = torch.from_numpy(unique_indices).to(pos_var_data.device)
        
        # Filter all data tensors to keep only unique samples
        pos_var_data = pos_var_data[unique_indices]
        pos_cond_data = pos_cond_data[unique_indices]
        z_w1_pos, z_w2_pos, z_F_pos, z_I_pos = z_w1_pos[unique_indices], z_w2_pos[unique_indices], z_F_pos[unique_indices], z_I_pos[unique_indices]
        l1_req_pos, l2_req_pos = l1_req_pos[unique_indices], l2_req_pos[unique_indices]
        pl_w1_pos, pl_w2_pos, pl_I_pos = pl_w1_pos[unique_indices], pl_w2_pos[unique_indices], pl_I_pos[unique_indices]
        alt_pos, V_pos, cargo_mass_pos = alt_pos[unique_indices], V_pos[unique_indices], cargo_mass_pos[unique_indices]
        volume_requirements_pos = volume_requirements_pos[unique_indices]
    else:
        print("Duplicate Removal: No feasible samples to deduplicate.")

    final_pos_count = pos_var_data.shape[0]
    print(f"Data cleaned: {initial_sample_count} -> {final_pos_count} feasible samples\n")
    
    # Ensure we have at least some positive samples after cleaning
    if final_pos_count == 0:
        raise ValueError("No feasible samples found after data cleaning. Cannot proceed with zero positive samples.")


    if not augment_data and neg_var_data is not None:
        print(f"Discarding {neg_var_data.shape[0]} non-feasible samples as 'augment_data' is False.")
        neg_var_data, neg_cond_data = None, None

    eps = 1e-8
    global_stats = {
        'var_mean': pos_var_data.mean(dim=0, keepdim=True),
        'var_std': pos_var_data.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps),
        'cond_mean': pos_cond_data.mean(dim=0, keepdim=True),
        'cond_std': pos_cond_data.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps),
    }

    # check if pos_cond_data is all the same
    if torch.all(pos_cond_data == pos_cond_data[0]):
        constant_cond = True
    else:
        constant_cond = False

    
    if augment_data:
        
        # sample_batch_size_factor is an int --> we use a n multiple of the positive data batchsize
        pos_batch_size_before_sampling = z_w1_pos.shape[0]
        sample_batch_size = pos_batch_size_before_sampling * sample_batch_size_factor
        
        # sample slightly off the positive data and check the constraints
        # positives repeated sample_batch_size_factor times, different noise per repeat

        # Repeat positive samples along batch dimension
        z_w1_pos_repeated = z_w1_pos.repeat(sample_batch_size_factor, 1)
        z_w2_pos_repeated = z_w2_pos.repeat(sample_batch_size_factor, 1)
        z_F_pos_repeated = z_F_pos.repeat(sample_batch_size_factor, 1)
        z_I_pos_repeated = z_I_pos.repeat(sample_batch_size_factor, 1)
        l1_req_pos_repeated = l1_req_pos.repeat(sample_batch_size_factor)
        l2_req_pos_repeated = l2_req_pos.repeat(sample_batch_size_factor)
        pl_w1_pos_repeated = pl_w1_pos.repeat(sample_batch_size_factor, 1)
        pl_w2_pos_repeated = pl_w2_pos.repeat(sample_batch_size_factor, 1)
        pl_I_pos_repeated = pl_I_pos.repeat(sample_batch_size_factor, 1)
        alt_pos_repeated = alt_pos.repeat(sample_batch_size_factor)
        V_pos_repeated = V_pos.repeat(sample_batch_size_factor)
        cargo_mass_pos_repeated = cargo_mass_pos.repeat(sample_batch_size_factor)
        volume_requirements_pos_repeated = volume_requirements_pos.repeat(sample_batch_size_factor, 1)

        # Add different noise to each repetition
        z_w1_sample = z_w1_pos_repeated + torch.randn_like(z_w1_pos_repeated, device=device) * noise_scale * torch.std(z_w1_pos)
        z_w2_sample = z_w2_pos_repeated + torch.randn_like(z_w2_pos_repeated, device=device) * noise_scale * torch.std(z_w2_pos)
        z_F_sample = z_F_pos_repeated + torch.randn_like(z_F_pos_repeated, device=device) * noise_scale * torch.std(z_F_pos)
        z_I_sample = z_I_pos_repeated + torch.randn_like(z_I_pos_repeated, device=device) * noise_scale * torch.std(z_I_pos)
        l1_req_sample = l1_req_pos_repeated + torch.randn_like(l1_req_pos_repeated, device=device) * noise_scale * torch.std(l1_req_pos)
        l2_req_sample = l2_req_pos_repeated + torch.randn_like(l2_req_pos_repeated, device=device) * noise_scale * torch.std(l2_req_pos)
        pl_w1_sample = pl_w1_pos_repeated + torch.randn_like(pl_w1_pos_repeated, device=device) * noise_scale * torch.std(pl_w1_pos)
        pl_w2_sample = pl_w2_pos_repeated + torch.randn_like(pl_w2_pos_repeated, device=device) * noise_scale * torch.std(pl_w2_pos)
        pl_I_sample = pl_I_pos_repeated + torch.randn_like(pl_I_pos_repeated, device=device) * noise_scale * torch.std(pl_I_pos)

        # Clamp latent variables to be within the allowed limits
        z_w1_sample = torch.clamp(z_w1_sample, -wing_latent_scale, wing_latent_scale)
        z_w2_sample = torch.clamp(z_w2_sample, -wing_latent_scale, wing_latent_scale)
        z_F_sample = torch.clamp(z_F_sample, -fuselage_latent_scale, fuselage_latent_scale)
        z_I_sample = torch.clamp(z_I_sample, -internals_latent_scale, internals_latent_scale)

        # Only vary the requirements / environmental variables if they are not constant
        if constant_cond:
            alt_sample = alt_pos_repeated
            V_sample = V_pos_repeated
            cargo_mass_sample = cargo_mass_pos_repeated
            volume_requirements_sample = volume_requirements_pos_repeated
        
        elif not constant_cond:
            alt_sample = alt_pos_repeated
            V_sample = V_pos_repeated
            cargo_mass_sample = cargo_mass_pos_repeated
            volume_requirements_sample = volume_requirements_pos_repeated


        # ---------- Check constraint violation ------------

        print("\nPerforming forward pass to check constraint violation of new samples. This can take a while... \n")
        
        chunk = min(max_chunk_size, sample_batch_size)     # break up into chunks to reduce max memory usage

        # We only need these five tensors for building the violation mask
        box_pl_list = []
        bb_list = []
        lift_tol_list = []
        wx_tol_list = []
        di_tol_list = []

        for i in tqdm(range(0, sample_batch_size, chunk), desc="Forward Pass", ncols=100):
            with torch.no_grad():
                _, _, _, C_box_pl_c, C_bb_c, _, _, C_lift_tol_c, C_wx_tol_c, C_di_tol_c = forward(
                    z_w1_sample[i:i+chunk].shape[0],  # batchsize
                    z_w1_sample[i:i+chunk], z_w2_sample[i:i+chunk], z_F_sample[i:i+chunk], z_I_sample[i:i+chunk],
                    cargo_mass_sample[i:i+chunk], V_sample[i:i+chunk], alt_sample[i:i+chunk], volume_requirements_sample[i:i+chunk],
                    l1_req_sample[i:i+chunk], l2_req_sample[i:i+chunk], pl_w1_sample[i:i+chunk], pl_w2_sample[i:i+chunk], pl_I_sample[i:i+chunk],
                    wing_generator, fuselage_VAE, internals_generator,
                    norm_params_fuselage['std'], norm_params_fuselage['mean'],
                    airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                    mode='measure'
                )

            box_pl_list.append(C_box_pl_c)
            bb_list.append(C_bb_c)
            lift_tol_list.append(C_lift_tol_c)
            wx_tol_list.append(C_wx_tol_c)
            di_tol_list.append(C_di_tol_c)

        C_box_pl_sample = torch.cat(box_pl_list, dim=0)
        C_bb_sample = torch.cat(bb_list, dim=0)
        C_lift_tol_sample = torch.cat(lift_tol_list, dim=0)
        C_wx_tol_sample = torch.cat(wx_tol_list, dim=0)
        C_di_tol_sample = torch.cat(di_tol_list, dim=0)



        
        # constraint check -> positive or negative

        # Build a mask for the constraints
        constraints_violated_mask = (C_lift_tol_sample > 1e-4) | (C_wx_tol_sample > 1e-4) | (C_di_tol_sample > 1e-4) | (C_box_pl_sample > 1e-4) | (C_bb_sample > 1e-4)

        # Make samples with violated constraint to the negative data, and append those without violated constraints to the positive data
        z_w1_neg_aug = z_w1_sample[constraints_violated_mask]
        z_w2_neg_aug = z_w2_sample[constraints_violated_mask]
        z_F_neg_aug = z_F_sample[constraints_violated_mask]
        z_I_neg_aug = z_I_sample[constraints_violated_mask]
        l1_req_neg_aug = l1_req_sample[constraints_violated_mask]
        l2_req_neg_aug = l2_req_sample[constraints_violated_mask]
        pl_w1_neg_aug = pl_w1_sample[constraints_violated_mask]
        pl_w2_neg_aug = pl_w2_sample[constraints_violated_mask]
        pl_I_neg_aug = pl_I_sample[constraints_violated_mask]
        alt_neg_aug = alt_sample[constraints_violated_mask]
        V_neg_aug = V_sample[constraints_violated_mask]
        cargo_mass_neg_aug = cargo_mass_sample[constraints_violated_mask]
        volume_requirements_neg_aug = volume_requirements_sample[constraints_violated_mask]

        if z_w1_neg_aug.shape[0] > 0:
            # Append data without violated constraints to the positive data
            z_w1_pos = torch.cat([z_w1_pos, z_w1_sample[~constraints_violated_mask]], dim=0)
            z_w2_pos = torch.cat([z_w2_pos, z_w2_sample[~constraints_violated_mask]], dim=0)
            z_F_pos = torch.cat([z_F_pos, z_F_sample[~constraints_violated_mask]], dim=0)
            z_I_pos = torch.cat([z_I_pos, z_I_sample[~constraints_violated_mask]], dim=0)
            l1_req_pos = torch.cat([l1_req_pos, l1_req_sample[~constraints_violated_mask]], dim=0)
            l2_req_pos = torch.cat([l2_req_pos, l2_req_sample[~constraints_violated_mask]], dim=0)
            pl_w1_pos = torch.cat([pl_w1_pos, pl_w1_sample[~constraints_violated_mask]], dim=0)
            pl_w2_pos = torch.cat([pl_w2_pos, pl_w2_sample[~constraints_violated_mask]], dim=0)
            pl_I_pos = torch.cat([pl_I_pos, pl_I_sample[~constraints_violated_mask]], dim=0)
            alt_pos = torch.cat([alt_pos, alt_sample[~constraints_violated_mask]], dim=0)
            V_pos = torch.cat([V_pos, V_sample[~constraints_violated_mask]], dim=0)
            cargo_mass_pos = torch.cat([cargo_mass_pos, cargo_mass_sample[~constraints_violated_mask]], dim=0)
            volume_requirements_pos = torch.cat([volume_requirements_pos, volume_requirements_sample[~constraints_violated_mask]], dim=0)

            # concat + shuffle negatives

            neg_var_data_aug = torch.cat([z_w1_neg_aug, z_w2_neg_aug, z_F_neg_aug, z_I_neg_aug, l1_req_neg_aug.unsqueeze(1), l2_req_neg_aug.unsqueeze(1), pl_w1_neg_aug, pl_w2_neg_aug, pl_I_neg_aug], dim = 1)
            neg_cond_data_aug = torch.cat([alt_neg_aug.unsqueeze(1), V_neg_aug.unsqueeze(1), cargo_mass_neg_aug.unsqueeze(1), volume_requirements_neg_aug], dim = 1)
            
            # Combine with non-feasible data from initial set if it exists
            if neg_var_data is not None:
                neg_var_data = torch.cat([neg_var_data, neg_var_data_aug], dim=0)
                neg_cond_data = torch.cat([neg_cond_data, neg_cond_data_aug], dim=0)
            else:
                neg_var_data = neg_var_data_aug
                neg_cond_data = neg_cond_data_aug
        
        else:
            print("No new negative samples generated during augmentation.")

        if neg_var_data is None or neg_var_data.shape[0] == 0:
             raise ValueError("No negative data available after cleaning and augmentation.")

        neg_var_data = _to_f32(neg_var_data)
        neg_cond_data = _to_f32(neg_cond_data)

        perm_neg = torch.randperm(neg_var_data.shape[0], device=neg_var_data.device)
        neg_var_data = neg_var_data[perm_neg]
        neg_cond_data = neg_cond_data[perm_neg]


    # concat + shuffle (also if augment_data = False)

    pos_var_data = torch.cat([z_w1_pos, z_w2_pos, z_F_pos, z_I_pos, l1_req_pos.unsqueeze(1), l2_req_pos.unsqueeze(1), pl_w1_pos, pl_w2_pos, pl_I_pos], dim = 1)
    pos_cond_data = torch.cat([alt_pos.unsqueeze(1), V_pos.unsqueeze(1), cargo_mass_pos.unsqueeze(1), volume_requirements_pos], dim = 1)

    perm_pos = torch.randperm(pos_var_data.shape[0], device=pos_var_data.device)
    pos_var_data = pos_var_data[perm_pos]
    pos_cond_data = pos_cond_data[perm_pos]

    # normalize

    pos_var_data, pos_cond_data, neg_var_data, neg_cond_data, norm_stats = normalize_data(
        pos_var_data=pos_var_data,
        pos_cond_data=pos_cond_data,
        neg_var_data=neg_var_data if 'neg_var_data' in locals() else None,
        neg_cond_data=neg_cond_data if 'neg_cond_data' in locals() else None
    )

    # Check for NaN/Inf in normalized data
    has_nan = torch.isnan(pos_cond_data).any() or torch.isnan(pos_var_data).any()
    has_inf = torch.isinf(pos_cond_data).any() or torch.isinf(pos_var_data).any()
    if has_nan or has_inf:
        print("WARNING: NaN/Inf in normalized data")
        if has_nan:
            print(f"  NaN in pos_var: {torch.isnan(pos_var_data).sum().item()}, pos_cond: {torch.isnan(pos_cond_data).sum().item()}")
        if has_inf:
            print(f"  Inf in pos_var: {torch.isinf(pos_var_data).sum().item()}, pos_cond: {torch.isinf(pos_cond_data).sum().item()}")


    # 80/20 train/test split for pos and neg

    train_split = 0.8
    
    # Calculate separate train sizes for positive and negative data
    pos_train_size = int(train_split * pos_var_data.shape[0])
    pos_var_data_train = pos_var_data[:pos_train_size]
    pos_var_data_test = pos_var_data[pos_train_size:]
    pos_cond_data_train = pos_cond_data[:pos_train_size]
    pos_cond_data_test = pos_cond_data[pos_train_size:]

    if augment_data:
        # Use proper train size for negative data based on its length
        neg_train_size = int(train_split * neg_var_data.shape[0])
        neg_var_data_train = neg_var_data[:neg_train_size]
        neg_var_data_test = neg_var_data[neg_train_size:]
        neg_cond_data_train = neg_cond_data[:neg_train_size]
        neg_cond_data_test = neg_cond_data[neg_train_size:]

    # Calculate total BXI including augmentation if applicable
    if augment_data:
        # Augmentation BXI = sample_batch_size_factor * pos_count_for_augmentation_bxi
        augmentation_bxi = sample_batch_size_factor * pos_count_for_augmentation_bxi
        total_bxi = dataset.scaled_total_bxi + augmentation_bxi
        print(f"BXI: ALM-GD {dataset.scaled_total_bxi:,.0f} + Augmentation (×{sample_batch_size_factor}) {augmentation_bxi:,.0f} = TOTAL {total_bxi:,.0f}")
    else:
        total_bxi = dataset.scaled_total_bxi
        print(f"BXI: ALM-GD {dataset.scaled_total_bxi:,.0f} (no augmentation) = TOTAL {total_bxi:,.0f}")
    
    data_dict = {
        "pos_var_train": pos_var_data_train,
        "pos_var_test": pos_var_data_test,
        "pos_cond_train": pos_cond_data_train,
        "pos_cond_test": pos_cond_data_test,
        "neg_var_train": neg_var_data_train if augment_data else None,
        "neg_var_test": neg_var_data_test if augment_data else None,
        "neg_cond_train": neg_cond_data_train if augment_data else None,
        "neg_cond_test": neg_cond_data_test if augment_data else None,
        "norm_stats": norm_stats,
        "bxi": total_bxi,                         # total geometry evals from data including augmentation
        "gflops": dataset.total_gflops,           # total gflops for all forward passes
        "case": case_name,                        # case name
    }

    # diagnosis prints

    if augment_data:

        print(f"\n-----------------------------------------------------------")
        print(f"Successfully generated Negative Data.")         
        print(f"Original Pos Batchsize: {pos_batch_size_before_sampling}")
        print(f"New Samples Evaluated (BXI): {sample_batch_size}")
        print(f"\nNew Samples Pos/Neg Split: {torch.sum(~constraints_violated_mask)/sample_batch_size*100:.2f} / {torch.sum(constraints_violated_mask)/sample_batch_size*100:.2f}")
        print(f"New Pos Batchsize (Test & Train): {pos_var_data.shape[0]}")
        print(f"New Neg Batchsize (Test & Train): {neg_var_data.shape[0]}")
        print(f"\nNegative Data Constraint Violations Statistics")
        print(f"  C_lift_tol: {torch.sum(C_lift_tol_sample > 1e-4)}\t\t({torch.sum(C_lift_tol_sample > 1e-4) / torch.sum(constraints_violated_mask)*100:.2f}%)")
        print(f"  C_wx_tol: {torch.sum(C_wx_tol_sample > 1e-4)}\t\t({torch.sum(C_wx_tol_sample > 1e-4) / torch.sum(constraints_violated_mask)*100:.2f}%)")
        print(f"  C_di_tol: {torch.sum(C_di_tol_sample > 1e-4)}\t\t({torch.sum(C_di_tol_sample > 1e-4) / torch.sum(constraints_violated_mask)*100:.2f}%)")
        print(f"  C_box_pl: {torch.sum(C_box_pl_sample > 1e-4)}\t\t({torch.sum(C_box_pl_sample > 1e-4) / torch.sum(constraints_violated_mask)*100:.2f}%)")
        print(f"  C_bb: {torch.sum(C_bb_sample > 1e-4)}\t\t({torch.sum(C_bb_sample > 1e-4) / torch.sum(constraints_violated_mask)*100:.2f}%)")
        print(f"\nOverall Pos/Neg Split: {pos_var_data.shape[0] / (pos_var_data.shape[0] + neg_var_data.shape[0])*100:.2f} / {neg_var_data.shape[0] / (pos_var_data.shape[0] + neg_var_data.shape[0])*100:.2f}")
        print(f"-----------------------------------------------------------\n")

    else:
        print(f"Loaded {pos_var_data.shape[0]} positive samples (no augmentation)\n")

    return data_dict



# ---------------------------------------------------------------------------
#           Make Equally Sized Batches From Data During Training 
# ---------------------------------------------------------------------------

class BatchLoader:

    def __init__(self, data_dict: dict, batch_size: int):

        self.data_dict = data_dict
        self.batch_size = batch_size
        
        # Check if we have at least one positive sample in both train and test sets
        pos_train_len = data_dict["pos_var_train"].shape[0]
        pos_test_len = data_dict["pos_var_test"].shape[0]
        
        if pos_train_len == 0:
            raise ValueError("No positive samples in training set. At least one positive sample is required.")
        
        if pos_test_len == 0:
            raise ValueError("No positive samples in test set. At least one positive sample is required.")
        
        max_data_length_train = max(pos_train_len, data_dict["neg_var_train"].shape[0] if data_dict["neg_var_train"] is not None else 0)
        max_data_length_test = max(pos_test_len, data_dict["neg_var_test"].shape[0] if data_dict["neg_var_test"] is not None else 0)

        assert max_data_length_train >= batch_size and max_data_length_test >= batch_size, f"Batch size ({batch_size}) is smaller than test ({max_data_length_test}) or train ({max_data_length_train}) dataset"
        
        self.num_batches_train =  -(-max_data_length_train // batch_size)   # ceiling division --> round up to nearest integer
        self.num_batches_test =  -(-max_data_length_test // batch_size)     # ceiling division --> round up to nearest integer
    
        self.pos_start_indices = {"train": 0, "test": 0}
        self.neg_start_indices = {"train": 0, "test": 0}

    def getBatch(self, b: int, mode: str):

        # input: batch index, mode (train or test)

        # output: batch data of equal length (dim=1) for var and cond, positive and negative, for given mode

        assert mode in ["train", "test"], "Mode must be either 'train' or 'test'"

        negative_exists = self.data_dict[f"neg_var_{mode}"] is not None

        pos_len = self.data_dict[f"pos_var_{mode}"].shape[0]
        neg_len = self.data_dict[f"neg_var_{mode}"].shape[0] if negative_exists else 0
        
        # Check if we have any data at all
        if pos_len == 0 and (not negative_exists or neg_len == 0):
            raise ValueError(f"No data available for mode '{mode}'. Both positive and negative datasets are empty.")
        
        # Check if positive dataset is empty but negative exists
        if pos_len == 0 and negative_exists and neg_len > 0:
            raise ValueError(f"Positive dataset for mode '{mode}' is empty but negative dataset has {neg_len} samples. At least one positive sample is required.")
        
        # --- normalize start indices to be within bounds ---
        if pos_len > 0:
            self.pos_start_indices[mode] %= pos_len
        if negative_exists and neg_len > 0:
            self.neg_start_indices[mode] %= neg_len

        if negative_exists:
            pos_is_longer = pos_len > neg_len
        else:
            pos_is_longer = True

        if pos_is_longer:
            # Positive data is longer, so it dictates the batch size for the last batch.
            end_index_longer = self.pos_start_indices[mode] + self.batch_size
            if end_index_longer <= pos_len:
                pos_indices = torch.arange(self.pos_start_indices[mode], end_index_longer)
                self.pos_start_indices[mode] = end_index_longer
            else:
                pos_indices = torch.arange(self.pos_start_indices[mode], pos_len)
                self.pos_start_indices[mode] = 0
            
            current_batch_size = pos_indices.shape[0]

            if negative_exists:
                # Negative data is shorter and needs to wrap.
                end_index_shorter = self.neg_start_indices[mode] + current_batch_size
                if end_index_shorter <= neg_len:
                    neg_indices = torch.arange(self.neg_start_indices[mode], end_index_shorter)
                    self.neg_start_indices[mode] = end_index_shorter
                else:
                    indices_remaining = torch.arange(self.neg_start_indices[mode], neg_len)
                    num_wrap = end_index_shorter - neg_len
                    # Ensure we don't divide by zero
                    if neg_len == 0:
                        raise ValueError(f"Cannot wrap indices: negative dataset for mode '{mode}' has zero length.")
                    wrap_indices = torch.arange(num_wrap) % neg_len
                    neg_indices = torch.cat([indices_remaining, wrap_indices])
                    self.neg_start_indices[mode] = num_wrap % neg_len
            else:
                neg_indices = torch.tensor([])
        else:
            # Negative data is longer or equal, so it dictates the batch size.
            end_index_longer = self.neg_start_indices[mode] + self.batch_size
            if end_index_longer <= neg_len:
                neg_indices = torch.arange(self.neg_start_indices[mode], end_index_longer)
                self.neg_start_indices[mode] = end_index_longer
            else:
                neg_indices = torch.arange(self.neg_start_indices[mode], neg_len)
                self.neg_start_indices[mode] = 0
            
            current_batch_size = neg_indices.shape[0]

            # Positive data is shorter and needs to wrap.
            end_index_shorter = self.pos_start_indices[mode] + current_batch_size
            if end_index_shorter <= pos_len:
                pos_indices = torch.arange(self.pos_start_indices[mode], end_index_shorter)
                self.pos_start_indices[mode] = end_index_shorter
            else:
                indices_remaining = torch.arange(self.pos_start_indices[mode], pos_len)
                num_wrap = end_index_shorter - pos_len
                # Ensure we don't divide by zero
                if pos_len == 0:
                    raise ValueError(f"Cannot wrap indices: positive dataset for mode '{mode}' has zero length.")
                wrap_indices = torch.arange(num_wrap) % pos_len
                pos_indices = torch.cat([indices_remaining, wrap_indices])
                self.pos_start_indices[mode] = num_wrap % pos_len

        if negative_exists:
            assert pos_indices.shape[0] == neg_indices.shape[0], f"Batch size of negative and positive data must match, but are {pos_indices.shape[0]} and {neg_indices.shape[0]}"

        batch_data = {
            f"pos_var": self.data_dict[f"pos_var_{mode}"][pos_indices],
            f"pos_cond": self.data_dict[f"pos_cond_{mode}"][pos_indices],
            f"neg_var": self.data_dict[f"neg_var_{mode}"][neg_indices] if negative_exists else torch.tensor([]),
            f"neg_cond": self.data_dict[f"neg_cond_{mode}"][neg_indices] if negative_exists else torch.tensor([]),
        }
        
        return batch_data
    
    def Reset(self):
        
        self.pos_start_indices = {"train": 0, "test": 0}
        self.neg_start_indices = {"train": 0, "test": 0}




# ----- Test for Getting Data -----

if __name__ == "__main__":

    if True:

        data_dict = getData(alm_group = "case-1b v2", 
                            data_percentage = 100.0, 
                            subsampling_mode = None, 
                            augment_data = True, 
                            case_name="case_1_b", 
                            seed = 42, 
                            device = "cpu",
                            noise_scale = 1e-2,                 
                            sample_batch_size_factor = 2, 
                            max_chunk_size = 1024)               # break forward pass into chunks (memory!)    
        

        # noise_scale: How far off optimized data we sample new points. For generating more negative data: 
        # Normal dist on top of positive data --> more noise scale == higher change for negative, but might be further off the constraint boundary!
        
        # sample_batch_size_factor: How much data (N x original optimized data points) we sample for negative data generation. 
        # For generating more negative data: Repeat positive data by this factor --> more samples == more negative data and additional positive samples


        batchloader = BatchLoader(data_dict, batch_size = 5)

        for b in range(batchloader.num_batches_train):
            batch = batchloader.getBatch(b, "train")
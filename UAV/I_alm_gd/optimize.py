import torch
import numpy as np
import sys
import os
from tqdm import tqdm
from datetime import datetime
import warnings
import wandb
import argparse
import random
from types import SimpleNamespace

# Warning flags to prevent repetitive warnings
_warning_flags = {
    'variables_out_of_bounds': False
}


def _parse_args():
    parser = argparse.ArgumentParser(description="Optimize Aircraft Design")
    parser.add_argument('--case-name', type=str, default='case_1_b', help='Optimization case name')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--max-epochs', type=int, default=8000, help='Maximum number of optimization epochs')
    parser.add_argument('--wandb-group', type=str, default=None, help='Weights & Biases group name for grouping runs')
    parser.add_argument('--wing2-lift-fixed', action='store_true', help='Fix wing2 lift requirement to 1/5th of wing1 lift requirement')
    parser.add_argument('--batchsize', type=int, default=5, help='Batch size for optimization')
    parser.add_argument('--init-sampling', type=str, choices=['random_uniform', 'sobol'], default='sobol',
                    help='Initialization sampling strategy for optimization variables')
    parser.add_argument('--wandb-dir', type=str, default=None, help='Directory for wandb logs')
    parser.add_argument('--lr_primal', type=float, default=2e-3, help='Learning rate for primal variables')
    parser.add_argument('--lr-decay', type=float, default=0.99, help='Exponential decay factor applied each epoch to the primal LR (0<factor<=1)')
    parser.add_argument('--gamma', type=float, default=1e-2, help='Gamma for Lagrange multipliers (= Dual learning rate)')
    parser.add_argument('--c_cap', type=float, default=2.0, help='Smooth clipping cap for ALM constraint signals (tanh limit)')
    parser.add_argument('--grad-clip', type=float, default=-1, help='Max gradient norm for clipping; set <= 0 to disable')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--no-use-wandb', dest='use_wandb', action='store_false', help='Do not use Weights & Biases for logging')
    parser.add_argument('--profile-flops', action='store_true', help='Enable windowed FLOP profiling')
    parser.add_argument('--profile-start-epoch', type=int, default=100, help='Epoch to start FLOP profiling')
    parser.add_argument('--profile-duration', type=int, default=5, help='Number of epochs to profile for FLOPs --> Extrapolate to overall epochs')
    parser.add_argument('--patience', type=int, default=40, help='Number of epochs to wait for improvement before stopping')
    parser.add_argument('--min-delta', type=float, default=0.05, help='Stop if objective improvement over patience window is less than this value')
    parser.add_argument('--constraint-tol', type=float, default=1e-4, help='Tolerance for constraint satisfaction')
    parser.add_argument('--disable-grad-logging', action='store_true', help='Disable expensive gradient logging (enabled by default).')
    parser.set_defaults(use_wandb=True)
    return parser


# Add project root to path for UAV imports
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.fuselage_model.fuselage_ae import LATENT_DIM as fuselage_latent_dim
from UAV.subsystems.wing_model.wing_generator import Z_WING_DIM as wing_latent_dim
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims, lift_req_lims
from UAV.utils.set_seed import set_seed
from UAV.subsystems.internals_model.autoregressive_generator import latent_dim as internals_latent_dim, volume_limits as internals_box_volume_limits
from UAV.utils.saveutils import save_results
from UAV.opti_params import (
    get_opti_case,
    interface1_params_dim,
    interface2_params_dim,
    cargo_mass_lim,
    fuselage_latent_scale,
    wing_latent_scale,
    internals_latent_scale,
    coordination_latent_scale,
    internals_n_boxes,
)
from UAV.I_alm_gd.optimization_plots import plot_optim_history
from UAV.I_alm_gd.lagrange import simple_lagrange, adaptive_lagrange, adaptive_augmented_lagrange, adam_adaptive_augmented_lagrange, create_primal_optimizer
from UAV.subsystems.forward.forward import forward, load_models_and_data
from torch.profiler import profile, ProfilerActivity

# ------------------------------------------------------------
#              Load Optiminization Case Parameters
# ------------------------------------------------------------


def get_constant_vars(batch_size, device, training_condition, cargo_mass_const, V_const, alt_const, volume_requirements_const, seed=None):
    # Use a deterministic seed if provided
    if seed is not None:
        # Save current random state
        rng_state = np.random.get_state()
        # Set temporary seed for this sampling
        np.random.seed(seed)
    
    # Initialize constant_vars
    if training_condition == "full_range":
        constant_vars = {
            "cargo_mass_samples": torch.tensor(np.random.uniform(cargo_mass_lim[0], cargo_mass_lim[1], size=(batch_size)), dtype=torch.float32, device=device),
            "V_samples": torch.tensor(np.random.uniform(V_lims[0], V_lims[1] * 0.2 + V_lims[0] * 0.8, size=(batch_size)), dtype=torch.float32, device=device),
            "alt_samples": torch.tensor(np.random.uniform(alt_lims[0], alt_lims[1], size=(batch_size)), dtype=torch.float32, device=device),
            "cargo_vols_samples": torch.tensor(np.random.uniform(internals_box_volume_limits[0], internals_box_volume_limits[1], size=(batch_size, internals_n_boxes)), dtype=torch.float32, device=device),
        }
    elif training_condition == "fixed_except_vol":
        constant_vars = {
            "cargo_mass_samples": torch.full((batch_size,), cargo_mass_const, device=device, dtype=torch.float32),
            "V_samples": torch.full((batch_size,), V_const, device=device, dtype=torch.float32),
            "alt_samples": torch.full((batch_size,), alt_const, device=device, dtype=torch.float32),
            "cargo_vols_samples": torch.tensor(np.random.uniform(internals_box_volume_limits[0], internals_box_volume_limits[1], size=(batch_size, internals_n_boxes)), dtype=torch.float32, device=device),
        }
    else:  # training_condition == "fixed"
        constant_vars = {
            "cargo_mass_samples": torch.full((batch_size,), cargo_mass_const, device=device, dtype=torch.float32),
            "V_samples": torch.full((batch_size,), V_const, device=device, dtype=torch.float32),
            "alt_samples": torch.full((batch_size,), alt_const, device=device, dtype=torch.float32),
            "cargo_vols_samples": volume_requirements_const.unsqueeze(0).expand(batch_size, -1).to(device, dtype=torch.float32),
        }
        
    # Restore random state if seed was provided
    if seed is not None:
        np.random.set_state(rng_state)
    
    return constant_vars

def denormalize_vars(normalized_vars, batch_size, device, config):
    """[-1,1] -> physical scales."""
    actual_vars = {}
    
    # Latent variables: already have their scales defined
    actual_vars['z_w1'] = normalized_vars['z_w1'] * wing_latent_scale
    actual_vars['z_w2'] = normalized_vars['z_w2'] * wing_latent_scale 
    actual_vars['z_F'] = normalized_vars['z_F'] * fuselage_latent_scale
    actual_vars['z_I'] = normalized_vars['z_I'] * internals_latent_scale
    
    # Clip latent variables to ensure they stay within [-3.5, 3.5]
    actual_vars['z_w1'] = torch.clamp(actual_vars['z_w1'], -3.5, 3.5)
    actual_vars['z_w2'] = torch.clamp(actual_vars['z_w2'], -3.5, 3.5)
    actual_vars['z_F'] = torch.clamp(actual_vars['z_F'], -3.5, 3.5)
    actual_vars['z_I'] = torch.clamp(actual_vars['z_I'], -3.5, 3.5)
    
    # Lift requirements: convert from [-1, 1] to [lift_req_lims[0], lift_req_lims[1]]
    lift_req_scale = (lift_req_lims[1] - lift_req_lims[0]) / 2  # scale factor
    lift_req_shift = (lift_req_lims[1] + lift_req_lims[0]) / 2  # shift factor
    actual_vars['l1_req'] = normalized_vars['l1_req'] * lift_req_scale + lift_req_shift
    
    # Handle wing2 lift requirement based on flag
    if config.wing2_lift_fixed:
        actual_vars['l2_req'] = actual_vars['l1_req'] / 5  # Fixed to 1/5th of wing1
    else:
        actual_vars['l2_req'] = normalized_vars['l2_req'] * lift_req_scale + lift_req_shift
    
    # Placement variables: convert from [-1, 1] to [-10, 10]
    placement_scale = 10.0
    actual_vars['pl_w1'] = normalized_vars['pl_w1'] * placement_scale
    actual_vars['pl_w2'] = normalized_vars['pl_w2'] * placement_scale
    actual_vars['pl_I'] = normalized_vars['pl_I'] * placement_scale
    
    return actual_vars

def optimize(method, lr_primal, gamma, lr_decay, max_epochs, batch_size, device_name, config, constant_vars_data, λ_mass, λ_drag):
    # Ensure deterministic behavior
    set_seed(config.seed)
    
    device = torch.device(device_name)
    print(f"Using device: {device}")
    
    # ---- Load Models and Data ----
    wing_generator_model, fuselage_generator_model, internals_generator_model, norm_params_fuselage, airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch = load_models_and_data(device)
    
    history = {
        "L": [],
        "constraints": [],
        "lambdas": [],
        "objectives": [],  # Track combined objective
        "mass_objectives": [],  # Track mass objective separately
        "drag_objectives": [],  # Track drag objective separately
        "grad_norm": [],
        "C_lift_grad_l1": [],
        "C_lift_grad_l2": [],
        "C_lift_grad_z_w1": [],
        "C_lift_grad_z_w2": [],
        "C_lift_grad_z_F": [],
        "C_lift_grad_z_I": [],
        "O_mass_grad_z_w1": [],  # Add mass objective gradients
        "O_mass_grad_z_w2": [],
        "O_mass_grad_z_F": [],
        "O_mass_grad_z_I": [],
        "O_drag_grad_z_w1": [],  # Add drag objective gradients
        "O_drag_grad_z_w2": [],
        "O_drag_grad_z_F": [],
        "O_drag_grad_z_I": [],
        "z_w1": [],
        "z_w2": [],
        "l1_req": [],
        "l2_req": [],
    }
        
    # ---- Draw Initial Latent Codes ----
    # All optimization variables are initialized in the range [-1, 1] for consistent gradients

    def sample_init(shape_last_dim: int, batch: int, seed_offset: int = 0):
        """Sample in [-1, 1] with the configured method, reproducibly using config.seed."""
        # Save current random state
        rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        np_state = np.random.get_state()
        
        # Set temporary seed for this specific sampling
        temp_seed = int(config.seed) + int(seed_offset)
        torch.manual_seed(temp_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(temp_seed)
        np.random.seed(temp_seed)
        
        if config.init_sampling == 'random_uniform':
            samples01 = torch.rand(batch, shape_last_dim, device=device)
        else:  # sobol
            engine = torch.quasirandom.SobolEngine(dimension=shape_last_dim, scramble=True, seed=temp_seed)
            samples01 = engine.draw(n=batch).to(device)
        
        # Restore random state
        torch.set_rng_state(rng_state)
        if torch.cuda.is_available() and cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state)
        np.random.set_state(np_state)
        
        return samples01 * 2.0 - 1.0

    optim_vars = {
        'z_w1': sample_init(wing_latent_dim, batch_size, seed_offset=1).requires_grad_(True),
        'z_w2': sample_init(wing_latent_dim, batch_size, seed_offset=2).requires_grad_(True),
        'z_F': sample_init(fuselage_latent_dim, batch_size, seed_offset=3).requires_grad_(True),
        'z_I': sample_init(internals_latent_dim, batch_size, seed_offset=4).requires_grad_(True),
        'l1_req': sample_init(1, batch_size, seed_offset=5).squeeze(1).requires_grad_(True),  # normalized to [-1, 1]
        'pl_w1': torch.zeros(batch_size, 2, device=device, requires_grad=True),
        'pl_w2': torch.zeros(batch_size, 4, device=device, requires_grad=True),
        'pl_I': torch.zeros(batch_size, 3, device=device, requires_grad=True)
    }
    
    # Add l2_req only if not using fixed wing2 lift requirement
    if not config.wing2_lift_fixed:
        optim_vars['l2_req'] = sample_init(1, batch_size, seed_offset=6).squeeze(1).requires_grad_(True)  # normalized to [-1, 1]

    # ---- Initialize Lagrange Multipliers ----
    n_constraints = 5 # C_lift, C_box_pl, C_bb, C_wx, C_di
    lambdas = torch.zeros(batch_size, n_constraints, device=device)
    v = torch.zeros(batch_size, n_constraints, device=device)
    mu = torch.ones(batch_size, n_constraints, device=device) * 1e-1
    
    # ---- Create Adam optimizer if using Adam method ----
    adam_optimizer = None
    if method == "lagrange-adam":
        adam_optimizer = create_primal_optimizer(optim_vars, lr=lr_primal)

    # Initialize variables for autostopping criteria
    objective_window = []

    prof = None
    gflops_per_epoch = 0
    pbar = tqdm(range(max_epochs), ncols=120)
    for epoch in pbar:

        if config.profile_flops and epoch == config.profile_start_epoch:
            print(f"\nStarting profiler at epoch {epoch} for {config.profile_duration} epochs...")
            profiler_activities = [ProfilerActivity.CPU]
            if torch.cuda.is_available():
                profiler_activities.append(ProfilerActivity.CUDA)
            
            prof = profile(
                activities=profiler_activities, 
                with_flops=True,
                record_shapes=False,
                with_stack=False,
                with_modules=False,
                profile_memory=False
            )
            prof.__enter__()

        # ---- Clip Optim Variables ----

        # ensure the y-position of the internals is 0 and clip all normalized variables to [-1, 1]
        with torch.no_grad():
            optim_vars['pl_I'][:, 1] = 0  # keep y-position of internals at 0
            
            # Check bounds and clip all optimization variables to [-1, 1]
            out_of_bounds_vars = []
            for var_name, var_tensor in optim_vars.items():
                if torch.any(var_tensor > 1) or torch.any(var_tensor < -1):
                    out_of_bounds_vars.append(var_name)
                var_tensor.clamp_(-1, 1)
            
            if out_of_bounds_vars:
                if not _warning_flags['variables_out_of_bounds']:
                    warnings.warn(f"Variables out of bounds (clipped): {out_of_bounds_vars}")
                    _warning_flags['variables_out_of_bounds'] = True

        # ---- Convert normalized variables to actual scales ----
        actual_vars = denormalize_vars(optim_vars, batch_size, device, config)

        # ---- Get Constant Variables ----
        # Use a deterministic seed derived from the main seed and current epoch
        constant_vars_seed = int(config.seed) * 10000 + epoch
        constant_vars = get_constant_vars(batch_size, device, *constant_vars_data, seed=constant_vars_seed)

        # ---- Compute Performance Objectives and Constraints ----
        # (inference on the subsystem generative models)
        O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol = forward(batch_size,
                                                             actual_vars['z_w1'], actual_vars['z_w2'], actual_vars['z_F'], actual_vars['z_I'],
                                                             constant_vars['cargo_mass_samples'], constant_vars['V_samples'], constant_vars['alt_samples'], constant_vars['cargo_vols_samples'], 
                                                             actual_vars['l1_req'], actual_vars['l2_req'], actual_vars['pl_w1'], actual_vars['pl_w2'], actual_vars['pl_I'],
                                                             wing_generator_model, fuselage_generator_model, internals_generator_model, 
                                                             norm_params_fuselage['std'], norm_params_fuselage['mean'],
                                                             airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                                                             mode='optimize')

        if not config.disable_grad_logging:
            # ---- Log Gradients of C_lift_tol ----
            # Prepare inputs for gradient computation based on whether wing2_lift_fixed is enabled
            grad_inputs = [optim_vars['l1_req']]
            if not config.wing2_lift_fixed:
                grad_inputs.append(optim_vars['l2_req'])
                
            C_lift_tol_grad = torch.autograd.grad(
                outputs=C_lift.sum(),
                inputs=grad_inputs,  # Use normalized variables for gradient computation
                retain_graph=True,
                allow_unused=True
            )
            
            # Compute gradients of C_lift_tol with respect to all latent variables
            C_lift_tol_grad_latent = torch.autograd.grad(
                outputs=C_lift.sum(),
                inputs=[optim_vars['z_w1'], optim_vars['z_w2'], optim_vars['z_F'], optim_vars['z_I']],  # Use normalized variables
                retain_graph=True,
                allow_unused=True
            )
            
            # Compute gradients of O_mass with respect to all latent variables
            O_mass_grad_latent = torch.autograd.grad(
                outputs=O_mass.sum(),
                inputs=[optim_vars['z_w1'], optim_vars['z_w2'], optim_vars['z_F'], optim_vars['z_I']],  # Use normalized variables
                retain_graph=True,
                allow_unused=True
            )
            
            # Compute gradients of O_drag with respect to all latent variables
            O_drag_grad_latent = torch.autograd.grad(
                outputs=O_drag.sum(),
                inputs=[optim_vars['z_w1'], optim_vars['z_w2'], optim_vars['z_F'], optim_vars['z_I']],  # Use normalized variables
                retain_graph=True,
                allow_unused=True
            )
            
            with torch.no_grad():
                # Store gradient magnitudes for lift requirements
                if C_lift_tol_grad[0] is not None:
                    grad_mag_l1 = torch.norm(C_lift_tol_grad[0], dim=0)  # L2 norm across batch
                    history["C_lift_grad_l1"].append(grad_mag_l1.detach().cpu().numpy())
                else:
                    history["C_lift_grad_l1"].append(np.zeros((batch_size,)))
                    
                # Handle l2_req gradient differently based on wing2_lift_fixed flag
                if not config.wing2_lift_fixed:
                    if len(C_lift_tol_grad) > 1 and C_lift_tol_grad[1] is not None:
                        grad_mag_l2 = torch.norm(C_lift_tol_grad[1], dim=0)  # L2 norm across batch
                        history["C_lift_grad_l2"].append(grad_mag_l2.detach().cpu().numpy())
                    else:
                        history["C_lift_grad_l2"].append(np.zeros((batch_size,)))
                else:
                    # When wing2 lift is fixed, there's no gradient to compute
                    history["C_lift_grad_l2"].append(np.zeros((batch_size,)))
                
                # Store gradient magnitudes for C_lift latent variables
                if C_lift_tol_grad_latent[0] is not None:
                    grad_mag_z_w1 = torch.norm(C_lift_tol_grad_latent[0], dim=1)  # L2 norm across latent dimensions
                    history["C_lift_grad_z_w1"].append(grad_mag_z_w1.detach().cpu().numpy())
                else:
                    history["C_lift_grad_z_w1"].append(np.zeros((batch_size,)))
                if C_lift_tol_grad_latent[1] is not None:
                    grad_mag_z_w2 = torch.norm(C_lift_tol_grad_latent[1], dim=1)  # L2 norm across latent dimensions
                    history["C_lift_grad_z_w2"].append(grad_mag_z_w2.detach().cpu().numpy())
                else:
                    history["C_lift_grad_z_w2"].append(np.zeros((batch_size,)))
                if C_lift_tol_grad_latent[2] is not None:
                    grad_mag_z_F = torch.norm(C_lift_tol_grad_latent[2], dim=1)  # L2 norm across latent dimensions
                    history["C_lift_grad_z_F"].append(grad_mag_z_F.detach().cpu().numpy())
                else:
                    history["C_lift_grad_z_F"].append(np.zeros((batch_size,)))
                if C_lift_tol_grad_latent[3] is not None:
                    grad_mag_z_I = torch.norm(C_lift_tol_grad_latent[3], dim=1)  # L2 norm across latent dimensions
                    history["C_lift_grad_z_I"].append(grad_mag_z_I.detach().cpu().numpy())
                else:
                    history["C_lift_grad_z_I"].append(np.zeros((batch_size,)))
                
                # Store gradient magnitudes for O_mass latent variables
                if O_mass_grad_latent[0] is not None:
                    grad_mag_z_w1 = torch.norm(O_mass_grad_latent[0], dim=1)  # L2 norm across latent dimensions
                    history["O_mass_grad_z_w1"].append(grad_mag_z_w1.detach().cpu().numpy())
                else:
                    history["O_mass_grad_z_w1"].append(np.zeros((batch_size,)))
                if O_mass_grad_latent[1] is not None:
                    grad_mag_z_w2 = torch.norm(O_mass_grad_latent[1], dim=1)  # L2 norm across latent dimensions
                    history["O_mass_grad_z_w2"].append(grad_mag_z_w2.detach().cpu().numpy())
                else:
                    history["O_mass_grad_z_w2"].append(np.zeros((batch_size,)))
                if O_mass_grad_latent[2] is not None:
                    grad_mag_z_F = torch.norm(O_mass_grad_latent[2], dim=1)  # L2 norm across latent dimensions
                    history["O_mass_grad_z_F"].append(grad_mag_z_F.detach().cpu().numpy())
                else:
                    history["O_mass_grad_z_F"].append(np.zeros((batch_size,)))
                if O_mass_grad_latent[3] is not None:
                    grad_mag_z_I = torch.norm(O_mass_grad_latent[3], dim=1)  # L2 norm across latent dimensions
                    history["O_mass_grad_z_I"].append(grad_mag_z_I.detach().cpu().numpy())
                else:
                    history["O_mass_grad_z_I"].append(np.zeros((batch_size,)))
                
                # Store gradient magnitudes for O_drag latent variables
                if O_drag_grad_latent[0] is not None:
                    grad_mag_z_w1 = torch.norm(O_drag_grad_latent[0], dim=1)  # L2 norm across latent dimensions
                    history["O_drag_grad_z_w1"].append(grad_mag_z_w1.detach().cpu().numpy())
                else:
                    history["O_drag_grad_z_w1"].append(np.zeros((batch_size,)))
                if O_drag_grad_latent[1] is not None:
                    grad_mag_z_w2 = torch.norm(O_drag_grad_latent[1], dim=1)  # L2 norm across latent dimensions
                    history["O_drag_grad_z_w2"].append(grad_mag_z_w2.detach().cpu().numpy())
                else:
                    history["O_drag_grad_z_w2"].append(np.zeros((batch_size,)))
                if O_drag_grad_latent[2] is not None:
                    grad_mag_z_F = torch.norm(O_drag_grad_latent[2], dim=1)  # L2 norm across latent dimensions
                    history["O_drag_grad_z_F"].append(grad_mag_z_F.detach().cpu().numpy())
                else:
                    history["O_drag_grad_z_F"].append(np.zeros((batch_size,)))
                if O_drag_grad_latent[3] is not None:
                    grad_mag_z_I = torch.norm(O_drag_grad_latent[3], dim=1)  # L2 norm across latent dimensions
                    history["O_drag_grad_z_I"].append(grad_mag_z_I.detach().cpu().numpy())
                else:
                    history["O_drag_grad_z_I"].append(np.zeros((batch_size,)))

        # Create combined objective. Constraint weights automatically from ALM
        # --> Note: C_lift_tol, C_wx_tol, C_di_tol are the toleranced equality constraints!
        O_combined = λ_mass * O_mass + λ_drag * O_drag                                          # [batch_size]
        objectives = O_combined.unsqueeze(1)                                                    # [batch_size, n_objectives], n_objectives = 1
        constraints = torch.stack([C_lift_tol, C_box_pl, C_bb, C_wx_tol, C_di_tol], dim=1)      # [batch_size, n_active_constraints]

        # ---- Optimizer Step ----

        # compute exponentially decayed learning rate for this epoch
        current_lr = lr_primal * (lr_decay ** epoch)
        if method == "lagrange-adam":
            for param_group in adam_optimizer.param_groups: 
                param_group['lr'] = current_lr

        if method == "lagrange-simple":

            optim_vars, L, grad_norm = simple_lagrange(batch_size, device,
                                current_lr,
                                optim_vars,
                                objectives, constraints,
                                grad_clip=config.grad_clip)
        
        elif method == "lagrange-adaptive":
            
            optim_vars, lambdas, L, grad_norm = adaptive_lagrange(
                optim_vars,
                lambdas,
                objectives,
                constraints,
                current_lr,
                gamma=config.gamma,
                c_cap=config.c_cap,
                grad_clip=config.grad_clip,
                )
            
        elif method == "lagrange-augmented":
            
            optim_vars, lambdas, v, mu, L, grad_norm = adaptive_augmented_lagrange(
                optim_vars,
                lambdas,
                v,
                mu,
                objectives,
                constraints,
                current_lr,
                gamma=config.gamma,
                c_cap=config.c_cap,
                grad_clip=config.grad_clip,
            )

        elif method == "lagrange-adam":
            
            optim_vars, lambdas, v, mu, L, grad_norm = adam_adaptive_augmented_lagrange(
                optim_vars,
                lambdas,
                v,
                mu,
                objectives,
                constraints,
                adam_optimizer,
                gamma=config.gamma,
                c_cap=config.c_cap,
                grad_clip=config.grad_clip,
            )


        # ---- Store L and constraint for plotting ----
        with torch.no_grad():
            history["L"].append(L.detach().cpu().numpy())
            history["constraints"].append(constraints.detach().cpu().numpy())
            history["lambdas"].append(lambdas.detach().cpu().numpy())
            history["objectives"].append(objectives.detach().cpu().numpy())  # Store combined objective
            history["mass_objectives"].append(O_mass.detach().cpu().numpy())  # Store mass objective separately
            history["drag_objectives"].append(O_drag.detach().cpu().numpy())  # Store drag objective separately
            history["grad_norm"].append(grad_norm)
            # Store actual (denormalized) values for plotting
            history["z_w1"].append(actual_vars['z_w1'].detach().cpu().numpy())
            history["z_w2"].append(actual_vars['z_w2'].detach().cpu().numpy())
            history["l1_req"].append(actual_vars['l1_req'].detach().cpu().numpy())
            history["l2_req"].append(actual_vars['l2_req'].detach().cpu().numpy())
        
        pbar.set_description(f"L: {history['L'][-1].mean():.3f} | C: {history['constraints'][-1].mean():.5f} | Mass: {history['mass_objectives'][-1].mean():.3f} | Drag: {history['drag_objectives'][-1].mean():.3f}")
        
        # ---- Autostopping Logic ----
        current_objective = objectives.mean().item()

        # Always track objective over the patience window
        objective_window.append(current_objective)
        if len(objective_window) > config.patience:
            objective_window.pop(0)

        relative_improvement_over_patience = float('nan')
        all_constraints_satisfied = torch.all(constraints <= config.constraint_tol).item()

        # Stop if objective hasn't improved and constraints are met at the current epoch
        if len(objective_window) == config.patience:
            old_objective = objective_window[0]
            # Use relative improvement to handle objectives of different scales
            relative_improvement_over_patience = (old_objective - current_objective) / (abs(old_objective) + 1e-9)
            
            if all_constraints_satisfied and (relative_improvement_over_patience < config.min_delta):
                print(f"\nEpoch {epoch}: Stopping early. Constraints satisfied and relative improvement over last {config.patience} epochs ({relative_improvement_over_patience:.4f}) is less than {config.min_delta}.")
                if config.use_wandb:
                    wandb.log({
                        "early_stopping": True,
                        "early_stopping_epoch": epoch,
                        "objective_final": current_objective,
                    })
                break

        if prof is not None and epoch == config.profile_start_epoch + config.profile_duration - 1:
            print(f"\nStopping profiler at epoch {epoch}...")
            prof.__exit__(None, None, None)
            
            key_averages = prof.key_averages()
            total_flops = 0
            for event in key_averages:
                if hasattr(event, 'flops') and event.flops is not None and event.flops > 0:
                    total_flops += event.flops
            
            gflops_in_window = total_flops / 1e9
            gflops_per_epoch = gflops_in_window / config.profile_duration

            print(f"GFLOPS in window: {gflops_in_window:.3f}")
            print(f"GFLOPS per epoch (avg): {gflops_per_epoch:.3f}")

            if config.use_wandb:
                wandb.log({
                    "gflops_in_window": gflops_in_window,
                    "gflops_per_epoch_avg": gflops_per_epoch,
                }, step=epoch)
            
            prof = None # de-activate

        if config.use_wandb and epoch % 10 == 0:
            log_dict = {
                "epoch": epoch,
                "L_mean": history['L'][-1].mean(),
                "constraints_mean": history['constraints'][-1].mean(),
                "mass_obj_mean": history['mass_objectives'][-1].mean(),
                "drag_obj_mean": history['drag_objectives'][-1].mean(),
                "grad_norm": float(history['grad_norm'][-1]),
                "C_lift_tol": history['constraints'][-1][:, 0].mean(),
                "C_box_pl": history['constraints'][-1][:, 1].mean(),
                "C_bb": history['constraints'][-1][:, 2].mean(),
                "C_wx_tol": history['constraints'][-1][:, 3].mean(),
                "C_di_tol": history['constraints'][-1][:, 4].mean(),
                "C_lift (non-toleranced)": C_lift.mean(),
                "C_wx (non-toleranced)": C_wx.mean(),
                "C_di (non-toleranced)": C_di.mean(),
                "lambda_lift": history['lambdas'][-1][:, 0].mean(),
                "lambda_box_pl": history['lambdas'][-1][:, 1].mean(),
                "lambda_bb": history['lambdas'][-1][:, 2].mean(),
                "lambda_wx": history['lambdas'][-1][:, 3].mean(),
                "lambda_di": history['lambdas'][-1][:, 4].mean(),
                "lr_primal": current_lr,
                "all_constraints_satisfied": all_constraints_satisfied,
                "relative_improvement_over_patience": relative_improvement_over_patience,
                "objective_window_len": len(objective_window)
            }
            
            wandb.log(log_dict, step=epoch)

    # ----- Create Save Dictionary ----
    final_actual_vars = denormalize_vars(optim_vars, batch_size, device, config)

    save_dict = {
        "optim_vars": final_actual_vars,
        "optim_vars_normalized": optim_vars,
        "constant_vars": constant_vars,
        "early_stopping": epoch < max_epochs - 1,  # True if we broke out of the loop early
        "early_stopping_epoch": epoch if epoch < max_epochs - 1 else None
    }
    
    return save_dict, history, epoch, gflops_per_epoch


def main(args):
    # Set all seeds for reproducibility
    set_seed(args.seed)

    case_name = args.case_name
    λ_mass, λ_drag, cargo_mass_const, volume_requirements_const, V_const, alt_const, training_condition = get_opti_case(case_name)

    config_dict = {
        "method": "lagrange-adam",
        "lr_primal": args.lr_primal,
        "gamma": args.gamma,
        "lr_decay": args.lr_decay,
        "max_epochs": args.max_epochs,
        "batch_size": args.batchsize,
        "seed": args.seed,
        "init_sampling": args.init_sampling,
        "grad_clip": args.grad_clip,
        "c_cap": args.c_cap,
        "λ_mass": λ_mass,
        "λ_drag": λ_drag,
        "case_name": args.case_name,
        "wing2_lift_fixed": args.wing2_lift_fixed,
        "alt_const": alt_const,
        "cargo_mass_const": cargo_mass_const,
        "volume_requirements_const": volume_requirements_const,
        "V_const": V_const,
        "profile_flops": args.profile_flops,
        "profile_start_epoch": args.profile_start_epoch,
        "profile_duration": args.profile_duration,
        "use_wandb": args.use_wandb,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "constraint_tol": args.constraint_tol,
        "disable_grad_logging": args.disable_grad_logging,
    }

    if config_dict["use_wandb"]:
        wandb.init(
            project="I_ALM_GD",
            entity=os.getenv("WANDB_ENTITY"),
            group=args.wandb_group,
            dir=args.wandb_dir,
            config=config_dict
        )
        config = wandb.config
    else:
        print("WANDB is disabled for this run.")
        config = SimpleNamespace(**config_dict)

    if torch.cuda.is_available():
        device_name = "cuda"
    else:
        device_name = "cpu"
    
    constant_vars_data = (training_condition, cargo_mass_const, V_const, alt_const, volume_requirements_const)

    print("Running optimization...")
    save_dict, history, final_epoch, gflops_per_epoch = optimize(
        config.method,
        config.lr_primal,
        config.gamma,
        config.lr_decay,
        config.max_epochs,
        config.batch_size,
        device_name,
        config,
        constant_vars_data,
        λ_mass,
        λ_drag
    )
    
    # ----- Save Optimized Variables ----
    save_dir = os.path.join(os.path.dirname(__file__), "runs")
    
    # ---- Plot Optimization History ---- 
    plot_fig = plot_optim_history(history)

    # Create the final save dictionary
    requirements = {
        'cargo_mass_lim': cargo_mass_lim,
        'V_lims': V_lims,
        'alt_lims': alt_lims,
        'internals_box_volume_limits': internals_box_volume_limits
    }
    # Use a fixed seed for the final constant vars to ensure reproducibility
    final_constant_vars_seed = int(config.seed) * 10000 + 9999  # Use a consistent seed for the final vars
    final_save_dict = {
        'optim_vars': save_dict['optim_vars'],
        'constant_vars': get_constant_vars(config.batch_size, device_name, *constant_vars_data, seed=final_constant_vars_seed),
        'requirements': requirements,
        'seed': config.seed  # Store the seed used for this run
    }
    
    save_path = save_results(
        final_save_dict,
        method=config.method,
        epochs=config.max_epochs,
        save_dir=save_dir
    )

    if config_dict["use_wandb"]:
        actual_iterations = final_epoch + 1  # +1 because epoch is 0-indexed
        
        log_data = {
            "optimization_history": wandb.Image(plot_fig),
            "final_epoch": final_epoch,
            "actual_iterations": actual_iterations,
            "max_iterations": config.max_epochs,
            "iterations_saved": config.max_epochs - actual_iterations if save_dict.get('early_stopping', False) else 0,
            "early_stopping": save_dict.get('early_stopping', False),
            "early_stopping_epoch": save_dict.get('early_stopping_epoch', None),
        }
        
        # Log total GFLOPS if profiling was enabled
        if config.profile_flops and gflops_per_epoch > 0:
            total_gflops = gflops_per_epoch * actual_iterations
            gflops_per_sample = total_gflops / config.batch_size
            
            log_data["total_gflops"] = total_gflops
            log_data["gflops_per_sample"] = gflops_per_sample

            print(f"Total GFLOPS for run ({actual_iterations} iterations): {total_gflops:.3f}")
            print(f"GFLOPS per sample: {gflops_per_sample:.3f}")
        
        wandb.log(log_data)
        
        # save the model as an artifact
        artifact = wandb.Artifact('optimization_results', type='optimizer_output')
        artifact.add_file(save_path)
        wandb.log_artifact(artifact)
        wandb.finish()
    else:
        # no wandb, save plot locally
        plot_filename = os.path.basename(save_path).replace('.npz', '.png')
        plot_dir = os.path.join(os.path.dirname(__file__), "optim_plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, plot_filename)
        plot_fig.savefig(plot_path, dpi=300)
        print(f"Saved plot to {plot_path}")
        print(f"Saved results to {save_path}")

        final_constraints_values = history['constraints'][-1].mean(axis=0)
        final_constraints = {
            "C_lift_tol": final_constraints_values[0],
            "C_box_pl": final_constraints_values[1],
            "C_bb": final_constraints_values[2],
            "C_wx_tol": final_constraints_values[3],
            "C_di_tol": final_constraints_values[4],
        }
        final_optimality = {
            "O_mass": history['mass_objectives'][-1].mean(),
            "O_drag": history['drag_objectives'][-1].mean()
        }
        epochs = final_epoch + 1
        
        return final_constraints, final_optimality, epochs
    
if __name__ == "__main__":
    parser = _parse_args()
    args = parser.parse_args()
    main(args)
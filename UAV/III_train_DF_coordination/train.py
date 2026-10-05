#!/usr/bin/env python
import sys
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'    # enable CPU fallback for unimplemented MPS features
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # reduce memory fragmentation

import numpy as np
import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import argparse
import random
import math
import wandb
import itertools
import traceback
from types import SimpleNamespace

parser = argparse.ArgumentParser(description="Train Coordination Aircraft Model")
parser.add_argument('--case-name', type=str, default='case_1_b', help='Optimization case name')
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--wandb-group', type=str, default=None, help='Weights & Biases group name for grouping runs')
parser.add_argument('--sampling-mode', type=str, required=True, help='Sampling mode for coordination latent space', choices=['latin_hypercube', 'random_uniform', 'random_normal'])
parser.add_argument('--weights-mode', type=str, required=True, help='Weights mode for coordination latent space', choices=['manual', 'manual_constant', 'pooled_ALM', 'hypercube_ALM'])
parser.add_argument('--epochs', type=int, default=2500, help='Number of epochs to train for')
parser.add_argument('--wandb-dir', type=str, default=None, help='Directory for wandb logs')
parser.add_argument('--dpp-method', type=str, default='z_individual', choices=['z_individual', 'z', 'x', 'x_visual'], help='DPP method to use: z_individual (default), z, x, or x_visual')
parser.add_argument('--sigma-dpp', type=float, default=0.5, help='Sigma for DPP kernel')
parser.add_argument('--lambda-dpp', type=float, default=0.05, help='Weight for DPP loss')
parser.add_argument('--lambda-wing-dpp', type=float, default=0.05, help='Weight for wing DPP loss')
parser.add_argument('--lambda-fuselage-dpp', type=float, default=0.05, help='Weight for fuselage DPP loss')
parser.add_argument('--lambda-internals-dpp-start', type=float, default=0.1, help='Start weight for internals adjacency DPP loss (cosine annealed)')
parser.add_argument('--lambda-internals-dpp-end', type=float, default=0.1, help='End weight for internals adjacency DPP loss (cosine annealed)')
parser.add_argument('--lambda-performance', type=float, default=0.1, help='Weight for performance loss')
parser.add_argument('--lambda-mi', type=float, default=0.0, help='[DEPRECATED] Constant weight for mutual information loss (use start/end instead)')
parser.add_argument('--lambda-mi-start', type=float, default=0.0, help='Start weight for mutual information loss (cosine annealed)')
parser.add_argument('--lambda-mi-end', type=float, default=0.0, help='End weight for mutual information loss (cosine annealed)')
parser.add_argument('--batchsize', type=int, required=True, help='Batch size')
parser.add_argument('--video', action='store_true', help='Generate video after training')
parser.add_argument('--gridplot', action='store_true', help='Generate grid plot after training')
parser.add_argument('--no-fuselage-spectral-normalization', action='store_true', help='Use fuselage model without spectral normalization (fuselage_vae_noSN.pth)')
parser.add_argument('--dedicated-equality-constraint-optimizer', action='store_true', help='Use a dedicated optimizer for equality constraints (wing placement); if omitted, use a single optimizer for the coordination model')
parser.add_argument('--no-constraint-smoothing', action='store_true', help='Use ReLU instead of Huber loss for constraints')
parser.add_argument('--no-eq-constraint-tolerancing', action='store_true', help='Disable tolerances for equality constraints (lift, wx, di)')
parser.add_argument('--eq-tol-multiplier', type=float, default=1.0, help='Multiplier for equality constraint tolerances (wx, di1, di2, lift). >1 relaxes, <1 tightens.')  # SN_vs_tolerance_ablation experiment only
parser.add_argument('--zj-dim', type=int, default=2, help='Dimensionality of coordination latent z_C')
parser.add_argument('--alm-gamma', type=float, default=5e-3, help='Dual learning rate (growth rate of lagrangian weights)')
parser.add_argument('--alm-c-cap', type=float, default=5.0, help='Clipping value for ALM constraint signals')
parser.add_argument('--base-lr', type=float, default=1e-3, help='Base learning rate')
parser.add_argument('--grad-max-magnitude', type=float, default=2e1, help='Maximum gradient magnitude for clipping')
parser.add_argument('--exp-lr-decay', type=float, default=0.9985, help='Exponential learning rate decay factor')
parser.add_argument('--adequate-lift-weight', type=float, default=10, help='Weight for adequate lift constraint')
parser.add_argument('--alm-warmup-epochs', type=int, default=500, help='Number of warmup epochs for ALM')
parser.add_argument('--profile-flops', action='store_true', help='Enable windowed FLOP profiling')
parser.add_argument('--profile-start-epoch', type=int, default=100, help='Epoch to start FLOP profiling')
parser.add_argument('--profile-duration', type=int, default=5, help='Number of epochs to profile for FLOPs --> Extrapolate to overall epochs')
parser.add_argument('--evogrid', action='store_true', help='Generate evolution grid plots during training')
parser.add_argument('--evogrid-interval', type=int, default=None, help='Interval (in epochs) for generating evolution grid plots. If None, uses automatic exponential schedule (dense at start, sparse at end)')
parser.add_argument('--evogrid-nrows', type=int, default=4, help='Number of rows for evolution grid plots')
parser.add_argument('--evogrid-ncols', type=int, default=4, help='Number of columns for evolution grid plots')
parser.add_argument('--no-wandb', action='store_true', help='Disable Weights & Biases logging completely')
parser.add_argument('--output-dir', type=str, default=None, help='Directory to save output files (models, plots) when not using wandb')
parser.add_argument('--custom-init', action='store_true', help='Use custom initialization for coordination model weights')
parser.add_argument('--legacy-cargo-mass', action='store_true', help='Use old cargo mass range [10,200] kg (older runs)')
parser.add_argument('--legacy-box-placement', action='store_true', help='Use old absolute box placement margin 0.02m (older runs)')
parser.add_argument('--legacy-fuselage-norm-params', action='store_true', help='Use old fuselage SN normalization params (older runs, unseeded shuffle)')
args = parser.parse_args()

# ------------------------------------------------------------
#                Add Project Root to PATH
# ------------------------------------------------------------
# must come before the UAV imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# ------------------------------------------------------------
#                   Import Model & Device
# ------------------------------------------------------------
from UAV.III_train_DF_coordination.coordination_model import CoordinationModel, AuxiliaryModel, internals_box_volume_limits, internals_latent_dim, init_coordination_model
from UAV.opti_params import coordination_latent_scale, cargo_mass_lim, internals_n_boxes

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("\nUsing device:", device)

from UAV.geometry.fuselage import BatchFuselage
from UAV.geometry.aircraft import AircraftBatch
from UAV.geometry.mission import BatchMission
from UAV.geometry.bezwing import BatchBezWing
from UAV.geometry.internals import BatchInternals
from UAV.subsystems.wing_model.wing_generator import Ma_lims, Re_lims, chord_lims, span_lims, Cl_lims, V_lims, alt_lims
from UAV.subsystems.forward.forward import forward, load_models_and_data, get_DPP_loss
from UAV.opti_params import get_opti_case, equality_constraint_tol
from training_plots import plot_losses, plot_pareto_fronts, plot_latent_pairs, plot_activation_metrics, plot_hypercube_corner_evolution
from sample_and_weights import SamplerAndWeights
from plotting_and_analysis.generate_video import main as generate_video_main
from plotting_and_analysis.generate_grid_plot import main as generate_grid_plot_main, generate_evolution_grid_plot, compile_evogrid_video

# Apply equality constraint tolerance multiplier (scales wx, di1, di2, lift)
if args.eq_tol_multiplier != 1.0:
    for key in ('wx', 'di1', 'di2', 'lift'):
        equality_constraint_tol[key] *= args.eq_tol_multiplier
    print(f"Equality constraint tolerances scaled by {args.eq_tol_multiplier}x: "
          f"wx={equality_constraint_tol['wx']}, di1={equality_constraint_tol['di1']}, "
          f"di2={equality_constraint_tol['di2']}, lift={equality_constraint_tol['lift']}")

# Set all seeds for reproducibility
from UAV.utils.set_seed import set_seed
set_seed(args.seed)

# --- Function-change metrics on a fixed probe set ---
def _l2mean(a, b): 
    return (a.reshape(a.size(0), -1) - b.reshape(b.size(0), -1)).pow(2).sum(1).sqrt().mean().item()

def _cossim(a, b): 
    a = a.reshape(a.size(0), -1); b = b.reshape(b.size(0), -1)
    return torch.nn.functional.cosine_similarity(a, b).mean().item()

def make_probe_batch(device, batch=128):
    z_joint = torch.zeros(batch, args.zj_dim, device=device)  # fixed probe in center
    V = torch.full((batch,), V_const, device=device)
    alt = torch.full((batch,), alt_const, device=device)
    cargo_mass = torch.full((batch,), cargo_mass_const, device=device)
    internals_vol_req = volume_requirements_const.unsqueeze(0).expand(batch, -1).to(device)
    return z_joint, cargo_mass, internals_vol_req, V, alt

# ------------------------------------------------------------
#                   Scheduling Utilities
# ------------------------------------------------------------

def cosine_anneal_weight(epoch, total_anneal_epochs, start_weight, end_weight):

    # Clamp epoch to the annealing range [0, total_anneal_epochs]
    t = max(0, min(epoch, total_anneal_epochs))
    
    progress = t / total_anneal_epochs
    return end_weight + 0.5 * (start_weight - end_weight) * (1 + math.cos(math.pi * progress))


def generate_evogrid_schedule(total_epochs, start_interval=2, end_interval=100):
    """Evogrid frame epochs, dense at the start and sparse at the end (exponential spacing)."""
    epochs = [0]  # Always include epoch 0
    current_epoch = 0
    
    # Compute exponential growth factor
    # interval(progress) = start_interval * (end_interval/start_interval)^progress
    growth_factor = math.log(end_interval / start_interval)
    
    while current_epoch < total_epochs:
        progress = current_epoch / total_epochs
        
        # Compute current interval with exponential growth
        current_interval = int(start_interval * math.exp(growth_factor * progress))
        current_interval = max(start_interval, min(current_interval, end_interval))  # Clamp
        
        current_epoch += current_interval
        
        if current_epoch < total_epochs:
            epochs.append(current_epoch)
    
    # Always include the last epoch
    if epochs[-1] != total_epochs - 1:
        epochs.append(total_epochs - 1)
    
    return epochs


# ------------------------------------------------------------
#                   Load Pre-trained Models
# ------------------------------------------------------------

wing_generator, fuselage_VAE, internals_generator, norm_params_fuselage, airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch = load_models_and_data(device, use_no_sn_fuselage=args.no_fuselage_spectral_normalization, legacy_fuselage_norm_params=args.legacy_fuselage_norm_params)
fuselage_norm_mean = norm_params_fuselage['mean']
fuselage_norm_std = norm_params_fuselage['std']

# ------------------------------------------------------------
#              Load Optiminization Case Parameters
# ------------------------------------------------------------

case_name = args.case_name
λ_mass, λ_drag, cargo_mass_const, volume_requirements_const, V_const, alt_const, training_condition = get_opti_case(case_name)

# ------------------------------------------------------------
#                 Wandb + Training Hyperparameters
# ------------------------------------------------------------

if not args.no_wandb and not os.getenv("WANDB_API_KEY"):
    raise RuntimeError("set WANDB_API_KEY or pass --no-wandb")

use_wandb = bool(os.getenv("WANDB_API_KEY")) and not args.no_wandb

if use_wandb:
    wandb.init(
        project=os.getenv("WANDB_PROJECT", "III_Data_Free"),
        entity=os.getenv("WANDB_ENTITY"),
        group=args.wandb_group,
        dir=args.wandb_dir,
        config={
            "lr": args.base_lr,
            "alm/alpha": 0.9,           
            "alm/gamma": args.alm_gamma,           # dual learning rate (growth rate of lagrangian weights)
            "alm/c_cap": args.alm_c_cap,
            "alm/eps": 1e-8,
            "alm/warmup_epochs": args.alm_warmup_epochs,    
            "seed": args.seed,
            "batch_size":  args.batchsize,         # for hypercube ALM, batchsize must be n^4 since dim(z_joint) = 4. here: 6^4 = 1296
            "epochs": args.epochs,
            "sample_mode": args.sampling_mode,
            "weights_mode": args.weights_mode,
            "λ_adequate_lift": args.adequate_lift_weight,
            "λ_mi": args.lambda_mi,
            "λ_mi_start": args.lambda_mi_start,
            "λ_mi_end": args.lambda_mi_end,
            "λ_performance": args.lambda_performance,
            "λ_internals_DPP_start": args.lambda_internals_dpp_start,
            "λ_internals_DPP_end": args.lambda_internals_dpp_end,
            "λ_fuselage_DPP": args.lambda_fuselage_dpp,
            "λ_DPP": args.lambda_dpp,
            "λ_wing_DPP": args.lambda_wing_dpp,
            "σ_DPP": args.sigma_dpp,
            "dpp_method": args.dpp_method,
            "λ_mass": λ_mass,
            "λ_drag": λ_drag,
            "case_name": case_name,
            "training_condition": training_condition,
            "V_const": V_const if training_condition != "full_range" else None,
            "alt_const": alt_const if training_condition != "full_range" else None,
            "cargo_mass_const": cargo_mass_const if training_condition != "full_range" else None,
            "volume_requirements_const": volume_requirements_const if training_condition == "fixed" else None,
            "profile_flops": args.profile_flops,
            "profile_start_epoch": args.profile_start_epoch,
            "profile_duration": args.profile_duration,
            "grad_max_magnitude": args.grad_max_magnitude,
            "exp_lr_decay": args.exp_lr_decay,
            "no_fuselage_spectral_normalization": args.no_fuselage_spectral_normalization,
            "zj_dim": args.zj_dim,
            "dedicated_equality_constraint_optimizer": args.dedicated_equality_constraint_optimizer,
            "no_constraint_smoothing": args.no_constraint_smoothing,
            "no_eq_constraint_tolerancing": args.no_eq_constraint_tolerancing,
            "eq_tol_multiplier": args.eq_tol_multiplier,
        }
    )
    config = wandb.config
else:
    print("Weights & Biases logging disabled.")
    # Create a local config object that mimics wandb.config
    config_dict = vars(args).copy()
    config_dict.update({
        "lr": args.base_lr,
        "alm/alpha": 0.9,           
        "alm/gamma": args.alm_gamma,
        "alm/c_cap": args.alm_c_cap,
        "alm/eps": 1e-8,
        "alm/warmup_epochs": args.alm_warmup_epochs,    
        "batch_size":  args.batchsize,
        "sample_mode": args.sampling_mode,
        "weights_mode": args.weights_mode,
        "λ_adequate_lift": args.adequate_lift_weight,
        "λ_mi": args.lambda_mi,
        "λ_mi_start": args.lambda_mi_start,
        "λ_mi_end": args.lambda_mi_end,
        "λ_performance": args.lambda_performance,
        "λ_internals_DPP_start": args.lambda_internals_dpp_start,
        "λ_internals_DPP_end": args.lambda_internals_dpp_end,
        "λ_fuselage_DPP": args.lambda_fuselage_dpp,
        "λ_DPP": args.lambda_dpp,
        "λ_wing_DPP": args.lambda_wing_dpp,
        "σ_DPP": args.sigma_dpp,
        "dpp_method": args.dpp_method,
        "λ_mass": λ_mass,
        "λ_drag": λ_drag,
        "case_name": case_name,
        "training_condition": training_condition,
        "V_const": V_const if training_condition != "full_range" else None,
        "alt_const": alt_const if training_condition != "full_range" else None,
        "cargo_mass_const": cargo_mass_const if training_condition != "full_range" else None,
        "volume_requirements_const": volume_requirements_const if training_condition == "fixed" else None,
        "profile_flops": args.profile_flops,
        "profile_start_epoch": args.profile_start_epoch,
        "profile_duration": args.profile_duration,
        "grad_max_magnitude": args.grad_max_magnitude,
        "exp_lr_decay": args.exp_lr_decay,
        "no_fuselage_spectral_normalization": args.no_fuselage_spectral_normalization,
        "dedicated_equality_constraint_optimizer": args.dedicated_equality_constraint_optimizer,
        "no_constraint_smoothing": args.no_constraint_smoothing,
        "no_eq_constraint_tolerancing": args.no_eq_constraint_tolerancing,
    })
    config = SimpleNamespace(**config_dict)

batch_size = args.batchsize
epochs = args.epochs
sigma_DPP = args.sigma_dpp
dpp_method = args.dpp_method

# ------------------------------------------------------------
#                Main Training Function
# ------------------------------------------------------------

def train_aircraft_coordination_model():

    # torch.autograd.set_detect_anomaly(True)     # useful for debugging geometry layer

    coordination_model = CoordinationModel(zj_dim=args.zj_dim, device=device, legacy_cargo_mass=args.legacy_cargo_mass).to(device)
    
    if args.custom_init:
        print("Using custom initialization for coordination model weights...")
        coordination_model.apply(init_coordination_model)
    else:
        print("Using default PyTorch initialization for coordination model weights...")

    # Initialize Sampler and Weights Evolution
    SW = SamplerAndWeights(sample_mode=config.sample_mode,
                           weights_mode=config.weights_mode,
                           batchsize=batch_size, device=device, zj_dim=args.zj_dim,
                           coordination_latent_scale=coordination_latent_scale,
                           wandb_config=config,
                           legacy_cargo_mass=args.legacy_cargo_mass,
                           )

    # Division of joint model parameters into placement and main
    placement_params = list(coordination_model.interface1_generator.parameters()) + list(coordination_model.interface2_generator.parameters())
    main_params = [p for p in coordination_model.parameters() if not any(p is pp for pp in placement_params)]

    auxiliary_model = AuxiliaryModel(zj_dim=args.zj_dim, device=device).to(device)

    # Optimizers and schedulers depend on dedicated equality-constraint optimizer flag
    if args.dedicated_equality_constraint_optimizer:
        print("Training with dedicated equality-constraint optimizer...")
        opt_main  = torch.optim.AdamW(main_params,  lr=args.base_lr)
        opt_place = torch.optim.AdamW(placement_params, lr=args.base_lr)
        scheduler_main = torch.optim.lr_scheduler.ExponentialLR(opt_main, gamma=args.exp_lr_decay)
        scheduler_place = torch.optim.lr_scheduler.ExponentialLR(opt_place, gamma=args.exp_lr_decay)
    else:
        print("Training with single optimizer for entire joint model...")
        opt_main = torch.optim.AdamW(coordination_model.parameters(), lr=args.base_lr)
        scheduler_main = torch.optim.lr_scheduler.ExponentialLR(opt_main, gamma=args.exp_lr_decay)
        opt_place = None
        scheduler_place = None

    opt_aux = torch.optim.AdamW(auxiliary_model.parameters(), lr=args.base_lr)
    scheduler_aux = torch.optim.lr_scheduler.ExponentialLR(opt_aux, gamma=args.exp_lr_decay)
    
    if use_wandb:
        wandb.watch(coordination_model, log="all")
    
    # Set up activation tracking
    probe = make_probe_batch(device, batch=128)
    _prev = {}  # prev outputs per block

    # forward hook to capture main block activations
    _main_last = {"feat": None}
    def _main_hook(_m, _i, o): _main_last["feat"] = o.detach()
    coordination_model.coordination_model_main_block.register_forward_hook(_main_hook)

    prof = None
    gflops_per_epoch = 0

    history = {k: [] for k in (
        'loss', 'bb', 'wingxyz', 'dihedral',
        'wingxyz_nt', 'dihedral_nt', 'lift_nt',
        'lift', 'DPP', 'wing_DPP', 'fuselage_DPP', 'internals_DPP', 'mi_loss',
        'box_pl', 'performance',
        'λ_bb', 'λ_wingxyz', 'λ_dihedral', 'λ_box_pl', 'λ_DPP', 'λ_wing_DPP', 'λ_fuselage_DPP', 'λ_internals_DPP', 'λ_mi', 'λ_lift', 'λ_performance',
        'lr'
    )}
    pareto_front_history = []
    gradient_norm_history = []
    activation_metrics_history = []
    o_mass_history = []  # for hypercube corner analysis
    c_box_pl_history = []
    c_lift_history = []
    corner_grad_o_mass_history = []  # Per-corner grad norms of O_mass (raw)
    corner_grad_c_box_pl_history = []  # Per-corner grad norms of C_box_pl (raw)
    corner_grad_c_lift_history = []  # Per-corner grad norms of C_lift_tol (raw)
    corner_grad_o_mass_weighted_history = []  # Per-corner grad norms of λ * O_mass (weighted)
    corner_grad_c_box_pl_weighted_history = []  # Per-corner grad norms of λ * C_box_pl (weighted)
    corner_grad_c_lift_weighted_history = []  # Per-corner grad norms of λ * C_lift_tol (weighted)

    early_exit_triggered = False

    # ---- Initialize Evolution Grid (if enabled) ----
    evogrid_dir = None
    fixed_grid_latents = None
    evogrid_schedule = None
    if args.evogrid:
        if use_wandb and wandb.run.dir:
            evogrid_dir = os.path.join(wandb.run.dir, 'evogrid')
        else:
            evogrid_dir = os.path.join(script_dir, 'evogrid')
        os.makedirs(evogrid_dir, exist_ok=True)
        print(f"Evolution grid plots will be saved to: {evogrid_dir}")
        
        if args.evogrid_interval is None:
            evogrid_schedule = generate_evogrid_schedule(epochs, start_interval=1, end_interval=100)
            print(f"Using automatic evogrid schedule with {len(evogrid_schedule)} frames (exponential decay from every 1 to every 100 epochs)")
            print(f"First 10 epochs: {evogrid_schedule[:10]}")
            print(f"Last 10 epochs: {evogrid_schedule[-10:]}")
        else:
            # fixed interval
            evogrid_schedule = list(range(0, epochs, args.evogrid_interval))
            if evogrid_schedule[-1] != epochs - 1:
                evogrid_schedule.append(epochs - 1)
            print(f"Using fixed evogrid interval of {args.evogrid_interval} epochs ({len(evogrid_schedule)} frames)")
        
        # Create fixed grid of latent vectors
        n_rows = args.evogrid_nrows
        n_cols = args.evogrid_ncols
        grid_vals_cols = np.linspace(-coordination_latent_scale, coordination_latent_scale, n_cols)
        grid_vals_rows = np.linspace(-coordination_latent_scale, coordination_latent_scale, n_rows)
        fixed_grid_latents = []
        
        for r in range(n_rows):
            for c in range(n_cols):
                z_joint = torch.zeros(1, args.zj_dim, device=device)
                z_joint[0, 0] = grid_vals_cols[c]  # x-axis (columns)
                if args.zj_dim >= 2:
                    z_joint[0, 1] = grid_vals_rows[n_rows - 1 - r]  # y-axis (rows, flipped for image coords)
                # For zj_dim > 2, other dimensions remain 0
                fixed_grid_latents.append(z_joint.squeeze(0))
        
        fixed_grid_latents = torch.stack(fixed_grid_latents)
        print(f"Initialized fixed evolution grid with {len(fixed_grid_latents)} latent vectors ({n_rows}x{n_cols})")



    # ------- Training Loop --------

    for epoch in tqdm(range(epochs), ncols=100):

        if use_wandb and wandb.config.profile_flops and epoch == wandb.config.profile_start_epoch:
            print(f"\nStarting profiler at epoch {epoch} for {wandb.config.profile_duration} epochs...")
            profiler_activities = [ProfilerActivity.CPU]
            if device.type == 'cuda':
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

        opt_main.zero_grad()
        if opt_place is not None:
            opt_place.zero_grad()
        opt_aux.zero_grad()

        # Sample from latent space
        z_joint, cargo_mass, internals_vol_req, V, alt = SW.getSample(epoch, args.seed)

        # ---- Forward + Initialize Aircraft----
        z_fus, z_w1, z_w2, l1_req, l2_req, pl_w1, pl_w2, z_I, pl_I, z_fus_n, z_w1_n, z_w2_n = coordination_model.forward(z_joint, cargo_mass, internals_vol_req, V, alt)

        # ---- Update Auxiliary Model ----

        # Mutual Information Loss
        z_J_guess = auxiliary_model(z_fus_n.detach(), z_w1_n.detach(), z_w2_n.detach())
        mi_loss_for_aux = torch.mean((z_J_guess - z_joint)**2)
        mi_loss_for_aux.backward()
        opt_aux.step()

        # ---- Losses ----

        # Mutual Information Loss
        z_J_guess = auxiliary_model(z_fus_n, z_w1_n, z_w2_n)
        mi_loss = torch.mean((z_J_guess - z_joint)**2)

        if dpp_method == 'z_individual':
            O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol = forward(batch_size,
                                                                        z_w1, z_w2, z_fus, z_I,
                                                                        cargo_mass, V, alt, internals_vol_req,
                                                                        l1_req, l2_req, pl_w1, pl_w2, pl_I,
                                                                        wing_generator, fuselage_VAE, internals_generator,
                                                                        fuselage_norm_std, fuselage_norm_mean,
                                                                        airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                                                                        mode='optimize', dpp_on=None,
                                                                        constraint_loss_type='relu' if args.no_constraint_smoothing else 'huber',
                                                                        constraint_use_tol=not args.no_eq_constraint_tolerancing,
                                                                        legacy_box_placement=args.legacy_box_placement)
            dpp_avg = torch.zeros(1, device=device)
        else:
            O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol, dpp_avg = forward(batch_size,
                                                                        z_w1, z_w2, z_fus, z_I,
                                                                        cargo_mass, V, alt, internals_vol_req,
                                                                        l1_req, l2_req, pl_w1, pl_w2, pl_I,
                                                                        wing_generator, fuselage_VAE, internals_generator,
                                                                        fuselage_norm_std, fuselage_norm_mean,
                                                                        airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                                                                        mode='optimize', dpp_on=dpp_method, dpp_sigma=sigma_DPP,
                                                                        constraint_loss_type='relu' if args.no_constraint_smoothing else 'huber',
                                                                        constraint_use_tol=not args.no_eq_constraint_tolerancing,
                                                                        legacy_box_placement=args.legacy_box_placement)

       
        performance_loss = λ_mass * O_mass.mean(dim=0) + λ_drag * O_drag.mean(dim=0)      # [batchsize]  --> Scalar

        # Take mean of constraint violations across batch --> This is only for logging!
        lift_loss = C_lift_tol.mean()              # [batchsize] -> [1]       |  Using toleranced equality constraint!
        lift_loss_nt = C_lift.mean()               # Non-toleranced version for plotting
        box_pl_loss = C_box_pl.mean()              # [batchsize] -> [1]
        bb_loss   = C_bb.mean()                    # [batchsize] -> [1]          
        wx_loss   = C_wx_tol.mean()                # [batchsize] -> [1]       |  Using toleranced equality constraint!
        wx_loss_nt = C_wx.mean()                   # Non-toleranced version for plotting
        di_loss   = C_di_tol.mean()                # [batchsize] -> [1]       |  Using toleranced equality constraint!
        di_loss_nt = C_di.mean()                  # Non-toleranced version for plotting

        # Diversity Losses     (DPP on Latent Codes)
        # Apply downscale for DPP on x to bring loss magnitude to reasonable range
        if dpp_method in ['x']:
            DPP_loss = dpp_avg * 1e-4
        else:
            DPP_loss = dpp_avg
        
        if dpp_method == 'z_individual':
            fuselage_DPP_loss_val = get_DPP_loss(z_fus[:, :-1], sigma=sigma_DPP) / batch_size
            wing_DPP_loss_val = get_DPP_loss(z_w1, sigma=sigma_DPP/2) / batch_size + 0.5 * get_DPP_loss(z_w2, sigma=sigma_DPP/5) / batch_size    # less weight and sigma of rear wing because it is smaller
            internals_DPP_loss_val = get_DPP_loss(z_I, sigma=sigma_DPP) / batch_size
        else:
            fuselage_DPP_loss_val = torch.zeros(1, device=device)
            wing_DPP_loss_val = torch.zeros(1, device=device)
            internals_DPP_loss_val = get_DPP_loss(z_I, sigma=sigma_DPP) / batch_size  # support diversity on internals even if diversity method is 'x' or 'x_visual'
            
        # Get Weights from SamplerAndWeights Class
        if config.weights_mode == 'manual' or config.weights_mode == 'manual_constant':
            λ = SW.getManualWeights(epoch)
        elif config.weights_mode == 'pooled_ALM' or config.weights_mode == 'hypercube_ALM':
            λ = SW.getALMWeights(epoch, args.seed, C_lift_tol, C_wx_tol, C_di_tol, C_box_pl, C_bb)

        # Compute individual weighted losses
        weighted_bb_loss = (λ["bb"] * C_bb).mean(dim=0)
        weighted_wx_loss = (λ["wx"] * C_wx_tol).mean(dim=0)
        weighted_di_loss = (λ["di"] * C_di_tol).mean(dim=0)
        weighted_lift_loss = (λ["lift"] * C_lift_tol).mean(dim=0)
        weighted_DPP_loss = λ["DPP"] * DPP_loss
        weighted_wing_DPP_loss = λ["wing_DPP"] * wing_DPP_loss_val
        weighted_fuselage_DPP_loss = λ["fuselage_DPP"] * fuselage_DPP_loss_val
        # Cosine-annealed internals adjacency weight
        internals_dpp_weight = cosine_anneal_weight(
            epoch = epoch,
            total_anneal_epochs = 250,      # only anneal for the first 250 epochs
            start_weight = config.λ_internals_DPP_start,
            end_weight = config.λ_internals_DPP_end,
        )
        weighted_internals_DPP_loss = internals_dpp_weight * internals_DPP_loss_val
        # Cosine-annealed MI weight
        mi_weight = cosine_anneal_weight(
            epoch=epoch,
            total_anneal_epochs=250,      # only anneal for the first 250 epochs
            start_weight=config.λ_mi_start,
            end_weight=config.λ_mi_end,
        )
        weighted_mi_loss = mi_weight * mi_loss
        weighted_box_pl_loss = (λ["box_pl"] * C_box_pl).mean(dim=0)
        weighted_performance_loss = (λ["performance"] * (λ_mass * O_mass + λ_drag * O_drag)).mean(dim=0)        # [batchsize] --> [1]

        loss_pos = weighted_wx_loss + weighted_di_loss
        loss_main = (weighted_bb_loss
                + weighted_lift_loss
                + weighted_DPP_loss
                + weighted_wing_DPP_loss
                + weighted_fuselage_DPP_loss
                + weighted_internals_DPP_loss
                + weighted_mi_loss
                + weighted_box_pl_loss
                + weighted_performance_loss
                )
        loss = loss_main + loss_pos
        
        # ---- Gradient Norm Tracking (every 10th iteration) ----
        if epoch % 10 == 0:
            
            # Compute gradients for each loss component individually for gradient norm tracking
            loss_components = {
                'bb_loss': weighted_bb_loss,
                'wx_loss': weighted_wx_loss, 
                'di_loss': weighted_di_loss,
                'lift_loss': weighted_lift_loss,
                'DPP_loss': weighted_DPP_loss,
                'wing_DPP_loss': weighted_wing_DPP_loss,
                'fuselage_DPP_loss': weighted_fuselage_DPP_loss,
                'internals_DPP_loss': weighted_internals_DPP_loss,
                'mi_loss': weighted_mi_loss,
                'box_pl_loss': weighted_box_pl_loss,
                'performance_loss': weighted_performance_loss,
            }
            
            gradient_norms = {}
            params_for_norm = list(coordination_model.parameters())
            for name, loss_component in loss_components.items():
                if not loss_component.requires_grad:
                    gradient_norms[name] = 0.0
                    continue

                # Use autograd.grad to get gradients for norm calculation without a full backward pass
                # that modifies .grad attributes. This avoids conflicts with the main training step.
                grads = torch.autograd.grad(loss_component, params_for_norm, retain_graph=True, allow_unused=True)

                total_norm = 0
                for grad in grads:
                    if grad is not None:
                        param_norm = grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** (1. / 2)
                gradient_norms[name] = total_norm
            
            gradient_norm_history.append((epoch, gradient_norms))
            
            # ---- Activation Tracking ----
            with torch.no_grad():
                # run a clean forward pass on the fixed probe to get current block outputs
                z_fus_probe, z_w1_probe, z_w2_probe, l1_req_probe, l2_req_probe, x_if1_probe, x_if2_probe, z_I_probe, xyz_I_probe, fus_n_probe, w1_n_probe, w2_n_probe = coordination_model(*probe)
                main_feat = _main_last["feat"]             # from hook (common_width)
                
                # pick the tensors representing each block's mapping (use normalized for generators, scaled OK for placements)
                cur = {
                    "main_block":   main_feat,     # features from coordination_model_main_block
                    "fuselage":     fus_n_probe,         # normalized output of fuselage_generator
                    "wing1":        w1_n_probe,          # normalized output of wing1_generator
                    "wing2":        w2_n_probe,          # normalized output of wing2_generator
                    "internals":    z_I_probe,           # (scaled) internals latent
                    "place_internals": xyz_I_probe,      # (scaled) placement x,z (and y=0)
                    "place_if1":    x_if1_probe,         # (scaled) interface 1 params
                    "place_if2":    x_if2_probe,         # (scaled) interface 2 params
                }

                # initialize prev on first use
                if not _prev:
                    _prev = {k: v.clone() for k, v in cur.items()}

                # compute metrics
                logs = {}
                for k, v in cur.items():
                    try:
                        logs[f"repr/{k}_l2"]  = _l2mean(v, _prev[k])
                        logs[f"repr/{k}_cos"] = _cossim(v, _prev[k])
                    except Exception:
                        pass
                    _prev[k] = v.clone()

                activation_metrics_history.append((epoch, logs))

            # ---- Per-corner gradient norms for O_mass and C_box_pl ----
            # Only compute if we're using latin hypercube with variable boxes (where corner indices exist)
            if SW.sample_mode == 'latin_hypercube' and (SW.training_condition == 'fixed_except_boxes' or SW.training_condition == 'full_range'):
                # Normalize index helper to Python list (avoid device/dtype issues in advanced indexing)
                def _as_index_list(idx_like):
                    if idx_like is None:
                        return []
                    try:
                        if isinstance(idx_like, torch.Tensor):
                            return idx_like.detach().cpu().tolist()
                        import numpy as _np
                        if isinstance(idx_like, _np.ndarray):
                            return idx_like.tolist()
                        if isinstance(idx_like, (list, tuple)):
                            return list(idx_like)
                    except Exception:
                        return []
                    return []

                corner_names = ['minmass_minvol', 'minmass_maxvol', 'maxmass_minvol', 'maxmass_maxvol']
                params_for_norm = list(coordination_model.parameters())
                corner_o = {}
                corner_c = {}
                corner_lift = {}
                corner_o_weighted = {}
                corner_c_weighted = {}
                corner_lift_weighted = {}
                for cname in corner_names:
                    raw_idx = getattr(SW, f'idx_{cname}', None)
                    idx_list = _as_index_list(raw_idx)
                    if not idx_list:
                        # ensure key present; will be handled downstream
                        corner_o[cname] = float('nan')
                        corner_c[cname] = float('nan')
                        corner_lift[cname] = float('nan')
                        corner_o_weighted[cname] = float('nan')
                        corner_c_weighted[cname] = float('nan')
                        corner_lift_weighted[cname] = float('nan')
                        continue
                    # RAW O_mass corner mean grad norm
                    o_mean_corner = O_mass[idx_list].mean()
                    grads_o = torch.autograd.grad(o_mean_corner, params_for_norm, retain_graph=True, allow_unused=True)
                    total_norm_o = 0.0
                    for g in grads_o:
                        if g is not None:
                            total_norm_o += g.data.norm(2).item() ** 2
                    corner_o[cname] = (total_norm_o ** 0.5)

                    # RAW C_box_pl corner mean grad norm
                    c_mean_corner = C_box_pl[idx_list].mean()
                    grads_c = torch.autograd.grad(c_mean_corner, params_for_norm, retain_graph=True, allow_unused=True)
                    total_norm_c = 0.0
                    for g in grads_c:
                        if g is not None:
                            total_norm_c += g.data.norm(2).item() ** 2
                    corner_c[cname] = (total_norm_c ** 0.5)

                    # RAW C_lift_tol corner mean grad norm
                    lift_mean_corner = C_lift_tol[idx_list].mean()
                    grads_lift = torch.autograd.grad(lift_mean_corner, params_for_norm, retain_graph=True, allow_unused=True)
                    total_norm_lift = 0.0
                    for g in grads_lift:
                        if g is not None:
                            total_norm_lift += g.data.norm(2).item() ** 2
                    corner_lift[cname] = (total_norm_lift ** 0.5)

                    # WEIGHTED O_mass corner mean grad norm (λ_performance * O_mass)
                    o_weighted_corner = (λ["performance"][idx_list] * O_mass[idx_list]).mean()
                    grads_o_weighted = torch.autograd.grad(o_weighted_corner, params_for_norm, retain_graph=True, allow_unused=True)
                    total_norm_o_weighted = 0.0
                    for g in grads_o_weighted:
                        if g is not None:
                            total_norm_o_weighted += g.data.norm(2).item() ** 2
                    corner_o_weighted[cname] = (total_norm_o_weighted ** 0.5)

                    # WEIGHTED C_box_pl corner mean grad norm (λ_box_pl * C_box_pl)
                    c_weighted_corner = (λ["box_pl"][idx_list] * C_box_pl[idx_list]).mean()
                    grads_c_weighted = torch.autograd.grad(c_weighted_corner, params_for_norm, retain_graph=True, allow_unused=True)
                    total_norm_c_weighted = 0.0
                    for g in grads_c_weighted:
                        if g is not None:
                            total_norm_c_weighted += g.data.norm(2).item() ** 2
                    corner_c_weighted[cname] = (total_norm_c_weighted ** 0.5)

                    # WEIGHTED C_lift_tol corner mean grad norm (λ_lift * C_lift_tol)
                    lift_weighted_corner = (λ["lift"][idx_list] * C_lift_tol[idx_list]).mean()
                    grads_lift_weighted = torch.autograd.grad(lift_weighted_corner, params_for_norm, retain_graph=True, allow_unused=True)
                    total_norm_lift_weighted = 0.0
                    for g in grads_lift_weighted:
                        if g is not None:
                            total_norm_lift_weighted += g.data.norm(2).item() ** 2
                    corner_lift_weighted[cname] = (total_norm_lift_weighted ** 0.5)

                corner_grad_o_mass_history.append((epoch, corner_o))
                corner_grad_c_box_pl_history.append((epoch, corner_c))
                corner_grad_c_lift_history.append((epoch, corner_lift))
                corner_grad_o_mass_weighted_history.append((epoch, corner_o_weighted))
                corner_grad_c_box_pl_weighted_history.append((epoch, corner_c_weighted))
                corner_grad_c_lift_weighted_history.append((epoch, corner_lift_weighted))
        
        opt_main.zero_grad()
        if args.dedicated_equality_constraint_optimizer:
            # two optimizers: main params get grads from loss_main, placement params from loss_pos
            main_grads = torch.autograd.grad(loss_main, main_params, retain_graph=True, allow_unused=True)
            pos_grads = torch.autograd.grad(loss_pos, placement_params, allow_unused=True)
            for p, g in zip(main_params, main_grads):
                if g is not None:
                    p.grad = g
            for p, g in zip(placement_params, pos_grads):
                if g is not None:
                    p.grad = g
            torch.nn.utils.clip_grad_norm_(main_params, args.grad_max_magnitude)
            torch.nn.utils.clip_grad_norm_(placement_params, args.grad_max_magnitude)
            opt_main.step()
            if opt_place is not None:
                opt_place.step()
            scheduler_main.step()
            if scheduler_place is not None:
                scheduler_place.step()
            scheduler_aux.step()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(coordination_model.parameters(), args.grad_max_magnitude)
            opt_main.step()
            scheduler_main.step()
            scheduler_aux.step()

        # ------------------------------------------------------------
        #  Record & Log, Plots
        # ------------------------------------------------------------

        # ---- Generate Evolution Grid Plot (if enabled) ----
        if args.evogrid and epoch in evogrid_schedule:
            try:
                output_path = os.path.join(evogrid_dir, f'epoch_{epoch:05d}.png')
                generate_evolution_grid_plot(
                    coordination_model=coordination_model,
                    fixed_grid_latents=fixed_grid_latents,
                    epoch=epoch,
                    output_path=output_path,
                    V=V_const,
                    alt=alt_const,
                    cargo_mass=cargo_mass_const,
                    internals_vol_req=volume_requirements_const,
                    n_rows=args.evogrid_nrows,
                    n_cols=args.evogrid_ncols,
                    wing_generator=wing_generator,
                    fuselage_VAE=fuselage_VAE,
                    internals_generator=internals_generator,
                    fuselage_norm_std=fuselage_norm_std,
                    fuselage_norm_mean=fuselage_norm_mean,
                    airfoil_batch_generator=airfoil_batch_generator,
                    airfoil_data_mean_batch=airfoil_data_mean_batch,
                    airfoil_data_std_batch=airfoil_data_std_batch,
                    cz_batch=cz_batch,
                    device=device
                )
            except Exception as e:
                print(f"Error generating evolution grid plot at epoch {epoch}: {e}")
                traceback.print_exc()

        # Track learning rate (assume all use same lr)
        current_lr = scheduler_main.get_last_lr()[0]
        history['lr'].append(current_lr)
        if use_wandb:
            wandb.log({'train/lr': current_lr}, step=epoch)
        
        # Store O_mass, C_box_pl, and C_lift_tol data for hypercube corner analysis
        o_mass_history.append((epoch, O_mass.detach().clone()))
        c_box_pl_history.append((epoch, C_box_pl.detach().clone()))
        c_lift_history.append((epoch, C_lift_tol.detach().clone()))
        
        # Store weights for hypercube corner analysis
        if not hasattr(SW, 'weights_history'):
            SW.weights_history = []
        
        SW.weights_history.append({
            'performance': λ["performance"].detach().clone(),
            'box_pl': λ["box_pl"].detach().clone(),
            'lift': λ["lift"].detach().clone()
        })
        
        for k, v in zip(
            ['loss','bb','wingxyz','wingxyz_nt','dihedral','dihedral_nt','lift','lift_nt','DPP','wing_DPP','fuselage_DPP','internals_DPP','mi_loss','box_pl','performance','λ_bb','λ_wingxyz','λ_dihedral','λ_box_pl','λ_lift','λ_DPP','λ_wing_DPP','λ_fuselage_DPP','λ_internals_DPP','λ_mi','λ_performance'],
            [loss.item(), bb_loss.item(), wx_loss.item(), wx_loss_nt.item(), di_loss.item(), di_loss_nt.item(),
             lift_loss.item(), lift_loss_nt.item(), DPP_loss.item(), wing_DPP_loss_val.item(), fuselage_DPP_loss_val.item(), internals_DPP_loss_val.item(), mi_loss.item(),
             box_pl_loss.item(), performance_loss.item(),
             λ["bb"].mean().item(), λ["wx"].mean().item(), λ["di"].mean().item(), λ["box_pl"].mean().item(), λ["lift"].mean().item(), λ["DPP"], λ["wing_DPP"], λ["fuselage_DPP"], internals_dpp_weight, mi_weight, λ["performance"].mean().item() ]
        ):
            history[k].append(v)

        if use_wandb:
            wandb.log({
                'train/loss': history['loss'][-1],
                'train/bb_loss': history['bb'][-1],
                'train/wingxyz_loss': history['wingxyz'][-1],
                'train/dihedral_loss': history['dihedral'][-1],
                'train/lift_loss': history['lift'][-1],
                'train/DPP_loss': history['DPP'][-1],
                'train/wing_DPP_loss': history['wing_DPP'][-1],
                'train/fuselage_DPP_loss': history['fuselage_DPP'][-1],
                'train/internals_DPP_loss': history['internals_DPP'][-1],
                'train/mi_loss': history['mi_loss'][-1],
                'train/box_pl_loss': history['box_pl'][-1],
                'train/performance_loss': history['performance'][-1],
                'train/O_mass': O_mass.mean().item(),                    
                'train/O_drag': O_drag.mean().item(),
                'train/C_lift (non-tolerance)': (λ["lift"] * C_lift).mean().item(),
                'train/C_wx (non-tolerance)': (λ["wx"] * C_wx).mean().item(),
                'train/C_di (non-tolerance)': (λ["di"] * C_di).mean().item(),
                'weights/λ_bb': λ["bb"].mean().item(),
                'weights/λ_wingxyz': λ["wx"].mean().item(),
                'weights/λ_dihedral': λ["di"].mean().item(),
                'weights/λ_box_pl': λ["box_pl"].mean().item(),
                'weights/λ_DPP': λ["DPP"],
                'weights/λ_internals_DPP': internals_dpp_weight,
                'weights/λ_fuselage_DPP': λ["fuselage_DPP"],
                'weights/λ_mi': mi_weight,
                'weights/λ_adequate_lift': λ["lift"].mean().item(),
                'weights/λ_wing_DPP': λ["wing_DPP"],
                'weights/λ_performance': λ["performance"].mean().item(),
                'hyperparameters/sigma_DPP': sigma_DPP,
            }, step=epoch)

        # ---- Plot & optionally save/log images ----
        if epoch % 1000 == 0 or epoch == epochs-1 or early_exit_triggered:
            pareto_front_history.append((epoch, O_mass.detach().cpu(), O_drag.detach().cpu(), performance_loss.item()))
            
            if use_wandb:
                fig = plot_losses(
                    history['loss'], history['bb'], history['wingxyz'], history['dihedral'],
                    history['lift'], history['DPP'], history['wing_DPP'], history['fuselage_DPP'], history['internals_DPP'], history['mi_loss'],
                    history['box_pl'], history['performance'],
                    history['λ_bb'], history['λ_wingxyz'], history['λ_dihedral'],
                    history['λ_lift'], history['λ_DPP'], history['λ_wing_DPP'], history['λ_fuselage_DPP'], history['λ_internals_DPP'],
                    history['λ_box_pl'], history['λ_mi'], history['λ_performance'],
                    adequate_lift_loss_history_nt=history['lift_nt'],
                    wingbase_xyz_constraint_history_nt=history['wingxyz_nt'],
                    dihedral_angle_constraint_history_nt=history['dihedral_nt'],
                    gradient_norm_history=gradient_norm_history,
                    lr_history=history['lr']
                )
                wandb.log({"plots/losses": wandb.Image(fig)}, step=epoch)
                plt.close(fig)

                fig_pareto = plot_pareto_fronts(pareto_front_history)
                wandb.log({"plots/pareto_fronts": wandb.Image(fig_pareto)}, step=epoch)
                plt.close(fig_pareto)

                
                fig_latent = plot_latent_pairs(z_fus, z_w1, z_w2, z_I, pl_w1, pl_w2, pl_I)
                wandb.log({"plots/latent_pairs": wandb.Image(fig_latent)}, step=epoch)
                plt.close(fig_latent)
                
                # Plot hypercube corner evolution if sampling mode is hypercube + we're using free box volume/mass or full_range (all conditions vary)
                if SW.sample_mode == 'latin_hypercube' and (SW.training_condition == 'fixed_except_boxes' or SW.training_condition == 'full_range'):
                    fig_hypercube = plot_hypercube_corner_evolution(o_mass_history, c_box_pl_history, c_lift_history, SW, corner_grad_o_mass_history, corner_grad_c_box_pl_history, corner_grad_c_lift_history, corner_grad_o_mass_weighted_history, corner_grad_c_box_pl_weighted_history, corner_grad_c_lift_weighted_history)
                    wandb.log({"plots/hypercube_corner_evolution": wandb.Image(fig_hypercube)}, step=epoch)
                    plt.close(fig_hypercube)
            

        if use_wandb and prof is not None and epoch == wandb.config.profile_start_epoch + wandb.config.profile_duration - 1:
            
            print(f"\nStopping profiler at epoch {epoch}...")
            prof.__exit__(None, None, None)
            
            key_averages = prof.key_averages()
            total_flops = 0
            for event in key_averages:
                if hasattr(event, 'flops') and event.flops is not None and event.flops > 0:
                    total_flops += event.flops
            
            gflops_in_window = total_flops / 1e9
            gflops_per_epoch = gflops_in_window / wandb.config.profile_duration

            print(f"GFLOPS in window: {gflops_in_window:.3f}")
            print(f"GFLOPS per epoch (avg): {gflops_per_epoch:.3f}")

            if use_wandb:
                wandb.log({
                    "gflops_in_window": gflops_in_window,
                    "gflops_per_epoch_avg": gflops_per_epoch,
                }, step=epoch)
            
            prof = None # de-activate

    # ---- Final save & W&B artifact ----
    if use_wandb and wandb.run.dir:
        out_model = os.path.join(wandb.run.dir, 'coordination_model.pth')
    else:
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            out_model = os.path.join(args.output_dir, 'coordination_model.pth')
        else:
            out_model = os.path.join(os.path.dirname(__file__), 'coordination_model.pth')
        
    torch.save(coordination_model.state_dict(), out_model)
    print(f"Saved model to: {out_model}")
    
    if use_wandb:
        print(f"W&B run directory: {wandb.run.dir}")
        artifact = wandb.Artifact('coordination_model', type='model')
        artifact.add_file(out_model)
        wandb.log_artifact(artifact)

        print("Waiting for model artifact to upload to W&B...")
        artifact.wait()
        print("Model artifact uploaded.")
    
    return epoch, gflops_per_epoch, evogrid_dir, out_model


def generate_grid_plot_after_training(local_model_path=None):
    """Generates and logs a grid plot of latent space after training."""
    print("\nGenerating grid plot after training...")

    try:
        zj_dim = config.zj_dim
        no_sn_fuselage = config.no_fuselage_spectral_normalization
        use_dedicated_optimizer = getattr(config, 'dedicated_equality_constraint_optimizer', False)

        # --- Set plot mode based on case ---
        if case_name == 'case_1_c':
            plot_mode = 'box-latent'
            print(f"Case is 'case_1_c', generating {zj_dim} box-latent grid plots.")

            for i in range(zj_dim):
                print(f"Generating plot for latent dimension {i} vs cargo properties...")
                plot_args = argparse.Namespace(
                    run_name=wandb.run.name if use_wandb else "local_run",
                    mode=plot_mode,
                    i1=i,
                    i2=None,
                    n_grid=5,
                    opti_case=case_name,
                    output_file=None, # will be handled in generate_grid_plot_main
                    format='png',
                    zj_dim=zj_dim,
                    V=V_const,
                    alt=alt_const,
                    cargo_mass=cargo_mass_const,
                    internals_vols=volume_requirements_const,
                    local_model_path=local_model_path,
                    no_sn_fuselage=no_sn_fuselage,
                    use_dedicated_optimizer=use_dedicated_optimizer,
                    dpi=400,
                    mesh_res=30
                )
                plot_path = generate_grid_plot_main(plot_args)
                if plot_path and use_wandb:
                    print(f"Uploading grid plot to W&B for z{i} vs cargo properties...")
                    wandb.log({f"plots/latent_grid_box_vs_z{i}": wandb.Image(plot_path)})
                elif plot_path:
                    print(f"Grid plot saved at: {plot_path}")
                else:
                    print(f"Grid plot generation failed for z{i} vs cargo properties.")
        else:
            plot_mode = 'latent-latent'
            combinations = list(itertools.combinations(range(zj_dim), 2))
            print(f"Case is '{case_name}', generating {len(combinations)} latent-latent grid plots.")

            for i1, i2 in combinations:
                print(f"Generating plot for latent dimension {i1} vs {i2}...")
                plot_args = argparse.Namespace(
                    run_name=wandb.run.name if use_wandb else "local_run",
                    mode=plot_mode,
                    i1=i1,
                    i2=i2,
                    n_grid=5,
                    opti_case=case_name,
                    output_file=None,
                    format='png',
                    zj_dim=zj_dim,
                    V=V_const,
                    alt=alt_const,
                    cargo_mass=cargo_mass_const,
                    internals_vols=volume_requirements_const,
                    local_model_path=local_model_path,
                    no_sn_fuselage=no_sn_fuselage,
                    use_dedicated_optimizer=use_dedicated_optimizer,
                    dpi=400,
                    mesh_res=30
                )
                plot_path = generate_grid_plot_main(plot_args)
                if plot_path and use_wandb:
                    print(f"Uploading grid plot to W&B for z{i1} vs z{i2}...")
                    wandb.log({f"plots/latent_grid_z{i1}_vs_z{i2}": wandb.Image(plot_path)})
                elif plot_path:
                    print(f"Grid plot saved at: {plot_path}")
                else:
                    print(f"Grid plot generation failed for z{i1} vs z{i2}.")

    except Exception as e:
        import traceback
        print(f"Could not generate grid plot: {e}")
        traceback.print_exc()


def generate_video_after_training(local_model_path=None):
    """Generates and logs a video of latent space morphing after training."""
    print("\nGenerating video after training...")
    video_path = None
    try:
        no_sn_fuselage = config.no_fuselage_spectral_normalization

        # --- Set interpolate mode based on case ---
        use_dedicated_optimizer = getattr(config, 'dedicated_equality_constraint_optimizer', False)
        
        if case_name == 'case_1_c':
            interpolate_mode = 'latent_box'
            print("Case is 'case_1_c', generating latent-box interpolation video.")
        else:
            interpolate_mode = 'latent'
            print(f"Case is '{case_name}', generating default latent interpolation video.")

        video_args = argparse.Namespace(
            run_name=wandb.run.name if use_wandb else "local_run",
            zj_dim=config.zj_dim,
            V=V_const,
            alt=alt_const,
            cargo_mass=cargo_mass_const,
            internals_vols=volume_requirements_const,
            delta_z=0.2,
            num_keyframes=20,
            border=3.5,
            edge_width=1.0,
            output_file=None,  # Use default
            interpolate_mode=interpolate_mode,
            seed=42,
            local_model_path=local_model_path,
            no_sn_fuselage=no_sn_fuselage,
            use_dedicated_optimizer=use_dedicated_optimizer,
            print_z=False,
            dpi=300,
            fps=15,
            keep_frames=False
        )
        video_path = generate_video_main(video_args)
        if video_path:
            print("Video generation complete.")
        else:
            print("Video generation failed.")

    except Exception as e:
        print(f"Could not generate video: {e}")

    # --- Upload video to W&B ---
    if video_path and use_wandb:
        print(f"Uploading video to W&B run '{wandb.run.name}'...")
        try:
            wandb.log({"plots/latent_space_morph_video": wandb.Video(video_path, fps=15, format="mp4")})
            print("Video uploaded successfully.")
        except Exception as e:
            print(f"Failed to upload video to W&B: {e}")


if __name__ == "__main__":

    final_epoch, gflops_per_epoch, evogrid_dir, out_model_path = train_aircraft_coordination_model()

    if use_wandb:
        if wandb.config.profile_flops and gflops_per_epoch > 0:
            actual_iterations = final_epoch + 1
            total_gflops = gflops_per_epoch * actual_iterations
            
            wandb.log({
                "total_gflops": total_gflops,
                "actual_iterations": actual_iterations
            })
            print(f"Total GFLOPS for run ({actual_iterations} iterations): {total_gflops:.3f}")

        if args.gridplot:
            generate_grid_plot_after_training(local_model_path=out_model_path)
        if args.video:
            generate_video_after_training(local_model_path=out_model_path)
        if args.evogrid:
            compile_evogrid_video(evogrid_dir, use_wandb=use_wandb)
    else:
        pass    # in wandb-off mode, we skip the plotting and video generation
       
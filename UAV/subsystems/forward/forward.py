import os
import sys
import torch
import numpy as np
import torch.nn.functional as F

# Add project root to path for UAV.* imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.geometry.aircraft import AircraftBatch
from UAV.geometry.primarysegment import BatchPrimarySegment
from UAV.geometry.fuselage import BatchFuselage
from UAV.geometry.nosetail import BatchNoseTailSegment
from UAV.geometry.internals import BatchInternals
from UAV.geometry.bezwing import BatchBezWing
from UAV.geometry.mission import BatchMission

from .subsystem_inference import wing_inference_batched, fuselage_inference, internals_inference_batched, create_fuselage_batch, load_subsystem_models
from UAV.subsystems.fuselage_model.fuselage_ae import train_columns

from UAV.subsystems.fuselage_model.fuselage_ae import LATENT_DIM as fuselage_latent_dim
from UAV.subsystems.wing_model.wing_generator import Z_WING_DIM as wing_latent_dim
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims, lift_req_lims

from UAV.subsystems.internals_model.autoregressive_generator import latent_dim as internals_latent_dim, volume_limits as internals_box_volume_limits

from UAV.opti_params import (
    equality_constraint_tol,
    interface1_params_dim, interface2_params_dim,
    cargo_mass_lim,
    fuselage_latent_scale, wing_latent_scale, internals_latent_scale, coordination_latent_scale,
    internals_n_boxes
)

def relative_mse_diff(pred, target, eps=1e-8):
    detached_target = target.detach()
    relative_error = (pred - target) / (detached_target + eps)
    return relative_error ** 2

def relative_mse_diff_tol(pred, target, tol, eps=1e-8):
    assert 1 >= tol >= 0, f"tol must be between 0 and 1, got {tol}"
    detached_target = target.detach()
    relative_error = (pred - target) / (detached_target + eps)
    rel_error_after_tol = torch.relu(torch.abs(relative_error) - tol)
    return rel_error_after_tol ** 2

def compute_constraint_loss(x, tol, delta=1, loss_type='huber', use_tol=True):
    zeros = torch.zeros_like(x)
    
    if not use_tol:
        effective_tol = zeros
    else:
        effective_tol = tol

    err = torch.relu(x - effective_tol)
    
    if loss_type == 'huber':
        return F.huber_loss(err, zeros, delta=delta, reduction='none')
    elif loss_type == 'relu':
        return err
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

#  ---- Scale Parameters ----
# Objectives and Constraints are Normalized to ~ order of magnitude 1e0
scale_params = {
    'mass': 5e2,     # mass**2 --> 5e2 * mass**2 
    'drag': 4,       # ((drag/q) / max box volume^(2/3))**2 --> 2 * ((drag/q) / max box volume^(2/3))**2
    'lift': 10,      # rel. lift error --> 5 * rel. lift error
    'box_pl': 1e2,   # box_pl cumulative distances [m] --> 4e1 * box_pl
    'bb': 5e2,       # bb --> 5e1 * bb
    'wx': 10,        # wing placement error [m] --> 10 * wing placement
    'di': 0.1,       # wing dihedral error [deg] --> 0.1 * wing dihedral
}

#  ---- Model Loading ----

def load_models_and_data(device, use_no_sn_fuselage=False, legacy_fuselage_norm_params=False):
    # Get UAV directory (two levels up from forward.py: forward/ -> subsystems/ -> UAV/)
    parent_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    models = load_subsystem_models(device, parent_dir, use_no_sn_fuselage=use_no_sn_fuselage, legacy_fuselage_norm_params=legacy_fuselage_norm_params)
    
    wing_generator_model = models['wing_generator']
    fuselage_generator_model = models['fuselage_VAE']
    internals_generator_model = models['internals_generator']
    norm_params_fuselage = {
        'std': models['fuselage_norm_std'],
        'mean': models['fuselage_norm_mean']
    }
    airfoil_batch_generator = models['airfoil_batch_generator']
    airfoil_data_mean_batch = models['airfoil_data_mean_batch']
    airfoil_data_std_batch = models['airfoil_data_std_batch']
    cz_batch = models['cz_batch']
    
    return wing_generator_model, fuselage_generator_model, internals_generator_model, norm_params_fuselage, airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch


#  ---- Forward Function Definition ----

def instantiate_geometry(batch_size, 
                         z_w1, z_w2, z_F, z_I, 
                         cargo_mass, V, alt, cargo_vols, 
                         l1_req, l2_req, pl_w1, pl_w2, pl_I,
                         wing_generator, fuselage_VAE, internals_generator,
                         fuselage_norm_std, fuselage_norm_mean,
                         airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                         get_x = False, get_visual_x = False):

    assert not (get_x and get_visual_x), f"get_x and get_visual_x cannot both be True"
    
    device = z_w1.device

    assert isinstance(z_w1, torch.Tensor) and z_w1.shape == (batch_size, wing_latent_dim), f"z_w1 shape: {z_w1.shape} but should be (batch_size, wing_latent_dim): [{batch_size}, {wing_latent_dim}]"
    assert isinstance(z_w2, torch.Tensor) and z_w2.shape == (batch_size, wing_latent_dim), f"z_w2 shape: {z_w2.shape} but should be (batch_size, wing_latent_dim): [{batch_size}, {wing_latent_dim}]"
    assert isinstance(z_F, torch.Tensor) and z_F.shape == (batch_size, fuselage_latent_dim), f"z_F shape: {z_F.shape} but should be (batch_size, fuselage_latent_dim): [{batch_size}, {fuselage_latent_dim}]"
    assert isinstance(z_I, torch.Tensor) and z_I.shape == (batch_size, internals_latent_dim), f"z_I shape: {z_I.shape} but should be (batch_size, internals_latent_dim): [{batch_size}, {internals_latent_dim}]"
    
    tol = 5e-2
    assert torch.all(z_w1 >= -wing_latent_scale - tol) and torch.all(z_w1 <= wing_latent_scale + tol), f"z_w1.min(): {z_w1.min()}, z_w1.max(): {z_w1.max()}"
    assert torch.all(z_w2 >= -wing_latent_scale - tol) and torch.all(z_w2 <= wing_latent_scale + tol), f"z_w2.min(): {z_w2.min()}, z_w2.max(): {z_w2.max()}"
    assert torch.all(z_F >= -fuselage_latent_scale - tol) and torch.all(z_F <= fuselage_latent_scale + tol), f"z_F.min(): {z_F.min()}, z_F.max(): {z_F.max()}"
    assert torch.all(z_I >= -internals_latent_scale - tol) and torch.all(z_I <= internals_latent_scale + tol), f"z_I.min(): {z_I.min()}, z_I.max(): {z_I.max()}"

    assert isinstance(cargo_mass, torch.Tensor) and cargo_mass.shape == (batch_size,), f"cargo_mass shape: {cargo_mass.shape} but should be ({batch_size},)"
    assert isinstance(V, torch.Tensor) and V.shape == (batch_size,), f"V shape: {V.shape} but should be ({batch_size},)"
    assert isinstance(alt, torch.Tensor) and alt.shape == (batch_size,), f"alt shape: {alt.shape} but should be ({batch_size},)"
    assert isinstance(cargo_vols, torch.Tensor) and cargo_vols.shape == (batch_size, internals_n_boxes), f"cargo_vols shape: {cargo_vols.shape} but should be (batch_size, internals_n_boxes)"

    assert isinstance(l1_req, torch.Tensor) and l1_req.shape == (batch_size,), f"l1_req shape: {l1_req.shape} but should be ({batch_size},)"
    assert isinstance(l2_req, torch.Tensor) and l2_req.shape == (batch_size,), f"l2_req shape: {l2_req.shape} but should be ({batch_size},)"
    assert isinstance(pl_w1, torch.Tensor) and pl_w1.shape == (batch_size, 2), f"pl_w1 shape: {pl_w1.shape} but should be (batch_size, 2)"
    assert isinstance(pl_w2, torch.Tensor) and pl_w2.shape == (batch_size, 4), f"pl_w2 shape: {pl_w2.shape} but should be (batch_size, 4)"
    assert isinstance(pl_I, torch.Tensor) and pl_I.shape == (batch_size, 3), f"pl_I shape: {pl_I.shape} but should be (batch_size, 3)"

    # no asserts on latents, constraints handle those bounds
    assert torch.all(cargo_mass >= cargo_mass_lim[0]) and torch.all(cargo_mass <= cargo_mass_lim[1])
    assert torch.all(V >= V_lims[0]) and torch.all(V <= V_lims[1])
    assert torch.all(alt >= alt_lims[0]) and torch.all(alt <= alt_lims[1])
    assert torch.all(cargo_vols >= internals_box_volume_limits[0]) and torch.all(cargo_vols <= internals_box_volume_limits[1])

    cz_batch_resized = cz_batch[:batch_size].clone()

    chord1, span1, Cl1, pts1, aoas1 = wing_inference_batched(wing_generator, airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch_resized, z_w1, V, alt, l1_req)
    chord2, span2, Cl2, pts2, aoas2 = wing_inference_batched(wing_generator, airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch_resized, z_w2, V, alt, l2_req)
    
    fus_x = fuselage_inference(fuselage_VAE, fuselage_norm_std, fuselage_norm_mean, z_F, enable_gradients=True)
    xyz_I, lwh_I = internals_inference_batched(internals_generator, z_I, cargo_vols)

    w1 = BatchBezWing(pts1, aoas1, chord1, span1, Cl1, initialize=True)
    w2 = BatchBezWing(pts2, aoas2, chord2, span2, Cl2, initialize=True)
    fus = create_fuselage_batch(fus_x, initialize=True)
    internals = BatchInternals(xyz_I, lwh_I)

    wingbase1 = torch.stack([torch.zeros((batch_size), device=device), pl_w1[:,0], torch.zeros((batch_size), device=device)])
    dihedral1 = pl_w1[:,1]
    wingbase2 = torch.stack([pl_w2[:,0], pl_w2[:,1], pl_w2[:,2]])      # [3, batch_size]. being a bit inconsistent here, sorry!
    dihedral2 = pl_w2[:,3]

    # Initialize Aircraft
    ac = AircraftBatch(w1, w2, fus, internals, dihedral1, dihedral2, wingbase1, wingbase2, pl_I)

    missions = BatchMission(0, alt)   

    if get_x:

        # Unsqueeze chord, span, Cl to make them 2D tensors
        chord1_2d = chord1.unsqueeze(1)  # [batch_size, 1]
        span1_2d = span1.unsqueeze(1)    # [batch_size, 1]
        Cl1_2d = Cl1.unsqueeze(1)        # [batch_size, 1]
        chord2_2d = chord2.unsqueeze(1)  # [batch_size, 1]
        span2_2d = span2.unsqueeze(1)    # [batch_size, 1]
        Cl2_2d = Cl2.unsqueeze(1)        # [batch_size, 1]
        
        # Flatten xyz_I and lwh_I from [batch_size, 3, 3] to [batch_size, 9]
        xyz_I_flat = xyz_I.flatten(1)    # [batch_size, 9]
        lwh_I_flat = lwh_I.flatten(1)    # [batch_size, 9]
        
        x_stacked = torch.cat([chord1_2d, span1_2d, Cl1_2d, chord2_2d, span2_2d, Cl2_2d, fus_x, xyz_I_flat, lwh_I_flat], dim=1)
        return ac, missions, x_stacked
    
    elif get_visual_x:             # custom "hand-tuned" for DPP on visually discernible features

        chord1_2d = chord1.unsqueeze(1)  # [batch_size, 1]
        span1_2d = span1.unsqueeze(1)    # [batch_size, 1]
        chord2_2d = chord2.unsqueeze(1)  # [batch_size, 1]
        span2_2d = span2.unsqueeze(1)    # [batch_size, 1]

        fd = {col: fus_x[:, i].to(device) for i, col in enumerate(train_columns)}    # map the fuselage parameters to a fuselage train parameters dictionary train_columns

        x_fus_visual_stacked = torch.cat([
            fd['dihedral_angle_rear'].unsqueeze(1),
            fd['wingbase_x_rear'].unsqueeze(1),
            fd['wingbase_z_rear'].unsqueeze(1),
            fd['delta_x_tip_nose'].unsqueeze(1)
        ], dim=1)

        x_vis_stacked = torch.cat([x_fus_visual_stacked, chord1_2d, chord2_2d], dim=1)       # internals latent code to measure internals diversity, otherwise chosen features from wing and fuselage in x
        return ac, missions, x_vis_stacked
    
    else:
        return ac, missions
    

def forward(batch_size,
            z_w1, z_w2, z_F, z_I,
            cargo_mass, V, alt, cargo_vols,
            l1_req, l2_req, pl_w1, pl_w2, pl_I,
            wing_generator, fuselage_VAE, internals_generator,
            fuselage_norm_std, fuselage_norm_mean,
            airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
            mode,
            dpp_on=None, dpp_batch=50, dpp_evals=10, dpp_sigma=1.0,
            constraint_loss_type='huber', constraint_use_tol=True, legacy_box_placement=False):
    
    assert mode in ['optimize', 'measure'], f"Mode must be either 'optimize' or 'measure', got {mode}. Please specify."       # difference between modes: optimize has slightly tighter constraint tolerances to avoid being right on boundary
    
    dpp_avg = 0
    device = z_w1.device
    
    if dpp_on:
        
        assert batch_size >= dpp_batch, f"batch size given to forward must be greater than or equal to dpp metric batch: {batch_size} should be >= {dpp_batch}"
        assert dpp_on in ['x', 'x_visual', 'z'], f"dpp_on must be 'x', or 'x_visual', got {dpp_on}"
        
        if dpp_on == 'x':

            ac, missions, x_stacked = instantiate_geometry(batch_size, z_w1, z_w2, z_F, z_I, cargo_mass, V, alt, cargo_vols, l1_req, l2_req, pl_w1, pl_w2, pl_I,
                                                            wing_generator, fuselage_VAE, internals_generator,
                                                            fuselage_norm_std, fuselage_norm_mean,
                                                            airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                                                            get_x=True)
            
            mins = torch.tensor([  0.2005,   2.1543,   0.8014,   0.1311,   0.7185,   0.8001,   0.4021,
           0.1825,  -0.6127,  -3.0180,   0.2685,   0.1548,   0.2549,  -0.0943,
          -0.6046, -12.9852,  -2.7503,   0.1563,  -0.3899,   0.8299,  -0.0378,
          -0.6338,   0.0000,  -1.2778,   0.1507,   0.0000,  -1.2433,  -0.0309,
           0.0000,  -1.2004,   0.2646,   0.1443,   0.1177,   0.1495,   0.1228, 
           0.1283,   0.2597,   0.1280,   0.1540]).to(device) - 1e-2                                # -1e-2 to avoid numerical issues
            
            maxs = torch.tensor([ 0.9230,  9.4422,  1.3974,  0.5936,  3.8755,  1.3932,  1.0290,  0.5629,
            -0.1533, 10.4836,  0.7354,  0.4285,  0.6629,  0.5576,  0.1296, 12.1783,
            -1.2062,  0.6596,  0.3106,  2.5597,  0.3368,  3.5576,  0.0000,  0.2843,
            2.8063,  0.0000,  0.2178,  2.1427,  0.0000,  0.2470,  1.1565,  0.4385,
            0.4353,  0.3897,  0.4125,  0.3792,  0.6759,  0.4074,  0.4088]).to(device) + 1e-2       # +1e-2 to avoid numerical issues

            x_stacked_normalized = torch.zeros_like(x_stacked)
            x_stacked_normalized = (x_stacked - mins) / (maxs - mins)

            for i in range(dpp_evals):
                dpp_avg += get_DPP_loss(x_stacked_normalized, sigma=dpp_sigma, eps=1e-2) / dpp_evals

        elif dpp_on == 'x_visual':

            ac, missions, x_vis_stacked = instantiate_geometry(batch_size, z_w1, z_w2, z_F, z_I, cargo_mass, V, alt, cargo_vols, l1_req, l2_req, pl_w1, pl_w2, pl_I,
                                                            wing_generator, fuselage_VAE, internals_generator,
                                                            fuselage_norm_std, fuselage_norm_mean,
                                                            airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                                                            get_visual_x=True)

            # Order: dihedral_angle_rear, wingbase_x_rear, wingbase_z_rear, delta_x_tip_nose, chord1, chord2
            mins = torch.tensor([-12.9852,  0.1563, -0.3899, 0.8299, 0.2005, 0.1311]).to(device)
            maxs = torch.tensor([ 12.1783,  0.6596,  0.3106, 2.5597, 0.9230, 0.5936]).to(device)

            x_vis_normalized = torch.zeros_like(x_vis_stacked)
            x_vis_normalized = (x_vis_stacked - mins) / (maxs - mins)

            for i in range(dpp_evals):
                dpp_avg += get_DPP_loss(x_vis_normalized, sigma=dpp_sigma, eps=1e-2) / dpp_evals
        
        elif dpp_on == 'z':

            ac, missions = instantiate_geometry(batch_size, z_w1, z_w2, z_F, z_I, cargo_mass, V, alt, cargo_vols, l1_req, l2_req, pl_w1, pl_w2, pl_I,
                                                wing_generator, fuselage_VAE, internals_generator,
                                                fuselage_norm_std, fuselage_norm_mean,
                                                airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                                                get_x=False)

            # Remove the last element of z_F to exclude isotropic scaling of the fuselage from diversity loss (DPP)
            z_stacked = torch.cat([z_F[:, :-1], z_I, z_w1, z_w2], dim=1)
            
            # Use fixed latent scales for normalization to [0, 1]
            z_stacked_normalized = (z_stacked + wing_latent_scale) / (2 * wing_latent_scale)

            for i in range(dpp_evals):
                dpp_avg += get_DPP_loss(z_stacked_normalized, sigma=dpp_sigma, eps=1e-2) / dpp_evals
        else:
            raise ValueError(f"dpp_on must be 'x' or 'z', got {dpp_on}")
    
    else:
        ac, missions = instantiate_geometry(batch_size, z_w1, z_w2, z_F, z_I, cargo_mass, V, alt, cargo_vols, l1_req, l2_req, pl_w1, pl_w2, pl_I,
                                            wing_generator, fuselage_VAE, internals_generator,
                                            fuselage_norm_std, fuselage_norm_mean,
                                            airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch)

    rho, mu, a = missions.getDensityViscositySpeedofSound()

    # Compute Lift
    l_total, l1, l2, l_n_1, l_n_2 = ac.getLiftSupplied(V, rho)     # compute the actual lift supplied by the wings of the aircraft

    # ------------------------------------------------------------
    # Compute performance Objectives
    # ------------------------------------------------------------

    max_cross_section_area, fus_surface_area, _ = ac.fuselage.getSurfaceAreaAndVolumeTesselation()
    fus_frontal_area = ac.fuselage.getFrontalArea()
    wing_mass = ac.wing1.getWingMass(V, rho) + ac.wing2.getWingMass(V, rho)
    fus_mass  = ac.fuselage.getFirstOrderFuselageMass(l1, l2, fus_surface_area)              # using the lift requirements from joint model for now (not the actual lift)
    ac_mass = fus_mass + wing_mass

    _, fus_drag_n, _, _, _ = ac.fuselage.getDrag(rho, mu, V, fus_frontal_area, fus_surface_area)      # drag / (rho V^2 / 2) --> rho and V are not aircraft features, so we don't want them in the pareto front calc!
    wing_drag = l1 / ac.wing1.getLifttoDragRatio() + l2 / ac.wing2.getLifttoDragRatio()
    ac_drag = fus_drag_n + wing_drag/(0.5*rho*V**2)                                                   # same here: normalize by rho and V^2                                            
    
    # Minimum Mass Objective
    O_mass_unscaled = (ac_mass/cargo_mass)**2                                       # [batchsize]
    
    # Minimum Drag Objective
    max_box_vol = cargo_vols.max(dim=1)[0]                                          # [batchsize]
    overall_cargo_vol = cargo_vols.sum(dim=1)                                       # [batchsize]
    O_drag_unscaled = (ac_drag / overall_cargo_vol ** (2/3)) ** 2                         # [batchsize]

    # ------------------------------------------------------------
    # Adequate Lift 
    # ------------------------------------------------------------

    g = 9.81
    lift_needed = g * (fus_mass + wing_mass + cargo_mass)                           # [batchsize]                     # lift needed to lift the aircraft
    C_lift_unscaled = relative_mse_diff(lift_needed, l_total)                       # [batchsize]

    if mode == 'optimize':
        C_lift_unscaled_tol = relative_mse_diff_tol(lift_needed, l_total, equality_constraint_tol['lift'] * (1 - equality_constraint_tol['opt_rel_margin']))
    elif mode == 'measure':
        C_lift_unscaled_tol = relative_mse_diff_tol(lift_needed, l_total, equality_constraint_tol['lift'])

    # ------------------------------------------------------------
    # Box Placement Loss -- Normalized by max box volume^(1/3) --> [m] / [m]
    # ------------------------------------------------------------

    if legacy_box_placement:
        # legacy: absolute 2 cm margin (older ablation runs)
        margin_scalar = 0.02
        if mode == 'optimize':
            margin_scalar = margin_scalar + equality_constraint_tol.get('opt_box_pl_margin', 0.0)
        inside_margin = torch.full((batch_size,), margin_scalar, device=max_box_vol.device)
        C_box_pl_unscaled = ac.checkIfInternalsInsideSurface(inside_margin=inside_margin) / (max_box_vol ** (1/3))
    else:
        # margin relative to box edge so it scales with aircraft size
        requirement_edge = (max_box_vol ** (1/3)).detach()
        k_rel = 0.075  # ~7.5% of box edge
        if mode == 'optimize':
            inside_margin = k_rel * requirement_edge * (1 + equality_constraint_tol.get('opt_box_pl_margin_rel', 0.0))
        else:
            inside_margin = k_rel * requirement_edge
        C_box_pl_unscaled = ac.checkIfInternalsInsideSurface(inside_margin=inside_margin) / (requirement_edge + 1e-6)

    # ------------------------------------------------------------
    # Bounding Box (Wing Root) Constraint
    # ------------------------------------------------------------

    bb1_raw, bb2_raw = ac.checkBoundingBoxSizeAgreement()                         # [2, batchsize], relu used for inequality constraint applied in aircraft class --> 0 if satisfied, else positive
    
    ones = torch.ones_like(bb1_raw)
    if mode == 'optimize':
        bb1 = compute_constraint_loss(bb1_raw, -equality_constraint_tol['opt_bb_margin']*ones, delta=0.2, loss_type=constraint_loss_type, use_tol=constraint_use_tol)
        bb2 = compute_constraint_loss(bb2_raw, -equality_constraint_tol['opt_bb_margin']*ones, delta=0.2, loss_type=constraint_loss_type, use_tol=constraint_use_tol)

    elif mode == 'measure':
        bb1 = compute_constraint_loss(bb1_raw, torch.zeros_like(bb1_raw), delta=0.2, loss_type=constraint_loss_type, use_tol=constraint_use_tol)
        bb2 = compute_constraint_loss(bb2_raw, torch.zeros_like(bb2_raw), delta=0.2, loss_type=constraint_loss_type, use_tol=constraint_use_tol)

    C_bb_unscaled   = (bb1 + bb2).norm(2, dim=0)                          # [batchsize]          
    
    # ------------------------------------------------------------
    # Wing Placement Constraints: Get Placement Errors (wx and di)
    # ------------------------------------------------------------

    dw1, dw2, dd1, dd2 = ac.checkWingPlacementAgreement()                 # [3, batchsize] and [1, batchsize] in units of [m] and [deg]
    
    # ---------- Wing Placement (wx) Constraints ----------
    dw1_norm = dw1.norm(2, dim=0)                                         # [batchsize]
    dw2_norm = dw2.norm(2, dim=0)                                         # [batchsize]

    if mode == 'optimize':
        dw_tol = (1 - equality_constraint_tol['opt_rel_margin']) * equality_constraint_tol['wx'] * ac.wing1.span.detach()       # [batchsize]      // --> detach wing span, otherwise we'd create an incentive to increase span in order to satisfy the (relative) tolerance constraint
    elif mode == 'measure':
        dw_tol = equality_constraint_tol['wx'] * ac.wing1.span.detach()       # [batchsize]      // --> detach wing span, otherwise we'd create an incentive to increase span in order to satisfy the (relative) tolerance constraint
    
    zeros = torch.zeros_like(dw1_norm)
    
    wx_delta = 0.5
    C_wx_unscaled   = compute_constraint_loss(dw1_norm, zeros, wx_delta, loss_type=constraint_loss_type, use_tol=constraint_use_tol)  + compute_constraint_loss(dw2_norm, zeros, wx_delta, loss_type=constraint_loss_type, use_tol=constraint_use_tol)             # [batchsize]   --> Huber loss smoothes close to 0 values - more stable training
    C_wx_tol_unscaled = compute_constraint_loss(dw1_norm, dw_tol, wx_delta, loss_type=constraint_loss_type, use_tol=constraint_use_tol)  + compute_constraint_loss(dw2_norm, dw_tol, wx_delta, loss_type=constraint_loss_type, use_tol=constraint_use_tol)         # [batchsize]   --> Huber loss smoothes close to 0 values - more stable training
    
    # ---------- Wing Dihedral Constraints ----------

    ones = torch.ones_like(dd1)
    if mode == 'optimize':
        di_tol1 = (1 - equality_constraint_tol['opt_rel_margin']) * equality_constraint_tol['di1']*ones
        di_tol2 = (1 - equality_constraint_tol['opt_rel_margin']) * equality_constraint_tol['di2']*ones
    elif mode == 'measure':
        di_tol1 = equality_constraint_tol['di1']*ones
        di_tol2 = equality_constraint_tol['di2']*ones
    
    C_di_unscaled   =   compute_constraint_loss(dd1.abs(), zeros, delta=1, loss_type=constraint_loss_type, use_tol=constraint_use_tol) + compute_constraint_loss(dd2.abs(), zeros, delta=1, loss_type=constraint_loss_type, use_tol=constraint_use_tol)           # [batchsize] --> Huber loss smoothes close to 0 values - more stable training
    C_di_tol_unscaled = compute_constraint_loss(dd1.abs(), di_tol1, delta=1, loss_type=constraint_loss_type, use_tol=constraint_use_tol) + compute_constraint_loss(dd2.abs(), di_tol2, delta=1, loss_type=constraint_loss_type, use_tol=constraint_use_tol)       # [batchsize] --> Huber loss smoothes close to 0 values - more stable training

    # ------------------------------------------------------------
    # Normalize and Return Objectives and Constraints
    # ------------------------------------------------------------

    O_mass = scale_params['mass'] * O_mass_unscaled
    O_drag = scale_params['drag'] * O_drag_unscaled
    C_lift = scale_params['lift'] * C_lift_unscaled
    C_box_pl = scale_params['box_pl'] * C_box_pl_unscaled
    C_bb = scale_params['bb'] * C_bb_unscaled
    C_wx = scale_params['wx'] * C_wx_unscaled
    C_di = scale_params['di'] * C_di_unscaled

    C_lift_tol = scale_params['lift'] * C_lift_unscaled_tol
    C_wx_tol = scale_params['wx'] * C_wx_tol_unscaled
    C_di_tol = scale_params['di'] * C_di_tol_unscaled
    
    if dpp_on:
        return O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol, dpp_avg
    else:
        return O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol


# ------------------------------------------------------------
#      DPP loss (general function)
# ------------------------------------------------------------

def get_DPP_loss(x, sigma=0.5, eps=1e-2):

    D2 = torch.cdist(x, x).pow(2)         # [batchsize, batchsize]
    K = torch.exp(-D2/(2*sigma**2))                             # [batchsize, batchsize]
    L = K + torch.eye(K.size(0), device=K.device) * eps         # [batchsize, batchsize]

    sign, logabs = torch.linalg.slogdet(L)

    if torch.isnan(logabs) or torch.isinf(logabs):
        raise ValueError("Error in DPP calculation: logabs contains NaNs or infs")

    return - 2 * logabs  

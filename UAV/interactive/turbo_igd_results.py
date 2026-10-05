import torch
# -----------------------------------------------------------------
# Force all subsequent model/tensor allocations to reside on CPU.
# This must be executed *before* importing any modules which choose
# their default device based on torch.backends.mps availability.
# -----------------------------------------------------------------
if hasattr(torch.backends, 'mps'):
    torch.backends.mps.is_available = lambda : False  # type: ignore

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import wandb
import json
from matplotlib.widgets import Slider

# Ensure repository root is on sys.path so `import UAV` works when run directly
current_dir = os.path.dirname(os.path.abspath(__file__))
proj_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)
parent_dir = os.path.join(proj_root, 'UAV')

# Import necessary modules
from UAV.geometry.aircraft import Aircraft
from UAV.geometry.bezwing import BezWing
from UAV.geometry.fuselage import Fuselage
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.internals import Internals
from UAV.geometry.mission import Mission
from UAV.subsystems.forward.forward import forward

# Import models
from UAV.subsystems.forward.subsystem_inference import fuselage_inference, wing_inference, internals_inference_batched, load_subsystem_models

# --- W&B Configuration ---
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "taebersold-eth-zurich")  
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "I_TuRBO_iGD")
WANDB_GROUP = ""  # set your W&B group here (small groups, < 20 runs, load faster)
ARTIFACT_NAME = "optimization_results" # This is the prefix for the artifact's name 
ARTIFACT_TYPE = "results"       # This is the type logged in the training script

# same fuselage constants as in VAE training, so geometry matches
from UAV.subsystems.fuselage_model.fuselage_ae import fuselage_constants

def load_and_plot_best_aircraft(npz_path: str):
    """Load a saved optimisation run (.npz) and generate history + 3-D plots."""
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"File not found: {npz_path}")
    
    device = torch.device('cpu')

    # --- Load Subsystem Models ---
    subsystem_models = load_subsystem_models(device, parent_dir)
    
    # ---------------------------------------------------
    # Load data from .npz file. Botorch optimizer does not save 
    # into a nested 'data' dictionary, so we access arrays directly.
    # ---------------------------------------------------
    npz = np.load(npz_path, allow_pickle=True)

    # --- Unpack data ---
    train_y = npz['train_y']
    best_objective = float(train_y.min())
    best_constraints = {}  # Not saved in the new format
    param_bounds = np.array(npz['param_bounds'])
    
    # 'optim_vars' holds the dictionary of the best parameters
    x_dict_np = npz['optim_vars']
    if isinstance(x_dict_np, np.ndarray) and x_dict_np.ndim == 0:
        x_dict_np = x_dict_np.item()
    x_dict = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in x_dict_np.items()}

    # HACK: For runs where wing2_lift_fixed was True, l2_req might not
    # be in the saved dictionary. In that case, we derive it from l1_req.
    if 'l2_req' not in x_dict:
        print("Warning: 'l2_req' not found in optim_vars. Assuming wing2_lift_fixed=True and deriving it from l1_req.")
        x_dict['l2_req'] = x_dict['l1_req'] / 5.0


    # ---------------------------------------------
    # Reconstruct mission / cargo requirements
    # ---------------------------------------------
    if 'requirements' in npz:
        # .item() is needed to extract dict from 0-dim numpy array
        req_dict = npz['requirements']
        if isinstance(req_dict, np.ndarray) and req_dict.ndim == 0:
            req_dict = req_dict.item()
        
        # Build requirements dictionary exclusively from the .npz file
        requirements = {
            'alt':        torch.tensor([req_dict['alt']], dtype=torch.float32, device=device),
            'V':          torch.tensor([req_dict['V']], dtype=torch.float32, device=device),
            'cargo_mass': torch.tensor([req_dict['cargo_mass']], dtype=torch.float32, device=device),
            'cargo_vols': torch.tensor(req_dict['cargo_vols'], dtype=torch.float32, device=device)
        }
        
        # Ensure cargo_vols has a batch dimension for consistency
        if requirements['cargo_vols'].dim() == 1:
            requirements['cargo_vols'] = requirements['cargo_vols'].unsqueeze(0)
    else:
        raise ValueError("requirements not found in npz file")
    
    
    # Optionally load feasible solutions batch (up to 200 stored)
    feasible = None
    if 'feasible_solutions' in npz:
        fs_np = npz['feasible_solutions']
        if isinstance(fs_np, np.ndarray) and fs_np.ndim == 0:
            fs_np = fs_np.item()
        feasible = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in fs_np.items()}

    # ---------------------------------------------------
    # Derive concrete design parameters from latent codes
    # ---------------------------------------------------
    batch_size = 1
    
    # Wing geometry from latent codes
    chord1_t, span1_t, Cl1_t, airfoil_points1_t, aoas1_t = wing_inference(
        subsystem_models['wing_generator'], subsystem_models['airfoil_generator'],
        subsystem_models['airfoil_data_mean'], subsystem_models['airfoil_data_std'],
        subsystem_models['cz'], x_dict['z_w1'], requirements['V'],
        requirements['alt'], x_dict['l1_req']
    )
    chord2_t, span2_t, Cl2_t, airfoil_points2_t, aoas2_t = wing_inference(
        subsystem_models['wing_generator'], subsystem_models['airfoil_generator'],
        subsystem_models['airfoil_data_mean'], subsystem_models['airfoil_data_std'],
        subsystem_models['cz'], x_dict['z_w2'], requirements['V'],
        requirements['alt'], x_dict['l2_req']
    )

    # Fuselage parameters from latent code
    fus_x = fuselage_inference(
        subsystem_models['fuselage_VAE'], subsystem_models['fuselage_norm_std'],
        subsystem_models['fuselage_norm_mean'], x_dict['z_F'], enable_gradients=False
    )

    # Internals (boxes) from latent code
    xyz_I_t, lwh_I_t = internals_inference_batched(
        subsystem_models['internals_generator'], x_dict['z_I'], requirements['cargo_vols']
    )

    # attach derived tensors for the rest of the script
    x_dict['chord1'] = chord1_t
    x_dict['span1']  = span1_t
    x_dict['Cl1']    = Cl1_t
    x_dict['chord2'] = chord2_t
    x_dict['span2']  = span2_t
    x_dict['Cl2']    = Cl2_t
    x_dict['fus_x']  = fus_x
    x_dict['xyz_I']  = xyz_I_t
    x_dict['lwh_I']  = lwh_I_t

    # ---------------------------------------------
    # Ground-truth evaluation of objective & constraints
    # ---------------------------------------------

    # Small helpers --------------------------------------------------
    def to_float(t):
        """detach, cpu, float"""
        if torch.is_tensor(t):
            return float(t.detach().cpu().item())
        return float(t)

    def relative_mse_diff(pred: float, target: float, eps: float = 1e-8) -> float:
        return ((pred - target) / (target + eps)) ** 2

    V = float(requirements['V'][0])
    alt = float(requirements['alt'][0])
    mission = Mission(V=V, alt=alt)
    rho, mu, a = mission.getDensityViscositySpeedofSound()
    
    # Extract airfoil points and angles
    xy_raw1 = airfoil_points1_t[0]
    xy_raw2 = airfoil_points2_t[0]
    alpha1 = float(aoas1_t[0])
    alpha2 = float(aoas2_t[0])
    
    wing1 = BezWing(xy_raw1, alpha1, 
                    to_float(x_dict['chord1'][0]), 
                    to_float(x_dict['span1'][0]), 
                    to_float(x_dict['Cl1'][0]))
    
    wing2 = BezWing(xy_raw2, alpha2, 
                    to_float(x_dict['chord2'][0]), 
                    to_float(x_dict['span2'][0]), 
                    to_float(x_dict['Cl2'][0]))
    
    # Extract placement parameters implicitly from fuselage (no solver)
    # Use fuselage-derived wingbase positions and dihedrals
    # (computed below as wingbase_xyz1_fus/wingbase_xyz2_fus and fus_dihedral_*).
    
    # -------------------------------------------------------
    # Create fuselage primary segments using *trained constants*
    # -------------------------------------------------------

    # Bounding-box widths (b) for front and rear come from the optimised
    # parameter vector (indices 0 and 6 in `fus_x`).  The height (a) is
    # derived via aspect-ratio constants.
    b_front = to_float(x_dict['fus_x'][0, 0])          # boundingbox_b_front
    a_front = b_front / fuselage_constants['aspect_ratio_front']

    b_rear  = to_float(x_dict['fus_x'][0, 6])          # boundingbox_b_rear
    a_rear  = b_rear / fuselage_constants['aspect_ratio_rear']

    # Use fus_x parameters (not wing placement!) for the fuselage-wing interface
    fus_dihedral_front = to_float(x_dict['fus_x'][0, 3])           # dihedral_angle_front
    wingbase_xyz1_fus  = [0.0, float(x_dict['fus_x'][0, 4]), 0.0]  # wingbase_y_front (x & z fixed)

    fus_dihedral_rear  = to_float(x_dict['fus_x'][0, 9])           # dihedral_angle_rear
    wingbase_xyz2_fus  = [float(x_dict['fus_x'][0, 10]),        # wingbase_x_rear
                          float(x_dict['fus_x'][0, 11]),        # wingbase_y_rear
                          float(x_dict['fus_x'][0, 12])]        # wingbase_z_rear

    # Convenience helper to pick scalar (tensor) values
    f = lambda t: to_float(t)

    segment1 = PrimarySegment(
        [a_front, b_front],                                 # bb_dimensions [a, b]
        f(x_dict['fus_x'][0, 1]),                           # Z_roof_front
        f(x_dict['fus_x'][0, 2]),                           # Z_floor_front
        fus_dihedral_front,
        wingbase_xyz1_fus,
        f(x_dict['fus_x'][0, 5]),                           # grad_multiplier_front 
    )

    segment2 = PrimarySegment(
        [a_rear, b_rear],                                   # bb_dimensions rear
        f(x_dict['fus_x'][0, 7]),                           # Z_roof_rear
        f(x_dict['fus_x'][0, 8]),                           # Z_floor_rear
        fus_dihedral_rear,
        wingbase_xyz2_fus,
        f(x_dict['fus_x'][0, 5]),                           # grad_multiplier_rear
    )
    
    # -------------------------------------------------------
    # Nose / tail segment with consistent constants
    # -------------------------------------------------------

    nose = NoseTailSegment(
        segment1.upper_bezier_curve,
        segment1.lower_bezier_curve,
        segment1.boundingbox_curve,
        segment1.boundingbox_dimensions[1],        # b1
        segment1.wingbase_xyz[0],                  # x1 (centre of bb)
        fuselage_constants['grad_multiplier_x_1_nose'],
        f(x_dict['fus_x'][0, 13]),                 # Δx_tip (delta_x_tip_nose)
        fuselage_constants['delta_z_tip_nose'],    # Δz_tip
        f(x_dict['fus_x'][0, 14]),                 # Δz_top_bulge_nose (optimised)
        fuselage_constants['delta_z_bottom_bulge_nose'],
        fuselage_constants['delta_y_bulge_nose'],
        dir=1,
        bulge_factor=fuselage_constants['bulge_factor_nose'],
    )
    
    fuselage = Fuselage(segment1, segment2, nose, fuselage_constants['grad_multiplier_x1_bridge'], fuselage_constants['grad_multiplier_x2_bridge'])  # grad_multiplier_x values
    
    # Create internals
    box_centers = x_dict['xyz_I'][0].detach().cpu().numpy()  # Shape: (n_boxes, 3)
    box_dimensions = x_dict['lwh_I'][0].detach().cpu().numpy()  # Shape: (n_boxes, 3)
    internals = Internals(box_centers, box_dimensions)

    # Internals base placement extracted from pl_I (x, y, z)
    internalsbase_xyz = x_dict['pl_I'][0].detach().cpu().numpy()  # Shape: (3,)
    
    aircraft = Aircraft(wing1, wing2, fuselage, internals,
                       fus_dihedral_front, fus_dihedral_rear,
                       wingbase_xyz1_fus, wingbase_xyz2_fus,
                       internalsbase_xyz, mission)
    
    # ---------------------------------------------
    # Evaluate objective (drag) and constraints
    # ---------------------------------------------

    # --- Drag objective ---
    max_cs_area, fus_surf_area, _ = aircraft.fuselage.getSurfaceAreaAndVolumeTesselation(n_eval_points=10)
    D_fus, _, _, _, _ = aircraft.fuselage.getDrag(rho, mu, V, max_cs_area, fus_surf_area)

    l_total, l1, l2, _, _ = aircraft.getLiftSupplied(V, rho)
    wing_drag = l1 / wing1.getLifttoDragRatio() + l2 / wing2.getLifttoDragRatio()
    total_drag = D_fus + wing_drag

    # Dynamic pressure for normalization
    q_dyn = 0.5 * rho * V ** 2
    norm_drag = total_drag / q_dyn  # nondimensionalized drag

    # Drag objective, same as in forward.py used for optimization
    O_drag = norm_drag**2

    # --- Masses and Lift constraint ---
    wing_mass = wing1.getWingMass(V, rho) + wing2.getWingMass(V, rho)
    fus_mass = aircraft.fuselage.getFirstOrderFuselageMass(l1, l2, fus_surf_area)
    cargo_mass = requirements['cargo_mass'][0].item()
    lift_needed = 9.81 * (fus_mass + wing_mass + cargo_mass)
    C_lift = relative_mse_diff(lift_needed, l_total)

    # --- Geometric & other constraints ---
    C_box_pl = aircraft.checkIfInternalsInsideSurface(res=10)
    C_bb = aircraft.checkBoundingBoxSizeAgreement()

    diff_wx1 = aircraft.wingbase_xyz1 - aircraft.fuselage.primary_segment1.wingbase_xyz
    diff_wx2 = aircraft.wingbase_xyz2 - aircraft.fuselage.primary_segment2.wingbase_xyz
    C_wx = np.linalg.norm(diff_wx1) + np.linalg.norm(diff_wx2)

    diff_di1 = aircraft.dihedral_angle1 - aircraft.fuselage.primary_segment1.dihedral_angle
    diff_di2 = aircraft.dihedral_angle2 - aircraft.fuselage.primary_segment2.dihedral_angle
    C_di = abs(diff_di1) + abs(diff_di2)

    target_vols = requirements['cargo_vols'][0].cpu().numpy()
    actual_vols = np.array(aircraft.internals.getBoxVolumes())
    C_vol = np.linalg.norm((actual_vols - target_vols) / (target_vols + 1e-8))

    overlap_matrix = aircraft.internals.checkOverlap()
    C_overlap = np.linalg.norm(overlap_matrix)

    C_bridge_overlap = 1.0 if aircraft.fuselage.bridge_segment.checkOverlap() else 0.0
    C_convexity = aircraft.fuselage.evaluateConvexity()

    C_self_intersection = aircraft.fuselage.checkSelfIntersection()

    # ---------------------------------------------
    # Compute metrics via forward() for figure text
    # ---------------------------------------------

    # Prepare batched inputs for forward()
    def ensure_batched_1d(t):
        t = t if torch.is_tensor(t) else torch.tensor(t, dtype=torch.float32, device=device)
        if t.dim() == 0:
            t = t.unsqueeze(0)
        return t.to(device).float()

    def ensure_batched_2d(t):
        t = t if torch.is_tensor(t) else torch.tensor(t, dtype=torch.float32, device=device)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        return t.to(device).float()

    # Latent codes
    z_w1_b = ensure_batched_2d(x_dict['z_w1'])
    z_w2_b = ensure_batched_2d(x_dict['z_w2'])
    z_F_b  = ensure_batched_2d(x_dict['z_F'])
    z_I_b  = ensure_batched_2d(x_dict['z_I'])

    # Requirements
    cargo_mass_b = ensure_batched_1d(requirements['cargo_mass'])
    V_b          = ensure_batched_1d(requirements['V'])
    alt_b        = ensure_batched_1d(requirements['alt'])
    cargo_vols_b = ensure_batched_2d(requirements['cargo_vols'])

    # Lift requirements
    l1_req_b = ensure_batched_1d(x_dict['l1_req'].squeeze(-1))
    l2_req_b = ensure_batched_1d(x_dict['l2_req'].squeeze(-1))

    # Placements from fuselage parameters
    pl_w1_b = torch.tensor([[to_float(x_dict['fus_x'][0, 4]),  # wingbase_y_front
                              to_float(x_dict['fus_x'][0, 3])]],  # dihedral_angle_front
                            dtype=torch.float32, device=device)

    pl_w2_b = torch.tensor([[to_float(x_dict['fus_x'][0, 10]),  # wingbase_x_rear
                              to_float(x_dict['fus_x'][0, 11]),  # wingbase_y_rear
                              to_float(x_dict['fus_x'][0, 12]),  # wingbase_z_rear
                              to_float(x_dict['fus_x'][0, 9])]], # dihedral_angle_rear
                            dtype=torch.float32, device=device)

    pl_I_b = ensure_batched_2d(x_dict['pl_I'])  # [1, 3]

    # Call forward in 'measure' mode
    O_mass_t, O_drag_t, C_lift_t, C_box_pl_t, C_bb_t, C_wx_t, C_di_t, C_lift_tol_t, C_wx_tol_t, C_di_tol_t = forward(
        batch_size=1,
        z_w1=z_w1_b, z_w2=z_w2_b, z_F=z_F_b, z_I=z_I_b,
        cargo_mass=cargo_mass_b, V=V_b, alt=alt_b, cargo_vols=cargo_vols_b,
        l1_req=l1_req_b, l2_req=l2_req_b, pl_w1=pl_w1_b, pl_w2=pl_w2_b, pl_I=pl_I_b,
        wing_generator=subsystem_models['wing_generator'],
        fuselage_VAE=subsystem_models['fuselage_VAE'],
        internals_generator=subsystem_models['internals_generator'],
        fuselage_norm_std=subsystem_models['fuselage_norm_std'],
        fuselage_norm_mean=subsystem_models['fuselage_norm_mean'],
        airfoil_batch_generator=subsystem_models['airfoil_batch_generator'],
        airfoil_data_mean_batch=subsystem_models['airfoil_data_mean_batch'],
        airfoil_data_std_batch=subsystem_models['airfoil_data_std_batch'],
        cz_batch=subsystem_models['cz_batch'],
        mode='measure'
    )

    O_mass = float(O_mass_t.detach().cpu().item())
    O_drag = float(O_drag_t.detach().cpu().item())
    C_lift = float(C_lift_t.detach().cpu().item())
    C_box_pl = float(C_box_pl_t.detach().cpu().item())
    C_bb = float(C_bb_t.detach().cpu().item())
    C_wx = float(C_wx_t.detach().cpu().item())
    C_di = float(C_di_t.detach().cpu().item())
    C_lift_tol = float(C_lift_tol_t.detach().cpu().item())
    C_wx_tol = float(C_wx_tol_t.detach().cpu().item())
    C_di_tol = float(C_di_tol_t.detach().cpu().item())

    # Assemble info string for plotting (forward metrics)
    info_text = (
        f"O_mass: {O_mass:.4f}\n"
        f"O_drag: {O_drag:.4f}\n"
        f"C_box_pl: {C_box_pl:.4f}\n"
        f"C_bb: {C_bb:.4f}\n"
        f"C_lift: {C_lift:.4f}   (C_lift_tol: {C_lift_tol:.4f})\n"
        f"C_wx: {C_wx:.4f}   (C_wx_tol: {C_wx_tol:.4f})\n"
        f"C_di: {C_di:.4f}   (C_di_tol: {C_di_tol:.4f})"
    )

    # Log to console as well
    print("Ground-truth evaluation:")
    print(info_text.replace("\n", "  |  "))

    # ---------------------------------------------
    # Print comparison between stored metrics and ground-truth recomputation
    # ---------------------------------------------

    print("\nComparison (stored vs. ground-truth):")

    def fmt(val):
        """Helper to format floats nicely."""
        return f"{val:.4f}" if isinstance(val, (int, float, np.floating)) else str(val)

    metrics = [
        ("Objective", best_objective, O_drag),
        ("C_lift", best_constraints.get('C_lift', np.nan), C_lift),
        ("C_box_pl", best_constraints.get('C_box_pl', np.nan), C_box_pl),
        ("C_bb", best_constraints.get('C_bb', np.nan), C_bb),
        ("C_wx", best_constraints.get('C_wx', np.nan), C_wx),
        ("C_di", best_constraints.get('C_di', np.nan), C_di),
        ("C_vol", best_constraints.get('C_vol', np.nan), C_vol),
        ("C_overlap", best_constraints.get('C_overlap', np.nan), C_overlap),
        ("C_bridge_overlap", best_constraints.get('C_bridge_overlap', np.nan), C_bridge_overlap),
        ("C_convexity", best_constraints.get('C_convexity', np.nan), C_convexity),
        ("C_self_intersection", best_constraints.get('C_self_intersection', np.nan), C_self_intersection),
    ]

    header = f"{'Metric':<18}{'Stored':>12}{'Ground-truth':>16}"
    print(header)
    print("-" * len(header))
    for name, stored_val, gt_val in metrics:
        print(f"{name:<18}{fmt(stored_val):>12}{fmt(gt_val):>16}")


    # ---------------------------------------------
    # Plot aircraft and overlay info in SAME figure
    # ---------------------------------------------

    res = 20
    fig, ax = aircraft.plot(res)
    limits = 1.5
    ax.set_xlim(-limits, limits)
    ax.set_ylim(-limits, limits)
    ax.set_zlim(-limits, limits)

    # Improve aesthetics (white background, no panes)
    fig.set_size_inches(16, 8)
    fig.patch.set_facecolor('white')
    ax.patch.set_facecolor('white')
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    # Add text inside the same figure (top-left)
    info_handle = fig.text(0.02, 0.98, info_text, fontsize=10, va='top', ha='left')

    # If feasible solutions exist, add slider to browse them
    if feasible is not None and feasible['z_w1'].shape[0] > 0:
        n = feasible['z_w1'].shape[0]

        # Helper to build x_dict for a given feasible index i
        def get_xd(i):
            i = int(max(0, min(n-1, i)))
            return {
                'z_w1': feasible['z_w1'][i:i+1],
                'z_w2': feasible['z_w2'][i:i+1],
                'z_F':  feasible['z_F'][i:i+1],
                'z_I':  feasible['z_I'][i:i+1],
                'l1_req': feasible['l1_req'][i:i+1].squeeze(-1),
                'l2_req': feasible['l2_req'][i:i+1].squeeze(-1),
                'pl_w1': feasible['pl_w1'][i:i+1],
                'pl_w2': feasible['pl_w2'][i:i+1],
                'pl_I': feasible['pl_I'][i:i+1],
            }

        # Builder that reconstructs and draws aircraft for given index
        def draw_idx(idx):
            xd = get_xd(idx)
            # Recompute wings/fuselage/internals from latent codes
            chord1_t, span1_t, Cl1_t, airfoil_points1_t, aoas1_t = wing_inference(
                subsystem_models['wing_generator'], subsystem_models['airfoil_generator'],
                subsystem_models['airfoil_data_mean'], subsystem_models['airfoil_data_std'],
                subsystem_models['cz'], xd['z_w1'], requirements['V'], requirements['alt'], xd['l1_req']
            )
            chord2_t, span2_t, Cl2_t, airfoil_points2_t, aoas2_t = wing_inference(
                subsystem_models['wing_generator'], subsystem_models['airfoil_generator'],
                subsystem_models['airfoil_data_mean'], subsystem_models['airfoil_data_std'],
                subsystem_models['cz'], xd['z_w2'], requirements['V'], requirements['alt'], xd['l2_req']
            )
            fus_x_loc = fuselage_inference(
                subsystem_models['fuselage_VAE'], subsystem_models['fuselage_norm_std'],
                subsystem_models['fuselage_norm_mean'], xd['z_F'], enable_gradients=False
            )
            xyz_I_loc, lwh_I_loc = internals_inference_batched(
                subsystem_models['internals_generator'], xd['z_I'], requirements['cargo_vols']
            )
            wing1_loc = BezWing(airfoil_points1_t[0], float(aoas1_t[0]), float(chord1_t[0]), float(span1_t[0]), float(Cl1_t[0]))
            wing2_loc = BezWing(airfoil_points2_t[0], float(aoas2_t[0]), float(chord2_t[0]), float(span2_t[0]), float(Cl2_t[0]))
            b_front = float(fus_x_loc[0, 0]); a_front = b_front / fuselage_constants['aspect_ratio_front']
            b_rear  = float(fus_x_loc[0, 6]); a_rear  = b_rear  / fuselage_constants['aspect_ratio_rear']
            seg1 = PrimarySegment([a_front, b_front], float(fus_x_loc[0, 1]), float(fus_x_loc[0, 2]), float(fus_x_loc[0, 3]), [0.0, float(fus_x_loc[0, 4]), 0.0], float(fus_x_loc[0, 5]))
            seg2 = PrimarySegment([a_rear,  b_rear ], float(fus_x_loc[0, 7]), float(fus_x_loc[0, 8]), float(fus_x_loc[0, 9]), [float(fus_x_loc[0,10]), float(fus_x_loc[0,11]), float(fus_x_loc[0,12])], float(fus_x_loc[0, 5]))
            nose = NoseTailSegment(seg1.upper_bezier_curve, seg1.lower_bezier_curve, seg1.boundingbox_curve, seg1.boundingbox_dimensions[1], seg1.wingbase_xyz[0], fuselage_constants['grad_multiplier_x_1_nose'], float(fus_x_loc[0,13]), fuselage_constants['delta_z_tip_nose'], float(fus_x_loc[0,14]), fuselage_constants['delta_z_bottom_bulge_nose'], fuselage_constants['delta_y_bulge_nose'], dir=1, bulge_factor=fuselage_constants['bulge_factor_nose'])
            fus_loc = Fuselage(seg1, seg2, nose, fuselage_constants['grad_multiplier_x1_bridge'], fuselage_constants['grad_multiplier_x2_bridge'])
            internals_loc = Internals(xyz_I_loc[0].detach().cpu().numpy(), lwh_I_loc[0].detach().cpu().numpy())
            dihedral1 = float(seg1.dihedral_angle); dihedral2 = float(seg2.dihedral_angle)
            wingbase1 = seg1.wingbase_xyz; wingbase2 = seg2.wingbase_xyz
            internalsbase = xd['pl_I'][0].cpu().numpy()
            ac_loc = Aircraft(wing1_loc, wing2_loc, fus_loc, internals_loc, dihedral1, dihedral2, wingbase1, wingbase2, internalsbase, mission)
            ax.clear()
            ac_loc.plot(res, ax=ax, fig=fig)
            ax.set_xlim(-limits, limits)
            ax.set_ylim(-limits, limits)
            ax.set_zlim(-limits, limits)
            # Update metrics text via forward()
            O_mass_t, O_drag_t, C_lift_t, C_box_pl_t, C_bb_t, C_wx_t, C_di_t, C_lift_tol_t, C_wx_tol_t, C_di_tol_t = forward(
                batch_size=1,
                z_w1=xd['z_w1'], z_w2=xd['z_w2'], z_F=xd['z_F'], z_I=xd['z_I'],
                cargo_mass=requirements['cargo_mass'], V=requirements['V'], alt=requirements['alt'], cargo_vols=requirements['cargo_vols'],
                l1_req=xd['l1_req'], l2_req=xd['l2_req'], pl_w1=torch.tensor([[wingbase1[1], dihedral1]], dtype=torch.float32),
                pl_w2=torch.tensor([[wingbase2[0], wingbase2[1], wingbase2[2], dihedral2]], dtype=torch.float32), pl_I=xd['pl_I'],
                wing_generator=subsystem_models['wing_generator'], fuselage_VAE=subsystem_models['fuselage_VAE'], internals_generator=subsystem_models['internals_generator'],
                fuselage_norm_std=subsystem_models['fuselage_norm_std'], fuselage_norm_mean=subsystem_models['fuselage_norm_mean'],
                airfoil_batch_generator=subsystem_models['airfoil_batch_generator'], airfoil_data_mean_batch=subsystem_models['airfoil_data_mean_batch'], airfoil_data_std_batch=subsystem_models['airfoil_data_std_batch'], cz_batch=subsystem_models['cz_batch'],
                mode='measure')
            info_text_new = (
                f"O_mass: {float(O_mass_t.detach().cpu().item()):.4f}\n"
                f"O_drag: {float(O_drag_t.detach().cpu().item()):.4f}\n"
                f"C_box_pl: {float(C_box_pl_t.detach().cpu().item()):.4f}\n"
                f"C_bb: {float(C_bb_t.detach().cpu().item()):.4f}\n"
                f"C_lift: {float(C_lift_t.detach().cpu().item()):.4f}   (C_lift_tol: {float(C_lift_tol_t.detach().cpu().item()):.4f})\n"
                f"C_wx: {float(C_wx_t.detach().cpu().item()):.4f}   (C_wx_tol: {float(C_wx_tol_t.detach().cpu().item()):.4f})\n"
                f"C_di: {float(C_di_t.detach().cpu().item()):.4f}   (C_di_tol: {float(C_di_tol_t.detach().cpu().item()):.4f})"
            )
            info_handle.set_text(info_text_new)
            fig.canvas.draw_idle()

        # Slider to choose design index (default to last = best feasible typically)
        ax_idx = plt.axes([0.25, 0.03, 0.5, 0.02])
        s_idx = Slider(ax_idx, 'Feasible idx', 0, n-1, valinit=n-1, valstep=1)
        s_idx.on_changed(lambda val: draw_idx(int(val)))

    # Adjust viewing angle for nicer perspective
    ax.view_init(elev=20, azim=45)
    plt.show()

def find_npz_in_dir(directory: str) -> str:
    """Finds the first .npz file in a directory."""
    for file in os.listdir(directory):
        if file.endswith(".npz"):
            return os.path.join(directory, file)
    raise FileNotFoundError(f"No .npz file found in directory: {directory}")

if __name__ == "__main__":
    # ---------------------------------------------------------
    #  Build interactive selector for wandb runs
    # ---------------------------------------------------------
    from matplotlib.widgets import RadioButtons

    entity = WANDB_ENTITY
    if not entity:
        raise ValueError("WANDB_ENTITY environment variable is not set, and no default is provided in the script.")

    project = WANDB_PROJECT
    
    print(f"Fetching runs from wandb project: {entity}/{project}")
    api = wandb.Api(timeout=19)
    
    try:
        # Filter runs by group if WANDB_GROUP is specified
        if WANDB_GROUP:
            print(f"Filtering runs by group: {WANDB_GROUP}")
            runs = api.runs(f"{entity}/{project}", filters={"group": WANDB_GROUP})
        else:
            runs = api.runs(f"{entity}/{project}")
    except wandb.errors.CommError as e:
        raise RuntimeError(f"Could not fetch runs from wandb project '{entity}/{project}'. Make sure you are logged in ('wandb login') and the project exists.") from e

    run_map = {} # Maps display name to artifact
    for run in runs: # runs are newest first
        for art in run.logged_artifacts():
            if art.type == ARTIFACT_TYPE:
                display_name = f"{run.name} ({run.state})"
                
                # If display_name is not unique, append part of run_id
                if display_name in run_map:
                    display_name = f"{run.name} ({run.id[-6:]}, {run.state})"
                
                run_map[display_name] = art
                break # Found the artifact for this run

    if not run_map:
        raise RuntimeError(f"No artifacts of type '{ARTIFACT_TYPE}' found in wandb project '{entity}/{project}'.")

    labels = list(run_map.keys())

    # minimal selector UI, separate from aircraft plots
    fig_sel = plt.figure("Select optimisation run")
    
    # Calculate number of columns needed (max 30 per column, up to 5 columns)
    max_per_column = 30
    n_columns = min(5, (len(labels) + max_per_column - 1) // max_per_column)
    if n_columns == 0: n_columns = 1
    
    # Split labels into columns (newest first, going down then across)
    labels_per_column = []
    for col_idx in range(n_columns):
        col_labels = []
        for row_idx in range(max_per_column):
            global_idx = row_idx * n_columns + col_idx
            if global_idx < len(labels):
                col_labels.append(labels[global_idx])
        labels_per_column.append(col_labels)  # Always add the column, even if empty
    
    radio_buttons = []
    for col_idx, col_labels in enumerate(labels_per_column):
        col_width = 0.8 / n_columns  # Use 80% of figure width, divided by total columns
        col_left = 0.1 + col_idx * col_width  # Start at 10% from left
        
        ax_radio = plt.axes([col_left, 0.1, col_width * 0.8, 0.8])  # [left, bottom, width, height]
        
        # Skip creating RadioButtons if there are no labels for this column
        if not col_labels:
            ax_radio.set_visible(False)
            continue
        
        radio = RadioButtons(ax_radio, col_labels)
        
        ax_radio.spines['top'].set_visible(False)
        ax_radio.spines['right'].set_visible(False)
        ax_radio.spines['bottom'].set_visible(False)
        ax_radio.spines['left'].set_visible(False)
        
        radio_buttons.append(radio)

    def on_select(label):
        # On every selection: generate plots for chosen run
        artifact = run_map[label]
        print(f"Downloading artifact for run '{label}'...")
        try:
            # this will block until download is complete
            artifact_dir = artifact.download()
            npz_path = find_npz_in_dir(artifact_dir)
            print(f"Artifact downloaded to: {artifact_dir}, using file {os.path.basename(npz_path)}")
            load_and_plot_best_aircraft(npz_path)
        except Exception as e:
            print(f"Error plotting '{label}':", e)

    # Connect all radio button groups to the same handler
    for radio in radio_buttons:
        radio.on_clicked(on_select)

    # Initial plot for the first entry to provide immediate feedback
    if labels:
        initial_label = labels[0]
        print(f"Plotting initial run: {initial_label}")
        on_select(initial_label)

    plt.show()




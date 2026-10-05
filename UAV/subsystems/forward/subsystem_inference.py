import sys
import os
import json
import torch

# Add project root to path for UAV.* imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.subsystems.wing_model.wing_generator import Generator as WingGenerator
from UAV.subsystems.fuselage_model.fuselage_ae import VAE as FuselageVAE
from UAV.subsystems.internals_model.autoregressive_generator import AutoRegressiveBoxGenerator as InternalsGenerator
from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator, initialize_cebgan_batch_generator

from UAV.geometry.mission import Mission, BatchMission
from UAV.geometry.primarysegment import BatchPrimarySegment
from UAV.geometry.fuselage import BatchFuselage
from UAV.geometry.nosetail import BatchNoseTailSegment
from UAV.geometry.internals import BatchInternals

# ------------------------------------------------------------
#              Import Fuselage model classes + files 
# ------------------------------------------------------------

from UAV.subsystems.fuselage_model.fuselage_ae import VAE, IO_DIM, LATENT_DIM, fuselage_constants, train_columns

z_fuselage_dim = LATENT_DIM
x_fuselage_dim = IO_DIM

# ------------------------------------------------------------
#              Glue Models for easy Inference
# ------------------------------------------------------------

def fuselage_inference(fuselage_VAE, fuselage_norm_std, fuselage_norm_mean, z_fuselage, enable_gradients=True):
   
    device = z_fuselage.device
    z_fuselage = z_fuselage.to(device)

    tol = 5e-2
    offending_indices = torch.where((z_fuselage < -3.5 - tol) | (z_fuselage > 3.5 + tol))
    assert len(offending_indices[0]) == 0, f"z_fuselage should be between -3.5 and 3.5 as was trained on z_fuselage = z ~ N(0,1), found values {z_fuselage[offending_indices]}"

    if enable_gradients:
        original_fuselage_VAE_state = fuselage_VAE.training
        fuselage_VAE.train()

    x_fuselage_normalized = fuselage_VAE.decode(z_fuselage)

    x_fuselage = x_fuselage_normalized * fuselage_norm_std.to(device) + fuselage_norm_mean.to(device)

    if enable_gradients:
        fuselage_VAE.train(original_fuselage_VAE_state)

    return x_fuselage                 

def create_fuselage_batch(x_fuselage, initialize=False):
    
    device = x_fuselage.device
    fuselage_dict = {col: x_fuselage[:, i].to(device) for i, col in enumerate(train_columns)}
    
    ones = torch.ones_like(fuselage_dict['wingbase_y_front'])        # tensor of ones with batch size --> used for constants

    fus_boundingbox1 = torch.stack([
        # a from b via fixed aspect ratio
        fuselage_dict['boundingbox_b_front'] / fuselage_constants['aspect_ratio_front'],
        fuselage_dict['boundingbox_b_front']
    ]).to(device)


    fus_boundingbox2 = torch.stack([
        fuselage_dict['boundingbox_b_rear'] / fuselage_constants['aspect_ratio_rear'],
        fuselage_dict['boundingbox_b_rear']
    ]).to(device)
    
    Z_roof1 = fuselage_dict['Z_roof_front'].to(device)
    Z_floor1 = fuselage_dict['Z_floor_front'].to(device)
    fus_dihedral_angle1 = fuselage_dict['dihedral_angle_front'].to(device)

    Z_roof2 = fuselage_dict['Z_roof_rear'].to(device)
    Z_floor2 = fuselage_dict['Z_floor_rear'].to(device)
    fus_dihedral_angle2 = fuselage_dict['dihedral_angle_rear'].to(device)
    
    fus_wingbase_xyz1 = torch.stack([
        fuselage_constants['wingbase_x_front'] * ones,             # Using constant because front wingbase is fixed at x = 0
        fuselage_dict['wingbase_y_front'],
        fuselage_constants['wingbase_z_front'] * ones              # Using constant because front wingbase is fixed at z = 0
    ]).to(device)

    fus_wingbase_xyz2 = torch.stack([
        fuselage_dict['wingbase_x_rear'], 
        fuselage_dict['wingbase_y_rear'],
        fuselage_dict['wingbase_z_rear']   
    ]).to(device)
    
    grad_multiplier1 = fuselage_dict['grad_multiplier_front'].to(device)
    grad_multiplier2 = grad_multiplier1                                      # these are the same for now

    grad_multiplier_x1_bridge = fuselage_constants['grad_multiplier_x1_bridge'] * ones
    grad_multiplier_x2_bridge = fuselage_constants['grad_multiplier_x2_bridge'] * ones
    
    primary_segments1 = BatchPrimarySegment(fus_boundingbox1, Z_roof1, Z_floor1, fus_dihedral_angle1, fus_wingbase_xyz1, grad_multiplier1, initialize=initialize)
    primary_segments2 = BatchPrimarySegment(fus_boundingbox2, Z_roof2, Z_floor2, fus_dihedral_angle2, fus_wingbase_xyz2, grad_multiplier2, initialize=initialize)


    nose = None

    if initialize:

        nose_grad_multiplier_x1 = fuselage_constants['grad_multiplier_x_1_nose'] * ones
        Δz_bottom_bulge = fuselage_constants['delta_z_bottom_bulge_nose'] * ones
        Δy_bulge = fuselage_constants['delta_y_bulge_nose'] * ones
        Δz_tip = fuselage_constants['delta_z_tip_nose'] * ones
        bulge_factor =  fuselage_constants['bulge_factor_nose'] * ones
        Δx_tip = fuselage_dict['delta_x_tip_nose']
        Δz_top_bulge = fuselage_dict['delta_z_top_bulge_nose']
        dir = ones

        nose = BatchNoseTailSegment(primary_segments1.upper_bezier_curve, primary_segments1.lower_bezier_curve, primary_segments1.boundingbox_curve, 
                                    primary_segments1.boundingbox_dimensions[1], primary_segments1.wingbase_xyz[0], nose_grad_multiplier_x1, 
                                    Δx_tip, Δz_tip, Δz_top_bulge, Δz_bottom_bulge, Δy_bulge,
                                    dir, bulge_factor, initialize=initialize)
    

    fuselages = BatchFuselage(primary_segments1, primary_segments2, nose, grad_multiplier_x1_bridge, grad_multiplier_x2_bridge, initialize=initialize)

    return fuselages


# ------------------------------------------------------------
#              Import Wing model classes + files 
# ------------------------------------------------------------

from UAV.subsystems.wing_model.wing_generator import Generator, Z_WING_DIM, G_WING_REQUIREMENTS_DIM, G_WING_OUTPUT_DIM
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims, lift_req_lims, chord_lims, span_lims, Cl_lims, Re_lims, Ma_lims

# ------------------------------------------------------------
#          Airfoil Generator model classes + files 
# ------------------------------------------------------------

from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator, initialize_cebgan_batch_generator, perform_cebgan_inference, perform_cebgan_batch_inference

noise_type = 'none'

# ------------------------------------------------------------
#              Glued Wing + Airfoil Inference
# ------------------------------------------------------------

def wing_inference_batched(wing_generator, airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch, z_W, V, alt, lift_req):
    
    device = z_W.device
    z_W = z_W.to(device)
    V = V.to(device)
    alt = alt.to(device)
    lift_req = lift_req.to(device)

    # 1) Perform Inference on main wing model to determine chord, Lift and Cl

    # if device error occurs --> go to wing_generator.py and set device to mps/cpu
    x_wing_batch = wing_generator.forward(z_W, V, alt, lift_req)
    chord = x_wing_batch[:,0]
    span = x_wing_batch[:, 1]
    Cl = x_wing_batch[:, 2]

    # 2) Compute Ma + Re
    mission = BatchMission(V, alt)
    rho, mu, a = mission.getDensityViscositySpeedofSound()

    Ma = V/a
    Re = rho * V * chord / mu


    # 3) Perform Inference on Airfoil model using Ma, Re, Cl to determine airfoil points and aoas
    airfoil_points, aoas = perform_cebgan_batch_inference(airfoil_batch_generator, airfoil_data_mean_batch.to(device), airfoil_data_std_batch.to(device), cz_batch.to(device), Ma, Re, Cl, noise_type)

    return chord, span, Cl, airfoil_points, aoas


# non-batched version (e.g. for plotting a single design)
def wing_inference(wing_generator, airfoil_generator, airfoil_data_mean, airfoil_data_std, cz, z_W, V, alt, lift_req):

    device = z_W.device
    x_wing_batch = wing_generator.forward(z_W, V, alt, lift_req)
    chord = x_wing_batch[:,0]
    span = x_wing_batch[:, 1]
    Cl = x_wing_batch[:, 2]

    # BatchMission, it works on tensors
    mission = BatchMission(V, alt)
    rho, mu, a = mission.getDensityViscositySpeedofSound()

    Ma = V/a
    Re = rho * V * chord / mu

    Ma_float = Ma.item()
    Re_float = Re.item()
    Cl_float = Cl.item()

    airfoil_data_mean_np = airfoil_data_mean.cpu().numpy()
    airfoil_data_std_np = airfoil_data_std.cpu().numpy()

    # CEBGAN inference is on CPU
    airfoil_points, aoas = perform_cebgan_inference(airfoil_generator, airfoil_data_mean_np, airfoil_data_std_np, cz, Ma_float, Re_float, Cl_float, noise_type)

    return chord, span, Cl, airfoil_points, aoas


# ------------------------------------------------------------
#         Internals Model Inference + Clean-up step
# ------------------------------------------------------------

from UAV.subsystems.internals_model.autoregressive_generator import AutoRegressiveBoxGenerator, volume_limits
from UAV.subsystems.internals_model.inference_optimized import batch_optimized_inference

def internals_inference_batched(internals_generator, z_internals, vol_req):

    if torch.any(torch.isnan(z_internals)):
        raise ValueError("z_internals is nan")
    if torch.any(torch.isnan(vol_req)):
        raise ValueError("vol_req is nan")

    internals_generator.eval()

    # perform inference and subsequent clean-up gradient descent steps
    xyz, lwh = batch_optimized_inference(internals_generator, vol_req, z_internals)

    return xyz, lwh


def load_subsystem_models(device, parent_dir, use_no_sn_fuselage=False, legacy_fuselage_norm_params=False):
    """Load all pretrained subsystem models into a dict. parent_dir is the UAV folder.
    legacy_fuselage_norm_params uses the older SN norm params (ablation table)."""
    models = {}
    
    # Wing Generator
    wing_generator = WingGenerator(device=device).to(device)
    wing_generator.load_state_dict(torch.load(os.path.join(parent_dir, "subsystems", "wing_model", "wing_generator.pth"), map_location=device), strict=False)
    wing_generator.eval()
    models['wing_generator'] = wing_generator

    # Fuselage VAE
    fuselage_VAE = FuselageVAE(device=device, use_spectral_norm=not use_no_sn_fuselage).to(device)
    fuselage_model_filename = "fuselage_vae_noSN.pth" if use_no_sn_fuselage else "fuselage_vae.pth"
    fuselage_VAE.load_state_dict(torch.load(os.path.join(parent_dir, "subsystems", "fuselage_model", fuselage_model_filename), map_location=device))
    fuselage_VAE.eval()
    # only the decoder is used
    for param in fuselage_VAE.encoder.parameters():
        param.requires_grad = False
    for param in fuselage_VAE.fc_mu.parameters():
        param.requires_grad = False
    for param in fuselage_VAE.fc_logvar.parameters():
        param.requires_grad = False
    models['fuselage_VAE'] = fuselage_VAE

    # Internals Generator
    internals_generator = InternalsGenerator(device=device).to(device)
    internals_generator.load_state_dict(torch.load(os.path.join(parent_dir, "subsystems", "internals_model", "box_arrangement_model.pth"), map_location=device))
    internals_generator.eval()
    models['internals_generator'] = internals_generator

    # Airfoil Generators (batch and non-batch)
    airfoil_generator, airfoil_data_mean_np, airfoil_data_std_np, cz_raw = initialize_cebgan_generator()
    models['airfoil_generator'] = airfoil_generator.to(device)
    models['airfoil_data_mean'] = torch.tensor(airfoil_data_mean_np, dtype=torch.float32, device=device)
    models['airfoil_data_std'] = torch.tensor(airfoil_data_std_np, dtype=torch.float32, device=device)
    models['cz'] = torch.tensor(cz_raw, dtype=torch.int, device=device)

    airfoil_batch_generator, airfoil_data_mean_batch_np, airfoil_data_std_batch_np, cz_batch_raw = initialize_cebgan_batch_generator()
    models['airfoil_batch_generator'] = airfoil_batch_generator.to(device)
    models['airfoil_data_mean_batch'] = airfoil_data_mean_batch_np.to(device=device, dtype=torch.float32)
    models['airfoil_data_std_batch'] = airfoil_data_std_batch_np.to(device=device, dtype=torch.float32)
    models['cz_batch'] = torch.tensor(cz_batch_raw, dtype=torch.int, device=device)

    # Fuselage normalization parameters
    fuselage_model_dir = os.path.join(parent_dir, "subsystems", "fuselage_model")
    if legacy_fuselage_norm_params and not use_no_sn_fuselage:
        norm_params_filename = "fuselage_norm_params_legacy.json"
    elif use_no_sn_fuselage:
        norm_params_filename = "fuselage_norm_params_noSN.json"
    else:
        norm_params_filename = "fuselage_norm_params.json"
    with open(os.path.join(fuselage_model_dir, norm_params_filename), "r") as f:
        fuselage_norm_params = json.load(f)
    models['fuselage_norm_std'] = torch.tensor(fuselage_norm_params["std"], device=device)
    models['fuselage_norm_mean'] = torch.tensor(fuselage_norm_params["mean"], device=device)
    
    print("All subsystem models loaded.")
    return models
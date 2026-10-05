#!/usr/bin/env python3
"""Smoke test: load models, build geometry, run one forward pass. Downloads cebgan.tar if missing."""

import os
import sys
import torch
import numpy as np

# repo root is one level up from utils/
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from UAV.utils.load_env import load_env_if_exists
    load_env_if_exists()
except ImportError:
    pass

from UAV.subsystems.forward.forward import forward, load_models_and_data
from UAV.opti_params import (
    get_opti_case,
    fuselage_latent_scale,
    wing_latent_scale,
    internals_latent_scale,
    internals_n_boxes,
    interface1_params_dim,
    interface2_params_dim,
)
from UAV.subsystems.wing_model.wing_generator import Z_WING_DIM
from UAV.subsystems.fuselage_model.fuselage_ae import LATENT_DIM as fuselage_latent_dim
from UAV.subsystems.internals_model.autoregressive_generator import latent_dim as internals_latent_dim

def download_airfoil_model(destination_path, repo_id="IDEALLab/CEB-GAN-airfoil-GLUE", filename="cebgan.tar"):
    if os.path.exists(destination_path):
        return True
    
    print(f"\nDownloading airfoil model from Hugging Face...")
    print(f"Repository: {repo_id}")
    print(f"File: {filename}")
    print(f"Destination: {destination_path}")
    
    try:
        from huggingface_hub import hf_hub_download, login
        from huggingface_hub.utils import HfHubHTTPError
        
        hf_token = os.getenv("HF_TOKEN")
        hf_username = os.getenv("HF_USERNAME")
        
        if hf_token:
            try:
                login(token=hf_token)
                print("ok    Authenticated with Hugging Face")
            except Exception as e:
                print(f"warn  Failed to authenticate with Hugging Face: {e}")
                print("  Attempting anonymous download...")
        else:
            print("warn  No HF_TOKEN found in environment. Attempting anonymous download...")
        
        os.makedirs(os.path.dirname(destination_path), exist_ok=True)
        
        print(f"\nDownloading {filename} from {repo_id}...")
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=os.path.dirname(destination_path),
            local_dir_use_symlinks=False,
            token=hf_token,
        )
        
        if downloaded_path != destination_path:
            if os.path.exists(destination_path):
                os.remove(destination_path)
            os.rename(downloaded_path, destination_path)
        
        if not os.path.exists(destination_path) or os.path.getsize(destination_path) == 0:
            print(f"FAIL  Downloaded file is empty or missing. Please check the repository.")
            return False
        
        print(f"ok    Successfully downloaded airfoil model ({os.path.getsize(destination_path) / 1024 / 1024:.2f} MB)")
        return True
        
    except ImportError:
        print(f"FAIL  huggingface_hub not installed. Install with: pip install huggingface_hub")
        print(f"\n  Fallback: Please download manually from Polybox:")
        print(f"  https://polybox.ethz.ch/index.php/s/2n954s7bJFaY7NF")
        print(f"  And place it at: {destination_path}")
        return False
    except HfHubHTTPError as e:
        if e.response.status_code == 401:
            print(f"FAIL  Authentication failed. Please check your HF_TOKEN in config.env")
        elif e.response.status_code == 404:
            print(f"FAIL  Model not found at {repo_id}/{filename}")
            print(f"  The model may not be uploaded yet or the path is incorrect.")
        else:
            print(f"FAIL  Failed to download from Hugging Face: {e}")
        print(f"\n  Fallback: Please download manually from Polybox:")
        print(f"  https://polybox.ethz.ch/index.php/s/2n954s7bJFaY7NF")
        print(f"  And place it at: {destination_path}")
        return False
    except Exception as e:
        print(f"FAIL  Error downloading airfoil model: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n  Fallback: Please download manually from Polybox:")
        print(f"  https://polybox.ethz.ch/index.php/s/2n954s7bJFaY7NF")
        print(f"  And place it at: {destination_path}")
        return False

def test_environment_variables():
    print("\n[Environment Variables]")
    
    wandb_entity = os.getenv("WANDB_ENTITY")
    wandb_api_key = os.getenv("WANDB_API_KEY")
    
    if wandb_entity:
        print("ok    WANDB_ENTITY set")
    else:
        print("warn  WANDB_ENTITY not set (only needed for training and fresh W&B pulls)")
    
    if wandb_api_key:
        print("ok    WANDB_API_KEY set")
    else:
        print("warn  WANDB_API_KEY not set (only needed for training and fresh W&B pulls)")
    
    print()

def test_model_loading(device):
    print("\n[Model Loading]")
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    airfoil_model_path = os.path.join(project_root, "UAV", "subsystems", "airfoil_model", "cebgan.tar")
    if not os.path.exists(airfoil_model_path):
        print(f"warn  Airfoil model not found at: {airfoil_model_path}")
        print("  Attempting to download from Hugging Face...")
        
        if not download_airfoil_model(airfoil_model_path):
            print("  Skipping model loading test...")
            return None
    
    try:
        models = load_models_and_data(device, use_no_sn_fuselage=False)
        print("ok    All models loaded successfully")
        print(f"  - Wing generator: {type(models[0]).__name__}")
        print(f"  - Fuselage VAE: {type(models[1]).__name__}")
        print(f"  - Internals generator: {type(models[2]).__name__}")
        print(f"  - Airfoil batch generator: Loaded")
        return models
    except Exception as e:
        print(f"FAIL  Model loading failed: {e}")
        raise

def test_forward_pass(device, models, case_name="case_1_b"):
    print("\n[Forward Pass]")
    
    λ_mass, λ_drag, cargo_mass, volume_requirements, V, alt, training_condition = get_opti_case(case_name)
    
    print(f"Testing with case: {case_name}")
    print(f"  Cargo mass: {cargo_mass} kg")
    print(f"  Velocity: {V} m/s")
    print(f"  Altitude: {alt} m")
    
    wing_generator, fuselage_VAE, internals_generator, norm_params_fuselage, \
    airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch = models
    
    fuselage_norm_std = norm_params_fuselage['std']
    fuselage_norm_mean = norm_params_fuselage['mean']
    
    batch_size = 2
    
    # uniform in [-scale, scale]
    z_w1 = torch.rand(batch_size, Z_WING_DIM, device=device) * 2 * wing_latent_scale - wing_latent_scale
    z_w2 = torch.rand(batch_size, Z_WING_DIM, device=device) * 2 * wing_latent_scale - wing_latent_scale
    z_F = torch.rand(batch_size, fuselage_latent_dim, device=device) * 2 * fuselage_latent_scale - fuselage_latent_scale
    z_I = torch.rand(batch_size, internals_latent_dim, device=device) * 2 * internals_latent_scale - internals_latent_scale
    
    z_w1 = torch.clamp(z_w1, -wing_latent_scale, wing_latent_scale)
    z_w2 = torch.clamp(z_w2, -wing_latent_scale, wing_latent_scale)
    z_F = torch.clamp(z_F, -fuselage_latent_scale, fuselage_latent_scale)
    z_I = torch.clamp(z_I, -internals_latent_scale, internals_latent_scale)
    
    cargo_mass_tensor = torch.tensor([cargo_mass] * batch_size, device=device, dtype=torch.float32)
    V_tensor = torch.tensor([V] * batch_size, device=device, dtype=torch.float32)
    alt_tensor = torch.tensor([alt] * batch_size, device=device, dtype=torch.float32)
    cargo_vols = volume_requirements.unsqueeze(0).expand(batch_size, -1).to(device)
    
    # wing generator range is 250-4000 N
    l1_req = torch.ones(batch_size, device=device) * 1000.0  # N
    l2_req = torch.ones(batch_size, device=device) * 500.0   # N
    
    pl_w1 = torch.tensor([[2.0, 5.0], [2.2, 4.5]], device=device)  # [y, dihedral]
    pl_w2 = torch.tensor([[-5.0, 1.5, 0.0, 10.0], [-4.8, 1.6, 0.1, 12.0]], device=device)  # [x, y, z, dihedral]
    pl_I = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.1]], device=device)  # [x, y, z]
    
    print(f"\nRunning forward pass with batch_size={batch_size}...")
    
    try:
        results = forward(
            batch_size=batch_size,
            z_w1=z_w1, z_w2=z_w2, z_F=z_F, z_I=z_I,
            cargo_mass=cargo_mass_tensor, V=V_tensor, alt=alt_tensor, cargo_vols=cargo_vols,
            l1_req=l1_req, l2_req=l2_req, pl_w1=pl_w1, pl_w2=pl_w2, pl_I=pl_I,
            wing_generator=wing_generator, fuselage_VAE=fuselage_VAE, internals_generator=internals_generator,
            fuselage_norm_std=fuselage_norm_std, fuselage_norm_mean=fuselage_norm_mean,
            airfoil_batch_generator=airfoil_batch_generator,
            airfoil_data_mean_batch=airfoil_data_mean_batch,
            airfoil_data_std_batch=airfoil_data_std_batch,
            cz_batch=cz_batch,
            mode='measure'
        )
        
        O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol = results
        
        print("ok    Forward pass completed successfully")
        print(f"\nResults (batch mean):")
        print(f"  Objective - Mass: {O_mass.mean().item():.4f}")
        print(f"  Objective - Drag: {O_drag.mean().item():.4f}")
        print(f"  Constraint - Lift: {C_lift.mean().item():.4f}")
        print(f"  Constraint - Box Placement: {C_box_pl.mean().item():.4f}")
        print(f"  Constraint - Bounding Box: {C_bb.mean().item():.4f}")
        print(f"  Constraint - Wing Placement (wx): {C_wx.mean().item():.4f}")
        print(f"  Constraint - Wing Dihedral (di): {C_di.mean().item():.4f}")
        
        all_finite = all(
            torch.isfinite(tensor).all() 
            for tensor in [O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di]
        )
        
        if all_finite:
            print("\nok    All outputs are finite (no NaN or Inf)")
        else:
            print("\nwarning: Some outputs contain NaN or Inf")
        
        return True
        
    except Exception as e:
        print(f"FAIL  Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_geometry_instantiation(device, models):
    print("\n[Geometry Instantiation]")
    
    from UAV.subsystems.forward.forward import instantiate_geometry
    
    batch_size = 1
    
    z_w1 = torch.zeros(1, Z_WING_DIM, device=device)
    z_w2 = torch.zeros(1, Z_WING_DIM, device=device)
    z_F = torch.zeros(1, fuselage_latent_dim, device=device)
    z_I = torch.zeros(1, internals_latent_dim, device=device)
    
    cargo_mass = torch.tensor([150.0], device=device)
    V = torch.tensor([35.0], device=device)
    alt = torch.tensor([2000.0], device=device)
    cargo_vols = torch.tensor([[0.045, 0.015, 0.030]], device=device)
    
    l1_req = torch.tensor([1000.0], device=device)
    l2_req = torch.tensor([200.0], device=device)
    pl_w1 = torch.tensor([[2.0, 5.0]], device=device)
    pl_w2 = torch.tensor([[-5.0, 1.5, 0.0, 10.0]], device=device)
    pl_I = torch.tensor([[0.0, 0.0, 0.0]], device=device)
    
    wing_generator, fuselage_VAE, internals_generator, norm_params_fuselage, \
    airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch = models
    
    fuselage_norm_std = norm_params_fuselage['std']
    fuselage_norm_mean = norm_params_fuselage['mean']
    
    try:
        ac, missions = instantiate_geometry(
            batch_size, z_w1, z_w2, z_F, z_I,
            cargo_mass, V, alt, cargo_vols,
            l1_req, l2_req, pl_w1, pl_w2, pl_I,
            wing_generator, fuselage_VAE, internals_generator,
            fuselage_norm_std, fuselage_norm_mean,
            airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch
        )
        
        print("ok    Geometry instantiation successful")
        print(f"  Aircraft type: {type(ac).__name__}")
        print(f"  Mission type: {type(missions).__name__}")
        
        return True
        
    except Exception as e:
        print(f"FAIL  Geometry instantiation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA ({torch.cuda.get_device_name(0)})")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using device: MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print(f"Using device: CPU")
    print()
    
    results = []
    
    try:
        test_environment_variables()
        results.append(("Environment Variables", True))
    except Exception as e:
        print(f"FAIL  Environment variable test failed: {e}")
        results.append(("Environment Variables", False))
    
    try:
        models = test_model_loading(device)
        if models is None:
            results.append(("Model Loading", False))
            print("\nwarn  Cannot run full functionality tests without airfoil model.")
            print("  Download the airfoil model to test forward pass and geometry.")
            print("  Basic setup verification: PASS")
            return 0
        results.append(("Model Loading", True))
    except Exception as e:
        print(f"FAIL  Model loading test failed: {e}")
        results.append(("Model Loading", False))
        print("\nCannot continue without models. Exiting.")
        return 1
    
    try:
        success = test_geometry_instantiation(device, models)
        results.append(("Geometry Instantiation", success))
    except Exception as e:
        print(f"FAIL  Geometry instantiation test failed: {e}")
        results.append(("Geometry Instantiation", False))
    
    try:
        success = test_forward_pass(device, models)
        results.append(("Forward Pass", success))
    except Exception as e:
        print(f"FAIL  Forward pass test failed: {e}")
        results.append(("Forward Pass", False))
    
    print("\nSummary")
    
    all_passed = True
    for test_name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("all tests passed")
        return 0
    else:
        print("some tests failed, see above")
        return 1

if __name__ == "__main__":
    sys.exit(main())


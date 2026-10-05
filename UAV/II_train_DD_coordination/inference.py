import wandb
import torch
import os
import sys
import warnings
import random
import numpy as np

# Add project root to path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.opti_params import wing_latent_scale, fuselage_latent_scale, internals_latent_scale, get_opti_case
from UAV.utils.set_seed import set_seed
from UAV.II_train_DD_coordination.sota_models.gan import DO_GAN, MDD_GAN, OT_GAN
from UAV.II_train_DD_coordination.sota_models.vae import VAE, cVAE
from UAV.II_train_DD_coordination.sota_models.diffusion import DiffusionModel

def get_compute_data(run_id: str) -> dict:

    api = wandb.Api()
    run = api.run(run_id)

    # older runs only logged "gflops"
    train_gflops = run.summary.get("train_gflops")
    data_gflops = run.summary.get("data_gflops")
    legacy_gflops = run.summary.get("gflops")
    
    return {
        "bxi": run.summary["bxi"],
        "train_gflops": train_gflops if train_gflops is not None else legacy_gflops,
        "data_gflops": data_gflops,
        "gflops": train_gflops if train_gflops is not None else legacy_gflops,
    }

def load_and_generate_samples(
    run_id: str | None, 
    n_samples: int, 
    device: torch.device | str = "cpu",
    model_artifacts: dict | None = None,
    case_name: str | None = None,
    seed: int = 42
) -> tuple:
    # Set seed for reproducibility
    set_seed(seed)
    
    if run_id:
        # expects run_id like "entity/project_slug/run_id"
        api = wandb.Api()
        run = api.run(run_id)

        model_type = run.config.get("model_type")
        case_name = run.config.get("case_name")

        # --- Artifacts (same pattern as Experiment) ---
        arts = {a.type: a for a in run.logged_artifacts()}
        
        # also include used artifacts in case the run consumed but did not log them
        used_arts = {a.type: a for a in run.used_artifacts()}
        # prefer logged artifacts, but fill missing from used
        for k, v in used_arts.items():
            arts.setdefault(k, v)

        required_keys = ["model_config", "norm_stats", "model"]
        missing = [k for k in required_keys if k not in arts]
        if missing:
            available = ", ".join(sorted(arts.keys())) if arts else "<none>"
            raise KeyError(
                f"Missing required artifacts {missing} for run {run_id}. Available types: {available}. "
                "Ensure the training script logged artifacts named/types 'model_config', 'norm_stats', and 'model'."
            )

        cfg_dir   = arts["model_config"].download()
        norm_dir  = arts["norm_stats"].download()
        model_dir = arts["model"].download()

        model_config = torch.load(os.path.join(cfg_dir,  "model_config.pt"), map_location=device)
        norm_stats   = torch.load(os.path.join(norm_dir, "norm_stats.pt"),   map_location=device)
        state_dict   = torch.load(os.path.join(model_dir,"model.pth"),       map_location="cpu")
    
    elif model_artifacts:
        assert case_name is not None, "case_name must be provided when run_id is None"
        model_type = model_artifacts["model_type"]
        model_config = model_artifacts["model_config"]
        state_dict = model_artifacts["model_state_dict"]
        norm_stats = model_artifacts["norm_stats"]
    
    else:
        raise ValueError("Either run_id or model_artifacts must be provided.")


    if model_type not in ["DO_GAN", "MDD_GAN", "cVAE", "VAE", "OT_GAN", "DDPM"]:
        raise ValueError(f"Model type '{model_type}' currently not supported.")

    # With this config, initialize the model on given device

    if model_type == "DO_GAN":
        model = DO_GAN(device = device, config = model_config)
        model.basemodel.load_state_dict(state_dict)
        model.basemodel.to(device)
        model.basemodel.eval()
    
    elif model_type == "MDD_GAN":
        model = MDD_GAN(device = device, config = model_config)
        model.basemodel.load_state_dict(state_dict)
        model.basemodel.to(device)
        model.basemodel.eval()
    
    elif model_type == "VAE":
        model = VAE(device = device, config = model_config)
        model.basemodel.load_state_dict(state_dict)
        model.basemodel.to(device)
        model.basemodel.eval()

    elif model_type == "cVAE":
        model = cVAE(device = device, config = model_config)
        model.basemodel.load_state_dict(state_dict)
        model.basemodel.to(device)
        model.basemodel.eval()

    elif model_type == "OT_GAN":
        model = OT_GAN(device = device, config = model_config)
        model.basemodel.load_state_dict(state_dict)
        model.basemodel.to(device)
        model.basemodel.eval()

    elif model_type == "DDPM":
        model = DiffusionModel(device = device, config = model_config)
        model.load_model(state_dict)
        model.basemodel.to(device)
        model.basemodel.eval()

    # check model.noise_mode --> should be uniform or gaussian (only for non-DDPM models)
    if model_type != "DDPM":
        assert model.config["noise_mode"] in ["uniform", "gaussian"], f"Noise mode must be either uniform or gaussian, but is {model.config['noise_mode']}"

    # with the given noise mode, generate samples on given device --> n_samples. make sure they are according to model.latent_scale
    
    # Use a deterministic generator for sampling
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    
    if model_type != "DDPM":
        if model.config["noise_mode"] == "uniform":
            z = torch.rand(n_samples, model.config["latent_dim"], device=device, generator=generator) * 2 * model.config["latent_scale"] - model.config["latent_scale"]
        elif model.config["noise_mode"] == "gaussian":
            z = torch.randn(n_samples, model.config["latent_dim"], device=device, generator=generator)

    # No latent sampling required for DDPM

    # Based on the case, use the corresponding cond --> if we're using non-constant cond, raise a valueerror, as this is not implemented yet

    _, _, cargo_mass, volume_requirements, V, alt, train_joint_on_opti_case_only = get_opti_case(case_name = case_name)

    if train_joint_on_opti_case_only == False:
        raise NotImplementedError("Non-constant cond is not implemented yet.")
    
    else:
        cargo_mass_cond = cargo_mass * torch.ones(n_samples, 1, device=device)
        volume_requirements_cond = volume_requirements.unsqueeze(0).expand(n_samples, -1).to(device)
        V_cond = V * torch.ones(n_samples, 1, device=device)
        alt_cond = alt * torch.ones(n_samples, 1, device=device)

        cond = torch.cat([alt_cond, V_cond, cargo_mass_cond, volume_requirements_cond], dim=1)

        # Normalize cond with saved stats
        cond_mean = norm_stats["cond_mean"].to(device)
        cond_std = norm_stats["cond_std"].to(device)
        eps = 1e-4  # Match eps from dataloader
        cond_norm = torch.where(cond_std > eps, (cond - cond_mean) / cond_std, torch.zeros_like(cond))

        print("\n\n cond norm:", cond_norm)

        # Run the model.inference() method to generate samples
        with torch.no_grad():
            if model_type == "DDPM":
                n_steps = int(model.config.get("forward_steps", 1000))
                samples_normalized = model.inference(cond_norm, n_steps=n_steps)
            else:
                samples_normalized = model.inference(z, cond_norm)
        
    # Use the norm stats dict artifact (this is essentially a tensor for mean and var) to denormalize the samples

    samples_denormalized = norm_stats["var_std"].to(device).repeat(n_samples, 1) * samples_normalized + norm_stats["var_mean"].to(device).repeat(n_samples, 1)

    z_w1 = samples_denormalized[:, :2]     # first 2
    z_w2 = samples_denormalized[:, 2:4]    # second 2
    z_F = samples_denormalized[:, 4:8]     # third 2
    z_I = samples_denormalized[:, 8:12]    # fourth 2
    l1_req = samples_denormalized[:, 12:13]
    l2_req = samples_denormalized[:, 13:14]
    pl_w1 = samples_denormalized[:, 14:16]  # sixth and seventh
    pl_w2 = samples_denormalized[:, 16:20]  # eigth and ninth
    pl_I = samples_denormalized[:, 20:]   # tenth and eleventh

    if torch.any(z_w1 > wing_latent_scale) or torch.any(z_w1 < -wing_latent_scale):
        warnings.warn(f"Some values of z_w1 are out of bounds: {z_w1.min()}, {z_w1.max()} --> Clamping to ({-wing_latent_scale}, {wing_latent_scale}). This should not occur: Retrain Model.")
        z_w1 = z_w1.clamp(-wing_latent_scale, wing_latent_scale)
    if torch.any(z_w2 > wing_latent_scale) or torch.any(z_w2 < -wing_latent_scale):
        warnings.warn(f"Some values of z_w2 are out of bounds: {z_w2.min()}, {z_w2.max()} --> Clamping to ({-wing_latent_scale}, {wing_latent_scale}). This should not occur: Retrain Model.")
        z_w2 = z_w2.clamp(-wing_latent_scale, wing_latent_scale)
    if torch.any(z_F > fuselage_latent_scale) or torch.any(z_F < -fuselage_latent_scale):
        warnings.warn(f"Some values of z_F are out of bounds: {z_F.min()}, {z_F.max()} --> Clamping to ({-fuselage_latent_scale}, {fuselage_latent_scale}). This should not occur: Retrain Model.")
        z_F = z_F.clamp(-fuselage_latent_scale, fuselage_latent_scale)
    if torch.any(z_I > internals_latent_scale) or torch.any(z_I < -internals_latent_scale):
        warnings.warn(f"Some values of z_I are out of bounds: {z_I.min()}, {z_I.max()} --> Clamping to ({-internals_latent_scale}, {internals_latent_scale}). This should not occur: Retrain Model.")
        z_I = z_I.clamp(-internals_latent_scale, internals_latent_scale)

    print("\n ----- INFERENCE SAMPLES ----")
    print(f"z_w1: {z_w1.shape}, min: {z_w1.min()}, max: {z_w1.max()}, mean: {z_w1.mean()}, std: {z_w1.std()}")
    print(f"z_w2: {z_w2.shape}, min: {z_w2.min()}, max: {z_w2.max()}, mean: {z_w2.mean()}, std: {z_w2.std()}")
    print(f"z_F: {z_F.shape}, min: {z_F.min()}, max: {z_F.max()}, mean: {z_F.mean()}, std: {z_F.std()}")
    print(f"z_I: {z_I.shape}, min: {z_I.min()}, max: {z_I.max()}, mean: {z_I.mean()}, std: {z_I.std()}")
    print(f"l1_req: {l1_req.shape}, min: {l1_req.min()}, max: {l1_req.max()}, mean: {l1_req.mean()}, std: {l1_req.std()}")
    print(f"l2_req: {l2_req.shape}, min: {l2_req.min()}, max: {l2_req.max()}, mean: {l2_req.mean()}, std: {l2_req.std()}")
    print(f"pl_w1: {pl_w1.shape}, min: {pl_w1.min()}, max: {pl_w1.max()}, mean: {pl_w1.mean()}, std: {pl_w1.std()}")
    print(f"pl_w2: {pl_w2.shape}, min: {pl_w2.min()}, max: {pl_w2.max()}, mean: {pl_w2.mean()}, std: {pl_w2.std()}")
    print(f"pl_I: {pl_I.shape}, min: {pl_I.min()}, max: {pl_I.max()}, mean: {pl_I.mean()}, std: {pl_I.std()}")

    return z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_w1, pl_w2, pl_I


if __name__ == "__main__":

    api = wandb.Api()
    entity = os.environ["WANDB_ENTITY"]

    project = "II_DDPM"
    runs = api.runs(f"{entity}/{project}")

    os.makedirs(os.path.join(proj_root, "UAV", "II_train_DD_coordination", "inference_tests"), exist_ok=True)
    import pandas as pd

    for run in runs:
        run_path = "/".join(run.path)  # entity/project/run_id
        print(f"\n\n ------ Running inference for run: name={run.name}, id={run.id} ------ \n\n")
        z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_w1, pl_w2, pl_I = load_and_generate_samples(run_path, 1, "cpu")
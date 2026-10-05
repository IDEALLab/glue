import torch
import argparse
import wandb
from tqdm import tqdm
import os
import sys
import json
import tempfile
import random
import numpy as np

# Add project root to path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.utils.set_seed import set_seed
from UAV.utils.dict_to_wandb import save_dict_to_wandb_artifact, load_dict_from_wandb_artifact
from UAV.opti_params import get_opti_case
from torch.profiler import profile, ProfilerActivity

# import models

from dataloader import getData, BatchLoader
from sota_models.gan import DO_GAN, MDD_GAN, OT_GAN, do_gan_config, mdd_gan_config, ot_gan_config
from sota_models.vae import VAE, simple_vae_config, cVAE, cvae_config
from sota_models.diffusion import DiffusionModel, diff_config

# ------------------------------------------------------------
#   Train Model
# ------------------------------------------------------------

def train_model(args, device):
    print("\n" + "="*100)
    print("=" * 100)
    print(f"### TRAIN.PY - train_model() CALLED - args.refresh_cache = {args.refresh_cache}")
    print("=" * 100)
    print("="*100 + "\n")
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # load model
    assert args.model_type in ["DO_GAN", "MDD_GAN", "VAE", "cVAE", "OT_GAN", "DDPM"]

    if args.model_type == "DO_GAN":
        cfg = do_gan_config.copy()
        if hasattr(args, "latent_dim") and args.latent_dim is not None: cfg["latent_dim"] = args.latent_dim
        if hasattr(args, "lr_G") and args.lr_G is not None:      cfg["lr_G"]  = args.lr_G
        if hasattr(args, "lr_D") and args.lr_D is not None:      cfg["lr_D"]  = args.lr_D
        if hasattr(args, "lambda_div") and args.lambda_div is not None:cfg["λ_div"] = args.lambda_div
        if hasattr(args, "noise_scale") and args.noise_scale is not None: cfg["noise_scale"] = args.noise_scale
        if hasattr(args, "sample_batch_size_factor") and args.sample_batch_size_factor is not None: cfg["sample_batch_size_factor"] = args.sample_batch_size_factor
        if args.architecture: cfg["architecture"] = args.architecture
        model = DO_GAN(device = device, config=cfg)
        wandb_project = "II_DO_GAN"

    elif args.model_type == "MDD_GAN":
        cfg = mdd_gan_config.copy()
        if hasattr(args, "latent_dim") and args.latent_dim is not None: cfg["latent_dim"] = args.latent_dim
        if hasattr(args, "lr_G") and args.lr_G is not None:      cfg["lr_G"]  = args.lr_G
        if hasattr(args, "lr_D") and args.lr_D is not None:      cfg["lr_D"]  = args.lr_D
        if hasattr(args, "lambda_div") and args.lambda_div is not None:cfg["λ_div"] = args.lambda_div
        if hasattr(args, "noise_scale") and args.noise_scale is not None: cfg["noise_scale"] = args.noise_scale
        if hasattr(args, "sample_batch_size_factor") and args.sample_batch_size_factor is not None: cfg["sample_batch_size_factor"] = args.sample_batch_size_factor
        if args.architecture: cfg["architecture"] = args.architecture
        model = MDD_GAN(device = device, config=cfg)
        wandb_project = "II_MDD_GAN"
    
    elif args.model_type == "VAE":
        cfg = simple_vae_config.copy()
        if hasattr(args, "latent_dim") and args.latent_dim is not None: cfg["latent_dim"] = args.latent_dim
        if hasattr(args, "lr") and args.lr is not None:      cfg["lr"] = args.lr
        if hasattr(args, "kl_weight") and args.kl_weight is not None: cfg["kl_weight"] = args.kl_weight
        if hasattr(args, "noise_scale") and args.noise_scale is not None: cfg["noise_scale"] = args.noise_scale
        if hasattr(args, "sample_batch_size_factor") and args.sample_batch_size_factor is not None: cfg["sample_batch_size_factor"] = args.sample_batch_size_factor
        if args.architecture: cfg["architecture"] = args.architecture
        model = VAE(device = device, config=cfg)
        wandb_project = "II_VAE"

    elif args.model_type == "cVAE":
        cfg = cvae_config.copy()
        if hasattr(args, "latent_dim") and args.latent_dim is not None: cfg["latent_dim"] = args.latent_dim
        if hasattr(args, "lr") and args.lr is not None:      cfg["lr"] = args.lr
        if hasattr(args, "kl_weight") and args.kl_weight is not None: cfg["kl_weight"] = args.kl_weight
        if hasattr(args, "noise_scale") and args.noise_scale is not None: cfg["noise_scale"] = args.noise_scale
        if hasattr(args, "sample_batch_size_factor") and args.sample_batch_size_factor is not None: cfg["sample_batch_size_factor"] = args.sample_batch_size_factor
        if args.architecture: cfg["architecture"] = args.architecture
        model = cVAE(device = device, config=cfg)
        wandb_project = "II_cVAE"

    elif args.model_type == "OT_GAN":
        cfg = ot_gan_config.copy()
        if hasattr(args, "latent_dim") and args.latent_dim is not None: cfg["latent_dim"] = args.latent_dim
        if hasattr(args, "lr_G") and args.lr_G is not None:      cfg["lr_G"] = args.lr_G
        if hasattr(args, "lr_D") and args.lr_D is not None:      cfg["lr_D"] = args.lr_D
        if hasattr(args, "lambda_div") and args.lambda_div is not None: cfg["λ_div"] = args.lambda_div
        if hasattr(args, "lambda_cls") and args.lambda_cls is not None: cfg["λ_cls"] = args.lambda_cls
        if hasattr(args, "noise_scale") and args.noise_scale is not None: cfg["noise_scale"] = args.noise_scale
        if hasattr(args, "sample_batch_size_factor") and args.sample_batch_size_factor is not None: cfg["sample_batch_size_factor"] = args.sample_batch_size_factor
        if args.architecture: cfg["architecture"] = args.architecture
        model = OT_GAN(device=device, config=cfg)
        wandb_project = "II_OT_GAN"

    elif args.model_type == "DDPM":
        cfg = diff_config.copy()
        if hasattr(args, "lr") and args.lr is not None:      cfg["lr"] = args.lr
        if hasattr(args, "noise_scale") and args.noise_scale is not None: cfg["noise_scale"] = args.noise_scale
        if hasattr(args, "sample_batch_size_factor") and args.sample_batch_size_factor is not None: cfg["sample_batch_size_factor"] = args.sample_batch_size_factor
        if args.architecture: cfg["architecture"] = args.architecture
        model = DiffusionModel(device=device, config=cfg)
        wandb_project = "II_DDPM"

    if args.wandb:
        # Include training_condition derived from the selected optimization case
        try:
            *_, training_condition = get_opti_case(args.case_name)
        except Exception:
            training_condition = None
        wandb.init(
            project=wandb_project,
            group=args.wandb_group,
            name=getattr(args, "run_name", None),
            dir=args.wandb_dir,
            config={**model.config, **vars(args), **({"training_condition": training_condition} if training_condition is not None else {})},
            reinit=True,
        )

    # load data (after wandb init --> printing of stats during dataset creation is logged to wandb)

    data_dict = getData(alm_group = args.alm_group, 
                        data_percentage = args.data_percentage, 
                        subsampling_mode = args.subsampling_mode, 
                        augment_data = args.augment_data, 
                        case_name = args.case_name, 
                        seed = args.seed,  
                        device = device, 
                        noise_scale = model.config["noise_scale"],                 
                        sample_batch_size_factor = model.config["sample_batch_size_factor"], 
                        max_chunk_size = args.max_chunk_size,
                        wandb_project_alm=args.wandb_project_alm,
                        artifact_download_dir=args.artifact_download_dir,
                        refresh_cache=args.refresh_cache,
                        skip_bxi_flops=args.skip_bxi_flops)
    
    if args.wandb and not args.skip_bxi_flops:
        if "bxi" in data_dict:
            wandb.summary["bxi"] = data_dict["bxi"]
        if "gflops" in data_dict:
            wandb.summary["data_gflops"] = data_dict["gflops"]  # Dataset generation compute

    # train model
    batchloader = BatchLoader(data_dict, batch_size = model.config["batch_size"])

    # Initialize profiler variables for training compute measurement
    prof = None
    train_gflops_per_epoch = 0

    for epoch in tqdm(range(model.config["epochs"]), ncols = 100):

        # Start profiler at specified epoch (only if profiling is enabled)
        if args.profile and epoch == args.profile_start_epoch:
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

        # ---- Train epoch: accumulate per-batch metrics ----
        train_metric_sums = {}
        train_non_scalar_latest = {}
        for b in range(batchloader.num_batches_train):

            train_data = batchloader.getBatch(b, "train")

            batch_train_metrics = model.step(train_data, mode="train", epoch=epoch)
            for key, value in batch_train_metrics.items():
                # Accumulate scalars; keep latest for non-scalars (lists/tensors)
                if isinstance(value, (int, float)):
                    train_metric_sums[key] = train_metric_sums.get(key, 0.0) + float(value)
                elif isinstance(value, torch.Tensor):
                    if value.dim() == 0:
                        train_metric_sums[key] = train_metric_sums.get(key, 0.0) + float(value.item())
                    else:
                        train_non_scalar_latest[key] = value.detach().cpu().tolist()
                elif isinstance(value, (list, tuple)):
                    train_non_scalar_latest[key] = value
                else:
                    try:
                        train_metric_sums[key] = train_metric_sums.get(key, 0.0) + float(value)
                    except Exception:
                        train_non_scalar_latest[key] = str(value)

        num_train_batches = max(1, batchloader.num_batches_train)
        train_metrics_avg = {k: v / num_train_batches for k, v in train_metric_sums.items()}

        batchloader.Reset()


        # ---- Test epoch: accumulate per-batch metrics ----
        test_metric_sums = {}
        test_non_scalar_latest = {}
        for b in range(batchloader.num_batches_test):

            test_data = batchloader.getBatch(b, "test")

            batch_test_metrics = model.step(test_data, mode="test", epoch=epoch)
            for key, value in batch_test_metrics.items():
                if isinstance(value, (int, float)):
                    test_metric_sums[key] = test_metric_sums.get(key, 0.0) + float(value)
                elif isinstance(value, torch.Tensor):
                    if value.dim() == 0:
                        test_metric_sums[key] = test_metric_sums.get(key, 0.0) + float(value.item())
                    else:
                        test_non_scalar_latest[key] = value.detach().cpu().tolist()
                elif isinstance(value, (list, tuple)):
                    test_non_scalar_latest[key] = value
                else:
                    try:
                        test_metric_sums[key] = test_metric_sums.get(key, 0.0) + float(value)
                    except Exception:
                        test_non_scalar_latest[key] = str(value)

        num_test_batches = max(1, batchloader.num_batches_test)
        test_metrics_avg = {k: v / num_test_batches for k, v in test_metric_sums.items()}

        batchloader.Reset()

        # Stop profiler and calculate training gflops (only if profiling is enabled)
        if args.profile and prof is not None and epoch == args.profile_start_epoch + args.profile_duration - 1:
            prof.__exit__(None, None, None)
            
            key_averages = prof.key_averages()
            total_flops = 0
            for event in key_averages:
                if hasattr(event, 'flops') and event.flops is not None and event.flops > 0:
                    total_flops += event.flops
            
            gflops_in_window = total_flops / 1e9
            train_gflops_per_epoch = gflops_in_window / args.profile_duration

            if args.wandb:
                wandb.log({
                    "train_gflops_in_window": gflops_in_window,
                    "train_gflops_per_epoch_avg": train_gflops_per_epoch,
                }, step=epoch)
            
            prof = None  # deactivate


        # Log averaged test and train losses to wandb

        log_dict = {}
        for key, value in train_metrics_avg.items():
            log_dict[f"train_{key}"] = value
        for key, value in test_metrics_avg.items():
            log_dict[f"test_{key}"] = value
        # Also log non-scalar latest values without averaging
        for key, value in train_non_scalar_latest.items():
            log_dict[f"train_{key}"] = value
        for key, value in test_non_scalar_latest.items():
            log_dict[f"test_{key}"] = value

        if args.wandb:
            wandb.log(log_dict, step=epoch)


    # ------------- Save Config + Normalization Stats + Model (W&B) to Wandb -----------------
    if args.wandb:
        run_path = None
        try:
            if train_gflops_per_epoch > 0:
                total_train_gflops = train_gflops_per_epoch * model.config["epochs"]
                wandb.summary["train_gflops"] = total_train_gflops
                wandb.summary["train_gflops_per_epoch"] = train_gflops_per_epoch
            
            # norm stats, config and model as wandb artifacts
            save_dict_to_wandb_artifact(data_dict["norm_stats"], "norm_stats", "norm_stats")
            save_dict_to_wandb_artifact(model.config, "model_config", "model_config")

            # temp file to avoid races between runs
            with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
                model_path = tmp.name
                # For diffusion models, save both model and EMA parameters
                if args.model_type == "DDPM":
                    model.save_model(model_path)
                else:
                    torch.save(model.basemodel.state_dict(), model_path)
            
            try:
                artifact = wandb.Artifact(name="model", type="model")
                artifact.add_file(model_path, name="model.pth")
                wandb.log_artifact(artifact)
                artifact.wait()
            finally:
                if os.path.exists(model_path):
                    os.remove(model_path)

            run_path = "/".join(wandb.run.path) if wandb.run else None

        except Exception as e:
            print(f"Failed to save artifacts: {e}")
            raise
        
        # Finish run only after successful artifact saving
        if wandb.run:
            wandb.finish()
            
        return run_path
        
    else:
        # If not using wandb, return artifacts directly
        if args.model_type == "DDPM":
            # DDPM needs both model_state_dict and ema_params
            state_dict = {
                'model_state_dict': model.basemodel.state_dict(),
                'ema_params': model.ema_params
            }
        else:
            state_dict = model.basemodel.state_dict()
        
        return {
            "model_state_dict": state_dict,
            "model_config": model.config,
            "norm_stats": data_dict["norm_stats"],
            "model_type": args.model_type,
        }



if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--model_type", type=str, default=None, required=True)
    parser.add_argument("--alm_group", type=str, default=None, required=True)
    parser.add_argument("--data_percentage", type=float, default=2)
    parser.add_argument("--subsampling_mode", type=str, default=None)
    parser.add_argument("--case_name", type=str, default="case_1_b")
    parser.add_argument("--augment_data", type=bool, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_chunk_size", type=int, default=1024)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_dir", type=str, default=None)
    parser.add_argument("--wandb_project_alm", type=str, default="I_ALM_GD", help="W&B project for the ALM-GD data source")
    parser.add_argument("--latent_dim", type=int, default=4, help="Latent dimension for GANs and VAEs")
    parser.add_argument("--architecture", type=str, default="deep-mlp", choices=["deep-mlp", "wide-res"], help="Architecture type for generator/encoder/decoder")
    parser.add_argument("--n_resblocks", type=int, default=12, help="Number of residual blocks (if architecture is wide-res)")
    parser.add_argument("--resblock_width_multiplier", type=int, default=2, help="Width multiplier for residual blocks (if architecture is wide-res)")
    parser.add_argument("--hidden_layers", type=int, default=12, help="Number of hidden layers (if architecture is deep-mlp)")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension (width) for all architectures")

    # HPO knobs --> only needed for bayesopt on hyperparams
    parser.add_argument("--lr_G", type=float, default=None)
    parser.add_argument("--lr_D", type=float, default=None)
    parser.add_argument("--lambda_div", type=float, default=None)
    parser.add_argument("--lambda_cls", type=float, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--kl_weight", type=float, default=None)
    parser.add_argument("--wandb", type=bool, default=True)
    parser.add_argument("--profile", action='store_true', help="Enable FLOP profiling during training")
    parser.add_argument("--profile-start-epoch", type=int, default=100, help="Epoch to start FLOP profiling")
    parser.add_argument("--profile-duration", type=int, default=1, help="Number of epochs to profile for FLOPs")
    parser.add_argument("--artifact-download-dir", type=str, default=None, 
                        help="Directory for intermediate wandb artifact downloads (defaults to $SCRATCH/wandb_downloads if $SCRATCH is set, otherwise ./wandb_downloads)")
    parser.add_argument("--refresh_cache", action='store_true', help="Force refresh of cached ALM-GD data from wandb")
    parser.add_argument("--skip_bxi_flops", action='store_true', help="Skip bxi/flops computation when loading ALM-GD cache (useful if these metrics are failing)")

    args = parser.parse_args()
    
    # Set default artifact download directory if not specified
    if args.artifact_download_dir is None:
        scratch_dir = os.environ.get('SCRATCH')
        if scratch_dir:
            args.artifact_download_dir = os.path.join(scratch_dir, 'wandb_downloads')
        else:
            args.artifact_download_dir = './wandb_downloads'
    
    # Ensure the artifact download directory exists
    os.makedirs(args.artifact_download_dir, exist_ok=True)

    # Define Device

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if args.data_percentage == 100.0:
        args.subsampling_mode = None      # set to none automatically if data percentage is 100%

    train_model(args, device)
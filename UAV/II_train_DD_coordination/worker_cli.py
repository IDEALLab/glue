import os, sys, json, argparse, torch, traceback

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.II_train_DD_coordination.train import train_model
from UAV.II_train_DD_coordination.hpo_ax import feasible_pct_from_model

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # pass-through knobs you already use
    p.add_argument("--model_type", required=True)
    p.add_argument("--alm_group", required=True)
    p.add_argument("--case_name", default="case_1_b")
    p.add_argument("--data_percentage", type=float, default=None)
    p.add_argument("--subsampling_mode", default="random")
    p.add_argument("--augment_data", type=bool, default=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--noise_scale", type=float, default=None)
    p.add_argument("--sample_batch_size_factor", type=int, default=None)
    p.add_argument("--max_chunk_size", type=int, default=8192)
    p.add_argument("--wandb_group", required=False)
    p.add_argument("--wandb_dir", required=False)
    p.add_argument("--wandb_project_alm", type=str, default="I_ALM_GD", help="W&B project for the ALM-GD data source")

    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr_G", type=float, default=None)
    p.add_argument("--lr_D", type=float, default=None)
    p.add_argument("--lambda_div", type=float, default=None)
    p.add_argument("--lambda_cls", type=float, default=None)
    p.add_argument("--kl_weight", type=float, default=None)
    p.add_argument("--profile", action='store_true', help="Enable FLOP profiling during training")
    p.add_argument("--profile-start-epoch", type=int, default=10, help="Epoch to start FLOP profiling")
    p.add_argument("--profile-duration", type=int, default=1, help="Number of epochs to profile for FLOPs")
    p.add_argument("--architecture", type=str, default="deep-mlp", choices=["deep-mlp", "wide-res"])
    p.add_argument("--n_resblocks", type=int, default=None)
    p.add_argument("--resblock_width_multiplier", type=int, default=None)
    p.add_argument("--hidden_layers", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)

    # eval + output
    p.add_argument("--samples_for_eval", type=int, default=256)
    p.add_argument("--result_json", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    # NO W&B here to keep jobs light; keep full artifacts locally in-memory
    setattr(args, "wandb", False)
    # NO profiling for HPO to keep jobs fast
    setattr(args, "profile", False)
    setattr(args, "refresh_cache", False)
    
    # Set default artifact download directory
    scratch_dir = os.environ.get('SCRATCH')
    if scratch_dir:
        default_artifact_dir = os.path.join(scratch_dir, 'wandb_downloads')
    else:
        default_artifact_dir = os.path.join(proj_root, 'wandb_downloads')
    
    setattr(args, "artifact_download_dir", default_artifact_dir)
    os.makedirs(default_artifact_dir, exist_ok=True)
    
    setattr(args, "skip_bxi_flops", False)

    try:
        print(f"[WORKER] {args.model_type}, seed {args.seed}, data% {args.data_percentage}, device {device}")
        arts = train_model(args, device)
        feas = feasible_pct_from_model(arts, args.samples_for_eval, args.case_name, device)
        print(f"[WORKER] feasible: {feas:.2f}% -> {args.result_json}")

        result_dir = os.path.dirname(args.result_json)
        os.makedirs(result_dir, exist_ok=True)
        
        result_data = {"feasible_pct": feas, "seed": args.seed, "status": "success"}
        with open(args.result_json, "w") as f:
            json.dump(result_data, f)
        
    except Exception as e:
        print(f"[WORKER ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        
        result_dir = os.path.dirname(args.result_json)
        os.makedirs(result_dir, exist_ok=True)
        result_data = {
            "feasible_pct": 0.0,  # penalty
            "seed": args.seed, 
            "status": "error", 
            "error": str(e),
            "error_type": type(e).__name__,
            "traceback": traceback.format_exc()
        }
        with open(args.result_json, "w") as f:
            json.dump(result_data, f)
        raise

import os, sys, time, argparse, itertools, math, json, tempfile, subprocess, uuid, shlex
from datetime import datetime
from statistics import mean, pstdev
import torch
import torch.multiprocessing as mp
import numpy as np
from ax.service.managed_loop import optimize
from ax.service.ax_client import AxClient, ObjectiveProperties
import wandb

# local imports
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(proj_root)
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.II_train_DD_coordination.train import train_model
from UAV.II_train_DD_coordination.inference import load_and_generate_samples
from UAV.II_train_DD_coordination.sota_models.gan import DO_GAN, MDD_GAN
from UAV.II_train_DD_coordination.sota_models.vae import VAE
from UAV.utils.set_seed import set_seed
from UAV.opti_params import get_opti_case
from UAV.subsystems import forward

def _parse_data_perc_list(s: str, min_threshold=5.0):
    s = s.strip().replace("(", "[").replace(")", "]").replace(",", " ")
    if s.startswith("[") and s.endswith("]"):
        nums = [float(x) for x in s[1:-1].split() if x]
    else:
        nums = [float(x) for x in s.split() if x]
    assert all(0 < x <= 100 for x in nums), "data% must be in (0,100]"
    
    # Filter out values below the minimum threshold
    filtered_nums = [x for x in nums if x >= min_threshold]
    if len(filtered_nums) < len(nums):
        print(f"[WARNING] Removed {len(nums) - len(filtered_nums)} data percentages below the minimum threshold of {min_threshold}%")
        if not filtered_nums:
            print(f"[WARNING] No data percentages above threshold! Using minimum threshold value.")
            filtered_nums = [min_threshold]
    
    return [int(x) if abs(x - int(x)) < 1e-9 else x for x in filtered_nums]

def _worst_k_mean(vals, k=2):
    if not vals:
        return 0.0
    k = min(k, len(vals))
    return float(mean(sorted(vals)[:k]))

def _seed_worker(P, seed, case_name):
    import argparse, os, json, torch, sys, traceback

    # Re-establish project root and imports for the new process
    proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    os.chdir(proj_root)
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)

    from train import train_model

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    # Optional: soft-cap per-proc memory if all runs are small enough to co-exist
    # torch.cuda.set_per_process_memory_fraction(0.30, 0)  # ~30% VRAM per proc

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    ns = argparse.Namespace(
        model_type=P["model_type"], alm_group=P["alm_group"], data_percentage=P["data_percentage"],
        subsampling_mode="random", case_name=case_name, augment_data=True, seed=seed,
        noise_scale=P.get("noise_scale"), sample_batch_size_factor=P.get("sample_batch_size_factor"),
        max_chunk_size=8192, wandb_group=P["wandb_group"], wandb_dir=P["wandb_dir"],
        lr=P.get("lr"), lr_G=P.get("lr_G"), lr_D=P.get("lr_D"), lambda_div=P.get("lambda_div"),
        lambda_cls=P.get("lambda_cls"), kl_weight=P.get("kl_weight"), run_name=f"seed-{seed}",
        wandb=False,
    )
    try:
        print(f"[SEED_WORKER] Starting training with seed {seed}, Model type: {P['model_type']}")
        arts = train_model(ns, device)
        feas = feasible_pct_from_model(arts, P["samples_for_eval"], case_name, device)
        return feas
    except Exception as e:
        print(f"[SEED_WORKER ERROR] Exception in seed {seed}: {e}", file=sys.stderr)
        print(f"[SEED_WORKER ERROR] Exception type: {type(e).__name__}", file=sys.stderr)
        print(f"[SEED_WORKER ERROR] Full traceback:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        raise RuntimeError(f"failing from seed [{seed}] {traceback.format_exc()}")


def feasible_pct_from_model(model_artifacts: dict, n_samples: int, case_name: str, device: str = "cpu", thr: float = 1e-3) -> float:
    
    # sample from trained model, compute O and C, return % feasible
    
    print(f"--- Evaluating feasibility for model_type: {model_artifacts['model_type']} ---")

    # gen latent outputs
    z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_w1, pl_w2, pl_I = load_and_generate_samples(
        run_id=None,
        n_samples=n_samples,
        device=device,
        model_artifacts=model_artifacts,
        case_name=case_name
    )

    # constants for the case
    (_, _, cargo_mass, cargo_vols, V, alt, _) = get_opti_case(case_name)
    cargo_mass = cargo_mass * torch.ones(n_samples, device=device)
    V          = V          * torch.ones(n_samples, device=device)
    alt        = alt        * torch.ones(n_samples, device=device)
    cargo_vols = cargo_vols.unsqueeze(0).expand(n_samples, -1).to(device)

    # load forward models
    (wing_gen, fus_VAE, intern_gen,
     norm_fus, airfoil_batch_gen,
     airfoil_mu, airfoil_std, cz_batch) = forward.load_models_and_data(device)

    # forward -> O, C
    with torch.no_grad():
        O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol = forward.forward(
            n_samples,
            z_w1.to(device), z_w2.to(device), z_F.to(device), z_I.to(device),
            cargo_mass, V, alt, cargo_vols,
            l1_req.to(device).squeeze(-1), l2_req.to(device).squeeze(-1),
            pl_w1.to(device), pl_w2.to(device), pl_I.to(device),
            wing_gen, fus_VAE, intern_gen,
            norm_fus['std'], norm_fus['mean'],
            airfoil_batch_gen, airfoil_mu, airfoil_std, cz_batch,
            mode='measure'
        )

    mask = (C_di_tol <= thr) & (C_wx_tol <= thr) & (C_bb <= thr) & (C_lift_tol <= thr) & (C_box_pl <= thr)
    feasible_pct = (mask.sum().item() / n_samples) * 100.0
    print(f"Feasible percentage: {feasible_pct:.2f}%")
    return feasible_pct

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_type", choices=["DO_GAN","MDD_GAN", "OT_GAN", "VAE","cVAE", "DDPM"], required=True)
    p.add_argument("--alm_group", required=True)
    p.add_argument("--case_name", default="case_1_b")
    p.add_argument("--data_perc_list", type=str, required=True, help="Single number or list, e.g. 60 or (60,10,5) or [60, 10, 5]")
    p.add_argument("--wandb_project", default="HPO")
    p.add_argument("--wandb_group", required=True)                  # base group for HPO
    p.add_argument("--wandb_dir", default=None)
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--samples_for_eval", type=int, default=256)
    p.add_argument("--seed0", type=int, default=1234)
    p.add_argument("--n_seeds", type=int, default=3, help="Number of seeds for each trial.")
    p.add_argument("--num_sobol_trials", type=int, default=10, help="Number of Sobol trials to run in parallel.")
    # Slurm + polling
    p.add_argument("--result_dir", default=os.path.join(os.environ.get("SCRATCH", "/tmp"), "sota_hpo_results"))
    p.add_argument("--slurm_opts", default="--time=04:00:00 --cpus-per-task=8")
    p.add_argument("--worker_resource_sobol", type=str, choices=['rtx_4090', 'rtx_3090', 'cpu'], default='rtx_4090', help="Worker resource for Sobol phase: rtx_4090, rtx_3090, or cpu")
    p.add_argument("--worker_resource_bayesopt", type=str, choices=['rtx_4090', 'rtx_3090', 'cpu'], default='rtx_4090', help="Worker resource for BayesOpt phase: rtx_4090, rtx_3090, or cpu")
    p.add_argument("--poll_interval", type=float, default=120.0, help="Wait between polling for .json (Run Results), in seconds")
    p.add_argument("--architecture", type=str, default="deep-mlp", choices=["deep-mlp", "wide-res"], help="Model architecture")
    args = p.parse_args()
    data_percs = _parse_data_perc_list(args.data_perc_list)
    if args.n_seeds < 3:
        print("[WARN] n_seeds < 3 - robustness (worst-two mean) will be noisy.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_run_dir = os.path.join(args.result_dir, f"hpo_run_{timestamp}_{args.wandb_group}")
    args.result_dir = unique_run_dir
    os.makedirs(args.result_dir, exist_ok=True)
    print(f"Using result directory: {args.result_dir}")

    print("--- Starting HPO with Ax ---")
    print(f"Arguments: {args}")
    print(f"Data percentages: {data_percs}")

    assert os.getenv("WANDB_API_KEY"), "Set WANDB_API_KEY"

    # wandb init for the overarching HPO run
    wandb_dir = args.wandb_dir or os.environ.get("WANDB_DIR") or os.path.join(proj_root, "wandb")
    wandb.init(
        entity="glue-coordination",
        project=args.wandb_project,
        group=args.wandb_group,
        config=vars(args),
        dir=wandb_dir,
        tags=[args.model_type]
    )

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    counter = itertools.count(1)

    set_seed(args.seed0)
    
    # track best results so far
    best_metric_so_far = -1.0
    best_params_so_far = {}

    def _submit_seed_job(payload, seed, trial_idx, result_dir, data_percentage, worker_resource):
        job_uid = f"t{trial_idx:02d}_dp{data_percentage}_s{seed}_{uuid.uuid4().hex[:6]}"
        result_json = os.path.join(result_dir, f"{job_uid}.json")

        # Build python worker command
        worker_cmd = [
            "python", "-u", os.path.join(proj_root, "UAV", "II_train_DD_coordination", "worker_cli.py"),
            "--model_type", payload["model_type"], "--alm_group", payload["alm_group"],
            "--data_percentage", str(data_percentage), "--case_name", payload.get("case_name", "case_1_b"),
            "--seed", str(seed), "--samples_for_eval", str(payload["samples_for_eval"]),
            "--result_json", result_json,
        ]

        # optional knobs if present
        for k in ["subsampling_mode", "augment_data", "wandb_group", "wandb_dir",
                  "lr", "lr_G", "lr_D", "lambda_div", "lambda_cls", "kl_weight",
                  "noise_scale", "sample_batch_size_factor", "max_chunk_size",
                  "architecture", "n_resblocks", "resblock_width_multiplier",
                  "hidden_layers", "hidden_dim"]:
            v = payload.get(k)
            if v is not None:
                worker_cmd.extend([f"--{k}", str(v)])

        py_cmd_str = shlex.join(worker_cmd)
        
        commands_str = "; ".join([
            "module purge",
            "module load stack/2024-06",
            "module load gcc/12.2.0",
            "module load python_cuda/3.11.6",
            "module load cuda/12.4.1",
            "module load eth_proxy",
            f"source $HOME/venv/uav-genAI-opti/bin/activate",
            f"cd {os.path.join(proj_root, 'UAV/II_train_DD_coordination')}",
            py_cmd_str
        ])

        # bash -c so module/source are found
        wrap_cmd = f"bash -c {shlex.quote(commands_str)}"

        sbatch_cmd = ["sbatch", "--parsable"]
        
        # Build Slurm options from defaults and user-provided strings
        base_slurm_opts = payload.get('slurm_opts', args.slurm_opts)
        slurm_parts = shlex.split(base_slurm_opts)
        
        cpus_per_task = 8
        for i, part in enumerate(slurm_parts):
            if part == '--cpus-per-task' and i + 1 < len(slurm_parts):
                try:
                    cpus_per_task = int(slurm_parts[i+1])
                    break
                except ValueError: pass
            elif part.startswith('--cpus-per-task='):
                try:
                    cpus_per_task = int(part.split('=')[1])
                    break
                except (ValueError, IndexError): pass

        # Override memory and GPU settings. Remove existing ones to avoid conflicts.
        modified_parts = [p for p in slurm_parts if not p.startswith('--mem=') and not p.startswith('--mem-per-cpu=') and not p.startswith('--gpus=')]
        
        # Add fixed memory (per CPU) and resource-based GPU request
        mem_per_cpu_mb = math.ceil(28 * 1024 / cpus_per_task)
        modified_parts.append(f'--mem-per-cpu={mem_per_cpu_mb}M')
        if worker_resource and worker_resource != 'cpu':
            modified_parts.append(f'--gpus={worker_resource}:1')
            print(f"Assigning {worker_resource} for job.")
        else:
            print(f"Assigning CPU for job.")
        
        slurm_opts = ' '.join(modified_parts)
        sbatch_cmd.extend(slurm_opts.split())

        sbatch_cmd.append(f"--job-name={payload['job_name']}.{seed}")
        sbatch_cmd.append(f"--output={os.path.join(result_dir, f'{job_uid}.out')}")
        sbatch_cmd.append(f"--error={os.path.join(result_dir, f'{job_uid}.err')}")
        sbatch_cmd.append("--wrap")
        sbatch_cmd.append(wrap_cmd)

        jobid = subprocess.check_output(sbatch_cmd).decode().strip()
        return jobid, result_json

    # search space
    
    # 1. Define base parameters (common hyperparameters per model type)
    if args.model_type in ["VAE", "cVAE"]:
        base_params = [
            {"name": "lr", "type": "range", "bounds": [5e-6, 5e-3], "log_scale": True},
            {"name": "kl_weight", "type": "range", "bounds": [0.1, 0.5], "log_scale": False},
            {"name": "sample_batch_size_factor", "type": "range", "bounds": [5, 10], "value_type": "int"},
            {"name": "noise_scale", "type": "range", "bounds": [1e-3, 1e-1], "log_scale": False},
        ]
    elif args.model_type == "DO_GAN":
        base_params = [
            {"name": "lr_G", "type": "range", "bounds": [1e-5, 1e-2], "log_scale": True},
            {"name": "lr_D", "type": "range", "bounds": [1e-5, 1e-2], "log_scale": True},
            {"name": "lambda_div", "type": "range", "bounds": [0.01, 0.3], "log_scale": True},
            {"name": "sample_batch_size_factor", "type": "range", "bounds": [1, 10], "value_type": "int"},
            {"name": "noise_scale", "type": "range", "bounds": [5e-4, 2e-1], "log_scale": True},
        ]
    elif args.model_type == "MDD_GAN":
        base_params = [
            {"name": "lr_G", "type": "range", "bounds": [1e-6, 1e-2], "log_scale": True},
            {"name": "lr_D", "type": "range", "bounds": [1e-6, 1e-2], "log_scale": True},
            {"name": "lambda_div", "type": "range", "bounds": [0.01, 0.3], "log_scale": True},
            {"name": "sample_batch_size_factor", "type": "range", "bounds": [1, 20], "value_type": "int"},
            {"name": "noise_scale", "type": "range", "bounds": [5e-4, 2e-1], "log_scale": True},
        ]
    elif args.model_type == "OT_GAN":
        base_params = [
            {"name": "lr_G", "type": "range", "bounds": [1e-7, 1e-2], "log_scale": True},
            {"name": "sample_batch_size_factor", "type": "range", "bounds": [1, 10], "value_type": "int"},
            {"name": "noise_scale", "type": "range", "bounds": [5e-4, 4e-1], "log_scale": True},
        ]
    elif args.model_type == "DDPM":
        base_params = [
            {"name": "lr", "type": "range", "bounds": [1e-5, 5e-3], "log_scale": True},
            {"name": "sample_batch_size_factor", "type": "range", "bounds": [10, 50], "value_type": "int"},
            {"name": "noise_scale", "type": "range", "bounds": [0.1, 5.0], "log_scale": True},
        ]
    else:
        raise ValueError(f"No HPO search space defined for model_type: {args.model_type}")

    # 2. Append architecture-specific parameters
    if args.architecture == 'deep-mlp':
        # Vary depth (hidden_layers)
        parameters = base_params + [
            {"name": "hidden_layers", "type": "range", "bounds": [6, 48], "value_type": "int"},
        ]
        
    elif args.architecture == 'wide-res':
        # Vary depth (n_resblocks)
        parameters = base_params + [
            {"name": "n_resblocks", "type": "range", "bounds": [6, 18], "value_type": "int"},
        ]
        
    else:
        parameters = base_params

    ax_client = AxClient(random_seed=args.seed0)
    ax_client.create_experiment(
        name=f"{args.wandb_group}_experiment",
        parameters=parameters,
        objectives={"robust_score": ObjectiveProperties(minimize=False)},
        choose_generation_strategy_kwargs={
            "num_initialization_trials": args.num_sobol_trials,
            "max_initialization_trials": args.num_sobol_trials,
            "enforce_sequential_optimization": False,
        },
        overwrite_existing_experiment=True,
    )

    print(f"\n--- Starting {args.num_sobol_trials} Sobol trials in parallel ---")
    sobol_jobs = {} # trial_idx -> list of dicts
    
    # First, collect all trial parameters
    trial_params = []
    for trial_idx in range(args.num_sobol_trials):
        params, trial_index = ax_client.get_next_trial()
        base_seed = args.seed0 + trial_idx * 1000
        seeds = [base_seed + i for i in range(args.n_seeds)]
        payload = vars(args).copy(); payload.update({k: v for k, v in params.items() if v is not None})
        payload["job_name"] = f"hpo-{wandb.run.id}-{trial_idx:02d}"
        trial_params.append((trial_idx, payload, seeds))
        sobol_jobs[trial_idx] = []
    
    os.makedirs(args.result_dir, exist_ok=True)
    
    # Submit jobs by data percentage priority: ALL high-percentage jobs first, then ALL low-percentage jobs
    sorted_data_percs = sorted(data_percs, reverse=True)
    for i, dp in enumerate(sorted_data_percs):
        print(f"\n--- Launching ALL {dp}% jobs across {args.num_sobol_trials} trials ---")
        for trial_idx, payload, seeds in trial_params:
            for s in seeds:
                jid, rjson = _submit_seed_job(payload, s, trial_idx, args.result_dir, dp, args.worker_resource_sobol)
                sobol_jobs[trial_idx].append({"jid": jid, "rjson": rjson, "dp": dp, "seed": s})
        
        # Wait 10 seconds after launching ALL jobs for this data percentage
        if i == 0:  # Only wait after the highest data percentage
            print(f"Waiting 10 seconds after launching ALL {dp}% jobs...")
            time.sleep(10)
    all_submitted = {j["jid"]: (trial_idx, j) for trial_idx, lst in sobol_jobs.items() for j in lst}
    pending_jids = set(all_submitted.keys())

    # aggregate: trial_idx -> dp -> list[feasible_pct over seeds]
    trial_vals = {ti: {dp: [] for dp in data_percs} for ti in sobol_jobs}
    
    while pending_jids:
        for jid in list(pending_jids):
            ti, meta = all_submitted[jid]
            rjson, dp = meta["rjson"], meta["dp"]
            if os.path.exists(rjson):
                try:
                    with open(rjson, "r") as f:
                        d = json.load(f)
                    val = float(d.get("feasible_pct", 0.0))
                    status = d.get("status", "unknown")
                    if status == "error":
                        print(f"[HPO] Job {jid} failed with error: {d.get('error', 'Unknown error')}")
                        if 'traceback' in d:
                            print(f"[HPO] Traceback: {d['traceback']}")
                    trial_vals[ti][dp].append(val)
                except Exception as e:
                    print(f"[HPO] Failed to read result file {rjson}: {e}")
                    trial_vals[ti][dp].append(0.0)
                finally:
                    try:
                        os.remove(rjson)
                    except:
                        pass
                    pending_jids.remove(jid)
        if pending_jids:
            print(f"Waiting for {len(pending_jids)} Sobol jobs...")
            time.sleep(args.poll_interval)

    for ti in sorted(trial_vals.keys()):
        # per-dp worst-two mean
        mu_w2_per_dp = {dp: _worst_k_mean(trial_vals[ti][dp]) for dp in data_percs}
        # robust geometric mean in percent, scale-preserving
        eps = 1e-9
        prod = 1.0
        K = len(data_percs)
        for dp in data_percs:
            prod *= max(mu_w2_per_dp[dp], 0.0) / 100.0 + eps
        robust_score = 100.0 * (prod ** (1.0 / K))
        
        params = ax_client.get_trial_parameters(ti)
        ax_client.complete_trial(trial_index=ti, raw_data={"robust_score": (robust_score, 1e-5)})
        
        # track best & log
        if robust_score > best_metric_so_far:
            best_metric_so_far, best_params_so_far = robust_score, params.copy()
            wandb.run.summary["best_robust_score_so_far"] = robust_score
            wandb.run.summary["best_params_so_far"] = best_params_so_far
        
        log = {"trial": ti, "robust_score": robust_score}
        for dp, v in mu_w2_per_dp.items():
            log[f"mu_w2_dp{dp}"] = v
        log.update(params)
        wandb.log(log)

    print("\n--- Sobol phase finished ---")

    print(f"\n--- Starting {args.trials - args.num_sobol_trials} Bayesian Optimization trials (sequentially) ---")
    for trial_idx in range(args.num_sobol_trials, args.trials):
        params, trial_index = ax_client.get_next_trial()
        base_seed = args.seed0 + trial_idx * 1000
        seeds = [base_seed + i for i in range(args.n_seeds)]
        payload = vars(args).copy(); payload.update({k: v for k, v in params.items() if v is not None})
        payload["job_name"] = f"hpo-{wandb.run.id}-{trial_idx:02d}"
        os.makedirs(args.result_dir, exist_ok=True)
        
        print(f"\n--- Starting Trial {trial_idx+1}/{args.trials} with {args.n_seeds} seeds ---")
        print(f"Parameters: {params}")

        # Submit jobs - prioritize high data percentage jobs first
        jid_meta = []
        sorted_data_percs = sorted(data_percs, reverse=True)
        for i, dp in enumerate(sorted_data_percs):
            print(f"Launching {dp}% jobs for trial {trial_idx}")
            for s in seeds:
                jid, rjson = _submit_seed_job(payload, s, trial_idx, args.result_dir, dp, args.worker_resource_bayesopt)
                jid_meta.append({"jid": jid, "rjson": rjson, "dp": dp, "seed": s})
            # Wait 10 seconds after launching the largest data percentage jobs
            if i == 0:
                print(f"Waiting 10 seconds after launching largest data percentage ({dp}%) jobs...")
                time.sleep(10)
        print(f"Submitted {len(jid_meta)} jobs")

        # Poll & aggregate
        vals_per_dp = {dp: [] for dp in data_percs}
        pending = {j["jid"] for j in jid_meta}
        idx_by_jid = {j["jid"]: j for j in jid_meta}
        while pending:
            for jid in list(pending):
                meta, rjson, dp = idx_by_jid[jid], idx_by_jid[jid]["rjson"], idx_by_jid[jid]["dp"]
                if os.path.exists(rjson):
                    try:
                        with open(rjson, "r") as f:
                            d = json.load(f)
                        val = float(d.get("feasible_pct", 0.0))
                        status = d.get("status", "unknown")
                        if status == "error":
                            print(f"[HPO] Job {jid} failed with error: {d.get('error', 'Unknown error')}")
                            if 'traceback' in d:
                                print(f"[HPO] Traceback: {d['traceback']}")
                        vals_per_dp[dp].append(val)
                    except Exception as e:
                        print(f"[HPO] Failed to read result file {rjson}: {e}")
                        vals_per_dp[dp].append(0.0)
                    finally:
                        try:
                            os.remove(rjson)
                        except:
                            pass
                        pending.remove(jid)
            if pending:
                time.sleep(args.poll_interval)
        
        # Calculate robust score
        mu_w2_per_dp = {dp: _worst_k_mean(vals_per_dp[dp]) for dp in data_percs}
        eps = 1e-9
        prod = 1.0
        K = len(data_percs)
        for dp in data_percs:
            prod *= max(mu_w2_per_dp[dp], 0.0) / 100.0 + eps
        robust_score = 100.0 * (prod ** (1.0 / K))

        ax_client.complete_trial(trial_index=trial_idx, raw_data={"robust_score": (robust_score, 1e-5)})
        if robust_score > best_metric_so_far:
            print(f"New best robust score found: {robust_score:.2f}% (previously: {best_metric_so_far:.2f}%)")
            best_metric_so_far, best_params_so_far = robust_score, params.copy()
            wandb.run.summary["best_robust_score_so_far"] = robust_score
            wandb.run.summary["best_params_so_far"] = best_params_so_far
        
        # best & wandb logging same as above
        log = {"trial": trial_idx, "robust_score": robust_score}
        for dp, v in mu_w2_per_dp.items():
            log[f"mu_w2_dp{dp}"] = v
        log.update(params)
        wandb.log(log)

    print("\n--- HPO Finished ---")
    best_parameters, best_values = ax_client.get_best_parameters()
    print("\nBest params:", best_parameters)
    print("Best robust score (%):", best_values[0])

    # log final results and artifact to wandb
    if wandb.run:
        wandb.run.summary["final_best_params"] = best_parameters
        wandb.run.summary["final_best_robust_score"] = best_values[0]

        filepath = os.path.join(wandb_dir, f"ax_experiment_{wandb.run.id}.json")
        ax_client.save_to_json_file(filepath=filepath)
        artifact = wandb.Artifact(f'ax_exp_{wandb.run.id}', type='ax-experiment')
        artifact.add_file(filepath)
        wandb.log_artifact(artifact)
        os.remove(filepath)

        wandb.finish()

if __name__ == "__main__":
    main()

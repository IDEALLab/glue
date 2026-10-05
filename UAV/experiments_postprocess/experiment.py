import wandb
import torch
import os
import math
import sys

import json
import warnings
import pandas as pd
from tqdm import tqdm
import numpy as np
import shutil
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Add project root to path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.opti_params import get_opti_case, coordination_latent_scale, internals_n_boxes, cargo_mass_lim
from UAV.experiments_postprocess.latex_params import text_width, rc_params
from UAV.subsystems.internals_model.autoregressive_generator import volume_limits as internals_box_volume_limits

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)  # UAV directory
figures_path = os.path.join(parent_dir, "figures")
os.makedirs(figures_path, exist_ok=True)

from UAV.subsystems import forward
from UAV.subsystems.forward.forward import scale_params, load_models_and_data, instantiate_geometry, forward as forward_pass
from UAV.experiments_postprocess.plot_optimality_violin import plot_optimality_violin
from UAV.experiments_postprocess.plot_compact_optimality import plot_compact_optimality
from UAV.experiments_postprocess.plot_opt_vs_compute import plot_opt_vs_compute
from UAV.experiments_postprocess.plot_opt_vs_diversity import plot_opt_vs_diversity
from UAV.experiments_postprocess.plot_compact_opt_vs_diversity import plot_compact_opt_vs_diversity
from UAV.experiments_postprocess.plot_compact_opt_vs_compute import plot_compact_opt_vs_compute
from UAV.experiments_postprocess.plot_compact_dimzJ import plot_compact_dimzJ
from UAV.II_train_DD_coordination.inference import load_and_generate_samples

from UAV.subsystems.wing_model.wing_generator import Re_lims, Ma_lims, chord_lims, V_lims, alt_lims
from UAV.geometry.mission import BatchMission, Mission
from UAV.geometry.fuselage import Fuselage
from UAV.geometry.aircraft import Aircraft
from UAV.geometry.bezwing import BezWing
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.internals import Internals
from UAV.subsystems.forward.subsystem_inference import fuselage_inference, wing_inference, internals_inference_batched, load_subsystem_models
from UAV.subsystems.fuselage_model.fuselage_ae import fuselage_constants, train_columns

from UAV.experiments_postprocess.wandb_config import PROJECT_MAP, DEFAULT_ENTITY, get_entity, get_project

WANDB_ENTITY = os.getenv("WANDB_ENTITY")
WANDB_API_KEY = os.getenv("WANDB_API_KEY")


class Experiment:

    # ------------------------------------------------------------
    #    Result artifacts for ALM-GD and TuRBO Bayesopt
    # ------------------------------------------------------------
    
    RESULT_ARTIFACT = {
        "alm_gd": {"type": "optimizer_output", "name_substr": "optimization_results"},
        "bayesopt": {"type": "results", "name_substr": None},
    }

    # ------------------------------------------------------------
    #                   Initialize Experiment
    # ------------------------------------------------------------

    def __init__(self, type, group_name, refresh=False, plot_index=None, label=None,
                 data_perc=None, subsample_method=None, wandb_project=None, wandb_entity=None,
                 seed=42, color=None, marker=None, linestyle=None, artifact_download_dir=None, skip_bxi_flops=False,
                 legacy_cargo_mass=False, legacy_box_placement=False, legacy_fuselage_norm_params=False):

        self.group_name = group_name
        self.type = type
        self.refresh = refresh
        self.plot_index = plot_index
        self.label = label
        self.color = color
        self.marker = marker
        self.linestyle = linestyle
        self.data_perc = data_perc
        self.subsample_method = subsample_method  # "best" | "random" | "diversity"
        self.seed = seed
        self.wandb_project = wandb_project
        self.legacy_cargo_mass = legacy_cargo_mass
        self.legacy_box_placement = legacy_box_placement
        self.legacy_fuselage_norm_params = legacy_fuselage_norm_params
        if wandb_entity:
            self.wandb_entity = wandb_entity
        else:
            _project = self.wandb_project or get_project(self.type)
            self.wandb_entity = get_entity(_project)
        self.artifact_download_dir = artifact_download_dir if artifact_download_dir else "."
        self.skip_bxi_flops = skip_bxi_flops
        
        os.makedirs(self.artifact_download_dir, exist_ok=True)
        
        assert type in ["joint_model", "alm_gd", "bayesopt", "do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]
        
        if self.data_perc is not None:
            assert 0 < float(self.data_perc) <= 100
            assert self.subsample_method in ("best", "random", "diversity")

        self.getRuns()

    # ------------------------------------------------------------
    #                   Pull Runs from W&B
    # ------------------------------------------------------------

    def getRuns(self):
        
        # Allow manual override of the W&B project. If not supplied, use defaults.
        WANDB_PROJECT = self.wandb_project if getattr(self, 'wandb_project', None) else get_project(self.type)
        
        if self.wandb_entity != DEFAULT_ENTITY:
            print(f"Using non-default W&B entity: '{self.wandb_entity}' (default is '{DEFAULT_ENTITY}')")

        cache_dir = os.path.join(script_dir, "wandb_cache", self.type, self.group_name)
        runs_cache_file = os.path.join(cache_dir, "runs_cache.json")
        cached_vars_file = os.path.join(cache_dir, "cached_vars.pt")

        # If we have the actual data cache and not refreshing, we don't need to fetch runs from WandB
        if not self.refresh and not os.path.exists(runs_cache_file) and os.path.exists(cached_vars_file):
            print(f"Found cached data at {cached_vars_file}, skipping WandB runs fetch...")
            self.runs = []
            return

        if not self.refresh and os.path.exists(runs_cache_file):
            try:
                print(f"Loading cached runs from {runs_cache_file}...")
                print(f"  W&B path: {self.wandb_entity}/{WANDB_PROJECT} (group: {self.group_name})")
                with open(runs_cache_file, 'r') as f:
                    cached_runs_data = json.load(f)

                class MockArtifact:
                    def __init__(self, artifact_data, project, entity):
                        self.type = artifact_data['type']
                        self.name = artifact_data['name']
                        self._project = project
                        self._entity = entity
                        self._api = wandb.Api()

                    def download(self, root="."):
                        # This is a targeted API call and should be faster than listing all runs/artifacts
                        artifact_path = f"{self._entity}/{self._project}/{self.name}"
                        artifact = self._api.artifact(artifact_path, type=self.type)
                        return artifact.download(root=root)

                class MockRun:
                    def __init__(self, run_data, project, entity):
                        self.id = run_data['id']
                        self.name = run_data['name']
                        self.state = run_data['state']
                        self.config = run_data['config']
                        self.summary = run_data['summary']
                        self.path = run_data['path']
                        self._artifacts_data = run_data['artifacts']
                        self._project = project
                        self._entity = entity

                    def logged_artifacts(self):
                        return [MockArtifact(art, self._project, self._entity) for art in self._artifacts_data]

                self.runs = [MockRun(data, WANDB_PROJECT, self.wandb_entity) for data in cached_runs_data]
                print(f"Found {len(self.runs)} cached runs for group '{self.group_name}'.")
                return
            except Exception as e:
                print(f"Failed to load or parse cached runs: {e}. Fetching fresh runs from wandb.")

        if WANDB_PROJECT:
            try:
                wandb_path = f"{self.wandb_entity}/{WANDB_PROJECT}"
                print(f"Loading Runs from W&B...")
                print(f"  path: {wandb_path}")
                print(f"  group: {self.group_name}")
                runs = list(wandb.Api().runs(wandb_path, filters={"group": self.group_name}))
                self.runs = runs
                
                if len(self.runs) == 0:
                    raise ValueError(
                        f"No runs found!\n"
                        f"   Entity: {self.wandb_entity}\n"
                        f"   Project: {WANDB_PROJECT}\n"
                        f"   Group: {self.group_name}\n"
                        f"   Full path: {wandb_path}\n"
                    )
                
                print(f"Found {len(self.runs)} runs online.")

                # Populate cache
                try:
                    serializable_runs = []
                    print("Fetching run details for caching...")
                    for run in tqdm(self.runs, desc="Caching runs", ncols=100):
                        try:
                            # This is the part that can be slow as it fetches artifact info for each run
                            artifacts = [{'type': art.type, 'name': art.name} for art in run.logged_artifacts()]
                            
                            cfg = wandb.util.json_friendly(dict(run.config)) if hasattr(wandb, 'util') else dict(run.config)
                            # Convert summary to regular dict to avoid SummarySubDict serialization issues
                            summ = dict(run.summary) if hasattr(run.summary, '__iter__') else {}

                            serializable_run = {
                                'id': run.id,
                                'name': run.name,
                                'state': run.state,
                                'config': cfg,
                                'summary': summ,
                                'path': run.path,
                                'artifacts': artifacts
                            }
                            serializable_runs.append(serializable_run)
                        except Exception as e:
                            warnings.warn(f"Could not process run {run.name} ({run.id}) for caching: {e}")

                    os.makedirs(cache_dir, exist_ok=True)
                    with open(runs_cache_file, 'w') as f:
                        json.dump(serializable_runs, f, indent=2)
                    print(f"Cached {len(serializable_runs)} runs to {runs_cache_file}")
                except Exception as cache_err:
                    print(f"Warning: failed to write runs cache: {cache_err}")

            except Exception as e:
                print(f"Error loading runs from W&B: {e}")
                print(f"   Entity: {self.wandb_entity}")
                print(f"   Project: {WANDB_PROJECT}")
                print(f"   Group: {self.group_name}")
                self.runs = []
                raise e
        else:
            raise ValueError(
                f"No W&B project found for experiment type '{self.type}'.\n"
                f"   Available types: {list(PROJECT_MAP.keys())}\n"
            )

    # ------------------------------------------------------------
    #    NPZ normalization for ALM-GD and Bayesopt samples
    # ------------------------------------------------------------

    def _normalize_npz(self, data):
        """Normalize ALM-GD / BayesOpt npz."""
        # select source dict(s)
        def _maybe_item(x): 
            return x.item() if isinstance(x, np.ndarray) and x.ndim == 0 else x

        keep = ['z_w1','z_w2','z_F','z_I','l1_req','l2_req','pl_w1','pl_w2','pl_I']

        if self.type == "bayesopt" and 'feasible_solutions' in data:
            src = _maybe_item(data['feasible_solutions'])
            n = src['z_w1'].shape[0]
            opt = {k: torch.from_numpy(src[k]).float() for k in keep}
            req = _maybe_item(data['requirements'])
            const = {
                'cargo_mass_samples': torch.full((n,), float(req['cargo_mass'])),
                'V_samples':          torch.full((n,), float(req['V'])),
                'alt_samples':        torch.full((n,), float(req['alt'])),
                'cargo_vols_samples': torch.tensor(req['cargo_vols']).float().unsqueeze(0).repeat(n,1),
            }
        else:
            # ALM-GD, or BayesOpt with single best
            src = _maybe_item(data['optim_vars'])
            opt = {k: torch.tensor(src[k], dtype=torch.float32) for k in keep}
            n = opt['z_w1'].shape[0] if opt['z_w1'].ndim > 1 else 1
            if self.type == "alm_gd":
                const_src = _maybe_item(data['constant_vars'])
                const = {
                    'cargo_mass_samples': torch.tensor(const_src['cargo_mass_samples']).float(),
                    'V_samples':          torch.tensor(const_src['V_samples']).float(),
                    'alt_samples':        torch.tensor(const_src['alt_samples']).float(),
                    'cargo_vols_samples': torch.tensor(const_src['cargo_vols_samples']).float(),
                }
            else:
                req = _maybe_item(data['requirements'])
                const = {
                    'cargo_mass_samples': torch.full((n,), float(req['cargo_mass'])),
                    'V_samples':          torch.full((n,), float(req['V'])),
                    'alt_samples':        torch.full((n,), float(req['alt'])),
                    'cargo_vols_samples': torch.tensor(req['cargo_vols']).float().unsqueeze(0).repeat(n,1),
                }

        # enforce ALM-GD shapes
        for k in ['l1_req','l2_req']:
            if opt[k].ndim == 1: opt[k] = opt[k].unsqueeze(1)
        return opt, const, (opt['z_w1'].shape[0] if opt['z_w1'].ndim > 1 else 1)

    def _load_runs_samples(self, runs):
        """Read result artifacts of the runs and merge them (ALM-GD, BayesOpt)."""
        all_opt = []
        all_const = []
        total = 0
        
        for run in runs:

            spec = self.RESULT_ARTIFACT[self.type]
            art = None
            for a in run.logged_artifacts():
                if a.type == spec['type'] and (spec['name_substr'] is None or spec['name_substr'] in a.name):
                    art = a
                    break
            
            if art is None:
                print(f"Skipping run {getattr(run,'name','?')} - no matching artifact found (type='{spec['type']}', name_substr='{spec['name_substr']}')")
                continue
                
            tmp = os.path.join(self.artifact_download_dir, f"temp_{self.type}_{run.id}")
            os.makedirs(tmp, exist_ok=True)
            
            try:
                art.download(root=tmp)
                npz_candidates = [os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".npz")]
                if not npz_candidates:
                    print(f"Run {getattr(run,'name','?')} - artifact downloaded but no .npz found in {tmp}; skipping.")
                    continue
                npz_path = npz_candidates[0]
                data = np.load(npz_path, allow_pickle=True)
                opt, const, n = self._normalize_npz(data)
                all_opt.append(opt)
                all_const.append(const)
                total += n
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

        if not all_opt:
            print("DEBUG: _load_runs_samples found no valid artifacts to load; returning empty.")
            return {}, {}, 0

        merged_opt = {k: torch.cat([d[k] for d in all_opt], dim=0) for k in all_opt[0]}
        merged_const = {k: torch.cat([d[k] for d in all_const], dim=0) for k in all_const[0]}
        return merged_opt, merged_const, total

    # ------------------------------------------------------------
    #   Check Case Consistency - Do the saved environmental variables defined in code line up with the case stored in W&B?
    # ------------------------------------------------------------

    def checkCase(self):
        if not self.runs:
            WANDB_PROJECT = self.wandb_project if getattr(self, 'wandb_project', None) else get_project(self.type)
            wandb_path = f"{self.wandb_entity}/{WANDB_PROJECT}"
            print(f"No runs found. Skipping check.")
            print(f"   Group: {self.group_name}")
            print(f"   Type: {self.type}")
            print(f"   W&B Path: {wandb_path}")
            return None

        first_run = self.runs[0]
        # wandb config is a list where [0] is the actual config dict and [1] is metadata
        config_dict = first_run.config[0] if isinstance(first_run.config, list) else first_run.config
        case_name = config_dict.get("case_name")

        if case_name is None:
            raise ValueError(f"Run {first_run.name} does not have 'case_name' in its config.")

        for run in self.runs:
            run_config_dict = run.config[0] if isinstance(run.config, list) else run.config
            if run_config_dict.get("case_name") != case_name:
                raise ValueError(
                    f"Inconsistent case names in run group. Found {run_config_dict.get('case_name')} and {case_name}."
                )
        
        # perform detailed parameter checks
        if self.type not in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
            (
                λ_mass_true,
                λ_drag_true,
                cargo_mass_const_true,
                volume_requirements_const_true,
                V_const_true,
                alt_const_true,
                training_condition_true,
            ) = get_opti_case(case_name)

            training_condition_warned = False
            
            for run in self.runs:
                config = run.config[0] if isinstance(run.config, list) else run.config
                training_condition_run = config.get("training_condition")
                if training_condition_run is None:
                    
                    # Fallback route (a): infer from get_opti_case(case_name)
                    if not training_condition_warned:
                        warnings.warn(
                            f"'training_condition' not found in config for some runs. "
                            f"Inferring from get_opti_case('{case_name}') -> '{training_condition_true}'."
                        )
                        training_condition_warned = True
                    training_condition_run = training_condition_true if training_condition_true is not None else "fixed"

                if training_condition_run != training_condition_true:
                    raise ValueError(f"'training_condition' mismatch for run {run.name}. "
                                     f"Expected {training_condition_true}, got {training_condition_run}")

                params_to_check = {
                    "λ_mass": (config.get("λ_mass"), λ_mass_true),
                    "λ_drag": (config.get("λ_drag"), λ_drag_true),
                }

                # Only check constant parameters if the model was trained on a single case
                if training_condition_run in ("fixed", "fixed_except_boxes"):
                    params_to_check.update({
                        "cargo_mass_const": (config.get("cargo_mass_const"), cargo_mass_const_true),
                        "V_const": (config.get("V_const"), V_const_true),
                        "alt_const": (config.get("alt_const"), alt_const_true),
                    })

                for name, (run_val, true_val) in params_to_check.items():
                    if run_val is None:
                        raise ValueError(f"'{name}' not found in config for run {run.name}")
                    if not math.isclose(run_val, true_val):
                        raise ValueError(f"'{name}' mismatch for run {run.name}. Expected {true_val}, got {run_val}")
                
                if training_condition_run == "fixed":
                    vol_req_run = config.get("volume_requirements_const")
                    if vol_req_run is None:
                        raise ValueError(f"'volume_requirements_const' not found in config for run {run.name}")
                    
                    vol_req_run_tensor = torch.tensor(vol_req_run, dtype=torch.float32)
                    if not torch.allclose(vol_req_run_tensor, volume_requirements_const_true.float()):
                        raise ValueError(
                            f"volume_requirements_const mismatch for run {run.name}. "
                            f"Expected {volume_requirements_const_true.tolist()}, got {vol_req_run}"
                        )

        return case_name

    def sampleCoordinationModel(self, n_samples=1000):

        assert self.type == "joint_model" # keeping type string for compatibility
        
        from UAV.III_train_DF_coordination.coordination_model import CoordinationModel, coordination_latent_scale
        from scipy.stats import qmc
        import shutil
        
        if not self.runs:
            WANDB_PROJECT = self.wandb_project if getattr(self, 'wandb_project', None) else get_project(self.type)
            wandb_path = f"{self.wandb_entity}/{WANDB_PROJECT}"
            raise ValueError(
                f"No runs found for coordination model sampling!\n"
                f"   Group: {self.group_name}\n"
                f"   Type: {self.type}\n"
                f"   W&B Path: {wandb_path}\n"
            )
            
        case_name = self.checkCase()
        if case_name is None:
            raise ValueError(
                "Case consistency check failed - no runs found. "
                "See the printed diagnostic information above for details."
            )
            
        cache_dir = os.path.join(script_dir, "./wandb_cache", self.type, self.group_name)
        cache_file = os.path.join(cache_dir, "cached_vars.pt")
        
        if not self.refresh:
            if os.path.exists(cache_file):
                try:
                    existing_data = torch.load(cache_file, weights_only=False)
                    self.merged_optim_vars = existing_data['merged_optim_vars']
                    self.merged_constant_vars = existing_data['merged_constant_vars'] 
                    self.batch_size = existing_data['batch_size']
                    self.epochs = existing_data.get('epochs')
                    self.avg_total_gflops = existing_data.get('avg_total_gflops')
                    self.total_bxi = existing_data.get('total_bxi')
                    self.zj_dim = existing_data.get('zj_dim', 2)
                    print(f"Loaded {self.batch_size} samples from existing cache (zj_dim: {self.zj_dim})")
                    return True
                except Exception as e:
                    print(f"Could not load existing cache: {e}")
            raise FileNotFoundError(
                f"Cache file not found at {cache_file}. "
                f"When refresh=False, cached variables must exist. "
                f"Either set refresh=True to download from wandb, or ensure the cache exists."
            )
        else:
            existing_run_ids = set()
            existing_data = None
            if os.path.exists(cache_file):
                try:
                    existing_data = torch.load(cache_file, weights_only=False)
                    if 'run_ids' in existing_data:
                        existing_run_ids = set(existing_data['run_ids'])
                    print(f"Found existing joint model cache with {len(existing_run_ids)} runs")
                except Exception as e:
                    print(f"Could not load existing joint model cache: {e}")
                    existing_data = None
        
            # Filter for finished runs with artifacts
            finished_runs = []
            new_runs = []
            
            for run in self.runs:
                if run.state != "finished":
                    print(f"Skipping joint model run {run.name} - state: {run.state}")
                    continue
                    
                has_artifact = False
                for art in run.logged_artifacts():
                    if art.type == 'model' and ('joint_model' in art.name or 'coordination_model' in art.name):
                        has_artifact = True
                        break
                        
                if not has_artifact:
                    print(f"Skipping joint model run {run.name} - no joint_model artifact found")
                    continue
                    
                finished_runs.append(run)
                
                if run.id not in existing_run_ids:
                    new_runs.append(run)
                    print(f"Found new joint model run: {run.name} (ID: {run.id})")
            
            if not new_runs:
                print("No new finished joint model runs with artifacts found")
                if existing_data:
                    self.merged_optim_vars = existing_data['merged_optim_vars']
                    self.merged_constant_vars = existing_data['merged_constant_vars'] 
                    self.batch_size = existing_data['batch_size']
                    self.epochs = existing_data.get('epochs')
                    self.avg_total_gflops = existing_data.get('avg_total_gflops')
                    self.total_bxi = existing_data.get('total_bxi')
                    self.zj_dim = existing_data.get('zj_dim', 2)
                    return True
                # If no existing data and no new runs, fall back to processing all finished runs
                if not finished_runs:
                    raise ValueError("No finished joint model runs found")
                print("No existing cache, processing all finished runs")
                runs_to_process = finished_runs
            else:
                print(f"Found {len(new_runs)} new finished joint model runs to process")
                runs_to_process = new_runs
        
        # Filter runs_to_process for finished runs with artifacts if refresh is False
        if not self.refresh:
            filtered_runs = []
            for run in runs_to_process:
                if run.state != "finished":
                    print(f"Skipping joint model run {run.name} - state: {run.state}")
                    continue
                    
                has_artifact = False
                for art in run.logged_artifacts():
                    if art.type == 'model' and ('joint_model' in art.name or 'coordination_model' in art.name):
                        has_artifact = True
                        break
                        
                if not has_artifact:
                    print(f"Skipping joint model run {run.name} - no joint_model artifact found")
                    continue
                    
                filtered_runs.append(run)
            
            runs_to_process = filtered_runs
            if not runs_to_process:
                raise ValueError("No finished joint model runs with artifacts found")
            
        (λ_mass, λ_drag, cargo_mass_const, volume_requirements_const, 
         V_const, alt_const, _) = get_opti_case(case_name)
        
        print(f"\n[Joint Model] Sampling joint models with case: {case_name}")
        print(f"Using parameters: cargo_mass={cargo_mass_const}, V={V_const}, alt={alt_const}")
        
        all_optim_vars = []
        all_constant_vars = []
        all_total_gflops = []
        all_epochs = []
        all_compute_bxi_per_run = []
        all_zj_dims = []
        self.reference_shapes = None
        
        for i, run in enumerate(runs_to_process):
            print(f"Processing run {i+1}/{len(runs_to_process)}: {run.name}")
            
            total_gflops = run.summary.get("total_gflops")
            if total_gflops is not None:
                all_total_gflops.append(total_gflops)
            else:
                warnings.warn(f"No total_gflops found for run {run.name}. Will be ignored in compute plots.")
            
            epochs = run.config.get("epochs")
            if epochs:
                all_epochs.append(epochs)
            else:
                raise ValueError(f"No epochs found for run {run.name}")

            # Prefer per-run total_bxi logged during training; fallback to batch_size*epochs
            total_bxi_summary = run.summary.get("total_bxi")
            if total_bxi_summary is not None:
                all_compute_bxi_per_run.append(float(total_bxi_summary))
            else:
                batch_size = run.config.get("batch_size")
                if batch_size and epochs:
                    all_compute_bxi_per_run.append(batch_size * epochs)
                else:
                    warnings.warn(f"Could not calculate compute_bxi for run {run.name}")

            artifact_dir = os.path.join(self.artifact_download_dir, f"temp_joint_model_{run.id}")
            
            try:
                artifact = None
                for art in run.logged_artifacts():
                    if art.type == 'model' and ('joint_model' in art.name or 'coordination_model' in art.name):
                        artifact = art
                        break
                
                if artifact is None:
                    raise ValueError(f"No joint model artifact found for run {run.name}")
                
                if not os.path.exists(artifact_dir):
                    os.makedirs(artifact_dir)
                
                artifact.download(root=artifact_dir)
                
                downloaded_files = os.listdir(artifact_dir)
                model_file = None
                for file in downloaded_files:
                    if file.endswith('.pth'):
                        model_file = os.path.join(artifact_dir, file)
                        break
                        
                if model_file is None:
                    raise ValueError(f"No .pth model file found in artifact for run {run.name}")
                
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                zj_dim = run.config.get("zj_dim")
                if zj_dim is None:
                    # Fallback for older runs that might not have this parameter
                    print(f"Warning: zj_dim not found in run config for {run.name}, using default value of 2")
                    zj_dim = 2
                all_zj_dims.append(zj_dim)
                
                cfg = run.config[0] if isinstance(run.config, list) else run.config

                coordination_model = CoordinationModel(
                    zj_dim=zj_dim,
                    device=device,
                    legacy_cargo_mass=self.legacy_cargo_mass
                ).to(device)

                # Load checkpoint with backward compatibility for old naming
                state_dict = torch.load(model_file, map_location=device)
                # Convert old joint_model_main_block -> coordination_model_main_block
                if any(k.startswith('joint_model_main_block') for k in state_dict.keys()):
                    state_dict = {k.replace('joint_model_main_block', 'coordination_model_main_block'): v
                                  for k, v in state_dict.items()}
                coordination_model.load_state_dict(state_dict)
                coordination_model.eval()
                
                # Generate Latin Hypercube samples for z_joint with improved space-filling
                sampler = qmc.LatinHypercube(
                    d=zj_dim,
                    scramble=True
                )
                lhs = sampler.random(n=n_samples)  # in [0,1]^d
                scaled = qmc.scale(
                    lhs,
                    l_bounds=[-coordination_latent_scale]*zj_dim,
                    u_bounds=[+coordination_latent_scale]*zj_dim
                )
                
                z_joint = torch.tensor(scaled, dtype=torch.float32, device=device)

                _, _, _, _, _, _, training_condition = get_opti_case(case_name)
                
                if training_condition == "fixed":
                    
                    V = V_const * torch.ones(n_samples, device=device)
                    alt = alt_const * torch.ones(n_samples, device=device)
                    cargo_mass = cargo_mass_const * torch.ones(n_samples, device=device)
                    internals_vol_req = volume_requirements_const.unsqueeze(0).expand(n_samples, -1).to(device)

                elif training_condition == "fixed_except_boxes":

                    V = V_const * torch.ones(n_samples, device=device)
                    alt = alt_const * torch.ones(n_samples, device=device)
                    cargo_mass = cargo_mass_const * torch.ones(n_samples, device=device)
                    internals_vol_req = torch.distributions.Uniform(internals_box_volume_limits[0], internals_box_volume_limits[1]).sample((n_samples,internals_n_boxes)).to(device)

                elif training_condition == "full_range":         # --> train on full range of conditions
                    
                    alt = torch.distributions.Uniform(alt_lims[0], alt_lims[1]).sample((n_samples,)).to(device)
                    missions = BatchMission(0, alt)
                    rho, mu, a = missions.getDensityViscositySpeedofSound()
                    
                    min_V = torch.max(torch.max(Ma_lims[0]*a, Re_lims[0]*mu/rho * (1/chord_lims[1])), V_lims[0]*torch.ones_like(mu))
                    max_V = torch.min(torch.min(Ma_lims[1]*a, Re_lims[1]*mu/rho * (1/chord_lims[0])), V_lims[1]*torch.ones_like(mu))
                    V = (min_V + torch.rand(n_samples, device=device)*(max_V-min_V))

                    # Use legacy range [10,200] for Sept 2025 runs, else current [50,200]
                    cargo_mass_lim_eval = [10, 200] if self.legacy_cargo_mass else [50, 200]
                    cargo_mass = torch.distributions.Uniform(cargo_mass_lim_eval[0], cargo_mass_lim_eval[1]).sample((n_samples,)).to(device)
                    internals_vol_req = torch.distributions.Uniform(internals_box_volume_limits[0], internals_box_volume_limits[1]).sample((n_samples,internals_n_boxes)).to(device)

                
                with torch.no_grad():
                    z_fus, z_w1, z_w2, l1_req, l2_req, pl_w1, pl_w2, z_I, pl_I, z_fus_n, z_w1_n, z_w2_n = coordination_model.forward(z_joint, cargo_mass, internals_vol_req, V, alt)
                
                optim_vars_dict = {
                    'z_F': z_fus.cpu(),
                    'z_w1': z_w1.cpu(), 
                    'z_w2': z_w2.cpu(),
                    'z_I': z_I.cpu(),
                    'l1_req': l1_req.cpu(),
                    'l2_req': l2_req.cpu(),
                    'pl_w1': pl_w1.cpu(),  
                    'pl_w2': pl_w2.cpu(), 
                    'pl_I': pl_I.cpu()  
                }
                
                constant_vars_dict = {
                    'cargo_mass_samples': cargo_mass.cpu(),
                    'V_samples': V.cpu(),
                    'alt_samples': alt.cpu(),
                    'cargo_vols_samples': internals_vol_req.cpu()
                }
                
                all_optim_vars.append(optim_vars_dict)
                all_constant_vars.append(constant_vars_dict)
                                
                if self.reference_shapes is None:
                    self.reference_shapes = {k: v.shape for k, v in optim_vars_dict.items()}
                else:
                    for key, tensor in optim_vars_dict.items():
                        if tensor.shape != self.reference_shapes[key]:
                            raise ValueError(f"Shape mismatch for {key} in run {run.name}. "
                                           f"Expected {self.reference_shapes[key]}, got {tensor.shape}") 
                
            except (EOFError, RuntimeError) as e:
                warnings.warn(f"Skipping run {run.name} due to a model loading error: {e}")
                import traceback
                traceback.print_exc()
                continue
            except Exception as e:
                print(f"Error processing run {run.name}: {e}")
                import traceback
                traceback.print_exc()
                continue
            finally:
                if os.path.exists(artifact_dir):
                    shutil.rmtree(artifact_dir)
        
        if not all_optim_vars:
            raise ValueError("No optimization variables were successfully loaded")

        if all_total_gflops:
            self.avg_total_gflops = np.mean(all_total_gflops)
        else:
            self.avg_total_gflops = None
            
        if all_zj_dims:
            if len(set(all_zj_dims)) > 1:
                raise ValueError(f"Runs in group {self.group_name} have different zj_dim values: {set(all_zj_dims)}.")
            self.zj_dim = all_zj_dims[0]
        else:
            self.zj_dim = existing_data.get('zj_dim', 2) if (existing_data and 'zj_dim' in existing_data) else 2
            
        new_total_bxi = torch.tensor([float(bxi) for bxi in all_compute_bxi_per_run]).mean()

        if all_epochs:
            if len(set(all_epochs)) > 1:
                raise ValueError(f"Runs in group {self.group_name} have different epoch counts: {set(all_epochs)}.")
            self.epochs = all_epochs[0]
        else:
            self.epochs = None
        
        new_optim_vars = {}
        new_constant_vars = {}
        
        for key in all_optim_vars[0].keys():
            new_optim_vars[key] = torch.cat([run_vars[key] for run_vars in all_optim_vars], dim=0)
        
        for key in all_constant_vars[0].keys():
            new_constant_vars[key] = torch.cat([run_vars[key] for run_vars in all_constant_vars], dim=0)
        
        new_batch_size = len(runs_to_process) * n_samples
        
        if existing_data and 'merged_optim_vars' in existing_data and runs_to_process == new_runs:
            print("Merging new joint model samples with existing cached data")
            merged_optim_vars = {}
            merged_constant_vars = {}
            
            for key in existing_data['merged_optim_vars'].keys():
                merged_optim_vars[key] = torch.cat([
                    existing_data['merged_optim_vars'][key],
                    new_optim_vars[key]
                ], dim=0)
                
            for key in existing_data['merged_constant_vars'].keys():
                merged_constant_vars[key] = torch.cat([
                    existing_data['merged_constant_vars'][key], 
                    new_constant_vars[key]
                ], dim=0)
                
            total_batch_size = existing_data['batch_size'] + new_batch_size
            
            # Weight the BXI means by their respective batch sizes
            existing_bxi = existing_data.get('total_bxi')
            if existing_bxi is not None:
                old_weight = existing_data['batch_size']
                new_weight = new_batch_size
                total_weight = old_weight + new_weight
                self.total_bxi = (existing_bxi * old_weight + new_total_bxi * new_weight) / total_weight
            else:
                warnings.warn("'total_bxi' not found in cache. Using BXI values from new runs only.")
                self.total_bxi = new_total_bxi
        else:
            print("Using joint model data as base (no existing cache or processing all runs)")
            merged_optim_vars = new_optim_vars
            merged_constant_vars = new_constant_vars
            total_batch_size = new_batch_size
            self.total_bxi = new_total_bxi
        
        self.merged_optim_vars = merged_optim_vars
        self.merged_constant_vars = merged_constant_vars
        self.batch_size = total_batch_size
        
        os.makedirs(cache_dir, exist_ok=True)
        if self.refresh:
            all_run_ids = [run.id for run in finished_runs]
        else:
            all_run_ids = [run.id for run in runs_to_process]
        data_to_cache = {
            'merged_optim_vars': self.merged_optim_vars,
            'merged_constant_vars': self.merged_constant_vars,
            'batch_size': self.batch_size,
            'run_ids': all_run_ids,
            'epochs': self.epochs,
            'avg_total_gflops': self.avg_total_gflops,
            'total_bxi': self.total_bxi,
            'zj_dim': self.zj_dim,
            'case_name': case_name,
        }
        torch.save(data_to_cache, cache_file)
        print(f"Updated joint model cache with {self.batch_size} total samples from {len(all_run_ids)} runs")
        
        return True


    def sampleSotaModel(self, n_samples=1000):
            
        assert self.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]

        case_name = self.checkCase()
        if case_name is None:
            raise ValueError(
                "Case consistency check failed - no runs found. "
                "See the printed diagnostic information above for details."
            )

        cache_dir = os.path.join(script_dir, "./wandb_cache", self.type, self.group_name)
        cache_file = os.path.join(cache_dir, "cached_vars.pt")

        if not self.refresh:
            print("Skipping new run check - using existing cache or processing all runs")
            if os.path.exists(cache_file):
                try:
                    existing_data = torch.load(cache_file, weights_only=False)
                    self.merged_optim_vars = existing_data['merged_optim_vars']
                    self.merged_constant_vars = existing_data['merged_constant_vars']
                    self.batch_size = self.merged_optim_vars[next(iter(self.merged_optim_vars))].shape[0]
                    self.avg_total_gflops = existing_data.get('avg_total_gflops')
                    self.total_bxi = existing_data.get('total_bxi')
                    self.epochs = existing_data.get('epochs', getattr(self, 'epochs', None))
                    print(f"Loaded {self.batch_size} samples from existing cache")
                    return True
                except Exception as e:
                    print(f"Could not load existing cache: {e}")
            raise FileNotFoundError(
                f"Cache file not found at {cache_file}. "
                f"When refresh=False, cached variables must exist. "
                f"Set refresh=True to download from wandb, or ensure the cache exists."
            )
        else:
            existing_run_ids = set()
            existing_data = None
            if os.path.exists(cache_file):
                try:
                    existing_data = torch.load(cache_file, weights_only=False)
                    if 'run_ids' in existing_data:
                        existing_run_ids = set(existing_data['run_ids'])
                    print(f"Found existing SOTA model cache with {len(existing_run_ids)} runs")
                except Exception as e:
                    print(f"Could not load existing SOTA model cache: {e}")
                    existing_data = None

            # Filter for finished runs with artifacts
            finished_runs = []
            new_runs = []
            for run in self.runs:
                if run.state != "finished":
                    print(f"Skipping SOTA model run {run.name} - state: {run.state}")
                    continue
                
                arts = {a.type for a in run.logged_artifacts()}
                if not {'model_config', 'norm_stats', 'model'}.issubset(arts):
                    print(f"Skipping SOTA model run {run.name} - missing one or more required artifacts")
                    continue
                
                finished_runs.append(run)
                if run.id not in existing_run_ids:
                    new_runs.append(run)
                    print(f"Found new SOTA model run: {run.name} (ID: {run.id})")

            if not new_runs:
                print("No new finished SOTA model runs with artifacts found")
                if existing_data:
                    self.merged_optim_vars = existing_data['merged_optim_vars']
                    self.merged_constant_vars = existing_data['merged_constant_vars']
                    self.batch_size = self.merged_optim_vars[next(iter(self.merged_optim_vars))].shape[0]
                    self.avg_total_gflops = existing_data.get('avg_total_gflops')
                    self.total_bxi = existing_data.get('total_bxi')
                    self.epochs = existing_data.get('epochs', getattr(self, 'epochs', None))
                    return True
                if not finished_runs:
                    raise ValueError("No finished SOTA model runs found")
                print("No existing cache, processing all finished runs")
                runs_to_process = finished_runs
            else:
                print(f"Found {len(new_runs)} new finished SOTA model runs to process")
                runs_to_process = new_runs
    
            (all_optim_vars, all_constant_vars, all_total_gflops, all_total_bxi) = self._processNewSotaRuns(runs_to_process, case_name, n_samples)
            
            if not all_optim_vars:
                raise ValueError("No optimization variables were successfully loaded from SOTA model runs")

            if all_total_gflops:
                self.avg_total_gflops = np.mean(all_total_gflops)
            else:
                self.avg_total_gflops = None
    
            new_total_bxi = torch.tensor([float(bxi) for bxi in all_total_bxi]).mean()
    
            new_optim_vars = {key: torch.cat([run_vars[key] for run_vars in all_optim_vars], dim=0) for key in all_optim_vars[0]}
            new_constant_vars = {key: torch.cat([run_vars[key] for run_vars in all_constant_vars], dim=0) for key in all_constant_vars[0]}
            new_batch_size = new_optim_vars[next(iter(new_optim_vars))].shape[0]
    
            if existing_data and 'merged_optim_vars' in existing_data and runs_to_process == new_runs:
                print("Merging new SOTA model samples with existing cached data")
                merged_optim_vars = {key: torch.cat([existing_data['merged_optim_vars'][key], new_optim_vars[key]], dim=0) for key in new_optim_vars}
                merged_constant_vars = {key: torch.cat([existing_data['merged_constant_vars'][key], new_constant_vars[key]], dim=0) for key in new_constant_vars}
                total_batch_size = existing_data['batch_size'] + new_batch_size
    
                # Weight the BXI means by their respective batch sizes
                existing_bxi = existing_data.get('total_bxi')
                if existing_bxi is not None:
                    old_weight = existing_data['batch_size']
                    new_weight = new_batch_size
                    total_weight = old_weight + new_weight
                    self.total_bxi = (existing_bxi * old_weight + new_total_bxi * new_weight) / total_weight
                else:
                    warnings.warn("'total_bxi' not found in cache. Using BXI values from new runs only.")
                    self.total_bxi = new_total_bxi
            else:
                print("Using SOTA model data as base (no existing cache or processing all runs)")
                merged_optim_vars = new_optim_vars
                merged_constant_vars = new_constant_vars
                total_batch_size = new_batch_size
                self.total_bxi = new_total_bxi
    
            self.merged_optim_vars = merged_optim_vars
            self.merged_constant_vars = merged_constant_vars
            self.batch_size = total_batch_size
    
            os.makedirs(cache_dir, exist_ok=True)
            all_run_ids = [run.id for run in (finished_runs if self.refresh else runs_to_process)]
            data_to_cache = {
                'merged_optim_vars': self.merged_optim_vars,
                'merged_constant_vars': self.merged_constant_vars,
                'batch_size': self.batch_size,
                'run_ids': all_run_ids,
                'avg_total_gflops': self.avg_total_gflops if hasattr(self, 'avg_total_gflops') else None,
                'total_bxi': self.get_scalar_bxi(),
                'case_name': case_name,
            }
            torch.save(data_to_cache, cache_file)
            print(f"Updated SOTA model cache with {self.batch_size} total samples from {len(all_run_ids)} runs")
    
            return True

    def _processNewSotaRuns(self, runs_to_process, case_name, n_samples):
        all_optim_vars = []
        all_constant_vars = []
        all_total_gflops = []
        all_total_bxi = []

        (   _, _, cargo_mass_const, 
            volume_requirements_const, V_const, 
            alt_const, _
        ) = get_opti_case(case_name)
        
        print(f"\n[{self.type.upper()}] Sampling with case: {case_name}")

        for i, run in enumerate(runs_to_process):
            print(f"Processing run {i+1}/{len(runs_to_process)}: {run.name}")
            
            try:
                if not self.skip_bxi_flops:
                    # For SOTA models: total gflops = data_gflops + train_gflops
                    data_gflops = run.summary.get("data_gflops")
                    train_gflops = run.summary.get("train_gflops")

                    if data_gflops is None and train_gflops is not None:
                        raise ValueError(f"No data_gflops found for run {run.name}")
                    if train_gflops is None and data_gflops is not None:
                        raise ValueError(f"No train_gflops found for run {run.name}")
                    
                    # Handle backwards compatibility: try legacy "gflops" field if new fields don't exist
                    if data_gflops is None and train_gflops is None:
                        warnings.warn(f"GFLOP: Falling back to legacy total_gflops instead of data_gflops + train_gflops for run {run.name}.")
                        total_gflops = run.summary.get("gflops")
                        if total_gflops is None:
                            raise ValueError(f"No gflops data found for run {run.name}. Will be ignored in compute plots.")
                    else:
                        # Sum available gflops (treat None as 0)
                        total_gflops = data_gflops + train_gflops
                        if total_gflops == 0:
                            warnings.warn(f"Both data_gflops and train_gflops are 0 or missing for run {run.name}. Will be ignored in compute plots.")
                            total_gflops = None

                    total_bxi = run.summary.get("bxi")
                    if total_bxi is None:
                        raise ValueError(f"No bxi found for run {run.name}")
                else:
                    total_gflops = None
                    total_bxi = None

                run_path = "/".join(run.path)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                
                z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_w1, pl_w2, pl_I = load_and_generate_samples(run_path, n_samples, device)
                
                optim_vars_dict = {
                    'z_w1': z_w1.cpu(), 'z_w2': z_w2.cpu(), 'z_F': z_F.cpu(), 'z_I': z_I.cpu(),
                    'l1_req': l1_req.cpu(), 'l2_req': l2_req.cpu(), 'pl_w1': pl_w1.cpu(),
                    'pl_w2': pl_w2.cpu(), 'pl_I': pl_I.cpu()
                }

                alt = alt_const * torch.ones(n_samples, device=device)
                V = V_const * torch.ones(n_samples, device=device)
                cargo_mass = cargo_mass_const * torch.ones(n_samples, device=device)
                internals_vol_req = volume_requirements_const.unsqueeze(0).expand(n_samples, -1).to(device)

                constant_vars_dict = {
                    'cargo_mass_samples': cargo_mass.cpu(),
                    'V_samples': V.cpu(),
                    'alt_samples': alt.cpu(),
                    'cargo_vols_samples': internals_vol_req.cpu()
                }

                all_optim_vars.append(optim_vars_dict)
                all_constant_vars.append(constant_vars_dict)
                if total_gflops is not None:
                    all_total_gflops.append(total_gflops)
                if total_bxi is not None:
                    all_total_bxi.append(total_bxi)

            except Exception as e:
                print(f"Error processing run {run.name}: {e}")
        
        return all_optim_vars, all_constant_vars, all_total_gflops, all_total_bxi

    # ------------------------------------------------------------
    #       Load Optimized Designs (Only for ALM-GD and BayesOpt)
    # ------------------------------------------------------------

    def checkForNewRuns(self):
        """Check if there are new finished runs with artifacts and update cache accordingly"""
        cache_dir = os.path.join(script_dir, "./wandb_cache", self.type, self.group_name)
        cache_file = os.path.join(cache_dir, "cached_vars.pt")
        
        existing_run_ids = set()
        existing_data = None
        if os.path.exists(cache_file):
            try:
                existing_data = torch.load(cache_file, weights_only=False)
                # older caches have no run_ids
                if 'run_ids' in existing_data:
                    existing_run_ids = set(existing_data['run_ids'])
                print(f"Found existing cache with {len(existing_run_ids)} runs")
            except Exception as e:
                print(f"Could not load existing cache: {e}")
                existing_data = None
        
        current_runs = []
        new_runs = []
        
        for run in self.runs:
            if run.state != "finished":
                print(f"Skipping run {run.name} - state: {run.state}")
                continue
                
            has_artifact = False
            if self.type == "alm_gd":
                for art in run.logged_artifacts():
                    if art.type == 'optimizer_output' and 'optimization_results' in art.name:
                        has_artifact = True
                        break
            elif self.type == "bayesopt":
                for art in run.logged_artifacts():
                    if art.type == 'results':
                        has_artifact = True
                        break
            elif self.type == "joint_model":
                for art in run.logged_artifacts():
                    if art.type == 'model' and ('joint_model' in art.name or 'coordination_model' in art.name):
                        has_artifact = True
                        break
                        
            if not has_artifact:
                print(f"Skipping run {run.name} - no required artifact found")
                continue
                
            current_runs.append(run)
            
            if run.id not in existing_run_ids:
                new_runs.append(run)
                print(f"Found new run: {run.name} (ID: {run.id})")
        
        if not new_runs:
            print("No new finished runs with artifacts found")
            if existing_data:
                self.merged_optim_vars = existing_data['merged_optim_vars']
                self.merged_constant_vars = existing_data['merged_constant_vars'] 
                self.batch_size = existing_data['batch_size']
                self.epochs = existing_data.get('epochs', getattr(self, 'epochs', None))
                self.avg_total_gflops = existing_data.get('avg_total_gflops')
                self.total_bxi = existing_data.get('total_bxi')
                return True
            return False
            
        print(f"Found {len(new_runs)} new finished runs to process")
        
        if self.type in ("alm_gd", "bayesopt"):
            new_optim_vars, new_constant_vars, new_batch_size = self._load_runs_samples(new_runs)
            # For ALM-GD, we need to calculate BXI from the runs
            if self.type == "alm_gd":
                new_total_bxi = []
                for run in new_runs:
                    config = run.config[0] if isinstance(run.config, list) else run.config
                    batch_size = config.get("batch_size")
                    actual_iterations = run.summary.get("actual_iterations")
                    if batch_size is not None and actual_iterations is not None:
                        bxi_per_sample = torch.full((batch_size,), float(actual_iterations))
                        new_total_bxi.append(bxi_per_sample)
                    else:
                        warnings.warn(f"Could not calculate compute_bxi for run {run.name}")
                        new_total_bxi.append(torch.tensor([float('nan')]))
                new_total_bxi = torch.cat(new_total_bxi, dim=0)
            else:
                new_total_bxi = None
        elif self.type == "joint_model":
            # Joint model sampling should be handled separately
            return False
            
        if existing_data and 'merged_optim_vars' in existing_data:
            print("Merging with existing cached data")
            merged_optim_vars = {}
            merged_constant_vars = {}
            
            for key in existing_data['merged_optim_vars'].keys():
                merged_optim_vars[key] = torch.cat([
                    existing_data['merged_optim_vars'][key],
                    new_optim_vars[key]
                ], dim=0)
                
            for key in existing_data['merged_constant_vars'].keys():
                merged_constant_vars[key] = torch.cat([
                    existing_data['merged_constant_vars'][key], 
                    new_constant_vars[key]
                ], dim=0)
                
            total_batch_size = existing_data['batch_size'] + new_batch_size
            
            # Weight the BXI means by their respective batch sizes
            existing_bxi = existing_data.get('total_bxi')
            if existing_bxi is not None:
                old_weight = existing_data['batch_size']
                new_weight = new_batch_size
                total_weight = old_weight + new_weight
                self.total_bxi = (existing_bxi * old_weight + new_total_bxi * new_weight) / total_weight
            else:
                warnings.warn("'total_bxi' not found in cache. Using BXI values from new runs only.")
                self.total_bxi = new_total_bxi
        else:
            print("No existing data, using new data as base")
            merged_optim_vars = new_optim_vars
            merged_constant_vars = new_constant_vars
            total_batch_size = new_batch_size
            self.total_bxi = new_total_bxi
        
        self.merged_optim_vars = merged_optim_vars
        self.merged_constant_vars = merged_constant_vars
        self.batch_size = total_batch_size
        
        os.makedirs(cache_dir, exist_ok=True)
        all_run_ids = [run.id for run in current_runs]
        data_to_cache = {
            'merged_optim_vars': self.merged_optim_vars,
            'merged_constant_vars': self.merged_constant_vars,
            'batch_size': self.batch_size,
            'run_ids': all_run_ids,
            'total_compute_bxi': getattr(self, 'total_compute_bxi', None),
            'total_bxi': self.total_bxi,
            'case_name': case_name,
        }
        torch.save(data_to_cache, cache_file)
        print(f"Updated cache with {self.batch_size} total samples from {len(all_run_ids)} runs")
        
        # Apply subsampling if specified (only for ALM-GD and BayesOpt)
        if self.type in ("alm_gd", "bayesopt"):
            self._maybe_apply_subsampling()
        
        return True
    

    def getOptimVars(self):
        cache_dir = os.path.join(script_dir, "./wandb_cache", self.type, self.group_name)
        cache_file = os.path.join(cache_dir, "cached_vars.pt")

        runs_cache_file = os.path.join(cache_dir, "runs_cache.json")
        if not self.refresh and not os.path.exists(cache_file) and not os.path.exists(runs_cache_file):
            raise FileNotFoundError(
                f"Neither cache file nor runs cache found. "
                f"cache_file: {cache_file}, runs_cache: {runs_cache_file}. "
                f"When refresh=False, at least runs cache must exist. "
                f"Either set refresh=True to download from wandb, or ensure the cache exists."
            )

        # Try to load from cache if it exists and we're not forcing a refresh
        if os.path.exists(cache_file) and not self.refresh:
            try:
                cached_data = torch.load(cache_file, weights_only=False)
                self.merged_optim_vars = cached_data['merged_optim_vars']
                self.merged_constant_vars = cached_data['merged_constant_vars']
                self.batch_size = self.merged_optim_vars[next(iter(self.merged_optim_vars))].shape[0]
                self.avg_total_gflops = cached_data.get('avg_total_gflops') if not self.skip_bxi_flops else None
                self.total_bxi = cached_data.get('total_bxi') if not self.skip_bxi_flops else None
                self.case_name = cached_data.get('case_name')
                # Expose per-sample BXI for downstream consumers (e.g., dataset)
                if self.total_bxi is not None:
                    self.bxi_per_sample = self.total_bxi
                self.epochs = cached_data.get('epochs', getattr(self, 'epochs', None))
                
                # Check if gflops data is missing or zero for ALM-GD - if so, force refresh
                if self.type == "alm_gd" and (self.avg_total_gflops is None or self.avg_total_gflops == 0) and not self.skip_bxi_flops:
                    print(f"\n[{self.type}] ---> Cache missing gflops data. Forcing refresh from wandb.")
                    # Fall through to refresh logic below
                else:
                    print(f"\n[{self.type}] ---> Loaded {self.batch_size} samples from cache.")
                    
                    if self.type in ("alm_gd", "bayesopt"):
                        self._maybe_apply_subsampling()
                    
                    return True
            except Exception as e:
                print(f"\nCould not load cache file {cache_file}, redownloading. Error: {e}")
        
        if not os.path.exists(cache_file):
            print(f"\n[{self.type}] ---> Cache not found. Downloading artifacts and building cache...")
        else:
            print(f"\n[{self.type}] ---> Refresh enabled. Processing runs from wandb.")

        if self.type in ("alm_gd", "bayesopt"):
            merged_optim_vars, merged_constant_vars, total_batch_size = self._load_runs_samples(self.runs)
            if total_batch_size == 0:
                raise ValueError(f"No valid artifacts/samples found for group '{self.group_name}' in project '{self.wandb_project or self.type}'.")
            
            if not self.skip_bxi_flops:
                # For ALM-GD, calculate BXI and GFLOPs
                if self.type == "alm_gd":
                    total_gflops_list = []
                    total_bxi_list = []
                    cumulative_batch_size = 0
                    
                    for run in self.runs:
                        config = run.config[0] if isinstance(run.config, list) else run.config
                        
                        cumulative_batch_size += config.get("batch_size", 0)
                        gflops = run.summary.get("total_gflops")
                        if gflops is not None:
                            total_gflops_list.append(gflops)
                        
                        batch_size = config.get("batch_size")
                        actual_iterations = run.summary.get("actual_iterations")
                        
                        # If not in summary, try to get from history (last logged value)
                        if actual_iterations is None:
                            try:
                                history = run.scan_history(keys=["actual_iterations"])
                                for row in history:
                                    if "actual_iterations" in row:
                                        actual_iterations = row["actual_iterations"]
                            except Exception:
                                pass
                        
                        if batch_size is not None and actual_iterations is not None:
                            bxi_per_sample = torch.full((batch_size,), float(actual_iterations))
                            total_bxi_list.append(bxi_per_sample)
                        else:
                            warnings.warn(f"Could not calculate compute_bxi for run {run.name}")
                            # Still need to append batch_size NaN values to match the merged_optim_vars size
                            run_batch_size = config.get("batch_size", 0)
                            if run_batch_size > 0:
                                total_bxi_list.append(torch.full((run_batch_size,), float('nan')))
                            else:
                                total_bxi_list.append(torch.tensor([float('nan')]))
                        
                        if total_gflops_list:
                            self.avg_total_gflops = sum(total_gflops_list)
                        self.total_bxi = torch.cat(total_bxi_list, dim=0)
                        self.bxi_per_sample = self.total_bxi
                        
                        print(f"[{self.type}] Merged batch size: {total_batch_size}, Cumulative from runs: {cumulative_batch_size}")
                        assert total_batch_size == cumulative_batch_size, "Batch size mismatch after merging!"
                else:
                    self.avg_total_gflops = None
                    self.total_bxi = None
                    self.bxi_per_sample = None
                
                self.batch_size = total_batch_size
                self.merged_optim_vars = merged_optim_vars
                self.merged_constant_vars = merged_constant_vars

        print(f"Saving data to cache at {cache_file}")
        os.makedirs(cache_dir, exist_ok=True)
        all_run_ids = [run.id for run in self.runs]
        case_name = self.checkCase()
        data_to_cache = {
            'merged_optim_vars': self.merged_optim_vars,
            'merged_constant_vars': self.merged_constant_vars,
            'batch_size': self.batch_size,
            'run_ids': all_run_ids,
            'avg_total_gflops': getattr(self, 'avg_total_gflops', None),
            'total_bxi': getattr(self, 'total_bxi', None),
            'bxi_per_sample': getattr(self, 'bxi_per_sample', None),
            'zj_dim': getattr(self, 'zj_dim', 2),
            'case_name': case_name,
        }
        torch.save(data_to_cache, cache_file)

        if self.type in ("alm_gd", "bayesopt"):
            self._maybe_apply_subsampling()

        return True

    def getOandC(self, get_diversity=False, dpp_sigma=1.0, dpp_on='x', chunk=512):

        # getOptimVars is expected to be called before this.
        if not hasattr(self, 'merged_optim_vars') or not hasattr(self, 'merged_constant_vars'):
            print("Optim vars not loaded, calling getOptimVars()")
            self.getOptimVars()

        o_and_c_cache_dir = os.path.join(script_dir, "wandb_cache", self.type, self.group_name)
        os.makedirs(o_and_c_cache_dir, exist_ok=True)
        diversity_suffix = "_div" if get_diversity else ""
        o_and_c_cache_file = os.path.join(o_and_c_cache_dir, f"o_and_c_cache{diversity_suffix}_sigma{dpp_sigma}_on_{dpp_on}.pt")

        if not self.refresh and os.path.exists(o_and_c_cache_file):
            try:
                cached_data = torch.load(o_and_c_cache_file)
                if 'batch_size' in cached_data and cached_data['batch_size'] == self.batch_size:
                    print(f"Loaded O and C from cache: {o_and_c_cache_file}")
                    if get_diversity:
                        # Return dpp_stats dictionary, with fallback for old cache format
                        dpp_stats = cached_data.get('dpp_stats', {'avg': cached_data.get('dpp_avg'), 'min': None, 'max': None, 'std': None})
                        # Ensure 'std' key exists for backward compatibility
                        if 'std' not in dpp_stats:
                            dpp_stats['std'] = None
                        return cached_data['objectives_and_constraints'], dpp_stats
                    else:
                        return cached_data['objectives_and_constraints']
                else:
                    print("Cache batch size mismatch, recomputing.")
            except Exception as e:
                print(f"Could not load O and C cache ({e}), recomputing.")

        if get_diversity:
            from UAV.experiments_postprocess.latex_params import dpp_batch, dpp_evals
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        (wing_generator, fuselage_VAE, internals_generator,
        norm_params_fuselage, airfoil_batch_generator,
        airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch) = load_models_and_data(device, legacy_fuselage_norm_params=self.legacy_fuselage_norm_params)

        optim_vars_on_device = {k: v.to(device) for k, v in self.merged_optim_vars.items()}
        constant_vars_on_device = {k: v.to(device) for k, v in self.merged_constant_vars.items()}

        batch_size = self.batch_size
        
        # from optim_vars
        z_w1 = optim_vars_on_device['z_w1']
        z_w2 = optim_vars_on_device['z_w2']
        z_F = optim_vars_on_device['z_F']
        z_I = optim_vars_on_device['z_I']
        l1_req = optim_vars_on_device['l1_req'].squeeze(-1)
        l2_req = optim_vars_on_device['l2_req'].squeeze(-1)
        pl_w1 = optim_vars_on_device['pl_w1']
        pl_w2 = optim_vars_on_device['pl_w2']
        pl_I = optim_vars_on_device['pl_I']

        # from constant_vars
        cargo_mass = constant_vars_on_device['cargo_mass_samples']
        V = constant_vars_on_device['V_samples']
        alt = constant_vars_on_device['alt_samples']
        cargo_vols = constant_vars_on_device['cargo_vols_samples']
        
        max_chunk_size = 512
        chunk = min(max_chunk_size, batch_size)

        O_mass_list, O_drag_list, C_lift_list, C_box_pl_list, C_bb_list, C_wx_list, C_di_list, C_lift_tol_list, C_wx_tol_list, C_di_tol_list = [], [], [], [], [], [], [], [], [], []
        if get_diversity:
            dpp_avg_list = []
            chunk_sizes = []

        for i in tqdm(range(0, batch_size, chunk), desc="Forward Pass (getOandC)", ncols=100):
            chunk_size = min(chunk, batch_size - i)
            
            # Sliced inputs
            z_w1_c, z_w2_c, z_F_c, z_I_c = z_w1[i:i+chunk_size], z_w2[i:i+chunk_size], z_F[i:i+chunk_size], z_I[i:i+chunk_size]
            l1_req_c, l2_req_c = l1_req[i:i+chunk_size], l2_req[i:i+chunk_size]
            pl_w1_c, pl_w2_c, pl_I_c = pl_w1[i:i+chunk_size], pl_w2[i:i+chunk_size], pl_I[i:i+chunk_size]
            cargo_mass_c, V_c, alt_c, cargo_vols_c = cargo_mass[i:i+chunk_size], V[i:i+chunk_size], alt[i:i+chunk_size], cargo_vols[i:i+chunk_size]

            with torch.no_grad():
                if get_diversity:
                    O_mass_c, O_drag_c, C_lift_c, C_box_pl_c, C_bb_c, C_wx_c, C_di_c, C_lift_tol_c, C_wx_tol_c, C_di_tol_c, dpp_avg_c = forward_pass(
                        chunk_size,
                        z_w1_c, z_w2_c, z_F_c, z_I_c,
                        cargo_mass_c, V_c, alt_c, cargo_vols_c,
                        l1_req_c, l2_req_c, pl_w1_c, pl_w2_c, pl_I_c,
                        wing_generator, fuselage_VAE, internals_generator,
                        norm_params_fuselage['std'], norm_params_fuselage['mean'],
                        airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                        mode='measure', dpp_on=dpp_on, dpp_batch=dpp_batch, dpp_evals=dpp_evals, dpp_sigma=dpp_sigma,
                        legacy_box_placement=self.legacy_box_placement
                    )
                    dpp_avg_list.append(dpp_avg_c.item())
                    chunk_sizes.append(chunk_size)
                else:
                    O_mass_c, O_drag_c, C_lift_c, C_box_pl_c, C_bb_c, C_wx_c, C_di_c, C_lift_tol_c, C_wx_tol_c, C_di_tol_c = forward_pass(
                        chunk_size,
                        z_w1_c, z_w2_c, z_F_c, z_I_c,
                        cargo_mass_c, V_c, alt_c, cargo_vols_c,
                        l1_req_c, l2_req_c, pl_w1_c, pl_w2_c, pl_I_c,
                        wing_generator, fuselage_VAE, internals_generator,
                        norm_params_fuselage['std'], norm_params_fuselage['mean'],
                        airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                        mode='measure',
                        legacy_box_placement=self.legacy_box_placement
                    )
            
            O_mass_list.append(O_mass_c); O_drag_list.append(O_drag_c); C_lift_list.append(C_lift_c)
            C_box_pl_list.append(C_box_pl_c); C_bb_list.append(C_bb_c); C_wx_list.append(C_wx_c)
            C_di_list.append(C_di_c); C_lift_tol_list.append(C_lift_tol_c); C_wx_tol_list.append(C_wx_tol_c)
            C_di_tol_list.append(C_di_tol_c)

        O_mass = torch.cat(O_mass_list, dim=0); O_drag = torch.cat(O_drag_list, dim=0)
        C_lift = torch.cat(C_lift_list, dim=0); C_box_pl = torch.cat(C_box_pl_list, dim=0)
        C_bb = torch.cat(C_bb_list, dim=0); C_wx = torch.cat(C_wx_list, dim=0)
        C_di = torch.cat(C_di_list, dim=0); C_lift_tol = torch.cat(C_lift_tol_list, dim=0)
        C_wx_tol = torch.cat(C_wx_tol_list, dim=0); C_di_tol = torch.cat(C_di_tol_list, dim=0)

        if get_diversity:
            if dpp_avg_list:
                dpp_avg = np.average(dpp_avg_list, weights=chunk_sizes)
                dpp_min = np.min(dpp_avg_list)
                dpp_max = np.max(dpp_avg_list)
                variance = np.average((np.array(dpp_avg_list) - dpp_avg)**2, weights=chunk_sizes)
                dpp_std = np.sqrt(variance)
                dpp_stats = {
                    'avg': torch.tensor(dpp_avg, device=device),
                    'min': torch.tensor(dpp_min, device=device),
                    'max': torch.tensor(dpp_max, device=device),
                    'std': torch.tensor(dpp_std, device=device)
                }
            else:
                dpp_stats = {
                    'avg': torch.tensor(float('nan'), device=device),
                    'min': torch.tensor(float('nan'), device=device),
                    'max': torch.tensor(float('nan'), device=device),
                    'std': torch.tensor(float('nan'), device=device)
                }

        objectives_and_constraints = {
            "O_mass": O_mass,
            "O_drag": O_drag,
            "C_lift": C_lift,
            "C_box_pl": C_box_pl,
            "C_bb": C_bb,
            "C_wx": C_wx,
            "C_di": C_di,
            "C_lift_tol": C_lift_tol,
            "C_wx_tol": C_wx_tol,
            "C_di_tol": C_di_tol
        }

        for name, tensor in objectives_and_constraints.items():
            assert tensor.shape == (batch_size,), f"{name} has shape {tensor.shape}, expected ({batch_size},)"

        if get_diversity:
            data_to_cache = {
                'objectives_and_constraints': objectives_and_constraints,
                'dpp_stats': dpp_stats,
                'batch_size': self.batch_size
            }
        else:
            data_to_cache = {
                'objectives_and_constraints': objectives_and_constraints,
                'batch_size': self.batch_size
            }
        torch.save(data_to_cache, o_and_c_cache_file)
        print(f"Saved O and C to cache: {o_and_c_cache_file}")

        if get_diversity:
            return objectives_and_constraints, dpp_stats
        else:
            return objectives_and_constraints

    def get_summary_stats(self, dpp_sigma=1.0, dpp_on='x', dpp_evals=20):
        """Summary stats for the experiment, incl. per-seed optimality and feasibility."""
        if not hasattr(self, 'merged_optim_vars'):
            if self.type == "joint_model":
                self.sampleCoordinationModel()
            elif self.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
                self.sampleSotaModel()
            else:
                self.getOptimVars()

        o_and_c, dpp_stats = self.getOandC(get_diversity=True, dpp_sigma=dpp_sigma, dpp_on=dpp_on)

        # --- Sample and Seed Counts ---
        n_samples = self.batch_size
        n_seeds = len(self.runs)
        n_samples_per_seed = n_samples // n_seeds if n_seeds > 0 else 0  # Integer for slicing
        n_samples_per_seed_display = n_samples / n_seeds if n_seeds > 0 else 0  # Float for display

        # --- Feasibility Calculation ---
        tol = 1e-3
        feas_mask = (
            (o_and_c['C_lift_tol'] <= tol) &
            (o_and_c['C_wx_tol']   <= tol) &
            (o_and_c['C_di_tol']   <= tol) &
            (o_and_c['C_box_pl']   <= tol) &
            (o_and_c['C_bb']       <= tol)
        )
        feasibility_perc = feas_mask.float().mean().item() * 100

        # --- Optimality Statistics Calculation ---
        case_name = self.checkCase()
        λ_mass, λ_drag, *_ = get_opti_case(case_name)
        
        final_obj = (λ_mass * o_and_c['O_mass'] + λ_drag * o_and_c['O_drag']).cpu()
        feasible_obj = final_obj[feas_mask.cpu()]

        if feasible_obj.numel() > 0:
            mean_optimality = feasible_obj.mean().item()
            q25_optimality, q75_optimality = torch.quantile(feasible_obj, torch.tensor([0.25, 0.75])).tolist()
            best_optimality = feasible_obj.min().item()
        else:
            mean_optimality = float('nan')
            q25_optimality = float('nan')
            q75_optimality = float('nan')
            best_optimality = float('nan')
        
        # --- Per-Seed Statistics ---
        per_seed_mean_optimality = []
        per_seed_best_optimality = []
        per_seed_feasibility = []
        
        if n_seeds > 0 and n_samples_per_seed > 0:
            for seed_idx in range(n_seeds):
                start_idx = seed_idx * n_samples_per_seed
                end_idx = start_idx + n_samples_per_seed
                
                seed_feas_mask = feas_mask[start_idx:end_idx]
                seed_final_obj = final_obj[start_idx:end_idx]
                seed_feasible_obj = seed_final_obj[seed_feas_mask.cpu()]
                
                # Feasibility for this seed
                seed_feasibility = seed_feas_mask.float().mean().item() * 100
                per_seed_feasibility.append(seed_feasibility)
                
                # Optimality for this seed
                if seed_feasible_obj.numel() > 0:
                    per_seed_mean_optimality.append(seed_feasible_obj.mean().item())
                    per_seed_best_optimality.append(seed_feasible_obj.min().item())
                else:
                    per_seed_mean_optimality.append(float('nan'))
                    per_seed_best_optimality.append(float('nan'))
        
        # Compute percentiles and best/worst from per-seed stats
        if per_seed_mean_optimality:
            valid_mean_opt = [x for x in per_seed_mean_optimality if not math.isnan(x)]
            if valid_mean_opt:
                mean_opt_p5 = np.percentile(valid_mean_opt, 5)
                mean_opt_p95 = np.percentile(valid_mean_opt, 95)
            else:
                mean_opt_p5 = float('nan')
                mean_opt_p95 = float('nan')
        else:
            mean_opt_p5 = float('nan')
            mean_opt_p95 = float('nan')
        
        if per_seed_best_optimality:
            valid_best_opt = [x for x in per_seed_best_optimality if not math.isnan(x)]
            if valid_best_opt:
                best_opt_best = np.min(valid_best_opt)
                best_opt_worst = np.max(valid_best_opt)
            else:
                best_opt_best = float('nan')
                best_opt_worst = float('nan')
        else:
            best_opt_best = float('nan')
            best_opt_worst = float('nan')
        
        if per_seed_feasibility:
            feas_best_seed = np.max(per_seed_feasibility)
            feas_worst_seed = np.min(per_seed_feasibility)
        else:
            feas_best_seed = float('nan')
            feas_worst_seed = float('nan')
            
        # --- DPP Statistics with Std ---
        dpp_avg = dpp_stats['avg'].item() if dpp_stats['avg'] is not None else float('nan')
        dpp_min = dpp_stats['min'].item() if dpp_stats['min'] is not None else float('nan')
        dpp_max = dpp_stats['max'].item() if dpp_stats['max'] is not None else float('nan')
        
        # Get DPP std if available (computed from chunk-level DPP evaluations)
        if 'std' in dpp_stats and dpp_stats['std'] is not None:
            dpp_std = dpp_stats['std'].item()
        else:
            # Fallback: estimate from min/max if std not available
            if not math.isnan(dpp_min) and not math.isnan(dpp_max):
                dpp_std = (dpp_max - dpp_min) / (2 * 1.96)  # Approximate std from range
            else:
                dpp_std = float('nan')

        # --- Assemble Final Dictionary ---
        results = {
            "dpp_avg": dpp_avg,
            "dpp_min": dpp_min,
            "dpp_max": dpp_max,
            "dpp_std": dpp_std,
            "mean_optimality": mean_optimality,
            "mean_optimality_p5": mean_opt_p5,
            "mean_optimality_p95": mean_opt_p95,
            "q25_optimality": q25_optimality,
            "q75_optimality": q75_optimality,
            "best_optimality": best_optimality,
            "best_optimality_best": best_opt_best,
            "best_optimality_worst": best_opt_worst,
            "feasibility_perc": feasibility_perc,
            "feasibility_best_seed": feas_best_seed,
            "feasibility_worst_seed": feas_worst_seed,
            "n_samples": n_samples,
            "n_seeds": n_seeds,
            "n_samples_per_seed": n_samples_per_seed_display,
            "per_seed_mean_optimality": per_seed_mean_optimality,
            "per_seed_best_optimality": per_seed_best_optimality,
            "per_seed_feasibility": per_seed_feasibility,
        }
        
        return results

    def get_design_vectors(self):
        """Instantiate geometry for the samples and return the stacked design vectors (x_stacked)."""
        if not hasattr(self, 'merged_optim_vars') or not hasattr(self, 'merged_constant_vars'):
            print("Optim vars not loaded, calling getOptimVars() or sampleCoordinationModel()/sampleSotaModel()")
            if self.type == "joint_model":
                self.sampleCoordinationModel()
            elif self.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
                self.sampleSotaModel()
            else:
                self.getOptimVars()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        (wing_generator, fuselage_VAE, internals_generator,
        norm_params_fuselage, airfoil_batch_generator,
        airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch) = load_models_and_data(device, legacy_fuselage_norm_params=self.legacy_fuselage_norm_params)

        optim_vars_on_device = {k: v.to(device) for k, v in self.merged_optim_vars.items()}
        constant_vars_on_device = {k: v.to(device) for k, v in self.merged_constant_vars.items()}

        batch_size = self.batch_size
        
        # from optim_vars
        z_w1 = optim_vars_on_device['z_w1']
        z_w2 = optim_vars_on_device['z_w2']
        z_F = optim_vars_on_device['z_F']
        z_I = optim_vars_on_device['z_I']
        l1_req = optim_vars_on_device['l1_req'].squeeze(-1)
        l2_req = optim_vars_on_device['l2_req'].squeeze(-1)
        pl_w1 = optim_vars_on_device['pl_w1']
        pl_w2 = optim_vars_on_device['pl_w2']
        pl_I = optim_vars_on_device['pl_I']

        # from constant_vars
        cargo_mass = constant_vars_on_device['cargo_mass_samples']
        V = constant_vars_on_device['V_samples']
        alt = constant_vars_on_device['alt_samples']
        cargo_vols = constant_vars_on_device['cargo_vols_samples']

        with torch.no_grad():
            _, _, x_stacked = instantiate_geometry(
                batch_size,
                z_w1, z_w2, z_F, z_I,
                cargo_mass, V, alt, cargo_vols,
                l1_req, l2_req, pl_w1, pl_w2, pl_I,
                wing_generator, fuselage_VAE, internals_generator,
                norm_params_fuselage['std'], norm_params_fuselage['mean'],
                airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                get_x=True
            )
        
        return x_stacked.cpu()

    def _maybe_apply_subsampling(self):
        """Apply subsampling if data_perc is specified and less than 100%"""
        if self.data_perc is None or float(self.data_perc) >= 100:
            return
        # must have full dataset already loaded
        assert hasattr(self, 'merged_optim_vars') and hasattr(self, 'merged_constant_vars')
        self._subsample_data()  # modifies in-memory tensors only; cache stays full

    def _subsample_data(self):
        """Subsample the loaded data using the specified method"""
        full_batch_size = int(self.batch_size)
        k = max(1, int(round(full_batch_size * float(self.data_perc) / 100.0)))
        if k >= full_batch_size:
            return

        if self.subsample_method == 'random':
            rng = np.random.default_rng(self.seed)
            indices = torch.from_numpy(rng.choice(full_batch_size, k, replace=False))

        elif self.subsample_method == 'best':
            # Use weighted objective on the FULL set; then pick feasible top-k
            case_name = self.checkCase()
            λ_mass, λ_drag, *_ = get_opti_case(case_name)

            # Compute once on full set; uses current (full) merged_* tensors
            o_and_c, _ = self.getOandC(get_diversity=True)
            final_obj = (λ_mass * o_and_c['O_mass'] + λ_drag * o_and_c['O_drag']).cpu()

            tol = 1e-4
            feas = ((o_and_c['C_lift_tol'] <= tol) &
                    (o_and_c['C_wx_tol']   <= tol) &
                    (o_and_c['C_di_tol']   <= tol) &
                    (o_and_c['C_box_pl']   <= tol) &
                    (o_and_c['C_bb']       <= tol)).cpu()

            feas_idx = torch.nonzero(feas, as_tuple=False).squeeze(1)

            print(f"Subsampling check: {len(feas_idx)} feasible samples out of {len(feas)} total.")

            if len(feas_idx) == 0:
                raise ValueError("No feasible samples for 'best' subsampling.")
            if len(feas_idx) < k:
                print(f"Warning: only {len(feas_idx)} feasible; using all of them.")
                k = len(feas_idx)
            # smallest = best
            _, top_in_feas = torch.topk(final_obj[feas_idx], k, largest=False)
            indices = feas_idx[top_in_feas]

        elif self.subsample_method == 'diversity':
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            (wing_generator, fuselage_VAE, internals_generator,
             norm_params_fuselage, airfoil_batch_generator,
             airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch) = load_models_and_data(device, legacy_fuselage_norm_params=self.legacy_fuselage_norm_params)

            opt = {k: v.to(device) for k, v in self.merged_optim_vars.items()}
            z_stacked = torch.cat([opt['z_F'], opt['z_I'], opt['z_w1'], opt['z_w2']], dim=1)

            n = z_stacked.shape[0]
            restarts = 20
            rng = np.random.default_rng(self.seed)
            best_indices, best_score = None, float('inf')

            for _ in tqdm(range(restarts), ncols=100, desc="FPS Restarts"):
                first = int(rng.integers(n))
                sel = [first]
                picked = torch.zeros(n, dtype=torch.bool, device=device)
                picked[first] = True
                min_d2 = torch.full((n,), float('inf'), device=device)

                for _ in range(k - 1):
                    last = sel[-1]
                    d2_last = torch.cdist(z_stacked[last:last+1], z_stacked).pow(2).squeeze(0)
                    min_d2 = torch.minimum(min_d2, d2_last)
                    tmp = min_d2.clone(); tmp[picked] = -1.0
                    nxt = int(torch.argmax(tmp).item())
                    sel.append(nxt); picked[nxt] = True

                idx = torch.tensor(sel, device='cpu')
                # Evaluate DPP proxy on the candidate subset
                sub_opt  = {k: v[idx].to(device) for k, v in self.merged_optim_vars.items()}
                sub_cons = {k: v[idx].to(device) for k, v in self.merged_constant_vars.items()}
                l1 = sub_opt['l1_req'].squeeze(-1); l2 = sub_opt['l2_req'].squeeze(-1)

                with torch.no_grad():
                    *_, dpp_avg = forward_pass(
                        k,
                        sub_opt['z_w1'], sub_opt['z_w2'], sub_opt['z_F'], sub_opt['z_I'],
                        sub_cons['cargo_mass_samples'], sub_cons['V_samples'], sub_cons['alt_samples'], sub_cons['cargo_vols_samples'],
                        l1, l2, sub_opt['pl_w1'], sub_opt['pl_w2'], sub_opt['pl_I'],
                        wing_generator, fuselage_VAE, internals_generator,
                        norm_params_fuselage['std'], norm_params_fuselage['mean'],
                        airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
                        mode='measure', dpp_on='z', dpp_batch=k, dpp_evals=1, dpp_sigma=0.5,
                        legacy_box_placement=self.legacy_box_placement
                    )
                score = float(dpp_avg)
                if score < best_score:
                    best_score, best_indices = score, idx

            indices = best_indices

        else:
            raise ValueError(f"Unknown subsampling mode: {self.subsample_method}")

        # Apply slice (don't touch the saved cache)
        self.merged_optim_vars   = {k: v[indices] for k, v in self.merged_optim_vars.items()}
        self.merged_constant_vars= {k: v[indices] for k, v in self.merged_constant_vars.items()}
        if hasattr(self, 'bxi_per_sample') and self.bxi_per_sample is not None:
            self.bxi_per_sample = self.bxi_per_sample[indices]

        # batch size becomes subset size
        self._subset_fraction = k / float(full_batch_size)
        self.batch_size = k

    def get_scalar_bxi(self):
        """Returns a scalar value for BXI.
        For ALM-GD/BayesOpt: returns SUM (total geometry evaluations across all runs)
        For Joint Model/SOTA: returns mean (average compute per run)
        """
        bxi = getattr(self, 'total_bxi', None)
        if bxi is None:
            return None
        if torch.is_tensor(bxi) and bxi.numel() > 1:
            # For ALM-GD/BayesOpt: need total evaluations (SUM)
            # For others: already averaged in getOptimVars (MEAN)
            if self.type in ['alm_gd', 'bayesopt']:
                return bxi.float().sum().item()
            else:
                return bxi.float().mean().item()
        if torch.is_tensor(bxi):
            return bxi.item()
        return float(bxi)

    def getPlot(self, n_rows=1, n_cols=5, selection='top', seed=None, 
                plot_limit=1.5, resolution=None, linewidth=None, 
                output_file=None, dpi=400, format='png', show=True, print_objective=False, print_constraints=False):
        """Grid plot of designs from the cached vars. selection is 'top' or 'random'. Returns the saved file path."""
        if not hasattr(self, 'merged_optim_vars') or not hasattr(self, 'merged_constant_vars'):
            if self.type == "joint_model":
                self.sampleCoordinationModel()
            elif self.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
                self.sampleSotaModel()
            else:
                self.getOptimVars()
        
        plt.rcParams.update(rc_params)
        
        n_samples = n_rows * n_cols
        
        # Select which samples to plot
        if selection == 'top':

            print("Selection: top. Calculating objectives and constraints...")

            o_and_c = self.getOandC()
            case_name = self.checkCase()
            λ_mass, λ_drag, *_ = get_opti_case(case_name)
            final_obj = (λ_mass * o_and_c['O_mass'] + λ_drag * o_and_c['O_drag']).cpu()
            
            # Get feasible samples - check ALL constraints
            tol = 1e-4
            feas_mask = (
                (o_and_c['C_lift_tol'] <= tol) &
                (o_and_c['C_wx_tol']   <= tol) &
                (o_and_c['C_di_tol']   <= tol) &
                (o_and_c['C_box_pl'] <= tol) &
                (o_and_c['C_bb']     <= tol)
            ).cpu()
            
            feas_idx = torch.nonzero(feas_mask, as_tuple=False).squeeze(1)
            
            if len(feas_idx) == 0:
                raise ValueError("No feasible samples found for plotting.")
            if len(feas_idx) < n_samples:
                print(f"Warning: only {len(feas_idx)} feasible samples available, using all of them.")
                n_samples = len(feas_idx)
                n_cols = n_samples
                n_rows = 1
            
            # Get top n_samples (smallest objective = best)
            _, top_in_feas = torch.topk(final_obj[feas_idx], n_samples, largest=False)
            indices = feas_idx[top_in_feas]
            
            selected_objectives = final_obj[indices].numpy()
            selected_constraints = {
                'C_lift_tol': o_and_c['C_lift_tol'][indices].cpu().numpy(),
                'C_wx_tol': o_and_c['C_wx_tol'][indices].cpu().numpy(),
                'C_di_tol': o_and_c['C_di_tol'][indices].cpu().numpy(),
                'C_box_pl': o_and_c['C_box_pl'][indices].cpu().numpy(),
                'C_bb': o_and_c['C_bb'][indices].cpu().numpy()
            }
            
        elif selection == 'random':
            print("Selection: random. Sampling random indices...")

            if seed is not None:
                rng = np.random.default_rng(seed)
            else:
                raise ValueError("Seed must be provided for random selection.")
            
            indices = rng.choice(self.batch_size, n_samples, replace=False)
            indices = torch.from_numpy(indices)
            selected_objectives = None
            selected_constraints = None
            
            # Get constraints/objectives for display if requested
            if print_objective or print_constraints:
                o_and_c = self.getOandC()
                
                if print_constraints:
                    selected_constraints = {
                        'C_lift_tol': o_and_c['C_lift_tol'][indices].cpu().numpy(),
                        'C_wx_tol': o_and_c['C_wx_tol'][indices].cpu().numpy(),
                        'C_di_tol': o_and_c['C_di_tol'][indices].cpu().numpy(),
                        'C_box_pl': o_and_c['C_box_pl'][indices].cpu().numpy(),
                        'C_bb': o_and_c['C_bb'][indices].cpu().numpy()
                    }

        else:
            raise ValueError(f"selection must be 'top' or 'random', got {selection}")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # UAV directory
        subsystem_models = load_subsystem_models(device, parent_dir)
        
        z_w1 = self.merged_optim_vars['z_w1'][indices].to(device)
        z_w2 = self.merged_optim_vars['z_w2'][indices].to(device)
        z_F = self.merged_optim_vars['z_F'][indices].to(device)
        z_I = self.merged_optim_vars['z_I'][indices].to(device)
        l1_req = self.merged_optim_vars['l1_req'][indices].squeeze(-1).to(device)
        l2_req = self.merged_optim_vars['l2_req'][indices].squeeze(-1).to(device)
        pl_w1 = self.merged_optim_vars['pl_w1'][indices].to(device)
        pl_w2 = self.merged_optim_vars['pl_w2'][indices].to(device)
        pl_I = self.merged_optim_vars['pl_I'][indices].to(device)
        
        V = self.merged_constant_vars['V_samples'][indices].to(device)
        alt = self.merged_constant_vars['alt_samples'][indices].to(device)
        cargo_vols = self.merged_constant_vars['cargo_vols_samples'][indices].to(device)
        
        fig_width_cm = text_width
        fig_height_cm = fig_width_cm * (n_rows / n_cols)  # Perfect squares
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width_cm/2.54, fig_height_cm/2.54), 
                                subplot_kw={'projection': '3d'})
        fig.patch.set_facecolor('none')
        fig.patch.set_alpha(0.0)
        
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        
        fuselage_param_idx_map = {name: i for i, name in enumerate(train_columns)}
        
        surf_res = resolution if resolution is not None else 30
        wing_res = resolution if resolution is not None else 30
        
        def safe_convert_to_float(tensor_value):
            """tensor / array / number -> float"""
            if isinstance(tensor_value, torch.Tensor):
                return tensor_value.detach().cpu().item()
            elif isinstance(tensor_value, np.ndarray):
                return tensor_value.item()
            else:
                return float(tensor_value)
        
        idx = 0
        for r in range(n_rows):
            for c in range(n_cols):
                if idx >= len(indices):
                    break
                    
                ax = axes[r, c]
                
                try:
                    # Inference
                    with torch.no_grad():
                        xyz_I_tensor, lwh_I_tensor = internals_inference_batched(
                            subsystem_models['internals_generator'], 
                            z_I[idx:idx+1], 
                            cargo_vols[idx:idx+1]
                        )
                        
                        fuselage_x = fuselage_inference(
                            subsystem_models['fuselage_VAE'], 
                            subsystem_models['fuselage_norm_std'], 
                            subsystem_models['fuselage_norm_mean'], 
                            z_F[idx:idx+1], 
                            enable_gradients=False
                        )
                        
                        chord1_tensor, span1_tensor, Cl1_tensor, airfoil_points1_tensor, aoas1_tensor = wing_inference(
                            subsystem_models['wing_generator'], 
                            subsystem_models['airfoil_generator'], 
                            subsystem_models['airfoil_data_mean'], 
                            subsystem_models['airfoil_data_std'], 
                            subsystem_models['cz'], 
                            z_w1[idx:idx+1], 
                            V[idx:idx+1], 
                            alt[idx:idx+1], 
                            l1_req[idx:idx+1]
                        )
                        
                        chord2_tensor, span2_tensor, Cl2_tensor, airfoil_points2_tensor, aoas2_tensor = wing_inference(
                            subsystem_models['wing_generator'], 
                            subsystem_models['airfoil_generator'], 
                            subsystem_models['airfoil_data_mean'], 
                            subsystem_models['airfoil_data_std'], 
                            subsystem_models['cz'], 
                            z_w2[idx:idx+1], 
                            V[idx:idx+1], 
                            alt[idx:idx+1], 
                            l2_req[idx:idx+1]
                        )
                    
                    fuselage_params_np = fuselage_x[0].cpu().detach().numpy()
                    pl_w1_np = pl_w1[idx].cpu().detach().numpy()
                    pl_w2_np = pl_w2[idx].cpu().detach().numpy()
                    pl_I_np = pl_I[idx].cpu().detach().numpy()
                    internals_xyz_np = xyz_I_tensor[0].cpu().detach().numpy()
                    internals_lwh_np = lwh_I_tensor[0].cpu().detach().numpy()
                    
                    airfoil_points1_np = airfoil_points1_tensor[0]
                    aoa1, span1, chord1, Cl1 = map(safe_convert_to_float, 
                        [aoas1_tensor[0], span1_tensor[0], chord1_tensor[0], Cl1_tensor[0]])
                    airfoil_points2_np = airfoil_points2_tensor[0]
                    aoa2, span2, chord2, Cl2 = map(safe_convert_to_float, 
                        [aoas2_tensor[0], span2_tensor[0], chord2_tensor[0], Cl2_tensor[0]])
                    
                    # Create geometry objects
                    wing1_obj = BezWing(airfoil_points1_np, aoa1, chord1, span1, Cl1)
                    wing2_obj = BezWing(airfoil_points2_np, aoa2, chord2, span2, Cl2)
                    
                    bb_b_front = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_front']])
                    fus_seg1_boundingbox_dimensions = [bb_b_front / fuselage_constants['aspect_ratio_front'], bb_b_front]
                    primary_segment1 = PrimarySegment(
                        fus_seg1_boundingbox_dimensions, 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_front']]), 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_front']]), 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_front']]), 
                        [fuselage_constants['wingbase_x_front'], 
                         safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_front']]), 
                         fuselage_constants['wingbase_z_front']], 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']])
                    )
                    
                    bb_b_rear = safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['boundingbox_b_rear']])
                    fus_seg2_boundingbox_dimensions = [bb_b_rear / fuselage_constants['aspect_ratio_rear'], bb_b_rear]
                    primary_segment2 = PrimarySegment(
                        fus_seg2_boundingbox_dimensions, 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_roof_rear']]), 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['Z_floor_rear']]), 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['dihedral_angle_rear']]), 
                        [safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_x_rear']]), 
                         safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_y_rear']]), 
                         safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['wingbase_z_rear']])], 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['grad_multiplier_front']])
                    )
                    
                    nose_obj = NoseTailSegment(
                        primary_segment1.upper_bezier_curve, primary_segment1.lower_bezier_curve, 
                        primary_segment1.boundingbox_curve, primary_segment1.boundingbox_dimensions[1], 
                        primary_segment1.wingbase_xyz[0], fuselage_constants['grad_multiplier_x_1_nose'], 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_x_tip_nose']]), 
                        fuselage_constants['delta_z_tip_nose'], 
                        safe_convert_to_float(fuselage_params_np[fuselage_param_idx_map['delta_z_top_bulge_nose']]), 
                        fuselage_constants['delta_z_bottom_bulge_nose'], 
                        fuselage_constants['delta_y_bulge_nose'], 
                        dir=1, bulge_factor=fuselage_constants['bulge_factor_nose']
                    )
                    
                    fuselage_obj = Fuselage(primary_segment1, primary_segment2, nose_obj, 
                                           fuselage_constants['grad_multiplier_x1_bridge'], 
                                           fuselage_constants['grad_multiplier_x2_bridge'])
                    internals_obj = Internals(internals_xyz_np, internals_lwh_np)
                    mission = Mission(safe_convert_to_float(V[idx]), safe_convert_to_float(alt[idx]))
                    
                    aircraft = Aircraft(
                        wing1_obj, wing2_obj, fuselage_obj, internals_obj, 
                        safe_convert_to_float(pl_w1_np[1]), 
                        safe_convert_to_float(pl_w2_np[3]), 
                        [0.0, safe_convert_to_float(pl_w1_np[0]), 0.0], 
                        [safe_convert_to_float(pl_w2_np[0]), 
                         safe_convert_to_float(pl_w2_np[1]), 
                         safe_convert_to_float(pl_w2_np[2])], 
                        pl_I_np, 
                        mission
                    )
                    
                    # Plotting
                    ax.clear()
                    ax.patch.set_facecolor('none')
                    ax.axis('off')
                    ax.xaxis.pane.fill = False
                    ax.yaxis.pane.fill = False
                    ax.zaxis.pane.fill = False
                    
                    figure_width = fig.get_figwidth() / n_cols

                    aircraft.fuselage.getFuselageSurface(ax, res=surf_res, figure_width=figure_width)
                    aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'L', res=wing_res)
                    aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, ax, figure_width, 'R', res=wing_res)
                    aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'L', res=wing_res)
                    aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, ax, figure_width, 'R', res=wing_res)
                    aircraft.internals.getBoxSurfaces(ax, aircraft.internalsbase_xyz, figure_width)
                    
                    ax.set_xlim(-plot_limit, plot_limit)
                    ax.set_ylim(-plot_limit, plot_limit)
                    ax.set_zlim(-plot_limit, plot_limit)
                    ax.set_box_aspect([1,1,1])
                    ax.set_proj_type('ortho')
                    
                    if selected_objectives is not None and print_objective == True:
                        ax.set_title(f"$O_m$ = {selected_objectives[idx]:.1f}", fontsize=8, pad=2)
                    
                    # Add constraint values as text annotation for debugging
                    if selected_constraints is not None and print_constraints == True:
                        c_text = (
                            f"Lt:{selected_constraints['C_lift_tol'][idx]:.1e} "
                            f"Wx:{selected_constraints['C_wx_tol'][idx]:.1e} "
                            f"Di:{selected_constraints['C_di_tol'][idx]:.1e}\n"
                            f"Bp:{selected_constraints['C_box_pl'][idx]:.1e} "
                            f"Bb:{selected_constraints['C_bb'][idx]:.1e}"
                        )
                        ax.text2D(0.5, 0.98, c_text, transform=ax.transAxes,
                                 fontsize=5, ha='center', va='top',
                                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                    
                    del aircraft, wing1_obj, wing2_obj, fuselage_obj, nose_obj
                    del primary_segment1, primary_segment2, internals_obj, mission
                    
                except Exception as e:
                    print(f"Error plotting sample {idx} at grid ({r},{c}): {e}")
                    import traceback
                    traceback.print_exc()
                
                idx += 1
        
        plt.subplots_adjust(wspace=0, hspace=0)
        
        if output_file is None:
            plot_dir = os.path.join(figures_path, "grid_plots")
            os.makedirs(plot_dir, exist_ok=True)
            output_file = os.path.join(plot_dir, f"{self.type}_{self.group_name}_{selection}_{n_rows}x{n_cols}.{format}")
        
        plt.savefig(output_file, dpi=dpi, bbox_inches='tight', pad_inches=0.02, transparent=True)
        print(f"Grid plot saved to {output_file}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)
        
        return output_file


def run_optimality_eval(experiments, figures_path, textwidth_factor=1, height=4, mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False, gap_between_data_and_models=0.5, compact=False, opt_ylims=[None, None]):

    case_names = []
    obj_and_constr_results = {}                  # O_drag, O_mass, C_lift, C_box_pl, C_bb, C_wx, C_di ...

    for name, experiment in experiments.items():
        case_name = experiment.checkCase()
        case_names.append(case_name)                 # get case name and do internal checks on case consistency with code
        
        if experiment.type == "joint_model":
            load_optim_vars_success = experiment.sampleCoordinationModel(n_samples=1000)           # sample 100 designs from EACH joint model model run --> will be n_optim * n_samples designs in total
        
        elif experiment.type == "alm_gd" or experiment.type == "bayesopt":
            load_optim_vars_success = experiment.getOptimVars()

        elif experiment.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
            load_optim_vars_success = experiment.sampleSotaModel(n_samples=1000)

        assert load_optim_vars_success, f"Failed to load optimization variables for {name}."
        print(f"Successfully loaded optimization variables for Experiment: {name}.")

        # Get objectives and constraints from forward pass (design variables --> constraints, objectives)
        o_and_c = experiment.getOandC()

        # Provide both raw keys (O_*/C_*) and standardized keys used by plotting utilities
        O_mass_np = o_and_c["O_mass"].cpu().detach().numpy()
        O_drag_np = o_and_c["O_drag"].cpu().detach().numpy()
        C_lift_np = o_and_c["C_lift"].cpu().detach().numpy()
        C_box_pl_np = o_and_c["C_box_pl"].cpu().detach().numpy()
        C_bb_np = o_and_c["C_bb"].cpu().detach().numpy()
        C_wx_np = o_and_c["C_wx"].cpu().detach().numpy()
        C_di_np = o_and_c["C_di"].cpu().detach().numpy()
        C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
        C_wx_tol_np = o_and_c["C_wx_tol"].cpu().detach().numpy()
        C_di_tol_np = o_and_c["C_di_tol"].cpu().detach().numpy()

        obj_and_constr_results[name] = {
            "plot_index": experiment.plot_index,
            "type": experiment.type,
            "case": case_name,
            "label": experiment.label,
            "color": experiment.color,
            "marker": experiment.marker,
            "linestyle": experiment.linestyle,
            "O_mass": O_mass_np,
            "O_drag": O_drag_np,
            "C_lift": C_lift_np,
            "C_box_pl": C_box_pl_np,
            "C_bb": C_bb_np,
            "C_wx": C_wx_np,
            "C_di": C_di_np,
            "C_lift_tol": C_lift_tol_np,
            "C_wx_tol": C_wx_tol_np,
            "C_di_tol": C_di_tol_np,
            # Standardized keys expected by plotting functions
            "mass": (O_mass_np, "kg"),
            "drag": (O_drag_np, "N"),
            "lift": (C_lift_np, None),
            "box_pl": (C_box_pl_np, None),
            "bb": (C_bb_np, None),
            "wx": (C_wx_np, None),
            "di": (C_di_np, None),
            "lift_tol": (C_lift_tol_np, None),
            "wx_tol": (C_wx_tol_np, None),
            "di_tol": (C_di_tol_np, None),
            # Compute/epochs metadata if available
            "avg_total_gflops": getattr(experiment, 'avg_total_gflops', None),
            "total_bxi": experiment.get_scalar_bxi(),
            "avg_gflops_per_sample": getattr(experiment, 'avg_gflops_per_sample', None),
            "epochs": getattr(experiment, 'epochs', None),
        }

    assert all(case_names[0] == case_name for case_name in case_names), "Case names are not equal. Must be equal for all experiments."

    if not compact:
        # Make Plot (Optimality + Constraint Comparison)
        optimality_plot, metadata = plot_optimality_violin(
            obj_and_constr_results,
            textwidth_factor=textwidth_factor,
            height=height,
            mass=mass,
            drag=drag,
            lift=lift,
            box_pl=box_pl,
            bb=bb,
            wx=wx,
            di=di,
            lift_tol=lift_tol,
            wx_tol=wx_tol,
            di_tol=di_tol,
            gap_between_data_and_models=gap_between_data_and_models,
            opt_ylims=opt_ylims
        )

    elif compact:
        optimality_plot, metadata = plot_compact_optimality(
            obj_and_constr_results,
            textwidth_factor=textwidth_factor,
            height=height,
            mass=mass,
            drag=drag,
            lift=lift,
            box_pl=box_pl,
            bb=bb,
            wx=wx,
            di=di,
            lift_tol=lift_tol,
            wx_tol=wx_tol,
            di_tol=di_tol,
            gap_between_data_and_models=gap_between_data_and_models,
            opt_ylims=opt_ylims,
            violin_bw_method=1.0
        )

    return optimality_plot, metadata, case_names[0]


def run_opt_vs_diversity(experiments, figures_path, textwidth_factor=1, height=4, mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False, compact=False, dpp_sigma=1.0, dpp_on='x', fig_width_inches=None, fig_height_inches=None, optimality_lims=(1.5, 16), legend_loc="above", fill=False, legend_mode=None):

    case_names = []
    obj_and_constr_results = {}                  # O_drag, O_mass, C_lift, C_box_pl, C_bb, C_wx, C_di ...


    assert dpp_on in ['x', 'z'], f"dpp_on must be either 'x' or 'z', got {dpp_on}"

    for name, experiment in experiments.items():
        case_name = experiment.checkCase()
        case_names.append(case_name)                 # get case name and do internal checks on case consistency with code
        
        if experiment.type == "joint_model":
            load_optim_vars_success = experiment.sampleCoordinationModel(n_samples=1000)           # sample 100 designs from EACH joint model model run --> will be n_optim * n_samples designs in total
        elif experiment.type == "alm_gd" or experiment.type == "bayesopt":
            load_optim_vars_success = experiment.getOptimVars()

        elif experiment.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
            load_optim_vars_success = experiment.sampleSotaModel(n_samples=1000)

        assert load_optim_vars_success, f"Failed to load optimization variables for {name}."
        print(f"Successfully loaded optimization variables for Experiment: {name}.")

        # Get objectives and constraints from forward pass (design variables --> constraints, objectives)
        o_and_c, dpp_stats = experiment.getOandC(get_diversity=True, dpp_sigma=dpp_sigma, dpp_on=dpp_on)

        
        O_mass_np = o_and_c["O_mass"].cpu().detach().numpy()
        O_drag_np = o_and_c["O_drag"].cpu().detach().numpy()
        C_lift_np = o_and_c["C_lift"].cpu().detach().numpy()
        C_box_pl_np = o_and_c["C_box_pl"].cpu().detach().numpy()
        C_bb_np = o_and_c["C_bb"].cpu().detach().numpy()
        C_wx_np = o_and_c["C_wx"].cpu().detach().numpy()
        C_di_np = o_and_c["C_di"].cpu().detach().numpy()
        C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
        C_wx_tol_np = o_and_c["C_wx_tol"].cpu().detach().numpy()
        C_di_tol_np = o_and_c["C_di_tol"].cpu().detach().numpy()

        obj_and_constr_results[name] = {
            "plot_index": experiment.plot_index,
            "type": experiment.type, 
            "case": case_name,
            "label": experiment.label,
            "color": experiment.color,
            "marker": experiment.marker,
            "linestyle": experiment.linestyle,
            "O_mass": O_mass_np,
            "O_drag": O_drag_np,
            "C_lift": C_lift_np,
            "C_box_pl": C_box_pl_np,
            "C_bb": C_bb_np,
            "C_wx": C_wx_np,
            "C_di": C_di_np,
            "C_lift_tol": C_lift_tol_np,
            "C_wx_tol": C_wx_tol_np,
            "C_di_tol": C_di_tol_np,
            "mass": (O_mass_np, "kg"),
            "drag": (O_drag_np, "N"),
            "lift": (C_lift_np, None),
            "box_pl": (C_box_pl_np, None),
            "bb": (C_bb_np, None),
            "wx": (C_wx_np, None),
            "di": (C_di_np, None),
            "lift_tol": (C_lift_tol_np, None),
            "wx_tol": (C_wx_tol_np, None),
            "di_tol": (C_di_tol_np, None),
            "avg_total_gflops": experiment.avg_total_gflops if hasattr(experiment, 'avg_total_gflops') else None,
            "total_bxi": experiment.get_scalar_bxi(),
            "avg_gflops_per_sample": experiment.avg_gflops_per_sample if hasattr(experiment, 'avg_gflops_per_sample') else None,
            "epochs": experiment.epochs if hasattr(experiment, 'epochs') else None,
            "dpp_avg": dpp_stats['avg'].detach().cpu().numpy(),
        }

    assert all(case_names[0] == case_name for case_name in case_names), "Case names are not equal. Must be equal for all experiments."

    # Make Plot (Optimality + Constraint Comparison)
    if compact:
        opt_vs_diversity_plot, metadata = plot_compact_opt_vs_diversity(
            obj_and_constr_results,
            textwidth_factor=textwidth_factor,
            mass=mass, drag=drag, lift=lift, box_pl=box_pl, bb=bb, wx=wx, di=di, 
            lift_tol=lift_tol, wx_tol=wx_tol, di_tol=di_tol,
            gap_between_data_and_models=0.5,
            compact=True,
            fig_width_inches=fig_width_inches,
            fig_height_inches=fig_height_inches,
            optimality_lims=optimality_lims,
            legend_loc=legend_loc,
            fill=fill,
            legend_mode=legend_mode
        )
    else:
        opt_vs_diversity_plot, metadata = plot_opt_vs_diversity(
            obj_and_constr_results,
            textwidth_factor=textwidth_factor,
            height=height,
            mass=mass, drag=drag, lift=lift, box_pl=box_pl, bb=bb, wx=wx, di=di, 
            lift_tol=lift_tol, wx_tol=wx_tol, di_tol=di_tol,
            gap_between_data_and_models=0.5,
            fig_width_inches=fig_width_inches,
            fig_height_inches=fig_height_inches,
            legend_loc=legend_loc,
            fill=fill,
            legend_mode=legend_mode
        )

    return opt_vs_diversity_plot, metadata, case_names[0]


def run_opt_vs_compute(experiments, figures_path, textwidth_factor=1, height=4, mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False, gap_between_data_and_models=0.5, compact=False, opt_ylims=[None, None], legend_mode=None):

    case_names = []
    obj_and_constr_results = {}                  # O_drag, O_mass, C_lift, C_box_pl, C_bb, C_wx, C_di ...

    for name, experiment in experiments.items():
        try:
            case_name = experiment.checkCase()
            case_names.append(case_name)                 # get case name and do internal checks on case consistency with code
            
            if experiment.type == "joint_model":
                load_optim_vars_success = experiment.sampleCoordinationModel(n_samples=1000)           # sample 100 designs from EACH joint model model run --> will be n_optim * n_samples designs in total
            
            elif experiment.type == "alm_gd" or experiment.type == "bayesopt":
                load_optim_vars_success = experiment.getOptimVars()

            elif experiment.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
                load_optim_vars_success = experiment.sampleSotaModel(n_samples=1000)

            assert load_optim_vars_success, f"Failed to load optimization variables for {name}."
            print(f"Successfully loaded optimization variables for Experiment: {name}.")

            # Get objectives and constraints from forward pass (design variables --> constraints, objectives)
            o_and_c = experiment.getOandC()

            if experiment.get_scalar_bxi() is None:
                raise ValueError(f"Experiment '{name}' is missing 'total_bxi' data, which is required for opt-vs-compute plots.")

            # avg_total_gflops is not always present, but for generative models it should be
            if experiment.type != "bayesopt":
                if not hasattr(experiment, 'avg_total_gflops') or experiment.avg_total_gflops is None:
                    raise ValueError(f"Experiment '{name}' of type '{experiment.type}' is missing 'avg_total_gflops' data, which is required for opt-vs-compute plots.")

            O_mass_np = o_and_c["O_mass"].cpu().detach().numpy()
            O_drag_np = o_and_c["O_drag"].cpu().detach().numpy()
            C_lift_np = o_and_c["C_lift"].cpu().detach().numpy()
            C_box_pl_np = o_and_c["C_box_pl"].cpu().detach().numpy()
            C_bb_np = o_and_c["C_bb"].cpu().detach().numpy()
            C_wx_np = o_and_c["C_wx"].cpu().detach().numpy()
            C_di_np = o_and_c["C_di"].cpu().detach().numpy()
            C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
            C_wx_tol_np = o_and_c["C_wx_tol"].cpu().detach().numpy()
            C_di_tol_np = o_and_c["C_di_tol"].cpu().detach().numpy()

            obj_and_constr_results[name] = {
                "plot_index": experiment.plot_index,
                "type": experiment.type, 
                "case": case_name,
                "label": experiment.label,
                "color": experiment.color,
                "marker": experiment.marker,
                "linestyle": experiment.linestyle,
                "O_mass": O_mass_np,
                "O_drag": O_drag_np,
                "C_lift": C_lift_np,
                "C_box_pl": C_box_pl_np,
                "C_bb": C_bb_np,
                "C_wx": C_wx_np,
                "C_di": C_di_np,
                "C_lift_tol": C_lift_tol_np,
                "C_wx_tol": C_wx_tol_np,
                "C_di_tol": C_di_tol_np,
                "mass": (O_mass_np, "kg"),
                "drag": (O_drag_np, "N"),
                "lift": (C_lift_np, None),
                "box_pl": (C_box_pl_np, None),
                "bb": (C_bb_np, None),
                "wx": (C_wx_np, None),
                "di": (C_di_np, None),
                "lift_tol": (C_lift_tol_np, None),
                "wx_tol": (C_wx_tol_np, None),
                "di_tol": (C_di_tol_np, None),
                "avg_total_gflops": experiment.avg_total_gflops if hasattr(experiment, 'avg_total_gflops') else None,
                "total_bxi": experiment.get_scalar_bxi(),
                "avg_gflops_per_sample": experiment.avg_gflops_per_sample if hasattr(experiment, 'avg_gflops_per_sample') else None,
                "epochs": experiment.epochs if hasattr(experiment, 'epochs') else None,
            }
        except Exception:
            print(f"\n--- ERROR processing experiment: {name} ---")
            import traceback
            traceback.print_exc()
            print(f"--- Skipping experiment {name} and continuing ---\n")
            continue

    if not case_names or not all(case_names[0] == case_name for case_name in case_names):
        if not obj_and_constr_results:
             raise ValueError("No experiments were successfully processed. Cannot proceed.")
        warnings.warn("Case names are not consistent across all successfully processed experiments. Using the case name from the first successful experiment.")

    # Make Plot (Optimality + Constraint Comparison)
    if not compact:
        opt_vs_compute_plot = plot_opt_vs_compute(obj_and_constr_results,
                                                textwidth_factor=textwidth_factor,
                                                height=height,
                                                mass=mass, drag=drag, lift=lift, box_pl=box_pl, bb=bb, wx=wx, di=di, 
                                                lift_tol=lift_tol, wx_tol=wx_tol, di_tol=di_tol, 
                                                figures_path=figures_path, gap_between_data_and_models=gap_between_data_and_models)
        metadata = {}
    else:
        opt_vs_compute_plot, metadata = plot_compact_opt_vs_compute(obj_and_constr_results,
                                                textwidth_factor=textwidth_factor,
                                                height=height,
                                                mass=mass, drag=drag, lift=lift, box_pl=box_pl, bb=bb, wx=wx, di=di, 
                                                lift_tol=lift_tol, wx_tol=wx_tol, di_tol=di_tol, 
                                                gap_between_data_and_models=gap_between_data_and_models,
                                                compact=True,
                                                opt_ylims=opt_ylims,
                                                legend_mode=legend_mode)

    return opt_vs_compute_plot, metadata, case_names[0]


def makeConstraintSatisfactionTable(experiments):
    """Percent of samples satisfying each constraint, per experiment. Returns (df, latex_table)."""

    table_data = []
    constraints_to_check = ["C_bb", "C_box_pl", "C_di_tol", "C_wx_tol", "C_lift_tol"]

    for name, experiment in experiments.items():
        print(f"Processing experiment: {name}")

        # This will either load from cache or recompute.
        # It also handles loading optim_vars if they are not present.
        o_and_c = experiment.getOandC()

        satisfaction_row = {"experiment": experiment.label if experiment.label else name}

        all_satisfied_masks = []
        all_constraints_found = True
        
        tolerance = 1e-4

        for constraint in constraints_to_check:
            if constraint in o_and_c:
                c_values = o_and_c[constraint]
                
                # Constraint is satisfied if value is less than or equal to the tolerance
                satisfied_mask = c_values <= tolerance
                all_satisfied_masks.append(satisfied_mask)

                satisfied_count = satisfied_mask.sum().item()
                total_count = len(c_values)
                
                if total_count > 0:
                    satisfaction_percentage = (satisfied_count / total_count) * 100
                else:
                    raise ValueError(f"No constraint values found for {constraint} in experiment {name}")
                
                satisfaction_row[constraint] = satisfaction_percentage
            else:
                satisfaction_row[constraint] = float('nan')
                all_constraints_found = False

        if all_constraints_found and all_satisfied_masks:
            final_mask = torch.stack(all_satisfied_masks).all(dim=0)
            all_satisfied_count = final_mask.sum().item()
            total_count = len(all_satisfied_masks[0])
            satisfaction_row['All Satisfied'] = (all_satisfied_count / total_count) * 100 if total_count > 0 else 0.0
        else:
            satisfaction_row['All Satisfied'] = float('nan')

        table_data.append(satisfaction_row)

    df = pd.DataFrame(table_data)
    if 'experiment' in df.columns:
        df = df.set_index('experiment')
        df.index.name = None
        
    def float_format_percent(x):
        if abs(x - 100.0) < 1e-6:
            return f"\\textbf{{{x:.0f}}}\\%"
        return f"{x:.1f}\\%"

    def float_format_percent_bold(x):
        if abs(x - 100.0) < 1e-6:
            return f"\\textbf{{{x:.0f}\\%}}"
        return f"\\textbf{{{x:.1f}\\%}}"

    latex_df = df.copy()
    latex_df.columns = [col.replace('_', r'\_') for col in latex_df.columns]
    
    formatters = {
        'All Satisfied': float_format_percent_bold
    }
    
    latex_table = latex_df.to_latex(float_format=float_format_percent, formatters=formatters, escape=False)
    latex_table = latex_table.replace(r'\toprule', '')
        
    return df, latex_table


def run_dimzJ_eval(experiments, figures_path, textwidth_factor=1, height=8, mass=True, drag=False, lift=True, box_pl=True, bb=True, wx=True, di=True, lift_tol=False, wx_tol=False, di_tol=False, dpp_sigma=1.0, dpp_on='z'):

    case_names = []
    obj_and_constr_results = {}

    for name, experiment in experiments.items():
        case_name = experiment.checkCase()
        case_names.append(case_name)
        
        # Support both joint_model and SOTA models
        if experiment.type == "joint_model":
            load_optim_vars_success = experiment.sampleCoordinationModel(n_samples=1000)
        elif experiment.type in ["do_gan", "mdd_gan", "vae", "cvae", "ot_gan", "ddpm"]:
            load_optim_vars_success = experiment.sampleSotaModel(n_samples=1000)
        else:
            raise ValueError(f"Unsupported experiment type for dimzJ eval: {experiment.type}")
        
        assert load_optim_vars_success, f"Failed to load optimization variables for {name}."
        print(f"Successfully loaded optimization variables for Experiment: {name}.")

        # Get latent dimension - for joint models it's zj_dim, for SOTA models it's latent_dim
        if experiment.type == "joint_model":
            latent_dim = experiment.zj_dim
        else:
            if not experiment.runs:
                raise ValueError(f"No runs found for experiment {name}")
            first_run = experiment.runs[0]
            config_dict = first_run.config[0] if isinstance(first_run.config, list) else first_run.config
            latent_dim = config_dict.get("latent_dim")
            if latent_dim is None:
                raise ValueError(f"latent_dim not found in config for SOTA model experiment {name}")
            
            for run in experiment.runs:
                run_config = run.config[0] if isinstance(run.config, list) else run.config
                run_latent_dim = run_config.get("latent_dim")
                if run_latent_dim != latent_dim:
                    raise ValueError(f"Inconsistent latent_dim in runs for experiment {name}: {run_latent_dim} vs {latent_dim}")

        o_and_c, dpp_stats = experiment.getOandC(get_diversity=True, dpp_sigma=dpp_sigma, dpp_on=dpp_on)

        O_mass_np = o_and_c["O_mass"].cpu().detach().numpy()
        O_drag_np = o_and_c["O_drag"].cpu().detach().numpy()
        C_lift_np = o_and_c["C_lift"].cpu().detach().numpy()
        C_box_pl_np = o_and_c["C_box_pl"].cpu().detach().numpy()
        C_bb_np = o_and_c["C_bb"].cpu().detach().numpy()
        C_wx_np = o_and_c["C_wx"].cpu().detach().numpy()
        C_di_np = o_and_c["C_di"].cpu().detach().numpy()
        C_lift_tol_np = o_and_c["C_lift_tol"].cpu().detach().numpy()
        C_wx_tol_np = o_and_c["C_wx_tol"].cpu().detach().numpy()
        C_di_tol_np = o_and_c["C_di_tol"].cpu().detach().numpy()

        obj_and_constr_results[name] = {
            "plot_index": experiment.plot_index,
            "type": experiment.type, 
            "case": case_name,
            "label": experiment.label,
            "color": experiment.color,
            "latent_dim": latent_dim,
            "O_mass": O_mass_np,
            "O_drag": O_drag_np,
            "C_lift": C_lift_np,
            "C_box_pl": C_box_pl_np,
            "C_bb": C_bb_np,
            "C_wx": C_wx_np,
            "C_di": C_di_np,
            "C_lift_tol": C_lift_tol_np,
            "C_wx_tol": C_wx_tol_np,
            "C_di_tol": C_di_tol_np,
            "dpp_avg": dpp_stats['avg'].cpu().detach().numpy(),
        }

    assert all(case_names[0] == case_name for case_name in case_names), "Case names are not equal."

    dimzJ_plot, metadata = plot_compact_dimzJ(
        obj_and_constr_results,
        textwidth_factor=textwidth_factor,
        height=height,
        mass=mass, drag=drag, lift=lift, box_pl=box_pl, bb=bb, wx=wx, di=di, 
        lift_tol=lift_tol, wx_tol=wx_tol, di_tol=di_tol,
    )

    return dimzJ_plot, metadata, case_names[0]


def get_summary_stats_table(experiments, dpp_sigma=0.5, dpp_on='z'):
    """Print and return a table of summary stats for the experiments."""
    table_data = []

    print("\n" + "="*120)
    print("SUMMARY STATISTICS TABLE")
    print("="*120 + "\n")

    for name, experiment in experiments.items():
        print(f"Processing experiment: {name}...")
        stats = experiment.get_summary_stats(dpp_sigma=dpp_sigma, dpp_on=dpp_on)

        feas_best = stats['feasibility_best_seed']
        feas_worst = stats['feasibility_worst_seed']
        if not math.isnan(feas_best) and not math.isnan(feas_worst):
            feas_str = f"{stats['feasibility_perc']:.2f} (best: {feas_best:.2f}, worst: {feas_worst:.2f})"
        else:
            feas_str = f"{stats['feasibility_perc']:.2f}"

        mean_opt_str = f"{stats['mean_optimality']:.2f}"

        best_opt_str = f"{stats['best_optimality']:.2f}"

        dpp_std = stats['dpp_std']
        if not math.isnan(dpp_std):
            dpp_str = f"{stats['dpp_avg']:.0f} ± {dpp_std:.0f}"
        else:
            dpp_str = f"{stats['dpp_avg']:.0f}"

        row = {
            "Experiment": experiment.label if experiment.label else name,
            "Samples": stats['n_samples'],
            "Seeds": stats['n_seeds'],
            "Samples/Seed": f"{stats['n_samples_per_seed']:.2f}",
            "Feasibility (%) [Best/Worst Seed]": feas_str,
            "Best Obj.": best_opt_str,
            "Mean Obj.": mean_opt_str,
            "DPP Score ± Std": dpp_str,
        }
        table_data.append(row)
    
    print("-" * 120)

    if not table_data:
        print("No data to display.")
        return pd.DataFrame()

    df = pd.DataFrame(table_data)
    
    formatters = {
        "N Samples/Seed": "{:.0f}".format,
    }
    
    for col, formatter in formatters.items():
        if col in df.columns:
            df[col] = df[col].apply(lambda x: formatter(x) if pd.notnull(x) else 'NaN')

    print(df.to_string(index=False))
    print("\n" + "="*120)

    return df


    

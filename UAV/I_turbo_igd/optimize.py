
import argparse
import math
import os
import sys
import traceback

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from turbo import TurboM

# --------------------------------------------------------------------------
#              Add path to required src modules and load stuff
# --------------------------------------------------------------------------
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.forward.forward import forward, load_models_and_data
from UAV.subsystems.wing_model.wing_generator import Z_WING_DIM as z_W_dim
from UAV.utils.set_seed import set_seed
from UAV.subsystems.fuselage_model.fuselage_ae import LATENT_DIM as z_F_dim
from UAV.subsystems.internals_model.autoregressive_generator import latent_dim as z_I_dim, volume_limits as internals_box_volume_limits
from UAV.opti_params import wing_latent_scale, fuselage_latent_scale, internals_latent_scale, get_opti_case
from UAV.subsystems.wing_model.wing_generator import lift_req_lims
from UAV.utils.saveutils import tensor_to_dict, save_results

from UAV.I_turbo_igd.inner_grad_desc_solver import inner_grad_desc_solver

parser = argparse.ArgumentParser(description='Bayesian optimization with TuRBO for aircraft design')
parser.add_argument('--wandb-group', type=str, default=None, help='WandB group name')
parser.add_argument('--epochs', type=int, default=200, help='Number of optimization epochs')
parser.add_argument('--n_init', type=int, default=10, help='Number of initial random samples per trust region')
parser.add_argument('--q', type=int, default=1, help='Batch size for acquisition per trust region')
parser.add_argument('--m', type=int, default=5, help='Number of trust regions')
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--case-name', type=str, default='case_1_b', help='Optimization case name')
parser.add_argument('--wing2-lift-fixed', action='store_true', help='Fix wing2 lift requirement to 1/5th of wing1 lift requirement')
parser.add_argument('--wandb-dir', type=str, default=None, help='Directory for wandb logs')

args = parser.parse_args()

set_seed(args.seed)

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
    
dtype = torch.float64

# ------------------------------------------------------------
#              Load Optiminization Case Parameters
# ------------------------------------------------------------


def optimize_turbo():
    case_name = args.case_name
    λ_mass, λ_drag, cargo_mass_const, volume_requirements_const, V_const, alt_const, train_joint_on_opti_case_only = get_opti_case(case_name)


    wandb.init(
        project=os.getenv("WANDB_PROJECT", "I_TuRBO_iGD"),
        entity=os.getenv("WANDB_ENTITY"),
        group=args.wandb_group,
        dir=args.wandb_dir,
        config={
            "case_name": case_name,
            "λ_mass": λ_mass,
            "λ_drag": λ_drag,
            "cargo_mass_const": cargo_mass_const,
            "volume_requirements_const": volume_requirements_const,
            "V_const": V_const,
            "alt_const": alt_const,
            "wing2_lift_fixed": args.wing2_lift_fixed,
            "seed": args.seed,
        }
    )

    bounds_2xd = torch.cat([
        torch.cat([torch.ones(1, z_W_dim) * -wing_latent_scale, torch.ones(1, z_W_dim) * wing_latent_scale], dim = 0),       # limits of z_W1
        torch.cat([torch.ones(1, z_W_dim) * -wing_latent_scale, torch.ones(1, z_W_dim) * wing_latent_scale], dim = 0),       # limits of z_W2
        torch.cat([torch.ones(1, z_F_dim) * -wing_latent_scale, torch.ones(1, z_F_dim) * wing_latent_scale], dim = 0),       # limits of z_F
        torch.cat([torch.ones(1, z_I_dim) * -wing_latent_scale, torch.ones(1, z_I_dim) * wing_latent_scale], dim = 0),       # limits of z_I
        torch.cat([torch.ones(1, 1) * lift_req_lims[0], torch.ones(1, 1) * lift_req_lims[1]], dim = 0),                       # limits of l1
        torch.cat([torch.ones(1, 1) * lift_req_lims[0], torch.ones(1, 1) * lift_req_lims[1]], dim = 0),                       # limits of l2
        torch.cat([torch.ones(1, 2) * -5, torch.ones(1, 2) * 5], dim = 0),                                                   # limits of pl_I 
    ], dim=1)


    class ForwardGD:

        
        # TuRBO objective wrapper.
        # f(x_np) takes a 1D np.array in [lb,ub], runs inner GD, then forward, and
        # returns: mass * ( 1 + Σ c_k )


        def __init__(self, inner_gd_params):

            self.device = device
            self.dtype  = torch.float64
            self.lb = bounds_2xd[0].detach().cpu().numpy()
            self.ub = bounds_2xd[1].detach().cpu().numpy()
            self.dim = self.lb.size

            self.alt  = torch.tensor([alt_const],  device=device, dtype=torch.float32)
            self.V    = torch.tensor([V_const],    device=device, dtype=torch.float32)
            self.cargo_mass    = torch.tensor([cargo_mass_const], device=device, dtype=torch.float32)
            self.volume_requirements_const = volume_requirements_const.view(1, -1).to(device=device, dtype=torch.float32)

            self.wing2_lift_fixed = args.wing2_lift_fixed


            ( self.wing_generator, self.fuselage_VAE, self.internals_generator,
            norm, self.airfoil_batch_generator, self.airfoil_data_mean_batch,
            self.airfoil_data_std_batch, self.cz_batch ) = load_models_and_data(device)
            
            self.fus_std, self.fus_mean = norm['std'], norm['mean']

            self.inner_gd_params = inner_gd_params
            self.first_inner_gd_fig_logged = False
            
            # Logging States
            self.n_feas = 0
            self.n_converged_inner_gd = 0
            self.best_objective_value = np.inf
            self.best_feasible_f = np.inf

            # Track 200 best feasible solutions chronologically
            self.feasible_solutions = []  # List of (iteration, objective_value, x_tensor, pl_w1, pl_w2, l1_opt, l2_opt)
            self.max_feasible_solutions = 200

            self.it = 0


        def _split(self, x: torch.Tensor):
            
            # x: [1, D]  -> tensors for forward()
            i = 0
            z_w1 = x[:, i:i+z_W_dim]; i += z_W_dim
            z_w2 = x[:, i:i+z_W_dim]; i += z_W_dim
            z_F  = x[:, i:i+z_F_dim]; i += z_F_dim
            z_I  = x[:, i:i+z_I_dim]; i += z_I_dim
            l1   = x[:, i];         i += 1
            if self.wing2_lift_fixed:
                l2 = l1 / 5
                i += 1  # l2 is not a free variable, but still in x -> skip it
            else:
                l2 = x[:, i];       i += 1
            
            # pl_I: (x,z) in design vector; y=0 here
            plIx = x[:, i]; plIz = x[:, i+1]; i += 2
            pl_I = torch.stack([plIx, torch.zeros_like(plIx), plIz], dim=1)
            
            return z_w1, z_w2, z_F, z_I, l1, l2, pl_I

        def get_feasible_solutions_batch(self):
            """Convert feasible solutions to ALM gradient descent format"""
            if not self.feasible_solutions:
                return None
                
            n_solutions = len(self.feasible_solutions)
            
            # Initialize batch tensors
            feasible_batch = {
                'z_w1': torch.zeros(n_solutions, z_W_dim, device=self.device, dtype=self.dtype),
                'z_w2': torch.zeros(n_solutions, z_W_dim, device=self.device, dtype=self.dtype),
                'z_F': torch.zeros(n_solutions, z_F_dim, device=self.device, dtype=self.dtype),
                'z_I': torch.zeros(n_solutions, z_I_dim, device=self.device, dtype=self.dtype),
                'l1_req': torch.zeros(n_solutions, 1, device=self.device, dtype=self.dtype),
                'l2_req': torch.zeros(n_solutions, 1, device=self.device, dtype=self.dtype),
                'pl_w1': torch.zeros(n_solutions, 2, device=self.device, dtype=self.dtype),
                'pl_w2': torch.zeros(n_solutions, 4, device=self.device, dtype=self.dtype),
                'pl_I': torch.zeros(n_solutions, 3, device=self.device, dtype=self.dtype),
                'iterations': torch.zeros(n_solutions, device=self.device, dtype=torch.long),
                'objective_values': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'O_mass': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'O_drag': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_lift': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_box_pl': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_bb': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_wx': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_di': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_lift_tol': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_wx_tol': torch.zeros(n_solutions, device=self.device, dtype=self.dtype),
                'C_di_tol': torch.zeros(n_solutions, device=self.device, dtype=self.dtype)
            }
            
            # Fill batch with feasible solutions
            for i, sol in enumerate(self.feasible_solutions):
                z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_I = self._split(sol['x_tensor'])
                
                feasible_batch['z_w1'][i] = z_w1.squeeze(0)
                feasible_batch['z_w2'][i] = z_w2.squeeze(0)
                feasible_batch['z_F'][i] = z_F.squeeze(0)
                feasible_batch['z_I'][i] = z_I.squeeze(0)
                feasible_batch['l1_req'][i] = l1_req.squeeze(0)
                feasible_batch['l2_req'][i] = l2_req.squeeze(0)
                feasible_batch['pl_w1'][i] = sol['pl_w1'].squeeze(0)
                feasible_batch['pl_w2'][i] = sol['pl_w2'].squeeze(0)
                feasible_batch['pl_I'][i] = pl_I.squeeze(0)
                feasible_batch['iterations'][i] = sol['iteration']
                feasible_batch['objective_values'][i] = sol['objective_value']
                feasible_batch['O_mass'][i] = sol['O_mass'].squeeze(0)
                feasible_batch['O_drag'][i] = sol['O_drag'].squeeze(0)
                feasible_batch['C_lift'][i] = sol['C_lift'].squeeze(0)
                feasible_batch['C_box_pl'][i] = sol['C_box_pl'].squeeze(0)
                feasible_batch['C_bb'][i] = sol['C_bb'].squeeze(0)
                feasible_batch['C_wx'][i] = sol['C_wx'].squeeze(0)
                feasible_batch['C_di'][i] = sol['C_di'].squeeze(0)
                feasible_batch['C_lift_tol'][i] = sol['C_lift_tol'].squeeze(0)
                feasible_batch['C_wx_tol'][i] = sol['C_wx_tol'].squeeze(0)
                feasible_batch['C_di_tol'][i] = sol['C_di_tol'].squeeze(0)
            
            return feasible_batch

            
        @torch.no_grad()
        def __call__(self, x_np: np.ndarray) -> float:

            self.it += 1
            
            try:
                x = torch.from_numpy(x_np.astype(np.float64)).to(self.device).view(1, -1)
                z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_I = self._split(x) 

                # --- inner GD (needs grads internally; returns optimized placements + lift reqs)
                pl_w1, pl_w2, l1_opt, l2_opt, fig, converged = inner_grad_desc_solver(
                    batch_size=1,
                    z_w1=z_w1.to(torch.float32), z_w2=z_w2.to(torch.float32),
                    z_F=z_F.to(torch.float32),   z_I=z_I.to(torch.float32),
                    cargo_mass=self.cargo_mass, V=self.V, alt=self.alt, cargo_vols=self.volume_requirements_const,
                    l1_req=l1_req.to(torch.float32), l2_req=l2_req.to(torch.float32),
                    pl_I=pl_I.to(torch.float32),
                    wing_generator=self.wing_generator, fuselage_VAE=self.fuselage_VAE,
                    internals_generator=self.internals_generator,
                    fuselage_norm_std=self.fus_std, fuselage_norm_mean=self.fus_mean,
                    airfoil_batch_generator=self.airfoil_batch_generator,
                    airfoil_data_mean_batch=self.airfoil_data_mean_batch,
                    airfoil_data_std_batch=self.airfoil_data_std_batch,
                    cz_batch=self.cz_batch,
                    wing2_lift_fixed=self.wing2_lift_fixed,
                    **self.inner_gd_params
                )

                if converged:
                    self.n_converged_inner_gd += 1

                if fig is not None and not self.first_inner_gd_fig_logged:
                    wandb.log({"inner_loop_convergence/first": wandb.Image(fig)})
                    self.first_inner_gd_fig_logged = True
                    plt.close(fig)
                else:
                    plt.close(fig)

                # --- final forward eval with optimized placements/reqs
                O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol = forward(
                    batch_size=1,
                    z_w1=z_w1.to(torch.float32), z_w2=z_w2.to(torch.float32),
                    z_F=z_F.to(torch.float32),   z_I=z_I.to(torch.float32),
                    cargo_mass=self.cargo_mass, V=self.V, alt=self.alt, cargo_vols=self.volume_requirements_const,
                    l1_req=l1_opt, l2_req=l2_opt,
                    pl_w1=pl_w1, pl_w2=pl_w2, pl_I=pl_I.to(torch.float32),
                    wing_generator=self.wing_generator, fuselage_VAE=self.fuselage_VAE,
                    internals_generator=self.internals_generator,
                    fuselage_norm_std=self.fus_std, fuselage_norm_mean=self.fus_mean,
                    airfoil_batch_generator=self.airfoil_batch_generator,
                    airfoil_data_mean_batch=self.airfoil_data_mean_batch,
                    airfoil_data_std_batch=self.airfoil_data_std_batch,
                    cz_batch=self.cz_batch,
                    mode='optimize'
                )

                f = O_mass * (1 + 5 * torch.tanh(C_box_pl) + 0.1 * C_box_pl) * (1 + 5 * torch.tanh(C_bb) + 0.1 * C_bb)
                
                # Check all 5 constraints for feasibility
                is_feasible = (C_wx_tol <= 0) & (C_di_tol <= 0) & (C_lift_tol <= 0) & (C_bb <= 0) & (C_box_pl <= 0)
                
                if is_feasible:
                    self.n_feas += 1
                    self.best_feasible_f = min(self.best_feasible_f, f.item())
                    
                    # Add to feasible solutions list (chronologically ordered)
                    feasible_solution = {
                        'iteration': self.it,
                        'objective_value': f.item(),
                        'x_tensor': x.detach().clone(),
                        'pl_w1': pl_w1.detach().clone(),
                        'pl_w2': pl_w2.detach().clone(),
                        'l1_opt': l1_opt.detach().clone(),
                        'l2_opt': l2_opt.detach().clone(),
                        'O_mass': O_mass.detach().clone(),
                        'O_drag': O_drag.detach().clone(),
                        'C_lift': C_lift.detach().clone(),
                        'C_box_pl': C_box_pl.detach().clone(),
                        'C_bb': C_bb.detach().clone(),
                        'C_wx': C_wx.detach().clone(),
                        'C_di': C_di.detach().clone(),
                        'C_lift_tol': C_lift_tol.detach().clone(),
                        'C_wx_tol': C_wx_tol.detach().clone(),
                        'C_di_tol': C_di_tol.detach().clone()
                    }
                    
                    self.feasible_solutions.append(feasible_solution)
                    
                    # Keep only the 200 most recent feasible solutions
                    if len(self.feasible_solutions) > self.max_feasible_solutions:
                        self.feasible_solutions = self.feasible_solutions[-self.max_feasible_solutions:]

                self.best_objective_value = min(self.best_objective_value, f.item())
                
                wandb.log({
                    "objective_value": f.item(),
                    "n_feasible_samples": self.n_feas,
                    "n_converged_inner_gd": self.n_converged_inner_gd,
                    "best_feasible_f": self.best_feasible_f,
                    "best_objective_value": self.best_objective_value,
                    "n_feasible_solutions_stored": len(self.feasible_solutions),
                }, step=self.it)

                return f.item()

            except Exception:

                print("Error in forward evaluation: ", traceback.format_exc())
                return np.inf

    inner_gd_params = {
        'max_steps': 60,
        'lr_pos': 0.05,
        'lr_dihedral': 5.0,
        'tol': 1e-4,
        'lr_lift': 75000
    }

    forward_with_inner_gd = ForwardGD(inner_gd_params)

    turbo_m = TurboM(
        f=forward_with_inner_gd,  # Handle to objective function
        lb=forward_with_inner_gd.lb,  # Numpy array specifying lower bounds
        ub=forward_with_inner_gd.ub,  # Numpy array specifying upper bounds
        n_init=args.n_init,  # Number of initial bounds from an Symmetric Latin hypercube design
        max_evals=args.epochs,  # Maximum number of evaluations
        n_trust_regions=args.m,  # Number of trust regions
        batch_size=10,  # How large batch size TuRBO uses
        verbose=True,  # Print information from each batch
        use_ard=True,  # Set to true if you want to use ARD for the GP kernel
        max_cholesky_size=2000,  # When we switch from Cholesky to Lanczos
        n_training_steps=50,  # Number of steps of ADAM to learn the hypers
        min_cuda=1024,  # Run on the CPU for small datasets
        device=device,  # "cpu" or "cuda"
        dtype="float64",  # float64 or float32
    )


    # --------------------------
    # Run Optimization
    # --------------------------

    turbo_m.optimize()

    # --------------------------
    # Extract Best Value
    # --------------------------

    X = turbo_m.X  # Evaluated points
    fX = turbo_m.fX  # Observed values
    ind_best = np.argmin(fX)
    f_best, x_best = fX[ind_best], X[ind_best, :]


    X_hist = turbo_m.X
    f_hist = turbo_m.fX

    # same inner GD on the best point (no long polish), then save
    x_best_torch = torch.from_numpy(x_best).to(device, dtype).view(1, -1)
    z_w1, z_w2, z_F, z_I, l1_req, l2_req, pl_I = forward_with_inner_gd._split(x_best_torch)

    pl_w1, pl_w2, l1r, l2r, fig_final, _ = inner_grad_desc_solver(
        1,
        z_w1.to(torch.float32), z_w2.to(torch.float32), z_F.to(torch.float32), z_I.to(torch.float32),
        forward_with_inner_gd.cargo_mass, forward_with_inner_gd.V, forward_with_inner_gd.alt,
        forward_with_inner_gd.volume_requirements_const,
        l1_req.to(torch.float32), l2_req.to(torch.float32), pl_I.to(torch.float32),
        forward_with_inner_gd.wing_generator, forward_with_inner_gd.fuselage_VAE, forward_with_inner_gd.internals_generator,
        forward_with_inner_gd.fus_std, forward_with_inner_gd.fus_mean,
        forward_with_inner_gd.airfoil_batch_generator, forward_with_inner_gd.airfoil_data_mean_batch,
        forward_with_inner_gd.airfoil_data_std_batch, forward_with_inner_gd.cz_batch,
        max_steps=inner_gd_params['max_steps'], lr_pos=inner_gd_params['lr_pos'], lr_dihedral=inner_gd_params['lr_dihedral'], tol=inner_gd_params['tol'],
        wing2_lift_fixed=args.wing2_lift_fixed, lr_lift=inner_gd_params['lr_lift'],
    )
    if fig_final:
        wandb.log({"inner_loop_convergence/final_best": wandb.Image(fig_final)}, step=args.epochs); plt.close(fig_final)

    x_dict = {
        'z_w1': z_w1.detach(), 'z_w2': z_w2.detach(), 'z_F': z_F.detach(), 'z_I': z_I.detach(),
        'pl_I': pl_I.detach(),
        'pl_w1': pl_w1.detach(), 'pl_w2': pl_w2.detach(),
        'l1_req': l1r.detach(), 'l2_req': l2r.detach()
    }

    # Get feasible solutions in ALM format
    feasible_solutions_batch = forward_with_inner_gd.get_feasible_solutions_batch()
    
    save_dict = {
        'optim_vars': x_dict,
        'requirements': {
            'alt': float(alt_const),
            'cargo_mass': float(cargo_mass_const),
            'cargo_vols': forward_with_inner_gd.volume_requirements_const.detach().cpu().numpy().squeeze(0),
            'V': float(V_const),
        },
        'param_bounds': bounds_2xd.detach().cpu().numpy(),
        'train_x': X_hist, 'train_y': f_hist,
        'hyperparams': {'q': args.q, 'm': args.m, 'epochs': args.epochs, 'n_init': args.n_init, 'method': 'TuRBO-m'},
    }
    
    # Add feasible solutions if any were found
    if feasible_solutions_batch is not None:
        save_dict['feasible_solutions'] = feasible_solutions_batch
        n_feasible = len(forward_with_inner_gd.feasible_solutions)
        print(f"Stored {n_feasible} feasible solutions")
        
        # Log summary to wandb
        wandb.log({
            "final_n_feasible_solutions": n_feasible,
            "feasible_solutions_found": True
        })
    else:
        print("No feasible solutions found during optimization")
        wandb.log({
            "final_n_feasible_solutions": 0,
            "feasible_solutions_found": False
        })
    return save_dict


if __name__ == "__main__":
    save_dict = optimize_turbo()
    save_path = save_results(save_dict, method='bayesopt-turbo-m', epochs=args.epochs, save_dir=wandb.run.dir)
    artifact = wandb.Artifact(f'run_{wandb.run.id}_results', type='results'); artifact.add_file(save_path)
    wandb.log_artifact(artifact); wandb.finish()
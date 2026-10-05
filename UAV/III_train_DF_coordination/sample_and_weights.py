import torch
import os
import sys
import numpy as np
import random


from UAV.utils.lh_sampler import LatinHypercubeSampler
from UAV.utils.set_seed import set_seed
from UAV.opti_params import internals_n_boxes
from UAV.subsystems.internals_model.autoregressive_generator import volume_limits as internals_box_volume_lims
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims

n_constraints = 5      # C_lift, C_wx, C_di, C_box_pl, C_bb  --> hardcoded for now

class SamplerAndWeights():

    def __init__(self, sample_mode, weights_mode, batchsize, device, zj_dim, wandb_config, coordination_latent_scale=3.5, legacy_cargo_mass=False):

        assert wandb_config is not None, "wandb_config is required."

        assert sample_mode in ['latin_hypercube', 'random_uniform', 'random_normal'], f"Invalid sample mode {sample_mode}"
        assert weights_mode in ['manual', 'manual_constant', 'pooled_ALM', 'hypercube_ALM'], f"Invalid weights mode {weights_mode}"

        assert (sample_mode == 'latin_hypercube') if (weights_mode == 'hypercube_ALM') else True, "Only latin hypercube sampling is supported for hypercube_ALM weights mode"

        self.sample_mode = sample_mode
        self.weights_mode = weights_mode

        self.batchsize = batchsize
        self.zj_dim = zj_dim
        self.device = device
        self.coordination_latent_scale = coordination_latent_scale
        self.wandb_config = wandb_config

        self.ones = torch.ones(self.batchsize, device=self.device)       # [batchsize]

        self.training_condition = self.wandb_config['training_condition']
        self.cargo_mass_const = self.wandb_config['cargo_mass_const']
        self.volume_requirements_const = torch.tensor(self.wandb_config['volume_requirements_const'], device=self.device, dtype=torch.float32) if self.wandb_config['volume_requirements_const'] is not None else None

        # legacy runs used [10,200]
        self.cargo_mass_lim = [10, 200] if legacy_cargo_mass else [50, 200]
        self.V_const = self.wandb_config['V_const']
        self.alt_const = self.wandb_config['alt_const']

        # ------------------------------------------------------------
        #  Pre-load fixed wandb parameters once during initialization
        # ------------------------------------------------------------

        if self.weights_mode == 'manual' or self.weights_mode == 'manual_constant':
            self.λ_DPP = self.wandb_config["λ_DPP"]
            self.λ_wing_DPP = self.wandb_config["λ_wing_DPP"]
            self.λ_fuselage_DPP = self.wandb_config["λ_fuselage_DPP"]
            self.λ_mi = self.wandb_config["λ_mi"]
            self.λ_performance = self.wandb_config["λ_performance"]
            self.λ_adequate_lift = self.wandb_config["λ_adequate_lift"]

            self.fixed_wandb_weights = {
                # DPP & MI scores are scalars --> Weights are scalars!
                "DPP": self.λ_DPP,                               # [1]
                "wing_DPP": self.λ_wing_DPP,                     # [1]
                "fuselage_DPP": self.λ_fuselage_DPP,             # [1]
                "mi": self.λ_mi,                                 # [1]
                "lift": self.λ_adequate_lift * self.ones,        # [batchsize]
                "performance": self.λ_performance * self.ones,   # [batchsize]
            }

        elif self.weights_mode == 'pooled_ALM' or self.weights_mode == 'hypercube_ALM':
            
            # ALM Hyperparameters
            self.alpha = self.wandb_config['alm/alpha']
            self.gamma = self.wandb_config['alm/gamma']
            self.eps = self.wandb_config['alm/eps']
            self.warmup_epochs = self.wandb_config['alm/warmup_epochs']

            # Fixed weights (not updated by ALM) must still be set manually
            self.λ_DPP = self.wandb_config["λ_DPP"]
            self.λ_wing_DPP = self.wandb_config["λ_wing_DPP"]
            self.λ_fuselage_DPP = self.wandb_config["λ_fuselage_DPP"]
            self.λ_mi = self.wandb_config["λ_mi"]
            self.λ_performance = self.wandb_config["λ_performance"]
            self.λ_adequate_lift = self.wandb_config["λ_adequate_lift"]

            # Following loss components are not constraints and thus unaffected by ALM --> keep fixed
            self.fixed_wandb_weights = {
                "DPP": self.λ_DPP,                               # [1]
                "wing_DPP": self.λ_wing_DPP,                     # [1]
                "fuselage_DPP": self.λ_fuselage_DPP,             # [1]
                "mi": self.λ_mi,                                 # [1]
                "performance": self.λ_performance * self.ones,   # [batchsize]
            }

            # Initialize Lagrange Dual Ascent State Variables
            self.v = torch.zeros(self.batchsize, n_constraints, device=self.device)
            self.mu = torch.ones(self.batchsize, n_constraints, device=self.device) * 1e-1
            self.lambdas = torch.zeros(self.batchsize, n_constraints, device=self.device)

        else:
            raise ValueError("Invalid weights mode.")


        # ------------------------------------------------------------
        # Initialize Latin Hypercube Sampler if applicable --> depending on training conditions fixed / variable --> more dimensions needed
        # ------------------------------------------------------------

        if self.sample_mode == 'latin_hypercube' and self.training_condition == 'fixed':
            
            borders = torch.tensor([[-self.coordination_latent_scale, self.coordination_latent_scale]]).repeat(self.zj_dim, 1)
            
            self.latinhypercubesampler = LatinHypercubeSampler(batchsize=self.batchsize, dim=self.zj_dim, borders=borders, device=self.device)
        

        elif self.sample_mode == 'latin_hypercube' and self.training_condition == 'fixed_except_boxes':

            latent_borders = torch.tensor([[-self.coordination_latent_scale, self.coordination_latent_scale]]).repeat(self.zj_dim, 1)
            mass_borders = torch.tensor([[self.cargo_mass_lim[0], self.cargo_mass_lim[1]]])
            volume_borders = torch.tensor([[internals_box_volume_lims[0], internals_box_volume_lims[1]]]).repeat(3, 1)
            # Stack rows: result shape (zj_dim + 1 + 3, 2)
            borders = torch.cat([latent_borders, mass_borders, volume_borders], dim=0)
            
            self.latinhypercubesampler = LatinHypercubeSampler(batchsize=self.batchsize, dim=self.zj_dim + 1 + 3, borders=borders, device=self.device)

            # integer bin-id grid (0..sub-1 for each axis), same lexicographic order as meshgrid
            axes = [torch.arange(self.latinhypercubesampler.sub, device=self.device) for _ in range(self.latinhypercubesampler.dim)]
            idx_grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(self.batchsize, self.latinhypercubesampler.dim) # [batchsize, dim]

            mass_axis = self.zj_dim
            vol_axes = torch.arange(self.zj_dim + 1, self.zj_dim + 1 + 3, device=self.device) # 3 box-volume dims

            mass_min = (idx_grid[:, mass_axis] == 0)
            mass_max = (idx_grid[:, mass_axis] == self.latinhypercubesampler.sub - 1)
            vol_min = (idx_grid[:, vol_axes] == 0).all(dim=1)
            vol_max = (idx_grid[:, vol_axes] == self.latinhypercubesampler.sub - 1).all(dim=1)

            self.idx_minmass_minvol = torch.where(mass_min & vol_min)[0]
            self.idx_minmass_maxvol = torch.where(mass_min & vol_max)[0]
            self.idx_maxmass_minvol = torch.where(mass_max & vol_min)[0]
            self.idx_maxmass_maxvol = torch.where(mass_max & vol_max)[0]

        elif self.sample_mode == 'latin_hypercube' and self.training_condition == 'full_range':
            
            latent_borders = torch.tensor([[-self.coordination_latent_scale, self.coordination_latent_scale]]).repeat(self.zj_dim, 1)
            mass_borders = torch.tensor([[self.cargo_mass_lim[0], self.cargo_mass_lim[1]]])
            volume_borders = torch.tensor([[internals_box_volume_lims[0], internals_box_volume_lims[1]]]).repeat(3, 1)
            V_borders = torch.tensor([[V_lims[0], V_lims[1]]])
            alt_borders = torch.tensor([[alt_lims[0], alt_lims[1]]])
            # Stack rows: result shape (zj_dim + 1 + 3 + 1 + 1, 2)
            borders = torch.cat([latent_borders, mass_borders, volume_borders, V_borders, alt_borders], dim=0)
            
            self.latinhypercubesampler = LatinHypercubeSampler(batchsize=self.batchsize, dim=self.zj_dim + 1 + 3 + 1 + 1, borders=borders, device=self.device)

            # integer bin-id grid (0..sub-1 for each axis), same lexicographic order as meshgrid
            axes = [torch.arange(self.latinhypercubesampler.sub, device=self.device) for _ in range(self.latinhypercubesampler.dim)]
            idx_grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(self.batchsize, self.latinhypercubesampler.dim) # [batchsize, dim]

            mass_axis = self.zj_dim
            vol_axes = torch.arange(self.zj_dim + 1, self.zj_dim + 1 + 3, device=self.device) # 3 box-volume dims

            mass_min = (idx_grid[:, mass_axis] == 0)
            mass_max = (idx_grid[:, mass_axis] == self.latinhypercubesampler.sub - 1)
            vol_min = (idx_grid[:, vol_axes] == 0).all(dim=1)
            vol_max = (idx_grid[:, vol_axes] == self.latinhypercubesampler.sub - 1).all(dim=1)

            self.idx_minmass_minvol = torch.where(mass_min & vol_min)[0]
            self.idx_minmass_maxvol = torch.where(mass_min & vol_max)[0]
            self.idx_maxmass_minvol = torch.where(mass_max & vol_min)[0]
            self.idx_maxmass_maxvol = torch.where(mass_max & vol_max)[0]


    def getSample(self, epoch, seed):

        # returns a sample of joint latent codes for forward pass
        # Use a local generator seeded from (seed, epoch) to avoid resetting global RNG each epoch
        
        gen_seed = (seed + 1) * (epoch + 1)
        local_gen = torch.Generator(device=self.device).manual_seed(gen_seed)

        if self.sample_mode == 'latin_hypercube' and self.training_condition == 'fixed':
            
            z_joint = self.latinhypercubesampler.getSample(epoch, seed)
            
            return z_joint, torch.full((self.batchsize,), self.cargo_mass_const, device=self.device), self.volume_requirements_const.unsqueeze(0).expand(self.batchsize, -1), torch.full((self.batchsize,), self.V_const, device=self.device), torch.full((self.batchsize,), self.alt_const, device=self.device)

        elif self.sample_mode == 'latin_hypercube' and self.training_condition == 'fixed_except_boxes':
            
            samples = self.latinhypercubesampler.getSample(epoch, seed)
            z_joint = samples[:, :self.zj_dim]
            cargo_mass = samples[:, self.zj_dim:self.zj_dim+1]
            volume_requirements = samples[:, self.zj_dim+1:self.zj_dim+1+3]

            # Ensure scalar conditions are 1D [batch] for model forward which unsqueezes internally
            return z_joint, cargo_mass.squeeze(1), volume_requirements, torch.full((self.batchsize,), self.V_const, device=self.device), torch.full((self.batchsize,), self.alt_const, device=self.device)

        elif self.sample_mode == 'latin_hypercube' and self.training_condition == 'full_range':
            
            samples = self.latinhypercubesampler.getSample(epoch, seed)
            z_joint = samples[:, :self.zj_dim]
            cargo_mass = samples[:, self.zj_dim:self.zj_dim+1]
            volume_requirements = samples[:, self.zj_dim+1:self.zj_dim+1+3]
            V = samples[:, self.zj_dim+1+3:self.zj_dim+1+3+1]
            alt = samples[:, self.zj_dim+1+3+1:self.zj_dim+1+3+1+1]

            # Ensure scalar conditions are 1D [batch] for model forward which unsqueezes internally
            return z_joint, cargo_mass.squeeze(1), volume_requirements, V.squeeze(1), alt.squeeze(1)

        
        elif self.sample_mode == 'random_uniform' and self.training_condition == 'fixed':
            
            z_joint = (torch.rand(self.batchsize, self.zj_dim, generator=local_gen, device=self.device) * 2 - 1) * self.coordination_latent_scale

            return z_joint, torch.full((self.batchsize,), self.cargo_mass_const, device=self.device), self.volume_requirements_const.unsqueeze(0).expand(self.batchsize, -1), torch.full((self.batchsize,), self.V_const, device=self.device), torch.full((self.batchsize,), self.alt_const, device=self.device)
    
        elif self.sample_mode == 'random_uniform' and self.training_condition == 'fixed_except_boxes':
            
            z_joint = (torch.rand(self.batchsize, self.zj_dim, generator=local_gen, device=self.device) * 2 - 1) * self.coordination_latent_scale
            cargo_mass = torch.distributions.Uniform(self.cargo_mass_lim[0], self.cargo_mass_lim[1]).sample((self.batchsize,)).to(self.device)
            volume_requirements = torch.distributions.Uniform(internals_box_volume_lims[0], internals_box_volume_lims[1]).sample((self.batchsize,internals_n_boxes)).to(self.device)

            return z_joint, cargo_mass, volume_requirements, torch.full((self.batchsize,), self.V_const, device=self.device), torch.full((self.batchsize,), self.alt_const, device=self.device)

        elif self.sample_mode == 'random_normal' and self.training_condition == 'fixed':
            
            z_joint = torch.randn(self.batchsize, self.zj_dim, generator=local_gen, device=self.device) * self.coordination_latent_scale / 3.5        # if latent scale is 3.5, this is roughly equivalent to N(0,1)

            return z_joint, torch.full((self.batchsize,), self.cargo_mass_const, device=self.device), self.volume_requirements_const.unsqueeze(0).expand(self.batchsize, -1), torch.full((self.batchsize,), self.V_const, device=self.device), torch.full((self.batchsize,), self.alt_const, device=self.device)


        elif self.sample_mode == 'random_normal' and self.training_condition == 'fixed_except_boxes':

            z_joint = torch.randn(self.batchsize, self.zj_dim, generator=local_gen, device=self.device) * self.coordination_latent_scale / 3.5        # if latent scale is 3.5, this is roughly equivalent to N(0,1)
            cargo_mass = torch.distributions.Uniform(self.cargo_mass_lim[0], self.cargo_mass_lim[1]).sample((self.batchsize,)).to(self.device)
            volume_requirements = torch.distributions.Uniform(internals_box_volume_lims[0], internals_box_volume_lims[1]).sample((self.batchsize,internals_n_boxes)).to(self.device)

            return z_joint, cargo_mass, volume_requirements, torch.full((self.batchsize,), self.V_const, device=self.device), torch.full((self.batchsize,), self.alt_const, device=self.device)

        else:
            raise ValueError(f"Invalid sample mode {self.sample_mode} and training condition {self.training_condition} combination. Full range training conditions not implemented for this sampler.")
    

    def getManualWeights(self, epoch):

        if self.weights_mode == 'manual':

            if epoch < 1000:
                λ = {
                    "bb": 0.2 * self.ones,                    # [batchsize]
                    "wx": 0.2 * self.ones,                    # [batchsize]
                    "di": 2 * self.ones,                     # [batchsize]
                    "box_pl": 0.2 * self.ones                  # [batchsize]
                }

            elif epoch < 2000:
                t = (epoch - 1000) / 1000
                λ = {
                    "bb": (4.8 * t + 0.2) * self.ones,       # [batchsize]
                    "wx": (19.8 * t + 0.2) * self.ones,       # [batchsize]
                    "di": (18 * t + 2) * self.ones,         # [batchsize]
                    "box_pl": (19.8 * t + 0.2) * self.ones      # [batchsize]
                }

            else:
                λ = {
                    "bb": 5 * self.ones,                     # [batchsize]
                    "wx": 20 * self.ones,                     # [batchsize]
                    "di": 20 * self.ones,                     # [batchsize]
                    "box_pl": 20 * self.ones                  # [batchsize]
                }

            # Add pre-loaded fixed wandb weights
            if self.fixed_wandb_weights is not None:
                λ.update(self.fixed_wandb_weights)

            return λ

        elif self.weights_mode == 'manual_constant':
            # For manual_constant mode, we need to initialize these weights from wandb config
            # These should be added to the wandb config in train.py
            self.λ_bb = self.wandb_config.get("λ_bb", 5.0)  # Default values if not in config
            self.λ_wx = self.wandb_config.get("λ_wx", 20.0)
            self.λ_di = self.wandb_config.get("λ_di", 20.0)
            self.λ_box_pl = self.wandb_config.get("λ_box_pl", 20.0)

            λ = {
                "bb": self.λ_bb * self.ones,
                "wx": self.λ_wx * self.ones,
                "di": self.λ_di * self.ones,
                "box_pl": self.λ_box_pl * self.ones,
                "lift": self.λ_adequate_lift * self.ones
            }
            
            # Add fixed weights from wandb config
            λ.update(self.fixed_wandb_weights)

            return λ
        
        

    def getALMWeights(self, epoch, seed, C_lift_tol, C_wx_tol, C_di_tol, C_box_pl, C_bb):

        C_stacked = torch.stack([C_lift_tol, C_wx_tol, C_di_tol, C_box_pl, C_bb], dim=1)           # [batchsize, 5]

        assert C_stacked.shape == (self.batchsize, n_constraints), "C_stacked must be shape [batchsize, n_constraints]"

        if self.weights_mode == 'pooled_ALM':

            # pool constraint violations into means across batch dimension --> repeat across batchsize, thus compatible with non-pooled ALM code
            c = C_stacked.detach().mean(dim=0, keepdim=True).expand_as(C_stacked)     # [batchsize, n_constraints]
        
        elif self.weights_mode == 'hypercube_ALM':

            # each hypercube volume (of which there are [batchsize]) and each constraint have their own multipliers
            c = C_stacked.detach()                                                # [batchsize, n_constraints]
        
        # Cap constraint violations to prevent exploding constraint weights initially. 5 * tanh(c / 5) behaves ~ like c for c < 1.
        c_cap = self.wandb_config['alm/c_cap']
        c = c_cap * torch.tanh(c / c_cap)
        
        c2 = c.pow(2)                                                             # [batchsize, n_constraints]
        
        # ------------------------------------------------------------
        # Adaptive Augmented Lagrangian Method Update Routine
        # ------------------------------------------------------------

        v_new = self.alpha * self.v + (1-self.alpha) * c2

        s = min(1, epoch / self.warmup_epochs)         # Warmup ramp
        
        mu_increment = self.gamma * s * torch.abs(c) / (torch.sqrt(v_new) + self.eps)

        mu_new = self.mu + mu_increment.clamp(min=0.0)      # [batchsize, n_constraints]

        new_lambdas = self.lambdas + mu_new * c             # [batchsize, n_constraints]
        new_lambdas = new_lambdas.clamp(min=0.0)            # ensure non-negativity


        # Write state variables back to class
        self.v = v_new
        self.mu = mu_new
        self.lambdas = new_lambdas


        λ = {
            "lift": new_lambdas[:, 0],              # [batchsize]
            "wx": new_lambdas[:, 1],                # [batchsize]
            "di": new_lambdas[:, 2],                # [batchsize]
            "box_pl": new_lambdas[:, 3],            # [batchsize]
            "bb": new_lambdas[:, 4],                # [batchsize]
        }
        
        # Add pre-loaded fixed wandb weights
        if self.fixed_wandb_weights is not None:
            λ.update(self.fixed_wandb_weights)

        return λ
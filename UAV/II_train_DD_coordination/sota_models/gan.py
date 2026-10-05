
import torch
import torch.nn as nn
from .base import BaseConditionalGAN
from torch.nn import BCEWithLogitsLoss

from geomloss import SamplesLoss

import os 
import sys

# Add project root to path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.forward.forward import get_DPP_loss as DPPLoss
from UAV.subsystems.airfoil_model.models import sinkhorn as sk


# ------------------------------------------------------------------------------------------------
#                 DO-GAN (implementation based on https://arxiv.org/html/2306.15166v2)
# ------------------------------------------------------------------------------------------------

do_gan_config = {
        "latent_dim": 4,                    # latent dimension for the generator
        "condition_dim": 1 + 1 + 1 + 3,     # alt, velocity, cargo mass, cargo volumes 1-3
        "data_dim": 23,                     # 23 variables in the data
        "latent_scale": 3.5,                # in uniform case, use this to scale the noise
        "d_logits_dim": 1,                  # number of discriminator outputs
        "hidden_dim": 512,                  # hidden dimension for the generator and discriminator
        "hidden_layers_G": 12,              # number of hidden layers for the generator
        "hidden_layers_D": 12,              # number of hidden layers for the discriminator (increased to match generator capacity)
        "lr_D": 9.20e-5,                    # learning rate for the discriminator (same as MDD-GAN)
        "lr_G": 5.50e-5,                    # learning rate for the generator (same as MDD-GAN)
        "epochs": 500,                      # number of epochs
        "negative_data_required": True,     # whether to use negative data
        "λ_div": 0.05,                      # weight for the DPP loss (avoids mode collapse)
        "batch_size": 1024,                 # batch size
        "noise_mode": "uniform",            # noise mode for the generator (uniform or gaussian)
        "noise_scale": 1.00e-2,             # noise scale for data augmentation (same as MDD-GAN)
        "sample_batch_size_factor": 8,      # batch size factor for sampling (same as MDD-GAN)
        "architecture": "deep-mlp",
        "n_resblocks": 6,
        "resblock_width_multiplier": 2,
    }

class DO_GAN():

    def __init__(self, device, config = None):

        # Hyperparameters

        self.device = device
        self.config = config

        self.basemodel = BaseConditionalGAN(self.config["latent_dim"], self.config["data_dim"], self.config["condition_dim"], self.config["d_logits_dim"], 
                                      self.config["hidden_dim"], self.config["hidden_layers_G"], self.config["hidden_layers_D"],
                                      self.config["lr_D"], self.config["lr_G"], 
                                      noise_mode = self.config["noise_mode"], latent_scale = self.config["latent_scale"],
                                      device = self.device,
                                      architecture=self.config.get("architecture", "deep-mlp"),
                                      n_resblocks=self.config.get("n_resblocks"),
                                      resblock_width_multiplier=self.config.get("resblock_width_multiplier"))
        
        # Discriminator outputs raw logits; use BCEWithLogitsLoss
        self.criterion = BCEWithLogitsLoss()


    def step(self, batch_data, mode, epoch=None):

        loss_log = {}   # dictionary to log loss values

        # Step 1: Discriminator
        self.basemodel.optimizer_D.zero_grad()
        D_output_pos, D_output_neg, D_output_fake = self.basemodel.forward_for_D(batch_data, negative_required = self.config["negative_data_required"])

        real_labels = torch.ones_like(D_output_pos, device=self.device)
        L_D_real = self.criterion(D_output_pos, real_labels)
        
        neg_labels = torch.zeros_like(D_output_neg, device=self.device)
        L_D_neg = self.criterion(D_output_neg, neg_labels)

        fake_labels_d = torch.zeros_like(D_output_fake, device=self.device)
        L_D_fake = self.criterion(D_output_fake, fake_labels_d)

        L_D_total = L_D_real + L_D_neg + L_D_fake

        loss_log.update({
            "L_D_real": L_D_real.detach().item(),
            "L_D_neg": L_D_neg.detach().item(),
            "L_D_fake": L_D_fake.detach().item(),
            "L_D_total": L_D_total.detach().item(),
        })

        if mode == 'train':
            L_D_total.backward()
            self.basemodel.optimizer_D.step()

        # Step 2: Generator
        for p in self.basemodel.discriminator.parameters():
            p.requires_grad_(False)
        self.basemodel.optimizer_G.zero_grad()
        D_output_fake, fake_G_samples = self.basemodel.forward_for_G(batch_data)

        fake_labels_g = torch.ones_like(D_output_fake, device=self.device)
        L_G = self.criterion(D_output_fake, fake_labels_g)
        L_div = DPPLoss(fake_G_samples, sigma = 0.5, eps = 1e-2)

        L_G_total = L_G + self.config["λ_div"] * L_div

        loss_log.update({
            "L_G": L_G.detach().item(),
            "L_div": L_div.detach().item(),
            "L_G_total": L_G_total.detach().item(),
        })

        if mode == 'train':     
            L_G_total.backward()
            self.basemodel.optimizer_G.step()

        for p in self.basemodel.discriminator.parameters():
            p.requires_grad_(True)

        return loss_log
    

    def inference(self, z: torch.Tensor, cond: torch.Tensor):
        
        with torch.no_grad():
            return self.basemodel.G_inference(z, cond)

# ------------------------------------------------------------------------------------------------
#             MDD-GAN (implementation based on https://arxiv.org/html/2306.15166v2)
# ------------------------------------------------------------------------------------------------

mdd_gan_config = {
        "latent_dim": 4,                    # latent dimension for the generator
        "condition_dim": 1 + 1 + 1 + 3,     # alt, velocity, cargo mass, cargo volumes 1-3
        "data_dim": 23,                     # 23 variables in the data
        "latent_scale": 3.5,                # in uniform case, use this to scale the noise
        "d_logits_dim": 3,                  # number of discriminator outputs (3 classes: fake, real valid, real invalid)
        "hidden_dim": 512,                   # hidden dimension for the generator and discriminator
        "hidden_layers_G": 12,               # number of hidden layers for the generator
        "hidden_layers_D": 12,               # number of hidden layers for the discriminator (increased to match generator capacity)
        "lr_D": 9.20e-5,                    # learning rate for the discriminator
        "lr_G": 5.50e-5,                    # learning rate for the generator
        "epochs": 500,                      # number of epochs
        "negative_data_required": True,     # whether to use negative data
        "λ_div": 0.05,                      # weight for the DPP loss (avoids mode collapse)
        "batch_size": 1024,                 # batch size
        "noise_mode": "uniform",            # noise mode for the generator (uniform or gaussian)
        "noise_scale": 1.00e-2,             # noise scale for data augmentation
        "sample_batch_size_factor": 8,      # batch size factor for sampling
        "architecture": "deep-mlp",
        "n_resblocks": 6,
        "resblock_width_multiplier": 2,
    }


class MDD_GAN():

    def __init__(self, device, config = None):

        # Hyperparameters
        self.device = device
        self.config = config
        

        self.basemodel = BaseConditionalGAN(self.config["latent_dim"], self.config["data_dim"], self.config["condition_dim"], self.config["d_logits_dim"], 
                                      self.config["hidden_dim"], self.config["hidden_layers_G"], self.config["hidden_layers_D"],
                                      self.config["lr_D"], self.config["lr_G"], 
                                      noise_mode = self.config["noise_mode"], latent_scale = self.config["latent_scale"],
                                      device = self.device,
                                      architecture=self.config.get("architecture", "deep-mlp"),
                                      n_resblocks=self.config.get("n_resblocks"),
                                      resblock_width_multiplier=self.config.get("resblock_width_multiplier"))
        
        # Discriminator outputs raw logits; use CrossEntropyLoss for multiclass
        self.criterion = nn.CrossEntropyLoss()

    def step(self, batch_data, mode, epoch=None):

        loss_log = {}   # dictionary to log loss values

        # Step 1: Discriminator
        self.basemodel.optimizer_D.zero_grad()
        D_output_pos, D_output_neg, D_output_fake = self.basemodel.forward_for_D(batch_data, negative_required = self.config["negative_data_required"])

        # Labels: 0 = fake, 1 = real valid, 2 = real invalid
        real_valid_labels = torch.ones(D_output_pos.shape[0], dtype=torch.long, device=self.device)
        L_D_real = self.criterion(D_output_pos, real_valid_labels)
        
        real_invalid_labels = 2 * torch.ones(D_output_neg.shape[0], dtype=torch.long, device=self.device)
        L_D_neg = self.criterion(D_output_neg, real_invalid_labels)

        fake_labels_d = torch.zeros(D_output_fake.shape[0], dtype=torch.long, device=self.device)
        L_D_fake = self.criterion(D_output_fake, fake_labels_d)

        L_D_total = L_D_real + L_D_neg + L_D_fake

        loss_log.update({
            "L_D_real": L_D_real.detach().item(),
            "L_D_neg": L_D_neg.detach().item(),
            "L_D_fake": L_D_fake.detach().item(),
            "L_D_total": L_D_total.detach().item(),
        })

        if mode == 'train':
            L_D_total.backward()
            self.basemodel.optimizer_D.step()

        # Step 2: Generator
        for p in self.basemodel.discriminator.parameters():
            p.requires_grad_(False)
        self.basemodel.optimizer_G.zero_grad()
        D_output_fake, fake_G_samples = self.basemodel.forward_for_G(batch_data)

        # Generator tries to make discriminator classify fake data as real valid (class 1)
        fake_labels_g = torch.ones(D_output_fake.shape[0], dtype=torch.long, device=self.device)
        L_G = self.criterion(D_output_fake, fake_labels_g)
        L_div = DPPLoss(fake_G_samples, sigma = 0.5, eps = 1e-2)

        L_G_total = L_G + self.config["λ_div"] * L_div

        loss_log.update({
            "L_G": L_G.detach().item(),
            "L_div": L_div.detach().item(),
            "L_G_total": L_G_total.detach().item(),
        })

        if mode == 'train':     
            L_G_total.backward()
            self.basemodel.optimizer_G.step()

        for p in self.basemodel.discriminator.parameters():
            p.requires_grad_(True)

        return loss_log
    

    def inference(self, z: torch.Tensor, cond: torch.Tensor):
        
        with torch.no_grad():
            return self.basemodel.G_inference(z, cond)
        



# ------------------------------------------------------------------------------------------------
#                                   OT + Conditional GAN
# ------------------------------------------------------------------------------------------------

ot_gan_config = {
        "latent_dim": 4,                    # latent dimension for the generator
        "condition_dim": 1 + 1 + 1 + 3,     # alt, velocity, cargo mass, cargo volumes 1-3
        "data_dim": 23,                     # 23 variables in the data
        "latent_scale": 3.5,                # in uniform case, use this to scale the noise
        "d_logits_dim": 1,                  # not used - kept for compatibility
        "hidden_dim": 512,                  # hidden dimension for the generator (discriminator not used)
        "hidden_layers_G": 12,              # number of hidden layers for the generator
        "hidden_layers_D": 12,              # not used - kept for compatibility
        "lr_D": 1e-10,                      # not used - kept for compatibility
        "lr_G": 1.20e-4,                    # learning rate for the generator
        "epochs": 500,                      # number of epochs
        "negative_data_required": False,    # only use positive data
        "eps_start": 0.1,                   # optimal transport blurring parameter --> "blurry" at start (stability)
        "eps_end": 0.02,                    # optimal transport blurring parameter --> sharp towards end (contrast constraint surface)
        "eps_annealing": "cosine",          # annealing mode for the optimal transport blurring parameter
        "batch_size": 1024,                 # batch size
        "noise_mode": "uniform",            # noise mode for the generator (uniform or gaussian)
        "ot_mode": "sinkhorn",              # optimal transport mode (sinkhorn)
        "noise_scale": 5.80e-2,             # noise scale for data augmentation
        "sample_batch_size_factor": 5,      # batch size factor for sampling
        "architecture": "deep-mlp",
        "n_resblocks": 6,
        "resblock_width_multiplier": 2,
    }

# OT_GAN wraps a BaseConditionalGAN but only trains its generator (Sinkhorn loss on positives).
# The discriminator is never updated.

class OT_GAN():

    def __init__(self, device, config = ot_gan_config):

        # Hyperparameters
        self.device = device
        self.config = config

        self.basemodel = BaseConditionalGAN(self.config["latent_dim"], self.config["data_dim"], self.config["condition_dim"], self.config["d_logits_dim"], 
                                      self.config["hidden_dim"], self.config["hidden_layers_G"], self.config["hidden_layers_D"],
                                      self.config["lr_D"], self.config["lr_G"], 
                                      noise_mode = self.config["noise_mode"], latent_scale = self.config["latent_scale"],
                                      device = self.device,
                                      architecture=self.config.get("architecture", "deep-mlp"),
                                      n_resblocks=self.config.get("n_resblocks"),
                                      resblock_width_multiplier=self.config.get("resblock_width_multiplier"))
        
        if self.config["eps_annealing"] == "cosine":
            # Cosine annealing: eps = eps_end + 0.5*(eps_start-eps_end)*(1+cos(pi*epoch/epochs))
            self.eps = self.config["eps_end"] + 0.5 * (self.config["eps_start"] - self.config["eps_end"]) * (1 + torch.cos(torch.arange(self.config["epochs"]) * torch.pi / self.config["epochs"]))
        elif self.config["eps_annealing"] == "linear":
            # Linear annealing: eps = eps_start + (eps_end - eps_start) * epoch / epochs
            self.eps = self.config["eps_start"] + (self.config["eps_end"] - self.config["eps_start"]) * torch.arange(self.config["epochs"]) / self.config["epochs"]
        elif self.config["eps_annealing"] == "constant":
            # Constant eps: eps = eps_start
            self.eps = self.config["eps_start"] * torch.ones(self.config["epochs"], device=self.device)

    def step(self, batch_data, mode, epoch):

        if epoch is not None:
            sk = SamplesLoss(self.config["ot_mode"], p=2, blur=float(self.eps[epoch]))       # Initialize sinkhorn loss with current blur every training epoch
        else:
            raise ValueError("Epoch must be provided for optimal transport loss")

        loss_log = {}   # dictionary to log loss values

        # Generator Update - Only Sinkhorn loss on positive data
        self.basemodel.optimizer_G.zero_grad()
        _, G_output = self.basemodel.forward_for_G(batch_data)        # G_output: generator output for random latent codes (noise)

        L_ot = sk(G_output, batch_data["pos_var"])

        L_G_total = L_ot

        loss_log.update({
            "L_ot": L_ot.detach().item(),
            "L_G_total": L_G_total.detach().item(),
        })

        if mode == 'train':     
            L_G_total.backward()
            self.basemodel.optimizer_G.step()

        return loss_log
    

    def inference(self, z: torch.Tensor, cond: torch.Tensor):
        
        with torch.no_grad():
            return self.basemodel.G_inference(z, cond)
        

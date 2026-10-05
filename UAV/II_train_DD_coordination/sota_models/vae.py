import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseConditionalVAE



simple_vae_config = {
        "latent_dim": 4,                    # latent dimension for the VAE
        "condition_dim": 1 + 1 + 1 + 3,     # alt, velocity, cargo mass, cargo volumes 1-3
        "data_dim": 23,                     # 23 variables in the data
        "hidden_dim": 512,                  # hidden dimension for the encoder / decoder
        "lr": 1e-4,                         # learning rate
        "kl_weight": 1,                     # weight for the KL divergence loss
        "batch_size": 1024,                 # batch size
        "epochs": 500,                      # number of epochs
        "noise_mode": "gaussian",           # not used for training, but needed for inference (generating new samples)
        "hidden_layers_enc": 8,
        "hidden_layers_dec": 8,
        "noise_scale": 3e-2,                # noise scale for data augmentation
        "sample_batch_size_factor": 4,      # batch size factor for sampling
        "architecture": "deep-mlp",
        "n_resblocks": 6,
        "resblock_width_multiplier": 2,
    }

class VAE():

    def __init__(self, device, config = None):

        # Hyperparameters

        self.device = device
        self.config = config


        self.basemodel = BaseConditionalVAE(
                                latent_dim     = self.config["latent_dim"],
                                data_dim       = self.config["data_dim"],
                                condition_dim  = self.config["condition_dim"],
                                hidden_dim     = self.config["hidden_dim"],
                                lr             = self.config["lr"],
                                device         = self.device,
                                hidden_layers_enc = self.config["hidden_layers_enc"],
                                hidden_layers_dec = self.config["hidden_layers_dec"],
                                architecture=self.config.get("architecture", "deep-mlp"),
                                n_resblocks=self.config.get("n_resblocks"),
                                resblock_width_multiplier=self.config.get("resblock_width_multiplier"),
                              )

    def step(self, batch_data, mode, epoch=None): 

        x = batch_data["pos_var"]
        c = batch_data["pos_cond"]

        self.basemodel.train() if mode == "train" else self.basemodel.eval()   # underlying model in training/eval mode 

        mu, logvar = self.basemodel.encode(x, c)         # encode data + condition into latent mean and log-variance
        z = self.basemodel.reparameterize(mu, logvar)    # reparameterize to get latent samples
        x_recon = self.basemodel.decode(z, c)            # decode latent samples into reconstructed data

        recon_per = F.mse_loss(x_recon, x, reduction="none").sum(dim=1)
        recon_loss = recon_per.mean()
        kl_per = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
        kl_loss = kl_per.mean()
        loss = recon_loss + self.config["kl_weight"] * kl_loss                 # total loss

        # Optimise
        self.basemodel.optimizer.zero_grad()
        loss.backward()
        self.basemodel.optimizer.step()

        return {
            "loss": loss.item(),
            "recon_loss": recon_loss.item(),
            "kl_loss": kl_loss.item(),
        }
        
    def inference(self, z: torch.Tensor, cond: torch.Tensor):

        self.basemodel.eval()

        with torch.no_grad():
            return self.basemodel.inference(z, cond)


cvae_config = {
        "latent_dim": 4,                    # latent dimension for the VAE
        "condition_dim": 1 + 1 + 1 + 3,     # alt, velocity, cargo mass, cargo volumes 1-3
        "data_dim": 23,                     # 23 variables in the data
        "hidden_dim": 512,                   # hidden dimension for the encoder / decoder
        "lr": 2.00e-4,                      # learning rate
        "kl_weight": 0.3,                   # weight for the KL divergence loss
        "batch_size": 1024,                 # batch size is smaller because we combine pos and neg
        "epochs": 500,                      # number of epochs
        "noise_mode": "gaussian",           # not used for training, but needed for inference (generating new samples)
        "negative_data_required": True,
        "hidden_layers_enc": 8,
        "hidden_layers_dec": 8,
        "noise_scale": 0.02,                # noise scale for data augmentation
        "sample_batch_size_factor": 5,      # batch size factor for sampling
        "architecture": "deep-mlp",
        "n_resblocks": 6,
        "resblock_width_multiplier": 2,
    }

class cVAE():

    def __init__(self, device, config = cvae_config, it=None):

        # Hyperparameters

        self.device = device
        self.config = config

        self.basemodel = BaseConditionalVAE(
                                latent_dim     = self.config["latent_dim"],
                                data_dim       = self.config["data_dim"],
                                condition_dim  = self.config["condition_dim"] + 1, # Add 1 for the pos/neg label
                                hidden_dim     = self.config["hidden_dim"],
                                lr             = self.config["lr"],
                                device         = self.device,
                                hidden_layers_enc = self.config["hidden_layers_enc"],
                                hidden_layers_dec = self.config["hidden_layers_dec"],
                                architecture=self.config.get("architecture", "deep-mlp"),
                                n_resblocks=self.config.get("n_resblocks"),
                                resblock_width_multiplier=self.config.get("resblock_width_multiplier"),
                              )

    def step(self, batch_data, mode, epoch=None): 

        x_pos = batch_data["pos_var"]
        c_pos = batch_data["pos_cond"]
        x_neg = batch_data["neg_var"]
        c_neg = batch_data["neg_cond"]

        # Create labels
        labels_pos = torch.ones(x_pos.shape[0], 1, device=self.device)
        labels_neg = torch.zeros(x_neg.shape[0], 1, device=self.device)

        # Concatenate labels to conditions
        c_pos_labeled = torch.cat([c_pos, labels_pos], dim=1)
        c_neg_labeled = torch.cat([c_neg, labels_neg], dim=1)

        # Mix data
        x = torch.cat([x_pos, x_neg], dim=0)
        c = torch.cat([c_pos_labeled, c_neg_labeled], dim=0)

        # Shuffle
        indices = torch.randperm(x.shape[0])
        x = x[indices]
        c = c[indices]

        self.basemodel.train() if mode == "train" else self.basemodel.eval()   # underlying model in training/eval mode 

        mu, logvar = self.basemodel.encode(x, c)         # encode data + condition into latent mean and log-variance
        z = self.basemodel.reparameterize(mu, logvar)    # reparameterize to get latent samples
        x_recon = self.basemodel.decode(z, c)            # decode latent samples into reconstructed data

        recon_per = F.mse_loss(x_recon, x, reduction="none").sum(dim=1)
        recon_loss = recon_per.mean()
        
        kl_per = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
        kl_loss = kl_per.mean()
        
        loss = recon_loss + self.config["kl_weight"] * kl_loss                 # total loss        

        if mode == "train":
            # Optimise
            self.basemodel.optimizer.zero_grad()
            loss.backward()
            self.basemodel.optimizer.step()

        return {
            "loss": loss.item(),
            "recon_loss": recon_loss.item(),
            "kl_loss": kl_loss.item(),
        }
        
    def inference(self, z: torch.Tensor, cond: torch.Tensor):

        self.basemodel.eval()

        with torch.no_grad():
            # Add positive label to condition
            labels = torch.ones(cond.shape[0], 1, device=self.device)
            cond = torch.cat([cond, labels], dim=1)
            return self.basemodel.inference(z, cond)




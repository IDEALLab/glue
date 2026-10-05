
import torch
import torch.nn as nn
import math
from .base import BaseConditionalDiffusionMLP
from torch.nn import MSELoss

from tqdm import tqdm


def _betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return torch.tensor(betas, dtype=torch.float32)

def update_ema(target_params, source_params, rate=0.99):
    # Update target parameters to be closer to those of source parameters using an exponential moving average.

    # param target_params: the target parameter sequence.
    # param source_params: the source parameter sequence.
    # param rate: the EMA rate (closer to 1 means slower).
    
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


diff_config = {
        "condition_dim": 1 + 1 + 1 + 3,     # alt, velocity, cargo mass, cargo volumes 1-3
        "data_dim": 23,                     # 23 variables in the data
        "hidden_dim": 512,                  # hidden dimension for the generator
        "lr": 4.5e-5,                       # learning rate for the generator (HPO optimized)
        "negative_data_required": False,    # whether to use negative data
        "batch_size": 1024,                 # batch size
        "epochs": 500,                      # number of epochs
        "time_emb_dim": 128,                # time embedding dimension
        "forward_mode": "DDPM",             # "DDPM" or "DDIM"
        "forward_steps": 1000,              # denoising (inference) steps
        "ema_rate": 0.999,
        "hidden_layers": 12,
        "noise_scale": 1.475e-1,            # noise scale for data augmentation (HPO optimized)
        "sample_batch_size_factor": 10,     # batch size factor for sampling (HPO optimized)
        "architecture": "wide-res",           # architecture type (HPO optimized)
        "n_resblocks": 6,                   # number of residual blocks (HPO optimized)
        "resblock_width_multiplier": 2,
    }

class DiffusionModel():

    def __init__(self, device, config = diff_config):

        # Hyperparameters

        self.device = device
        self.config = config

        assert self.config["time_emb_dim"] % 2 == 0, "Time embedding dimension must be even"

        self.basemodel = BaseConditionalDiffusionMLP(self.config["data_dim"], self.config["condition_dim"], 
                                                     self.config["hidden_dim"], self.config["time_emb_dim"], 
                                                     self.config["lr"], self.device, self.config["hidden_layers"],
                                                     architecture=self.config.get("architecture", "deep-mlp"),
                                                     n_resblocks=self.config.get("n_resblocks"),
                                                     resblock_width_multiplier=self.config.get("resblock_width_multiplier"))

        self.ema_params = [p.clone().detach() for p in self.basemodel.parameters()]

        self.criterion = MSELoss()

        # ---- precompute discrete betas/alphas/alphas_cumprod once ----
        T = self.config["forward_steps"]
        def alpha_bar_fn(t):
            s = 0.008
            return math.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2

        betas = _betas_for_alpha_bar(T, alpha_bar_fn).to(self.device)
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat((torch.tensor([1.0], device=self.device), alphas_cumprod[:-1]), dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod.clamp(min=1e-12) # numeric stability
        self.alphas_cumprod_prev = alphas_cumprod_prev

        # for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_variance = self.posterior_variance.clamp(min=1e-20) # numeric stability

        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1. - self.alphas_cumprod)


    # Helper Functions

    def get_alpha_bar_cosine(self, t):
        s = 0.008
        return (torch.cos((t + s) / (1 + s) * math.pi * 0.5)) ** 2

    def embed_time(self, t_idx: torch.Tensor):
        # t_idx: LongTensor (B,) with values in [0, T-1]

        assert t_idx.ndim == 1
        
        # Rescale to 1000 like guided-diffusion
        t_in = t_idx.float() * (1000.0 / self.config["forward_steps"]) 
        half = self.config["time_emb_dim"] // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=t_in.device) / half)
        args = t_in[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.config["time_emb_dim"] % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        
        return emb  # (B, time_emb_dim)


    # Training Steps

    def step(self, batch_data, mode="train", epoch=None):

        loss_log = {}

        x = batch_data["pos_var"]
        c = batch_data["pos_cond"]

        batchsize = x.shape[0]  
       
        self.basemodel.train() if mode == "train" else self.basemodel.eval()

        # True noise
        ε_true = torch.randn_like(x)

        # Sample integer timestep and use ᾱ lookup (discrete schedule)
        T = self.config["forward_steps"]
        t_idx = torch.randint(0, T, (batchsize,), device=self.device)
        alpha_bar_t = self.alphas_cumprod[t_idx]  # (B,)
        alpha_bar_t = alpha_bar_t.unsqueeze(1)
        t_emb = self.embed_time(t_idx)  # (B, time_emb_dim)

        # Noise the data (forward process)
        x_t = torch.sqrt(alpha_bar_t) * x + torch.sqrt(1.0 - alpha_bar_t) * ε_true

        # Get predicted noise
        ε_pred = self.basemodel(x_t, c, t_emb)
        
        # Calculate loss
        loss = self.criterion(ε_pred, ε_true)

        # Backpropagation
        if mode == "train":
            self.basemodel.optimizer.zero_grad()
            loss.backward()
            self.basemodel.optimizer.step()

            # Update EMA parameters
            update_ema(self.ema_params, self.basemodel.parameters(), self.config["ema_rate"])

        loss_log["diffusion_loss"] = loss.item()
        loss_log["eps_pred_mean"] = ε_pred.mean().item()
        loss_log["eps_pred_std"] = ε_pred.std().item()
        
        return loss_log


    # Inference (de-noising)

    def inference(self, cond: torch.Tensor, n_steps: int):

        self.basemodel.eval()

        # temporarily load EMA parameters
        original_params = [p.clone().detach() for p in self.basemodel.parameters()]
        for p_model, p_ema in zip(self.basemodel.parameters(), self.ema_params):
            p_model.data.copy_(p_ema)

        batch_size = cond.shape[0]

        # Use integer timestep indices that stride from T-1 -> 0
        T = self.config["forward_steps"]
        idx_seq = torch.linspace(T - 1, 0, steps=n_steps + 1, device=self.device).long()
        idx_seq = torch.unique_consecutive(idx_seq)

        # Start from pure Gaussian noise
        x_t = torch.randn(batch_size, self.config["data_dim"], device=self.device)

        # DDPM reverse process
        with torch.no_grad():
            for i in tqdm(range(len(idx_seq) - 1), ncols=100, desc="DDPM Inference..."):
                t = idx_seq[i]
                
                t_idx = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
                t_emb = self.embed_time(t_idx)
                eps_pred = self.basemodel(x_t, cond, t_emb)

                # get x0_hat
                sqrt_one_m_ab_t = torch.sqrt(1. - self.alphas_cumprod[t])
                sqrt_ab_t = torch.sqrt(self.alphas_cumprod[t])
                x0_hat = (x_t - sqrt_one_m_ab_t * eps_pred) / sqrt_ab_t
                
                x0_hat.clamp_(-1.5, 1.5)

                # get posterior mean from x0_hat and x_t
                posterior_mean = self.posterior_mean_coef1[t] * x0_hat + self.posterior_mean_coef2[t] * x_t

                # get x_{t-1}
                noise = torch.randn_like(x_t)
                posterior_variance = self.posterior_variance[t]
                sigma = torch.sqrt(posterior_variance)

                if t > 0:
                    x_t = posterior_mean + sigma * noise
                else:
                    x_t = posterior_mean # no noise on final step

        # restore original parameters
        for p_model, p_original in zip(self.basemodel.parameters(), original_params):
            p_model.data.copy_(p_original)

        # x_t is now the denoised sample at t=0
        return x_t


    def save_model(self, path):
        torch.save({
            'model_state_dict': self.basemodel.state_dict(),
            'ema_params': self.ema_params
        }, path)

    def load_model(self, state_dict):
        self.basemodel.load_state_dict(state_dict['model_state_dict'])
        self.ema_params = [p.clone().detach().to(self.device) for p in state_dict['ema_params']]
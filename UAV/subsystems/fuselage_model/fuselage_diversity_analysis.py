"""Diversity of SN vs no-SN fuselage VAE samples (std, IQR, pairwise dist, Vendi).
Everything is divided by the training std per dim. Vendi/pairwise on 1000-pt subsamples."""

import os
import sys
import json
import numpy as np
import torch

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.path.join(os.getcwd(), 'UAV', 'subsystems', 'fuselage_model')

proj_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.fuselage_model.fuselage_ae import VAE, LATENT_DIM, IO_DIM

N_PASSES    = 10
N_SAMPLES   = 10_000
N_SUBSAMPLE = 1_000    # for Vendi, mean pairwise distance
LATENT_RANGE = 3.5     # normal gets clipped to this, uniform uses the same range

DEVICE = torch.device('cpu')  # decoder-only inference is fast on CPU

def load_model(use_sn: bool):
    model_file = 'fuselage_vae.pth'          if use_sn else 'fuselage_vae_noSN.pth'
    norm_file  = 'fuselage_norm_params.json' if use_sn else 'fuselage_norm_params_noSN.json'

    vae = VAE(input_dim=IO_DIM, latent_dim=LATENT_DIM, use_spectral_norm=use_sn)
    vae.load_state_dict(torch.load(os.path.join(script_dir, model_file), map_location=DEVICE))
    vae.eval()

    with open(os.path.join(script_dir, norm_file)) as f:
        p = json.load(f)
    norm_mean = torch.tensor(p['mean'], dtype=torch.float32)
    norm_std  = torch.tensor(p['std'],  dtype=torch.float32)

    return vae, norm_mean, norm_std

def sample_normal(n: int) -> torch.Tensor:
    """N(0,1) clipped to the VAE's trained range."""
    return torch.randn(n, LATENT_DIM).clamp(-LATENT_RANGE, LATENT_RANGE)

def sample_uniform(n: int) -> torch.Tensor:
    """Uniform over [-3.5, 3.5]^4."""
    return torch.empty(n, LATENT_DIM).uniform_(-LATENT_RANGE, LATENT_RANGE)

@torch.no_grad()
def decode(vae, norm_mean, norm_std, z: torch.Tensor) -> torch.Tensor:
    """Returns [N, 15] tensor in physical (denormalised) units."""
    return vae.decode(z) * norm_std + norm_mean

def rbf_kernel(X: torch.Tensor) -> torch.Tensor:
    """RBF kernel, median-heuristic bandwidth. X [N, D] -> K [N, N]"""
    D = torch.cdist(X, X)                                            # [N, N]
    triu_mask = torch.triu(torch.ones(len(D), len(D), dtype=torch.bool), diagonal=1)
    sigma = D[triu_mask].median().clamp(min=1e-6)
    return torch.exp(-(D / sigma) ** 2 / 2)

def vendi_score(K: torch.Tensor) -> float:
    """exp(entropy of eigvals of K/N), between 1 and N"""
    N = K.shape[0]
    eigvals = torch.linalg.eigvalsh(K / N).clamp(min=0)
    eigvals = eigvals / eigvals.sum()
    mask = eigvals > 1e-10
    H = -(eigvals[mask] * torch.log(eigvals[mask])).sum()
    return torch.exp(H).item()

def compute_metrics(x_phys: torch.Tensor, norm_std: torch.Tensor) -> dict:
    """x_phys [N, 15] in physical units, norm_std [15] training std"""
    # mean doesn't matter for spread
    x = x_phys / norm_std.unsqueeze(0)                              # [N, 15]

    # 1.0 = one training std per dim on average
    mean_std = x.std(dim=0).mean().item()

    q75 = torch.quantile(x, 0.75, dim=0)
    q25 = torch.quantile(x, 0.25, dim=0)
    mean_iqr = (q75 - q25).mean().item()

    # subsample, these are O(N^2) / O(N^3)
    idx   = torch.randperm(x.shape[0])[:N_SUBSAMPLE]
    X_sub = x[idx]                                                   # [1_000, 15]

    D = torch.cdist(X_sub, X_sub)
    triu_mask = torch.triu(torch.ones(N_SUBSAMPLE, N_SUBSAMPLE, dtype=torch.bool), diagonal=1)
    mean_pw = D[triu_mask].mean().item()

    K = rbf_kernel(X_sub)
    vendi = vendi_score(K)

    return {
        'mean_std':      mean_std,
        'mean_iqr':      mean_iqr,
        'mean_pairwise': mean_pw,
        'vendi':         vendi,
    }

CONFIGS = [
    ('SN',    True,  'Normal',  sample_normal),
    ('SN',    True,  'Uniform', sample_uniform),
    ('no-SN', False, 'Normal',  sample_normal),
    ('no-SN', False, 'Uniform', sample_uniform),
]

METRIC_KEYS = ['mean_std', 'mean_iqr', 'mean_pairwise', 'vendi']
METRIC_LABELS = {
    'mean_std':      'Mean std',
    'mean_iqr':      'Mean IQR',
    'mean_pairwise': 'Pairwise dist.',
    'vendi':         'Vendi score',
}

def fmt(mean, std):
    return f"{mean:7.3f} +- {std:.3f}"

def run():
    rows = []

    for model_label, use_sn, sampling_label, sample_fn in CONFIGS:
        print(f"\nModel: {model_label}   Sampling: {sampling_label}")

        vae, norm_mean, norm_std = load_model(use_sn)
        pass_results = {k: [] for k in METRIC_KEYS}

        for i in range(N_PASSES):
            z = sample_fn(N_SAMPLES)
            x = decode(vae, norm_mean, norm_std, z)
            m = compute_metrics(x, norm_std)
            for k in METRIC_KEYS:
                pass_results[k].append(m[k])
            print(f"  pass {i+1:2d}/{N_PASSES}  "
                  f"std={m['mean_std']:.3f}  IQR={m['mean_iqr']:.3f}  "
                  f"pw={m['mean_pairwise']:.3f}  vendi={m['vendi']:.1f}")

        row = {'Model': model_label, 'Sampling': sampling_label}
        for k in METRIC_KEYS:
            vals = np.array(pass_results[k])
            row[k] = (vals.mean(), vals.std())
        rows.append(row)

    col_w = 18
    header_cols = [f"{METRIC_LABELS[k]:>{col_w}}" for k in METRIC_KEYS]
    header = f"{'Model':<8}  {'Sampling':<10}" + "".join(header_cols)
    divider = "-" * len(header)

    print("\n\nSN vs noSN diversity (divided by training std)\n")
    print(header)
    print(divider)
    for row in rows:
        line = f"{row['Model']:<8}  {row['Sampling']:<10}"
        for k in METRIC_KEYS:
            mean, std = row[k]
            line += f"{fmt(mean, std):>{col_w}}"
        print(line)
    print(divider)


if __name__ == '__main__':
    run()

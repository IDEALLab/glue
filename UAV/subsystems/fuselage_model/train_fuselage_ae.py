import pandas as pd
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from fuselage_ae import VAE, IO_DIM, LATENT_DIM

# if needed, maybe rework / create BatchFuselage class for parallel processing + gradient flow
from UAV.geometry.fuselage import Fuselage

from training_plots import plot_vae_losses

data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fuselage_data', 'fuselagedata.xlsx')
fuselage_data = pd.read_excel(data_path)

from fuselage_ae import train_columns
if IO_DIM != len(train_columns):
    raise ValueError(f"IO_DIM ({IO_DIM}) in fuselage_ae.py does not match number of columns ({len(train_columns)}).")

input_dim = IO_DIM
latent_dim = LATENT_DIM

# training params
max_epochs = 1000
lr = 2e-4           
batch_size = 128

# KL (smooth latent space ~ N(0,1)) and LV (least volume) losses
kl_weight = 0.04
lambda_lv = 0.12

torch.manual_seed(5)

def least_volume_loss(z, eta=1e-4):
    std_z = torch.std(z, dim=0) + eta
    volume = torch.exp(torch.mean(torch.log(std_z)))
    return volume

def vae_loss_function(recon_x, x, mu, logvar, z, epoch):
    
    RECON_MSE = nn.MSELoss(reduction='mean')(recon_x, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)    # per sample
    LV = least_volume_loss(z)
    total_loss = RECON_MSE + kl_weight * KLD + lambda_lv * LV

    return total_loss, RECON_MSE, KLD, LV

def train_fuselage_vae():

    data = fuselage_data[train_columns].values
    data = torch.tensor(data, dtype=torch.float32)

    # 80/20 train/test
    dataset_size = len(data)
    indices = list(range(dataset_size))
    np.random.seed(5)
    np.random.shuffle(indices)
    split_idx = int(np.floor(0.2 * dataset_size))
    test_indices, train_indices = indices[:split_idx], indices[split_idx:]

    train_data = data[train_indices]
    test_data = data[test_indices]

    print(f"\nTraining set size: {len(train_data)} samples")
    print(f"Test set size: {len(test_data)} samples")

    # train stats only
    data_mean = train_data.mean(dim=0)
    data_std = train_data.std(dim=0)
    data_std = torch.clamp(data_std, min=1e-6)

    normalized_train_data = (train_data - data_mean) / data_std
    normalized_test_data = (test_data - data_mean) / data_std

    norm_params = {
        'mean': data_mean.tolist(),
        'std': data_std.tolist()
    }
    norm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fuselage_norm_params.json')
    with open(norm_path, 'w') as f:
        json.dump(norm_params, f)
    print(f"Normalization parameters saved to {norm_path}")

    model = VAE(input_dim=input_dim, latent_dim=latent_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    mse_recon_losses = []
    kl_losses = []
    lv_losses = []
    kl_weight_history = []
    lambda_lv_history = []

    test_mse_recon_losses = []
    test_kl_losses = []
    test_lv_losses = []

    for epoch in tqdm(range(max_epochs), desc='Epochs', ncols=100):
        model.train()

        epoch_train_loss = 0
        epoch_mse_recon_loss = 0
        epoch_kl_loss = 0
        epoch_lv_loss = 0

        for i in range(0, len(normalized_train_data), batch_size):
            x_batch = normalized_train_data[i:i+batch_size]

            optimizer.zero_grad()
            recon_x, mu, logvar, z = model(x_batch)

            loss, mse_recon, kl, lv = vae_loss_function(recon_x, x_batch, mu, logvar, z, epoch)
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()
            epoch_mse_recon_loss += mse_recon.item()
            epoch_kl_loss += kl.item()
            epoch_lv_loss += lv.item()

        num_batches = (len(normalized_train_data) + batch_size - 1) // batch_size
        train_losses.append(epoch_train_loss / num_batches)
        mse_recon_losses.append(epoch_mse_recon_loss / num_batches)
        kl_losses.append(epoch_kl_loss / num_batches)
        lv_losses.append(epoch_lv_loss / num_batches)
        kl_weight_history.append(kl_weight)
        lambda_lv_history.append(lambda_lv)

        # test set
        model.eval()
        with torch.no_grad():
            recon_x_test, mu_test, logvar_test, z_test = model(normalized_test_data)
            total_loss_test, mse_recon_test, kl_test, lv_test = vae_loss_function(recon_x_test, normalized_test_data, mu_test, logvar_test, z_test, epoch)

            test_mse_recon_losses.append(mse_recon_test.item())
            test_kl_losses.append(kl_test.item())
            test_lv_losses.append(lv_test.item())
        
        model.train()

        if epoch % 1000 == 0 or epoch == max_epochs - 1:
            plot_vae_losses(train_losses, mse_recon_losses, kl_losses, lv_losses,
                            kl_weight_history, lambda_lv_history,
                            test_mse_recon_losses, test_kl_losses, test_lv_losses)       

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fuselage_vae.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    
    train_fuselage_vae()


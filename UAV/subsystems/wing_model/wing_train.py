import pandas as pd
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Uniform
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import sys
import math
import time

# Add parent directory to path for UAV imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from wing_generator import Generator, QNetwork, Z_WING_DIM, G_WING_REQUIREMENTS_DIM, G_WING_OUTPUT_DIM
from wing_generator import V_lims, alt_lims, lift_req_lims, chord_lims, span_lims, Cl_lims, Ma_lims, Re_lims
from wing_generator import PA_DPP_loss
from UAV.geometry.bezwing import BezWing, BatchBezWing
from UAV.geometry.mission import Mission, BatchMission

from training_plots import plot_losses, plot_results

# Define device - wing generator should be trained on CPU for faster performance with plotting
device = torch.device("cpu")

# ------------------------------------------------------------
#                    Training parameters
# ------------------------------------------------------------

max_epochs = 1500
batch_size = 256
n_batches = 12
sample_size = batch_size*n_batches

# mutual information loss weight
λ_mi = 0.2

# lift prediction accuracy weight
λ_lift = 4e2

# Reynolds number constraint: Stiff after 2000 iterations
λ_re_i = 1
λ_re_f = 1e3

# Gradual diversity enforcement
λ_dpp_i = 0
λ_dpp_f = 5e-5

# Pure performance (L/D, mass)loss weight
λ_performance = 0

# diversity weight ramps up after this epoch
diversity_enforce_start_epoch = 150

def get_re_loss_weight(epoch):
    if epoch < diversity_enforce_start_epoch:
        return λ_re_i
    elif epoch < diversity_enforce_start_epoch + 50:
        return λ_re_i + (λ_re_f - λ_re_i) * (epoch - diversity_enforce_start_epoch) / 50
    else:
        return λ_re_f

def get_dpp_loss_weight(epoch):
    if epoch < diversity_enforce_start_epoch:
        return λ_dpp_i
    elif epoch < diversity_enforce_start_epoch + 50:
        return λ_dpp_i + (λ_dpp_f - λ_dpp_i) * (epoch - diversity_enforce_start_epoch) / 50
    else:
        return λ_dpp_f

# Two-stage learning rate scheduling
switch_epoch = diversity_enforce_start_epoch
initial_lr = 1e-3          # helps push through plateau in lift MSE loss
final_lr = 5e-4            # avoid instability for fine convergence

# Seed for reproducibility
torch.manual_seed(42)

# ------------------------------------------------------------

def train_wing_generator():

    torch.autograd.set_detect_anomaly(True)

    # Initialize model, loss function, and optimizer
    G = Generator().to(device)             # input and output dimensions are defined in fuselage_generator.py
    Q = QNetwork().to(device)

    g_optimizer = optim.Adam(G.parameters(), lr=initial_lr)
    q_optimizer = optim.Adam(Q.parameters(), lr=initial_lr)

    
    # Initialize lists to store epoch losses
    train_losses = []
    lift_losses = []
    mi_losses_q = []
    mi_losses_g = []
    ma_losses = []
    re_losses = []
    dpp_losses = []
    lift_to_drag_losses = []
    mass_losses = []

    # ------------------------------------------------------------
    #         V, altitude and lift requirements sampling
    # ------------------------------------------------------------

    # Fixed requirements for the time being
    alt_sample = Uniform(alt_lims[0], alt_lims[1]).sample((sample_size,)).to(device)           # sample altitude between limits (e.g. seal level to 10km)
    missions = BatchMission(0, alt_sample)
    rho_sample, mu_sample, a_sample = missions.getDensityViscositySpeedofSound()     # these all do not depend on velocity
    
    # determine limits of velocity based on Ma and Re limits
    min_V = torch.max(Ma_lims[0] * a_sample, Re_lims[0] * mu_sample / rho_sample * 1/chord_lims[1])
    max_V = torch.min(Ma_lims[1] * a_sample, Re_lims[1] * mu_sample / rho_sample * 1/chord_lims[0])

    V_sample = (min_V + torch.rand(sample_size, device=device) * (max_V - min_V)).to(device)             

    # Lift requirement
    max_possible_lift = 0.5 * rho_sample * V_sample**2 * Cl_lims[1] * span_lims[1] * chord_lims[1]
    max_lift = torch.minimum(max_possible_lift, torch.tensor(lift_req_lims[1], device=device))
    lift_req_sample = (lift_req_lims[0] + torch.rand(sample_size, device=device) * (max_lift - lift_req_lims[0])).to(device)

    # ------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------

    for epoch in tqdm(range(max_epochs), desc='Epochs', ncols=100):

        # --- Learning Rate Scheduling ---
        if epoch == switch_epoch:
            for param_group in g_optimizer.param_groups:
                param_group['lr'] = final_lr
            for param_group in q_optimizer.param_groups:
                param_group['lr'] = final_lr
        
        # Iterate over batches
        for _ in range(n_batches):

            # randomly choose a batch out of samples lift_req, V, alt
            batch_indices = torch.randint(0, sample_size, (batch_size,), device=device)
            V = V_sample[batch_indices]
            alt = alt_sample[batch_indices]
            lift_req = lift_req_sample[batch_indices]

            # Training phase
            G.train()
            Q.train()
                
            # Use the actual batch size to sample z in [0, 1]
            z = torch.randn(batch_size, Z_WING_DIM, device=device)
            
            # -------------------------------------------------
            # 1. Update Q network
            # -------------------------------------------------

            q_optimizer.zero_grad()
            with torch.no_grad():  # Detach G when training Q
                x_batch_for_q = G.forward(z, V, alt, lift_req)            # Forward through G 
            z_pred = Q.forward(x_batch_for_q, V, alt, lift_req)     # Forward through Q for prediction
            mi_loss_for_q = torch.nn.functional.mse_loss(z_pred, z)
            mi_loss_for_q.backward()                                  # Backward step for Q
            q_optimizer.step()

            
            # -------------------------------------------------
            #       Forward Pass + MI (disentanglement) Loss Computation for G
            # -------------------------------------------------

            g_optimizer.zero_grad()
            x_batch = G.forward(z, V, alt, lift_req)                  # New forward pass for G training                           

            # Compute MI loss again for G update
            z_pred = Q.forward(x_batch, V, alt, lift_req)  
            mi_loss_for_g = torch.nn.functional.mse_loss(z_pred, z)

            # -------------------------------------------------
            #         Compute Ma / Re Violation Losses
            # -------------------------------------------------

            # Initialize Mission 

            missions = BatchMission(V, alt)
            rho, mu, a = missions.getDensityViscositySpeedofSound()

            chord = x_batch[:,0]
            span = x_batch[:, 1]
            Cl = x_batch[:, 2]

            # Compute Ma + Re
            Ma = V/a                                                           # not used for now, since it is not design-dependent
            Re = rho * V * chord / mu

            # loss for Ma out of limits
            ma_loss = torch.relu(Ma_lims[0] - Ma) + torch.relu(Ma - Ma_lims[1])
            ma_loss = ma_loss.mean() / 0.5                                     # Average over batch, multiply with characteristic scale

            # loss for Re out of limits
            re_loss = torch.relu(Re_lims[0] - Re) + torch.relu(Re - Re_lims[1])
            re_loss = re_loss.mean() / 5e6                                     # Average over batch, multiply with characteristic scale

            λ_re = get_re_loss_weight(epoch)

            # -------------------------------------------------
            #    Compute Lift Loss --> This is not a performance loss, but used for accurate lift output according to specified input requirement
            # -------------------------------------------------

            # initialize wings without actually giving it the airfoil coordinates + aoa - not needed for lift calcs!!
            wings = BatchBezWing(0, 0, chord, span, Cl, False)

            # Compute lift
            normalized_lift = wings.getNormalizedLift()
            lift = normalized_lift * 0.5 * rho * V**2

            lift_loss = torch.nn.functional.mse_loss(lift / 10000 , lift_req / 10000)    # lift error, scaled with length scale of lift req

            # -------------------------------------------------
            #       Compute performance-augmented DPP loss
            # -------------------------------------------------

            # Compute L/D and mass
            lift_to_drag = wings.getLifttoDragRatio()
            mass = wings.getWingMass(V, rho)

            dpp_loss = PA_DPP_loss(x_batch, lift_to_drag, mass, sigma=0.1)
            λ_dpp = get_dpp_loss_weight(epoch)

            # compute lift-to-drag / mass pure performance loss
            performance_loss = - torch.nn.functional.mse_loss(mass / lift_to_drag, torch.zeros_like(mass / lift_to_drag, device=device))

            # L/D and Mass losses just for logging
            lift_to_drag_loss = - torch.nn.functional.mse_loss(lift_to_drag/10, torch.zeros_like(lift_to_drag, device=device))       # negative --> we want to maximize lift-to-drag
            mass_loss = torch.nn.functional.mse_loss(mass/100, torch.zeros_like(mass, device=device))


            # -------------------------------------------------
            #      Compute Total Loss + Backprop + Plotting
            # -------------------------------------------------

            total_loss = λ_re * re_loss + λ_lift * lift_loss + λ_dpp * dpp_loss + λ_performance * performance_loss + λ_mi * mi_loss_for_g
            
            total_loss.backward()
            g_optimizer.step()
        
        current_total_loss = total_loss.item()
        train_losses.append(current_total_loss)
        mi_losses_q.append(mi_loss_for_q.item())
        mi_losses_g.append(mi_loss_for_g.item())
        ma_losses.append(ma_loss.item())
        re_losses.append(re_loss.item())
        lift_losses.append(lift_loss.item())
        dpp_losses.append(dpp_loss.item())
        lift_to_drag_losses.append(lift_to_drag_loss.item())
        mass_losses.append(mass_loss.item())

        if epoch % 100 == 0 or epoch == max_epochs - 1:
            plot_losses(train_losses, mi_losses_q, mi_losses_g, ma_losses, re_losses, lift_losses, dpp_losses, lift_to_drag_losses, mass_losses)

    # ------------------------------------------------------------
    #               Show results for all samples
    # ------------------------------------------------------------

    if epoch == max_epochs - 1:
        z = torch.randn(sample_size, Z_WING_DIM, device=device)
        x_batch = G.forward(z, V_sample, alt_sample, lift_req_sample)  
        missions = BatchMission(V_sample, alt_sample)
        rho, mu, a = missions.getDensityViscositySpeedofSound()
        Ma = V_sample/a                                                          
        Re = rho * V_sample * x_batch[:,0] / mu
        wings = BatchBezWing(0, 0, x_batch[:,0], x_batch[:,1], x_batch[:,2], False)
        lift = wings.getNormalizedLift() * 0.5 * rho * V_sample**2
        lift_to_drag = wings.getLifttoDragRatio()
        mass = wings.getWingMass(V_sample, rho)
        plot_results(x_batch[:,0], x_batch[:,1], x_batch[:,2], lift, lift_req_sample, Re, Ma, lift_to_drag, mass, save_pickle=True)


    # Save the model
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wing_generator.pth')
    torch.save(G.state_dict(), model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_wing_generator()
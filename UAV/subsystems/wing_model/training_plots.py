import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
import sys
import pickle

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wing_generator import V_lims, alt_lims, lift_req_lims
from wing_generator import chord_lims, span_lims, Cl_lims, Re_lims, Ma_lims
from wing_generator import Z_WING_DIM

def plot_losses(train_losses, mi_losses_q, mi_losses_g, ma_losses, re_losses, lift_losses, dpp_losses, lift_to_drag_losses, mass_losses):

    fig, axes = plt.subplots(6, 1, figsize=(12, 15), sharex=True) 

    axes[0].plot(train_losses, label='Total Loss G', color='black')
    axes[0].legend()
    axes[0].set_ylabel('Loss')

    axes[1].plot(lift_losses, label='Lift Loss', color='blue')
    axes[1].legend()
    axes[1].set_ylabel('Loss')
    axes[1].set_yscale('log')

    axes[2].plot(mi_losses_g, label='Mutual Information Loss G', color='black')
    axes[2].legend()
    axes[2].set_ylabel('Loss')

    axes[3].plot(dpp_losses, label='DPP Loss', color='green')
    axes[3].legend()
    axes[3].set_ylabel('Loss')

    axes[4].plot(ma_losses, label='Mach Number Loss', color='purple')
    axes[4].plot(re_losses, label='Reynolds Number Loss', color='orange')
    axes[4].legend()
    axes[4].set_ylabel('Ma/Re Loss')
    axes[4].set_xlabel('Epoch')

    axes[5].plot(lift_to_drag_losses, label='Lift to Drag Loss', color='red')
    axes[5].plot(mass_losses, label='Wing Mass Loss', color='blue')
    axes[5].legend()
    axes[5].set_ylabel('Loss')

    plt.tight_layout()
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wing_training_losses')
    plt.savefig(save_path + '.png')
    plt.close()

def plot_results(chord, span, Cl, lift, lift_req, Re, Ma, lift_to_drag, mass, save_pickle=False):

    # row 1: 3 plots, row 2: lift per sample, row 3: Re/Ma + L/D
    fig = plt.figure(figsize=(18, 18))
    gs = fig.add_gridspec(3, 3)
    ax_row1_col1 = fig.add_subplot(gs[0, 0])
    ax_row1_col2 = fig.add_subplot(gs[0, 1])
    ax_row1_col3 = fig.add_subplot(gs[0, 2])
    ax_row2 = fig.add_subplot(gs[1, :])
    ax_row3_col1 = fig.add_subplot(gs[2, 0:2])
    ax_row3_col2 = fig.add_subplot(gs[2, 2])

    chord_np = chord.detach().numpy()
    span_np = span.detach().numpy()
    Cl_np = Cl.detach().numpy()
    lift_np = lift.detach().numpy()
    lift_req_np = lift_req.detach().numpy()
    Re_np = Re.detach().numpy()
    Ma_np = Ma.detach().numpy()
    lift_to_drag_np = lift_to_drag.detach().numpy()
    mass_np = mass.detach().numpy()
    
    batch_size = chord_np.shape[0]
    colors = cm.viridis(np.linspace(0, 1, batch_size))

    # first subplot: chord vs Cl
    ax_row1_col1.scatter(chord_np, Cl_np, c=colors)
    ax_row1_col1.axvline(chord_lims[0], color='r', linestyle='--', label=f'Chord Min: {chord_lims[0]}')
    ax_row1_col1.axvline(chord_lims[1], color='r', linestyle='--', label=f'Chord Max: {chord_lims[1]}')
    ax_row1_col1.axhline(Cl_lims[0], color='g', linestyle='--', label=f'Cl Min: {Cl_lims[0]}')
    ax_row1_col1.axhline(Cl_lims[1], color='g', linestyle='--', label=f'Cl Max: {Cl_lims[1]}')
    ax_row1_col1.set_xlabel('Chord (m)')
    ax_row1_col1.set_ylabel('Cl')
    ax_row1_col1.set_title('Chord vs Cl')
    ax_row1_col1.legend()

    # second subplot: chord vs span
    ax_row1_col2.scatter(chord_np, span_np, c=colors)
    ax_row1_col2.axvline(chord_lims[0], color='r', linestyle='--', label=f'Chord Min: {chord_lims[0]}')
    ax_row1_col2.axvline(chord_lims[1], color='r', linestyle='--', label=f'Chord Max: {chord_lims[1]}')
    ax_row1_col2.axhline(span_lims[0], color='b', linestyle='--', label=f'Span Min: {span_lims[0]}')
    ax_row1_col2.axhline(span_lims[1], color='b', linestyle='--', label=f'Span Max: {span_lims[1]}')
    ax_row1_col2.set_xlabel('Chord (m)')
    ax_row1_col2.set_ylabel('Span (m)')
    ax_row1_col2.set_title('Chord vs Span')
    ax_row1_col2.legend()
    
    # third subplot: span vs Cl
    ax_row1_col3.scatter(span_np, Cl_np, c=colors)
    ax_row1_col3.axvline(span_lims[0], color='b', linestyle='--', label=f'Span Min: {span_lims[0]}')
    ax_row1_col3.axvline(span_lims[1], color='b', linestyle='--', label=f'Span Max: {span_lims[1]}')
    ax_row1_col3.axhline(Cl_lims[0], color='g', linestyle='--', label=f'Cl Min: {Cl_lims[0]}')
    ax_row1_col3.axhline(Cl_lims[1], color='g', linestyle='--', label=f'Cl Max: {Cl_lims[1]}')
    ax_row1_col3.set_xlabel('Span (m)')
    ax_row1_col3.set_ylabel('Cl')
    ax_row1_col3.set_title('Span vs Cl')
    ax_row1_col3.legend()

    batch_indices = np.arange(batch_size)
    ax_row2.scatter(batch_indices, lift_req_np, c=colors, label='Lift Required', marker='x')
    ax_row2.scatter(batch_indices, lift_np, c=colors, label='Lift Generated', marker='o')

    for i in range(batch_size):
        ax_row2.plot([batch_indices[i], batch_indices[i]], [lift_req_np[i], lift_np[i]], 
                     linestyle='-', color=colors[i], alpha=0.5)

    ax_row2.set_xlabel('Batch Index')
    ax_row2.set_ylabel('Lift (N)')
    ax_row2.set_title('Lift Required vs Lift Generated per Batch Member')
    ax_row2.legend()
    ax_row2.grid(True)

    # First subplot: Re vs Ma
    ax_row3_col1.scatter(Re_np, Ma_np, c=colors)
    ax_row3_col1.axvline(Re_lims[0], color='orange', linestyle='--', label=f'Re Min: {Re_lims[0]:.1e}')
    ax_row3_col1.axvline(Re_lims[1], color='orange', linestyle='--', label=f'Re Max: {Re_lims[1]:.1e}')
    ax_row3_col1.axhline(Ma_lims[0], color='purple', linestyle='--', label=f'Ma Min: {Ma_lims[0]}')
    ax_row3_col1.axhline(Ma_lims[1], color='purple', linestyle='--', label=f'Ma Max: {Ma_lims[1]}')
    ax_row3_col1.set_xlabel('Reynolds Number (Re)')
    ax_row3_col1.set_ylabel('Mach Number (Ma)')
    ax_row3_col1.set_title('Reynolds Number vs Mach Number Distribution')
    ax_row3_col1.set_xscale('log')
    ax_row3_col1.legend()
    ax_row3_col1.grid(True)

    # Second subplot: Lift-to-drag over mass
    ax_row3_col2.scatter(mass_np, lift_to_drag_np, c=colors)
    ax_row3_col2.set_xlabel('Wing Mass (kg)')
    ax_row3_col2.set_ylabel('Lift-to-Drag Ratio')
    ax_row3_col2.set_title('Lift-to-Drag Ratio vs Wing Mass')
    ax_row3_col2.grid(True)

    plt.tight_layout()
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wing_results')
    plt.savefig(save_path + '.png')
    if save_pickle:
        with open(save_path + '.pickle', 'wb') as f:
            pickle.dump(fig, f)
    
    plt.close()


 
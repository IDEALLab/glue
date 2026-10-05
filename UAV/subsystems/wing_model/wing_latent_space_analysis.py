import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import sys
from itertools import product

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wing_generator import V_lims, alt_lims, lift_req_lims
from wing_generator import chord_lims, span_lims, Cl_lims, Re_lims, Ma_lims
from wing_generator import Z_WING_DIM, G_WING_OUTPUT_DIM
from wing_generator import Generator

# override, old values
Re_lims = [1e7, 1e8] 
Ma_lims = [0.2, 0.9]

def plot_latent_analysis():
    """Sweep each z dim over [-3, 3] (others 0) for a few (V, alt, L_req) combos, plot chord/span/Cl."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'wing_generator.pth')
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return
    
    try:
        model = Generator()
        model.load_state_dict(torch.load(model_path), strict=False)
        model.eval()
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return
    
    V_values = [100, 250]  # m/s
    alt_values = [0, 10000]  # m
    lift_req_values = [10000, 40000]  # N
    
    param_combinations = list(product(V_values, alt_values, lift_req_values))
    num_combinations = len(param_combinations)
    
    fig, axes = plt.subplots(num_combinations, Z_WING_DIM, 
                            figsize=(9*Z_WING_DIM, 6*num_combinations), 
                            squeeze=False,
                            sharex='col')
    
    print(f"Creating {num_combinations} subplot rows for different parameter combinations")
    
    z_values = np.linspace(-3, 3, 50)
    
    param_names = ['Chord (m)', 'Span (m)', 'Cl']
    colors = ['blue', 'red', 'green']
    
    for combo_idx, (V, alt, lift_req) in enumerate(param_combinations):
        print(f"Processing parameter combination {combo_idx+1}/{num_combinations}: V={V}, alt={alt}, lift_req={lift_req}")
        
        fig.text(0.5, 1.0 - combo_idx/num_combinations + 0.04, 
                f"V={V} m/s, Alt={alt} m, Lift={lift_req} N", 
                ha='center', fontsize=16, fontweight='bold')
        
        for dim in range(Z_WING_DIM):
            ax = axes[combo_idx, dim]
            dim_outputs = []
            
            for z_val in z_values:
                z = torch.zeros(1, Z_WING_DIM)
                z[0, dim] = z_val
                
                V_tensor = torch.tensor([V], dtype=torch.float32)
                alt_tensor = torch.tensor([alt], dtype=torch.float32)
                lift_req_tensor = torch.tensor([lift_req], dtype=torch.float32)
                
                with torch.no_grad():
                    output = model(z, V_tensor, alt_tensor, lift_req_tensor)
                    dim_outputs.append(output.squeeze().numpy())
            
            outputs = np.array(dim_outputs)
            
            ax2 = ax.twinx()
            ax3 = ax.twinx()
            
            ax3.spines["right"].set_position(("axes", 1.2))
            
            lines = []
            for param_idx, (param_name, color) in enumerate(zip(param_names, colors)):
                if param_idx == 0:  # Chord on primary y-axis
                    line, = ax.plot(z_values, outputs[:, param_idx], color=color, label=param_name, linewidth=2)
                    ax.set_ylabel(param_name, color=color)
                    ax.tick_params(axis='y', labelcolor=color)
                    ax.set_ylim(-0.05, chord_lims[1]*1.1)
                elif param_idx == 1:  # Span on first twin y-axis
                    line, = ax2.plot(z_values, outputs[:, param_idx], color=color, label=param_name, linewidth=2)
                    ax2.set_ylabel(param_name, color=color)
                    ax2.tick_params(axis='y', labelcolor=color)
                    ax2.set_ylim(-0.1, span_lims[1]*1.1)
                elif param_idx == 2:  # Cl on second twin y-axis
                    line, = ax3.plot(z_values, outputs[:, param_idx], color=color, label=param_name, linewidth=2)
                    ax3.set_ylabel(param_name, color=color)
                    ax3.tick_params(axis='y', labelcolor=color)
                    ax3.set_ylim(Cl_lims[0]*0.9, Cl_lims[1]*1.1)
                
                lines.append(line)
            
            ax.axhline(chord_lims[0], color='blue', linestyle='--', alpha=0.3)
            ax.axhline(chord_lims[1], color='blue', linestyle='--', alpha=0.3)
            ax2.axhline(span_lims[0], color='red', linestyle='--', alpha=0.3)
            ax2.axhline(span_lims[1], color='red', linestyle='--', alpha=0.3)
            ax3.axhline(Cl_lims[0], color='green', linestyle='--', alpha=0.3)
            ax3.axhline(Cl_lims[1], color='green', linestyle='--', alpha=0.3)
            
            ax.set_title(f'Latent Dimension z[{dim}]')
            ax.set_xlabel(f'z[{dim}]')
            
            for val in [-3, 0, 3]:
                ax.axvline(val, color='gray', linestyle='-', alpha=0.2)
    
    fig.legend(lines, param_names, loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=3)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.05, top=0.95, hspace=0.4)
    
    save_path = os.path.join(current_dir, 'wing_latent_analysis_multi.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Latent space analysis saved to {save_path}")
    
    plt.close()

if __name__ == "__main__":
    try:
        plot_latent_analysis()
        print("Successfully created latent space analysis plot")
    except Exception as e:
        print(f"Error creating latent space analysis plot: {str(e)}")
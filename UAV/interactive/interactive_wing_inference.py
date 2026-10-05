import torch
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os
import sys
import pickle
from matplotlib.widgets import Slider

# Add parent directory to path for UAV imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))  # Go up two levels from subsystems/
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.subsystems.wing_model.wing_generator import Generator, Z_WING_DIM, G_WING_REQUIREMENTS_DIM
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims, lift_req_lims
from UAV.subsystems.wing_model.wing_generator import chord_lims, span_lims, Cl_lims, Re_lims, Ma_lims
from UAV.geometry.mission import Mission

current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(current_dir, 'wing_model', 'wing_generator.pth')

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = Generator().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.eval()
    return model

def plot_results(chord, span, Cl, lift, lift_req, Re, Ma, lift_to_drag, mass, grad_magnitudes=None):
    plt.figure(1)
    plt.clf()

    # Create a figure with 3 rows and 3 columns
    gs = plt.gcf().add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=0.3, wspace=0.3)
    
    # Add text display for gradient magnitudes at the top
    if grad_magnitudes is not None:
        text_x = 0.02
        text_y = 0.98
        text_content = f"Lift Gradient Magnitudes (∂Lift/∂x):\n"
        text_content += f"∂Lift/∂V: {grad_magnitudes['V']:.2e}\n"
        text_content += f"∂Lift/∂alt: {grad_magnitudes['alt']:.2e}\n"
        text_content += f"∂Lift/∂lift_req: {grad_magnitudes['lift_req']:.2e}\n"
        text_content += f"∂Lift/∂z: {grad_magnitudes['z']:.2e}"
        
        plt.figtext(text_x, text_y, text_content, fontsize=10, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
                   verticalalignment='top')
    
    # Row 1: Three equal columns
    ax_row1_col1 = plt.gcf().add_subplot(gs[0, 0])
    ax_row1_col2 = plt.gcf().add_subplot(gs[0, 1])
    ax_row1_col3 = plt.gcf().add_subplot(gs[0, 2])
    
    # Row 2: Full width
    ax_row2 = plt.gcf().add_subplot(gs[1, :])
    
    # Row 3: Three equal columns
    ax_row3_col1 = plt.gcf().add_subplot(gs[2, 0])  # Re vs Ma plot
    ax_row3_col2 = plt.gcf().add_subplot(gs[2, 1])  # Lift-to-drag vs mass plot
    ax_row3_col3 = plt.gcf().add_subplot(gs[2, 2])  # Empty plot for balance

    # Detach tensors before plotting and ensure they are 1D arrays
    chord_np = chord.detach().cpu().numpy().flatten()
    span_np = span.detach().cpu().numpy().flatten()
    Cl_np = Cl.detach().cpu().numpy().flatten()
    lift_np = lift.detach().cpu().numpy().flatten()
    lift_req_np = lift_req.detach().cpu().numpy().flatten()
    Re_np = Re.detach().cpu().numpy().flatten()
    Ma_np = Ma.detach().cpu().numpy().flatten()
    lift_to_drag_np = lift_to_drag.detach().cpu().numpy().flatten()
    mass_np = mass.detach().cpu().numpy().flatten()
    
    batch_size = len(chord_np)
    colors = cm.viridis(np.linspace(0, 1, max(1, batch_size)))

    # --- Row 1 ---

    # first subplot: chord vs Cl
    ax_row1_col1.scatter(chord_np, Cl_np, color='red') 
    ax_row1_col1.axvline(chord_lims[0], color='r', linestyle='--', label=f'Chord Min: {chord_lims[0]}')
    ax_row1_col1.axvline(chord_lims[1], color='r', linestyle='--', label=f'Chord Max: {chord_lims[1]}')
    ax_row1_col1.axhline(Cl_lims[0], color='g', linestyle='--', label=f'Cl Min: {Cl_lims[0]}')
    ax_row1_col1.axhline(Cl_lims[1], color='g', linestyle='--', label=f'Cl Max: {Cl_lims[1]}')
    ax_row1_col1.set_xlabel('Chord (m)')
    ax_row1_col1.set_ylabel('Cl')
    ax_row1_col1.set_title('Chord vs Cl')
    ax_row1_col1.legend()

    # second subplot: chord vs span
    ax_row1_col2.scatter(chord_np, span_np, color='red')
    ax_row1_col2.axvline(chord_lims[0], color='r', linestyle='--', label=f'Chord Min: {chord_lims[0]}')
    ax_row1_col2.axvline(chord_lims[1], color='r', linestyle='--', label=f'Chord Max: {chord_lims[1]}')
    ax_row1_col2.axhline(span_lims[0], color='b', linestyle='--', label=f'Span Min: {span_lims[0]}')
    ax_row1_col2.axhline(span_lims[1], color='b', linestyle='--', label=f'Span Max: {span_lims[1]}')
    ax_row1_col2.set_xlabel('Chord (m)')
    ax_row1_col2.set_ylabel('Span (m)')
    ax_row1_col2.set_title('Chord vs Span')
    ax_row1_col2.legend()
    
    # third subplot: span vs Cl
    ax_row1_col3.scatter(span_np, Cl_np, color='red')
    ax_row1_col3.axvline(span_lims[0], color='b', linestyle='--', label=f'Span Min: {span_lims[0]}')
    ax_row1_col3.axvline(span_lims[1], color='b', linestyle='--', label=f'Span Max: {span_lims[1]}')
    ax_row1_col3.axhline(Cl_lims[0], color='g', linestyle='--', label=f'Cl Min: {Cl_lims[0]}')
    ax_row1_col3.axhline(Cl_lims[1], color='g', linestyle='--', label=f'Cl Max: {Cl_lims[1]}')
    ax_row1_col3.set_xlabel('Span (m)')
    ax_row1_col3.set_ylabel('Cl')
    ax_row1_col3.set_title('Span vs Cl')
    ax_row1_col3.legend()

    # --- Row 2 ---
    
    batch_indices = np.arange(batch_size)
    ax_row2.scatter(batch_indices, lift_req_np, color='red', label='Lift Required', marker='x')
    ax_row2.scatter(batch_indices, lift_np, color='red', label='Lift Generated', marker='o')

    # Draw connecting lines
    for i in range(batch_size):
        color_idx = min(i, len(colors) - 1)
        ax_row2.plot([batch_indices[i], batch_indices[i]], [lift_req_np[i], lift_np[i]], 
                     linestyle='-', color=colors[color_idx], alpha=0.5) # Use alpha for less clutter

    ax_row2.set_xlabel('Batch Index')
    ax_row2.set_ylabel('Lift (N)')
    ax_row2.set_title('Lift Required vs Lift Generated per Batch Member')
    ax_row2.set_yscale('log')  # Use log scale for lift
    ax_row2.set_ylim(lift_req_lims[0], lift_req_lims[1])  # Set y limits around wing generator limits
    ax_row2.legend()
    ax_row2.grid(True)

    # --- Row 3 ---

    # First subplot: Re vs Ma
    ax_row3_col1.scatter(Re_np, Ma_np, color='red')
    ax_row3_col1.axvline(Re_lims[0], color='orange', linestyle='--', label=f'Re Min: {Re_lims[0]:.1e}')
    ax_row3_col1.axvline(Re_lims[1], color='orange', linestyle='--', label=f'Re Max: {Re_lims[1]:.1e}')
    ax_row3_col1.axhline(Ma_lims[0], color='purple', linestyle='--', label=f'Ma Min: {Ma_lims[0]}')
    ax_row3_col1.axhline(Ma_lims[1], color='purple', linestyle='--', label=f'Ma Max: {Ma_lims[1]}')
    ax_row3_col1.set_xlabel('Reynolds Number (Re)')
    ax_row3_col1.set_ylabel('Mach Number (Ma)')
    ax_row3_col1.set_title('Reynolds Number vs Mach Number')
    ax_row3_col1.set_xscale('log') # Re often plotted on log scale
    ax_row3_col1.set_xlim(9e6, 2e8)
    ax_row3_col1.set_ylim(0.15, 0.95)
    ax_row3_col1.legend()
    ax_row3_col1.grid(True)

    # Second subplot: Lift-to-drag over mass
    ax_row3_col2.scatter(mass_np, lift_to_drag_np, color='red')
    ax_row3_col2.set_xlabel('Wing Mass (kg)')
    ax_row3_col2.set_ylabel('Lift-to-Drag Ratio')
    ax_row3_col2.set_title('Lift-to-Drag Ratio vs Wing Mass')
    ax_row3_col2.set_xlim(0, 300)
    ax_row3_col2.set_ylim(0, 30)
    ax_row3_col2.grid(True)
    
    # Third subplot in Row 3: Empty for now)
    ax_row3_col3.axis('off')

    # --- Final adjustments ---
    plt.tight_layout()
    plt.draw()

def main():
    model = load_model()
    
    z_values = np.zeros(Z_WING_DIM)
    V = (V_lims[0] + V_lims[1])/2
    alt = (alt_lims[0] + alt_lims[1])/2
    lift_req = (lift_req_lims[0] + lift_req_lims[1])/2
    
    plt.figure(1, figsize=(12, 12))
    
    # Calculate the height needed for sliders
    slider_height = 0.15
    slider_spacing = 0.05
    total_z_sliders_height = Z_WING_DIM * (slider_height + slider_spacing)
    
    # Create a separate figure for sliders - adjust height based on number of z dimensions
    slider_fig = plt.figure(2, figsize=(6, 2 + total_z_sliders_height))
    slider_fig.subplots_adjust(left=0.25, bottom=0.25)
    
    z_sliders = []
    
    for i in range(Z_WING_DIM):
        # Position sliders from top to bottom with proper spacing
        slider_y_pos = 0.8 - i * (slider_height + slider_spacing)
        ax_z = slider_fig.add_axes([0.25, slider_y_pos, 0.65, slider_height])
        z_slider = Slider(ax_z, f'z_{i}', -3.0, 3.0, valinit=0.0)
        z_sliders.append(z_slider)
    
    # Create requirement sliders at the bottom
    req_slider_start_y = 0.8 - Z_WING_DIM * (slider_height + slider_spacing) - slider_spacing
    
    ax_V = slider_fig.add_axes([0.25, req_slider_start_y, 0.65, slider_height])
    ax_alt = slider_fig.add_axes([0.25, req_slider_start_y - (slider_height + slider_spacing), 0.65, slider_height])
    ax_lift = slider_fig.add_axes([0.25, req_slider_start_y - 2 * (slider_height + slider_spacing), 0.65, slider_height])
    
    V_slider = Slider(ax_V, 'Velocity', float(V_lims[0]), float(V_lims[1]), valinit=V)
    alt_slider = Slider(ax_alt, 'Altitude', float(alt_lims[0]), float(alt_lims[1]), valinit=alt)
    
    # Create a logarithmic slider for lift using the actual limits from wing_generator
    log_min = np.log10(lift_req_lims[0])  # 250 N
    log_max = np.log10(lift_req_lims[1])  # 4000 N
    
    # Function to convert from slider value to actual value
    def log_to_actual(val):
        return 10**(val)
    
    # Function to convert from actual value to slider value
    def actual_to_log(val):
        return np.log10(max(val, lift_req_lims[0]))
    
    log_lift_slider = Slider(ax_lift, 'Lift Req (log)', log_min, log_max, 
                              valinit=actual_to_log(lift_req))
    
    def update(val):
        for i in range(Z_WING_DIM):
            z_values[i] = z_sliders[i].val
            
        V = V_slider.val
        alt = alt_slider.val
        lift_req = log_to_actual(log_lift_slider.val)  # Convert from log scale
        
        # Convert inputs to tensors with gradient computation enabled
        # Create tensors directly on device to avoid .to() making them non-leaf
        z_tensor = torch.tensor(z_values, dtype=torch.float32, requires_grad=True, device=device).unsqueeze(0)
        V_tensor = torch.tensor([V], dtype=torch.float32, requires_grad=True, device=device)
        alt_tensor = torch.tensor([alt], dtype=torch.float32, requires_grad=True, device=device)
        lift_req_tensor = torch.tensor([lift_req], dtype=torch.float32, requires_grad=True, device=device)
        
        # Retain gradients for non-leaf tensors (z_tensor becomes non-leaf due to unsqueeze)
        z_tensor.retain_grad()
        V_tensor.retain_grad()
        alt_tensor.retain_grad()
        lift_req_tensor.retain_grad()
        
        # Temporarily set model to training mode for gradient computation
        model.train()
        
        with torch.enable_grad():
            output = model(z_tensor, V_tensor, alt_tensor, lift_req_tensor)
            
            chord, span, Cl = output[0]
            
            # Retain gradients for non-leaf tensors
            chord.retain_grad()
            span.retain_grad()
            Cl.retain_grad()
            
            # Calculate atmospheric properties using differentiable operations
            # Standard atmosphere model (ISA) implemented with PyTorch
            
            # Constants
            g = 9.80665  # gravity [m/s^2]
            R = 287.0    # specific gas constant [J/(kg*K)]
            
            # Sea level conditions
            T0 = 288.15  # [K]
            p0 = 101325.0  # [Pa]
            rho0 = 1.225   # [kg/m^3]
            
            # Temperature lapse rate in troposphere
            L = -0.0065  # [K/m]
            
            # Calculate temperature at altitude
            T = T0 + L * alt_tensor
            
            # Calculate pressure using barometric formula
            p = p0 * (T / T0) ** (-g / (R * L))
            
            # Calculate density using ideal gas law
            rho_tensor = p / (R * T)
            
            # Calculate speed of sound
            gamma = 1.4  # ratio of specific heats for air
            a_tensor = torch.sqrt(gamma * R * T)
            
            # Calculate dynamic viscosity using Sutherland's law
            T_ref = 273.15  # reference temperature [K]
            mu_ref = 1.716e-5  # reference viscosity [Pa*s]
            S = 110.4  # Sutherland constant [K]
            mu_tensor = mu_ref * (T / T_ref) ** (3/2) * (T_ref + S) / (T + S)
            
            # Calculate lift using tensors to maintain gradient flow
            lift = 0.5 * rho_tensor * V_tensor**2 * Cl * span * chord
            
            lift.retain_grad()
        
        model.eval()
        
        # Calculate other values for display using the differentiable tensors
        Re = rho_tensor * V_tensor * chord / mu_tensor
        Ma = V_tensor / a_tensor
        lift_to_drag = Cl / 0.1  # Approximate L/D
        mass = chord * span * 0.1  # Approximate mass
        
        if z_tensor.grad is not None:
            z_tensor.grad.zero_()
        if V_tensor.grad is not None:
            V_tensor.grad.zero_()
        if alt_tensor.grad is not None:
            alt_tensor.grad.zero_()
        if lift_req_tensor.grad is not None:
            lift_req_tensor.grad.zero_()
        
        # Calculate gradients of lift with respect to all inputs
        try:
            lift.backward(retain_graph=True)
        except RuntimeError as e:
            print(f"Gradient calculation error: {e}")
        
        # Get gradient magnitudes with proper error handling
        def safe_grad_norm(tensor):
            if hasattr(tensor, 'grad') and tensor.grad is not None:
                grad_norm = torch.norm(tensor.grad).item()
                return grad_norm
            else:
                return 0.0
        
        grad_magnitudes = {
            'z': safe_grad_norm(z_tensor),
            'V': safe_grad_norm(V_tensor),
            'alt': safe_grad_norm(alt_tensor),
            'lift_req': safe_grad_norm(lift_req_tensor)
        }
        
        # Debug print to check gradient values
        print(f"Debug - Gradient magnitudes: {grad_magnitudes}")
        print(f"Debug - Lift value: {lift.item():.6f}")
        print(f"Debug - z_tensor grad exists: {z_tensor.grad is not None}")
        print(f"Debug - V_tensor grad exists: {V_tensor.grad is not None}")
        
        # Detach tensors for plotting (no gradients needed for display)
        chord_detached = chord.detach()
        span_detached = span.detach()
        Cl_detached = Cl.detach()
        lift_detached = lift.detach()
        
        plot_results(
            chord_detached.cpu().unsqueeze(0),
            span_detached.cpu().unsqueeze(0),
            Cl_detached.cpu().unsqueeze(0),
            lift_detached.cpu().unsqueeze(0),
            torch.tensor([lift_req]),
            Re.detach().cpu().unsqueeze(0),
            Ma.detach().cpu().unsqueeze(0),
            lift_to_drag.detach().cpu().unsqueeze(0),
            mass.detach().cpu().unsqueeze(0),
            grad_magnitudes
        )
    
    for z_slider in z_sliders:
        z_slider.on_changed(update)
    V_slider.on_changed(update)
    alt_slider.on_changed(update)
    log_lift_slider.on_changed(update)
    
    # Initial plot
    update(None)
    
    plt.figure(1)  # Make sure the main figure is active
    plt.show()

if __name__ == "__main__":
    plt.close('all')
    main()


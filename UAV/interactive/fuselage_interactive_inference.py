import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, Button
import torch
import json

# ------------------------------------------------------------
#              Add necessary paths for imports
# ------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir)) # Go up two levels to project root

if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.bridgesegment import BridgeSegment 
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.fuselage import Fuselage

# Import VAE class and constants
try:
    from UAV.subsystems.fuselage_model.fuselage_ae import VAE, LATENT_DIM, IO_DIM, fuselage_constants
except ImportError as e:
    print(f"Error importing fuselage_ae: {e}")
    print("Ensure the project root is in PYTHONPATH.")
    sys.exit(1)

# Define the columns expected from the generator output (must match training script)
all_columns = [
    'boundingbox_b_front', 'Z_roof_front', 'Z_floor_front',
    'dihedral_angle_front', 'wingbase_y_front',
    'grad_multiplier_front', 'boundingbox_b_rear', 'Z_roof_rear', 'Z_floor_rear',
    'dihedral_angle_rear', 'wingbase_x_rear', 'wingbase_y_rear', 'wingbase_z_rear',
    'delta_x_tip_nose', 'delta_z_top_bulge_nose',
]

if IO_DIM != len(all_columns):
    print(f"Error: IO_DIM ({IO_DIM}) in fuselage_ae.py does not match "
          f"the number of expected parameters ({len(all_columns)}).")
    sys.exit(1)

# Latent dimension for sliders
input_dim = LATENT_DIM

# ------------------------------------------------------------
#                    Load Model and Data
# ------------------------------------------------------------

def load_model_and_params():
    """Loads the VAE model and normalization parameters."""
    # Models are located in UAV/subsystems/fuselage_model
    models_dir = os.path.join(root_dir, 'UAV', 'subsystems', 'fuselage_model')
    
    # Assuming VAE model is saved as fuselage_vae.pth
    model_path = os.path.join(models_dir, 'fuselage_vae.pth')
    norm_params_path = os.path.join(models_dir, 'fuselage_norm_params.json')

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None, None, None
    if not os.path.exists(norm_params_path):
        print(f"Error: Normalization parameters file not found at {norm_params_path}")
        return None, None, None

    try:
        with open(norm_params_path, 'r') as f:
            norm_params = json.load(f)

        data_mean = torch.tensor(norm_params['mean'])
        data_std = torch.tensor(norm_params['std'])

        if len(data_mean) != IO_DIM or len(data_std) != IO_DIM:
             print(f"Error: Normalization parameter dimension mismatch. Expected {IO_DIM}, "
                   f"got mean={len(data_mean)}, std={len(data_std)}.")
             return None, None, None

        # LATENT_DIM and IO_DIM are passed to VAE constructor
        model = VAE(input_dim=IO_DIM, latent_dim=LATENT_DIM)

        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'))) # Ensure loading works without GPU
        model.eval()

        print("VAE model and normalization parameters loaded successfully!")
        return model, data_mean, data_std

    except Exception as e:
        print(f"Error loading model or parameters: {str(e)}")
        return None, None, None

# ------------------------------------------------------------
#                 Interactive Plotting Setup
# ------------------------------------------------------------

def create_interactive_plot(model, data_mean, data_std):
    """Creates the interactive plot with sliders."""

    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.grid(False) # Remove background grid

    # Set background to white and remove panes
    fig.patch.set_facecolor('white')
    ax.patch.set_facecolor('white')
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    # Adjust the main plot area to make room for sliders
    ax.set_position([0.30, 0.15, 0.65, 0.75])

    # Create text display for fuselage parameters (optional, can be large)
    # param_text = fig.text(0.5, 0.95, 'Generated Parameters:', fontsize=10, ha='center')

    # --- Sliders ---
    slider_width = 0.18
    slider_height = 0.015
    v_spacing = 0.025
    slider_start_x = 0.08
    slider_start_y = 0.85

    latent_sliders = []
    for i in range(input_dim):
        y_pos = slider_start_y - i * v_spacing
        slider_ax = fig.add_axes([slider_start_x, y_pos, slider_width, slider_height])
        slider = Slider(
            ax=slider_ax,
            label=f'z[{i}]',
            valmin=-3.0,
            valmax=3.0,
            valinit=0.0,
            valstep=0.1
        )
        latent_sliders.append(slider)

    # Resolution slider
    res_ax = fig.add_axes([slider_start_x, slider_start_y - (input_dim + 1) * v_spacing, slider_width, slider_height])
    s_res = Slider(res_ax, 'Resolution', 4, 30, valinit=10, valstep=1)

    # --- Denormalization Function ---
    def denormalize(normalized_values_tensor):
        mean = data_mean.to(normalized_values_tensor.device, dtype=normalized_values_tensor.dtype)
        std = data_std.to(normalized_values_tensor.device, dtype=normalized_values_tensor.dtype)
        # Avoid division by zero or very small std dev
        std = torch.clamp(std, min=1e-6)
        return normalized_values_tensor * std + mean

    # --- Update Function ---
    def update_plot(val):
        latent_values = [slider.val for slider in latent_sliders]
        latent_tensor = torch.tensor(latent_values, dtype=torch.float32).unsqueeze(0)

        # Generate normalized parameters using VAE's decoder
        with torch.no_grad():
            generated_params_norm = model.decode(latent_tensor)

        generated_params = denormalize(generated_params_norm).squeeze().numpy()

        params_dict = {name: float(value) for name, value in zip(all_columns, generated_params)}

        # Add fixed geometric parameters
        params_dict['grad_multiplier_rear'] = params_dict['grad_multiplier_front']

        # read remaining params_dict from fuselage_constants
        for key, value in fuselage_constants.items():
            params_dict[key] = value

            # expect front and rear bounding box a:
            params_dict['boundingbox_a_front'] = params_dict['boundingbox_b_front']/fuselage_constants['aspect_ratio_front']
            params_dict['boundingbox_a_rear'] = params_dict['boundingbox_b_rear']/fuselage_constants['aspect_ratio_rear']

        res = int(round(s_res.val))

        # --- Create Geometry Components ---
        try:
            # Front Primary Segment
            # Assuming wingbase_x and wingbase_z are 0 for the front segment as they are missing in data
            seg1_wingbase_xyz = [0.0, params_dict['wingbase_y_front'], 0.0]
            segment1 = PrimarySegment(
                boundingbox_dimensions=[params_dict['boundingbox_a_front'], params_dict['boundingbox_b_front']],
                Z_roof=params_dict['Z_roof_front'],
                Z_floor=params_dict['Z_floor_front'],
                dihedral_angle=params_dict['dihedral_angle_front'],
                wingbase_xyz=seg1_wingbase_xyz,
                grad_multiplier=params_dict['grad_multiplier_front']
            )

            # Rear Primary Segment
            seg2_wingbase_xyz = [params_dict['wingbase_x_rear'], params_dict['wingbase_y_rear'], params_dict['wingbase_z_rear']]
            segment2 = PrimarySegment(
                boundingbox_dimensions=[params_dict['boundingbox_a_rear'], params_dict['boundingbox_b_rear']],
                Z_roof=params_dict['Z_roof_rear'],
                Z_floor=params_dict['Z_floor_rear'],
                dihedral_angle=params_dict['dihedral_angle_rear'],
                wingbase_xyz=seg2_wingbase_xyz,
                grad_multiplier=params_dict['grad_multiplier_rear']
            )

            # Nose Segment (attached to front segment)
            # dir=1 means pointing forward (positive x)
            nose = NoseTailSegment(
                segment1.upper_bezier_curve,
                segment1.lower_bezier_curve,
                segment1.boundingbox_curve,
                segment1.boundingbox_dimensions[1], # height of front segment BB
                segment1.wingbase_xyz[0],           # x-offset origin for nose (use front segment's x)
                params_dict['grad_multiplier_x_1_nose'],
                params_dict['delta_x_tip_nose'],
                params_dict['delta_z_tip_nose'],
                params_dict['delta_z_top_bulge_nose'],
                params_dict['delta_z_bottom_bulge_nose'],
                params_dict['delta_y_bulge_nose'],
                dir=1,
                bulge_factor=params_dict['bulge_factor_nose']
            )

            # Fuselage (contains Bridge internally)
            fuselage = Fuselage(
                segment1, segment2, nose,
                params_dict['grad_multiplier_x1_bridge'],
                params_dict['grad_multiplier_x2_bridge']
            )

        except Exception as e:
            print(f"Error creating geometry components: {e}")
            # Optionally display error on the plot
            ax.clear()
            ax.text2D(0.5, 0.5, f"Error creating geometry:\\n{e}", ha='center', va='center', color='red', transform=ax.transAxes)
            fig.canvas.draw_idle()
            return # Stop update if geometry fails

        # --- Plotting ---
        ax.clear()
        ax.grid(False)

        # Set background and panes again after clearing
        ax.patch.set_facecolor('white')
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('w')
        ax.yaxis.pane.set_edgecolor('w')
        ax.zaxis.pane.set_edgecolor('w')

        # Plot Fuselage (Primary Segments + Bridge)
        try:
            figure_width = fig.get_figwidth()
            surf_fuselage = fuselage.getFuselageSurface(ax, res, figure_width=figure_width)
        except Exception as e:
            print(f"Error plotting fuselage surface: {e}")


        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        ax.set_title('Interactive Fuselage Generator (VAE)')

        # --- Set Plot Limits and Aspect Ratio ---
        limit = 2.0
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_zlim(-limit, limit)

        ax.set_box_aspect([1, 1, 1]) # Equal aspect ratio

        # Set consistent view angle
        ax.view_init(elev=20, azim=45)
        ax.set_proj_type('ortho')

        # Update the parameter text display (optional)
        # param_str = " | ".join([f"{k}: {v:.2f}" for k, v in params_dict.items()])
        # param_text.set_text(param_str[:150] + "..." if len(param_str) > 150 else param_str) # Keep it short

        fig.canvas.draw_idle()

    # --- Connect Sliders and Buttons ---
    for slider in latent_sliders:
        slider.on_changed(update_plot)
    s_res.on_changed(update_plot)

    # --- Initial Plot ---
    update_plot(None)

    plt.show()


# ------------------------------------------------------------
#                       Main Execution
# ------------------------------------------------------------

if __name__ == "__main__":
    print("Starting Fuselage Interactive Inference (VAE)...")
    model, data_mean, data_std = load_model_and_params()

    if model and data_mean is not None and data_std is not None:
        create_interactive_plot(model, data_mean, data_std)
    else:
        print("Exiting due to loading errors.")


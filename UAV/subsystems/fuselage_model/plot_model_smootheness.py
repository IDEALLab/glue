import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
import json
import argparse

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # running via exec(), no __file__
    script_dir = os.path.join(os.getcwd(), 'UAV', 'subsystems', 'fuselage_model')

proj_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.fuselage_model.fuselage_ae import VAE, LATENT_DIM, IO_DIM, fuselage_constants

from UAV.experiments_postprocess.latex_params import rc_params, color_map, column_width

OUTPUT_DIMENSIONS = {
    'boundingbox_b_front': 0,
    'Z_roof_front': 1,
    'Z_floor_front': 2,
    'dihedral_angle_front': 3,
    'wingbase_y_front': 4,
    'grad_multiplier_front': 5,
    'boundingbox_b_rear': 6,
    'Z_roof_rear': 7,
    'Z_floor_rear': 8,
    'dihedral_angle_rear': 9,
    'wingbase_x_rear': 10,
    'wingbase_y_rear': 11,
    'wingbase_z_rear': 12,
    'delta_x_tip_nose': 13,
    'delta_z_top_bulge_nose': 14
}

OUTPUT_LABELS = {
    'boundingbox_b_front': 'Front Bounding Box Width [m]',
    'Z_roof_front': 'Front Roof Height [m]',
    'Z_floor_front': 'Front Floor Height [m]',
    'dihedral_angle_front': 'Front Dihedral Angle [°]',
    'wingbase_y_front': 'Front Fuselage Width [m]',
    'grad_multiplier_front': 'Front Gradient Multiplier [-]',
    'boundingbox_b_rear': 'Rear Bounding Box Width [m]',
    'Z_roof_rear': 'Rear Roof Height [m]',
    'Z_floor_rear': 'Rear Floor Height [m]',
    'dihedral_angle_rear': 'Dihedral Angle Rear [°]',
    'wingbase_x_rear': 'Rear Wing Base X [m]',
    'wingbase_y_rear': 'Rear Fuselage Width [m]',
    'wingbase_z_rear': 'Rear Wing Base Z [m]',
    'delta_x_tip_nose': 'Nose Tip X Offset [m]',
    'delta_z_top_bulge_nose': 'Nose Top Bulge Z [m]'
}

LATENT_DIMENSIONS = {
    '0': 0,
    '1': 1,
    '2': 2,
    '3': 3
}

def plot_fuselage_smoothness(output, latent, model_type='both', latent_range=[-3.5, 3.5], n_points=10000, 
                           save_plot=True, show_plot=True, figsize=(2, 1.3)):
    
    if output not in OUTPUT_DIMENSIONS:
        print(f"Error: Invalid output dimension '{output}'")
        print(f"Available outputs: {list(OUTPUT_DIMENSIONS.keys())}")
        return
        
    if latent not in LATENT_DIMENSIONS:
        print(f"Error: Invalid latent dimension '{latent}'")
        print(f"Available latent dimensions: {list(LATENT_DIMENSIONS.keys())}")
        return
    
    output_idx = OUTPUT_DIMENSIONS[output]
    latent_idx = LATENT_DIMENSIONS[latent]
    
    latent_values = torch.linspace(latent_range[0], latent_range[1], n_points)
    
    # other latents stay at 0
    base_latent = torch.zeros(n_points, LATENT_DIM)
    base_latent[:, latent_idx] = latent_values
    
    models_to_load = []
    if model_type in ['SN', 'both']:
        models_to_load.append(('SN', 'fuselage_vae.pth', 'fuselage_norm_params.json'))
    if model_type in ['noSN', 'both']:
        models_to_load.append(('no SN', 'fuselage_vae_noSN.pth', 'fuselage_norm_params_noSN.json'))
    
    plt.rcParams.update(rc_params)
    
    fig_width, fig_height = figsize
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    colors = ['#1a365d', '#ff6b6b']  # dark blue SN, light red no SN
    line_styles = ['-.', '-']
    
    all_output_ranges = []
    
    for i, (model_name, model_file, norm_file) in enumerate(models_to_load):
        model_path = os.path.join(script_dir, model_file)
        norm_path = os.path.join(script_dir, norm_file)
        
        print(f"Loading {model_name} model from {model_path}")
        use_spectral_norm = (model_name == 'SN')
        model = VAE(input_dim=IO_DIM, latent_dim=LATENT_DIM, use_spectral_norm=use_spectral_norm)
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        
        print(f"Loading normalization parameters from {norm_path}")
        with open(norm_path, 'r') as f:
            norm_params = json.load(f)
        
        data_mean = torch.tensor(norm_params['mean'], dtype=torch.float32)
        data_std = torch.tensor(norm_params['std'], dtype=torch.float32)
        
        with torch.no_grad():
            outputs = model.decode(base_latent)
            outputs_denorm = outputs * data_std + data_mean
            output_values = outputs_denorm[:, output_idx].numpy()
        
        label = f'{model_name}'
        ax.plot(latent_values.numpy(), output_values, color=colors[i % len(colors)], 
                linestyle=line_styles[i % len(line_styles)], label=label, linewidth=0.8)
        
        all_output_ranges.append(output_values)
        
    
    ax.set_xlabel(f'$z_{{F,{latent_idx}}}$')
    ax.set_ylabel(OUTPUT_LABELS[output])
    ax.legend(frameon=False)
    
    fig.set_size_inches(fig_width, fig_height)
    
    fig.tight_layout()
    
    if save_plot:
        output_name = output.replace('_', '')
        filename = f"fuselage_smoothness_{output_name}_latent{latent}_{model_type}.pdf"
        
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        filepath = os.path.join(plots_dir, filename)
        fig.savefig(filepath, dpi=300)
        
        print(f"Saved plot to: {filepath}")
        print(f"Figure size: {fig.get_size_inches()} inches")
    
    if show_plot:
        plt.show()
        
    return fig, ax

def main():
    parser = argparse.ArgumentParser(description='Plot fuselage model output vs latent input')
    
    parser.add_argument('--output', type=str, required=True,
                       help='Output dimension to plot (y-axis)')
    
    parser.add_argument('--latent', type=str, required=True,
                       help='Latent dimension to vary (x-axis)')
    
    parser.add_argument('--model_type', type=str, choices=['SN', 'noSN', 'both'], default='both',
                       help='Model type: SN (spectral norm), noSN (no spectral norm), or both (default: both)')
    
    parser.add_argument('--latent_range', type=float, nargs=2, default=[-3.5, 3.5],
                       help='Range for latent dimension variation (default: -3.5 3.5)')
    parser.add_argument('--n_points', type=int, default=10000,
                       help='Number of points to plot (default: 10000)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[2, 1.3],
                       help='Figure size in inches: width height (default: 2 1.3)')
    
    args = parser.parse_args()
    
    plot_fuselage_smoothness(
        output=args.output,
        latent=args.latent,
        model_type=args.model_type,
        latent_range=args.latent_range,
        n_points=args.n_points,
        figsize=tuple(args.figsize)
    )

if __name__ == "__main__":
    main()

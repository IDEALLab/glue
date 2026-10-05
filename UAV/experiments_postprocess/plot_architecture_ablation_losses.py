"""
Plot architecture ablation study results showing mean with min-max envelope
for different loss components across 4 architectures.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from UAV.experiments_postprocess.latex_params import text_width, rc_params

# Default architecture styles
DEFAULT_ARCH_STYLES = {
    'arch1': {
        'color': '#4863E0',
        'linestyle': '--',
        'label': 'Arch-1'
    },
    'arch2': {
        'color': '#AA4499',
        'linestyle': '-.',
        'label': 'Arch-2'
    },
    'arch3': {
        'color': '#44AA99',
        'linestyle': ':',
        'label': 'Arch-3'
    },
    'arch4': {
        'color': '#DDCC77',
        'linestyle': ':',
        'label': 'Arch-4'
    }
}

# Default metrics to plot (filename, column_name, ylabel_latex, arch1_column_name, arch234_column_name)
DEFAULT_METRICS = [
    ('O-mass', 'O_mass', r'$\mathcal{L}_{\mathrm{perf}}$', 'performance_loss', 'O_mass'),
    ('DPP', 'DPP', r'$\mathcal{L}_{\mathrm{DPP}}$', 'DPP_loss', 'DPP_loss'),
    ('C-lift', 'C_lift', r'$C_{\mathrm{lift}}$', 'lift_loss', 'lift_loss'),
    ('C-boxpl', 'C_boxpl', r'$C_{\mathrm{box-pl}}$', 'box_pl_loss', 'box_pl_loss'),
    ('C-wx', 'C_wx', r'$C_{\mathrm{wx}}$', 'wingxyz_loss', 'wingxyz_loss'),
    ('C-di', 'C_di', r'$C_{\mathrm{di}}$', 'dihedral_loss', 'dihedral_loss')
]


def load_architecture_data(base_path, metric_filename, arch1_column_name, arch234_column_name):
    """Load data for all architectures for a given metric."""
    
    arch1_path = base_path / f"arch1-0.1-1-{metric_filename}.csv"
    arch1_df = pd.read_csv(arch1_path)
    
    arch234_path = base_path / f"arch234-0.1-1-{metric_filename}.csv"
    arch234_df = pd.read_csv(arch234_path)
    
    arch1_cols = [col for col in arch1_df.columns if arch1_column_name in col]
    
    mean_col_arch1 = [col for col in arch1_cols if '__MIN' not in col and '__MAX' not in col][0]
    min_col_arch1 = [col for col in arch1_cols if '__MIN' in col][0]
    max_col_arch1 = [col for col in arch1_cols if '__MAX' in col][0]
    
    arch1_data = {
        'step': arch1_df['Step'].values,
        'mean': arch1_df[mean_col_arch1].values,
        'min': arch1_df[min_col_arch1].values,
        'max': arch1_df[max_col_arch1].values
    }
    
    # Extract arch2, arch3, arch4 data from arch234 file
    # arch2 is "1b-no-custom-init", arch3 is "arch3-test", arch4 is "arch4-test"
    arch_data = {'arch1': arch1_data}
    
    for arch_name, arch_key in [('arch2', '1b-no-custom-init'), 
                                  ('arch3', 'arch3-test'), 
                                  ('arch4', 'arch4-test')]:
        arch_cols = [col for col in arch234_df.columns if arch_key in col]
        
        if not arch_cols:
            raise ValueError(f"No columns found for architecture '{arch_key}' in {arch234_path}. "
                           f"Available columns: {list(arch234_df.columns)}")
        
        mean_cols = [col for col in arch_cols if '__MIN' not in col and '__MAX' not in col]
        min_cols = [col for col in arch_cols if '__MIN' in col]
        max_cols = [col for col in arch_cols if '__MAX' in col]
        
        if not mean_cols:
            raise ValueError(f"No mean column found for architecture '{arch_key}' in {arch234_path}. "
                           f"Columns matching '{arch_key}': {arch_cols}. "
                           f"This may indicate a malformed CSV file.")
        
        mean_col = mean_cols[0]
        min_col = min_cols[0]
        max_col = max_cols[0]
        
        arch_data[arch_name] = {
            'step': arch234_df['Step'].values,
            'mean': arch234_df[mean_col].values,
            'min': arch234_df[min_col].values,
            'max': arch234_df[max_col].values
        }
    
    return arch_data


def smooth_data(data, window_size=100):
    return uniform_filter1d(data, size=window_size, mode='nearest')


def plot_architecture_ablation(data_dir, 
                              height_cm=15,
                              smoothing_window=100,
                              linewidth=1.5,
                              show_minmax_lines=False,
                              arch_styles=None,
                              metrics=None,
                              output_path=None):
    """6-subplot figure of the ablation losses, mean with min-max band. Returns (fig, axes)."""
    
    plt.rcParams.update(rc_params)
    
    if arch_styles is None:
        arch_styles = DEFAULT_ARCH_STYLES
    if metrics is None:
        metrics = DEFAULT_METRICS
    
    data_dir = Path(data_dir)
    
    # Convert cm to inches
    width_in = text_width / 2.54
    height_in = height_cm / 2.54
    
    fig, axes = plt.subplots(3, 2, figsize=(width_in, height_in), sharex=True)
    axes = axes.flatten()
    
    for idx, (metric_file, metric_col, ylabel_latex, arch1_col, arch234_col) in enumerate(metrics):
        ax = axes[idx]
        
        arch_data = load_architecture_data(data_dir, metric_file, arch1_col, arch234_col)
        
        for arch_name in ['arch1', 'arch2', 'arch3', 'arch4']:
            data = arch_data[arch_name]
            style = arch_styles[arch_name]
            
            steps = data['step']
            mean = data['mean']
            min_val = data['min']
            max_val = data['max']
            
            mean_smooth = smooth_data(mean, window_size=smoothing_window)
            
            # Plot unsmoothed mean with low alpha
            ax.plot(steps, mean, 
                   color=style['color'],
                   linestyle=style['linestyle'],
                   linewidth=linewidth,
                   alpha=0.2)
            
            ax.plot(steps, mean_smooth, 
                   color=style['color'],
                   linestyle=style['linestyle'],
                   linewidth=linewidth,
                   alpha=1.0,
                   label=style['label'])
            
            # Optionally plot min/max lines
            if show_minmax_lines:
                min_smooth = smooth_data(min_val, window_size=smoothing_window)
                max_smooth = smooth_data(max_val, window_size=smoothing_window)
                
                ax.plot(steps, min_smooth,
                       color=style['color'],
                       linestyle=style['linestyle'],
                       linewidth=linewidth * 0.5,
                       alpha=0.5)
                ax.plot(steps, max_smooth,
                       color=style['color'],
                       linestyle=style['linestyle'],
                       linewidth=linewidth * 0.5,
                       alpha=0.5)
        
        # Formatting
        # Only show x-axis label on bottom row
        if idx >= 4:
            ax.set_xlabel('Epoch', fontsize=rc_params['axes.labelsize'])
        ax.set_ylabel(ylabel_latex, fontsize=rc_params['axes.labelsize'])
        
        if idx < 1:  # only show legend on first subplot
            ax.legend(loc='best', fontsize=6, frameon=False)
        
        # Use log scale for all metrics except DPP
        if metric_file != 'DPP':
            ax.set_yscale('log')
    
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {output_path}")
    
    return fig, axes


def main():
    """Example usage when running as a script."""
    script_dir = Path(__file__).parent
    data_dir = script_dir / 'architecture_ablation_losses'
    output_dir = script_dir / 'figures'
    output_dir.mkdir(exist_ok=True)
    
    output_path = output_dir / 'architecture_ablation.pdf'
    
    fig, axes = plot_architecture_ablation(
        data_dir=data_dir,
        height_cm=15,
        smoothing_window=100,
        linewidth=1.5,
        show_minmax_lines=False,
        output_path=output_path
    )
    
    plt.show()
    
    return fig, axes


if __name__ == '__main__':
    main()


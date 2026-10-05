import matplotlib.pyplot as plt
import numpy as np
import torch
import os

# ------------------------------------------------------------
#              LaTeX Document Sizing Parameters
# ------------------------------------------------------------

columnsep = 0.75     # cm           # space between the two columns

# Resulting widths for figures
text_width = 16.45  # cm
column_width = (text_width - columnsep) / 2

# ------------------------------------------------------------
#                    Fonts for Plots
# ------------------------------------------------------------

# Use Helvetica on mac, otherwise (e.g. on cluster) fallback to DejaVu Sans, Arial, Liberation Sans, sans-serif is allowed
font = {'family': 'Helvetica', 'size': 11} if torch.backends.mps.is_available() else {'family': ['Helvetica', 'DejaVu Sans', 'Arial', 'Liberation Sans', 'sans-serif'], 'size': 11}

rc_params = {
    'font.family': font['family'],
    'font.size': font['size'],
    'axes.labelsize': 7,
    'axes.titlesize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 8,
    'figure.dpi': 400,
    'savefig.dpi': 400,
    'figure.figsize': (column_width/2.54, column_width/2.54 * 0.8), # Cm to inches
}

# ------------------------------------------------------------
#              Color Map for Plots
# ------------------------------------------------------------

colormap = plt.get_cmap('tab20b').colors

color_map = {
    "bayesopt":         colormap[10],
    "bayesopt_turbo":    colormap[10],
    "bayesopt_vanilla":  colormap[8],
    "alm_gd":            colormap[16],
    "joint_model":       colormap[0],
    "joint_model_full":  colormap[0],
    "joint_model_spec":  colormap[2],
    "cvae":              '#006400',
    "vae":               '#00008B',
    "do_gan":            'grey',
    "mdd_gan":           '#FF8C00',
    "ot_gan":           '#9400D3',
    "ddpm":              '#8B0000',
}

# test color map
if False:
    plt.scatter(range(20), np.ones(20), c=colormap)
    plt.xticks(range(20), range(20))
    plt.show()

# ------------------------------------------------------------
#              Experiment Label Definition
# ------------------------------------------------------------

def get_experiment_label(experiment_name, case, custom_label=None):
    if custom_label is not None:
        return custom_label
    if 'alm_vae' in experiment_name:
        return 'ALM-GD + VAE'
    elif 'alm' in experiment_name:
        return 'ALM-GD'
    elif 'bayesopt_vanilla' in experiment_name:
        return 'Vanilla BO'
    elif 'bayesopt_turbo' in experiment_name:
        return 'TuRBO'
    elif 'joint_model' in experiment_name:
        if case.endswith('a'):
            return 'Joint Model'
        elif case.endswith('b'):
            return 'Joint Model'
    return experiment_name


# ------------------------------------------------------------
#                Plot Marker Definition
# ------------------------------------------------------------

marker_map = {
    "bayesopt":          'P',
    "joint_model":       'X',
    "joint_model_full":  'o',
    "joint_model_spec":  'X',
    "alm_gd":            's',
    "bayesopt_vanilla":  'D',
    "bayesopt_turbo":    'P',
    "cvae":              'v',
    "vae":               '<',
    "do_gan":            '>',
    "mdd_gan":           '*',
    "ot_gan":            'h',
    "ddpm":              '^',
}

line_map = {
    "bayesopt":          '-.',
    "joint_model":       '--',
    "joint_model_full":  '-',
    "joint_model_spec":  '--',
    "alm_gd":            '-.',
    "bayesopt_vanilla":  '-.',
    "bayesopt_turbo":    '-.',
    "cvae":              '-',
    "vae":               '--',
    "do_gan":            ':',
    "mdd_gan":           '-.',
    "ot_gan":           '-',
    "ddpm":              ':',
}


# ------------------------------------------------------------
#        DPP Parameters for Plot Diversity Comparison
# ------------------------------------------------------------

dpp_batch = 35         # always compare 50 samples
dpp_evals = 20         # take random dpp_batch samples + compute dpp loss a total of 10 times
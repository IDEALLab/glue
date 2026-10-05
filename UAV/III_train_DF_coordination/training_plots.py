import matplotlib.pyplot as plt
import numpy as np
import torch

from coordination_model import (
    wingbase1_y_lim, wingbase1_dihedral_lim, 
    wingbase2_x_lim, wingbase2_y_lim, wingbase2_z_lim, wingbase2_dihedral_lim,
    internals_x_pos_scale, internals_z_pos_scale
)

# ------------------------------------------------------------
#                       Helpers
# ------------------------------------------------------------

def _as_numpy_1d(array_like):
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


def moving_average(data, window_size: int):
    arr = _as_numpy_1d(data)
    if arr.size == 0:
        return arr
    if window_size <= 1 or arr.size < window_size:
        # Fall back to raw series when too short for convolution
        return arr.astype(float)
    return np.convolve(arr, np.ones(window_size) / window_size, mode='valid')


def _weight_scalar(weight_like):
    """Scalar weight from a scalar or a history (last value)."""
    # Torch / numpy arrays
    if hasattr(weight_like, 'mean') and callable(getattr(weight_like, 'mean')):
        try:
            val = weight_like.mean()
            # For torch tensors
            if isinstance(val, torch.Tensor):
                return float(val.item())
            return float(val)
        except Exception:
            pass
    # Generic sequences
    try:
        arr = _as_numpy_1d(weight_like)
        if arr.size == 0:
            return 1.0
        return float(arr[-1])
    except Exception:
        # Fallback: assume scalar
        try:
            return float(weight_like)
        except Exception:
            return 1.0


def _align_to_common_length(series_list):
    """Trim all 1D arrays to the same minimal length (from the end)."""
    clean_series = [np.asarray(s, dtype=float) for s in series_list if s is not None and len(s) > 0]
    if not clean_series:
        return [], 0
    min_len = min(len(s) for s in clean_series)
    aligned = [s[-min_len:] for s in clean_series]
    return aligned, min_len


# ------------------------------------------------------------
#              Live Plotting During Training
# ------------------------------------------------------------

def plot_losses(
    loss_history,
    bb_constraint_history,
    wingbase_xyz_constraint_history,
    dihedral_angle_constraint_history,
    adequate_lift_loss_history,
    DPP_loss_history,
    wing_DPP_loss_history,
    fuselage_DPP_loss_history,
    internals_DPP_loss_history,
    mi_loss_history,
    box_pl_loss_history,
    performance_loss_history,
    λ_bb_history,
    λ_wingbase_xyz_history,
    λ_dihedral_angle_history,
    λ_adequate_lift,
    λ_DPP,
    λ_wing_DPP,
    λ_fuselage_DPP,
    λ_internals_DPP,
    λ_box_pl, 
    λ_mi,
    λ_performance,
    adequate_lift_loss_history_nt=None,
    wingbase_xyz_constraint_history_nt=None,
    dihedral_angle_constraint_history_nt=None,
    gradient_norm_history=None,
    lr_history=None,
    default_window_size: int = 25
    ):

    # 4x3 subplots
    fig, axes = plt.subplots(4, 3, figsize=(30, 20), sharex=True)

    # Local MA for convenience
    def MA(x):
        return moving_average(x, window_size=default_window_size)

    # Total Loss
    axes[0,0].plot(loss_history, label='Train Loss', color='black', alpha=0.3)
    axes[0,0].plot(MA(loss_history), label='MA Train Loss', color='black')
    axes[0,0].legend()
    axes[0,0].set_ylabel('Loss')
    axes[0,0].set_yscale('log')

    # Bounding Box Constraint
    axes[0,1].plot(bb_constraint_history, label='BB Constraint', color='darkred', alpha=0.3)
    axes[0,1].plot(MA(bb_constraint_history), label='MA BB Constraint', color='darkred')
    axes[0,1].legend()
    axes[0,1].set_ylabel('Loss')
    axes[0,1].set_yscale('log')

    # Position Constraints
    axes[0,2].plot(wingbase_xyz_constraint_history, label='Wingbase XYZ', color='darkblue', alpha=0.3)
    axes[0,2].plot(MA(wingbase_xyz_constraint_history), label='MA Wingbase XYZ', color='darkblue')
    if wingbase_xyz_constraint_history_nt is not None and len(wingbase_xyz_constraint_history_nt):
        axes[0,2].plot(wingbase_xyz_constraint_history_nt, label='Wingbase XYZ (non-tol)', color='darkblue', alpha=0.1, linestyle='--')
        axes[0,2].plot(MA(wingbase_xyz_constraint_history_nt), label='MA Wingbase XYZ (non-tol)', color='darkblue', linestyle='--')
    axes[0,2].plot(dihedral_angle_constraint_history, label='Dihedral Angle', color='darkgreen', alpha=0.3)
    axes[0,2].plot(MA(dihedral_angle_constraint_history), label='MA Dihedral Angle', color='darkgreen')
    if dihedral_angle_constraint_history_nt is not None and len(dihedral_angle_constraint_history_nt):
        axes[0,2].plot(dihedral_angle_constraint_history_nt, label='Dihedral (non-tol)', color='darkgreen', alpha=0.1, linestyle='--')
        axes[0,2].plot(MA(dihedral_angle_constraint_history_nt), label='MA Dihedral (non-tol)', color='darkgreen', linestyle='--')
    axes[0,2].legend()
    axes[0,2].set_ylabel('Loss')
    axes[0,2].set_yscale('log')
    axes[0,2].set_xlabel('Epoch')

    # Adequate Lift Loss
    axes[1,0].plot(adequate_lift_loss_history, label='Adequate Lift', color='purple', alpha=0.3)
    axes[1,0].plot(MA(adequate_lift_loss_history), label='MA Adequate Lift', color='purple')
    if adequate_lift_loss_history_nt is not None and len(adequate_lift_loss_history_nt):
        axes[1,0].plot(adequate_lift_loss_history_nt, label='Adequate Lift (non-tol)', color='purple', alpha=0.1, linestyle='--')
        axes[1,0].plot(MA(adequate_lift_loss_history_nt), label='MA Adequate Lift (non-tol)', color='purple', linestyle='--')
    axes[1,0].legend()
    axes[1,0].set_ylabel('Loss')
    axes[1,0].set_yscale('log')

    # DPP Loss (Diversity)
    axes[1,1].plot(DPP_loss_history, label='Fuselage DPP Loss', color='orangered', alpha=0.3)
    axes[1,1].plot(MA(DPP_loss_history), label='MA Fuselage DPP Loss', color='orangered')
    axes[1,1].plot(wing_DPP_loss_history, label='Wing DPP Loss', color='darkcyan', alpha=0.3)
    axes[1,1].plot(MA(wing_DPP_loss_history), label='MA Wing DPP Loss', color='darkcyan')
    axes[1,1].plot(fuselage_DPP_loss_history, label='Fuselage DPP Loss', color='yellow', alpha=0.3)
    axes[1,1].plot(MA(fuselage_DPP_loss_history), label='MA Fuselage DPP Loss', color='yellow')
    axes[1,1].plot(internals_DPP_loss_history, label='Internals DPP Loss', color='magenta', alpha=0.3)
    axes[1,1].plot(MA(internals_DPP_loss_history), label='MA Internals DPP Loss', color='magenta')
    axes[1,1].legend()
    axes[1,1].set_ylabel('Loss')

    # Gradient Norm Stack Plot
    if gradient_norm_history and len(gradient_norm_history) > 1:
        epochs = [entry[0] for entry in gradient_norm_history]
        gradient_data = [entry[1] for entry in gradient_norm_history]

        loss_components = ['bb_loss', 'lift_loss', 'DPP_loss', 'wing_DPP_loss', 'fuselage_DPP_loss', 'internals_DPP_loss', 'mi_loss', 'box_pl_loss', 'performance_loss']
        colors = ['darkred', 'purple', 'orangered', 'darkcyan', 'yellow', 'magenta', 'crimson', 'saddlebrown', 'orange']
        labels_local = ['BB Loss', 'Lift', 'DPP', 'Wing DPP', 'Fuselage DPP', 'Internals DPP', 'MI Loss', 'Box PL', 'Performance']

        window_size = 4

        epochs_smoothed = moving_average(epochs, window_size=window_size)

        gradient_norms = {comp: [] for comp in loss_components}
        for entry in gradient_data:
            for comp in loss_components:
                gradient_norms[comp].append(entry.get(comp, 0.0))

        stack_data = []
        for comp in loss_components:
            smoothed_norms = moving_average(np.array(gradient_norms[comp]), window_size=window_size)
            stack_data.append(smoothed_norms)

        stack_data = np.array(stack_data)
        for i in range(stack_data.shape[1]):
            total = np.sum(stack_data[:, i])
            if total > 0:
                stack_data[:, i] /= total

        axes[1,2].stackplot(epochs_smoothed, stack_data, labels=labels_local, colors=colors, alpha=0.6)
        axes[1,2].set_ylabel('Gradient Norm Fraction')
        axes[1,2].set_xlabel('Epoch')
        axes[1,2].set_title('Gradient Norm Distribution')
        handles, labels_out = axes[1,2].get_legend_handles_labels()
        axes[1,2].legend(handles[::-1], labels_out[::-1], loc='upper right')
    
    # grad norm stack, wing xyz + dihedral only
    if gradient_norm_history and len(gradient_norm_history) > 1:
        epochs = [entry[0] for entry in gradient_norm_history]
        gradient_data = [entry[1] for entry in gradient_norm_history]

        loss_components = ['wx_loss', 'di_loss']
        colors = ['darkblue', 'darkgreen']
        labels_local = ['Wing XYZ', 'Dihedral']

        window_size = 4

        epochs_smoothed = moving_average(epochs, window_size=window_size)

        gradient_norms = {comp: [] for comp in loss_components}
        for entry in gradient_data:
            for comp in loss_components:
                gradient_norms[comp].append(entry.get(comp, 0.0))

        stack_data = []
        for comp in loss_components:
            smoothed_norms = moving_average(np.array(gradient_norms[comp]), window_size=window_size)
            stack_data.append(smoothed_norms)

        stack_data = np.array(stack_data)
        for i in range(stack_data.shape[1]):
            total = np.sum(stack_data[:, i])
            if total > 0:
                stack_data[:, i] /= total

        axes[2,0].stackplot(epochs_smoothed, stack_data, labels=labels_local, colors=colors, alpha=0.6)
        axes[2,0].set_ylabel('Gradient Norm Fraction')
        axes[2,0].set_xlabel('Epoch')
        axes[2,0].set_title('Wing Placement Gradient Norm Distribution')
        handles, labels_out = axes[2,0].get_legend_handles_labels()
        axes[2,0].legend(handles[::-1], labels_out[::-1], loc='upper right')
    else:
        print("No gradient norm data available. Did not plot gradient norm stack plot.")

    # Box Placement Loss
    axes[1,0].plot(box_pl_loss_history, label='Box Placement Loss', color='saddlebrown', alpha=0.3)
    axes[1,0].plot(MA(box_pl_loss_history), label='MA Box Placement Loss', color='saddlebrown')
    axes[1,0].legend()
    axes[1,0].set_yscale('log')
    axes[1,0].set_ylabel('Loss')
    axes[1,0].set_xlabel('Epoch')

    # Performance Loss
    axes[2,2].plot(performance_loss_history, label='Performance Loss', color='orange', alpha=0.3)
    axes[2,2].plot(MA(performance_loss_history), label='MA Performance Loss', color='orange')
    axes[2,2].legend()
    axes[2,2].set_ylabel('Loss')
    axes[2,2].set_yscale('log')
    axes[2,2].set_xlabel('Epoch')

    # --------------------------------------------------------
    # Stacked moving average Losses, scaled by weights
    # --------------------------------------------------------

    # Pre-weighted constraints (historical λ applied per-step, then MA)
    ma_bb = MA(np.array(λ_bb_history) * np.array(bb_constraint_history))
    ma_wingbase_xyz = MA(np.array(λ_wingbase_xyz_history) * np.array(wingbase_xyz_constraint_history))
    ma_dihedral = MA(np.array(λ_dihedral_angle_history) * np.array(dihedral_angle_constraint_history))

    # Plain MAs for the rest
    ma_lift = MA(adequate_lift_loss_history)
    ma_DPP = MA(DPP_loss_history)
    ma_wing_DPP = MA(wing_DPP_loss_history)
    ma_fuselage_DPP = MA(fuselage_DPP_loss_history)
    ma_internals_DPP = MA(internals_DPP_loss_history)
    ma_mi = MA(mi_loss_history)
    ma_box_pl = MA(box_pl_loss_history)
    ma_performance = MA(performance_loss_history)

    # Scalar weights (use last if sequences)
    w_lift = _weight_scalar(λ_adequate_lift)
    w_DPP = _weight_scalar(λ_DPP)
    w_wing_DPP = _weight_scalar(λ_wing_DPP)
    w_fuselage_DPP = _weight_scalar(λ_fuselage_DPP)
    w_internals_DPP = _weight_scalar(λ_internals_DPP)
    w_mi = _weight_scalar(λ_mi)
    w_box_pl = _weight_scalar(λ_box_pl)
    w_performance = _weight_scalar(λ_performance)

    # Apply weights
    weighted_ma_bb = ma_bb
    weighted_ma_wingbase_xyz = ma_wingbase_xyz
    weighted_ma_dihedral = ma_dihedral
    weighted_ma_lift = w_lift * ma_lift
    weighted_ma_DPP = w_DPP * ma_DPP
    weighted_ma_wing_DPP = w_wing_DPP * ma_wing_DPP
    weighted_ma_fuselage_DPP = w_fuselage_DPP * ma_fuselage_DPP
    weighted_ma_internals_DPP = w_internals_DPP * ma_internals_DPP
    weighted_ma_mi = w_mi * ma_mi
    weighted_ma_box_pl = w_box_pl * ma_box_pl
    weighted_ma_performance = w_performance * ma_performance

    # Align all to common length
    stack_series, min_len = _align_to_common_length([
        weighted_ma_bb,
        weighted_ma_wingbase_xyz,
        weighted_ma_dihedral,
        weighted_ma_lift,
        weighted_ma_DPP,
        weighted_ma_wing_DPP,
        weighted_ma_fuselage_DPP,
        weighted_ma_internals_DPP,
        weighted_ma_mi,
        weighted_ma_box_pl,
        weighted_ma_performance,
    ])

    if min_len > 0:
        stack_data = np.vstack(stack_series)
        # Normalize each epoch to sum to 1
        column_sums = stack_data.sum(axis=0)
        nonzero = column_sums > 0
        stack_data[:, nonzero] = stack_data[:, nonzero] / column_sums[nonzero]
        x_ma = np.arange(min_len)

        stack_labels = [
            'MA BB',
            'MA Wingbase XYZ',
            'MA Dihedral',
            'MA Lift',
            'MA DPP Loss',
            'MA Wing DPP Loss',
            'MA Fuselage DPP Loss',
            'MA Internals DPP Loss',
            'MA MI Loss',
            'MA Box Placement Loss',
            'MA Performance Loss'
        ]
        stack_colors = ['darkred', 'darkblue', 'darkgreen', 'purple', 'orangered', 'darkcyan', 'yellow', 'magenta', 'crimson', 'saddlebrown', 'orange']

        axes[2,1].stackplot(x_ma, stack_data, labels=stack_labels, colors=stack_colors, alpha=0.6)
        handles, labels_out = axes[2,1].get_legend_handles_labels()
        axes[2,1].legend(handles[::-1], labels_out[::-1], loc='upper right')
    else:
        axes[2,1].text(0.5, 0.5, "Insufficient data for weighted stack plot", ha='center', va='center', transform=axes[2,1].transAxes)

    axes[2,1].set_ylabel('Weighted Loss Contribution')
    axes[2,1].set_xlabel('Epoch')

    # --------------------------------------------------------
    # Gradient Magnitude Plots (Raw, not normalized)
    # --------------------------------------------------------
    if gradient_norm_history and len(gradient_norm_history) > 1:
        epochs = [entry[0] for entry in gradient_norm_history]
        gradient_data = [entry[1] for entry in gradient_norm_history]

        # Main loss components
        main_components = ['bb_loss', 'lift_loss', 'DPP_loss', 'wing_DPP_loss', 'fuselage_DPP_loss', 'internals_DPP_loss', 'mi_loss', 'box_pl_loss', 'performance_loss']
        main_colors = ['darkred', 'purple', 'orangered', 'darkcyan', 'yellow', 'magenta', 'crimson', 'saddlebrown', 'orange']
        main_labels = ['BB Loss', 'Lift', 'DPP', 'Wing DPP', 'Fuselage DPP', 'Internals DPP', 'MI Loss', 'Box PL', 'Performance']

        # wx/di components
        wxdi_components = ['wx_loss', 'di_loss']
        wxdi_colors = ['darkblue', 'darkgreen']
        wxdi_labels = ['Wing XYZ', 'Dihedral']

        # Gather raw gradient norms
        main_norms = {comp: np.array([entry.get(comp, 0.0) for entry in gradient_data]) for comp in main_components}
        wxdi_norms = {comp: np.array([entry.get(comp, 0.0) for entry in gradient_data]) for comp in wxdi_components}

        # Compute global max for y-axis
        all_main = np.concatenate([main_norms[comp] for comp in main_components])
        all_wxdi = np.concatenate([wxdi_norms[comp] for comp in wxdi_components])
        global_max = max(np.max(all_main), np.max(all_wxdi))
        global_min = min(np.min(all_main), np.min(all_wxdi))
        if global_min > 0:
            y_min = global_min * 0.8
        else:
            y_min = 1e-8
        y_max = global_max * 1.1

        # Plot main loss component gradients
        ax_main = axes[3,1]
        for comp, color, label in zip(main_components, main_colors, main_labels):
            ax_main.plot(epochs, main_norms[comp], label=label, color=color, linewidth=2, alpha=0.8)
        ax_main.set_yscale('log')
        ax_main.set_ylim([y_min, y_max])
        ax_main.set_title('Gradient Magnitudes (Main Losses)')
        ax_main.set_ylabel('Gradient Norm')
        ax_main.set_xlabel('Epoch')
        ax_main.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax_main.grid(True, alpha=0.3)

        # Plot wx/di gradients
        ax_wxdi = axes[3,2]
        for comp, color, label in zip(wxdi_components, wxdi_colors, wxdi_labels):
            ax_wxdi.plot(epochs, wxdi_norms[comp], label=label, color=color, linewidth=2, alpha=0.8)
        ax_wxdi.set_yscale('log')
        ax_wxdi.set_ylim([y_min, y_max])
        ax_wxdi.set_title('Gradient Magnitudes (Wing XYZ / Dihedral)')
        ax_wxdi.set_ylabel('Gradient Norm')
        ax_wxdi.set_xlabel('Epoch')
        ax_wxdi.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax_wxdi.grid(True, alpha=0.3)
    else:
        axes[3,1].text(0.5, 0.5, "No gradient norm data", ha='center', va='center', transform=axes[3,1].transAxes)
        axes[3,2].text(0.5, 0.5, "No gradient norm data", ha='center', va='center', transform=axes[3,2].transAxes)

    # Plot learning rate in lower left (axes[3,0])
    if lr_history is not None and len(lr_history) > 0:
        axes[3,0].plot(lr_history, label='Learning Rate', color='blue')
        axes[3,0].set_ylabel('Learning Rate')
        axes[3,0].set_xlabel('Epoch')
        axes[3,0].set_yscale('log')
        axes[3,0].set_title('Learning Rate Schedule')
        axes[3,0].legend()
    else:
        axes[3,0].text(0.5, 0.5, "No LR data", ha='center', va='center', transform=axes[3,0].transAxes)

    plt.tight_layout()

    return fig

# ------------------------------------------------------------
#              Pareto Front Evolution Plot
# ------------------------------------------------------------

def plot_pareto_fronts(history):
    num_plots = len(history)
    if num_plots == 0:
        return plt.figure()

    cols = int(np.ceil(np.sqrt(num_plots)))
    rows = int(np.ceil(num_plots / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).flatten()

    all_drag = torch.cat([d for _, _, d, _ in history])
    all_mass = torch.cat([m for _, m, _, _ in history])

    xlim_min, xlim_max = all_drag.min().item(), all_drag.max().item()
    ylim_min, ylim_max = all_mass.min().item(), all_mass.max().item()

    # clip max normalized drag to 60
    xlim_max = min(xlim_max, 60)

    # add a buffer to the limits
    xlim_buffer = (xlim_max - xlim_min) * 0.05
    ylim_buffer = (ylim_max - ylim_min) * 0.05

    for i, (epoch, mass, drag, performance_loss) in enumerate(history):
        ax = axes[i]
        ax.scatter(drag, mass, alpha=0.5)
        ax.set_title(f"Epoch {epoch}\nPerf: {performance_loss:.4f}")
        ax.set_xlim(xlim_min - xlim_buffer, xlim_max + xlim_buffer)
        ax.set_ylim(ylim_min - ylim_buffer, ylim_max + ylim_buffer)
        if i % cols == 0:
            ax.set_ylabel("Mass [kg]")
        if i >= num_plots - cols:
            ax.set_xlabel("Drag Normalized [m2]")
        ax.grid(True, linestyle='--', alpha=0.6)

    # Turn off unused subplots
    for i in range(num_plots, len(axes)):
        axes[i].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.suptitle("Pareto Front Evolution", fontsize=16)

    return fig

# ------------------------------------------------------------
#              Latent Pair Plot
# ------------------------------------------------------------

def plot_latent_pairs(z_fus, z_w1, z_w2, z_I, pl_w1, pl_w2, pl_I):

    # latents to numpy
    z_fus = z_fus.detach().cpu().numpy()
    z_w1 = z_w1.detach().cpu().numpy()
    z_w2 = z_w2.detach().cpu().numpy()
    z_I = z_I.detach().cpu().numpy()

    # Convert wing placement arrays
    pl_w1 = pl_w1.detach().cpu().numpy()
    pl_w2 = pl_w2.detach().cpu().numpy()
    pl_I = pl_I.detach().cpu().numpy()

    fig, axes = plt.subplots(4, 5, figsize=(20, 20))
    axes = axes.flatten()

    # all latent vectors and their names
    data_map = {
        'z_fus': z_fus,
        'z_w1': z_w1,
        'z_w2': z_w2,
        'z_I': z_I,
        'w1_y_placement': pl_w1[:, 0],
        'w1_dihedral': pl_w1[:, 1],
        'w2_x_placement': pl_w2[:, 0],
        'w2_y_placement': pl_w2[:, 1],
        'w2_z_placement': pl_w2[:, 2],
        'w2_dihedral': pl_w2[:, 3],
        'pl_I': pl_I,
    }

    # pairs to plot, edit as needed
    #    You can optionally add a third element to the tuple for a custom axis label.

    fuselage_labels = {
        0: "Tail Shape",
        1: "Tail Loc.",
        2: "Fus Slenderness",
        3: "Isotropic Scaling",
    }
    
    wing_labels = {
        0: "AoA and Cl",
        1: "Aspect Ratio",
    }
    
    internals_labels = {i: f"Internals {i+1}" for i in range(4)}

    label_maps = {
        'z_fus': fuselage_labels,
        'z_w1': wing_labels,
        'z_w2': wing_labels,
        'z_I': internals_labels,
    }

    label_map_tex = {
        'z_fus': 'F',
        'z_w1': 'W_1',
        'z_w2': 'W_2',
        'z_I': 'I'
    }

    # Add labels for the new placement and dihedral variables
    placement_labels = {
        'w1_y_placement': 'Wing 1 Y Loc Prediction',
        'w2_x_placement': 'Wing 2 X Loc Prediction',
        'w2_y_placement': 'Wing 2 Y Loc Prediction',
        'w2_z_placement': 'Wing 2 Z Loc Prediction',
        'w1_dihedral': 'Wing 1 Dihedral Prediction',
        'w2_dihedral': 'Wing 2 Dihedral Prediction',
        'pl_I': 'Placement Internals Prediction'
    }

    plot_combinations = [
        # first row: fuselage slenderness vs internals
        (('z_fus', 1), ('z_I', 0)),  (('z_fus', 1), ('z_I', 1)),  (('z_fus', 1), ('z_I', 2)),  (('z_fus', 1), ('z_I', 3)), (('empty', 0), ('empty', 0)),
            # second row: fuselage main width vs internals
        (('z_fus', 3), ('z_I', 0)),  (('z_fus', 3), ('z_I', 1)),  (('z_fus', 3), ('z_I', 2)),  (('z_fus', 3), ('z_I', 3)), (('empty', 0), ('empty', 0)),
        # third row: wing 1 and wing 2 vs fuselage
        (('z_w1', 1), ('z_fus', 3)), (('z_w1', 1), ('z_fus', 1)), (('z_w1', 1), ('z_fus', 0)), (('z_w2', 1), ('z_fus', 0)), (('z_w2', 1), ('z_fus', 1)), 
        # fourth row: wingbase and dihedral spreads, and internals placement
        (('w1_y_placement', 0), ('w1_dihedral', 0)), (('w2_y_placement', 0), ('w2_dihedral', 0)), (('w2_x_placement',0), ('w2_z_placement',0)), (('pl_I', 0), ('z_fus', 1)), (('pl_I', 2), ('z_fus', 3)),
    ]

    for i, (y_info, x_info) in enumerate(plot_combinations):
        if i >= len(axes):
            break

        ax = axes[i]
        
        y_name, y_dim = y_info
        x_name, x_dim = x_info

        if y_name == 'empty' or x_name == 'empty':
            ax.set_box_aspect(1)
            continue

        # Handle special cases for placement and dihedral variables
        if y_name in placement_labels:
            y_label = placement_labels[y_name]
            if y_name == 'pl_I':
                y_label = f'X Loc {y_label}' if y_dim == 0 else f'Y Loc {y_label}' if y_dim == 1 else f'Z Loc {y_label}'
        else:
            y_tex_name = label_map_tex.get(y_name, y_name.replace('_', ''))
            y_label = f'$z_{{{y_tex_name}, {y_dim+1}}}$'
            if y_name in label_maps and y_dim in label_maps[y_name]:
                custom_label = label_maps[y_name][y_dim]
                if y_name.startswith('z_w'):
                    wing_index = y_name[3:]
                    custom_label = f'Wing {wing_index} {custom_label}'
                y_label += f'\n{custom_label}'
        
        if x_name in placement_labels:
            x_label = placement_labels[x_name]
            if x_name == 'pl_I':
                x_label = f'X Loc {x_label}' if x_dim == 0 else f'Y Loc {x_label}' if x_dim == 1 else f'Z Loc {x_label}'
        else:
            x_tex_name = label_map_tex.get(x_name, x_name.replace('_', ''))
            x_label = f'$z_{{{x_tex_name}, {x_dim+1}}}$'
            if x_name in label_maps and x_dim in label_maps[x_name]:
                custom_label = label_maps[x_name][x_dim]
                if x_name.startswith('z_w'):
                    wing_index = x_name[3:]
                    custom_label = f'Wing {wing_index} {custom_label}'
                x_label += f'\n{custom_label}'

        y_array = data_map[y_name]
        x_array = data_map[x_name]

        # Check if dimensions exist - handle both 1D and 2D arrays
        y_max_dim = 0 if y_array.ndim == 1 else y_array.shape[1]
        x_max_dim = 0 if x_array.ndim == 1 else x_array.shape[1]
        
        # For 1D arrays, only allow dim=0. For 2D arrays, check bounds.
        y_dim_valid = (y_array.ndim == 1 and y_dim == 0) or (y_array.ndim == 2 and y_dim < y_max_dim)
        x_dim_valid = (x_array.ndim == 1 and x_dim == 0) or (x_array.ndim == 2 and x_dim < x_max_dim)
        
        if not y_dim_valid or not x_dim_valid:
            ax.text(0.5, 0.5, f'N/A\n{y_name}[{y_dim+1}] or {x_name}[{x_dim+1}]\nis out of bounds',
                    horizontalalignment='center', verticalalignment='center', 
                    transform=ax.transAxes, fontsize=8)
            print("SHAPE ERROR OCCURED")
            print("y_dim, x_dim:", y_dim, x_dim)
            print("y_max_dim, x_max_dim:", y_max_dim, x_max_dim)
            print("y_array.shape, x_array.shape:", y_array.shape, x_array.shape)
            print("y_array.min(), y_array.max(), x_array.min(), x_array.max():", y_array.min(), y_array.max(), x_array.min(), x_array.max())
            print("y_name, x_name:", y_name, x_name)
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        # Handle 1D arrays (placement and dihedral variables)
        if y_array.ndim == 1:
            y_data = y_array
        else:
            y_data = y_array[:, y_dim]
            
        if x_array.ndim == 1:
            x_data = x_array
        else:
            x_data = x_array[:, x_dim]

        ax.scatter(x_data, y_data, s=2, c='black', alpha=0.5)
        
        # Set appropriate axis limits based on variable types
        if y_name in placement_labels or x_name in placement_labels:
            # For placement variables, use actual limits
            if y_name == 'w1_y_placement':
                ax.set_ylim(wingbase1_y_lim)
            elif y_name == 'w1_dihedral':
                ax.set_ylim(wingbase1_dihedral_lim)
            elif y_name == 'w2_x_placement':
                ax.set_ylim(wingbase2_x_lim)
            elif y_name == 'w2_y_placement':
                ax.set_ylim(wingbase2_y_lim)
            elif y_name == 'w2_z_placement':
                ax.set_ylim(wingbase2_z_lim)
            elif y_name == 'w2_dihedral':
                ax.set_ylim(wingbase2_dihedral_lim)
            elif y_name == 'pl_I':
                if y_dim == 0:  # X placement
                    ax.set_ylim(-internals_x_pos_scale, internals_x_pos_scale)
                elif y_dim == 1:  # Y placement
                    ax.set_ylim(-0.1, 0.1)
                elif y_dim == 2:  # Z placement
                    ax.set_ylim(-internals_z_pos_scale, internals_z_pos_scale)
            else:
                ax.set_ylim(-3.5, 3.5)
                
            if x_name == 'w1_y_placement':
                ax.set_xlim(wingbase1_y_lim)
            elif x_name == 'w1_dihedral':
                ax.set_xlim(wingbase1_dihedral_lim)
            elif x_name == 'w2_x_placement':
                ax.set_xlim(wingbase2_x_lim)
            elif x_name == 'w2_y_placement':
                ax.set_xlim(wingbase2_y_lim)
            elif x_name == 'w2_z_placement':
                ax.set_xlim(wingbase2_z_lim)
            elif x_name == 'w2_dihedral':
                ax.set_xlim(wingbase2_dihedral_lim)
            elif x_name == 'pl_I':
                if x_dim == 0:  # X placement
                    ax.set_xlim(-internals_x_pos_scale, internals_x_pos_scale)
                elif x_dim == 1:  # Y placement
                    ax.set_xlim(-0.1, 0.1)
                elif x_dim == 2:  # Z placement
                    ax.set_xlim(-internals_z_pos_scale, internals_z_pos_scale)
            else:
                ax.set_xlim(-3.5, 3.5)
        else:
            # For latent variables, use standard limits
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_box_aspect(1)

    plt.tight_layout()
    return fig


# ------------------------------------------------------------
#              Activation Metrics Plot
# ------------------------------------------------------------

def plot_activation_metrics(activation_metrics_history):
    """Plot activation tracking metrics (L2 distance and cosine similarity) for each model block"""
    
    if not activation_metrics_history or len(activation_metrics_history) == 0:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.text(0.5, 0.5, "No activation metrics data available", 
                ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title("Activation Metrics")
        return fig
    
    # Extract epochs and metrics
    epochs = [entry[0] for entry in activation_metrics_history]
    metrics_data = [entry[1] for entry in activation_metrics_history]
    
    # Get all unique metric keys
    all_keys = set()
    for metrics in metrics_data:
        all_keys.update(metrics.keys())
    
    # Separate L2 and cosine similarity metrics
    l2_keys = sorted([k for k in all_keys if k.endswith('_l2')])
    cos_keys = sorted([k for k in all_keys if k.endswith('_cos')])
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    
    # Color mapping for different blocks
    block_colors = {
        'main_block': 'darkblue',
        'fuselage': 'darkred', 
        'wing1': 'darkgreen',
        'wing2': 'darkcyan',
        'internals': 'purple',
        'place_internals': 'orange',
        'place_if1': 'brown',
        'place_if2': 'pink'
    }
    
    # Plot L2 distances
    ax1.set_title('Activation L2 Distances (Block Changes)', fontweight='bold')
    for key in l2_keys:
        block_name = key.replace('repr/', '').replace('_l2', '')
        values = []
        epochs_for_key = []
        for epoch, metrics in zip(epochs, metrics_data):
            if key in metrics:
                values.append(metrics[key])
                epochs_for_key.append(epoch)
        
        if values:
            color = block_colors.get(block_name, 'gray')
            ax1.plot(epochs_for_key, values, label=block_name, color=color, linewidth=2, alpha=0.8)
    
    ax1.set_ylabel('L2 Distance')
    ax1.set_yscale('log')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot cosine similarities  
    ax2.set_title('Activation Cosine Similarities (Block Stability)', fontweight='bold')
    for key in cos_keys:
        block_name = key.replace('repr/', '').replace('_cos', '')
        values = []
        epochs_for_key = []
        for epoch, metrics in zip(epochs, metrics_data):
            if key in metrics:
                values.append(metrics[key])
                epochs_for_key.append(epoch)
        
        if values:
            color = block_colors.get(block_name, 'gray')
            ax2.plot(epochs_for_key, values, label=block_name, color=color, linewidth=2, alpha=0.8)
    
    ax2.set_ylabel('Cosine Similarity')
    ax2.set_xlabel('Epoch')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.set_ylim(-1, 1)  # Cosine similarity is bounded between -1 and 1
    
    plt.tight_layout()
    return fig


def plot_hypercube_corner_evolution(o_mass_history, c_box_pl_history, c_lift_history, SW, corner_grad_o_mass_history=None, corner_grad_c_box_pl_history=None, corner_grad_c_lift_history=None, corner_grad_o_mass_weighted_history=None, corner_grad_c_box_pl_weighted_history=None, corner_grad_c_lift_weighted_history=None):
    """Plot evolution of O_mass, C_box_pl, and C_lift_tol across epochs showing overall mean and hypercube corner statistics"""
    
    if not o_mass_history or not c_box_pl_history or not c_lift_history:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
        ax1.text(0.5, 0.5, "No O_mass data available", ha='center', va='center', transform=ax1.transAxes)
        ax2.text(0.5, 0.5, "No C_box_pl data available", ha='center', va='center', transform=ax2.transAxes)
        ax3.text(0.5, 0.5, "No C_lift_tol data available", ha='center', va='center', transform=ax3.transAxes)
        ax1.set_title("O_mass Evolution")
        ax2.set_title("C_box_pl Evolution")
        ax3.set_title("C_lift_tol Evolution")
        return fig
    
    # Extract epochs and data
    epochs = [entry[0] for entry in o_mass_history]
    o_mass_data = [entry[1] for entry in o_mass_history]  # [epoch][batch_size]
    c_box_pl_data = [entry[1] for entry in c_box_pl_history]  # [epoch][batch_size]
    c_lift_data = [entry[1] for entry in c_lift_history]  # [epoch][batch_size]
    
    # Convert to numpy for easier handling
    epochs = np.array(epochs)
    
    # Calculate overall means
    o_mass_means = [torch.mean(data).item() for data in o_mass_data]
    c_box_pl_means = [torch.mean(data).item() for data in c_box_pl_data]
    c_lift_means = [torch.mean(data).item() for data in c_lift_data]
    
    # Smooth the overall means and epochs
    window_size = min(50, len(epochs) // 10) if len(epochs) > 10 else 1
    epochs_smoothed = moving_average(epochs, window_size=window_size)
    o_mass_means_smoothed = moving_average(o_mass_means, window_size=window_size)
    c_box_pl_means_smoothed = moving_average(c_box_pl_means, window_size=window_size)
    c_lift_means_smoothed = moving_average(c_lift_means, window_size=window_size)
    
    # Calculate corner statistics if indices exist
    corner_stats = {}
    if hasattr(SW, 'idx_minmass_minvol') and len(SW.idx_minmass_minvol) > 0:
        o_mass_mean_raw = [torch.mean(data[SW.idx_minmass_minvol]).item() for data in o_mass_data]
        o_mass_std_raw = [torch.std(data[SW.idx_minmass_minvol]).item() for data in o_mass_data]
        c_box_pl_mean_raw = [torch.mean(data[SW.idx_minmass_minvol]).item() for data in c_box_pl_data]
        c_box_pl_std_raw = [torch.std(data[SW.idx_minmass_minvol]).item() for data in c_box_pl_data]
        c_lift_mean_raw = [torch.mean(data[SW.idx_minmass_minvol]).item() for data in c_lift_data]
        c_lift_std_raw = [torch.std(data[SW.idx_minmass_minvol]).item() for data in c_lift_data]
        
        corner_stats['minmass_minvol'] = {
            'o_mass_mean': moving_average(o_mass_mean_raw, window_size=window_size),
            'o_mass_std': moving_average(o_mass_std_raw, window_size=window_size),
            'c_box_pl_mean': moving_average(c_box_pl_mean_raw, window_size=window_size),
            'c_box_pl_std': moving_average(c_box_pl_std_raw, window_size=window_size),
            'c_lift_mean': moving_average(c_lift_mean_raw, window_size=window_size),
            'c_lift_std': moving_average(c_lift_std_raw, window_size=window_size),
            'color': 'blue'
        }
    
    if hasattr(SW, 'idx_minmass_maxvol') and len(SW.idx_minmass_maxvol) > 0:
        o_mass_mean_raw = [torch.mean(data[SW.idx_minmass_maxvol]).item() for data in o_mass_data]
        o_mass_std_raw = [torch.std(data[SW.idx_minmass_maxvol]).item() for data in o_mass_data]
        c_box_pl_mean_raw = [torch.mean(data[SW.idx_minmass_maxvol]).item() for data in c_box_pl_data]
        c_box_pl_std_raw = [torch.std(data[SW.idx_minmass_maxvol]).item() for data in c_box_pl_data]
        c_lift_mean_raw = [torch.mean(data[SW.idx_minmass_maxvol]).item() for data in c_lift_data]
        c_lift_std_raw = [torch.std(data[SW.idx_minmass_maxvol]).item() for data in c_lift_data]
        
        corner_stats['minmass_maxvol'] = {
            'o_mass_mean': moving_average(o_mass_mean_raw, window_size=window_size),
            'o_mass_std': moving_average(o_mass_std_raw, window_size=window_size),
            'c_box_pl_mean': moving_average(c_box_pl_mean_raw, window_size=window_size),
            'c_box_pl_std': moving_average(c_box_pl_std_raw, window_size=window_size),
            'c_lift_mean': moving_average(c_lift_mean_raw, window_size=window_size),
            'c_lift_std': moving_average(c_lift_std_raw, window_size=window_size),
            'color': 'green'
        }
    
    if hasattr(SW, 'idx_maxmass_minvol') and len(SW.idx_maxmass_minvol) > 0:
        o_mass_mean_raw = [torch.mean(data[SW.idx_maxmass_minvol]).item() for data in o_mass_data]
        o_mass_std_raw = [torch.std(data[SW.idx_maxmass_minvol]).item() for data in o_mass_data]
        c_box_pl_mean_raw = [torch.mean(data[SW.idx_maxmass_minvol]).item() for data in c_box_pl_data]
        c_box_pl_std_raw = [torch.std(data[SW.idx_maxmass_minvol]).item() for data in c_box_pl_data]
        c_lift_mean_raw = [torch.mean(data[SW.idx_maxmass_minvol]).item() for data in c_lift_data]
        c_lift_std_raw = [torch.std(data[SW.idx_maxmass_minvol]).item() for data in c_lift_data]
        
        corner_stats['maxmass_minvol'] = {
            'o_mass_mean': moving_average(o_mass_mean_raw, window_size=window_size),
            'o_mass_std': moving_average(o_mass_std_raw, window_size=window_size),
            'c_box_pl_mean': moving_average(c_box_pl_mean_raw, window_size=window_size),
            'c_box_pl_std': moving_average(c_box_pl_std_raw, window_size=window_size),
            'c_lift_mean': moving_average(c_lift_mean_raw, window_size=window_size),
            'c_lift_std': moving_average(c_lift_std_raw, window_size=window_size),
            'color': 'red'
        }
    
    if hasattr(SW, 'idx_maxmass_maxvol') and len(SW.idx_maxmass_maxvol) > 0:
        o_mass_mean_raw = [torch.mean(data[SW.idx_maxmass_maxvol]).item() for data in o_mass_data]
        o_mass_std_raw = [torch.std(data[SW.idx_maxmass_maxvol]).item() for data in o_mass_data]
        c_box_pl_mean_raw = [torch.mean(data[SW.idx_maxmass_maxvol]).item() for data in c_box_pl_data]
        c_box_pl_std_raw = [torch.std(data[SW.idx_maxmass_maxvol]).item() for data in c_box_pl_data]
        c_lift_mean_raw = [torch.mean(data[SW.idx_maxmass_maxvol]).item() for data in c_lift_data]
        c_lift_std_raw = [torch.std(data[SW.idx_maxmass_maxvol]).item() for data in c_lift_data]
        
        corner_stats['maxmass_maxvol'] = {
            'o_mass_mean': moving_average(o_mass_mean_raw, window_size=window_size),
            'o_mass_std': moving_average(o_mass_std_raw, window_size=window_size),
            'c_box_pl_mean': moving_average(c_box_pl_mean_raw, window_size=window_size),
            'c_box_pl_std': moving_average(c_box_pl_std_raw, window_size=window_size),
            'c_lift_mean': moving_average(c_lift_mean_raw, window_size=window_size),
            'c_lift_std': moving_average(c_lift_std_raw, window_size=window_size),
            'color': 'orange'
        }
    
    # Calculate weight statistics if weights are available (light smoothing for weights)
    weight_stats = {}
    if hasattr(SW, 'weights_history') and SW.weights_history:
        for corner_name in corner_stats.keys():
            if corner_name in ['minmass_minvol', 'minmass_maxvol', 'maxmass_minvol', 'maxmass_maxvol']:
                idx = getattr(SW, f'idx_{corner_name}')
                if len(idx) > 0:
                    # Raw weight data
                    o_mass_weight_mean_raw = [torch.mean(SW.weights_history[i]['performance'][idx]).item() for i in range(len(SW.weights_history))]
                    o_mass_weight_std_raw = [torch.std(SW.weights_history[i]['performance'][idx]).item() for i in range(len(SW.weights_history))]
                    c_box_pl_weight_mean_raw = [torch.mean(SW.weights_history[i]['box_pl'][idx]).item() for i in range(len(SW.weights_history))]
                    c_box_pl_weight_std_raw = [torch.std(SW.weights_history[i]['box_pl'][idx]).item() for i in range(len(SW.weights_history))]
                    c_lift_weight_mean_raw = [torch.mean(SW.weights_history[i]['lift'][idx]).item() for i in range(len(SW.weights_history))]
                    c_lift_weight_std_raw = [torch.std(SW.weights_history[i]['lift'][idx]).item() for i in range(len(SW.weights_history))]
                    
                    # Light smoothing with window size 5
                    light_window_size = min(5, len(epochs) // 4) if len(epochs) > 4 else 1
                    
                    weight_stats[corner_name] = {
                        'o_mass_weight_mean': moving_average(o_mass_weight_mean_raw, window_size=light_window_size),
                        'o_mass_weight_std': moving_average(o_mass_weight_std_raw, window_size=light_window_size),
                        'c_box_pl_weight_mean': moving_average(c_box_pl_weight_mean_raw, window_size=light_window_size),
                        'c_box_pl_weight_std': moving_average(c_box_pl_weight_std_raw, window_size=light_window_size),
                        'c_lift_weight_mean': moving_average(c_lift_weight_mean_raw, window_size=light_window_size),
                        'c_lift_weight_std': moving_average(c_lift_weight_std_raw, window_size=light_window_size),
                        'color': corner_stats[corner_name]['color']
                    }
    
    # Create the plot with extra space for top legend - 5 rows x 3 columns
    fig, axes = plt.subplots(5, 3, figsize=(22, 26))
    ((ax1, ax2, ax3_col3), (ax3, ax4, ax4_col3), (ax5, ax6, ax6_col3), (ax7, ax8, ax8_col3), (ax9, ax10, ax10_col3)) = axes
    
    # Helper function to plot corner data with std fills
    def plot_corner_data(ax, epochs, corner_stats, data_key, title, ylabel, overall_means=None, use_log_scale=False):
        if overall_means is not None:
            ax.plot(epochs, overall_means, 'k-', linewidth=2, label='Overall Mean', alpha=0.8)
        
        for corner_name, stats in corner_stats.items():
            mean_vals = np.array(stats[data_key + '_mean'])
            std_vals = np.array(stats[data_key + '_std'])
            color = stats['color']
            
            # Plot mean line
            ax.plot(epochs, mean_vals, color=color, linewidth=1.5, linestyle='-', 
                    label=f'{corner_name} mean', alpha=0.8)
            
            # Calculate std bounds with clipping for log scale
            lower_bound = mean_vals - std_vals
            upper_bound = mean_vals + std_vals
            
            # For log scale, clip lower bound to prevent very negative values
            if use_log_scale:
                # Clip lower bound to be at most 2 orders of magnitude below the mean
                min_lower = mean_vals / 100.0  # 2 orders of magnitude
                lower_bound = np.maximum(lower_bound, min_lower)
                # Ensure lower bound is positive for log scale
                lower_bound = np.maximum(lower_bound, 1e-8)
            
            # Plot single std fill
            ax.fill_between(epochs, lower_bound, upper_bound, 
                            color=color, alpha=0.1, label=f'{corner_name} ±1σ')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if use_log_scale:
            ax.set_yscale('log')
        else:
            ax.set_ylim(bottom=0)  # Linear scale, start from 0
        ax.grid(True, alpha=0.3)
    
    # Top row: Original metrics (smoothed, log scale)
    plot_corner_data(ax1, epochs_smoothed, corner_stats, 'o_mass', 'O_mass Evolution Across Epochs', 'O_mass', o_mass_means_smoothed, use_log_scale=True)
    plot_corner_data(ax2, epochs_smoothed, corner_stats, 'c_box_pl', 'C_box_pl Evolution Across Epochs', 'C_box_pl', c_box_pl_means_smoothed, use_log_scale=True)
    plot_corner_data(ax3_col3, epochs_smoothed, corner_stats, 'c_lift', 'C_lift_tol Evolution Across Epochs', 'C_lift_tol', c_lift_means_smoothed, use_log_scale=True)
    
    # Middle row: Weights (linear scale, light smoothing)
    if weight_stats:
        # Use smoothed epochs for weights since they now have light smoothing applied
        epochs_smoothed_light = moving_average(epochs, window_size=min(5, len(epochs) // 4) if len(epochs) > 4 else 1)
        plot_corner_data(ax3, epochs_smoothed_light, weight_stats, 'o_mass_weight', 'O_mass Weights Evolution', 'Weight')
        plot_corner_data(ax4, epochs_smoothed_light, weight_stats, 'c_box_pl_weight', 'C_box_pl Weights Evolution', 'Weight')
        plot_corner_data(ax4_col3, epochs_smoothed_light, weight_stats, 'c_lift_weight', 'C_lift_tol Weights Evolution', 'Weight')
    else:
        ax3.text(0.5, 0.5, "No weight data available", ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('O_mass Weights Evolution')
        ax4.text(0.5, 0.5, "No weight data available", ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('C_box_pl Weights Evolution')
        ax4_col3.text(0.5, 0.5, "No weight data available", ha='center', va='center', transform=ax4_col3.transAxes)
        ax4_col3.set_title('C_lift_tol Weights Evolution')
    
    # Bottom row: Weighted values (objective * weight, constraint * weight)
    weighted_o_mass_stats = {}
    weighted_c_box_pl_stats = {}
    weighted_c_lift_stats = {}
    
    for corner_name in corner_stats.keys():
        if corner_name in weight_stats and hasattr(SW, f'idx_{corner_name}'):
            idx = getattr(SW, f'idx_{corner_name}')
            if len(idx) > 0:
                # Calculate weighted values using raw (unaveraged) data first
                weighted_o_mass_raw = []
                weighted_c_box_pl_raw = []
                weighted_c_lift_raw = []
                
                for i in range(len(o_mass_data)):
                    # Get raw data for this corner at epoch i
                    o_mass_corner_raw = o_mass_data[i][idx]
                    c_box_pl_corner_raw = c_box_pl_data[i][idx]
                    c_lift_corner_raw = c_lift_data[i][idx]
                    
                    # Get weights for this corner at epoch i
                    o_mass_weights_raw = SW.weights_history[i]['performance'][idx]
                    c_box_pl_weights_raw = SW.weights_history[i]['box_pl'][idx]
                    c_lift_weights_raw = SW.weights_history[i]['lift'][idx]
                    
                    # Calculate weighted values
                    weighted_o_mass_epoch = o_mass_corner_raw * o_mass_weights_raw
                    weighted_c_box_pl_epoch = c_box_pl_corner_raw * c_box_pl_weights_raw
                    weighted_c_lift_epoch = c_lift_corner_raw * c_lift_weights_raw
                    
                    weighted_o_mass_raw.append(weighted_o_mass_epoch)
                    weighted_c_box_pl_raw.append(weighted_c_box_pl_epoch)
                    weighted_c_lift_raw.append(weighted_c_lift_epoch)
                
                # Now calculate means and stds from the weighted raw data
                weighted_o_mass_mean_raw = [torch.mean(data).item() for data in weighted_o_mass_raw]
                weighted_o_mass_std_raw = [torch.std(data).item() for data in weighted_o_mass_raw]
                weighted_c_box_pl_mean_raw = [torch.mean(data).item() for data in weighted_c_box_pl_raw]
                weighted_c_box_pl_std_raw = [torch.std(data).item() for data in weighted_c_box_pl_raw]
                weighted_c_lift_mean_raw = [torch.mean(data).item() for data in weighted_c_lift_raw]
                weighted_c_lift_std_raw = [torch.std(data).item() for data in weighted_c_lift_raw]
                
                # Apply smoothing to the weighted statistics
                weighted_o_mass_stats[corner_name] = {
                    'weighted_o_mass_mean': moving_average(weighted_o_mass_mean_raw, window_size=window_size),
                    'weighted_o_mass_std': moving_average(weighted_o_mass_std_raw, window_size=window_size),
                    'color': corner_stats[corner_name]['color']
                }
                
                weighted_c_box_pl_stats[corner_name] = {
                    'weighted_c_box_pl_mean': moving_average(weighted_c_box_pl_mean_raw, window_size=window_size),
                    'weighted_c_box_pl_std': moving_average(weighted_c_box_pl_std_raw, window_size=window_size),
                    'color': corner_stats[corner_name]['color']
                }
                
                weighted_c_lift_stats[corner_name] = {
                    'weighted_c_lift_mean': moving_average(weighted_c_lift_mean_raw, window_size=window_size),
                    'weighted_c_lift_std': moving_average(weighted_c_lift_std_raw, window_size=window_size),
                    'color': corner_stats[corner_name]['color']
                }
    
    if weighted_o_mass_stats:
        plot_corner_data(ax5, epochs_smoothed, weighted_o_mass_stats, 'weighted_o_mass', 'Weighted O_mass Evolution', 'Weighted O_mass', use_log_scale=True)
        plot_corner_data(ax6, epochs_smoothed, weighted_c_box_pl_stats, 'weighted_c_box_pl', 'Weighted C_box_pl Evolution', 'Weighted C_box_pl', use_log_scale=True)
        plot_corner_data(ax6_col3, epochs_smoothed, weighted_c_lift_stats, 'weighted_c_lift', 'Weighted C_lift_tol Evolution', 'Weighted C_lift_tol', use_log_scale=True)
    else:
        ax5.text(0.5, 0.5, "No weighted data available", ha='center', va='center', transform=ax5.transAxes)
        ax5.set_title('Weighted O_mass Evolution')
        ax6.text(0.5, 0.5, "No weighted data available", ha='center', va='center', transform=ax6.transAxes)
        ax6.set_title('Weighted C_box_pl Evolution')
        ax6_col3.text(0.5, 0.5, "No weighted data available", ha='center', va='center', transform=ax6_col3.transAxes)
        ax6_col3.set_title('Weighted C_lift_tol Evolution')

    # Fourth row: Gradient norms per-corner for O_mass and C_box_pl
    def build_corner_grad_series(grad_history):
        # grad_history: list of (epoch, {corner_name: grad_norm})
        if not grad_history:
            return None, None
        epochs_g = [e for e, _ in grad_history]
        # Collect per-corner arrays aligned to history length
        corners = ['minmass_minvol', 'minmass_maxvol', 'maxmass_minvol', 'maxmass_maxvol']
        series = {c: [] for c in corners}
        for _, corner_map in grad_history:
            for c in corners:
                series[c].append(corner_map.get(c, np.nan))
        # Convert to numpy and smooth with adaptive window (max 10, or 20% of data)
        window = max(1, min(10, len(epochs_g) // 5))
        epochs_sm = moving_average(np.array(epochs_g), window_size=window)
        series_sm = {}
        for c in corners:
            arr = np.array(series[c], dtype=float)
            # Replace NaNs by nearest valid through forward/backward fill
            if np.isnan(arr).all():
                series_sm[c] = None
                continue
            # simple fill
            mask = np.isnan(arr)
            if mask.any():
                # forward fill
                for i in range(1, len(arr)):
                    if mask[i] and not mask[i-1]:
                        arr[i] = arr[i-1]
                        mask[i] = False
                # backward fill
                for i in range(len(arr)-2, -1, -1):
                    if mask[i] and not mask[i+1]:
                        arr[i] = arr[i+1]
                        mask[i] = False
                # remaining NaNs set to small positive to work with log scale
                arr[np.isnan(arr)] = 1e-8
            series_sm[c] = moving_average(arr, window_size=window)
        return epochs_sm, series_sm

    # Build and plot O_mass grad norms
    epochs_grad_o, series_grad_o = build_corner_grad_series(corner_grad_o_mass_history)
    if series_grad_o is not None:
        for cname, color in [('minmass_minvol', 'blue'), ('minmass_maxvol', 'green'), ('maxmass_minvol', 'red'), ('maxmass_maxvol', 'orange')]:
            vals = series_grad_o.get(cname)
            if vals is not None and len(vals) > 0:
                ax7.plot(epochs_grad_o, vals, label=cname, color=color, linewidth=1.8, alpha=0.9)
        ax7.set_title('Grad Norms: O_mass (corner means)')
        ax7.set_ylabel('||grad||_2')
        ax7.set_xlabel('Epoch')
        ax7.set_yscale('log')
        ax7.grid(True, alpha=0.3)
        ax7.legend(loc='upper right', fontsize=9)
    else:
        ax7.text(0.5, 0.5, "No O_mass grad data", ha='center', va='center', transform=ax7.transAxes)
        ax7.set_title('Grad Norms: O_mass (corner means)')

    # Build and plot C_box_pl grad norms
    epochs_grad_c, series_grad_c = build_corner_grad_series(corner_grad_c_box_pl_history)
    if series_grad_c is not None:
        for cname, color in [('minmass_minvol', 'blue'), ('minmass_maxvol', 'green'), ('maxmass_minvol', 'red'), ('maxmass_maxvol', 'orange')]:
            vals = series_grad_c.get(cname)
            if vals is not None and len(vals) > 0:
                ax8.plot(epochs_grad_c, vals, label=cname, color=color, linewidth=1.8, alpha=0.9)
        ax8.set_title('Grad Norms: C_box_pl (corner means)')
        ax8.set_ylabel('||grad||_2')
        ax8.set_xlabel('Epoch')
        ax8.set_yscale('log')
        ax8.grid(True, alpha=0.3)
        ax8.legend(loc='upper right', fontsize=9)
    else:
        ax8.text(0.5, 0.5, "No C_box_pl grad data", ha='center', va='center', transform=ax8.transAxes)
        ax8.set_title('Grad Norms: C_box_pl (corner means)')

    # Build and plot C_lift_tol grad norms (third column)
    epochs_grad_lift, series_grad_lift = build_corner_grad_series(corner_grad_c_lift_history)
    if series_grad_lift is not None:
        for cname, color in [('minmass_minvol', 'blue'), ('minmass_maxvol', 'green'), ('maxmass_minvol', 'red'), ('maxmass_maxvol', 'orange')]:
            vals = series_grad_lift.get(cname)
            if vals is not None and len(vals) > 0:
                ax8_col3.plot(epochs_grad_lift, vals, label=cname, color=color, linewidth=1.8, alpha=0.9)
        ax8_col3.set_title('Grad Norms: C_lift_tol (corner means)')
        ax8_col3.set_ylabel('||grad||_2')
        ax8_col3.set_xlabel('Epoch')
        ax8_col3.set_yscale('log')
        ax8_col3.grid(True, alpha=0.3)
        ax8_col3.legend(loc='upper right', fontsize=9)
    else:
        ax8_col3.text(0.5, 0.5, "No C_lift_tol grad data", ha='center', va='center', transform=ax8_col3.transAxes)
        ax8_col3.set_title('Grad Norms: C_lift_tol (corner means)')

    # Fifth row: WEIGHTED gradient norms per-corner for λ*O_mass and λ*C_box_pl
    epochs_grad_o_weighted, series_grad_o_weighted = build_corner_grad_series(corner_grad_o_mass_weighted_history)
    if series_grad_o_weighted is not None:
        for cname, color in [('minmass_minvol', 'blue'), ('minmass_maxvol', 'green'), ('maxmass_minvol', 'red'), ('maxmass_maxvol', 'orange')]:
            vals = series_grad_o_weighted.get(cname)
            if vals is not None and len(vals) > 0:
                ax9.plot(epochs_grad_o_weighted, vals, label=cname, color=color, linewidth=1.8, alpha=0.9)
        ax9.set_title('Grad Norms: λ·O_mass (weighted, corner means)')
        ax9.set_ylabel('||grad||_2')
        ax9.set_xlabel('Epoch')
        ax9.set_yscale('log')
        ax9.grid(True, alpha=0.3)
        ax9.legend(loc='upper right', fontsize=9)
    else:
        ax9.text(0.5, 0.5, "No weighted O_mass grad data", ha='center', va='center', transform=ax9.transAxes)
        ax9.set_title('Grad Norms: λ·O_mass (weighted, corner means)')

    # Build and plot weighted C_box_pl grad norms
    epochs_grad_c_weighted, series_grad_c_weighted = build_corner_grad_series(corner_grad_c_box_pl_weighted_history)
    if series_grad_c_weighted is not None:
        for cname, color in [('minmass_minvol', 'blue'), ('minmass_maxvol', 'green'), ('maxmass_minvol', 'red'), ('maxmass_maxvol', 'orange')]:
            vals = series_grad_c_weighted.get(cname)
            if vals is not None and len(vals) > 0:
                ax10.plot(epochs_grad_c_weighted, vals, label=cname, color=color, linewidth=1.8, alpha=0.9)
        ax10.set_title('Grad Norms: λ·C_box_pl (weighted, corner means)')
        ax10.set_ylabel('||grad||_2')
        ax10.set_xlabel('Epoch')
        ax10.set_yscale('log')
        ax10.grid(True, alpha=0.3)
        ax10.legend(loc='upper right', fontsize=9)
    else:
        ax10.text(0.5, 0.5, "No weighted C_box_pl grad data", ha='center', va='center', transform=ax10.transAxes)
        ax10.set_title('Grad Norms: λ·C_box_pl (weighted, corner means)')

    # Build and plot weighted C_lift_tol grad norms (third column)
    epochs_grad_lift_weighted, series_grad_lift_weighted = build_corner_grad_series(corner_grad_c_lift_weighted_history)
    if series_grad_lift_weighted is not None:
        for cname, color in [('minmass_minvol', 'blue'), ('minmass_maxvol', 'green'), ('maxmass_minvol', 'red'), ('maxmass_maxvol', 'orange')]:
            vals = series_grad_lift_weighted.get(cname)
            if vals is not None and len(vals) > 0:
                ax10_col3.plot(epochs_grad_lift_weighted, vals, label=cname, color=color, linewidth=1.8, alpha=0.9)
        ax10_col3.set_title('Grad Norms: λ·C_lift_tol (weighted, corner means)')
        ax10_col3.set_ylabel('||grad||_2')
        ax10_col3.set_xlabel('Epoch')
        ax10_col3.set_yscale('log')
        ax10_col3.grid(True, alpha=0.3)
        ax10_col3.legend(loc='upper right', fontsize=9)
    else:
        ax10_col3.text(0.5, 0.5, "No weighted C_lift_tol grad data", ha='center', va='center', transform=ax10_col3.transAxes)
        ax10_col3.set_title('Grad Norms: λ·C_lift_tol (weighted, corner means)')
    
    # Share legend between the two plots at the top
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.5, 0.98), loc='upper center', ncol=3)
    
    # Adjust layout to ensure legend doesn't get cut off
    plt.subplots_adjust(top=0.85)  # Leave space for legend at top
    plt.tight_layout()
    return fig

    
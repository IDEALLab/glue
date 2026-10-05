import matplotlib.pyplot as plt
import numpy as np

def plot_optim_history(history, save_path=None):

    L_history = np.array(history["L"])
    constraints_history = np.array(history["constraints"])
    lambdas_history = np.array(history.get("lambdas", None))

    num_epochs, batch_size = L_history.shape
    num_constraints = constraints_history.shape[2]
    
    constraint_labels = ["C_lift", "C_box_pl", "C_bb", "C_wx", "C_di"]
    constraint_colors = ['red', 'blue', 'green', 'purple', 'orange']

    has_lambdas = lambdas_history is not None
    has_C_lift_grads = "C_lift_grad_l1" in history and history["C_lift_grad_l1"]
    has_O_mass_grads = "O_mass_grad_z_w1" in history and history["O_mass_grad_z_w1"]
    has_O_drag_grads = "O_drag_grad_z_w1" in history and history["O_drag_grad_z_w1"]
    has_z_vars = "z_w1" in history and history["z_w1"]
    has_lift_reqs = "l1_req" in history and history["l1_req"]
    has_objectives = "objectives" in history and history["objectives"]

    n_plots = 2
    if has_lambdas:
        n_plots += 1
    if has_C_lift_grads:
        n_plots += 1
    if has_O_mass_grads:
        n_plots += 1  # Add O_mass gradients plot
    if has_O_drag_grads:
        n_plots += 1  # Add O_drag gradients plot
    if has_z_vars:
        n_plots += 1  # One for z_w1/z_w2
    if has_lift_reqs:
        n_plots += 1
    if has_objectives:
        n_plots += 1  # Add objectives plot
    
    # Calculate grid layout
    n_cols = min(3, n_plots)  # Max 3 columns
    n_rows = (n_plots + n_cols - 1) // n_cols  # Ceiling division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 6*n_rows))
    if n_plots == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    fig.suptitle("Optimization History")

    ax1 = axes[0]
    ax2 = axes[1]

    # ---- Plot Lagrangian ----
    ax1.set_title("Lagrangian (L)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Value")
    
    # Plot individual Lagrangian values in grey
    for i in range(batch_size):
        ax1.plot(range(num_epochs), L_history[:, i], color='grey', alpha=0.5)
    
    # Plot mean Lagrangian value
    L_mean_history = L_history.mean(axis=1)
    ax1.plot(range(num_epochs), L_mean_history, color='k', alpha=1.0, label='Mean L')
    ax1.legend()

    # ---- Plot Constraints ----
    ax2.set_title("Constraint Values")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Constraint Value")
    ax2.set_yscale('log')
    
    for i in range(num_constraints):
        color = constraint_colors[i % len(constraint_colors)]
        label = constraint_labels[i] if i < len(constraint_labels) else f'C_{i}'
        
        # Plot individual constraint values
        for j in range(batch_size):
            ax2.plot(range(num_epochs), constraints_history[:, j, i], color=color, alpha=0.5)
        
        # Plot mean constraint values
        mean_constraint_history = constraints_history[:, :, i].mean(axis=1)
        ax2.plot(range(num_epochs), mean_constraint_history, color=color, alpha=1.0, label=label)

    ax2.axhline(0, color='k', linestyle='--', label="Constraint boundary (satisfied if < 0)")
    ax2.legend()
    
    current_axis_idx = 2

    if has_lambdas:
        ax3 = axes[current_axis_idx]
        current_axis_idx += 1
        # ---- Plot Lambdas ----
        ax3.set_title("Lagrange Multipliers (λ)")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Value")
        
        for i in range(num_constraints):
            color = constraint_colors[i % len(constraint_colors)]
            label = "λ_" + (constraint_labels[i] if i < len(constraint_labels) else f'C_{i}')
            
            # Plot individual lambda values
            for j in range(batch_size):
                ax3.plot(range(num_epochs), lambdas_history[:, j, i], color=color, alpha=0.5)
                
            # Plot mean lambda values
            mean_lambda_history = lambdas_history[:, :, i].mean(axis=1)
            ax3.plot(range(num_epochs), mean_lambda_history, color=color, alpha=1.0, label=label)
        
        ax3.legend()

    if has_C_lift_grads:
        ax4 = axes[current_axis_idx]
        current_axis_idx += 1
        ax4.set_title("C_lift Gradient Magnitudes")
        ax4.set_xlabel("Epoch")
        ax4.set_ylabel("Gradient Magnitude")
        ax4.set_yscale('log')

        # Load all gradient magnitude data
        C_lift_grad_l1_history = np.array(history["C_lift_grad_l1"])
        C_lift_grad_l2_history = np.array(history["C_lift_grad_l2"])
        C_lift_grad_z_w1_history = np.array(history["C_lift_grad_z_w1"])
        C_lift_grad_z_w2_history = np.array(history["C_lift_grad_z_w2"])
        C_lift_grad_z_F_history = np.array(history["C_lift_grad_z_F"])
        C_lift_grad_z_I_history = np.array(history["C_lift_grad_z_I"])

        # Compute mean gradient magnitudes across batch
        # Handle different array shapes - gradient magnitudes are already 1D per epoch
        if C_lift_grad_l1_history.ndim == 2:
            mean_grad_l1 = C_lift_grad_l1_history.mean(axis=1)
        else:
            mean_grad_l1 = C_lift_grad_l1_history
            
        if C_lift_grad_l2_history.ndim == 2:
            mean_grad_l2 = C_lift_grad_l2_history.mean(axis=1)
        else:
            mean_grad_l2 = C_lift_grad_l2_history
            
        if C_lift_grad_z_w1_history.ndim == 2:
            mean_grad_z_w1 = C_lift_grad_z_w1_history.mean(axis=1)
        else:
            mean_grad_z_w1 = C_lift_grad_z_w1_history
            
        if C_lift_grad_z_w2_history.ndim == 2:
            mean_grad_z_w2 = C_lift_grad_z_w2_history.mean(axis=1)
        else:
            mean_grad_z_w2 = C_lift_grad_z_w2_history
            
        if C_lift_grad_z_F_history.ndim == 2:
            mean_grad_z_F = C_lift_grad_z_F_history.mean(axis=1)
        else:
            mean_grad_z_F = C_lift_grad_z_F_history
            
        if C_lift_grad_z_I_history.ndim == 2:
            mean_grad_z_I = C_lift_grad_z_I_history.mean(axis=1)
        else:
            mean_grad_z_I = C_lift_grad_z_I_history

        # Plot all gradient magnitudes
        ax4.plot(range(num_epochs), mean_grad_l1, color='cyan', alpha=1.0, label='||dC_lift/dl1_req||', linewidth=2)
        ax4.plot(range(num_epochs), mean_grad_l2, color='magenta', alpha=1.0, label='||dC_lift/dl2_req||', linewidth=2)
        ax4.plot(range(num_epochs), mean_grad_z_w1, color='blue', alpha=1.0, label='||dC_lift/dz_w1||', linewidth=2)
        ax4.plot(range(num_epochs), mean_grad_z_w2, color='red', alpha=1.0, label='||dC_lift/dz_w2||', linewidth=2)
        ax4.plot(range(num_epochs), mean_grad_z_F, color='green', alpha=1.0, label='||dC_lift/dz_F||', linewidth=2)
        ax4.plot(range(num_epochs), mean_grad_z_I, color='orange', alpha=1.0, label='||dC_lift/dz_I||', linewidth=2)
        ax4.legend()

    if has_O_mass_grads:
        ax_mass = axes[current_axis_idx]
        current_axis_idx += 1
        ax_mass.set_title("O_mass Gradient Magnitudes")
        ax_mass.set_xlabel("Epoch")
        ax_mass.set_ylabel("Gradient Magnitude")
        ax_mass.set_yscale('log')

        # Load all O_mass gradient magnitude data
        O_mass_grad_z_w1_history = np.array(history["O_mass_grad_z_w1"])
        O_mass_grad_z_w2_history = np.array(history["O_mass_grad_z_w2"])
        O_mass_grad_z_F_history = np.array(history["O_mass_grad_z_F"])
        O_mass_grad_z_I_history = np.array(history["O_mass_grad_z_I"])

        # Compute mean gradient magnitudes across batch
        if O_mass_grad_z_w1_history.ndim == 2:
            mean_grad_z_w1 = O_mass_grad_z_w1_history.mean(axis=1)
        else:
            mean_grad_z_w1 = O_mass_grad_z_w1_history
            
        if O_mass_grad_z_w2_history.ndim == 2:
            mean_grad_z_w2 = O_mass_grad_z_w2_history.mean(axis=1)
        else:
            mean_grad_z_w2 = O_mass_grad_z_w2_history
            
        if O_mass_grad_z_F_history.ndim == 2:
            mean_grad_z_F = O_mass_grad_z_F_history.mean(axis=1)
        else:
            mean_grad_z_F = O_mass_grad_z_F_history
            
        if O_mass_grad_z_I_history.ndim == 2:
            mean_grad_z_I = O_mass_grad_z_I_history.mean(axis=1)
        else:
            mean_grad_z_I = O_mass_grad_z_I_history

        # Plot all O_mass gradient magnitudes
        ax_mass.plot(range(num_epochs), mean_grad_z_w1, color='blue', alpha=1.0, label='||dO_mass/dz_w1||', linewidth=2)
        ax_mass.plot(range(num_epochs), mean_grad_z_w2, color='red', alpha=1.0, label='||dO_mass/dz_w2||', linewidth=2)
        ax_mass.plot(range(num_epochs), mean_grad_z_F, color='green', alpha=1.0, label='||dO_mass/dz_F||', linewidth=2)
        ax_mass.plot(range(num_epochs), mean_grad_z_I, color='orange', alpha=1.0, label='||dO_mass/dz_I||', linewidth=2)
        ax_mass.legend()

    if has_O_drag_grads:
        ax_drag = axes[current_axis_idx]
        current_axis_idx += 1
        ax_drag.set_title("O_drag Gradient Magnitudes")
        ax_drag.set_xlabel("Epoch")
        ax_drag.set_ylabel("Gradient Magnitude")
        ax_drag.set_yscale('log')

        # Load all O_drag gradient magnitude data
        O_drag_grad_z_w1_history = np.array(history["O_drag_grad_z_w1"])
        O_drag_grad_z_w2_history = np.array(history["O_drag_grad_z_w2"])
        O_drag_grad_z_F_history = np.array(history["O_drag_grad_z_F"])
        O_drag_grad_z_I_history = np.array(history["O_drag_grad_z_I"])

        # Compute mean gradient magnitudes across batch
        if O_drag_grad_z_w1_history.ndim == 2:
            mean_grad_z_w1 = O_drag_grad_z_w1_history.mean(axis=1)
        else:
            mean_grad_z_w1 = O_drag_grad_z_w1_history
            
        if O_drag_grad_z_w2_history.ndim == 2:
            mean_grad_z_w2 = O_drag_grad_z_w2_history.mean(axis=1)
        else:
            mean_grad_z_w2 = O_drag_grad_z_w2_history
            
        if O_drag_grad_z_F_history.ndim == 2:
            mean_grad_z_F = O_drag_grad_z_F_history.mean(axis=1)
        else:
            mean_grad_z_F = O_drag_grad_z_F_history
            
        if O_drag_grad_z_I_history.ndim == 2:
            mean_grad_z_I = O_drag_grad_z_I_history.mean(axis=1)
        else:
            mean_grad_z_I = O_drag_grad_z_I_history

        # Plot all O_drag gradient magnitudes
        ax_drag.plot(range(num_epochs), mean_grad_z_w1, color='blue', alpha=1.0, label='||dO_drag/dz_w1||', linewidth=2)
        ax_drag.plot(range(num_epochs), mean_grad_z_w2, color='red', alpha=1.0, label='||dO_drag/dz_w2||', linewidth=2)
        ax_drag.plot(range(num_epochs), mean_grad_z_F, color='green', alpha=1.0, label='||dO_drag/dz_F||', linewidth=2)
        ax_drag.plot(range(num_epochs), mean_grad_z_I, color='orange', alpha=1.0, label='||dO_drag/dz_I||', linewidth=2)
        ax_drag.legend()

    if has_z_vars:
        ax5 = axes[current_axis_idx]
        current_axis_idx += 1
        ax5.set_title("Wing Latent Variables")
        ax5.set_xlabel("Epoch")
        ax5.set_ylabel("Latent Value")

        z_w1_history = np.array(history["z_w1"])
        z_w2_history = np.array(history["z_w2"])

        # Plot z_w1 components
        for i in range(z_w1_history.shape[2]):
            mean_z_w1_comp = z_w1_history[:, :, i].mean(axis=1)
            ax5.plot(range(num_epochs), mean_z_w1_comp, color=f'C{i}', alpha=1.0, label=f'z_w1[{i}]')

        # Plot z_w2 components
        for i in range(z_w2_history.shape[2]):
            mean_z_w2_comp = z_w2_history[:, :, i].mean(axis=1)
            ax5.plot(range(num_epochs), mean_z_w2_comp, color=f'C{i+2}', alpha=1.0, linestyle='--', label=f'z_w2[{i}]')

        ax5.legend()

    if has_lift_reqs:
        ax6 = axes[current_axis_idx]
        current_axis_idx += 1
        ax6.set_title("Lift Requirements")
        ax6.set_xlabel("Epoch")
        ax6.set_ylabel("Lift Requirement Value")

        l1_req_history = np.array(history["l1_req"])
        l2_req_history = np.array(history["l2_req"])

        mean_l1_req = l1_req_history.mean(axis=1)
        mean_l2_req = l2_req_history.mean(axis=1)

        ax6.plot(range(num_epochs), mean_l1_req, color='blue', alpha=1.0, label='l1_req')
        ax6.plot(range(num_epochs), mean_l2_req, color='red', alpha=1.0, label='l2_req')
        ax6.legend()

    if has_objectives:
        ax_obj = axes[current_axis_idx]
        current_axis_idx += 1
        ax_obj.set_title("Optimization Objectives")
        ax_obj.set_xlabel("Epoch")
        ax_obj.set_ylabel("Objective Value")

        objectives_history = np.array(history["objectives"])  # Combined objective [epochs, batch_size, n_objectives]
        
        # Plot combined objective
        for j in range(batch_size):
            ax_obj.plot(range(num_epochs), objectives_history[:, j, 0], color='purple', alpha=0.3)
        
        mean_combined_objective = objectives_history[:, :, 0].mean(axis=1)
        ax_obj.plot(range(num_epochs), mean_combined_objective, color='purple', alpha=1.0, 
                   label='Combined (0.7*Drag + 0.3*Mass)', linewidth=2)
        
        # Also plot individual mass and drag objectives if available
        if "mass_objectives" in history and history["mass_objectives"] is not None:
            mass_objectives_history = np.array(history["mass_objectives"])
            mean_mass_objective = mass_objectives_history.mean(axis=1)
            ax_obj.plot(range(num_epochs), mean_mass_objective, color='blue', alpha=1.0, 
                       label='Mass (O_mass)', linewidth=2, linestyle='--')
            
        if "drag_objectives" in history and history["drag_objectives"] is not None:
            drag_objectives_history = np.array(history["drag_objectives"])
            mean_drag_objective = drag_objectives_history.mean(axis=1)
            ax_obj.plot(range(num_epochs), mean_drag_objective, color='red', alpha=1.0, 
                       label='Drag (O_drag)', linewidth=2, linestyle='--')
        
        ax_obj.legend()

    # Hide unused subplots
    for i in range(current_axis_idx, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    return fig

    
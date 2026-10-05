import os
import sys
import torch
import matplotlib.pyplot as plt
from datetime import datetime

# Add project root to path for UAV imports
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.subsystems.forward.forward import forward


def _fixed_initial_wing_placements(batch_size: int, device: torch.device, dtype: torch.dtype):
    """Create fixed initial placements with no fuselage dependence.

    pl_w1: [y, dihedral] -> [0.5, 0.0]
    pl_w2: [x, y, z, dihedral] -> [-2.0, 0.5, 0.0, 0.0]
    """
    pl_w1 = torch.tensor([0.5, 0.0], device=device, dtype=dtype).view(1, 2).repeat(batch_size, 1)
    pl_w2 = torch.tensor([-2.0, 0.5, 0.0, 0.0], device=device, dtype=dtype).view(1, 4).repeat(batch_size, 1)
    return pl_w1, pl_w2


@torch.enable_grad()
def inner_grad_desc_solver(
    batch_size: int,
    z_w1: torch.Tensor,
    z_w2: torch.Tensor,
    z_F: torch.Tensor,
    z_I: torch.Tensor,
    cargo_mass: torch.Tensor,
    V: torch.Tensor,
    alt: torch.Tensor,
    cargo_vols: torch.Tensor,
    l1_req: torch.Tensor,
    l2_req: torch.Tensor,
    pl_I: torch.Tensor,
    wing_generator,
    fuselage_VAE,
    internals_generator,
    fuselage_norm_std,
    fuselage_norm_mean,
    airfoil_batch_generator,
    airfoil_data_mean_batch,
    airfoil_data_std_batch,
    cz_batch,
    max_steps: int = 8,
    lr_pos: float = 0.2,
    lr_dihedral: float = 0.5,
    tol: float = 1e-4,
    wing2_lift_fixed: bool = True,
    lr_lift: float = 0.01,
):
    """Fast inner-loop gradient descent to reduce C_wx, C_di and C_lift_tol by modifying pl_w1/pl_w2 and l1_req/l2_req.

    Notes:
    - Keeps z-variables fixed. Only updates pl_w1 (2 dims) and pl_w2 (4 dims).
    - Initializes placements from fixed guesses (no fuselage dependence).
    - Uses few GD steps with per-dimension learning rates.
    """

    device = z_w1.device
    dtype = torch.float32

    # Fixed initialization and ensure requires_grad is set from the start
    pl_w1, pl_w2 = _fixed_initial_wing_placements(batch_size, device, dtype)
    pl_w1.requires_grad_(True)
    pl_w2.requires_grad_(True)

    l1_req = l1_req.clone().detach().requires_grad_(True)
    if not wing2_lift_fixed:
        l2_req = l2_req.clone().detach().requires_grad_(True)
    
    # Per-dimension learning rates for manual gradient descent
    lr_w1_base = torch.tensor([lr_pos, lr_dihedral], device=device, dtype=dtype).view(1, 2)
    lr_w2_base = torch.tensor([lr_pos, lr_pos, lr_pos, lr_dihedral], device=device, dtype=dtype).view(1, 4)
    lr_l1_base = torch.tensor([lr_lift], device=device, dtype=dtype)
    if not wing2_lift_fixed:
        lr_l2_base = torch.tensor([lr_lift], device=device, dtype=dtype)


    # GD history for the plot
    c_wx_history = []
    c_di_history = []
    c_lift_tol_history = []

    last_loss = None
    converged = False
    for i in range(max_steps):
        
        # Halve learning rate every 100 iterations
        lr_w1 = lr_w1_base * (0.5 ** (i // 100))
        lr_w2 = lr_w2_base * (0.5 ** (i // 100))
        lr_l1 = lr_l1_base * (0.5 ** (i // 100))
        if not wing2_lift_fixed:
            lr_l2 = lr_l2_base * (0.5 ** (i // 100))
        
        current_l2_req = l1_req / 5 if wing2_lift_fixed else l2_req

        O_mass, O_drag, C_lift, C_box_pl, C_bb, C_wx, C_di, C_lift_tol, C_wx_tol, C_di_tol = forward(
            batch_size,
            z_w1, z_w2, z_F, z_I,
            cargo_mass, V, alt, cargo_vols,
            l1_req, current_l2_req,
            pl_w1, pl_w2, pl_I,
            wing_generator, fuselage_VAE, internals_generator,
            fuselage_norm_std, fuselage_norm_mean,
            airfoil_batch_generator, airfoil_data_mean_batch, airfoil_data_std_batch, cz_batch,
            mode='optimize'
        )

        loss = (C_wx + C_di + C_lift_tol).mean(dim=0)   
        
        c_wx_history.append(C_wx.mean().item())
        c_di_history.append(C_di.mean().item())
        c_lift_tol_history.append(C_lift_tol.mean().item())


        # Early stop if both constraints are below tolerance for all elements in the batch
        if torch.all(C_wx < tol) and torch.all(C_di < tol) and torch.all(C_lift_tol < tol):
            converged = True
            break
        last_loss = float(loss.detach().cpu())
        
        vars_to_optimize = [pl_w1, pl_w2, l1_req]
        if not wing2_lift_fixed:
            vars_to_optimize.append(l2_req)

        if loss.requires_grad:
            grads = torch.autograd.grad(loss, vars_to_optimize, allow_unused=True)
            with torch.no_grad():
                if grads[0] is not None:
                    pl_w1 -= lr_w1 * grads[0]
                if grads[1] is not None:
                    pl_w2 -= lr_w2 * grads[1]
                if grads[2] is not None:
                    l1_req -= lr_l1 * grads[2]
                if not wing2_lift_fixed and len(grads) > 3 and grads[3] is not None:
                    l2_req -= lr_l2 * grads[3]
        
        pl_w1 = pl_w1.detach().requires_grad_(True)
        pl_w2 = pl_w2.detach().requires_grad_(True)
        l1_req = l1_req.detach().requires_grad_(True)
        if not wing2_lift_fixed:
            l2_req = l2_req.detach().requires_grad_(True)

    # plot GD history
    fig = None
    if c_wx_history: # Only plot if the loop ran at least once
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(c_wx_history, label='C_wx', marker='o')
        ax.plot(c_di_history, label='C_di', marker='o')
        ax.plot(c_lift_tol_history, label='C_lift_tol', marker='o')
        ax.set_xlabel('Optimization Steps')
        ax.set_ylabel('Constraint Values (Mean over Batch)')
        ax.set_title(f'Inner Loop Constraint Convergence (Batch Size: {batch_size}, LR Pos: {lr_pos}, LR Dihedral: {lr_dihedral})')
        ax.set_yscale('log')
        ax.axhline(y=tol, color='black', linestyle='--', label=f'Tolerance: {tol}')
        ax.legend()

    final_l2_req = l1_req / 5 if wing2_lift_fixed else l2_req
    return pl_w1.detach(), pl_w2.detach(), l1_req.detach(), final_l2_req.detach(), fig, converged



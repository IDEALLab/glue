import torch
import torch.nn as nn
import math
import warnings

# Warning flags to prevent repetitive warnings
_warning_flags = {
    'V_out_of_range': False,
    'alt_out_of_range': False,
    'lift_req_out_of_range': False
}

# amount of latent inputs z
Z_WING_DIM = 2

# amount of additional inputs into wing generator model (V, altitude, lift required)
G_WING_REQUIREMENTS_DIM = 3

# amount of output dimensions x (DOFs for wing: chord, span, Cl)
G_WING_OUTPUT_DIM = 3

# Scaling parameters to map tanh output [-1, 1] to realistic ranges
chord_lims = [0.1, 1] 
span_lims = [0.1, 10]
Cl_lims = [0.8, 1.4]
Re_lims = [1e5, 1e8]
Ma_lims = [0.04, 0.9]

# Input scaling parameters to map realistic input ranges to [-1, 1] for the model
V_lims = [15, 300]                       # velocity [m/s]
alt_lims = [0, 10000]                    # altitude [m]
lift_req_lims = [250, 4000]          # lift required [N]        --> Assuming between 0.5 and 5 tons total weight


class Generator(nn.Module):
    def __init__(self, device=None):
        super(Generator, self).__init__()
        self.device = device if device is not None else torch.device("cpu")

        # Register scaling/shifting tensors as buffers
        self.register_buffer("output_scale", torch.tensor([(chord_lims[1] - chord_lims[0]) / 2, (span_lims[1] - span_lims[0]) / 2, (Cl_lims[1] - Cl_lims[0]) / 2]))
        self.register_buffer("output_shift", torch.tensor([(chord_lims[1] + chord_lims[0]) / 2, (span_lims[1] + span_lims[0]) / 2, (Cl_lims[1] + Cl_lims[0]) / 2]))
        self.register_buffer("input_scale", torch.tensor([(V_lims[1] - V_lims[0]) / 2, (alt_lims[1] - alt_lims[0]) / 2, (lift_req_lims[1] - lift_req_lims[0]) / 2]))
        self.register_buffer("input_shift", torch.tensor([(V_lims[1] + V_lims[0]) / 2, (alt_lims[1] + alt_lims[0]) / 2, (lift_req_lims[1] + lift_req_lims[0]) / 2]))

        self.model = nn.Sequential(
            nn.Linear(G_WING_REQUIREMENTS_DIM + Z_WING_DIM , 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, G_WING_OUTPUT_DIM),
            nn.Tanh()
        )
        
    def forward(self, z_latent, V, alt, lift_req):

        if (V > V_lims[1]).any() or (V < V_lims[0]).any():
            if not _warning_flags['V_out_of_range']:
                warnings.warn(f"Wing generator got V (velocity) out of training range!: Batch V: {V.min():.2f} - {V.max():.2f} m/s. Limits: {V_lims[0]:.2f} - {V_lims[1]:.2f} m/s")
                _warning_flags['V_out_of_range'] = True
        if (alt > alt_lims[1]).any() or (alt < alt_lims[0]).any():
            if not _warning_flags['alt_out_of_range']:
                warnings.warn(f"Wing generator got alt (altitude) out of training range!: Batch alt: {alt.min():.2f} - {alt.max():.2f} m. Limits: {alt_lims[0]:.2f} - {alt_lims[1]:.2f} m")
                _warning_flags['alt_out_of_range'] = True
        if (lift_req > lift_req_lims[1]).any() or (lift_req < lift_req_lims[0]).any():
            if not _warning_flags['lift_req_out_of_range']:
                warnings.warn(f"Wing generator got lift_req (lift required) out of training range!: Batch lift req: {lift_req.min():.2f} - {lift_req.max():.2f} N. Limits: {lift_req_lims[0]:.2f} - {lift_req_lims[1]:.2f} N")
                _warning_flags['lift_req_out_of_range'] = True

        requirements = torch.stack([V, alt, lift_req])
      
        batch_size = V.shape[0] 

        input_shift_expanded = self.input_shift.unsqueeze(1).expand(-1, batch_size) 
        input_scale_expanded = self.input_scale.unsqueeze(1).expand(-1, batch_size) 
        
        requirements_normalized = (requirements - input_shift_expanded) / input_scale_expanded

        z_full = torch.cat([requirements_normalized.T, z_latent], dim=1) 

        x_normalized = self.model(z_full) 

        x_scaled = self.output_scale * x_normalized + self.output_shift  

        return x_scaled
    

class QNetwork(nn.Module):
    def __init__(self, device=None):
        super(QNetwork, self).__init__()
        self.device = device if device is not None else torch.device("cpu")

        # Register scaling/shifting tensors as buffers
        self.register_buffer("input_scale", torch.tensor([(V_lims[1] - V_lims[0]) / 2, (alt_lims[1] - alt_lims[0]) / 2, (lift_req_lims[1] - lift_req_lims[0]) / 2]))
        self.register_buffer("input_shift", torch.tensor([(V_lims[1] + V_lims[0]) / 2, (alt_lims[1] + alt_lims[0]) / 2, (lift_req_lims[1] + lift_req_lims[0]) / 2]))
        
        self.model = nn.Sequential(
            nn.Linear(G_WING_OUTPUT_DIM + G_WING_REQUIREMENTS_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 32), 
            nn.ReLU(),  
            nn.Linear(32, Z_WING_DIM) 
        )

    def forward(self, x, V, alt, lift_req):
        
        batch_size = V.shape[0]

        requirements = torch.stack([V, alt, lift_req]) 
        
        # Expand shift/scale
        input_shift_expanded = self.input_shift.unsqueeze(1).expand(-1, batch_size) 
        input_scale_expanded = self.input_scale.unsqueeze(1).expand(-1, batch_size) 

        requirements_normalized = (requirements - input_shift_expanded) / input_scale_expanded

        guess_input = torch.cat([requirements_normalized.T, x], dim=1) 
        
        z_guess = self.model(guess_input)

        return z_guess


# -------------------------------------------------
#       Performance-augmented DPP loss
# -------------------------------------------------

def PA_DPP_loss(x, lift_to_drag, mass, sigma=1e-1, eps=1e-6):

    # Sigma is the characteristic length of the similarity kernel
    # It must be small enough, otherwise designs are fully pushed towards the constraint boundaries
    # i.e. they bunch up at min and max chord, span, etc. and there are no designs in between

    # Similarity  
    output_scale = torch.tensor([(chord_lims[1] - chord_lims[0]) / 2, (span_lims[1] - span_lims[0]) / 2, (Cl_lims[1] - Cl_lims[0]) / 2], device=x.device)
    output_shift = torch.tensor([(chord_lims[1] + chord_lims[0]) / 2, (span_lims[1] + span_lims[0]) / 2, (Cl_lims[1] + Cl_lims[0]) / 2], device=x.device)
    x_normalized = (x - output_shift) / output_scale
    x_01 = x_normalized * 0.5 + 0.5                                        
    D2 = torch.cdist(x_01, x_01).pow(2)       
    K = torch.exp(-D2/(2*sigma**2))
    K = K + torch.eye(K.size(0), device=K.device) * eps

    # Performance-enhanced DPP 
    q = lift_to_drag**2 / mass**2           # quality score
    L = K * torch.outer(q, q)
    
    try:
        L_c = torch.linalg.cholesky(L)
        log_det = 2 * torch.log(torch.diagonal(L_c)).sum()
    except:
        # Move to CPU for eigenvalue calculation
        L_cpu = L.cpu()
        eigenvalues = torch.linalg.eigvalsh(L_cpu)
        eigenvalues = torch.clamp(eigenvalues, min=eps)
        log_det = torch.log(eigenvalues).sum()
    
    return -log_det
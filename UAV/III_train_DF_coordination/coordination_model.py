import torch
import torch.nn as nn
import os
import math

# Add project root to path for UAV.* imports
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)


# Wing and fuselage model parameters
from UAV.subsystems.fuselage_model.fuselage_ae import LATENT_DIM as fuselage_model_dim
from UAV.subsystems.wing_model.wing_generator import Z_WING_DIM
from UAV.subsystems.wing_model.wing_generator import V_lims, alt_lims, lift_req_lims

# Import global parameters from opti_params
from UAV.opti_params import (
    interface1_params_dim, interface2_params_dim, box_params_dim,
    internals_n_boxes, internals_placement_n_dof, internals_x_pos_scale, internals_z_pos_scale,
    cargo_mass_lim, fuselage_latent_scale, wing_latent_scale, internals_latent_scale, coordination_latent_scale,
    wingbase1_y_lim, wingbase1_dihedral_lim, wingbase2_x_lim, wingbase2_y_lim, wingbase2_z_lim, wingbase2_dihedral_lim
)

wing1_model_dim = Z_WING_DIM + 1    # coordination model needs to put out z_wing + required lift for wing 1
wing2_model_dim = Z_WING_DIM        # coordination model needs to put out z_wing // no lift requirement for the time being

# Internals Model parameters
from UAV.subsystems.internals_model.autoregressive_generator import latent_dim as internals_latent_dim, volume_limits as internals_box_volume_limits

common_width = 512

# ------------------------------------------------------------
#      coordination Model
# ------------------------------------------------------------

class CoordinationModel(nn.Module):

    def __init__(self, zj_dim: int, device=None, legacy_cargo_mass: bool = False):
        super(CoordinationModel, self).__init__()

        self.device = device if device is not None else torch.device("cpu")
        self.zj_dim = zj_dim
        coordination_input_dim = self.zj_dim + internals_n_boxes + 3        # z_j + cargo_mass + V + alt

        # [50,200] keeps cargo mass within the CL range of the wing. legacy runs used [10,200]
        self.cargo_mass_lim = [10, 200] if legacy_cargo_mass else [50, 200]

        self.register_buffer("internals_placement_scale_tensor", torch.tensor([internals_x_pos_scale, internals_z_pos_scale]))

        # Main Coordination Model Block
        self.coordination_model_main_block = nn.Sequential(
            nn.Linear(coordination_input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, common_width),
            nn.ReLU(),
        )

        # Wing Block
        self.wing1_generator = nn.Sequential(
            nn.Linear(common_width, wing1_model_dim),      
            nn.Sigmoid(),                       
        )

        # Wing 2 Block
        self.wing2_generator = nn.Sequential(
            nn.Linear(common_width, wing2_model_dim),
            nn.Sigmoid(),
        )

        # Fuselage Block
        self.fuselage_generator = nn.Sequential(
            nn.Linear(common_width, fuselage_model_dim),
            nn.Tanh(),                         
        )

        # Internals Block
        class InternalsLatentBlock(nn.Module):
            def __init__(self, common_width, internals_latent_dim):
                super().__init__()
                self.main_path = nn.Sequential(
                    nn.Linear(common_width, 64),
                    nn.ReLU(),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 32),
                    nn.ReLU(),
                    nn.Linear(32, 32),
                    nn.ReLU(),
                    nn.Linear(32, internals_latent_dim),
                    nn.Tanh(),                         
                )
                self.skip_connection = nn.Linear(common_width, internals_latent_dim)
                
            def forward(self, x):
                main = self.main_path(x)
                skip = self.skip_connection(x)
                return torch.tanh(main + skip)

        self.internals_generator = InternalsLatentBlock(common_width, internals_latent_dim)

        # Internals Placement Block
        class InternalsPlacementBlock(nn.Module):
            def __init__(self, common_width, internals_placement_n_dof):
                super().__init__()
                self.main_path = nn.Sequential(
                    nn.Linear(common_width, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, internals_placement_n_dof),
                )
                self.skip_connection = nn.Linear(common_width, internals_placement_n_dof)
                
            def forward(self, x):
                main = self.main_path(x)
                skip = self.skip_connection(x)
                return torch.tanh(main + skip)
                
        self.internals_placement_generator = InternalsPlacementBlock(common_width, internals_placement_n_dof)

        # Interface Blocks
        class WideResBlock(nn.Module):
            def __init__(self, in_features, width_multiplier=2):
                super().__init__()
                hidden_features = in_features * width_multiplier
                self.wide_path = nn.Sequential(
                    nn.Linear(in_features, hidden_features),
                    nn.ReLU(),
                    nn.Linear(hidden_features, hidden_features),
                    nn.ReLU(),
                    nn.Linear(hidden_features, in_features)
                )
                
            def forward(self, x):
                return torch.relu(self.wide_path(x) + x)

        class Interface1Block(nn.Module):
            def __init__(self, common_width, interface1_params_dim):
                super().__init__()
                self.input_layer = nn.Linear(common_width, 256)
                
                # Stack of wide residual blocks
                self.res_stack = nn.Sequential(
                    WideResBlock(256),
                    WideResBlock(256),
                    WideResBlock(256),
                    WideResBlock(256)
                )
                
                # Output projection
                self.output_projection = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, interface1_params_dim)
                )
                
                self.skip_connection = nn.Linear(common_width, interface1_params_dim)
                
            def forward(self, x):
                # Main path
                main = self.input_layer(x)
                main = self.res_stack(main)
                main = self.output_projection(main)
                
                # Skip connection
                skip = self.skip_connection(x)
                return torch.sigmoid(main + skip)

        class Interface2Block(nn.Module):
            def __init__(self, common_width, interface2_params_dim):
                super().__init__()
                self.input_layer = nn.Linear(common_width, 256)
                
                # Stack of wide residual blocks
                self.res_stack = nn.Sequential(
                    WideResBlock(256),
                    WideResBlock(256),
                    WideResBlock(256),
                    WideResBlock(256)
                )
                
                # Output projection
                self.output_projection = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, interface2_params_dim)
                )
                
                self.skip_connection = nn.Linear(common_width, interface2_params_dim)
                
            def forward(self, x):
                # Main path
                main = self.input_layer(x)
                main = self.res_stack(main)
                main = self.output_projection(main)
                
                # Skip connection
                skip = self.skip_connection(x)
                return torch.sigmoid(main + skip)

        self.interface1_generator = Interface1Block(common_width, interface1_params_dim)
        self.interface2_generator = Interface2Block(common_width, interface2_params_dim)

    def forward(self, z_coordination, cargo_mass, internals_vol_req, V, alt):

        # normalize physical inputs (inverse design requirements) to between 0, 1
        cargo_mass_normalized = (cargo_mass - self.cargo_mass_lim[0]) / (self.cargo_mass_lim[1] - self.cargo_mass_lim[0])
        vol_req_normalized = (internals_vol_req - internals_box_volume_limits[0]) / (internals_box_volume_limits[1] - internals_box_volume_limits[0])
        V_normalized = (V - V_lims[0]) / (V_lims[1] - V_lims[0])
        alt_normalized = (alt - alt_lims[0]) / (alt_lims[1] - alt_lims[0])

        # Concatenate inputs along dimension 1 (feature dimension) and perform forward pass thru main block
        main_input = torch.cat((z_coordination, 
                               cargo_mass_normalized.unsqueeze(1), 
                               V_normalized.unsqueeze(1), 
                               alt_normalized.unsqueeze(1),
                               vol_req_normalized),
                             dim=1)

        intermediate_features = self.coordination_model_main_block(main_input)

        # Wing 1 (front)
        wing1_output_normalized = self.wing1_generator(intermediate_features)
        lift1_requirements = wing1_output_normalized[:,0] * (lift_req_lims[1] - lift_req_lims[0]) + lift_req_lims[0]             # wing block output[0] is lift requirement --> scale with lift_req_lims
        z_wing1 = (wing1_output_normalized[:,1:] - 0.5) * 2 * wing_latent_scale
        
        # Wing 2 (rear)
        wing2_output_normalized = self.wing2_generator(intermediate_features)
        z_wing2 = (wing2_output_normalized - 0.5) * 2 * wing_latent_scale

        # wing 2 lift requirement is currently constrained to 1/5th of lift1 --> this disables canard configurations
        lift2_requirements = lift1_requirements / 5
        
        # Fuselage
        fus_out_normalized = self.fuselage_generator(intermediate_features)
        z_fuselage = fus_out_normalized * fuselage_latent_scale                                                                      # scale tanh output with -3.5, 3.5 since aircraft fuselage codes are in N(0,1) are in this range

        # Internals Latents
        internals_out_normalized = self.internals_generator(intermediate_features)
        z_internals = internals_out_normalized * internals_latent_scale

        # Internals Placement
        internals_placement_output_normalized = self.internals_placement_generator(intermediate_features)
        xyz_shifted_internals = torch.zeros(internals_vol_req.shape[0], 3, device=self.device)
        xyz_shifted_internals[:, [0, 2]] = internals_placement_output_normalized * self.internals_placement_scale_tensor.unsqueeze(0)          # assign x and z positions, leave y as 0
        
        # Interface 1 (front)
        interface1_output_normalized = self.interface1_generator(intermediate_features)
        interface1_scale_tensor = torch.tensor([wingbase1_y_lim[1] - wingbase1_y_lim[0], wingbase1_dihedral_lim[1] - wingbase1_dihedral_lim[0]], device=self.device)
        interface1_offset_tensor = torch.tensor([wingbase1_y_lim[0], wingbase1_dihedral_lim[0]], device=self.device)
        x_interface1 = interface1_output_normalized * interface1_scale_tensor + interface1_offset_tensor

        # Interface 2 (rear)
        interface2_output_normalized = self.interface2_generator(intermediate_features)
        interface2_scale_tensor = torch.tensor([wingbase2_x_lim[1] - wingbase2_x_lim[0], wingbase2_y_lim[1] - wingbase2_y_lim[0], wingbase2_z_lim[1] - wingbase2_z_lim[0], wingbase2_dihedral_lim[1] - wingbase2_dihedral_lim[0]], device=self.device)
        interface2_offset_tensor = torch.tensor([wingbase2_x_lim[0], wingbase2_y_lim[0], wingbase2_z_lim[0], wingbase2_dihedral_lim[0]], device=self.device)
        x_interface2 = interface2_output_normalized * interface2_scale_tensor + interface2_offset_tensor


        return z_fuselage, z_wing1, z_wing2, lift1_requirements, lift2_requirements, x_interface1, x_interface2, z_internals, xyz_shifted_internals, fus_out_normalized, wing1_output_normalized, wing2_output_normalized

# ------------------------------------------------------------
#      Initialization of Coordination Model
# ------------------------------------------------------------

def init_coordination_model(m):
    if isinstance(m, nn.Sequential):
        layers = list(m)
        for i, L in enumerate(layers):
            if isinstance(L, nn.Linear): 
                A = layers[i+1] if i+1<len(layers) else None

                # Relu Layers: Kaiming Uniform
                if isinstance(A, nn.ReLU):
                    torch.nn.init.kaiming_uniform_(L.weight, nonlinearity='relu')

                # Tanh Layers: Normal Lecun Initialization
                elif isinstance(A, nn.Tanh):
                    fan_in = L.weight.size(1)
                    var = 4 / fan_in
                    L.weight.data.normal_(0, var)

                # Sigmoid Layers: Normal Lecun Initialization
                elif isinstance(A, nn.Sigmoid):
                    fan_in = L.weight.size(1)
                    var = 4 / fan_in
                    L.weight.data.normal_(0, var)

                # Set all biases to 0
                if L.bias is not None:
                    torch.nn.init.zeros_(L.bias)

# ------------------------------------------------------------
# Auxiliary Model for Mutual Information Loss: Guess z_J from z_fus, z_wing1, z_wing2, x_box
# ------------------------------------------------------------

aux_input_dim = wing1_model_dim + wing2_model_dim + fuselage_model_dim

class AuxiliaryModel(nn.Module):

    def __init__(self, zj_dim: int, device=None):
        super(AuxiliaryModel, self).__init__()
        self.device = device if device is not None else torch.device("cpu")
        self.zj_dim = zj_dim

        self.auxiliary_model = nn.Sequential(
            nn.Linear(aux_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, self.zj_dim),
            nn.Tanh()
        )
    
    def forward(self, z_fus_normalized, z_wing1_normalized, z_wing2_normalized):
        # please use normalized inputs (unscaled model outputs from main coordination model)!
        aux_input = torch.cat((z_fus_normalized, z_wing1_normalized, z_wing2_normalized), dim=1)
        z_J_guess = coordination_latent_scale * self.auxiliary_model(aux_input)
        return z_J_guess


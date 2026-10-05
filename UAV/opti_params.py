# The parameters listed here are ONLY for GLUE coordination model training, bayesopt, and ALM gradient descents
# --> the folders 8, 9, 11
# i.e. the parameters here are used for optimization + comparison of approaches (GLUE model vs bayesopt vs ALM (+VAE))
# they are NOT used to train the wing, fuselage, internals, and airfoil models

import torch
import os

# Central WANDB Configuration
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "glue-coordination")

equality_constraint_tol = {
    "wx": 0.02,                     # Location error (p2 norm in 3D) within 2% of wing 1 span
    "di1": 0.5,                     # [deg] Front wing dihedral error within 0.5 degree
    "di2": 2,                       # [deg] Rear wing dihedral error within 2 degree (~ 2% of entire range -50 to 50 deg)
    "lift": 0.02,                   # [%] Within 2% of required lift
    "opt_rel_margin": 0.3,          # [%] --> during optimization (ALM-GD, GLUE coordination model, etc), the optimizer will aim to account for an extra 30% margin 
    "opt_bb_margin": 0.1,           # [m] --> during optimization, bb constraint should be satisfied with a margin of 0.1 m
    "opt_box_pl_margin": 0.02       # [m] --> during optimization, box placement constraint should be satisfied with a margin of 0.02 m
}

# ------------------------------------------------------------
# Global Model Parameters (used across DFJM, forward, etc.)
# ------------------------------------------------------------

# Interface parameters
interface1_params_dim = 2           # interface parameters main segment: wingbase y and dihedral = 1 + 1
interface2_params_dim = 4           # interface parameters tail segment: wingbase x, y, z and dihedral = 3 + 1

# Box parameters
box_params_dim = 5                  # box parameters: x, z, l, w, h

# Internals Model parameters
internals_n_boxes = 3                 # FIXED number of boxes in the internals 
internals_placement_n_dof = 2         # internals as a whole need to be placed in 2D: x and z, y is fixed to 0
internals_x_pos_scale = 10            # Normalization parameter for internals placement: -10 to 10 m 
internals_z_pos_scale = 10            # Normalization parameter for internals placement: -10 to 10 m

# Cargo mass limits
cargo_mass_lim = [50, 200]          # in kg

# Latent code scales
fuselage_latent_scale = 3.5         # ensures outputs are in -3.5, 3.5 for fuselage latent codes
wing_latent_scale = 3.5             # ensures outputs are in -3.5, 3.5 for wing latent codes 
internals_latent_scale = 3.5        # ensures outputs are in -3.5, 3.5 for internals latent codes
coordination_latent_scale = 3.5            # ensures outputs are in -3.5, 3.5 for GLUE latent code guessing in auxiliary model

# Normalization parameters for interface 1 (front) + interface 2 (rear) constraint predictions
wingbase1_y_lim = [0, 4.5]
wingbase1_dihedral_lim = [-60, 60]
wingbase2_x_lim = [-9, -1]
wingbase2_y_lim = [0, 3.5]
wingbase2_z_lim = [-2.5, 2.5]
wingbase2_dihedral_lim = [-90, 90]

def get_opti_case(case_name: str):

    # Objective composition (please sum up to 1)
    λ_mass = 1
    λ_drag = 0

    # ------------------------------------------------------------
    # CASE 1
    # ------------------------------------------------------------

    if case_name in ("case_1", "case_1_a", "case_1_b", "case_1_c"):

        # Cargo requirements
        battery_mass = 100        # kg    ~ 45 kWh @ < 500 Wh/kg
        battery_vol = 0.045       # m^3   ~ 45 L   @ ~ 1000 Wh/L
        electronics_mass = 20     # kg  
        electronics_vol = 0.015   # m^3   ~ 15 L
        payload_mass = 30         # kg
        payload_vol = 0.030       # m^3   ~ 30 L

        cargo_mass = battery_mass + electronics_mass + payload_mass

        volume_requirements = torch.tensor([battery_vol, electronics_vol, payload_vol])

        # Mission requirements
        V = 35          # m/s, ~ 125 km/h
        alt = 2000      # m

        if case_name == "case_1_a":
            training_condition = "full_range"           # --> GLUE model is trained on huge range of conditions
        elif case_name == "case_1_b":
            training_condition = "fixed"            # --> GLUE model is trained on only this case of V, alt, cargo_mass, volume_requirements
        elif case_name == "case_1_c":
            training_condition = "fixed_except_boxes"   # --> V, alt, fixed, but volume requirements and cargo mass are sampled


    # ------------------------------------------------------------
    # CASE 2: Significantly larger + heavier internals, and slightly faster velocity
    # ------------------------------------------------------------

    if case_name in ("case_2", "case_2_a", "case_2_b"):

        # Cargo requirements
        battery_mass = 150        # kg    ~ 75 kWh @ < 500 Wh/kg
        battery_vol = 0.075       # m^3   ~ 75 L   @ ~ 1000 Wh/L
        electronics_mass = 20     # kg  
        electronics_vol = 0.015   # m^3   ~ 15 L
        payload_mass = 30         # kg
        payload_vol = 0.060       # m^3   ~ 60 L

        cargo_mass = battery_mass + electronics_mass + payload_mass

        volume_requirements = torch.tensor([battery_vol, electronics_vol, payload_vol])

        # Mission requirements
        V = 50          # m/s
        alt = 2000      # m

        if case_name == "case_2_a":
            training_condition = "full_range"           # --> GLUE model is trained on huge range of conditions
        elif case_name == "case_2_b":
            training_condition = "fixed"            # --> GLUE model is trained on only this case of V, alt, cargo_mass, volume_requirements


    # ------------------------------------------------------------
    # CASE 3: Small + light internals, low speed
    # ------------------------------------------------------------
    
    if case_name in ("case_3", "case_3_a", "case_3_b"):

        # Cargo requirements
        battery_mass = 30         # kg    ~ 15 kWh @ < 500 Wh/kg
        battery_vol = 0.015       # m^3   ~ 15 L   @ ~ 1000 Wh/L
        electronics_mass = 10     # kg  
        electronics_vol = 0.005   # m^3   ~ 5 L
        payload_mass = 20         # kg
        payload_vol = 0.030       # m^3   ~ 30 L

        cargo_mass = battery_mass + electronics_mass + payload_mass

        volume_requirements = torch.tensor([battery_vol, electronics_vol, payload_vol])

        # Mission requirements
        V = 20          # m/s
        alt = 1000      # m

        if case_name == "case_3_a":
            training_condition = "full_range"           # --> GLUE model is trained on huge range of conditions
        elif case_name == "case_3_b":
            training_condition = "fixed"            # --> GLUE model is trained on only this case of V, alt, cargo_mass, volume_requirements


    return λ_mass, λ_drag, cargo_mass, volume_requirements, V, alt, training_condition

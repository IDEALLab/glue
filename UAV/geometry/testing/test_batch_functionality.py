import numpy as np
import torch
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.geometry.fuselage import Fuselage, BatchFuselage 
from UAV.geometry.primarysegment import PrimarySegment, BatchPrimarySegment
from UAV.geometry.nosetail import NoseTailSegment, BatchNoseTailSegment
from UAV.geometry.bezwing import BezWing, BatchBezWing

from tqdm import tqdm

# Test flags to control which tests to run
test_surface_area = True
test_volume = True
test_drag = True
test_mass = True
test_convexity = True
test_frontal_area = True
test_self_intersection = True

if __name__ == "__main__":
    # Common parameters
    n_eval_points = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Initial Parameters from aircraft.py (used by both non-batch and batch) ---
    seg1_bb_width_init = 0.2
    seg1_bb_height_init = 0.2
    seg1_Z_roof_init = 0.3
    seg1_Z_floor_init = -0.3
    dihedral_angle1_init = 5.0
    wingbase_x1_init = 1.0
    wingbase_y1_init = 0.8
    wingbase_z1_init = 0.2
    seg1_grad_multiplier_init = 0.1

    seg2_bb_width_init = 0.1
    seg2_bb_height_init = 0.1
    seg2_Z_roof_init = 0.4
    seg2_Z_floor_init = 0.1
    dihedral_angle2_init = 30.0
    wingbase_x2_init = -1.0
    wingbase_y2_init = 0.2
    wingbase_z2_init = 0.4
    seg2_grad_multiplier_init = 0.1

    nose_dir_init = 1
    nose_deltax_tip_init = 2.0
    nose_deltaz_tip_init = 0.2
    nose_deltaz_top_bulge_init = 0.4
    nose_deltaz_bottom_bulge_init = 0.0
    nose_deltay_bulge_init = 0.3
    nose_bulge_factor_init = 0.7
    nose_grad_multiplier_x_init = 0.1

    seg1_grad_multiplier_x_init_fuselage = 0.5 # For bridge, related to segment1
    seg2_grad_multiplier_x_init_fuselage = 0.5 # For bridge, related to segment2

    # --- Wing parameters ---
    # Simple airfoil shape for testing
    xy_raw_init = np.array([[0, 0], [0.5, 0.1], [1, 0.05], [1, -0.05], [0.5, -0.1], [0, 0]])
    alpha1_init = 5.0  # degrees
    alpha2_init = 3.0  # degrees
    chord1_init = 0.8  # m
    chord2_init = 0.6  # m
    span1_init = 2.0   # m
    span2_init = 1.5   # m
    cl1_init = 1.0     # 2D lift coefficient
    cl2_init = 1.2     # 2D lift coefficient

    # non-batch version setup
    print("--- Initializing NON-BATCH components ---")
    
    # Create wings with base positions matching fuselage segments
    wing1 = BezWing(xy_raw_init, alpha1_init, chord1_init, span1_init, cl1_init)
    wing2 = BezWing(xy_raw_init, alpha2_init, chord2_init, span2_init, cl2_init)
    
    # Set wing base positions to match fuselage wingbase parameters
    wing1.wingbase_xyz = np.array([wingbase_x1_init, wingbase_y1_init, wingbase_z1_init])
    wing1.dihedral_angle = dihedral_angle1_init
    wing2.wingbase_xyz = np.array([wingbase_x2_init, wingbase_y2_init, wingbase_z2_init])
    wing2.dihedral_angle = dihedral_angle2_init

    segment1 = PrimarySegment(
        np.array([seg1_bb_width_init, seg1_bb_height_init]),
        seg1_Z_roof_init,
        seg1_Z_floor_init,
        dihedral_angle1_init,
        np.array([wingbase_x1_init, wingbase_y1_init, wingbase_z1_init]),
        seg1_grad_multiplier_init
    )
    segment2 = PrimarySegment(
        np.array([seg2_bb_width_init, seg2_bb_height_init]),
        seg2_Z_roof_init,
        seg2_Z_floor_init,
        dihedral_angle2_init,
        np.array([wingbase_x2_init, wingbase_y2_init, wingbase_z2_init]),
        seg2_grad_multiplier_init
    )
    nose = NoseTailSegment(
        segment1.upper_bezier_curve,
        segment1.lower_bezier_curve,
        segment1.boundingbox_curve,
        segment1.boundingbox_dimensions[1],
        segment1.wingbase_xyz[0],
        nose_grad_multiplier_x_init,
        nose_deltax_tip_init,
        nose_deltaz_tip_init,
        nose_deltaz_top_bulge_init,
        nose_deltaz_bottom_bulge_init,
        nose_deltay_bulge_init,
        dir=nose_dir_init,
        bulge_factor=nose_bulge_factor_init
    )
    fuselage = Fuselage(
        primary_segment1=segment1,
        primary_segment2=segment2,
        nose=nose,
        grad_multiplier_x_1=seg1_grad_multiplier_x_init_fuselage,
        grad_multiplier_x_2=seg2_grad_multiplier_x_init_fuselage
    )

    # Check if fuselage is valid
    self_intersection_check = fuselage.checkSelfIntersection()
    symmetryplane_intersection_check = fuselage.checkSymmetryPlaneIntersection()
    convexity_check = fuselage.evaluateConvexity()

    print(f"Self-Intersection check: {self_intersection_check}")
    print(f"Symmetry Plane Intersection check: {symmetryplane_intersection_check}")
    print(f"Convexity check: {convexity_check}")

    # --- Non-batch Tesselation Calculations ---
    _, ps1_surface_area, ps1_volume = fuselage.primary_segment1.getCrossSectionSurfaceAreaVolumeTesselation(n_eval_points)
    _, ps2_surface_area, ps2_volume = fuselage.primary_segment2.getCrossSectionSurfaceAreaVolumeTesselation(n_eval_points)
    bridge_surface_area, bridge_volume = fuselage.bridge_segment.getSurfaceAreaAndVolumeTesselation(n_eval_points)
    nose_surface_area, nose_volume = fuselage.nose.getSurfaceAreaAndVolumeTesselation(n_eval_points)
    fuselage_max_cross_section_area, fuselage_total_surface_area, fuselage_total_volume = fuselage.getSurfaceAreaAndVolumeTesselation(n_eval_points)

    # batch version setup
    # Prepare batched data (batch size 1)
    bb_dims1_b = torch.stack([
        torch.tensor([seg1_bb_width_init], dtype=torch.float32, device=device),
        torch.tensor([seg1_bb_height_init], dtype=torch.float32, device=device)
    ])
    z_roof1_b = torch.tensor([seg1_Z_roof_init], dtype=torch.float32, device=device)
    z_floor1_b = torch.tensor([seg1_Z_floor_init], dtype=torch.float32, device=device)
    dihedral1_b = torch.tensor([dihedral_angle1_init], dtype=torch.float32, device=device)
    wingbase_xyz1_b = torch.stack([
        torch.tensor([wingbase_x1_init], dtype=torch.float32, device=device),
        torch.tensor([wingbase_y1_init], dtype=torch.float32, device=device),
        torch.tensor([wingbase_z1_init], dtype=torch.float32, device=device)
    ])
    grad_mult1_b = torch.tensor([seg1_grad_multiplier_init], dtype=torch.float32, device=device)

    bb_dims2_b = torch.stack([
        torch.tensor([seg2_bb_width_init], dtype=torch.float32, device=device),
        torch.tensor([seg2_bb_height_init], dtype=torch.float32, device=device)
    ])
    z_roof2_b = torch.tensor([seg2_Z_roof_init], dtype=torch.float32, device=device)
    z_floor2_b = torch.tensor([seg2_Z_floor_init], dtype=torch.float32, device=device)
    dihedral2_b = torch.tensor([dihedral_angle2_init], dtype=torch.float32, device=device)
    wingbase_xyz2_b = torch.stack([
        torch.tensor([wingbase_x2_init], dtype=torch.float32, device=device),
        torch.tensor([wingbase_y2_init], dtype=torch.float32, device=device),
        torch.tensor([wingbase_z2_init], dtype=torch.float32, device=device)
    ])
    grad_mult2_b = torch.tensor([seg2_grad_multiplier_init], dtype=torch.float32, device=device)

    primary_segment1_batched = BatchPrimarySegment(bb_dims1_b, z_roof1_b, z_floor1_b, dihedral1_b, wingbase_xyz1_b, grad_mult1_b, initialize=True)
    primary_segment2_batched = BatchPrimarySegment(bb_dims2_b, z_roof2_b, z_floor2_b, dihedral2_b, wingbase_xyz2_b, grad_mult2_b, initialize=True)

    nose_deltax_tip_b = torch.tensor([nose_deltax_tip_init], dtype=torch.float32, device=device)
    nose_deltaz_tip_b = torch.tensor([nose_deltaz_tip_init], dtype=torch.float32, device=device)
    nose_deltaz_top_bulge_b = torch.tensor([nose_deltaz_top_bulge_init], dtype=torch.float32, device=device)
    nose_deltaz_bottom_bulge_b = torch.tensor([nose_deltaz_bottom_bulge_init], dtype=torch.float32, device=device)
    nose_deltay_bulge_b = torch.tensor([nose_deltay_bulge_init], dtype=torch.float32, device=device)
    nose_dir_b = torch.tensor([nose_dir_init], dtype=torch.int32, device=device)
    nose_bulge_factor_b = torch.tensor([nose_bulge_factor_init], dtype=torch.float32, device=device)
    nose_grad_multiplier_x_b = torch.tensor([nose_grad_multiplier_x_init], dtype=torch.float32, device=device)

    nose_batched = BatchNoseTailSegment(
        primary_segment1_batched.upper_bezier_curve,
        primary_segment1_batched.lower_bezier_curve,
        primary_segment1_batched.boundingbox_curve,
        primary_segment1_batched.boundingbox_dimensions[1],
        primary_segment1_batched.wingbase_xyz[0],
        nose_grad_multiplier_x_b,
        nose_deltax_tip_b,
        nose_deltaz_tip_b,
        nose_deltaz_top_bulge_b,
        nose_deltaz_bottom_bulge_b,
        nose_deltay_bulge_b,
        dir=nose_dir_b,
        bulge_factor=nose_bulge_factor_b
    )

    grad_multiplier_x_1_fuselage_b = torch.tensor([seg1_grad_multiplier_x_init_fuselage], dtype=torch.float32, device=device)
    grad_multiplier_x_2_fuselage_b = torch.tensor([seg2_grad_multiplier_x_init_fuselage], dtype=torch.float32, device=device)

    fuselage_batched = BatchFuselage(
        primary_segment1_batched,
        primary_segment2_batched,
        nose_batched,
        grad_multiplier_x_1_fuselage_b,
        grad_multiplier_x_2_fuselage_b,
        initialize=True
    )

    # Create batched wings
    xy_raw_b = torch.tensor(xy_raw_init, dtype=torch.float32, device=device).unsqueeze(0)  # Add batch dimension
    alpha1_b = torch.tensor([alpha1_init], dtype=torch.float32, device=device)
    alpha2_b = torch.tensor([alpha2_init], dtype=torch.float32, device=device)
    chord1_b = torch.tensor([chord1_init], dtype=torch.float32, device=device)
    chord2_b = torch.tensor([chord2_init], dtype=torch.float32, device=device)
    span1_b = torch.tensor([span1_init], dtype=torch.float32, device=device)
    span2_b = torch.tensor([span2_init], dtype=torch.float32, device=device)
    cl1_b = torch.tensor([cl1_init], dtype=torch.float32, device=device)
    cl2_b = torch.tensor([cl2_init], dtype=torch.float32, device=device)

    wing1_batched = BatchBezWing(xy_raw_b, alpha1_b, chord1_b, span1_b, cl1_b, initialize=True)
    wing2_batched = BatchBezWing(xy_raw_b, alpha2_b, chord2_b, span2_b, cl2_b, initialize=True)

    # Set batched wing base positions to match fuselage wingbase parameters
    wing1_batched.wingbase_xyz = wingbase_xyz1_b
    wing1_batched.dihedral_angle = dihedral1_b
    wing2_batched.wingbase_xyz = wingbase_xyz2_b
    wing2_batched.dihedral_angle = dihedral2_b

    # --- Batched Tesselation Calculations ---
    _, ps1_surface_area_batched, ps1_volume_batched = fuselage_batched.primary_segment1.getCrossSectionSurfaceAreaVolumeTesselation(n_eval_points)
    _, ps2_surface_area_batched, ps2_volume_batched = fuselage_batched.primary_segment2.getCrossSectionSurfaceAreaVolumeTesselation(n_eval_points)
    bridge_surface_area_batched, bridge_volume_batched = fuselage_batched.bridge_segment.getSurfaceAreaAndVolumeTesselation(n_eval_points)
    nose_surface_area_batched, nose_volume_batched = fuselage_batched.nose.getSurfaceAreaAndVolumeTesselation(n_eval_points)
    fuselage_max_cross_section_area_batched, fuselage_total_surface_area_batched, fuselage_total_volume_batched = fuselage_batched.getSurfaceAreaAndVolumeTesselation(n_eval_points)


    # drag calculations
    rho = 1.225  # air density at sea level [kg/m^3]
    mu = 1.789e-5  # dynamic viscosity of air at sea level [kg/(m*s)]
    V = 100.0  # airspeed [m/s]

    # Non-batch drag calculation
    D_nonbatch, D_n, CD0_fus_nonbatch, S_wet_nonbatch, S_ref_nonbatch = fuselage.getDrag(rho, mu, V, fuselage_max_cross_section_area, fuselage_total_surface_area)
    
    # Batch drag calculation
    D_batch, D_n_b, CD0_fus_batch, S_wet_batch, S_ref_batch = fuselage_batched.getDrag(rho, mu, V, fuselage_max_cross_section_area_batched, fuselage_total_surface_area_batched)

    # mass calculations
    rho_mass = 1.225  # air density [kg/m^3]
    V_mass = 50.0     # airspeed [m/s]

    # Non-batch mass calculations
    wing1_mass_nonbatch = wing1.getWingMass(V_mass, rho_mass)
    wing2_mass_nonbatch = wing2.getWingMass(V_mass, rho_mass)
    total_wing_mass_nonbatch = wing1_mass_nonbatch + wing2_mass_nonbatch

    # Calculate wing lifts for fuselage mass calculation
    wing1_lift_nonbatch = wing1.getNormalizedLift() * 0.5 * rho_mass * V_mass**2
    wing2_lift_nonbatch = wing2.getNormalizedLift() * 0.5 * rho_mass * V_mass**2
    
    fuselage_mass_nonbatch = fuselage.getFirstOrderFuselageMass(wing1_lift_nonbatch, wing2_lift_nonbatch, fuselage_total_surface_area)

    # Batch mass calculations
    wing1_mass_batch = wing1_batched.getWingMass(V_mass, rho_mass)
    wing2_mass_batch = wing2_batched.getWingMass(V_mass, rho_mass)
    total_wing_mass_batch = wing1_mass_batch + wing2_mass_batch

    # Calculate wing lifts for fuselage mass calculation
    wing1_lift_batch = wing1_batched.getNormalizedLift() * 0.5 * rho_mass * V_mass**2
    wing2_lift_batch = wing2_batched.getNormalizedLift() * 0.5 * rho_mass * V_mass**2
    
    fuselage_mass_batch = fuselage_batched.getFirstOrderFuselageMass(wing1_lift_batch, wing2_lift_batch, fuselage_total_surface_area_batched)

    # results comparison

    # --- Test getSurfaceAreaTesselation ---
    if test_surface_area:
        print("\n--- Surface Area Tesselation ---")
        print(f"Primary Segment 1 Surface Area: {ps1_surface_area:.3f}  | batched: {ps1_surface_area_batched.item():.3f}")
        print(f"Primary Segment 2 Surface Area: {ps2_surface_area:.3f}  | batched: {ps2_surface_area_batched.item():.3f}")
        if hasattr(fuselage, 'bridge_segment') and fuselage.bridge_segment is not None:
            print(f"Bridge Segment Surface Area: {bridge_surface_area:.3f}  | batched: {bridge_surface_area_batched.item():.3f}")
        else:
            print("Bridge Segment not found or not initialized in (non-batch) Fuselage.")
        print(f"Nose Segment Surface Area: {nose_surface_area:.3f}  | batched: {nose_surface_area_batched.item():.3f}")
        print(f"Total Fuselage Surface Area (from Fuselage class): {fuselage_total_surface_area:.3f}  | batched: {fuselage_total_surface_area_batched.item():.3f}")

    # --- Test getVolumeTesselation ---
    if test_volume:
        print("\n--- Volume Tesselation ---")
        print(f"Primary Segment 1 Volume: {ps1_volume:.3f}  | batched: {ps1_volume_batched.item():.3f}")
        print(f"Primary Segment 2 Volume: {ps2_volume:.3f}  | batched: {ps2_volume_batched.item():.3f}")
        if hasattr(fuselage, 'bridge_segment') and fuselage.bridge_segment is not None:
            print(f"Bridge Segment Volume: {bridge_volume:.3f}  | batched: {bridge_volume_batched.item():.3f}")
        else:
            print("Bridge Segment not found or not initialized in (non-batch) Fuselage.")
        print(f"Nose Segment Volume: {nose_volume:.3f}  | batched: {nose_volume_batched.item():.3f}")
        print(f"Total Fuselage Volume (from Fuselage class): {fuselage_total_volume:.3f}  | batched: {fuselage_total_volume_batched.item():.3f}")

    # --- Test Drag Calculations ---
    if test_drag:
        print("\n--- Drag Results ---")
        print(f"Drag Force [N]: {D_nonbatch:.3f}  | batched: {D_batch.item():.3f}")
        print(f"Drag Coefficient CD0: {CD0_fus_nonbatch:.4f}  | batched: {CD0_fus_batch.item():.4f}")
        print(f"Wetted Area [m²]: {S_wet_nonbatch:.3f}  | batched: {S_wet_batch.item():.3f}")
        print(f"Reference Area [m²]: {S_ref_nonbatch:.3f}  | batched: {S_ref_batch.item():.3f}")

    # --- Test Mass Calculations ---
    if test_mass:
        print("\n--- Mass Results ---")
        print(f"Wing 1 Mass [kg]: {wing1_mass_nonbatch:.3f}  | batched: {wing1_mass_batch.item():.3f}")
        print(f"Wing 2 Mass [kg]: {wing2_mass_nonbatch:.3f}  | batched: {wing2_mass_batch.item():.3f}")
        print(f"Total Wing Mass [kg]: {total_wing_mass_nonbatch:.3f}  | batched: {total_wing_mass_batch.item():.3f}")
        print(f"Fuselage Mass [kg]: {fuselage_mass_nonbatch:.3f}  | batched: {fuselage_mass_batch.item():.3f}")
        print(f"Total Aircraft Mass [kg]: {total_wing_mass_nonbatch + fuselage_mass_nonbatch:.3f}  | batched: {(total_wing_mass_batch + fuselage_mass_batch).item():.3f}")

    # --- Test Curvature Calculations ---
    if test_convexity:
        print("\n--- Convexity Test ---")
        
        # Non-batch convexity evaluation
        convexity_nonbatch = fuselage.evaluateConvexity()
        print(f"Non-batch fuselage convexity: {convexity_nonbatch}")
        
        # Batch convexity evaluation
        convexity_batch = fuselage_batched.evaluateConvexity()
        print(f"Batch fuselage convexity: {convexity_batch.item()}")
        
        # Calculate deviation if both are numeric values
        if isinstance(convexity_nonbatch, (int, float)) and not isinstance(convexity_batch, bool):
            convexity_dev = np.abs(convexity_nonbatch - convexity_batch.item()) / convexity_batch.item() * 100
            print(f"Convexity % Deviation: {convexity_dev:.1f}%")

    # --- Test Self-Intersection ---
    if test_self_intersection:
        print("\n--- Self-Intersection Test ---")
        
        # Non-batch self-intersection check
        self_intersection_nonbatch = fuselage.checkSelfIntersection()
        print(f"Non-batch fuselage self-intersection: {self_intersection_nonbatch}")
        
        # Batch self-intersection check
        self_intersection_batch = fuselage_batched.checkSelfIntersection()
        print(f"Batch fuselage self-intersection: {self_intersection_batch.tolist()}")
        
        if isinstance(self_intersection_batch, torch.Tensor):
            batch_result = self_intersection_batch.cpu().numpy()
            matches = np.all(batch_result == self_intersection_nonbatch)
            print(f"Self-intersection results match: {matches}")
            if not matches:
                print("Mismatched indices:", np.where(batch_result != self_intersection_nonbatch)[0])

    # --- Test Frontal Area ---
    if test_frontal_area:
        print("\n--- Frontal Area Test ---")
        # Non-batch frontal area calculation
        frontal_area_nonbatch = fuselage.getFrontalArea(n_points=20)
        # Batch frontal area calculation
        frontal_area_batch = fuselage_batched.getFrontalArea(n_points=20)
        print(f"Frontal Area [m²]: {frontal_area_nonbatch:.3f}  | batched: {frontal_area_batch.item():.3f}")

        if frontal_area_batch.item() != 0:
            frontal_area_dev = np.abs(frontal_area_nonbatch - frontal_area_batch.item()) / frontal_area_batch.item() * 100
            print(f"Frontal Area % Deviation: {frontal_area_dev:.1f}%")

    # ------------------------------------------------------------
    #    Summary of batch - non batch functionality comparison
    # ------------------------------------------------------------

    print("\n --------- Deviations ---------")
    # --- Percentage Deviation for Surface Area ---
    if test_surface_area and fuselage_total_surface_area_batched != 0:
        surface_area_dev = np.abs(fuselage_total_surface_area - fuselage_total_surface_area_batched.item()) / fuselage_total_surface_area_batched.item() * 100
        print(f"Surface Area % Deviation: {surface_area_dev:.1f}%")

    # --- Percentage Deviation for Volume ---
    if test_volume and fuselage_total_volume_batched != 0:
        volume_dev = np.abs(fuselage_total_volume - fuselage_total_volume_batched.item()) / fuselage_total_volume_batched.item() * 100
        print(f"Volume % Deviation: {volume_dev:.1f}%")

    # --- Percentage Deviation for Drag ---
    if test_drag:
        if D_batch.item() != 0:
            drag_dev = np.abs(D_nonbatch - D_batch.item()) / D_batch.item() * 100
            print(f"Drag Force % Deviation: {drag_dev:.1f}%")
        if CD0_fus_batch.item() != 0:
            cd0_dev = np.abs(CD0_fus_nonbatch - CD0_fus_batch.item()) / CD0_fus_batch.item() * 100
            print(f"Drag Coefficient % Deviation: {cd0_dev:.1f}%")

    # --- Percentage Deviation for Mass ---
    if test_mass:
        if total_wing_mass_batch.item() != 0:
            wing_mass_dev = np.abs(total_wing_mass_nonbatch - total_wing_mass_batch.item()) / total_wing_mass_batch.item() * 100
            print(f"Total Wing Mass % Deviation: {wing_mass_dev:.1f}%")
        if fuselage_mass_batch.item() != 0:
            fuselage_mass_dev = np.abs(fuselage_mass_nonbatch - fuselage_mass_batch.item()) / fuselage_mass_batch.item() * 100
            print(f"Fuselage Mass % Deviation: {fuselage_mass_dev:.1f}%")
        total_mass_nonbatch = total_wing_mass_nonbatch + fuselage_mass_nonbatch
        total_mass_batch = total_wing_mass_batch + fuselage_mass_batch
        if total_mass_batch.item() != 0:
            total_mass_dev = np.abs(total_mass_nonbatch - total_mass_batch.item()) / total_mass_batch.item() * 100
            print(f"Total Aircraft Mass % Deviation: {total_mass_dev:.1f}%")

    print("\nTest script finished.")


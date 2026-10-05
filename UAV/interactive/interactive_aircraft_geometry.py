import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# Add project root to path for UAV.* imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))  # Go up two levels from subsystems/
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator, perform_cebgan_inference

from UAV.geometry.aircraft import Aircraft
from UAV.geometry.bezwing import BezWing
from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.nosetail import NoseTailSegment
from UAV.geometry.fuselage import Fuselage
from UAV.geometry.internals import Internals
from UAV.geometry.mission import Mission

# -------------------------------
#    Test Live Plotting of Aircraft
# -------------------------------

if __name__ == "__main__":

    generator, data_mean, data_std, cz = initialize_cebgan_generator()
    
    # Default aerodynamic parameters (in the middle of their ranges)
    cl1_init = 1.1      # Middle of 0.8 to 1.4
    cl2_init = 1.1      # Middle of 0.8 to 1.4
    noise_type = 'none'  # No noise for consistent results

    alt_init = 0.0      # Assume sea level initially [m]
    V_init = 187.2      # Approx 0.55 Ma at sea level [m/s]

    # Wing 1 parameters
    chord1_init = 0.5
    span1_init = 2.5
    dihedral_angle1_init = 5
    wingbase_x1_init = 1
    wingbase_y1_init = 0.5
    wingbase_z1_init = 0.2
    
    # Wing 2 parameters 
    chord2_init = 0.2
    span2_init = 1.0
    dihedral_angle2_init = 30
    wingbase_x2_init = -1
    wingbase_y2_init = 0.2
    wingbase_z2_init = 0.4
    
    # Primary Segment 1 parameters
    seg1_bb_width_init = 0.2
    seg1_bb_height_init = 0.6
    seg1_Z_roof_init = 0.5
    seg1_Z_floor_init = -0.2
    seg1_grad_multiplier_init = 0.4
    seg1_grad_multiplier_x_init = 0.5
    
    # Primary Segment 2 parameters
    seg2_bb_width_init = 0.1
    seg2_bb_height_init = 0.3
    seg2_Z_roof_init = 0.5
    seg2_Z_floor_init = 0.3
    seg2_grad_multiplier_init = 0.15
    seg2_grad_multiplier_x_init = 0.5

    # Nose parameters (defaults from nosetail.py example)
    nose_dir_init = 1
    nose_deltax_tip_init = 2.0
    nose_deltaz_tip_init = -0.1
    nose_deltaz_top_bulge_init = 0.4
    nose_deltaz_bottom_bulge_init = 0.0
    nose_deltay_bulge_init = 0.3
    nose_bulge_factor_init = 0.7
    nose_grad_multiplier_x_init = 0.1 # Fixed for now

    # Create initial mission to get initial aero conditions for airfoil gen
    mission_init = Mission(V=V_init, alt=alt_init)
    rho_init, mu_init, a_init = mission_init.getDensityViscositySpeedofSound()
    ma_init_calc = V_init / a_init
    re1_init_calc = (rho_init * V_init * chord1_init) / mu_init
    re2_init_calc = (rho_init * V_init * chord2_init) / mu_init

    # Generate initial airfoil profiles using calculated Ma and Re
    airfoil_points1, aoa1 = perform_cebgan_inference(
        generator, data_mean, data_std, cz,
        float(ma_init_calc), float(re1_init_calc), float(cl1_init), noise_type
    )
    airfoil_points2, aoa2 = perform_cebgan_inference(
        generator, data_mean, data_std, cz,
        float(ma_init_calc), float(re2_init_calc), float(cl2_init), noise_type
    )
    xy_raw1 = airfoil_points1[0]
    xy_raw2 = airfoil_points2[0]
    alpha1_init = float(aoa1[0][0])  # Use the generated optimal AoA
    alpha2_init = float(aoa2[0][0])  # Use the generated optimal AoA

    fig = plt.figure(figsize=(15, 10))
    plot_area = fig.add_subplot(111, projection='3d')
    plot_area.grid(False) # Remove background grid

    # Set background to white and remove panes
    fig.patch.set_facecolor('white')
    plot_area.patch.set_facecolor('white')
    plot_area.xaxis.pane.fill = False
    plot_area.yaxis.pane.fill = False
    plot_area.zaxis.pane.fill = False
    plot_area.xaxis.pane.set_edgecolor('w')
    plot_area.yaxis.pane.set_edgecolor('w')
    plot_area.zaxis.pane.set_edgecolor('w')

    # Adjust the main plot area to make room for sliders and constraint indicators
    plot_area.set_position([0.30, 0.20, 0.65, 0.75])
    
    
    def update_plot(val):
        chord1 = s_chord1.val
        span1 = s_span1.val
        dihedral_angle1 = s_dihedral1.val
        wingbase_x1 = s_wingbase_x1.val
        wingbase_y1 = s_wingbase_y1.val
        wingbase_z1 = s_wingbase_z1.val
        
        chord2 = s_chord2.val
        span2 = s_span2.val
        dihedral_angle2 = s_dihedral2.val
        wingbase_x2 = s_wingbase_x2.val
        wingbase_y2 = s_wingbase_y2.val
        wingbase_z2 = s_wingbase_z2.val
        
        # Get box positions and dimensions from sliders (Y is always 0)
        box_centers = np.array([
            [s_box1_x.val, 0.0, s_box1_z.val],
            [s_box2_x.val, 0.0, s_box2_z.val],
            [s_box3_x.val, 0.0, s_box3_z.val]
        ])
        box_dimensions = np.array([
            [s_box1_length.val, s_box1_width.val, s_box1_height.val],
            [s_box2_length.val, s_box2_width.val, s_box2_height.val],
            [s_box3_length.val, s_box3_width.val, s_box3_height.val]
        ])
        internals = Internals(box_centers, box_dimensions)
        internalsbase_xyz = np.array([s_internals_x.val, 0.0, s_internals_z.val])
        
        seg1_bb_width = s_seg1_bb_width.val
        seg1_bb_height = s_seg1_bb_height.val
        seg1_Z_roof = s_seg1_z_roof.val
        seg1_Z_floor = s_seg1_z_floor.val
        seg1_grad_multiplier = s_seg1_gradient.val
        seg1_grad_multiplier_x = s_seg1_gradient_x.val
        
        seg2_bb_width = s_seg2_bb_width.val
        seg2_bb_height = s_seg2_bb_height.val
        seg2_Z_roof = s_seg2_z_roof.val
        seg2_Z_floor = s_seg2_z_floor.val
        seg2_grad_multiplier = s_seg2_gradient.val
        seg2_grad_multiplier_x = s_seg2_gradient_x.val
        
        nose_dir = int(round(s_nose_dir.val))
        nose_deltax_tip = s_nose_deltax_tip.val
        nose_deltaz_tip = s_nose_deltaz_tip.val
        nose_deltaz_top_bulge = s_nose_deltaz_top_bulge.val
        nose_deltaz_bottom_bulge = s_nose_deltaz_bottom_bulge.val
        nose_deltay_bulge = s_nose_deltay_bulge.val
        nose_bulge_factor = s_nose_bulge_factor.val
        
        res = int(round(s_res.val))
        
        cl1 = float(s_cl1.val)
        cl2 = float(s_cl2.val)
        V = float(s_V.val)
        alt = float(s_alt.val * 1000) # Convert km slider value to meters

        mission = Mission(V, alt)
        rho, mu, a = mission.getDensityViscositySpeedofSound()

        # Calculate Ma and Re for both wings
        ma = V / a
        re1 = (rho * V * chord1) / mu
        re2 = (rho * V * chord2) / mu

        wingbase_xyz1 = [wingbase_x1, wingbase_y1, wingbase_z1]
        wingbase_xyz2 = [wingbase_x2, wingbase_y2, wingbase_z2]
        
        seg1_wingbase_xyz = [wingbase_x1, wingbase_y1, wingbase_z1]
        seg1_dihedral_angle = dihedral_angle1
        seg2_wingbase_xyz = [wingbase_x2, wingbase_y2, wingbase_z2]
        seg2_dihedral_angle = dihedral_angle2
            
        # Generate new airfoil profiles based on aerodynamic parameters
        airfoil_points1, aoa1 = perform_cebgan_inference(
            generator, data_mean, data_std, cz, ma, re1, cl1, noise_type
        )
        airfoil_points2, aoa2 = perform_cebgan_inference(
            generator, data_mean, data_std, cz, ma, re2, cl2, noise_type
        )
        
        xy_raw1 = airfoil_points1[0]
        xy_raw2 = airfoil_points2[0]
        alpha1 = float(aoa1[0][0])  # Extract optimal AoA
        alpha2 = float(aoa2[0][0])  # Extract optimal AoA
        
        wing1 = BezWing(xy_raw1, alpha1, chord1, span1, cl1)
        wing2 = BezWing(xy_raw2, alpha2, chord2, span2, cl2)
        
        segment1 = PrimarySegment([seg1_bb_width, seg1_bb_height],
                                 seg1_Z_roof, seg1_Z_floor,
                                 seg1_dihedral_angle,
                                 seg1_wingbase_xyz,
                                 seg1_grad_multiplier)
        
        segment2 = PrimarySegment([seg2_bb_width, seg2_bb_height],
                                 seg2_Z_roof, seg2_Z_floor,
                                 seg2_dihedral_angle,
                                 seg2_wingbase_xyz,
                                 seg2_grad_multiplier)
        
        # Create Nose segment (attaching to segment 1)
        nose = NoseTailSegment(segment1.upper_bezier_curve, 
                              segment1.lower_bezier_curve, 
                              segment1.boundingbox_curve, 
                              segment1.boundingbox_dimensions[1], segment1.wingbase_xyz[0], nose_grad_multiplier_x_init, # Using fixed grad mult
                              nose_deltax_tip, nose_deltaz_tip, nose_deltaz_top_bulge, 
                              nose_deltaz_bottom_bulge, nose_deltay_bulge,
                              dir=nose_dir, bulge_factor=nose_bulge_factor)
        
        fuselage = Fuselage(segment1, segment2, nose, seg1_grad_multiplier_x, seg2_grad_multiplier_x)
        
        aircraft = Aircraft(wing1, wing2, fuselage, internals,
                           dihedral_angle1, dihedral_angle2,
                           wingbase_xyz1, wingbase_xyz2,
                           internalsbase_xyz,
                           mission_init)
        
        # Update constraint values and colors
        bbox_constraint = aircraft.checkBoundingBoxSizeAgreement()
        placement_constraint = aircraft.checkWingPlacementAgreement()
        convexity_constraint = aircraft.fuselage.evaluateConvexity()
        
        re_feasible1 = 1e7 <= re1 <= 1e8
        re_feasible2 = 1e7 <= re2 <= 1e8
        ma_feasible = 0.2 <= ma <= 0.9
        cl_feasible1 = 0.8 <= cl1 <= 1.4
        cl_feasible2 = 0.8 <= cl2 <= 1.4
        
        overlap_matrix = internals.checkOverlap()
        box_overlap = overlap_matrix.sum() > 0
        
        # Check if boxes are inside fuselage
        box_inside_check = aircraft.checkIfInternalsInsideSurface(res=res)
        
        # Determine colors based on constraint values (red if > 0)
        bbox_color = 'red' if bbox_constraint > 0 else 'green'
        placement_color = 'red' if placement_constraint > 0 else 'green'
        convexity_color = 'red' if convexity_constraint > 0 else 'green'
        re_color1 = 'red' if not re_feasible1 else 'green'
        re_color2 = 'red' if not re_feasible2 else 'green'
        ma_color = 'red' if not ma_feasible else 'green'
        cl_color1 = 'red' if not cl_feasible1 else 'green'
        cl_color2 = 'red' if not cl_feasible2 else 'green'
        box_overlap_color = 'red' if box_overlap else 'green'
        box_inside_color = 'red' if box_inside_check != 0 else 'green'
        
        bbox_text.set_text(f"Bounding Box: {bbox_constraint:.4f}")
        bbox_text.set_color(bbox_color)
        
        placement_text.set_text(f"Wing Placement: {placement_constraint:.4f}")
        placement_text.set_color(placement_color)
        
        convexity_text.set_text(f"Fuselage Convexity: {convexity_constraint:.4f}")
        convexity_text.set_color(convexity_color)
        
        box_overlap_text.set_text(f"Box Overlap: {'Yes' if box_overlap else 'No'}")
        box_overlap_text.set_color(box_overlap_color)
        
        box_inside_text.set_text(f"Box Inside Check: {box_inside_check:.3f}")
        box_inside_text.set_color(box_inside_color)
        
        # Update drag calculation with current resolution
        fuselage_max_cross_section_area, fuselage_total_surface_area, fuselage_total_volume = aircraft.fuselage.getSurfaceAreaAndVolumeTesselation(int(round(s_res.val)))
        fuselage_frontal_area = aircraft.fuselage.getFrontalArea(n_points=res)
        D_fus, D_n, CD0_fus, S_wet_fus, S_ref_fus = aircraft.fuselage.getDrag(rho, mu, V, fuselage_frontal_area, fuselage_total_surface_area)
        cd0_text.set_text(f"Fuselage CD0: {CD0_fus:.5f}")
        drag_text.set_text(f"Sealevel 50 m/s Fuselage Drag: {D_fus:.1f}N")
        
        frontal_area = aircraft.fuselage.getFrontalArea(n_points=res)
        frontal_area_text.set_text(f"Frontal Area: {frontal_area:.3f}m²")
        
        # Update drag calculation with current resolution
        fuselage_max_cross_section_area, fuselage_total_surface_area, fuselage_total_volume = aircraft.fuselage.getSurfaceAreaAndVolumeTesselation(int(round(s_res.val)))
        fuselage_frontal_area = aircraft.fuselage.getFrontalArea(n_points=res)
        D_fus, D_n, CD0_fus, S_wet_fus, S_ref_fus = aircraft.fuselage.getDrag(rho, mu, V, fuselage_frontal_area, fuselage_total_surface_area)
        drag_info = f"Fuselage: CD0={CD0_fus:.5f}, D={D_fus:.1f}N, S_wet={S_wet_fus:.2f}m², S_ref={S_ref_fus:.2f}m²"
        
        plot_area.clear()
        plot_area.grid(False)

        # Set background to white and remove panes after clearing
        plot_area.patch.set_facecolor('white')
        plot_area.xaxis.pane.fill = False
        plot_area.yaxis.pane.fill = False
        plot_area.zaxis.pane.fill = False
        plot_area.xaxis.pane.set_edgecolor('w')
        plot_area.yaxis.pane.set_edgecolor('w')
        plot_area.zaxis.pane.set_edgecolor('w')

        figure_width = fig.get_figwidth()
        surf_wing1_L, surf_bounding_box1_L = aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, plot_area, figure_width, 'L', res)
        surf_wing1_R, surf_bounding_box1_R = aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, plot_area, figure_width, 'R', res)
        surf_wing2_L, surf_bounding_box2_L = aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, plot_area, figure_width, 'L', res)
        surf_wing2_R, surf_bounding_box2_R = aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, plot_area, figure_width, 'R', res)
        
        surf_fuselage = aircraft.fuselage.getFuselageSurface(plot_area, res, figure_width)
        
        box_surfaces = aircraft.internals.getBoxSurfaces(plot_area, aircraft.internalsbase_xyz, figure_width)
        
        plot_area.set_xlabel('X [m]')
        plot_area.set_ylabel('Y [m]')
        plot_area.set_zlabel('Z [m]')
        plot_area.set_title('Interactive Fuselage Model')
        
        # equal aspect, has to come after plotting
        xmin, xmax = plot_area.get_xlim()
        ymin, ymax = plot_area.get_ylim()
        zmin, zmax = plot_area.get_zlim()
        
        max_range = 4 / 2

        mid_x = (xmax + xmin) / 2
        mid_y = (ymax + ymin) / 2
        mid_z = (zmax + zmin) / 2
        
        plot_area.set_xlim(mid_x - max_range, mid_x + max_range)
        plot_area.set_ylim(mid_y - max_range, mid_y + max_range)
        plot_area.set_zlim(mid_z - max_range, mid_z + max_range)
        plot_area.set_box_aspect([1, 1, 1])
        
        fig.canvas.draw()
        fig.canvas.flush_events()

        plot_area.set_proj_type('ortho')
    
    wing1 = BezWing(xy_raw1, alpha1_init, chord1_init, span1_init, cl1_init)
    wing2 = BezWing(xy_raw2, alpha2_init, chord2_init, span2_init, cl2_init)
    
    segment1 = PrimarySegment([seg1_bb_width_init, seg1_bb_height_init],
                             seg1_Z_roof_init, seg1_Z_floor_init,
                             dihedral_angle1_init,  # Using wing1 dihedral for segment1
                             [wingbase_x1_init, wingbase_y1_init, wingbase_z1_init],  # Using wing1 base for segment1
                             seg1_grad_multiplier_init)
    
    segment2 = PrimarySegment([seg2_bb_width_init, seg2_bb_height_init],
                             seg2_Z_roof_init, seg2_Z_floor_init,
                             dihedral_angle2_init,  # Using wing2 dihedral for segment2
                             [wingbase_x2_init, wingbase_y2_init, wingbase_z2_init],  # Using wing2 base for segment2
                             seg2_grad_multiplier_init)
    
    # Create initial nose segment (attaching to segment1)
    nose = NoseTailSegment(segment1.upper_bezier_curve, 
                          segment1.lower_bezier_curve, 
                          segment1.boundingbox_curve, 
                          segment1.boundingbox_dimensions[1], 
                          segment1.wingbase_xyz[0], nose_grad_multiplier_x_init, 
                          nose_deltax_tip_init, nose_deltaz_tip_init, nose_deltaz_top_bulge_init, 
                          nose_deltaz_bottom_bulge_init, nose_deltay_bulge_init,
                          dir=nose_dir_init, bulge_factor=nose_bulge_factor_init)
    
    fuselage = Fuselage(segment1, segment2, nose, seg1_grad_multiplier_x_init, seg2_grad_multiplier_x_init)

    box_centers = np.array([
        [0.0, 0.0, 0.0],  # Box 1 center
        [0.5, 0.0, 0.2],  # Box 2 center
        [-0.5, 0.0, 0.1]  # Box 3 center
    ])
    box_dimensions = np.array([
        [0.5, 0.3, 0.3],  # Box 1 dimensions
        [0.4, 0.25, 0.25],  # Box 2 dimensions
        [0.4, 0.25, 0.25]   # Box 3 dimensions
    ])
    internals_init = Internals(box_centers, box_dimensions)

    internalsbase_xyz = np.array([0.0, 0.0, 0.0])

    aircraft = Aircraft(wing1, wing2, fuselage, internals_init,
                       dihedral_angle1_init, dihedral_angle2_init,
                       [wingbase_x1_init, wingbase_y1_init, wingbase_z1_init],
                       [wingbase_x2_init, wingbase_y2_init, wingbase_z2_init],
                       internalsbase_xyz,
                       mission_init)
    
    res_init = 8
    
    figure_width = fig.get_figwidth()
    surf_wing1_L, surf_bounding_box1_L = aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, plot_area, figure_width, 'L', res_init)
    surf_wing1_R, surf_bounding_box1_R = aircraft.wing1.getWingSurfaces(aircraft.wingbase_xyz1, aircraft.dihedral_angle1, plot_area, figure_width, 'R', res_init)
    surf_wing2_L, surf_bounding_box2_L = aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, plot_area, figure_width, 'L', res_init)
    surf_wing2_R, surf_bounding_box2_R = aircraft.wing2.getWingSurfaces(aircraft.wingbase_xyz2, aircraft.dihedral_angle2, plot_area, figure_width, 'R', res_init)
    
    surf_fuselage = aircraft.fuselage.getFuselageSurface(plot_area, res_init, figure_width)

    bbox_constraint = aircraft.checkBoundingBoxSizeAgreement()
    placement_constraint = aircraft.checkWingPlacementAgreement()
    convexity_constraint = aircraft.fuselage.evaluateConvexity()
 
    # Determine initial colors (green if constraints are satisfied, red if violated)
    bbox_color = 'red' if bbox_constraint > 0 else 'green'
    placement_color = 'red' if placement_constraint > 0 else 'green'
    convexity_color = 'red' if convexity_constraint > 0 else 'green'
    
    # Create a separate axes for constraint indicators closer to the plot
    constraints_ax = fig.add_axes([0.86, 0.15, 0.12, 0.65])
    constraints_ax.axis('off')  # Hide axes

    rho = 1.225
    mu = 1.81e-5
    V = 50         # m/s

    # Initial drag calculation with initial resolution
    fuselage_max_cross_section_area, fuselage_total_surface_area, fuselage_total_volume = aircraft.fuselage.getSurfaceAreaAndVolumeTesselation(res_init)
    fuselage_frontal_area = aircraft.fuselage.getFrontalArea(n_points=res_init)
    D_fus, D_n, CD0_fus, S_wet_fus, S_ref_fus = aircraft.fuselage.getDrag(rho, mu, V, fuselage_frontal_area, fuselage_total_surface_area)
    drag_info = f"Fuselage: CD0={CD0_fus:.5f}, D={D_fus:.1f}N, S_wet={S_wet_fus:.2f}m², S_ref={S_ref_fus:.2f}m²"
    
    # Add text elements for constraints in the new area with tighter spacing
    spacing = 0.04
    bbox_text = constraints_ax.text(-0.1, 0.9, f"Bounding Box: {bbox_constraint:.4f}", 
                                   fontsize=10, color=bbox_color)
    
    placement_text = constraints_ax.text(-0.1, 0.9 - spacing, f"Wing Placement: {placement_constraint:.4f}", 
                                        fontsize=10, color=placement_color)
    
    convexity_text = constraints_ax.text(-0.1, 0.9 - 2*spacing, f"Fuselage Convexity: {convexity_constraint:.4f}", 
                                        fontsize=10, color=convexity_color)
    
    box_overlap_text = constraints_ax.text(-0.1, 0.9 - 3*spacing, f"Box Overlap: No", 
                                         fontsize=10, color='green')
    
    box_inside_text = constraints_ax.text(-0.1, 0.9 - 4*spacing, f"Box Inside Check: 0.000", 
                                        fontsize=10, color='green')
    
    # Add aerodynamic feasibility texts with tighter spacing
    re_text1 = constraints_ax.text(-0.1, 0.9 - 5*spacing, f"W1 Re: {re1_init_calc:.2e}", 
                                  fontsize=10, color='green')
    
    re_text2 = constraints_ax.text(-0.1, 0.9 - 6*spacing, f"W2 Re: {re2_init_calc:.2e}", 
                                  fontsize=10, color='green')
    
    ma_text = constraints_ax.text(-0.1, 0.9 - 7*spacing, f"Ma: {ma_init_calc:.3f}", 
                                 fontsize=10, color='green')
    
    cl_text1 = constraints_ax.text(-0.1, 0.9 - 8*spacing, f"W1 Cl: {cl1_init:.3f}", 
                                  fontsize=10, color='green')
    
    cl_text2 = constraints_ax.text(-0.1, 0.9 - 9*spacing, f"W2 Cl: {cl2_init:.3f}", 
                                  fontsize=10, color='green')
    
    cd0_text = constraints_ax.text(-0.1, 0.9 - 10*spacing, f"Fus CD0: {CD0_fus:.5f}", 
                                  fontsize=10, color='black')
    
    drag_text = constraints_ax.text(-0.1, 0.9 - 11*spacing, f"SL 50 m/s Fus Drag: {D_fus:.1f}N", 
                                  fontsize=10, color='black')

    frontal_area = aircraft.fuselage.getFrontalArea(n_points=res_init)
    frontal_area_text = constraints_ax.text(-0.1, 0.9 - 12*spacing, f"Frontal Area: {frontal_area:.3f}m²",
                                          fontsize=10, color='black')
    
    # Add resolution slider below constraints
    ax_res = plt.axes([0.86, 0.25, 0.10, 0.015]) # Positioned on the right, below constraints
    s_res = Slider(ax_res, 'Resolution', 4, 20, valinit=res_init, valstep=1)

    button_reset_view = Button(plt.axes([0.86, 0.15, 0.10, 0.05]), 'Reset View')

    def reset_view(event):
        plot_area.view_init(elev=15, azim=60)
        fig.canvas.draw_idle()

    button_reset_view.on_clicked(reset_view)

    # Create slider axes with better spacing and narrower columns
    plt.subplots_adjust(bottom=0.05)  # More space at bottom for additional sliders

    slider_width = 0.06
    slider_height = 0.015
    v_spacing = 0.020  # vertical spacing between sliders

    # Box position and dimension sliders on the right side
    sliders_right_x = 0.18  # X position for right-side box sliders
    

    box_top_y = 0.5   # Starting Y position for box sliders
    
    # Box 1 sliders
    ax_box1_x = plt.axes([sliders_right_x, box_top_y, slider_width, slider_height])
    s_box1_x = Slider(ax_box1_x, 'Box1 X', -2.0, 4.0, valinit=0.0)
    
    ax_box1_z = plt.axes([sliders_right_x, box_top_y - v_spacing, slider_width, slider_height])
    s_box1_z = Slider(ax_box1_z, 'Box1 Z', -0.5, 1.0, valinit=0.0)

    ax_box1_length = plt.axes([sliders_right_x, box_top_y - 2*v_spacing, slider_width, slider_height])
    s_box1_length = Slider(ax_box1_length, 'Box1 Length', 0.1, 2.0, valinit=0.5)
    
    ax_box1_width = plt.axes([sliders_right_x, box_top_y - 3*v_spacing, slider_width, slider_height])
    s_box1_width = Slider(ax_box1_width, 'Box1 Width', 0.1, 1.0, valinit=0.3)
    
    ax_box1_height = plt.axes([sliders_right_x, box_top_y - 4*v_spacing, slider_width, slider_height])
    s_box1_height = Slider(ax_box1_height, 'Box1 Height', 0.1, 1.0, valinit=0.3)

    # Box 2 sliders
    box2_top_y = box_top_y - 6*v_spacing  # Add gap before box 2 parameters
    
    ax_box2_x = plt.axes([sliders_right_x, box2_top_y, slider_width, slider_height])
    s_box2_x = Slider(ax_box2_x, 'Box2 X', -2.0, 4.0, valinit=0.5)
    
    ax_box2_z = plt.axes([sliders_right_x, box2_top_y - v_spacing, slider_width, slider_height])
    s_box2_z = Slider(ax_box2_z, 'Box2 Z', -0.5, 1.0, valinit=0.2)

    ax_box2_length = plt.axes([sliders_right_x, box2_top_y - 2*v_spacing, slider_width, slider_height])
    s_box2_length = Slider(ax_box2_length, 'Box2 Length', 0.1, 2.0, valinit=0.4)
    
    ax_box2_width = plt.axes([sliders_right_x, box2_top_y - 3*v_spacing, slider_width, slider_height])
    s_box2_width = Slider(ax_box2_width, 'Box2 Width', 0.1, 1.0, valinit=0.25)
    
    ax_box2_height = plt.axes([sliders_right_x, box2_top_y - 4*v_spacing, slider_width, slider_height])
    s_box2_height = Slider(ax_box2_height, 'Box2 Height', 0.1, 1.0, valinit=0.25)

    # Box 3 sliders
    box3_top_y = box2_top_y - 6*v_spacing  # Add gap before box 3 parameters
    
    ax_box3_x = plt.axes([sliders_right_x, box3_top_y, slider_width, slider_height])
    s_box3_x = Slider(ax_box3_x, 'Box3 X', -2.0, 4.0, valinit=-0.5)
    
    ax_box3_z = plt.axes([sliders_right_x, box3_top_y - v_spacing, slider_width, slider_height])
    s_box3_z = Slider(ax_box3_z, 'Box3 Z', -0.5, 1.0, valinit=0.1)

    ax_box3_length = plt.axes([sliders_right_x, box3_top_y - 2*v_spacing, slider_width, slider_height])
    s_box3_length = Slider(ax_box3_length, 'Box3 Length', 0.1, 2.0, valinit=0.4)
    
    ax_box3_width = plt.axes([sliders_right_x, box3_top_y - 3*v_spacing, slider_width, slider_height])
    s_box3_width = Slider(ax_box3_width, 'Box3 Width', 0.1, 1.0, valinit=0.25)
    
    ax_box3_height = plt.axes([sliders_right_x, box3_top_y - 4*v_spacing, slider_width, slider_height])
    s_box3_height = Slider(ax_box3_height, 'Box3 Height', 0.1, 1.0, valinit=0.25)

    # Internals base position sliders
    internals_top_y = box3_top_y - 6*v_spacing  # Add gap before internals parameters

    ax_internals_x = plt.axes([sliders_right_x, internals_top_y, slider_width, slider_height])
    s_internals_x = Slider(ax_internals_x, 'Int Base X', -8.0, 8.0, valinit=0.0)

    ax_internals_z = plt.axes([sliders_right_x, internals_top_y - v_spacing, slider_width, slider_height])
    s_internals_z = Slider(ax_internals_z, 'Int Base Z', -0.5, 1.0, valinit=0.0)

    # Aerodynamic parameters on the left side of the plot
    sliders_left_x = 0.06       # X position for left-side sliders
    aero_x = sliders_left_x
    wing_x = sliders_left_x
    aero_top_y = 0.9   # Starting Y position for aero sliders
    
    ax_V = plt.axes([aero_x, aero_top_y, slider_width, slider_height])
    s_V = Slider(ax_V, 'V [m/s]', 50, 300, valinit=V_init)

    ax_alt = plt.axes([aero_x, aero_top_y - v_spacing, slider_width, slider_height])
    s_alt = Slider(ax_alt, 'Alt [km]', 0, 20, valinit=alt_init/1000)

    ax_cl1 = plt.axes([aero_x, aero_top_y - 2*v_spacing, slider_width, slider_height])
    s_cl1 = Slider(ax_cl1, 'W1 Cl', 0.8, 1.4, valinit=cl1_init)

    ax_cl2 = plt.axes([aero_x, aero_top_y - 3*v_spacing, slider_width, slider_height])
    s_cl2 = Slider(ax_cl2, 'W2 Cl', 0.8, 1.4, valinit=cl2_init)
    
    # Wing parameters on the left side of the plot
    wing_top_y = aero_top_y - 6*v_spacing   # Starting Y position for wing sliders
    
    # Wing 1 parameters
    ax_chord1 = plt.axes([wing_x, wing_top_y, slider_width, slider_height])
    s_chord1 = Slider(ax_chord1, 'W1 Chord', 0.1, 1.0, valinit=chord1_init)
    
    ax_span1 = plt.axes([wing_x, wing_top_y - v_spacing, slider_width, slider_height])
    s_span1 = Slider(ax_span1, 'W1 Span', 0.1, 5.0, valinit=span1_init)
    
    ax_dihedral1 = plt.axes([wing_x, wing_top_y - 2*v_spacing, slider_width, slider_height])
    s_dihedral1 = Slider(ax_dihedral1, 'W1 Dihed', -5, 30.0, valinit=dihedral_angle1_init)
    
    # Wing 1 position
    ax_wingbase_x1 = plt.axes([wing_x, wing_top_y - 3*v_spacing, slider_width, slider_height])
    s_wingbase_x1 = Slider(ax_wingbase_x1, 'W1 X', -2.0, 2.0, valinit=wingbase_x1_init)
    
    ax_wingbase_y1 = plt.axes([wing_x, wing_top_y - 4*v_spacing, slider_width, slider_height])
    s_wingbase_y1 = Slider(ax_wingbase_y1, 'W1 Y', 0.0, 1.0, valinit=wingbase_y1_init)
    
    ax_wingbase_z1 = plt.axes([wing_x, wing_top_y - 5*v_spacing, slider_width, slider_height])
    s_wingbase_z1 = Slider(ax_wingbase_z1, 'W1 Z', -0.5, 0.5, valinit=wingbase_z1_init)
    
    # Wing 2 parameters
    wing2_top_y = wing_top_y - 7*v_spacing  # Add some gap before wing 2 parameters
    
    ax_chord2 = plt.axes([wing_x, wing2_top_y, slider_width, slider_height])
    s_chord2 = Slider(ax_chord2, 'W2 Chord', 0.05, 0.5, valinit=chord2_init)
    
    ax_span2 = plt.axes([wing_x, wing2_top_y - v_spacing, slider_width, slider_height])
    s_span2 = Slider(ax_span2, 'W2 Span', 0.1, 2.0, valinit=span2_init)
    
    ax_dihedral2 = plt.axes([wing_x, wing2_top_y - 2*v_spacing, slider_width, slider_height])
    s_dihedral2 = Slider(ax_dihedral2, 'W2 Dihed', -30, 60.0, valinit=dihedral_angle2_init)
    
    # Wing 2 position
    ax_wingbase_x2 = plt.axes([wing_x, wing2_top_y - 3*v_spacing, slider_width, slider_height])
    s_wingbase_x2 = Slider(ax_wingbase_x2, 'W2 X', -1.0, 1.0, valinit=wingbase_x2_init)
    
    ax_wingbase_y2 = plt.axes([wing_x, wing2_top_y - 4*v_spacing, slider_width, slider_height])
    s_wingbase_y2 = Slider(ax_wingbase_y2, 'W2 Y', 0.0, 1.0, valinit=wingbase_y2_init)
    
    ax_wingbase_z2 = plt.axes([wing_x, wing2_top_y - 5*v_spacing, slider_width, slider_height])
    s_wingbase_z2 = Slider(ax_wingbase_z2, 'W2 Z', 0.0, 1.0, valinit=wingbase_z2_init)
    
    # Fuselage parameters
    # Segment 1 parameters
    seg1_top_y = wing2_top_y - 7*v_spacing  # Add some gap before segment 1 parameters
    
    ax_seg1_bb_width = plt.axes([wing_x, seg1_top_y, slider_width, slider_height])
    s_seg1_bb_width = Slider(ax_seg1_bb_width, 'S1 BB Height', 0.1, 0.5, valinit=seg1_bb_width_init)
    
    ax_seg1_bb_height = plt.axes([wing_x, seg1_top_y - v_spacing, slider_width, slider_height])
    s_seg1_bb_height = Slider(ax_seg1_bb_height, 'S1 Segment Length', 0.3, 3.0, valinit=seg1_bb_height_init)
    
    ax_seg1_z_roof = plt.axes([wing_x, seg1_top_y - 2*v_spacing, slider_width, slider_height])
    s_seg1_z_roof = Slider(ax_seg1_z_roof, 'S1 Roof', -1.0, 1.5, valinit=seg1_Z_roof_init)
    
    ax_seg1_z_floor = plt.axes([wing_x, seg1_top_y - 3*v_spacing, slider_width, slider_height])
    s_seg1_z_floor = Slider(ax_seg1_z_floor, 'S1 Floor', -1.0, 1.4, valinit=seg1_Z_floor_init)
    
    ax_seg1_gradient = plt.axes([wing_x, seg1_top_y - 4*v_spacing, slider_width, slider_height])
    s_seg1_gradient = Slider(ax_seg1_gradient, 'S1 Grad', 0.1, 1.0, valinit=seg1_grad_multiplier_init)

    ax_seg1_gradient_x = plt.axes([wing_x, seg1_top_y - 5*v_spacing, slider_width, slider_height])
    s_seg1_gradient_x = Slider(ax_seg1_gradient_x, 'S1 Grad X', 0.0, 1.0, valinit=seg1_grad_multiplier_x_init)
    
    # Segment 2 parameters
    seg2_top_y = seg1_top_y - 7*v_spacing  # Add some gap before segment 2 parameters
    
    ax_seg2_bb_width = plt.axes([wing_x, seg2_top_y, slider_width, slider_height])
    s_seg2_bb_width = Slider(ax_seg2_bb_width, 'S2 BB Height', 0.05, 0.3, valinit=seg2_bb_width_init)
    
    ax_seg2_bb_height = plt.axes([wing_x, seg2_top_y - v_spacing, slider_width, slider_height])
    s_seg2_bb_height = Slider(ax_seg2_bb_height, 'S2 Segment Length', 0.2, 3.0, valinit=seg2_bb_height_init)
    
    ax_seg2_z_roof = plt.axes([wing_x, seg2_top_y - 2*v_spacing, slider_width, slider_height])
    s_seg2_z_roof = Slider(ax_seg2_z_roof, 'S2 Roof', -1, 1.0, valinit=seg2_Z_roof_init)
    
    ax_seg2_z_floor = plt.axes([wing_x, seg2_top_y - 3*v_spacing, slider_width, slider_height])
    s_seg2_z_floor = Slider(ax_seg2_z_floor, 'S2 Floor', -1, 1, valinit=seg2_Z_floor_init)
    
    ax_seg2_gradient = plt.axes([wing_x, seg2_top_y - 4*v_spacing, slider_width, slider_height])
    s_seg2_gradient = Slider(ax_seg2_gradient, 'S2 Grad', 0.02, 1.0, valinit=seg2_grad_multiplier_init)

    ax_seg2_gradient_x = plt.axes([wing_x, seg2_top_y - 5*v_spacing, slider_width, slider_height])
    s_seg2_gradient_x = Slider(ax_seg2_gradient_x, 'S2 Grad X', 0.0, 1.0, valinit=seg2_grad_multiplier_x_init)
    
    # Nose parameters
    nose_top_y = seg2_top_y - 7*v_spacing # Add gap before nose parameters

    ax_nose_dir = plt.axes([wing_x, nose_top_y, slider_width, slider_height])
    s_nose_dir = Slider(ax_nose_dir, 'Nose Dir', -1, 1, valinit=nose_dir_init, valstep=2)
    
    ax_nose_deltax_tip = plt.axes([wing_x, nose_top_y - v_spacing, slider_width, slider_height])
    s_nose_deltax_tip = Slider(ax_nose_deltax_tip, 'Nose Δx Tip', 0, 5, valinit=nose_deltax_tip_init)

    ax_nose_bulge_factor = plt.axes([wing_x, nose_top_y - 2*v_spacing, slider_width, slider_height])
    s_nose_bulge_factor = Slider(ax_nose_bulge_factor, 'Nose Blg Fac', 0, 1, valinit=nose_bulge_factor_init)

    ax_nose_deltaz_tip = plt.axes([wing_x, nose_top_y - 3*v_spacing, slider_width, slider_height])
    s_nose_deltaz_tip = Slider(ax_nose_deltaz_tip, 'Nose Δz Tip', -1, 1, valinit=nose_deltaz_tip_init)

    ax_nose_deltaz_top_bulge = plt.axes([wing_x, nose_top_y - 4*v_spacing, slider_width, slider_height])
    s_nose_deltaz_top_bulge = Slider(ax_nose_deltaz_top_bulge, 'Nose Δz Top Blg', -1, 2, valinit=nose_deltaz_top_bulge_init)

    ax_nose_deltaz_bottom_bulge = plt.axes([wing_x, nose_top_y - 5*v_spacing, slider_width, slider_height])
    s_nose_deltaz_bottom_bulge = Slider(ax_nose_deltaz_bottom_bulge, 'Nose Δz Btm Blg', -1, 2, valinit=nose_deltaz_bottom_bulge_init)

    ax_nose_deltay_bulge = plt.axes([wing_x, nose_top_y - 6*v_spacing, slider_width, slider_height])
    s_nose_deltay_bulge = Slider(ax_nose_deltay_bulge, 'Nose Δy Blg', -1, 2, valinit=nose_deltay_bulge_init)

    # Register the update function with each slider
    # Box 1 sliders
    s_box1_x.on_changed(update_plot)
    s_box1_z.on_changed(update_plot)
    s_box1_length.on_changed(update_plot)
    s_box1_width.on_changed(update_plot)
    s_box1_height.on_changed(update_plot)

    # Box 2 sliders
    s_box2_x.on_changed(update_plot)
    s_box2_z.on_changed(update_plot)
    s_box2_length.on_changed(update_plot)
    s_box2_width.on_changed(update_plot)
    s_box2_height.on_changed(update_plot)

    # Box 3 sliders
    s_box3_x.on_changed(update_plot)
    s_box3_z.on_changed(update_plot)
    s_box3_length.on_changed(update_plot)
    s_box3_width.on_changed(update_plot)
    s_box3_height.on_changed(update_plot)

    # Internals base position sliders
    s_internals_x.on_changed(update_plot)
    s_internals_z.on_changed(update_plot)

    # Aerodynamic parameter sliders
    s_V.on_changed(update_plot)
    s_alt.on_changed(update_plot)
    s_cl1.on_changed(update_plot)
    s_cl2.on_changed(update_plot)

    # Wing parameter sliders
    s_chord1.on_changed(update_plot)
    s_span1.on_changed(update_plot)
    s_dihedral1.on_changed(update_plot)
    s_wingbase_x1.on_changed(update_plot)
    s_wingbase_y1.on_changed(update_plot)
    s_wingbase_z1.on_changed(update_plot)
    s_chord2.on_changed(update_plot)
    s_span2.on_changed(update_plot)
    s_dihedral2.on_changed(update_plot)
    s_wingbase_x2.on_changed(update_plot)
    s_wingbase_y2.on_changed(update_plot)
    s_wingbase_z2.on_changed(update_plot)

    # Fuselage parameter sliders
    s_seg1_bb_width.on_changed(update_plot)
    s_seg1_bb_height.on_changed(update_plot)
    s_seg1_z_roof.on_changed(update_plot)
    s_seg1_z_floor.on_changed(update_plot)
    s_seg1_gradient.on_changed(update_plot)
    s_seg1_gradient_x.on_changed(update_plot)
    s_seg2_bb_width.on_changed(update_plot)
    s_seg2_bb_height.on_changed(update_plot)
    s_seg2_z_roof.on_changed(update_plot)
    s_seg2_z_floor.on_changed(update_plot)
    s_seg2_gradient.on_changed(update_plot)
    s_seg2_gradient_x.on_changed(update_plot)

    # Nose parameter sliders
    s_nose_dir.on_changed(update_plot)
    s_nose_deltax_tip.on_changed(update_plot)
    s_nose_bulge_factor.on_changed(update_plot)
    s_nose_deltaz_tip.on_changed(update_plot)
    s_nose_deltaz_top_bulge.on_changed(update_plot)
    s_nose_deltaz_bottom_bulge.on_changed(update_plot)
    s_nose_deltay_bulge.on_changed(update_plot)

    s_res.on_changed(update_plot)


    # Call update_plot once initially to set up the plot correctly
    update_plot(None)

    plt.show()
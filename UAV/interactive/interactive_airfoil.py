import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider

# Add project root to path for UAV.* imports
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(script_dir))  # Go up two levels from subsystems/
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.subsystems.airfoil_model.cebgan_inference import initialize_cebgan_generator, perform_cebgan_inference

from UAV.geometry.bezwing import BezWing

def create_bezwing_interactive():
    generator, data_mean, data_std, cz = initialize_cebgan_generator()
    
    # Default parameters with specified ranges and middle initial positions
    default_cl = 1.1     # Middle of 0.8 to 1.4
    default_re = 5.5e7   # Middle of 1e7 to 1e8
    default_ma = 0.55    # Middle of 0.2 to 0.9
    default_chord = 0.25  # Default chord length in meters
    default_span = 1.0   # Default span length in meters
    noise_type = 'none'  # No noise for consistent results
    
    airfoil_points, aoa = perform_cebgan_inference(
        generator, data_mean, data_std, cz, 
        float(default_ma), float(default_re), float(default_cl), noise_type
    )
    
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor('white')
    ax = fig.add_subplot(111, projection='3d')
    ax.patch.set_facecolor('white')
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    # Add a 2D subplot to visualize the airfoil profile - smaller and more to the left
    ax_profile = fig.add_axes([0.05, 0.4, 0.25, 0.15])  # [left, bottom, width, height]
    ax_profile.set_title('Airfoil Profile')
    ax_profile.set_aspect('equal')
    ax_profile.grid(False)
    ax_profile.axis('off')
    
    # Adjust the main axes to make room for the sliders
    plt.subplots_adjust(bottom=0.35, top=0.85)
    
    fig.text(0.5, 0.92, 'BezWing Configuration', fontsize=14, fontweight='bold', ha='center')
    param_text = fig.text(0.5, 0.88, '', fontsize=12, ha='center')
    
    slider_cl = plt.axes([0.1, 0.25, 0.8, 0.03])
    cl_slider = Slider(ax=slider_cl, label='Cl', valmin=0.8, valmax=1.4, valinit=default_cl)
    
    slider_re = plt.axes([0.1, 0.20, 0.8, 0.03])
    re_slider = Slider(ax=slider_re, label='Re (×10⁷)', valmin=1.0, valmax=10.0, valinit=default_re/1e7)
    
    slider_ma = plt.axes([0.1, 0.15, 0.8, 0.03])
    ma_slider = Slider(ax=slider_ma, label='Ma', valmin=0.2, valmax=0.9, valinit=default_ma)
    
    slider_chord = plt.axes([0.1, 0.10, 0.8, 0.03])
    chord_slider = Slider(ax=slider_chord, label='Chord (m)', valmin=0.1, valmax=3.0, valinit=default_chord)
    
    slider_span = plt.axes([0.1, 0.05, 0.8, 0.03])
    span_slider = Slider(ax=slider_span, label='Span (m)', valmin=1.0, valmax=20.0, valinit=default_span)
    
    def update(_):
        cl = float(cl_slider.val)
        re = float(re_slider.val * 1e7)
        ma = float(ma_slider.val)
        chord = float(chord_slider.val)
        span = float(span_slider.val)
        
        airfoil_points, aoa = perform_cebgan_inference(
            generator, data_mean, data_std, cz, ma, re, cl, noise_type
        )
        
        # Extract the airfoil points from the first (and only) item in the batch
        xy_raw = airfoil_points[0]
        alpha = float(aoa[0][0])  # Extract AoA
        
        wing = BezWing(xy_raw=xy_raw, alpha=alpha, chord=chord, span=span, Cl=cl)
        
        normalized_lift = wing.getNormalizedLift()
        
        info_text = f"Cl: {cl:.2f}, Re: {re/1e7:.2f}×10⁷, Ma: {ma:.2f}, AoA: {alpha:.2f}°, Chord: {chord:.2f} m, Span: {span:.2f} m | Normalized Lift: {normalized_lift:.2f} m²"
        param_text.set_text(info_text)
        
        ax.clear()
        ax.grid(False)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('w')
        ax.yaxis.pane.set_edgecolor('w')
        ax.zaxis.pane.set_edgecolor('w')

        ax_profile.clear()
        
        # Plot the airfoil profile in 2D to clearly see shape changes
        ax_profile.plot(xy_raw[:, 0], xy_raw[:, 1], 'b-')
        ax_profile.set_title('Airfoil Profile', fontsize=10)
        ax_profile.set_xlim(0, 1)
        ax_profile.set_ylim(-0.2, 0.2)
        ax_profile.axis('off')
        ax_profile.set_aspect('equal')
        
        # Add small text below the profile with the parameters
        ax_profile.text(0.5, -0.15, f'Ma={ma:.2f}, Re={re/1e7:.1f}×10⁷, Cl={cl:.2f}', 
                       transform=ax_profile.transAxes, fontsize=8, ha='center')
        
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        ax.set_title('BezWing Interactive Viewer')
        
        wingbase_xyz = np.array([0, 0, 0])
        dihedral_angle = 0
        figure_width = fig.get_figwidth()
        surf_wing, surf_bounding_box = wing.getWingSurfaces(wingbase_xyz, dihedral_angle, ax, figure_width, 'L')
        
        # Adjust view to make visualization consistent
        ax.set_box_aspect([1, 1, 1])
        ax.set_ylim(0, span * 0.6)  # Scale y-axis based on span
        
        xmin, xmax = ax.get_xlim()
        zmin, zmax = ax.get_zlim()
        
        mid_x = (xmax + xmin) / 2
        mid_z = (zmax + zmin) / 2
        
        x_range = xmax - xmin
        z_range = zmax - zmin
        max_range = max(x_range, span * 0.6, z_range) / 2
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        fig.canvas.draw_idle()
        
    cl_slider.on_changed(update)
    re_slider.on_changed(update)
    ma_slider.on_changed(update)
    chord_slider.on_changed(update)
    span_slider.on_changed(update)
    
    update(None)
    
    
    plt.show()

if __name__ == "__main__":
    create_bezwing_interactive()
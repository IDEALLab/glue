import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Add parent directory to path for UAV imports
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)  # UAV directory
root_dir = os.path.dirname(parent_dir)  # repository root
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.geometry.bezier import BezierCurve

# ---------------------------------------------------
#     Testing of 2D Bezier Curve Functionalities (interactive)
# ---------------------------------------------------


if __name__ == "__main__":

    # Use floating-point arrays for all coordinates
    P0 = np.array([0.0, 0.0, 2.0])
    P1 = np.array([0.0, 1.0, 2.0])
    P2 = np.array([0.0, 4.0, 0.0])
    P3 = np.array([0.0, 4.0, -1.0])

    control_points = [P0, P1, P2, P3]
    bezier = BezierCurve('cubic', control_points)
    
    origin = np.array([0.0, 0.0, 0.0])
    point = np.array([0.0, 3.0, 1.0])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(bottom=0.15)
    
    t_values = np.linspace(0, 1, 100)
    
    # Initial curve plot
    curve_line, = ax1.plot([], [], '-', linewidth=2)  # Color will be set dynamically
    control_line, = ax1.plot([], [], 'ro-', alpha=0.3)
    markers = ax1.scatter([], [], color='red', s=100, picker=10)
    
    # Add origin and point markers
    origin_marker = ax1.scatter([], [], color='orange', s=150, marker='*', label='Origin')
    point_marker = ax1.scatter([], [], color='orange', s=150, marker='o', label='Point')
    vector_line, = ax1.plot([], [], color='orange', linestyle='--', alpha=0.5, label='Vector')
    
    # Add intersection point marker and scaled vector
    intersection_marker = ax1.scatter([], [], color='red', s=100, marker='x', label='Intersection')
    scaled_vector_line, = ax1.plot([], [], color='blue', linestyle='-', alpha=0.5, label='Scaled Vector')
    
    # Add text annotations
    intersection_text = ax1.text(0.05, 0.95, '', transform=ax1.transAxes, 
                                verticalalignment='top', bbox=dict(boxstyle='round', 
                                facecolor='wheat', alpha=0.5))
    
    inside_curve_text = ax1.text(0.05, 0.85, '', transform=ax1.transAxes,
                                verticalalignment='top', bbox=dict(boxstyle='round',
                                facecolor='lightblue', alpha=0.5))
    
    ax1.set_xlabel('Y')
    ax1.set_ylabel('Z')
    ax1.set_title('Cubic Bezier Curve in YZ Plane (Drag red/orange points)')
    ax1.grid(True)
    ax1.set_xlim(-1, 6)  # Set fixed limits to avoid rescaling
    ax1.set_ylim(-2, 3)
    ax1.legend()
    
    curvature_line, = ax2.plot([], [], 'g-', linewidth=2)
    ax2.set_xlabel('Parameter t')
    ax2.set_ylabel('Curvature')
    ax2.set_title('Curvature of Bezier Curve')
    ax2.grid(True)
    ax2.set_xlim(0, 1)
    
    active_point = None
    active_origin = False
    active_point_check = False
    
    def update_bezier():
        bezier.control_points = control_points
        
        curve_points = np.array([bezier.compute(t) for t in t_values])
        
        # Check for self-intersection and update curve color
        has_self_intersection = bezier.checkSelfIntersection()
        has_intersection_xz = bezier.checkSymmetryPlaneIntersectionFast('xz', offset=0)
        
        curve_color = 'red' if (has_self_intersection or has_intersection_xz) else 'green'
        
        status_text = 'Self-Intersection: YES' if has_self_intersection else 'Self-Intersection: NO'
        status_text += '\nSymmetry Plane Intersection: YES' if has_intersection_xz else 'Symmetry Plane Intersection: NO'
        intersection_text.set_text(status_text)
        
        curve_line.set_color(curve_color)
        curve_line.set_data(curve_points[:, 1], curve_points[:, 2])
        control_line.set_data([p[1] for p in control_points], [p[2] for p in control_points])
        markers.set_offsets(np.array([[p[1], p[2]] for p in control_points]))
        
        origin_marker.set_offsets([[origin[1], origin[2]]])
        point_marker.set_offsets([[point[1], point[2]]])
        
        vector_line.set_data([origin[1], point[1]], [origin[2], point[2]])
        
        is_relevant, value, t_sol, k = bezier.checkIfInsideCurve(origin, point)
        
        # Update intersection point and scaled vector if relevant
        if is_relevant and len(t_sol) > 0:
            # Get first valid solution
            t_sol_val = t_sol[0]
            k_val = k[0] if isinstance(k, np.ndarray) else k
            
            # Compute intersection point on Bezier curve
            intersection_point = bezier.compute(t_sol_val)
            intersection_marker.set_offsets([[intersection_point[1], intersection_point[2]]])
            
            # Compute scaled vector endpoint
            scaled_end = origin + 1/k_val * (point - origin)
            scaled_vector_line.set_data([origin[1], scaled_end[1]], [origin[2], scaled_end[2]])
            
            intersection_marker.set_visible(True)
            scaled_vector_line.set_visible(True)
            
            inside_text = f'Point Check:\nRelevant: {is_relevant}\nValue: {float(value):.3f}\nt_sol: {float(t_sol_val):.3f}\nk: {float(k_val):.3f}'
        else:
            # Hide intersection point and scaled vector if not relevant
            intersection_marker.set_visible(False)
            scaled_vector_line.set_visible(False)
            
            inside_text = f'Point Check:\nRelevant: {is_relevant}\nValue: {float(value):.3f}'
        
        inside_curve_text.set_text(inside_text)
        
        # Update curvature plot
        curvature = []
        for t in t_values:
            try:
                curv = bezier.computeSignedCurvature(t)
                curvature.append(curv)
            except Exception:
                curvature.append(0)
        
        curvature_line.set_data(t_values, curvature)
        
        # Update y-axis of curvature plot dynamically
        if curvature:
            min_curv = min(curvature)
            max_curv = max(curvature)
            padding = (max_curv - min_curv) * 0.1 if max_curv > min_curv else 0.1
            ax2.set_ylim(min_curv - padding, max_curv + padding)
        
        fig.canvas.draw_idle()
    
    def on_press(event):
        global active_point, active_origin, active_point_check, point
        if event.inaxes != ax1:
            return
        
        # Check if click is near origin
        if abs(origin[1] - event.xdata) < 0.2 and abs(origin[2] - event.ydata) < 0.2:
            active_origin = True
            return
            
        # Check if click is near point
        if abs(point[1] - event.xdata) < 0.2 and abs(point[2] - event.ydata) < 0.2:
            active_point_check = True
            return
        
        # Check if click is near a control point
        for i, control_point in enumerate(control_points):
            if abs(control_point[1] - event.xdata) < 0.2 and abs(control_point[2] - event.ydata) < 0.2:
                active_point = i
                break
    
    def on_motion(event):
        global active_point, active_origin, active_point_check
        if event.inaxes != ax1:
            return
        
        if active_origin:
            # Update origin position (keep x=0)
            origin[1] = event.xdata
            origin[2] = event.ydata
            update_bezier()
            return
            
        if active_point_check:
            # Update point position (keep x=0)
            point[1] = event.xdata
            point[2] = event.ydata
            update_bezier()
            return
        
        if active_point is not None:
            # Update control point position (keep x=0)
            control_points[active_point][1] = event.xdata
            control_points[active_point][2] = event.ydata
            update_bezier()
    
    def on_release(event):
        global active_point, active_origin, active_point_check
        active_point = None
        active_origin = False
        active_point_check = False
    
    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('button_release_event', on_release)
    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    
    update_bezier()
    
    # Use blitting for faster updates
    fig.canvas.draw()
    plt.show()


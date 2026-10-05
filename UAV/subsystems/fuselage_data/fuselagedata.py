import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import sys
import os
from tqdm import tqdm
import math

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

excel_path = os.path.join(current_dir, 'fuselagedata.xlsx')

from UAV.geometry.primarysegment import PrimarySegment
from UAV.geometry.bridgesegment import BridgeSegment
from UAV.geometry.nosetail import NoseTailSegment

np.random.seed(42)
n_samples = 200000
scale_factors = np.random.uniform(0.15, 0.4, size=n_samples)

def create_data():
    
    n_valid = 0

    df = pd.DataFrame()
  
    smootheness_samples = np.random.normal(loc=1.1, scale=0.15, size=n_samples)

    # front primary segment
    boundingbox_b_samples_front = np.random.normal(loc=2.6, scale=0.4, size=n_samples)
    boundingbox_a_samples_front = 0.3 * boundingbox_b_samples_front
    Z_roof_samples_front = np.random.normal(loc=0.9, scale=0.25, size=n_samples)
    Z_floor_samples_front = np.random.normal(loc=-0.9, scale=0.25, size=n_samples)
    grad_multiplier_samples_front = smootheness_samples   
    dihedral_angle_samples_front = np.random.normal(loc=5, scale=2, size=n_samples)
    wingbase_x_samples_front = np.zeros(n_samples)                                      # Fixed to 0
    wingbase_y_samples_front = np.random.normal(loc=1.5, scale=0.5, size=n_samples)    
    wingbase_z_samples_front = np.zeros(n_samples)                                      # Fixed to 0

    # rear primary segment
    boundingbox_b_samples_rear = np.random.normal(loc=1.8, scale=0.3, size=n_samples)   
    boundingbox_a_samples_rear = 0.3 * boundingbox_b_samples_rear
    grad_multiplier_samples_rear = smootheness_samples         
    
    # Create bimodal distribution for rear dihedral angle
    n_samples_half = n_samples // 2
    dihedral_angle_samples_rear_neg = np.random.normal(loc=-20, scale=8, size=n_samples_half)
    dihedral_angle_samples_rear_pos = np.random.normal(loc=20, scale=8, size=n_samples - n_samples_half)
    dihedral_angle_samples_rear = np.concatenate([dihedral_angle_samples_rear_neg, dihedral_angle_samples_rear_pos])
    np.random.shuffle(dihedral_angle_samples_rear)  # Shuffle to mix the two distributions
    
    wingbase_x_samples_rear = np.clip(np.random.normal(loc=-6.5, scale=1.0, size=n_samples), -100, 0)    
    wingbase_y_samples_rear = np.clip(np.random.normal(loc=0.4, scale=0.6, size=n_samples), 0, 100)    
    wingbase_z_samples_rear = np.random.normal(loc=0.0, scale=0.6, size=n_samples) 

    Z_roof_samples_rear = np.random.normal(loc=wingbase_z_samples_rear + 0.3, scale=0.4, size=n_samples)    # Roof relative to wingbase z
    Z_floor_samples_rear = np.random.normal(loc=wingbase_z_samples_rear - 0.3, scale=0.4, size=n_samples)   # Floor relative to wingbase z

    # bridge segment
    grad_multiplier_x1_samples_bridge = 0.5 * np.ones(n_samples)        # fixed transition smootheness
    grad_multiplier_x2_samples_bridge = 0.5 * np.ones(n_samples)        # fixed transition smootheness

    # nose segment, attached to front
    grad_multiplier_x_nose_samples = 0.4 * np.ones(n_samples)                                   # fixed transition smootheness
    delta_x_tip_samples_nose = np.random.normal(loc=4.5, scale=2.4, size=n_samples)             # variable nose length    
    delta_z_tip_samples_nose = np.zeros(n_samples)                                              # fixed tip position
    delta_z_bottom_bulge_samples_nose = np.zeros(n_samples)                                     # fixed bottom bulge
    delta_y_bulge_samples_nose = np.zeros(n_samples)                                            # no bulge in width
    dir_samples_nose = np.ones(n_samples, dtype=int)                                            # fix nose direction to 1 (positive x direction)
    bulge_factor_samples_nose = 0.6 * np.ones(n_samples)                                        # fixed bulge location

    delta_z_top_bulge_samples_nose = np.random.normal(loc=0.4, scale=0.1, size=n_samples)       # variable top bulge
    delta_z_top_bulge_samples_nose[np.random.rand(n_samples) < 0.5] = 0                         # make random half of top bulge equal to 0     
    
    pbar = tqdm(range(n_samples), ncols=100)

    for i in pbar:

        params_front = {
            'boundingbox_a': boundingbox_a_samples_front[i],
            'boundingbox_b': boundingbox_b_samples_front[i],
            'Z_roof': Z_roof_samples_front[i],
            'Z_floor': Z_floor_samples_front[i],
            'dihedral_angle': dihedral_angle_samples_front[i],
            'wingbase_x': wingbase_x_samples_front[i], # Always 0
            'wingbase_y': wingbase_y_samples_front[i],
            'wingbase_z': wingbase_z_samples_front[i], # Always 0
            'grad_multiplier': grad_multiplier_samples_front[i]
        }
        params_rear = {
            'boundingbox_a': boundingbox_a_samples_rear[i],
            'boundingbox_b': boundingbox_b_samples_rear[i],
            'Z_roof': Z_roof_samples_rear[i],
            'Z_floor': Z_floor_samples_rear[i],
            'dihedral_angle': dihedral_angle_samples_rear[i],
            'wingbase_x': wingbase_x_samples_rear[i],
            'wingbase_y': wingbase_y_samples_rear[i],
            'wingbase_z': wingbase_z_samples_rear[i],
            'grad_multiplier': grad_multiplier_samples_rear[i]
        }
        params_bridge = {
            'grad_multiplier_x1': grad_multiplier_x1_samples_bridge[i],
            'grad_multiplier_x2': grad_multiplier_x2_samples_bridge[i]
        }
        params_nose = {
            'grad_multiplier_x_1': grad_multiplier_x_nose_samples[i],
            'delta_x_tip': delta_x_tip_samples_nose[i],
            'delta_z_tip': delta_z_tip_samples_nose[i],
            'delta_z_top_bulge': delta_z_top_bulge_samples_nose[i],
            'delta_z_bottom_bulge': delta_z_bottom_bulge_samples_nose[i],
            'delta_y_bulge': delta_y_bulge_samples_nose[i],
            'dir': dir_samples_nose[i],
            'bulge_factor': bulge_factor_samples_nose[i]
        }

        # quick checks, front
        if params_front['wingbase_y'] < 0.05: continue # min fuselage half-width
        if params_front['boundingbox_a'] < 0.2: continue # min interface height
        if params_front['boundingbox_b'] < 0.4: continue # min segment length
        if params_front['boundingbox_a'] > params_front['boundingbox_b'] * 0.4: continue
        if params_front['boundingbox_a'] < params_front['boundingbox_b'] * 0.1: continue 
        if params_front['grad_multiplier'] < 0: continue
        if params_front['Z_floor'] >= params_front['Z_roof']: continue
        z_top_edge_bb_f = params_front['wingbase_z'] + params_front['boundingbox_a']/2 * np.cos(params_front['dihedral_angle'] * np.pi / 180)
        z_bottom_edge_bb_f = params_front['wingbase_z'] - params_front['boundingbox_a']/2 * np.cos(params_front['dihedral_angle'] * np.pi / 180)
        if z_top_edge_bb_f > params_front['Z_roof'] or z_bottom_edge_bb_f < params_front['Z_floor']: continue

        # quick checks, rear
        if params_rear['wingbase_y'] < 0.05: continue
        if params_rear['boundingbox_a'] < 0.1: continue
        if params_rear['boundingbox_b'] < 0.2: continue
        if params_rear['boundingbox_a'] > params_rear['boundingbox_b'] * 0.4: continue 
        if params_rear['boundingbox_a'] < params_rear['boundingbox_b'] * 0.1: continue 
        
        if params_rear['Z_roof'] > 1.1 * params_front['Z_roof']: continue       # make sure rear segment roof doesn't stick out into airflow too much
        if params_rear['Z_floor'] < 1.1 * params_front['Z_floor']: continue     # make sure rear segment floor doesn't stick out into airflow too much
        if params_rear['grad_multiplier'] < 0: continue
        if params_rear['Z_floor'] >= params_rear['Z_roof']: continue
        z_top_edge_bb_r = params_rear['wingbase_z'] + params_rear['boundingbox_a']/2 * np.cos(params_rear['dihedral_angle'] * np.pi / 180)
        z_bottom_edge_bb_r = params_rear['wingbase_z'] - params_rear['boundingbox_a']/2 * np.cos(params_rear['dihedral_angle'] * np.pi / 180)
        if z_top_edge_bb_r > params_rear['Z_roof'] or z_bottom_edge_bb_r < params_rear['Z_floor']: continue

        # ensure transition between front and rear segment is smooth
        if params_rear['wingbase_y'] < params_front['wingbase_y'] - 0.2 * np.abs(params_rear['wingbase_x']): continue
        if params_rear['Z_roof'] < params_front['Z_roof'] - 0.2 * np.abs(params_rear['wingbase_x']): continue
        if params_rear['Z_floor'] > params_front['Z_floor'] + 0.2 * np.abs(params_rear['wingbase_x']): continue

        # quick checks, nose
        if params_nose['delta_x_tip'] < 0.3: continue
        if params_nose['delta_x_tip'] < params_front['boundingbox_b']: continue
        if params_nose['delta_x_tip'] < 0.6 and (params_nose['delta_z_top_bulge'] > 0 or params_nose['delta_z_bottom_bulge'] > 0): continue
        if params_nose['delta_z_top_bulge'] > 0.2 * params_nose['delta_x_tip']: continue                                                            # no extreme short bulges allowed
        if params_nose['delta_z_bottom_bulge'] > 0.2 * params_front['boundingbox_b']: continue                                                      # no extreme short bulges allowed relative to main segment
        if params_nose['delta_x_tip'] < params_front['boundingbox_b'] and params_nose['delta_z_top_bulge'] > 0.05: continue                         # no bulge allowed for short noses
        
        # quick checks, bridge
        if params_bridge['grad_multiplier_x1'] < 0: continue
        if params_bridge['grad_multiplier_x2'] < 0: continue

        # ensure there is "some" space to bridge between rear and front primary segments: "some" space here is (somewhat arbitrarily) defined as .8 m
        if np.abs(params_rear['wingbase_x']) - params_rear['boundingbox_b']/2  - params_front['boundingbox_b']/2 < 0.8: continue

        # build segments and do the detailed checks
        try:
            # front
            seg_front = PrimarySegment(
                boundingbox_dimensions=np.array([params_front['boundingbox_a'], params_front['boundingbox_b']]),
                Z_roof=params_front['Z_roof'], Z_floor=params_front['Z_floor'],
                dihedral_angle=params_front['dihedral_angle'],
                wingbase_xyz=np.array([params_front['wingbase_x'], params_front['wingbase_y'], params_front['wingbase_z']]),
                grad_multiplier=params_front['grad_multiplier']
            )
            if seg_front.checkSelfIntersection(): continue
            if seg_front.checkSymmetryPlaneIntersection(): continue
            convexity_ok_front = (seg_front.evaluateConvexity() == 0)

            # rear
            seg_rear = PrimarySegment(
                boundingbox_dimensions=np.array([params_rear['boundingbox_a'], params_rear['boundingbox_b']]),
                Z_roof=params_rear['Z_roof'], Z_floor=params_rear['Z_floor'],
                dihedral_angle=params_rear['dihedral_angle'],
                wingbase_xyz=np.array([params_rear['wingbase_x'], params_rear['wingbase_y'], params_rear['wingbase_z']]),
                grad_multiplier=params_rear['grad_multiplier']
            )
            if seg_rear.checkSelfIntersection(): continue
            if seg_rear.checkSymmetryPlaneIntersection(): continue
            convexity_ok_rear = (seg_rear.evaluateConvexity() == 0)

            # bridge (only if segments are ok)
            bridge = BridgeSegment(
                seg_front.upper_bezier_curve, seg_rear.upper_bezier_curve,
                seg_front.lower_bezier_curve, seg_rear.lower_bezier_curve,
                seg_front.boundingbox_curve, seg_rear.boundingbox_curve,
                seg_front.boundingbox_dimensions[1], seg_rear.boundingbox_dimensions[1],
                seg_front.wingbase_xyz[0], seg_rear.wingbase_xyz[0],
                params_bridge['grad_multiplier_x1'], params_bridge['grad_multiplier_x2']
            )
            if bridge.checkOverlap(): continue

            # nose (only if front segment is ok)
            nose = NoseTailSegment(
                seg_front.upper_bezier_curve,
                seg_front.lower_bezier_curve,
                seg_front.boundingbox_curve,
                seg_front.boundingbox_dimensions[1],
                seg_front.wingbase_xyz[0], # x1
                params_nose['grad_multiplier_x_1'], # grad_multiplier_x_1 for nose
                params_nose['delta_x_tip'], params_nose['delta_z_tip'],
                params_nose['delta_z_top_bulge'], params_nose['delta_z_bottom_bulge'],
                params_nose['delta_y_bulge'],
                dir=params_nose['dir'],
                bulge_factor=params_nose['bulge_factor']
            )

        except Exception as e:
            print(f"Error instantiating geometry for sample {i}: {e}")
            continue

        # scale all parameters except angles and smoothenesses
        params_front['boundingbox_a'] *= scale_factors[i]
        params_front['boundingbox_b'] *= scale_factors[i]
        params_front['Z_roof'] *= scale_factors[i]
        params_front['Z_floor'] *= scale_factors[i]
        params_front['wingbase_y'] *= scale_factors[i]
        params_front['wingbase_z'] *= scale_factors[i]  
        
        params_rear['boundingbox_a'] *= scale_factors[i]
        params_rear['boundingbox_b'] *= scale_factors[i]
        params_rear['Z_roof'] *= scale_factors[i]
        params_rear['Z_floor'] *= scale_factors[i]
        params_rear['wingbase_x'] *= scale_factors[i]
        params_rear['wingbase_y'] *= scale_factors[i]
        params_rear['wingbase_z'] *= scale_factors[i]

        params_front['grad_multiplier'] *= scale_factors[i]
        params_rear['grad_multiplier'] *= scale_factors[i]

        params_nose['delta_x_tip'] *= scale_factors[i]
        params_nose['delta_z_tip'] *= scale_factors[i]
        params_nose['delta_z_top_bulge'] *= scale_factors[i]
        params_nose['delta_z_bottom_bulge'] *= scale_factors[i]
        params_nose['delta_y_bulge'] *= scale_factors[i]

        # Only save if both segments are convex and bridge doesn't overlap
        if convexity_ok_front and convexity_ok_rear:

            all_params = {f'{k}_front': v for k, v in params_front.items()}
            all_params.update({f'{k}_rear': v for k, v in params_rear.items()})
            all_params.update({f'{k}_bridge': v for k, v in params_bridge.items()})
            all_params.update({f'{k}_nose': v for k, v in params_nose.items()})

            new_row = pd.DataFrame(all_params, index=[0])

            df = pd.concat([df, new_row], ignore_index=True)
            n_valid += 1

        pbar.set_description(f"Valid: {n_valid}/{i+1} ({n_valid/(i+1)*100:.1f}%)")

    if not df.empty:
        df.to_excel(excel_path, index=False)
        print(f"\nGenerated {n_samples} samples. Saved {n_valid} valid designs to {excel_path}")
    else:
        print(f"\nGenerated {n_samples} samples. No valid designs found.")

def visual_data_overview():

    try:
        df = pd.read_excel(excel_path)
        if df.empty:
            print(f"No valid data found in {excel_path}. Cannot run visual overview.")
            return
    except FileNotFoundError:
        print(f"Error: Data file not found at {excel_path}")
        print("Please run create_data() first.")
        return

    # ranges from the aircraft.py sliders
    plot_lims = {
        # Front Segment
        'boundingbox_a_front': (0.1, 0.5),
        'boundingbox_b_front': (0.3, 3.0),
        'Z_roof_front': (-1.0, 1.5),
        'Z_floor_front': (-1.0, 1.4),
        'dihedral_angle_front': (0.0, 30.0),
        'wingbase_x_front': (-2.0, 2.0),  # fixed to 0 in data
        'wingbase_y_front': (0.0, 1.0),
        'wingbase_z_front': (-0.5, 0.5),  # fixed to 0 in data
        'grad_multiplier_front': (0.1, 1.0),

        # Rear Segment
        'boundingbox_a_rear': (0.05, 0.3),
        'boundingbox_b_rear': (0.2, 3.0),
        'Z_roof_rear': (-1.0, 1.0),
        'Z_floor_rear': (-1.0, 1.0),
        'dihedral_angle_rear': (-30.0, 60.0),
        'wingbase_x_rear': (-1.0, 1.0),  # slider range narrower than data gen
        'wingbase_y_rear': (0.0, 1.0),
        'wingbase_z_rear': (0.0, 1.0),
        'grad_multiplier_rear': (0.02, 1.0),

        # Bridge Segment
        'grad_multiplier_x1_bridge': (0.0, 1.0),
        'grad_multiplier_x2_bridge': (0.0, 1.0),

        # Nose Segment
        'grad_multiplier_x_1_nose': (0.0, 1.0),  # no slider, default range
        'delta_x_tip_nose': (0.0, 5.0),
        'delta_z_tip_nose': (-1.0, 1.0),
        'delta_z_top_bulge_nose': (-1.0, 2.0),
        'delta_z_bottom_bulge_nose': (-1.0, 2.0),
        'delta_y_bulge_nose': (-1.0, 2.0),
        'dir_nose': (-1, 1),  # fixed to 1 in data
        'bulge_factor_nose': (0.0, 1.0)
    }

    parameters = df.columns
    n_params = len(parameters)
    n_cols = 6
    n_rows = math.ceil(n_params / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 2.5))
    axes = axes.flatten()

    for i, param_name in enumerate(parameters):
        if i >= len(axes):
             print(f"Warning: Not enough subplots for parameter {param_name}")
             continue
        ax = axes[i]
        data = df[param_name]

        limits = plot_lims.get(param_name)
        title_suffix = ""

        if limits:
            if limits[0] == limits[1] and len(np.unique(data)) == 1:
                 ax.text(0.5, 0.5, f"Fixed: {limits[0]}", ha='center', va='center', transform=ax.transAxes, fontsize=9)
                 ax.set_xticks([])
                 ax.set_yticks([])
                 limits = None
            else:
                 pass
        else:
            data_min, data_max = data.min(), data.max()
            if data_min == data_max:
                ax.text(0.5, 0.5, f"Constant: {data_min}", ha='center', va='center', transform=ax.transAxes, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                limits = None
            else:
                limits = (data_min, data_max)
                title_suffix = "\n(Data Range)"


        if limits is not None:
            ax.hist(data, bins=30, range=limits, density=True, color='skyblue', edgecolor='black')
            ax.set_xlim(limits)
            ax.tick_params(axis='x', labelsize=8, rotation=30)
            ax.tick_params(axis='y', labelsize=8)
            if i % n_cols != 0:
                ax.set_yticklabels([])
        else:
             ax.spines['top'].set_visible(False)
             ax.spines['right'].set_visible(False)
             ax.spines['left'].set_visible(False)
             ax.spines['bottom'].set_visible(False)


        ax.set_title(f"{param_name}{title_suffix}", fontsize=9)

    for j in range(i + 1, len(axes)):
         fig.delaxes(axes[j])

    fig.suptitle('Distribution of Generated Fuselage Parameters (using Slider Ranges where applicable)', fontsize=16, y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(f'{excel_path}_overview.png', dpi=300)
    plt.close()

def visual_check():

    try:
        df = pd.read_excel(excel_path)
        if df.empty:
            print(f"No valid data found in {excel_path}. Cannot run visual check.")
            return
    except FileNotFoundError:
        print(f"Error: Data file not found at {excel_path}")
        print("Please run create_data() first.")
        return

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    button_ax_prev = plt.axes([0.7, 0.05, 0.1, 0.075])
    button_prev = Button(button_ax_prev, 'Previous')
    button_ax_next = plt.axes([0.81, 0.05, 0.1, 0.075])
    button_next = Button(button_ax_next, 'Next')

    info_text_obj = fig.text(0.02, 0.02, "", fontsize=9)

    current_index = -1

    def plot_geometry(index_to_plot):
        nonlocal current_index
        if not (0 <= index_to_plot < len(df)):
            print("Index out of bounds.")
            if index_to_plot >= len(df): index_to_plot = 0
            if index_to_plot < 0: index_to_plot = len(df) - 1

        current_index = index_to_plot
        random_row = df.iloc[index_to_plot]

        params_front = {key.replace('_front', ''): val for key, val in random_row.items() if key.endswith('_front')}
        params_rear = {key.replace('_rear', ''): val for key, val in random_row.items() if key.endswith('_rear')}
        params_bridge = {key.replace('_bridge', ''): val for key, val in random_row.items() if key.endswith('_bridge')}
        params_nose = {key.replace('_nose', ''): val for key, val in random_row.items() if key.endswith('_nose')}

        ax.clear()

        try:
            seg_front = PrimarySegment(
                boundingbox_dimensions=np.array([params_front['boundingbox_a'], params_front['boundingbox_b']]),
                Z_roof=params_front['Z_roof'], Z_floor=params_front['Z_floor'],
                dihedral_angle=params_front['dihedral_angle'],
                wingbase_xyz=np.array([params_front['wingbase_x'], params_front['wingbase_y'], params_front['wingbase_z']]),
                grad_multiplier=params_front['grad_multiplier']
            )
            seg_rear = PrimarySegment(
                boundingbox_dimensions=np.array([params_rear['boundingbox_a'], params_rear['boundingbox_b']]),
                Z_roof=params_rear['Z_roof'], Z_floor=params_rear['Z_floor'],
                dihedral_angle=params_rear['dihedral_angle'],
                wingbase_xyz=np.array([params_rear['wingbase_x'], params_rear['wingbase_y'], params_rear['wingbase_z']]),
                grad_multiplier=params_rear['grad_multiplier']
            )
            bridge = BridgeSegment(
                seg_front.upper_bezier_curve, seg_rear.upper_bezier_curve,
                seg_front.lower_bezier_curve, seg_rear.lower_bezier_curve,
                seg_front.boundingbox_curve, seg_rear.boundingbox_curve,
                seg_front.boundingbox_dimensions[1], seg_rear.boundingbox_dimensions[1],
                seg_front.wingbase_xyz[0], seg_rear.wingbase_xyz[0],
                params_bridge['grad_multiplier_x1'], params_bridge['grad_multiplier_x2']
            )
            nose = NoseTailSegment(
                seg_front.upper_bezier_curve, seg_front.lower_bezier_curve,
                seg_front.boundingbox_curve, seg_front.boundingbox_dimensions[1],
                seg_front.wingbase_xyz[0], params_nose['grad_multiplier_x_1'],
                params_nose['delta_x_tip'], params_nose['delta_z_tip'],
                params_nose['delta_z_top_bulge'], params_nose['delta_z_bottom_bulge'],
                params_nose['delta_y_bulge'], int(params_nose['dir']),
                params_nose['bulge_factor']
            )
        except Exception as e:
            print(f"Error instantiating geometry for index {index_to_plot}: {e}")
            ax.set_title(f"Error loading geometry {index_to_plot+1}/{len(df)}")
            fig.canvas.draw_idle()
            return

        # low res for speed
        res_plot = 8
        shade_plot = False
        line_plot = 0.05
        try:
            seg_front.getSegmentSurface(ax, 'L', res=res_plot, shade=shade_plot, linewidth=line_plot)
            seg_front.getSegmentSurface(ax, 'R', res=res_plot, shade=shade_plot, linewidth=line_plot)
            seg_rear.getSegmentSurface(ax, 'L', res=res_plot, shade=shade_plot, linewidth=line_plot)
            seg_rear.getSegmentSurface(ax, 'R', res=res_plot, shade=shade_plot, linewidth=line_plot)
            bridge.getSegmentSurface(ax, 'L', res=res_plot, shade=shade_plot, linewidth=line_plot)
            bridge.getSegmentSurface(ax, 'R', res=res_plot, shade=shade_plot, linewidth=line_plot)
            nose.getSegmentSurface(ax, 'L', res=res_plot)
            nose.getSegmentSurface(ax, 'R', res=res_plot)
        except Exception as e:
            print(f"Error plotting surfaces for index {index_to_plot}: {e}")
            ax.set_title(f"Error plotting geometry {index_to_plot+1}/{len(df)}")
            fig.canvas.draw_idle()
            return


        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        title = f'Fuselage Design {index_to_plot+1}/{len(df)}\n'
        title += f"Front (BB: [{params_front['boundingbox_a']:.2f},{params_front['boundingbox_b']:.2f}], Z: [{params_front['Z_floor']:.2f},{params_front['Z_roof']:.2f}], Dih: {params_front['dihedral_angle']:.1f}°)\n"
        title += f"Rear  (BB: [{params_rear['boundingbox_a']:.2f},{params_rear['boundingbox_b']:.2f}], Z: [{params_rear['Z_floor']:.2f},{params_rear['Z_roof']:.2f}], Dih: {params_rear['dihedral_angle']:.1f}°)\n"
        title += f"Nose (Dir: {int(params_nose['dir'])}, Δx: {params_nose['delta_x_tip']:.2f}, Factor: {params_nose['bulge_factor']:.2f})"

        ax.set_title(title, fontsize=10)

        ax.view_init(elev=20, azim=45)

        ax.set_xlim(-5 * scale_factors.max(), 5 * scale_factors.max())
        ax.set_ylim(-5 * scale_factors.max(), 5 * scale_factors.max())
        ax.set_zlim(-5 * scale_factors.max(), 5 * scale_factors.max())
        ax.set_box_aspect([1,1,1])

        info_text = f"Displaying Design {index_to_plot+1} of {len(df)}\n"
        info_text_obj.set_text(info_text)

        fig.canvas.draw_idle()

    def on_next_clicked(event):
        plot_geometry(current_index + 1)

    def on_prev_clicked(event):
        plot_geometry(current_index - 1)

    button_next.on_clicked(on_next_clicked)
    button_prev.on_clicked(on_prev_clicked)

    plot_geometry(0)

    plt.show()

if __name__ == "__main__":

    create_data()
    visual_data_overview()
    visual_check()
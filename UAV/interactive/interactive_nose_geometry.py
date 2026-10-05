import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Add parent directory to path for UAV imports
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)  # UAV directory
root_dir = os.path.dirname(parent_dir)  # repository root
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from UAV.geometry.nosetail import NoseTailSegment

# ------------------------------------------------------------
#                  Testing Nose Segment
# ------------------------------------------------------------

if __name__ == "__main__":

        if False:

            from .primarysegment import PrimarySegment

            a = 0.4         # m
            b = 0.2         # m
            Z_roof = 1      # m
            Z_floor = -0.2  # m
            dihedral_angle = 5  # deg
            wingbase_xyz = [0, 0.5, 0.5]  # m

            grad_multiplier = 1
            
            primary_segment = PrimarySegment(boundingbox_dimensions=[a, b],
                                Z_roof=Z_roof, Z_floor=Z_floor,
                                dihedral_angle=dihedral_angle, 
                                wingbase_xyz=wingbase_xyz, 
                                grad_multiplier=grad_multiplier)
            
            grad_multiplier_x1 = 0.3
            Δx_tip = 4
            Δz_tip = 0.0
            x_bulge = 3
            Δz_top_bulge = 1
            Δz_bottom_bulge = 0
            Δy_bulge = 0.6

            dir = 'pos' 

            nose = NoseTailSegment(primary_segment.upper_bezier_curve, primary_segment.lower_bezier_curve, primary_segment.boundingbox_curve, 
                                   b, wingbase_xyz[0], grad_multiplier_x1, 
                                   Δx_tip, Δz_tip, Δz_top_bulge, Δz_bottom_bulge, Δy_bulge, dir = 1, bulge_factor=0.7)
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            figure_width = fig.get_figwidth()
            linewidth = 0.015 * figure_width + 0.07 * np.sqrt(figure_width)

            surf_segment = primary_segment.getSegmentSurface(ax, 'R', res=10, linewidth=linewidth, alpha=0.3)
            surf_segment = primary_segment.getSegmentSurface(ax, 'L', res=10, linewidth=linewidth, alpha=0.3)

            surf_nose = nose.getSegmentSurface(ax, 'R', res=10, linewidth=linewidth, alpha=0.3)
            surf_nose = nose.getSegmentSurface(ax, 'L', res=10, linewidth=linewidth, alpha=0.3)

            point_cloud = nose.getControlPoints(ax)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')

            ax.view_init(elev=20, azim=45)

            # equal scaling for all axes
            xmin, xmax = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            zmin, zmax = ax.get_zlim()

            max_range = max(xmax-xmin, ymax-ymin, zmax-zmin) / 2
            mid_x = (xmax + xmin) / 2
            mid_y = (ymax + ymin) / 2
            mid_z = (zmax + zmin) / 2

            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
            ax.set_box_aspect([1, 1, 1])

            plt.show()



import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import sys
from matplotlib.widgets import Slider, Button, CheckButtons

from .primarysegment import PrimarySegment, BatchPrimarySegment
from .bridgesegment import BridgeSegment
from .nosetail import NoseTailSegment
from .fuselage import Fuselage, BatchFuselage
from .bezwing import BezWing, BatchBezWing
from .mission import Mission, BatchMission
from .box import Box, BatchBox
from .internals import Internals, BatchInternals
from ..utils.sdf_loss import sdf_loss_np, sdf_loss

# ------------------------------------------------------------
#     Aircraft Class - Single Aircraft (used for plotting)
# ------------------------------------------------------------

class Aircraft:
    def __init__(self, wing1, wing2, fuselage, internals,
                 dihedral_angle1, dihedral_angle2, wingbase_xyz1, wingbase_xyz2, 
                 internalsbase_xyz, mission=None):

        self.wing1 = wing1
        self.wing2 = wing2
        self.fuselage = fuselage
        self.internals = internals
        self.mission = mission

        # Interface Parameters 
        self.dihedral_angle1 = dihedral_angle1
        self.dihedral_angle2 = dihedral_angle2
        self.wingbase_xyz1 = np.array(wingbase_xyz1)
        self.wingbase_xyz2 = np.array(wingbase_xyz2)
        self.internalsbase_xyz = np.array(internalsbase_xyz)  # Single [x,y,z] array to shift all boxes together

    def checkBoundingBoxSizeAgreement(self):
        a_w1, b_w1 = self.wing1.getMinimalBoundingBoxDimensions()
        a_w2, b_w2 = self.wing2.getMinimalBoundingBoxDimensions()

        [a_f1, b_f1], [a_f2, b_f2] = self.fuselage.getBoundingBoxDimensions()

        c_BB1 = (np.array([a_f1, b_f1]) - np.array([a_w1, b_w1])) / np.array([a_w1, b_w1])
        c_BB2 = (np.array([a_f2, b_f2]) - np.array([a_w2, b_w2])) / np.array([a_w2, b_w2])

        # Sum all negative components of c_BB and return as scalar
        # --> positive numbers returned if constraint is violated, else 0

        return -np.sum(np.minimum(c_BB1, 0)) + -np.sum(np.minimum(c_BB2, 0))
    
    def checkWingPlacementAgreement(self): 

        # Check difference in position + angle
        diff_wingbase_xyz1 = self.wingbase_xyz1 - self.fuselage.primary_segment1.wingbase_xyz
        diff_wingbase_xyz2 = self.wingbase_xyz2 - self.fuselage.primary_segment2.wingbase_xyz
        diff_dihedral_angle1 = self.dihedral_angle1 - self.fuselage.primary_segment1.dihedral_angle
        diff_dihedral_angle2 = self.dihedral_angle2 - self.fuselage.primary_segment2.dihedral_angle
  
        # Return L2 norm --> Constraint only fulfilled if 0 deviation!
        return np.linalg.norm(diff_wingbase_xyz1) + np.linalg.norm(diff_wingbase_xyz2) + (diff_dihedral_angle1)**2 + (diff_dihedral_angle2)**2
    
    def checkIfPointInsideSurface(self, point, n_eval_points=10):
        return self.fuselage.checkIfInsideSurface(point, n_eval_points=n_eval_points)     # check if a given point is inside the fuselage
    
    def checkIfInternalsInsideSurface(self, res=10):

        internals_corner_points = self.internals.getAllShiftedCornerPoints(self.internalsbase_xyz)             # returns a 4x3 array of box corner points based on location of box (boxbase xyz)

        sd_raw = []

        for point in internals_corner_points:
            sd_raw.append(self.checkIfPointInsideSurface(point, n_eval_points=res))

        sd_raw = np.array(sd_raw)
        sd_loss = sdf_loss_np(sd_raw)

        return sd_loss

    def plot(self, figure_width, res=10, ax=None, fig=None):
        res = int(round(res))

        if ax is None:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

        # --- Get Wing Surfaces from Wing Classes ---
        surf_wing1_L, _ = self.wing1.getWingSurfaces(self.wingbase_xyz1, self.dihedral_angle1, ax, figure_width, 'L', res)
        surf_wing1_R, _ = self.wing1.getWingSurfaces(self.wingbase_xyz1, self.dihedral_angle1, ax, figure_width, 'R', res)
        
        surf_wing2_L, _ = self.wing2.getWingSurfaces(self.wingbase_xyz2, self.dihedral_angle2, ax, figure_width, 'L', res)
        surf_wing2_R, _ = self.wing2.getWingSurfaces(self.wingbase_xyz2, self.dihedral_angle2, ax, figure_width, 'R', res)

        # --- Get Fuselage Surfaces from Fuselage Class ---
        surf_fuselage = self.fuselage.getFuselageSurface(ax, res, figure_width)

        # --- Get Box Surfaces from Internals Class ---
        box_surfaces = self.internals.getBoxSurfaces(ax, self.internalsbase_xyz, figure_width)

        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')

        ax.xaxis.pane.set_facecolor('white')
        ax.yaxis.pane.set_facecolor('white')
        ax.zaxis.pane.set_facecolor('white')
        ax.xaxis.pane.set_edgecolor('white')
        ax.yaxis.pane.set_edgecolor('white')
        ax.zaxis.pane.set_edgecolor('white')

        ax.grid(False)

        ax.view_init(elev=15, azim=60)

        # ---- Ensure equal scaling for all axes ----
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        zmin, zmax = ax.get_zlim()
        
        max_range = max(xmax-xmin, ymax-ymin, zmax-zmin) / 4
        mid_x = (xmax + xmin) / 2
        mid_y = (ymax + ymin) / 2
        mid_z = (zmax + zmin) / 2
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        ax.set_box_aspect([1, 1, 1])

        return fig, ax
    
    def getLiftSupplied(self, V, rho):

        l_n_1 = np.cos(self.dihedral_angle1/180*np.pi) * self.wing1.getNormalizedLift()
        l_n_2 = np.cos(self.dihedral_angle2/180*np.pi) * self.wing2.getNormalizedLift()

        l_1 = rho * V**2 / 2 * l_n_1
        l_2 = rho * V**2 / 2 * l_n_2
        l_total = l_1 + l_2

        return l_total, l_1, l_2, l_n_1, l_n_2
    


# ------------------------------------------------------------
#                   Aircraft Batch Class
# ------------------------------------------------------------


class AircraftBatch:

    def __init__(self, wing1, wing2, fuselage, internals,
                 dihedral_angle1, dihedral_angle2, wingbase_xyz1, wingbase_xyz2, 
                 internalsbase_xyz, mission=None):

        assert wing1 is None or isinstance(wing1, BatchBezWing), "The wing1 must be an instance of BatchBezWing class or None but is of type: " + str(type(wing1))
        assert wing2 is None or isinstance(wing2, BatchBezWing), "The wing2 must be an instance of BatchBezWing class or None but is of type: " + str(type(wing2))
        assert isinstance(fuselage, BatchFuselage), "The fuselage must be an instance of BatchFuselage class but is of type: " + str(type(fuselage))
        assert mission is None or isinstance(mission, BatchMission), "The mission must be an instance of BatchMission class or None but is of type: " + str(type(mission))
        assert internals is None or isinstance(internals, BatchInternals), "The internals must be an instance of BatchInternals class or None but is of type: " + str(type(internals))

        self.batch_size = fuselage.batch_size

        self.wing1 = wing1
        self.wing2 = wing2
        self.fuselage = fuselage
        self.mission = mission
        self.internals = internals

        # Interface Parameters 
        self.dihedral_angle1 = dihedral_angle1           # [deg]
        self.dihedral_angle2 = dihedral_angle2           # [deg]
        self.wingbase_xyz1 = wingbase_xyz1               # [m]
        self.wingbase_xyz2 = wingbase_xyz2               # [m]
        self.internalsbase_xyz = internalsbase_xyz       # [m]

    def checkBoundingBoxSizeAgreement(self):

        a_w1, b_w1 = self.wing1.getMinimalBoundingBoxDimensions()
        a_w2, b_w2 = self.wing2.getMinimalBoundingBoxDimensions() 
        wing_req1 = torch.stack([a_w1, b_w1], dim=0)
        wing_req2 = torch.stack([a_w2, b_w2], dim=0)

        wing_req1_detach = wing_req1.detach()     # avoid gradient flow for normalization scale --> otherwise there is an incentive to increase wing_req1 and wing_req2 to reduce the constraint
        wing_req2_detach = wing_req2.detach()     # avoid gradient flow for normalization scale --> otherwise there is an incentive to increase wing_req1 and wing_req2 to reduce the constraint
      
        bb_dimensions1 = self.fuselage.primary_segment1.boundingbox_dimensions
        bb_dimensions2 = self.fuselage.primary_segment2.boundingbox_dimensions

        return (wing_req1 - bb_dimensions1) / wing_req1_detach, (wing_req2 - bb_dimensions2) / wing_req2_detach         # [2, batch_size]   //  positive if violated, negative if wing fits within bb  // not identical to non-batched version!
    
    def checkWingPlacementAgreement(self):

        diff_wingbase_xyz1 = self.wingbase_xyz1 - self.fuselage.primary_segment1.wingbase_xyz
        diff_wingbase_xyz2 = self.wingbase_xyz2 - self.fuselage.primary_segment2.wingbase_xyz

        diff_dihedral_angle1 = self.dihedral_angle1 - self.fuselage.primary_segment1.dihedral_angle
        diff_dihedral_angle2 = self.dihedral_angle2 - self.fuselage.primary_segment2.dihedral_angle

        return diff_wingbase_xyz1, diff_wingbase_xyz2, diff_dihedral_angle1, diff_dihedral_angle2
    
    def checkIfPointsInsideSurface(self, points, n_eval_points=10):
        
        return self.fuselage.checkIfInsideSurface(points, n_eval_points=n_eval_points)
    
    def checkIfInternalsInsideSurface(self, inside_margin, mode='positive', res=10):    

        assert mode in ['positive', 'full'], "Invalid mode. Must be 'positive' or 'full'"

        internals_shifted_corner_points = self.internals.getAllShiftedCornerPoints(self.internalsbase_xyz, mode=mode)                 # [batch_size, 4*n_box, 3] or [batchsize, 8*n_box, 3]
        sd_raw = self.checkIfPointsInsideSurface(internals_shifted_corner_points, n_eval_points=res)          # [batch_size, 4*n_box]
        
        sd_loss_per_batch = sdf_loss(sd_raw, inside_margin=inside_margin)     # [batch_size]

        return sd_loss_per_batch

    def getLiftSupplied(self, V, rho):

        l_n_1 = torch.cos(self.dihedral_angle1/180*np.pi) * self.wing1.getNormalizedLift()
        l_n_2 = torch.cos(self.dihedral_angle2/180*np.pi) * self.wing2.getNormalizedLift()

        l_1 = rho * V**2 / 2 * l_n_1
        l_2 = rho * V**2 / 2 * l_n_2
        l_total = l_1 + l_2

        return l_total, l_1, l_2, l_n_1, l_n_2
    
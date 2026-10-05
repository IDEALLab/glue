import numpy as np
import matplotlib.pyplot as plt
from .bezier import BezierCurve, BezierSurface, BatchBezierCurve, BatchBezierSurface
import torch

class NoseTailSegment:
    def __init__(self, upper_bezier_curve1,                
                lower_bezier_curve1,                      
                boundingbox_bezier_curve1,          
                b1, x1, grad_multiplier_x_1, 
                Δx_tip, Δz_tip, Δz_top_bulge, Δz_bottom_bulge, Δy_bulge,
                dir = 1, bulge_factor = 0.7):

        assert dir in [-1, 1], "dir must be either -1 or 1"        # information on if tip is in positive or negative x direction

        self.b1 = b1
        self.x1 = x1
        self.grad_multiplier_x_1 = grad_multiplier_x_1
        self.dir = dir

        # set z of tip based on middle of boundingbox curve and Δz_tip
        z_avg = (boundingbox_bezier_curve1.P0[2] + boundingbox_bezier_curve1.P1[2]) / 2
        self.z_tip = z_avg + Δz_tip

        # correction to avoid edge mismatch between upper and lower surface 
        self.y_avg_edge = boundingbox_bezier_curve1.P0[1] / 2 + boundingbox_bezier_curve1.P1[1] / 2
 
        
        if dir == 1:
            self.x_tip = x1 + b1/2 + Δx_tip
            self.x_bulge = x1 + b1/2 + bulge_factor * Δx_tip
        elif dir == -1:
            self.x_tip = x1 - b1/2 - Δx_tip
            self.x_bulge = x1 - b1/2 - bulge_factor * Δx_tip
        
        self.Δz_top_bulge = Δz_top_bulge                 # > 0 means bulged nose               
        self.Δz_bottom_bulge = Δz_bottom_bulge           # > 0 means bulged nose
        self.Δy_bulge = Δy_bulge                         # > 0 means bulged nose

        # make sure grad multipliers are in 0, 1
        assert grad_multiplier_x_1 >= 0 and grad_multiplier_x_1 <= 1, "grad_multiplier_x_1 is not in 0, 1"

        # compute bezier control points for bridging surface
        upper_bicubic_points = self.initializeBicubicPoints(upper_bezier_curve1, 'top')
        lower_bicubic_points = self.initializeBicubicPoints(lower_bezier_curve1, 'bottom')
        boundingbox_bicubic_points = self.initializeBicubicPoints(boundingbox_bezier_curve1, 'bb')

        # Used to show control points in scatter plot using getControlPoints()
        self.upper_bicubic_points = upper_bicubic_points
        self.lower_bicubic_points = lower_bicubic_points
        self.boundingbox_bicubic_points = boundingbox_bicubic_points
        
        # Create upper and lower surfaces --> initialize bezier surface classes
        self.upper_bicubic_bezier = BezierSurface('bicubic', upper_bicubic_points)
        self.lower_bicubic_bezier = BezierSurface('bicubic', lower_bicubic_points)
        self.boundingbox_bicubic_bezier = BezierSurface('bicubic', boundingbox_bicubic_points)

    def getListOfPoints(self, beziercurve):
        if beziercurve.type == 'cubic':
            return [beziercurve.P0, beziercurve.P1, beziercurve.P2, beziercurve.P3]

        # if linear, use linear interpolation to get 4 points
        elif beziercurve.type == 'linear':
            return [beziercurve.P0, 2/3 * beziercurve.P0 + 1/3 * beziercurve.P1, 1/3 * beziercurve.P0 + 2/3 * beziercurve.P1, beziercurve.P1]

    def initializeBicubicPoints(self, beziercurve1, type):
        
        # make a 4x4x3 array of points
        bicubic_points = np.zeros((4, 4, 3))
        
        # get list form bezier points
        beziercurve1_P_list = self.getListOfPoints(beziercurve1)
        
        # 1) initialize ALL points to match extruded edge of primary segment the nose attaches to
        for i in range(4):
            bicubic_points[:, i] = beziercurve1_P_list

        # 2) first control curve x must match the point of the primary segment, and last control curve x must be x_point (pointy end of nose)
        if self.x1 < self.x_tip:
            bicubic_points[:, 0, 0] = self.x1 + self.b1/2
            bicubic_points[:, 3, 0] = self.x_tip
        elif self.x1 > self.x_tip:
            bicubic_points[:, 0, 0] = self.x1 - self.b1/2
            bicubic_points[:, 3, 0] = self.x_tip

        # 3) scale x coordinates for second control curve in x direction, such that the gradient in x is fulfilled (smoothness to primary segment)
        x1s = self.getShift()
        bicubic_points[:, 1, 0] = x1s

        # 4) scale x coordinates for third control curve in x direction
        bicubic_points[:, 2, 0] = self.x_bulge

        # 5) apply bulging 
        if type == 'top':
            bicubic_points[:2, 2, 2] += self.Δz_top_bulge
            bicubic_points[3, 2, 1] = self.y_avg_edge + self.Δy_bulge
            bicubic_points[3, 1, 1] = self.y_avg_edge


        elif type == 'bottom':
            bicubic_points[0, 2, 1] = self.y_avg_edge + self.Δy_bulge
            bicubic_points[0, 1, 1] = self.y_avg_edge
            bicubic_points[2:, 2, 2] -= self.Δz_bottom_bulge

        elif type == 'bb':
            # collapse bb surface control points into one width in y
            bicubic_points_bb_avg_1 = self.y_avg_edge
            bicubic_points[:, 1, 1] = bicubic_points_bb_avg_1
            bicubic_points_bb_avg_2 = self.y_avg_edge + self.Δy_bulge
            bicubic_points[:, 2, 1] = bicubic_points_bb_avg_2

        # 6) reduce y coordinates of third control curve to 0, and z control points to z-level of point at bounding box --> pointy nose

        bicubic_points[:, 3, 1] = 0
        bicubic_points[:, 3, 2] = self.z_tip

        # 7) ensure flat bb surface disappears (sharp/round egde instead of flat surface)

        if type == 'bb':
            bicubic_points[:, 1:, 2] = self.z_tip     # collapse bb surface into z-level of tip
        elif type == 'top':
            bicubic_points[3, 1:, 2] = self.z_tip     # ensure top surface lower edge matches collapsed bb surface
        elif type == 'bottom':
            bicubic_points[0, 1:, 2] = self.z_tip     # ensure bottom surface upper edge matches collapsed bb surface

        return bicubic_points
    

    # Returns scatter of control points for the nose surfaces
    def getControlPoints(self, ax):
        point_cloud = []
        
        # Reshape and extract coordinates for upper points
        upper_points = self.upper_bicubic_points.reshape(-1, 3)
        point_cloud.append(ax.scatter(upper_points[:, 0], upper_points[:, 1], upper_points[:, 2]))
        
        # Reshape and extract coordinates for lower points
        lower_points = self.lower_bicubic_points.reshape(-1, 3)
        point_cloud.append(ax.scatter(lower_points[:, 0], lower_points[:, 1], lower_points[:, 2]))
        
        # Reshape and extract coordinates for bounding box points
        bb_points = self.boundingbox_bicubic_points.reshape(-1, 3)
        point_cloud.append(ax.scatter(bb_points[:, 0], bb_points[:, 1], bb_points[:, 2]))

        return point_cloud


    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):

        surface_area = 0
        volume = 0

        for patch in [self.upper_bicubic_bezier, self.lower_bicubic_bezier, self.boundingbox_bicubic_bezier]:
            patch_surface_area, patch_volume = patch.getSurfaceAreaAndVolumeTesselation(n_eval_points)
            surface_area += patch_surface_area
            volume += patch_volume

        return surface_area, volume     # area of one half (L/R)


    def getSegmentSurface(self, ax, side, res, linewidth, alpha):
        
        # Ensure defaults are passed from Fuselage class
        # Ensure side is either 'L' or 'R'
        if side not in ['L', 'R']:
            raise ValueError("Side must be either 'L' or 'R'")

        # Create mesh grid for u, v parameters
        u_values = np.linspace(0, 1, res)
        v_values = np.linspace(0, 1, res)

        # BB surface with lower resolution in u direction
        res_bb = max(2, int(round(res/6)))                 # minimum 2 points in u-direction to get a surface
        u_values_bb = np.linspace(0, 1, res_bb)

        # Create arrays to hold surface points
        upper_points = np.zeros((len(u_values), len(v_values), 3))
        lower_points = np.zeros((len(u_values), len(v_values), 3))
        boundingbox_points = np.zeros((len(u_values_bb), len(v_values), 3))

        # Compute surface points
        for j, v in enumerate(v_values):
            for i, u in enumerate(u_values):
                upper_points[i, j, :] = self.upper_bicubic_bezier.compute(u, v)
                lower_points[i, j, :] = self.lower_bicubic_bezier.compute(u, v)
            for i, u in enumerate(u_values_bb):
                boundingbox_points[i, j, :] = self.boundingbox_bicubic_bezier.compute(u, v)

        if side == 'L':
            # For left side: mirror points over XZ plane (y = -y)
            upper_points[:, :, 1] = -upper_points[:, :, 1]
            lower_points[:, :, 1] = -lower_points[:, :, 1]
            boundingbox_points[:, :, 1] = -boundingbox_points[:, :, 1]

        # Plot the surface meshes
        X, Y, Z = upper_points[:, :, 0], upper_points[:, :, 1], upper_points[:, :, 2]
        upper_surface = ax.plot_surface(X, Y, Z, color='#D3D3D3', edgecolor='none', alpha=alpha, linewidth=0, shade=False, antialiased=True)
        upper_surface.set_clip_on(False)
        lines = []
        lines.extend(ax.plot(X[0, :], Y[0, :], Z[0, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[-1, :], Y[-1, :], Z[-1, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, 0], Y[:, 0], Z[:, 0], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, -1], Y[:, -1], Z[:, -1], color='black', linewidth=linewidth, alpha=1))
        for line in lines: line.set_clip_on(False)
        
        X, Y, Z = lower_points[:, :, 0], lower_points[:, :, 1], lower_points[:, :, 2]
        lower_surface = ax.plot_surface(X, Y, Z, color='#D3D3D3', edgecolor='none', alpha=alpha, linewidth=0, shade=False, antialiased=True)
        lower_surface.set_clip_on(False)
        lines = []
        lines.extend(ax.plot(X[0, :], Y[0, :], Z[0, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[-1, :], Y[-1, :], Z[-1, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, 0], Y[:, 0], Z[:, 0], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, -1], Y[:, -1], Z[:, -1], color='black', linewidth=linewidth, alpha=1))
        for line in lines: line.set_clip_on(False)

        X, Y, Z = boundingbox_points[:, :, 0], boundingbox_points[:, :, 1], boundingbox_points[:, :, 2]
        boundingbox_surface = ax.plot_surface(X, Y, Z, color='#D3D3D3', edgecolor='none', alpha=alpha, linewidth=0, shade=False, antialiased=True)
        boundingbox_surface.set_clip_on(False)
        lines = []
        lines.extend(ax.plot(X[0, :], Y[0, :], Z[0, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[-1, :], Y[-1, :], Z[-1, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, 0], Y[:, 0], Z[:, 0], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, -1], Y[:, -1], Z[:, -1], color='black', linewidth=linewidth, alpha=1))
        for line in lines: line.set_clip_on(False)
        
        # Combine surfaces into a single object for return
        segment_surface = []
        segment_surface.append(upper_surface)
        segment_surface.append(lower_surface)
        segment_surface.append(boundingbox_surface)
        return segment_surface


    def getShift(self):

        # compute the two positions of the "guiding" bezier curves between the edges given by the primary segments
        # these locations depend on where the edges are, and the "smootheness" given by grad multipliers in x direction

        g1 = self.dir * self.grad_multiplier_x_1

        if self.dir == 1:
            x1s = self.x1 + self.b1/2 + g1
        elif self.dir == -1:
            x1s = self.x1 - self.b1/2 + g1

        # shifted position
        return x1s
    
    
    def getCertainInsidePoint(self, x):
        # given any position x, return a z coordinate that is inside the bridge segment with certainty
        # --> take avg z location of bounding box surface at any given location
        
        bb_top_x = self.boundingbox_bicubic_bezier.control_points[0, [0,3], 0]               # x-coordinates of top edge of bounding box. bottom not needed (aligns with top by design)
        bb_top_z =  self.boundingbox_bicubic_bezier.control_points[0, [0,3], 2]     
        bb_bottom_z =  self.boundingbox_bicubic_bezier.control_points[3, [0,3], 2] 

        z_top = bb_top_z[0] + (bb_top_z[1] - bb_top_z[0]) * (x - bb_top_x[0]) / (bb_top_x[1] - bb_top_x[0])
        z_bottom = bb_bottom_z[0] + (bb_bottom_z[1] - bb_bottom_z[0]) * (x - bb_top_x[0]) / (bb_top_x[1] - bb_top_x[0])

        return (z_bottom + z_top) / 2


    def checkIfInsideSurface(self, point, n_eval_points=10):

        origin = np.array([point[0], 0, self.getCertainInsidePoint(point[0])])                         # make sure x is matched with point --> only look at inside/outside in yz plane. z is guaranteed to be inside fuselage   

        relevancy_top, top_val, u, v, k = self.upper_bicubic_bezier.checkIfInsideSurface(origin, point, n_eval_points)
        relevancy_bottom, bottom_val, u, v, k = self.lower_bicubic_bezier.checkIfInsideSurface(origin, point, n_eval_points)      
        relevancy_boundingbox, boundingbox_val, u, v, k = self.boundingbox_bicubic_bezier.checkIfInsideSurface(origin, point, n_eval_points)
                
        violation = 0

        for rel, val in [(relevancy_top, top_val), (relevancy_bottom, bottom_val), (relevancy_boundingbox, boundingbox_val)]:
            if rel == True:
                violation += val
            elif rel == False:
                pass

        return violation




# ------------------------------------------------------------
#                   Nose Tail Segment Batch Class
# ------------------------------------------------------------


class BatchNoseTailSegment:
    def __init__(self, upper_bezier_curve1,                
                lower_bezier_curve1,                      
                boundingbox_bezier_curve1,          
                b1, x1, grad_multiplier_x_1, 
                Δx_tip, Δz_tip, Δz_top_bulge, Δz_bottom_bulge, Δy_bulge,
                dir = 1, bulge_factor = 0.7, 
                initialize=False):
        
        assert x1.dtype == Δx_tip.dtype == Δz_tip.dtype == Δz_top_bulge.dtype == Δz_bottom_bulge.dtype == Δy_bulge.dtype == grad_multiplier_x_1.dtype == torch.float32, "x1, Δx_tip, Δz_tip, Δz_top_bulge, Δz_bottom_bulge, Δy_bulge, and grad_multiplier_x_1 must have the same dtype: torch.float32"

        
        self.batch_size = len(x1)

        self.b1 = b1
        self.x1 = x1
        self.grad_multipliers_x_1 = grad_multiplier_x_1
        self.dir = dir

        # set z of tip based on middle of boundingbox curve and Δz_tip
        z_avg = (boundingbox_bezier_curve1.P0[:,2] + boundingbox_bezier_curve1.P1[:,2]) / 2
        self.z_tip = z_avg + Δz_tip

        # correction to avoid edge mismatch between upper and lower surface 
        self.y_avg_edge = boundingbox_bezier_curve1.P0[:,1] / 2 + boundingbox_bezier_curve1.P1[:,1] / 2
 
        # Location of nose tip and bulge control points
        self.x_tip = torch.zeros_like(x1)
        self.x_bulge = torch.zeros_like(x1)

        self.pos_dir_mask = (dir == 1)
        self.neg_dir_mask = (dir == -1)
        
        if self.pos_dir_mask.any() != False:
            self.x_tip[self.pos_dir_mask] = x1[self.pos_dir_mask] + b1[self.pos_dir_mask]/2 + Δx_tip[self.pos_dir_mask]
            self.x_bulge[self.pos_dir_mask] = x1[self.pos_dir_mask] + b1[self.pos_dir_mask]/2 + bulge_factor[self.pos_dir_mask] * Δx_tip[self.pos_dir_mask]
        
        if self.neg_dir_mask.any() != False:
            self.x_tip[self.neg_dir_mask] = x1[self.neg_dir_mask] - b1[self.neg_dir_mask]/2 - Δx_tip[self.neg_dir_mask]
            self.x_bulge[self.neg_dir_mask] = x1[self.neg_dir_mask] - b1[self.neg_dir_mask]/2 - bulge_factor[self.neg_dir_mask] * Δx_tip[self.neg_dir_mask]

        self.Δz_top_bulge = Δz_top_bulge                 # > 0 means bulged nose          
        self.Δz_bottom_bulge = Δz_bottom_bulge           # > 0 means bulged nose
        self.Δy_bulge = Δy_bulge 

        # ensure every element of self.grad_multipliers_x_1  is in 0,1 
        assert (self.grad_multipliers_x_1 >= 0).all() and (self.grad_multipliers_x_1 <= 1).all(), "at least one element of grad_multipliers_x_1 is not in 0,1"

        # compute bezier control points for nose surface
        upper_bicubic_points = self.initializeBicubicPoints(upper_bezier_curve1, 'top')
        lower_bicubic_points = self.initializeBicubicPoints(lower_bezier_curve1, 'bottom')
        boundingbox_bicubic_points = self.initializeBicubicPoints(boundingbox_bezier_curve1, 'bb')
        
        # Create upper and lower surfaces --> initialize bezier surface classes
        self.upper_bicubic_bezier = BatchBezierSurface('bicubic', upper_bicubic_points)
        self.lower_bicubic_bezier = BatchBezierSurface('bicubic', lower_bicubic_points)
        self.boundingbox_bicubic_bezier = BatchBezierSurface('bicubic', boundingbox_bicubic_points)


    def getStackedPoints(self, beziercurve):
        if beziercurve.type == 'cubic':
            return torch.stack([beziercurve.P0, beziercurve.P1, beziercurve.P2, beziercurve.P3], dim=1)

        # if linear, use linear interpolation to get 4 points
        elif beziercurve.type == 'linear':
            p0 = beziercurve.P0
            p1 = beziercurve.P1
            pt1 = (2/3) * p0 + (1/3) * p1
            pt2 = (1/3) * p0 + (2/3) * p1
            return torch.stack([p0, pt1, pt2, p1], dim=1)  # shape (batch_size, 4, 3)
    
    def getShift(self):

        # compute the two positions of the guiding bezier curves between the edges given by the primary segments and nose tip
        # these locations depend on where the edges are, and the "smootheness" given by grad multipliers in x direction

        g1 = self.dir * self.grad_multipliers_x_1
        x1s = torch.zeros_like(self.x1)

        if self.pos_dir_mask.any() != False:
            x1s[self.pos_dir_mask] = self.x1[self.pos_dir_mask] + self.b1[self.pos_dir_mask]/2 + g1[self.pos_dir_mask]
        elif self.neg_dir_mask.any() != False:
            x1s[self.neg_dir_mask] = self.x1[self.neg_dir_mask] - self.b1[self.neg_dir_mask]/2 + g1[self.neg_dir_mask]

        # shifted positions
        return x1s

    def initializeBicubicPoints(self, beziercurve1, type):

        bicubic_points = torch.zeros((self.batch_size, 4, 4, 3), device=self.x1.device)
        
        # get list form bezier points
        beziercurves1_points = self.getStackedPoints(beziercurve1)
        
        # 1) initialize ALL points to match extruded edge of primary segment the nose attaches to
                
        bicubic_points = beziercurves1_points.unsqueeze(2).repeat(1, 1, 4, 1)

        # 2) first control curve x must match the point of the primary segment, and last control curve x must be x_point (pointy end of nose)
        
        if self.pos_dir_mask.any() != False:       # for all positive nose directions
            bicubic_points[self.pos_dir_mask, :, 0, 0] = (self.x1[self.pos_dir_mask] + self.b1[self.pos_dir_mask]/2).unsqueeze(1).expand(-1, 4)
            bicubic_points[self.pos_dir_mask, :, 3, 0] = self.x_tip[self.pos_dir_mask].unsqueeze(1).expand(-1, 4)

        if self.neg_dir_mask.any() != False:       # for all negative nose directions
            bicubic_points[self.neg_dir_mask, :, 0, 0] = (self.x1[self.neg_dir_mask] - self.b1[self.neg_dir_mask]/2).unsqueeze(1).expand(-1, 4)
            bicubic_points[self.neg_dir_mask, :, 3, 0] = self.x_tip[self.neg_dir_mask].unsqueeze(1).expand(-1, 4)
        
        # 3) scale x coordinates for second control curve in x direction, such that the gradient in x is fulfilled (smoothness to primary segment)
        x1s = self.getShift()
        bicubic_points[:, :, 1, 0] = x1s.unsqueeze(1).expand(-1, 4)

        # 4) scale x coordinates for third control curve in x direction
        bicubic_points[:, :, 2, 0] = self.x_bulge.unsqueeze(1).expand(-1, 4)

        # 5) apply bulging 
        if type == 'top':
            bicubic_points[:, :2, 2, 2] += self.Δz_top_bulge.unsqueeze(1)
            bicubic_points[:, 3, 2, 1] = self.y_avg_edge + self.Δy_bulge
            bicubic_points[:, 3, 1, 1] = self.y_avg_edge

        elif type == 'bottom':
            bicubic_points[:, 0, 2, 1] = self.y_avg_edge + self.Δy_bulge
            bicubic_points[:, 0, 1, 1] = self.y_avg_edge
            bicubic_points[:, 2:, 2, 2] -= self.Δz_bottom_bulge.unsqueeze(1)

        elif type == 'bb':
            # Collapse bb surface control points into one width in y
            bicubic_points[:, :, 1, 1] = self.y_avg_edge.unsqueeze(1).expand(-1, 4)
            bicubic_points[:, :, 2, 1] = (self.y_avg_edge + self.Δy_bulge).unsqueeze(1).expand(-1, 4)

        # 6) reduce y coordinates of third control curve to 0, and z control points to z-level of point at bounding box --> pointy nose

        bicubic_points[:, :, 3, 1] = torch.zeros_like(bicubic_points[:, :, 3, 1])
        bicubic_points[:, :, 3, 2] = self.z_tip.unsqueeze(1).expand(-1, 4)

        # 7) ensure flat bb surface disappears (sharp/round egde instead of flat surface)

        if type == 'bb':
            # Collapse bb surface into z-level of tip
            bicubic_points[:, :, 1:, 2] = self.z_tip.unsqueeze(1).unsqueeze(2).expand(-1, 4, 3)
        elif type == 'top':
            # Ensure top surface lower edge matches collapsed bb surface
            bicubic_points[:, 3, 1:, 2] = self.z_tip.unsqueeze(1).expand(-1, 3)
        elif type == 'bottom':
            # Ensure bottom surface upper edge matches collapsed bb surface
            bicubic_points[:, 0, 1:, 2] = self.z_tip.unsqueeze(1).expand(-1, 3)

        return bicubic_points
    
    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):

        surface_area = torch.zeros(self.batch_size, device=self.x1.device)
        volume = torch.zeros(self.batch_size, device=self.x1.device)

        for patch in [self.upper_bicubic_bezier, self.lower_bicubic_bezier, self.boundingbox_bicubic_bezier]:
            patch_surface_area, patch_volume = patch.getSurfaceAreaAndVolumeTesselation(n_eval_points)
            surface_area += patch_surface_area
            volume += patch_volume

        return surface_area, volume     # area of one half (L/R)


    def getCertainInsidePoints(self, x, n_points):
        
        # given any position x, return a z coordinate that is inside the bridge segment with certainty
        # --> take avg z location of bounding box at given x
        
        bb = self.boundingbox_bicubic_bezier.control_points  # [batch_size,4,4,3]

        # 1) full x/z along top & bottom edges
        x_bb = bb[:, 0, [0,3], 0]   # [batch_size, 2]
        ztop_bb = bb[:, 0, [0,3], 2]   # [batch_size, 2]
        zbot_bb = bb[:, 3, [0,3], 2]   # [batch_size, 2]

        # Reshape x for broadcasting: [batch_size, n_points]
        x = x.view(self.batch_size, n_points)
        
        # Reshape x_bb for broadcasting: [batch_size, 1, 2]
        x_bb = x_bb.unsqueeze(1)
        ztop_bb = ztop_bb.unsqueeze(1)
        zbot_bb = zbot_bb.unsqueeze(1)

        if torch.any(x_bb[:, :, 1] - x_bb[:, :, 0] == 0): print("Warning: x_bb[:, :, 1] - x_bb[:, :, 0] is 0: division by 0 + eps")
        
        # Compute z coordinates with proper broadcasting
        z_top = ztop_bb[:, :, 0] + (ztop_bb[:, :, 1] - ztop_bb[:, :, 0]) * (x - x_bb[:, :, 0]) / (x_bb[:, :, 1] - x_bb[:, :, 0] + 1e-8)
        z_bottom = zbot_bb[:, :, 0] + (zbot_bb[:, :, 1] - zbot_bb[:, :, 0]) * (x - x_bb[:, :, 0]) / (x_bb[:, :, 1] - x_bb[:, :, 0] + 1e-8)
        
        # Average top & bottom
        return 0.5 * (z_top + z_bottom)  # [batch_size, n_points]



    def checkIfInsideSurface(self, points, n_eval_points=10):
        
        n_points = points.shape[1]

        assert points.ndim == 3 and points.shape[2] == 3, f"Points must be a torch tensor with shape batch_size x n_points x 3, not {points.shape}"
        
        origins = torch.zeros_like(points)
        origins[:, :, 0] = points[:, :, 0]                                                        # make sure x is matched with point --> only look at inside/outside in yz plane
        origins[:, :, 1] = torch.zeros_like(points[:, :, 1])                                      # set y = 0 for origin
        origins[:, :, 2] = self.getCertainInsidePoints(points[:, :, 0], n_points)      # set z = wingbase z (middle of wing bounding box segment)   --> guaranteed to be inside fuselage   

        relevancy_top, top_val, _, _, _ = self.upper_bicubic_bezier.checkIfInsideSurface(origins, points, n_eval_points)
        relevancy_bottom, bottom_val, _, _, _ = self.lower_bicubic_bezier.checkIfInsideSurface(origins, points, n_eval_points)
        relevancy_boundingbox, boundingbox_val, _, _, _ = self.boundingbox_bicubic_bezier.checkIfInsideSurface(origins, points, n_eval_points)

        # Initialize a tensor of zeros with the same shape as relevancy_top (batch_size x n_points)
        violation = torch.zeros(self.batch_size, n_points, device=points.device)
        
        # Add values where relevancy is True (using broadcasting)
        violation = torch.where(relevancy_top, top_val, violation)
        violation = torch.where(relevancy_bottom, bottom_val, violation)
        violation = torch.where(relevancy_boundingbox, boundingbox_val, violation)

        return violation


# ------------------------------------------------------------
#                  Testing Nose Segment
# ------------------------------------------------------------

if __name__ == "__main__":

        if False:

            from primarysegment import PrimarySegment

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
            
            # Create figure
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            surf_segment = primary_segment.getSegmentSurface(ax, 'R', res=10, shade=False, linewidth=0.05)
            surf_segment = primary_segment.getSegmentSurface(ax, 'L', res=10, shade=False, linewidth=0.05)

            surf_nose = nose.getSegmentSurface(ax, 'R', res=10, shade=False, linewidth=0.05)
            surf_nose = nose.getSegmentSurface(ax, 'L', res=10, shade=False, linewidth=0.05)

            point_cloud = nose.getControlPoints(ax)
            
            # Set labels
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')

            # Adjust view
            ax.view_init(elev=20, azim=45)

            # ---- Ensure equal scaling for all axes ----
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



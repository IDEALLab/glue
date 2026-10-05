import numpy as np
import matplotlib.pyplot as plt
from .bezier import BezierCurve, BezierSurface, BatchBezierCurve, BatchBezierSurface
import torch
import warnings

# Warning flags to prevent repetitive warnings
_warning_flags = {
    'bridge_overlap': False
}

class BridgeSegment:
    def __init__(self, upper_bezier_curve1, upper_bezier_curve2,                # bezier curves for upper part of primary segments we should bridge, x = 0 on all points
                lower_bezier_curve1, lower_bezier_curve2,                       # bezier curves for lower part of primary segments we should bridge, x = 0 on all points
                boundingbox_bezier_curve1, boundingbox_bezier_curve2,           # bezier curves for bounding box part we should bridge, x = 0 on all points
                 b1, b2,                                                        # bounding box dimension in x direction
                 x1, x2,                                                        # wingbase x (position of segment center)
                 grad_multiplier_x_1, grad_multiplier_x_2):                     # smoothness in x direction
        
        self.grad_multiplier_x_1 = grad_multiplier_x_1
        self.grad_multiplier_x_2 = grad_multiplier_x_2

        self.b1 = b1
        self.b2 = b2
        self.x1 = x1
        self.x2 = x2

        if self.checkOverlap():
            raise ValueError("Bridge segments are overlapping")
        
        # make sure grad multipliers are in 0, 1
        assert grad_multiplier_x_1 >= 0 and grad_multiplier_x_1 <= 1, "grad_multiplier_x_1 is not in 0, 1"
        assert grad_multiplier_x_2 >= 0 and grad_multiplier_x_2 <= 1, "grad_multiplier_x_2 is not in 0, 1"

        # compute bezier control points for bridging surface
        upper_bicubic_points = self.initializeBicubicPoints(upper_bezier_curve1, upper_bezier_curve2)
        lower_bicubic_points = self.initializeBicubicPoints(lower_bezier_curve1, lower_bezier_curve2)
        boundingbox_bicubic_points = self.initializeBicubicPoints(boundingbox_bezier_curve1, boundingbox_bezier_curve2)
        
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

    def initializeBicubicPoints(self, beziercurve1, beziercurve2):
        
        # make a 4x4x3 array of points
        bicubic_points = np.zeros((4, 4, 3))
        
        # get list form bezier points
        beziercurve1_P_list = self.getListOfPoints(beziercurve1)
        beziercurve2_P_list = self.getListOfPoints(beziercurve2)
            
        # fill the array with y- and z-coordinates: The first and last row must exactly match the bezier curves of the edges of the primary segments
        bicubic_points[:, 0] = beziercurve1_P_list
        bicubic_points[:, 3] = beziercurve2_P_list

        # for G1 continuity, the y- and z-coordinates of the second and third row must also match the bezier curves of the edges of the secondary segments
        bicubic_points[:, 1] = beziercurve1_P_list
        bicubic_points[:, 2] = beziercurve2_P_list
        

        # fill the array with x-coordinates at edges to primary segments: The first and last column must exactly match the bezier curves of the edges of the primary segments
        if self.x1 < self.x2:
            bicubic_points[:, 0, 0] = self.x1 + self.b1/2
            bicubic_points[:, 3, 0] = self.x2 - self.b2/2
        elif self.x2 < self.x1:
            bicubic_points[:, 0, 0] = self.x1 - self.b1/2
            bicubic_points[:, 3, 0] = self.x2 + self.b2/2
        
        # compute shifted positions of curves for G1 continuity
        x1s, x2s = self.getShift()
        bicubic_points[:, 1, 0] = x1s
        bicubic_points[:, 2, 0] = x2s

        return bicubic_points
    

    def getSegmentSurface(self, ax, side, res, linewidth, alpha):
        
        # Ensure defaults are passed from Fuselage class
        # Ensure side is either 'L' or 'R'
        if side not in ['L', 'R']:
            raise ValueError("Side must be either 'L' or 'R'")

        # Create mesh grid for u, v parameters
        u_values = np.linspace(0, 1, res)
        v_values = np.linspace(0, 1, res)

        res_bb = max(2, int(round(res/6)))
        u_bb = np.linspace(0, 1, res_bb)
        
        # Create arrays to hold surface points
        upper_points = np.zeros((len(u_values), len(v_values), 3))
        lower_points = np.zeros((len(u_values), len(v_values), 3))
        boundingbox_points = np.zeros((len(u_bb), len(v_values), 3))

        # Compute surface points
        for i, u in enumerate(u_values):
            for j, v in enumerate(v_values):
                upper_points[i, j, :] = self.upper_bicubic_bezier.compute(u, v)
                lower_points[i, j, :] = self.lower_bicubic_bezier.compute(u, v)
        
        for i, u in enumerate(u_bb):
            for j, v in enumerate(v_values):
                boundingbox_points[i, j, :] = self.boundingbox_bicubic_bezier.compute(u, v)
        
        if side == 'L':
            # For left side: mirror points over XZ plane (y = -y)
            upper_points[:, :, 1] = -upper_points[:, :, 1]
            lower_points[:, :, 1] = -lower_points[:, :, 1]
            boundingbox_points[:, :, 1] = -boundingbox_points[:, :, 1]

        # Plot the surface meshes
        X, Y, Z = upper_points[:, :, 0], upper_points[:, :, 1], upper_points[:, :, 2]
        upper_surface = ax.plot_surface(X, Y, Z, color='#D3D3D3', edgecolor='none',  alpha=alpha, shade=False, linewidth=0, antialiased=True)
        upper_surface.set_clip_on(False)
        lines = []
        lines.extend(ax.plot(X[0, :], Y[0, :], Z[0, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[-1, :], Y[-1, :], Z[-1, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, 0], Y[:, 0], Z[:, 0], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, -1], Y[:, -1], Z[:, -1], color='black', linewidth=linewidth, alpha=1))
        for line in lines: line.set_clip_on(False)
        
        X, Y, Z = lower_points[:, :, 0], lower_points[:, :, 1], lower_points[:, :, 2]
        lower_surface = ax.plot_surface(X, Y, Z, color='#D3D3D3', edgecolor='none', alpha=alpha, shade=False, linewidth=0, antialiased=True)
        lower_surface.set_clip_on(False)
        lines = []
        lines.extend(ax.plot(X[0, :], Y[0, :], Z[0, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[-1, :], Y[-1, :], Z[-1, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, 0], Y[:, 0], Z[:, 0], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X[:, -1], Y[:, -1], Z[:, -1], color='black', linewidth=linewidth, alpha=1))
        for line in lines: line.set_clip_on(False)

        X, Y, Z = boundingbox_points[:, :, 0], boundingbox_points[:, :, 1], boundingbox_points[:, :, 2]
        boundingbox_surface = ax.plot_surface(X, Y, Z, color='#D3D3D3', edgecolor='none', alpha=alpha, shade=False, linewidth=0, antialiased=True)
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
    

    def checkOverlap(self):

        if (self.x1 - self.b1/2 <= self.x2 + self.b2/2) and (self.x1 + self.b1/2 >= self.x2 - self.b2/2):
            return True
        else:
            return False

    def getShift(self):

        # compute the two positions of the "guiding" bezier curves between the edges given by the primary segments
        # these locations depend on where the edges are, and the "smootheness" given by grad multipliers in x direction

        k = max(self.x2 - self.b2 / 2 - self.x1 - self.b1 / 2, self.x1 - self.b1 / 2 - self.x2 - self.b2 / 2)
        dir_1 = np.sign(self.x2 - self.b2 / 2 - self.x1 - self.b1 / 2)

        g1 = dir_1 * k * self.grad_multiplier_x_1
        g2 = - dir_1 * k * self.grad_multiplier_x_2

        if self.x1 < self.x2:
            x1s = self.x1 + self.b1/2 + g1
            x2s = self.x2 - self.b2/2 + g2
        elif self.x2 < self.x1:
            x1s = self.x1 - self.b1/2 + g1
            x2s = self.x2 + self.b2/2 + g2

        # shifted positions 
        return x1s, x2s
    
    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):

        surface_area = 0
        volume = 0

        for patch in [self.upper_bicubic_bezier, self.lower_bicubic_bezier, self.boundingbox_bicubic_bezier]:
            patch_surface_area, patch_volume = patch.getSurfaceAreaAndVolumeTesselation(n_eval_points)
            surface_area += patch_surface_area
            volume += patch_volume

        return surface_area, volume     # area of one half (L/R)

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
    



# ----------------------------------------------
#            Batched Bridge Segment
# ----------------------------------------------
    

class BatchBridgeSegment:
    def __init__(self, upper_bezier_curves1, upper_bezier_curves2,                # bezier curves for upper part of primary segments we should bridge, x = 0 on all points
                lower_bezier_curves1, lower_bezier_curves2,                       # bezier curves for lower part of primary segments we should bridge, x = 0 on all points
                boundingbox_bezier_curves1, boundingbox_bezier_curves2,           # bezier curves for bounding box part we should bridge, x = 0 on all points
                 b1, b2,                                                          # bounding box dimension in x direction
                 x1, x2,                                                          # wingbase x (position of segment center)
                 grad_multiplier_x_1, grad_multiplier_x_2):                       # smoothness in x direction
        
        assert b1.shape == b2.shape, "b1 and b2 must have the same shape"
        assert x1.shape == x2.shape, "x1 and x2 must have the same shape"
        assert grad_multiplier_x_1.shape == grad_multiplier_x_2.shape, "grad_multiplier_x_1 and grad_multiplier_x_2 must have the same shape"

        assert x1.dtype == x2.dtype == grad_multiplier_x_1.dtype == grad_multiplier_x_2.dtype == torch.float32, "x1, x2, grad_multiplier_x_1, and grad_multiplier_x_2 must have the same dtype: torch.float32"
        
        self.grad_multiplier_x_1 = grad_multiplier_x_1
        self.grad_multiplier_x_2 = grad_multiplier_x_2

        self.b1 = b1
        self.b2 = b2
        self.x1 = x1
        self.x2 = x2

        self.batch_size = b1.shape[0]

        if torch.any(self.checkOverlap()):
            if not _warning_flags['bridge_overlap']:
                warnings.warn("One or more bridge segments in the batch are overlapping")
                _warning_flags['bridge_overlap'] = True

        checkbounds1 = torch.any((grad_multiplier_x_1 < 0) | (grad_multiplier_x_1 > 1))
        checkbounds2 = torch.any((grad_multiplier_x_2 < 0) | (grad_multiplier_x_2 > 1))

        # check if grad multipliers are in 0, 1
        if checkbounds1:
            raise ValueError("grad_multiplier_x_1 is not in 0, 1")
        if checkbounds2:
            raise ValueError("grad_multiplier_x_2 is not in 0, 1")
        
        # compute bezier control points for bridging surface
        upper_bicubic_points = self.initializeBicubicPoints(upper_bezier_curves1, upper_bezier_curves2)
        lower_bicubic_points = self.initializeBicubicPoints(lower_bezier_curves1, lower_bezier_curves2)
        boundingbox_bicubic_points = self.initializeBicubicPoints(boundingbox_bezier_curves1, boundingbox_bezier_curves2)
        
        # Create upper and lower surfaces --> initialize bezier surface classes
        self.upper_bicubic_bezier = BatchBezierSurface('bicubic', upper_bicubic_points)
        self.lower_bicubic_bezier = BatchBezierSurface('bicubic', lower_bicubic_points)
        self.boundingbox_bicubic_bezier = BatchBezierSurface('bicubic', boundingbox_bicubic_points)
        

    def checkOverlap(self):
        # Returns a boolean tensor of shape (batch_size,) where True indicates overlap
        left_edge_1 = self.x1 - self.b1/2
        right_edge_1 = self.x1 + self.b1/2
        left_edge_2 = self.x2 - self.b2/2
        right_edge_2 = self.x2 + self.b2/2
        
        return torch.logical_and(left_edge_1 <= right_edge_2, right_edge_1 >= left_edge_2)
    
    def initializeBicubicPoints(self, beziercurve1, beziercurve2):
        
        # make a 4x4x3 array of points
        bicubic_points = torch.zeros((self.batch_size, 4, 4, 3), device=self.x1.device)
        
        # get list form bezier points
        beziercurves1_points = self.getStackedPoints(beziercurve1)
        beziercurves2_points = self.getStackedPoints(beziercurve2)

        # fill the array with y- and z-coordinates: The first and last row must exactly match the bezier curves of the edges of the primary segments
        bicubic_points[:, :, 0] = beziercurves1_points
        bicubic_points[:, :, 3] = beziercurves2_points

        # for G1 continuity, the y- and z-coordinates of the second and third row must also match the bezier curves of the edges of the secondary segments
        bicubic_points[:, :, 1] = beziercurves1_points
        bicubic_points[:, :, 2] = beziercurves2_points

        # fill the array with x-coordinates at edges to primary segments: The first and last column must exactly match the bezier curves of the edges of the primary segments
        
        condition = self.x1 < self.x2
        
        x1_tensor = self.x1.view(-1, 1).expand(-1, 4)
        x2_tensor = self.x2.view(-1, 1).expand(-1, 4)
        b1_tensor = self.b1.view(-1, 1).expand(-1, 4)
        b2_tensor = self.b2.view(-1, 1).expand(-1, 4)
        
        # First edge (column 0)
        bicubic_points[:, :, 0, 0] = torch.where(
            condition.view(-1, 1),
            x1_tensor + b1_tensor/2,    # if x1 < x2
            x1_tensor - b1_tensor/2     # if x1 >= x2
        )
        
        # Second edge (column 3)
        bicubic_points[:, :, 3, 0] = torch.where(
            condition.view(-1, 1),
            x2_tensor - b2_tensor/2,    # if x1 < x2
            x2_tensor + b2_tensor/2     # if x1 >= x2
        )
        
        # compute shifted positions of curves for G1 continuity
        x1s, x2s = self.getShift()

        x1s_expanded = x1s.view(-1, 1).expand(-1, 4)
        x2s_expanded = x2s.view(-1, 1).expand(-1, 4)
        
        bicubic_points[:, :, 1, 0] = x1s_expanded
        bicubic_points[:, :, 2, 0] = x2s_expanded

        return bicubic_points
    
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
        # compute the two positions of the "guiding" bezier curves between the edges given by the primary segments
        # these locations depend on where the edges are, and the "smootheness" given by grad multipliers in x direction

        k = torch.max(torch.stack([self.x2 - self.b2/2 - self.x1 - self.b1/2, self.x1 - self.b1/2 - self.x2 - self.b2/2], dim=1), dim=1)[0]
        dir_1 = torch.sign(self.x2 - self.b2/2 - self.x1 - self.b1/2)

        g1 = dir_1 * k * self.grad_multiplier_x_1
        g2 = -dir_1 * k * self.grad_multiplier_x_2

        # Compute shifted positions for each batch member
        x1s = torch.where(self.x1 < self.x2,
                         self.x1 + self.b1/2 + g1,
                         self.x1 - self.b1/2 + g1)
        x2s = torch.where(self.x1 < self.x2,
                         self.x2 - self.b2/2 + g2,
                         self.x2 + self.b2/2 + g2)

        return x1s, x2s
    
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
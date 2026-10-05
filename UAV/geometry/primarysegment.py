import numpy as np
import matplotlib.pyplot as plt
import torch
from .bezier import BezierCurve, BatchBezierCurve

class PrimarySegment:
    def __init__(self, boundingbox_dimensions, Z_roof, Z_floor, 
                 dihedral_angle, wingbase_xyz, grad_multiplier):
        
        # boundingbox_dimensions: [a, b] of bounding box
        self.boundingbox_dimensions = boundingbox_dimensions

        # max and min z coordinates of fuselage
        self.Z_roof = Z_roof
        self.Z_floor = Z_floor

        self.grad_multiplier = grad_multiplier      # smoothness at symmetry plane + boundingbox points

        # wing mounting parameters 
        self.dihedral_angle = dihedral_angle
        self.wingbase_xyz = wingbase_xyz

        self.initializeCrossSection()

    def initializeCrossSection(self):

        dihedral_angle_rad = np.radians(self.dihedral_angle)

        gradient_roof = np.array([0, 1, 0])    # ensures continuity at roof
        gradient_floor = np.array([0, -1, 0])  # ensures continuity at floor

        gradient_boundingbox = np.array([0, np.sin(dihedral_angle_rad), -np.cos(dihedral_angle_rad)])     # continuity at boundingbox
        
        boundingbox_top =  np.array([0, 
              self.wingbase_xyz[1] - np.sin(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2, 
              self.wingbase_xyz[2] + np.cos(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2])
        
        boundingbox_bottom = np.array([0, 
              self.wingbase_xyz[1] + np.sin(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2, 
              self.wingbase_xyz[2] - np.cos(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2])
        

        # Compute upper bezier segment

        P0 = np.array([0, 0, self.Z_roof])
        P3 = boundingbox_top
        
        P1 = P0 + 1/3 * self.grad_multiplier * gradient_roof  
        P2 = P3 - 1/3 * self.grad_multiplier * gradient_boundingbox

        self.upper_bezier_curve = BezierCurve('cubic', [P0, P1, P2, P3])
       
        # Compute lower bezier segment
        
        P0 = boundingbox_bottom
        P3 = np.array([0, 0, self.Z_floor])

        P1 = P0 + 1/3 * self.grad_multiplier * gradient_boundingbox
        P2 = P3 - 1/3 * self.grad_multiplier * gradient_floor

        self.lower_bezier_curve = BezierCurve('cubic', [P0, P1, P2, P3])

        # Bounding Box Curve

        P0 = boundingbox_top
        P1 = boundingbox_bottom

        self.boundingbox_curve = BezierCurve('linear', [P0, P1])

        return
    
    def checkSelfIntersection(self):
        if self.upper_bezier_curve.checkSelfIntersection() or self.lower_bezier_curve.checkSelfIntersection():
            return True
        return False
    
    def checkSymmetryPlaneIntersection(self, plane='xz', offset=0):
        if self.upper_bezier_curve.checkSymmetryPlaneIntersectionFast(plane, offset):
            return True
        if self.lower_bezier_curve.checkSymmetryPlaneIntersectionFast(plane, offset):
            return True
        if self.boundingbox_curve.checkSymmetryPlaneIntersectionFast(plane, offset):
            return True
        return False
    
    def getSegmentSurface(self, ax, side, res, linewidth, alpha):

        # Ensure defaults are passed from Fuselage class
        if not hasattr(self, 'upper_bezier_curve') or not hasattr(self, 'lower_bezier_curve'):
            raise RuntimeError("Cross-section has not been properly initialized with self.initializeCrossSection()")
        

        # Ensure side is either 'L' or 'R'
        if side not in ['L', 'R']:
            raise ValueError("Side must be either 'L' or 'R'")
        
        b = self.boundingbox_dimensions[1]
        
        x_center = self.wingbase_xyz[0]

        res_x = max(2, int(res/1.5))
        res_bb = max(2, int(round(res/6)))               

        # Create parameters
        t = np.linspace(0, 1, res)  # parameter for Bezier curves
        x = np.linspace(-b/2 + x_center, b/2 + x_center, res_x)  # x coordinates
        
        t_bb = np.linspace(0, 1, res_bb)

        self.initializeCrossSection()
        
        # Initialize arrays for storing curve points
        upper_curve_points = np.array([self.upper_bezier_curve.compute(t_) for t_ in t])
        lower_curve_points = np.array([self.lower_bezier_curve.compute(t_) for t_ in t])
        box_curve_points = np.array([self.boundingbox_curve.compute(t_) for t_ in t_bb])
        
        segment_surface = []

        # Create surface points
        for i, (curve, color, use_t) in enumerate([
            (upper_curve_points, '#D3D3D3', t),  # Light grey
            (box_curve_points, '#D3D3D3', t_bb),     
            (lower_curve_points, '#D3D3D3', t)    # Light grey
        ]):
                        
            X, T = np.meshgrid(x, use_t)
            Y = np.outer(curve[:, 1], np.ones_like(x))
            if(side=='R'):
                Y *= -1                 # mirror y coordinates for right side
            Z = np.outer(curve[:, 2], np.ones_like(x))
            
            # Reverse direction for lower curve on left side to fix surface normal
            if (side == 'L' and i == 2) or (side == 'R' and i == 0):     # i == 2 corresponds to lower_curve
                X = np.fliplr(X)   # Reverse the x direction to match normal for proper shading in matplotlib
            
            # Plot surface with no edges (smooth look)
            surf = ax.plot_surface(X, Y, Z, color=color, edgecolor='none', alpha=alpha, shade=False, linewidth=0, antialiased=True)
            surf.set_clip_on(False)
            segment_surface.append(surf)

            # Plot edges only at u=0,1 and v=0,1
            # Edges along u (constant v)
            lines = []
            lines.extend(ax.plot(X[0, :], Y[0, :], Z[0, :], color='black', linewidth=linewidth, alpha=1))
            lines.extend(ax.plot(X[-1, :], Y[-1, :], Z[-1, :], color='black', linewidth=linewidth, alpha=1))
            # Edges along v (constant u)
            lines.extend(ax.plot(X[:, 0], Y[:, 0], Z[:, 0], color='black', linewidth=linewidth, alpha=1))
            lines.extend(ax.plot(X[:, -1], Y[:, -1], Z[:, -1], color='black', linewidth=linewidth, alpha=1))
            
            for line in lines:
                line.set_clip_on(False)
        
        return segment_surface
    
    def evaluateConvexity(self):
        
        if not hasattr(self, 'upper_bezier_curve') or not hasattr(self, 'lower_bezier_curve'):
            raise RuntimeError("Cross-section has not been properly initialized with self.initializeCrossSection()")
        
        t = np.linspace(0, 1, 50)
        
        upper_curvature = [self.upper_bezier_curve.computeSignedCurvature(t_) for t_ in t]
        lower_curvature = [self.lower_bezier_curve.computeSignedCurvature(t_) for t_ in t]
        
        # Count sign changes 
        upper_sign_changes = np.sum(np.diff(np.signbit(upper_curvature)) != 0)
        lower_sign_changes = np.sum(np.diff(np.signbit(lower_curvature)) != 0)
        
        # returns sum of total sign changes. perfect convexity if 0 is returned. otherwise returns an int > 0
        return upper_sign_changes + lower_sign_changes
    
    def getCrossSectionSurfaceAreaVolumeTesselation(self, n_eval_points=10):

        cross_section_area = 0
        surface_area = 0
        volume = 0

        for curve in [self.upper_bezier_curve, self.lower_bezier_curve, self.boundingbox_curve]:
            length, area_over_symmetry_plane = curve.getArchLengthAndAreaOverSymmetryPlaneTesselation(n_eval_points)
            cross_section_area += area_over_symmetry_plane
            surface_area += length * self.boundingbox_dimensions[1]
            volume += area_over_symmetry_plane * self.boundingbox_dimensions[1]

        return cross_section_area, surface_area, volume      # area of one half (L/R)


    def getEquallySpaceYPoints(self, z_e, res = 100):
        
        y_e_top = self.upper_bezier_curve.getEquallySpacedYLocs(z_e, res)
        y_e_bb = self.boundingbox_curve.getEquallySpacedYLocs(z_e, res)
        y_e_bottom = self.lower_bezier_curve.getEquallySpacedYLocs(z_e, res)

        assert z_e.shape == y_e_top.shape == y_e_bb.shape == y_e_bottom.shape, "z_e and all y-coordinates must have the same shape"
    
        # add the three curves together --> y_e is the outer points along the entire primary segments
        y_e = y_e_top + y_e_bb + y_e_bottom

        return y_e

    def checkIfInsideSurface(self, point):

        origin = np.array([point[0], 0, self.wingbase_xyz[2]])                         # make sure x is matched with point --> only look at inside/outside in yz plane (this is ok since primary segment is linearly extruded in x)

        relevancy_top, top_val, _, _ = self.upper_bezier_curve.checkIfInsideCurve(origin, point)
        relevancy_bottom, bottom_val, _, _ = self.lower_bezier_curve.checkIfInsideCurve(origin, point)
        relevancy_boundingbox, boundingbox_val, _, _ = self.boundingbox_curve.checkIfInsideCurve(origin, point)

        violation = 0

        for rel, val in [(relevancy_top, top_val), (relevancy_bottom, bottom_val), (relevancy_boundingbox, boundingbox_val)]:
            if rel == True:
                violation += val
            elif rel == False:
                pass
            
        return violation





# ------------------------------------------------------------
#                   Primary Segment Batch Class
# ------------------------------------------------------------

class BatchPrimarySegment:
    def __init__(self, boundingbox_dimensions, Z_roof, Z_floor, 
                 dihedral_angle, wingbase_xyz, grad_multiplier, 
                 initialize=False):
        
        # assert all are tensors
        assert isinstance(boundingbox_dimensions, torch.Tensor), "boundingbox_dimensions must be a tensor"
        assert isinstance(Z_roof, torch.Tensor), "Z_roof must be a tensor"
        assert isinstance(Z_floor, torch.Tensor), "Z_floor must be a tensor"
        assert isinstance(dihedral_angle, torch.Tensor), "dihedral_angle must be a tensor"
        assert isinstance(wingbase_xyz, torch.Tensor), "wingbase_xyz must be a tensor"
        assert isinstance(grad_multiplier, torch.Tensor), "grad_multiplier must be a tensor"

        self.batch_size = len(dihedral_angle)
        
        self.boundingbox_dimensions = boundingbox_dimensions
        self.Z_roof = Z_roof
        self.Z_floor = Z_floor
        self.dihedral_angle = dihedral_angle
        self.wingbase_xyz = wingbase_xyz
        self.grad_multiplier = grad_multiplier
        
        if initialize:
            self.initializeCrossSection()

    def initializeCrossSection(self):
        
        dihedral_angle_rad = self.dihedral_angle / 180 * torch.pi

        gradient_roof = torch.tensor([0, 1, 0], device=self.dihedral_angle.device).expand(len(self.dihedral_angle), -1)    # ensures continuity at roof
        gradient_floor = torch.tensor([0, -1, 0], device=self.dihedral_angle.device).expand(len(self.dihedral_angle), -1)  # ensures continuity at floor

        zeros = torch.zeros_like(self.dihedral_angle, device=self.dihedral_angle.device)

        gradient_boundingbox = torch.stack([
            zeros,
            torch.sin(dihedral_angle_rad),
            -torch.cos(dihedral_angle_rad)
        ], dim=1)     # continuity at boundingbox
        
        boundingbox_top =  torch.stack([
            zeros,  
            self.wingbase_xyz[1] - torch.sin(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2, 
            self.wingbase_xyz[2] + torch.cos(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2
        ], dim=1)
    
        boundingbox_bottom = torch.stack([
            zeros,  
            self.wingbase_xyz[1] + torch.sin(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2, 
            self.wingbase_xyz[2] - torch.cos(dihedral_angle_rad) * self.boundingbox_dimensions[0]/2
        ], dim=1)

        # Compute upper bezier segment

        P0 = torch.stack([
            zeros,
            zeros,
            self.Z_roof
        ], dim=1)

        P3 = boundingbox_top
        
        grad_multiplier_reshaped = self.grad_multiplier.view(-1, 1)
        
        P1 = P0 + 1/3 * grad_multiplier_reshaped * gradient_roof  
        P2 = P3 - 1/3 * grad_multiplier_reshaped * gradient_boundingbox

        self.upper_bezier_curve = BatchBezierCurve('cubic', [P0, P1, P2, P3])
       

        # Compute lower bezier segment
        
        P0 = boundingbox_bottom
        P3 = torch.stack([
            zeros,
            zeros,
            self.Z_floor
        ], dim=1)

        P1 = P0 + 1/3 * grad_multiplier_reshaped * gradient_boundingbox
        P2 = P3 - 1/3 * grad_multiplier_reshaped * gradient_floor

        self.lower_bezier_curve = BatchBezierCurve('cubic', [P0, P1, P2, P3])

        # Bounding Box Curve

        P0 = boundingbox_top
        P1 = boundingbox_bottom

        self.boundingbox_curve = BatchBezierCurve('linear', [P0, P1])

        return
    

    def evaluateConvexity(self):
        
        if not hasattr(self, 'upper_bezier_curve') or not hasattr(self, 'lower_bezier_curve'):
            raise RuntimeError("Cross-section has not been properly initialized with self.initializeCrossSection()")
        
        t = torch.linspace(0, 1, 50, device=self.dihedral_angle.device).unsqueeze(0).repeat(self.batch_size, 1)       # [batch_size, n_compute_points]
        
        upper_curvature = self.upper_bezier_curve.computeSignedCurvature(t)      # [batch_size, n_compute_points]
        lower_curvature = self.lower_bezier_curve.computeSignedCurvature(t)      # [batch_size, n_compute_points]

        # Count sign changes 
        upper_sign_changes = torch.sum(torch.diff(torch.signbit(upper_curvature), dim=1) != 0, dim=1)    # [batchsize] 
        lower_sign_changes = torch.sum(torch.diff(torch.signbit(lower_curvature), dim=1) != 0, dim=1)    # [batchsize] 
        
        # returns sum of total sign changes. perfect convexity if 0 is returned. otherwise returns an int > 0
        return upper_sign_changes + lower_sign_changes     # [batchsize]
    

    def checkSelfIntersection(self):
        
        intersection1 = self.upper_bezier_curve.checkSelfIntersection()       # [batchsize]
        intersection2 = self.lower_bezier_curve.checkSelfIntersection()       # [batchsize]
        
        intersection = intersection1 | intersection2      # if either upper or lower bezier curve on primary segment has self-intersection, the whole primary segment has self-intersection

        return intersection  # [batchsize]
    

    def getCrossSectionSurfaceAreaVolumeTesselation(self, n_eval_points=10):

        cross_section_area = torch.zeros_like(self.dihedral_angle, device=self.dihedral_angle.device)
        surface_area = torch.zeros_like(self.dihedral_angle, device=self.dihedral_angle.device)
        volume = torch.zeros_like(self.dihedral_angle, device=self.dihedral_angle.device)

        for curve in [self.upper_bezier_curve, self.lower_bezier_curve, self.boundingbox_curve]:
            length, area_over_symmetry_plane = curve.getArchLengthAndAreaOverSymmetryPlaneTesselation(n_eval_points)
            cross_section_area += area_over_symmetry_plane
            surface_area += length * self.boundingbox_dimensions[1]
            volume += area_over_symmetry_plane * self.boundingbox_dimensions[1]

        return cross_section_area, surface_area, volume      # area of one half (L/R)

    def getEquallySpaceYPoints(self, z_e, res = 100):

        assert z_e.ndim == 2 and z_e.shape[0] == self.batch_size, "z_e must be a 2D tensor with shape [batchsize, n_points]"

        y_e_top = self.upper_bezier_curve.getEquallySpacedYLocs(z_e, res)      # [batchsize, n_points]
        y_e_bb = self.boundingbox_curve.getEquallySpacedYLocs(z_e, res)        # [batchsize, n_points]
        y_e_bottom = self.lower_bezier_curve.getEquallySpacedYLocs(z_e, res)   # [batchsize, n_points]

        assert z_e.shape == y_e_top.shape == y_e_bb.shape == y_e_bottom.shape, "z_e and all y-coordinates must have the same shape"
    
        # add the three curves together --> y_e is the outer points along the entire primary segments
        y_e = y_e_top + y_e_bb + y_e_bottom
        
        return y_e       # [batchsize, n_points]

    def checkIfInsideSurface(self, points, n_eval_points=10):
        
        n_points = points.shape[1]

        origins = torch.zeros_like(points)
        origins[:,:,0] = points[:,:,0]                          # match x coordinate with point
        origins[:,:, 2] = self.wingbase_xyz[2].unsqueeze(1).expand(-1, n_points)  # properly broadcast wingbase_xyz[2] to match points shape

        assert points.ndim == 3 and points.shape[2] == 3, f"Points must be a torch tensor with shape batch_size x n_points x 3, not {points.shape}"

        relevance_boundingbox, signed_dist_boundingbox, _, _ = self.boundingbox_curve.checkIfInsideCurve(origins, points, n_eval_points=n_eval_points)
        relevance_top, signed_dist_top, _, _ = self.upper_bezier_curve.checkIfInsideCurve(origins, points, n_eval_points=n_eval_points)
        relevance_bottom, signed_dist_bottom, _, _ = self.lower_bezier_curve.checkIfInsideCurve(origins, points, n_eval_points=n_eval_points)

        violation = torch.zeros(self.batch_size, n_points, device=points.device)
        
        # Add values where relevance is True (using broadcasting)
        violation = torch.where(relevance_top, signed_dist_top, violation)  
        violation = torch.where(relevance_bottom, signed_dist_bottom, violation)
        violation = torch.where(relevance_boundingbox, signed_dist_boundingbox, violation)

        return violation

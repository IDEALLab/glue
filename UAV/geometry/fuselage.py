import numpy as np
import matplotlib.pyplot as plt
import torch
from .bezier import BezierCurve
from .primarysegment import PrimarySegment, BatchPrimarySegment
from .bridgesegment import BridgeSegment, BatchBridgeSegment

import warnings

# Warning flags to prevent repetitive warnings
_warning_flags = {
    'bb_beyond_bounds': False,
    'b1_b2_negative': False,
    'bb_beyond_bounds_2': False,
    'first_last_points_not_zero': False,
    'frontal_area_negative': False,
    'L_negative': False
}

class Fuselage:
    def __init__(self, primary_segment1, primary_segment2, nose,
                 grad_multiplier_x_1, grad_multiplier_x_2):
        
        self.primary_segment1 = primary_segment1
        self.primary_segment2 = primary_segment2

        self.initializeBridgeSegment(grad_multiplier_x_1, grad_multiplier_x_2)

        self.nose = nose

    def getBoundingBoxDimensions(self):

        [a1, b1] = self.primary_segment1.boundingbox_dimensions
        [a2, b2] = self.primary_segment2.boundingbox_dimensions

        return [a1, b1], [a2, b2]
    

    def initializeBridgeSegment(self, grad_multiplier_x_1, grad_multiplier_x_2):

        self.bridge_segment = BridgeSegment(self.primary_segment1.upper_bezier_curve, self.primary_segment2.upper_bezier_curve,
                                            self.primary_segment1.lower_bezier_curve, self.primary_segment2.lower_bezier_curve,
                                            self.primary_segment1.boundingbox_curve, self.primary_segment2.boundingbox_curve,
                                            self.primary_segment1.boundingbox_dimensions[1], self.primary_segment2.boundingbox_dimensions[1],
                                            self.primary_segment1.wingbase_xyz[0], self.primary_segment2.wingbase_xyz[0],
                                            grad_multiplier_x_1, grad_multiplier_x_2)
        
        return
    
    def checkSelfIntersection(self):

        return self.primary_segment1.checkSelfIntersection() or self.primary_segment2.checkSelfIntersection()
    
    def checkSymmetryPlaneIntersection(self, plane='xz', offset=0):
    
        return self.primary_segment1.checkSymmetryPlaneIntersection(plane, offset) or self.primary_segment2.checkSymmetryPlaneIntersection(plane, offset)
    
    def getFuselageSurface(self, ax, res, figure_width, alpha=0.3):

        # Linewidth heuristic based on figure width
        linewidth = 0.015 * figure_width + 0.07 * np.sqrt(figure_width)

        # Get all surfaces and combine them into fuselage surface
        fuselage_surface = []
        fuselage_surface.extend(self.primary_segment1.getSegmentSurface(ax, 'R', res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.primary_segment2.getSegmentSurface(ax, 'R', res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.primary_segment1.getSegmentSurface(ax, 'L', res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.primary_segment2.getSegmentSurface(ax, 'L', res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.bridge_segment.getSegmentSurface(ax, 'R', res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.bridge_segment.getSegmentSurface(ax, 'L', res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.nose.getSegmentSurface(ax, 'L', res=res, linewidth=linewidth, alpha=alpha))
        fuselage_surface.extend(self.nose.getSegmentSurface(ax, 'R', res=res, linewidth=linewidth, alpha=alpha))
        
        # disable clipping so large fuselages can extend beyond plot limits
        for fsf in fuselage_surface:
            fsf.set_clip_on(False)

        return fuselage_surface
    
    def evaluateConvexity(self):
        # convexity is only easily checked on the (straight extruded) primary segments. it is assumed here that if convexity is ok on the primary segments, the bridge and nose are ~ ok.
        return self.primary_segment1.evaluateConvexity() + self.primary_segment2.evaluateConvexity()

    def getFirstOrderFuselageMass(self, wing_lift1, wing_lift2, surface_area): 
        
        max_stress = 600 * 1e6    # N/m2   (600 Mpa for carbon fiber)
        density = 1800            # kg/m3  (1.8 g/cm3 for carbon fiber)
        skin_area_mass = 0.8                            # kg/m2    -> 800 g/m2 corresponds to a few plys of carbon fiber, so t ~ a few mm

        # ----- Skinning mass -----
        skin_mass = skin_area_mass * surface_area       # mass of fuselage skin 

        # ----- Mass to deal with moments stemming from wings in the primary segments -----
        # Assuming this can be modelled as a flat, rectangular plate which connects the wings directly (simplification)
        
        l1 = self.primary_segment1.wingbase_xyz[1]                  # width of the primary segment, or "length" of the plate. max moment occurs in center of the plate, loads (lift from wings) at -l/2, l/2
        l2 = self.primary_segment2.wingbase_xyz[1]                  # width of the primary segment, or "length" of the plate. max moment occurs in center of the plate, loads (lift from wings) at -l/2, l/2
        b1 = self.primary_segment1.boundingbox_dimensions[1]        # length of primary segment, or "width" of plate
        b2 = self.primary_segment2.boundingbox_dimensions[1]        # length of primary segment, or "width" of plate
        
        t1 = np.sqrt(12 * wing_lift1 * l1/2 / (max_stress * b1) + 1e-6)     # derived from bending stress in a rectangular beam: sigma_max = M / (bt^2 / 12) < sigma_max_material
        t2 = np.sqrt(12 * wing_lift2 * l2/2 / (max_stress * b2) + 1e-6)     # Units: sqrt(N * m / (N/m2 * m)) = sqrt(m2) = m

        structural_mass1 = density * b1 * t1 * l1      # Mass of the plate that can hold the wing loads
        structural_mass2 = density * b2 * t2 * l2      # kg
        
        return skin_mass + structural_mass1 + structural_mass2

    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):

        surface_area = 0
        volume = 0
        max_cross_section_area = 0

        for segment in [self.primary_segment1, self.primary_segment2]:
            segment_cross_section_area, segment_surface_area, segment_volume = segment.getCrossSectionSurfaceAreaVolumeTesselation(n_eval_points)
            surface_area += 2 * segment_surface_area
            volume += 2 * segment_volume
            max_cross_section_area = max(max_cross_section_area, segment_cross_section_area)

        for segment in [self.bridge_segment, self.nose]:
            segment_surface_area, segment_volume = segment.getSurfaceAreaAndVolumeTesselation(n_eval_points)
            surface_area += 2 * segment_surface_area
            volume += 2 * segment_volume
        
        return max_cross_section_area, surface_area, volume
    
    def getFrontalArea(self, n_points=20):

        z_top_max_roof = max(self.primary_segment1.upper_bezier_curve.P0[2], self.primary_segment2.upper_bezier_curve.P0[2])
        z_bottom_min_floor = min(self.primary_segment1.lower_bezier_curve.P3[2], self.primary_segment2.lower_bezier_curve.P3[2])
        bb_top_max = max(self.primary_segment1.boundingbox_curve.P0[2], self.primary_segment2.boundingbox_curve.P0[2])
        bb_bottom_min = min(self.primary_segment1.boundingbox_curve.P1[2], self.primary_segment2.boundingbox_curve.P1[2])

        z_top_max = max(z_top_max_roof, bb_top_max)
        z_bottom_min = min(z_bottom_min_floor, bb_bottom_min)

        bb_beyond_bounds = (bb_top_max > z_top_max_roof) or (bb_bottom_min < z_bottom_min_floor)
        if bb_beyond_bounds:
            if not _warning_flags['bb_beyond_bounds']:
                warnings.warn("bb_top_max > z_top_max_roof or bb_bottom_min < z_bottom_min_floor --> Frontal Area Calculation might not be correct. Most likely convexity bad (BB edge beyond Roof/Floor)")
                _warning_flags['bb_beyond_bounds'] = True
        
        # equally spaced z-coordinates from lowest to highest point of fuselage frontal view
        z_e = np.linspace(z_bottom_min, z_top_max, n_points)
        assert np.all(np.diff(z_e) > 0), "z_e must be strictly increasing"
        
        # get outer y-coordinates for each primary segment
        y_e_1 = self.primary_segment1.getEquallySpaceYPoints(z_e)
        y_e_2 = self.primary_segment2.getEquallySpaceYPoints(z_e)

        assert y_e_1.shape == y_e_2.shape == z_e.shape  
        y_outer = np.maximum(y_e_1, y_e_2)                   # outer y-coordinates (frontal view)

        if not bb_beyond_bounds:    # if bb_beyond_bounds true, there will have been a warning and we want to continue with defunct fuselage
            assert y_outer[0] == 0 and y_outer[-1] == 0, "first and last points must be 0"

        # compute frontal area:
        dz = z_e[1:] - z_e[:-1]                              # height of each "slice"
        y_avg = (y_outer[1:] + y_outer[:-1]) / 2             # average y (width) of each "slice"
        frontal_area = 2 * np.sum(dz * y_avg)                # * 2 because of symmetry on xz-plane

        return frontal_area

    
    def getDrag(self, rho, mu, V, A_frontal_max, S_wet):
        
        # overall length of fuselage
        L = np.abs(self.nose.x_tip - self.primary_segment2.wingbase_xyz[0]) + self.primary_segment2.boundingbox_dimensions[1] / 2        # Overall fuselage length
        
        # Reynolds number
        Re = rho * V * L / mu

        # Skin Friction Coefficient
        if Re < 5e5:
            Cf = 1.328 / np.sqrt(Re)                                    # Fully laminar flat-plate (Blasius Solution)
        elif Re >= 5e5:
            Cf = 0.455 / (np.log10(Re) ** 2.58)                         # Fully turbulent flat-plate (Prandtl-Schlichting)

        # Form Factor 
        d_equiv = np.sqrt(4 * A_frontal_max / np.pi)
        FR = L/d_equiv

        FF = 1 + 1.5 / (FR ** 1.5) + 7 / (FR ** 3)        # hoerner

        # Frontal Area  (use A_frontal_max as ~ frontal area --> S_ref = A_frontal_max. This is a simplification!)
        S_ref = A_frontal_max

        # Overall drag coefficient
        CD0_fus = Cf * FF * (S_wet / S_ref)

        D_n = S_ref * CD0_fus
        
        D = 0.5 * rho * V**2 * D_n
        
        return D, D_n, CD0_fus, S_wet, S_ref


    def checkIfInsideSurface(self, point, n_eval_points=10):

        # case 1: x of point to be checked is in primary segment 1
        if point[0] >= self.primary_segment1.wingbase_xyz[0] - 0.5 * self.primary_segment1.boundingbox_dimensions[1] \
            and point[0] <= self.primary_segment1.wingbase_xyz[0] + 0.5 * self.primary_segment1.boundingbox_dimensions[1]:
            return self.primary_segment1.checkIfInsideSurface(point)

        # case 2: x of point to be checked is in primary segment 2
        elif point[0] >= self.primary_segment2.wingbase_xyz[0] - 0.5 * self.primary_segment2.boundingbox_dimensions[1] \
            and point[0] <= self.primary_segment2.wingbase_xyz[0] + 0.5 * self.primary_segment2.boundingbox_dimensions[1]:  
            return self.primary_segment2.checkIfInsideSurface(point)
        
        # case 3: x of point to be checked is in bridge segment (seg2 in front of seg1)
        elif (self.primary_segment1.wingbase_xyz[0] < self.primary_segment2.wingbase_xyz[0] and \
              point[0] >= (self.primary_segment1.wingbase_xyz[0] + 0.5 * self.primary_segment1.boundingbox_dimensions[1]) and \
              point[0] <= (self.primary_segment2.wingbase_xyz[0] - 0.5 * self.primary_segment2.boundingbox_dimensions[1])):
            return self.bridge_segment.checkIfInsideSurface(point, n_eval_points=n_eval_points)
            
        # case 4: x of point to be checked is in bridge segment (seg1 in front of seg2)
        elif (self.primary_segment1.wingbase_xyz[0] > self.primary_segment2.wingbase_xyz[0] and \
              point[0] <= (self.primary_segment1.wingbase_xyz[0] - 0.5 * self.primary_segment1.boundingbox_dimensions[1]) and \
              point[0] >= (self.primary_segment2.wingbase_xyz[0] + 0.5 * self.primary_segment2.boundingbox_dimensions[1])):
            return self.bridge_segment.checkIfInsideSurface(point, n_eval_points=n_eval_points)
        
        # case 5: x of point to be checked is in nose (dir=1, attached to primary_segment1)
        elif self.nose.dir == 1 and point[0] >= (self.primary_segment1.wingbase_xyz[0] + 0.5 * self.primary_segment1.boundingbox_dimensions[1]) and point[0] < self.nose.x_tip:
            return min(self.nose.checkIfInsideSurface(point, n_eval_points=n_eval_points), 10)
        
        # case 6: x of point to be checked is in nose (dir=-1, attached to primary_segment1)
        elif self.nose.dir == -1 and point[0] <= (self.primary_segment1.wingbase_xyz[0] - 0.5 * self.primary_segment1.boundingbox_dimensions[1]) and point[0] > self.nose.x_tip:
            return min(self.nose.checkIfInsideSurface(point, n_eval_points=n_eval_points), 10) 
        
        # case 7: point is in front of nose (dir = 1)
        elif self.nose.dir == 1 and point[0] >= self.nose.x_tip:
            nose_check_point = np.array([self.nose.x_tip - 1e-3, point[1], point[2]])
            dist1 = min(self.nose.checkIfInsideSurface(nose_check_point, n_eval_points=n_eval_points), 10)                      # yz distance from zero --> provides inward gradient towards nose tip
            dist2 = (point[0] -  self.nose.x_tip)**2
            return dist1 + dist2                                             # return x-distance from tip of nose

        # case 8: point is in front of nose (dir = -1)
        elif self.nose.dir == -1 and point[0] <= self.nose.x_tip:
            nose_check_point = np.array([self.nose.x_tip + 1e-3, point[1], point[2]])
            dist1 = min(self.nose.checkIfInsideSurface(nose_check_point, n_eval_points=n_eval_points), 10)                  # yz distance from zero --> provides inward gradient towards nose tip
            dist2 = (point[0] - self.nose.x_tip)**2
            return dist1 + dist2                                             # return x-distance from tip of nose

        # case 9: point is behind tail
        else: 
            tail_end_point = np.array([self.primary_segment2.wingbase_xyz[0] + 1e-3, point[1], point[2]])
            dist1 = self.primary_segment2.checkIfInsideSurface(tail_end_point)     
            dist2 = (point[0] - self.primary_segment2.wingbase_xyz[0])**2                                       # x-distance from middle of primary segment 2
            return dist1 + dist2



# ------------------------------------------------------------
#                   Fuselage Batch Class
# ------------------------------------------------------------


class BatchFuselage:
    def __init__(self, primary_segment1, primary_segment2, nose,
                 grad_multiplier_x_1, grad_multiplier_x_2, 
                 initialize=False):
        
        # assert primary_segment1 and primary_segment2 are instances of BatchPrimarySegment
        assert isinstance(primary_segment1, BatchPrimarySegment) and isinstance(primary_segment2, BatchPrimarySegment), "Both primary segments must be instances of BatchPrimarySegment"
        
        self.batch_size = len(grad_multiplier_x_1)

        self.primary_segment1 = primary_segment1
        self.primary_segment2 = primary_segment2

        self.nose = nose

        if initialize:
            self.initializeBridgeSegment(grad_multiplier_x_1, grad_multiplier_x_2)

    def getBoundingBoxDimensions(self):

        bb_dim1 = self.primary_segment1.boundingbox_dimensions
        bb_dim2 = self.primary_segment2.boundingbox_dimensions

        return bb_dim1, bb_dim2
    
    def getFirstOrderFuselageMass(self, wing_lift1, wing_lift2, surface_area):

        max_stress = 600 * 1e6    # N/m2   (600 Mpa for carbon fiber)
        density = 1800            # kg/m3  (1.8 g/cm3 for carbon fiber)
        skin_area_mass = 0.8                            # kg/m2    -> 800 g/m2 corresponds to a few plys of carbon fiber, so t ~ a few mm

        # ----- Skinning mass -----
        skin_mass = skin_area_mass * surface_area       # mass of fuselage skin 

        # ----- Mass to deal with moments stemming from wings in the primary segments -----
        # Assuming this can be modelled as a flat, rectangular plate which connects the wings directly (simplification)
        
        l1 = self.primary_segment1.wingbase_xyz[1]                  # width of the primary segment, or "length" of the plate. max moment occurs in center of the plate, loads (lift from wings) at -l/2, l/2
        l2 = self.primary_segment2.wingbase_xyz[1]                  # width of the primary segment, or "length" of the plate. max moment occurs in center of the plate, loads (lift from wings) at -l/2, l/2
        b1 = self.primary_segment1.boundingbox_dimensions[1]        # length of primary segment, or "width" of plate
        b2 = self.primary_segment2.boundingbox_dimensions[1]        # length of primary segment, or "width" of plate

        if torch.any(b1 <= 0) or torch.any(b2 <= 0):
            if not _warning_flags['b1_b2_negative']:
                warnings.warn("Some elements of b1 or b2 are <= 0, setting to 1e-6")
                _warning_flags['b1_b2_negative'] = True
            b1 = torch.where(b1 <= 0, torch.ones_like(b1) * 1e-6, b1)
            b2 = torch.where(b2 <= 0, torch.ones_like(b2) * 1e-6, b2)

        t1 = torch.sqrt(torch.abs(12 * wing_lift1 * l1/2 / (max_stress * b1)) + 1e-6)     # derived from bending stress in a rectangular beam: sigma_max = M / (bt^2 / 12) < sigma_max_material
        t2 = torch.sqrt(torch.abs(12 * wing_lift2 * l2/2 / (max_stress * b2)) + 1e-6)     # Units: sqrt(N * m / (N/m2 * m)) = sqrt(m2) = m

        structural_mass1 = density * b1 * t1 * l1      # Mass of the plate that can hold the wing loads
        structural_mass2 = density * b2 * t2 * l2      # kg

        return skin_mass + structural_mass1 + structural_mass2
    

    def initializeBridgeSegment(self, grad_multiplier_x_1, grad_multiplier_x_2):

        self.bridge_segment = BatchBridgeSegment(self.primary_segment1.upper_bezier_curve, self.primary_segment2.upper_bezier_curve,
                                            self.primary_segment1.lower_bezier_curve, self.primary_segment2.lower_bezier_curve,
                                            self.primary_segment1.boundingbox_curve, self.primary_segment2.boundingbox_curve,
                                            self.primary_segment1.boundingbox_dimensions[1], self.primary_segment2.boundingbox_dimensions[1],
                                            self.primary_segment1.wingbase_xyz[0], self.primary_segment2.wingbase_xyz[0],
                                            grad_multiplier_x_1, grad_multiplier_x_2)
        
        return


    def checkSelfIntersection(self):

        intersection1 = self.primary_segment1.checkSelfIntersection()       # [batchsize]
        intersection2 = self.primary_segment2.checkSelfIntersection()       # [batchsize]
        
        intersection = intersection1 | intersection2      # if either primary segment has self-intersection, the whole fuselage has self-intersection

        return intersection  # [batchsize]


    def evaluateConvexity(self):
        
        return self.primary_segment1.evaluateConvexity() + self.primary_segment2.evaluateConvexity()

    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):

        surface_area = torch.zeros(self.batch_size, device=self.primary_segment1.wingbase_xyz[0].device)
        volume = torch.zeros(self.batch_size, device=self.primary_segment1.wingbase_xyz[0].device)
        max_cross_section_area = torch.zeros(self.batch_size, device=self.primary_segment1.wingbase_xyz[0].device)

        for segment in [self.primary_segment1, self.primary_segment2]:
            segment_cross_section_area, segment_surface_area, segment_volume = segment.getCrossSectionSurfaceAreaVolumeTesselation(n_eval_points)
            surface_area += 2 * segment_surface_area
            volume += 2 * segment_volume
            max_cross_section_area = torch.maximum(max_cross_section_area, segment_cross_section_area)

        for segment in [self.bridge_segment, self.nose]:
            segment_surface_area, segment_volume = segment.getSurfaceAreaAndVolumeTesselation(n_eval_points)
            surface_area += 2 * segment_surface_area
            volume += 2 * segment_volume
        
        return max_cross_section_area, surface_area, volume

    def getFrontalArea(self, n_points=20):

        z_top_max_roof = torch.max(self.primary_segment1.upper_bezier_curve.P0[:, 2], self.primary_segment2.upper_bezier_curve.P0[:, 2])          # [batchsize]
        z_bottom_min_floor = torch.min(self.primary_segment1.lower_bezier_curve.P3[:, 2], self.primary_segment2.lower_bezier_curve.P3[:, 2])      # [batchsize]
        bb_top_max = torch.max(self.primary_segment1.boundingbox_curve.P0[:, 2], self.primary_segment2.boundingbox_curve.P0[:, 2])                # [batchsize]
        bb_bottom_min = torch.min(self.primary_segment1.boundingbox_curve.P1[:, 2], self.primary_segment2.boundingbox_curve.P1[:, 2])             # [batchsize]

        z_top_max = torch.max(z_top_max_roof, bb_top_max)            # [batchsize]
        z_bottom_min = torch.min(z_bottom_min_floor, bb_bottom_min)  # [batchsize]

        bb_beyond_bounds = torch.any(bb_top_max > z_top_max_roof) or torch.any(bb_bottom_min < z_bottom_min_floor)
        if bb_beyond_bounds:
            if not _warning_flags['bb_beyond_bounds_2']:
                warnings.warn("bb_top_max > z_top_max_roof or bb_bottom_min < z_bottom_min_floor --> Frontal Area Calculation might not be correct. Most likely convexity bad (BB edge beyond Roof/Floor)")
                _warning_flags['bb_beyond_bounds_2'] = True
        
        # equally spaced z-coordinates from lowest to highest point of fuselage frontal view
        w   = torch.linspace(0, 1, n_points, device=self.primary_segment1.wingbase_xyz[0].device).unsqueeze(0)     # [1, n_points]
        z_e = z_bottom_min.unsqueeze(1) * (1 - w) + z_top_max.unsqueeze(1) * w                                     # [batchsize, n_points]

        # get outer y-coordinates for each primary segment
        y_e_1 = self.primary_segment1.getEquallySpaceYPoints(z_e)     # [batchsize, n_points]
        y_e_2 = self.primary_segment2.getEquallySpaceYPoints(z_e)     # [batchsize, n_points]

        assert y_e_1.shape == y_e_2.shape == z_e.shape  
        y_outer = torch.max(y_e_1, y_e_2)                  # [batchsize, n_points] --> outer y-coordinates (frontal view)

        if not bb_beyond_bounds:    # if bb_beyond_bounds true, there will have been a warning and we want to continue with defunct fuselages in early training
            if torch.any(y_outer[:, 0] != 0) or torch.any(y_outer[:, -1] != 0):
                if not _warning_flags['first_last_points_not_zero']:
                    warnings.warn("first and last points must be 0 for real frontal area y_outer computation. If error persists in late training, check if convexity is bad.")
                    _warning_flags['first_last_points_not_zero'] = True

        assert y_outer.shape == z_e.shape, "y_outer and z_e must have the same shape"

        # compute frontal area:
        dz = z_e[:, 1:] - z_e[:, :-1]                              # [batchsize, n_points-1] --> height of each "slice"
        y_avg = (y_outer[:, 1:] + y_outer[:, :-1]) / 2             # [batchsize, n_points-1] --> average y (width) of each "slice"
        frontal_area = 2 * torch.sum(dz * y_avg, dim=1)            # [batchsize] --> * 2 because of symmetry on xz-plane

        if torch.any(torch.isnan(frontal_area)):
            bad_indices = torch.where(torch.isnan(frontal_area))[0]
            raise ValueError(f"frontal_area has nan values at indices: {bad_indices.tolist()}")
        
        if torch.any(frontal_area <= 0):
            bad_indices = torch.where(frontal_area <= 0)[0]
            bad_values = frontal_area[bad_indices]
            if not _warning_flags['frontal_area_negative']:
                warnings.warn(f"frontal_area <= 0 at indices {bad_indices.tolist()}, values: {bad_values.tolist()}")
                _warning_flags['frontal_area_negative'] = True
            frontal_area = torch.where(frontal_area <= 0, torch.ones_like(frontal_area) * 1e-3, frontal_area)
        
        return frontal_area      # [batchsize]

    def getDrag(self, rho, mu, V, A_frontal_max, S_wet):

        # overall length of fuselage
        L = (self.nose.x_tip - self.primary_segment2.wingbase_xyz[0]) + self.primary_segment2.boundingbox_dimensions[1] / 2        # Overall fuselage length
        

        if torch.any(L <= 0):
            if not _warning_flags['L_negative']:
                warnings.warn("L <= 0")
                _warning_flags['L_negative'] = True
            L = torch.where(L <= 0, torch.ones_like(L) * 1e-1, L)      # clamp to 10cm at least to avoid breakdown of drag calculation
        
        # Reynolds number
        Re = rho * V * L / mu

        # skin friction
        Cf = torch.where(
            Re < 5e5,
            1.328 / torch.sqrt(Re + 1e-6),                                    # Fully laminar flat-plate (Blasius Solution)
            0.455 / (torch.log10(Re) ** 2.58)                          # Fully turbulent flat-plate (Prandtl-Schlichting)
        )

        d_equiv = torch.sqrt(4 * A_frontal_max / torch.pi + 1e-6)
        FR = L/d_equiv

        FF = 1 + 1.5 / (FR ** 1.5) + 7 / (FR ** 3)        # hoerner

        # Frontal Area  (use A_frontal_max as ~ frontal area --> S_ref = A_frontal_max. 
        # This is a simplification since A_frontal max is simply the max primary segement cross section area, ignores nose + bridge segments)
        S_ref = A_frontal_max

        # Overall drag coefficient
        CD0_fus = Cf * FF * (S_wet / S_ref)

        D_n = S_wet * CD0_fus    # normalized drag
        D_n = S_ref * CD0_fus    # m2
        
        D = 0.5 * rho * V**2 * D_n

        return D, D_n, CD0_fus, S_wet, S_ref
    

    def checkIfInsideSurface(self, points, n_eval_points=10):

        # make sure points is a torch tensor batch_size x n_points x 3. Contrary to non-batch version, here we allow to check mutliple points at once!
        assert points.ndim == 3 and points.shape[0] == self.batch_size and points.shape[2] == 3, f"Points must be a torch tensor with shape batch_size x n_points x 3, not {points.shape}"
        
        n_points = points.shape[1]
        
        # Initialize result tensor to store signed distances for all points
        result = torch.zeros((self.batch_size, n_points), device=self.primary_segment1.wingbase_xyz[0].device)
        
        # Get x coordinates of all primary segments and nose for comparison
        ps1_x = self.primary_segment1.wingbase_xyz[0]  # [batch_size]
        ps2_x = self.primary_segment2.wingbase_xyz[0]  # [batch_size]
        ps1_bb_half = self.primary_segment1.boundingbox_dimensions[1] / 2  # [batch_size]
        ps2_bb_half = self.primary_segment2.boundingbox_dimensions[1] / 2  # [batch_size]
        nose_x_tip = self.nose.x_tip  # [batch_size]
        
        # Extract x-coordinates from points for comparison
        points_x = points[:, :, 0]  # [batch_size, n_points]
        
        # Case 1: Points in primary segment 1
        ps1_min_x = ps1_x - ps1_bb_half  # [batch_size]
        ps1_max_x = ps1_x + ps1_bb_half  # [batch_size]
        
        # Create masks for each segment - True where point belongs to that segment
        # Reshape for broadcasting: [batch_size, 1] to compare with [batch_size, n_points]
        ps1_min_x = ps1_min_x.unsqueeze(1)  # [batch_size, 1]
        ps1_max_x = ps1_max_x.unsqueeze(1)  # [batch_size, 1]
        mask_ps1 = (points_x >= ps1_min_x) & (points_x <= ps1_max_x)
        
        # Case 2: Points in primary segment 2
        ps2_min_x = ps2_x - ps2_bb_half  # [batch_size]
        ps2_max_x = ps2_x + ps2_bb_half  # [batch_size]
        ps2_min_x = ps2_min_x.unsqueeze(1)  # [batch_size, 1]
        ps2_max_x = ps2_max_x.unsqueeze(1)  # [batch_size, 1]
        mask_ps2 = (points_x >= ps2_min_x) & (points_x <= ps2_max_x)
        
        # Case 3 & 4: Points in bridge segment
        # Check if segment 2 is in front of segment 1 or vice versa
        seg2_in_front = ps1_x < ps2_x  # [batch_size]
        
        # Bridge segment x ranges depend on which segment is in front
        bridge_min_x_front = (ps1_x + ps1_bb_half).unsqueeze(1)  # [batch_size, 1]
        bridge_max_x_front = (ps2_x - ps2_bb_half).unsqueeze(1)  # [batch_size, 1]
        bridge_min_x_back = (ps2_x + ps2_bb_half).unsqueeze(1)   # [batch_size, 1]
        bridge_max_x_back = (ps1_x - ps1_bb_half).unsqueeze(1)   # [batch_size, 1]
        
        # Create separate masks for each bridge configuration
        mask_bridge_front = ((points_x >= bridge_min_x_front) & 
                            (points_x <= bridge_max_x_front))
        mask_bridge_back = ((points_x >= bridge_min_x_back) & 
                           (points_x <= bridge_max_x_back))
        
        # Combine with condition on which segment is in front
        seg2_in_front = seg2_in_front.unsqueeze(1)  # [batch_size, 1]
        mask_bridge = (mask_bridge_front & seg2_in_front) | (mask_bridge_back & ~seg2_in_front)
        
        # Case 5 & 6: Points in nose
        nose_dir = self.nose.dir  # [batch_size]
        
        # For positive nose direction
        nose_min_x_pos = (ps1_x + ps1_bb_half).unsqueeze(1)  # [batch_size, 1]
        nose_max_x_pos = nose_x_tip.unsqueeze(1)  # [batch_size, 1]
        
        # For negative nose direction
        nose_min_x_neg = nose_x_tip.unsqueeze(1)  # [batch_size, 1]
        nose_max_x_neg = (ps1_x - ps1_bb_half).unsqueeze(1)  # [batch_size, 1]
        
        # nose_dir is +1 or -1
        nose_dir_pos = (nose_dir > 0).unsqueeze(1)  # [batch_size, 1]
        
        # Create masks for each nose configuration
        mask_nose_pos = ((points_x >= nose_min_x_pos) & 
                         (points_x < nose_max_x_pos))
        mask_nose_neg = ((points_x > nose_min_x_neg) & 
                         (points_x <= nose_max_x_neg))
        
        # Combine with condition on nose direction
        mask_nose = (mask_nose_pos & nose_dir_pos) | (mask_nose_neg & ~nose_dir_pos)
        
        # Case 7 & 8: Points in front of nose
        mask_front_pos = (points_x >= nose_max_x_pos) & nose_dir_pos
        mask_front_neg = (points_x <= nose_min_x_neg) & ~nose_dir_pos
        mask_front = mask_front_pos | mask_front_neg
        
        # Case 9: Everything else (points behind tail or outside any segment)
        mask_other = ~(mask_ps1 | mask_ps2 | mask_bridge | mask_nose | mask_front)
        
        # For primary segment 1 points
        if torch.any(mask_ps1):
            ps1_distances = self.primary_segment1.checkIfInsideSurface(points, n_eval_points=n_eval_points)
            result = torch.where(mask_ps1, ps1_distances, result)
        
        # For primary segment 2 points
        if torch.any(mask_ps2):
            ps2_distances = self.primary_segment2.checkIfInsideSurface(points, n_eval_points=n_eval_points)
            result = torch.where(mask_ps2, ps2_distances, result)
        
        # For bridge segment points
        if torch.any(mask_bridge):
            bridge_distances = self.bridge_segment.checkIfInsideSurface(points, n_eval_points=n_eval_points)
            result = torch.where(mask_bridge, bridge_distances, result)
        
        # Case 5 & 6: Points in nose
        if torch.any(mask_nose):
            nose_distances = self.nose.checkIfInsideSurface(points, n_eval_points=n_eval_points)
            nose_distances = torch.clamp(nose_distances, max=10)
            result = torch.where(mask_nose, nose_distances, result)

        # Case 7 & 8: Points in front of nose
        if torch.any(mask_front):
            # make a copy and shift x to 1e-3 behind (or ahead) of tip
            nose_check = points.clone()
            # x_plane = x_tip - dir*1e-3
            x_plane = nose_x_tip.unsqueeze(1) - nose_dir.unsqueeze(1) * 1e-3  # [B,1]
            nose_check[:, :, 0] = x_plane  # broadcast to [B, N]
            dist1 = self.nose.checkIfInsideSurface(nose_check, n_eval_points=n_eval_points)
            dist1 = torch.clamp(dist1, max=10)
            dist2 = (points_x - nose_x_tip.unsqueeze(1))**2
            result = torch.where(mask_front, dist1 + dist2, result)

        # Case 9: Points behind tail
        if torch.any(mask_other):
            tail_check = points.clone()
            x_plane = ps2_x.unsqueeze(1) + 1e-3  # [B,1]
            tail_check[:, :, 0] = x_plane
            dist1 = self.primary_segment2.checkIfInsideSurface(tail_check, n_eval_points=n_eval_points)
            dist2 = (points_x - ps2_x.unsqueeze(1))**2
            result = torch.where(mask_other, dist1 + dist2, result)

        return result
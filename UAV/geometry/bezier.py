import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy.optimize import root
import torch
import warnings

# Warning flags to prevent repetitive warnings
_warning_flags = {
    'z_right_z_left_small': False
}

class BezierCurve:
    def __init__(self, type, points):

        self.type = type

        if self.type == 'linear':

            if len(points) != 2:
                raise ValueError("Linear Bezier curve requires exactly 2 control points")

            self.P0 = points[0]      # [3]
            self.P1 = points[1]      # [3]

        elif self.type == 'cubic':
            
            if len(points) != 4:
                raise ValueError("Cubic Bezier curve requires exactly 4 control points")

            self.P0 = points[0]      # [3]
            self.P1 = points[1]      # [3]
            self.P2 = points[2]      # [3]
            self.P3 = points[3]      # [3]

    def compute(self, t):

        if(self.type == 'linear'):
            return (1-t) * self.P0 + t * self.P1
        
        elif(self.type == 'cubic'):
            return (1-t)**3 * self.P0 + 3*(1-t)**2 * t * self.P1 + 3*(1-t) * t**2 * self.P2 + t**3 * self.P3

    def computeSignedCurvature(self, t):

        if self.type == 'linear':
            raise ValueError("Cannot check curvature change for linear Bezier curve")
        
        elif self.type == 'cubic':
            
            if(self.P0[0] != 0 or self.P1[0] != 0 or self.P2[0] != 0 or self.P3[0] != 0):
                raise ValueError("X-components of Bezier Curve must be 0 to evaluate 2D curvature")
                        
            # 1st derivative
            B1 = 3 * ((1-t)**2 * (self.P1 - self.P0) + 2*t*(1-t) * (self.P2 - self.P1) + t**2 * (self.P3 - self.P2))

            # 2nd derivative
            B2 = 6 * ((1-t) * (self.P2 - 2*self.P1 + self.P0) + t * (self.P3 - 2*self.P2 + self.P1))

            # Evaluate Curvature in YZ plane
            
            cross = B1[1]*B2[2] - B1[2]*B2[1]
            norm_B1 = np.linalg.norm(B1)
            
            return cross / (norm_B1**3) if norm_B1 != 0 else np.inf
    
    def checkSelfIntersection(self, tol=1e-3):

        if self.type == 'linear':
            return False  # Linear curves can't self-intersect
        
        # Translate control points to make P0 the origin
        P1, P2, P3 = self.P1 - self.P0, self.P2 - self.P0, self.P3 - self.P0
        
        # coefficient matrix and RHS
        A = np.array([
            [-3*P1[0] + 3*P2[0] - P3[0], 6*P1[0] - 3*P2[0]],
            [-3*P1[1] + 3*P2[1] - P3[1], 6*P1[1] - 3*P2[1]],
            [-3*P1[2] + 3*P2[2] - P3[2], 6*P1[2] - 3*P2[2]]
        ])
        B = np.array([3*P1[0], 3*P1[1], 3*P1[2]])
        
        # Solve the linear system using least squares
        try:
            sol, residuals, rank, _ = np.linalg.lstsq(A, B, rcond=None)
        except np.linalg.LinAlgError:
            return False  # Numerical issues, assume no intersection
        
        # If the system is underdetermined or inconsistent, no self-intersection
        if rank < 2 or (residuals.size > 0 and residuals[0] > tol**2):
            return False
        
        # Extract solution components
        m1, m2 = sol
        
        # Calculate discriminant for quadratic equation
        D = 4*m1 - 3*m2*m2
        if D < 0:
            return False
        
        # Solve for intersection parameters
        sqrt_D = np.sqrt(D)
        xi1_a, xi1_b = (m2 + sqrt_D)/2, (m2 - sqrt_D)/2
        xi2_a, xi2_b = m2 - xi1_a, m2 - xi1_b
        
        # Check if any parameter pair is valid
        for xi1, xi2 in [(xi1_a, xi2_a), (xi1_b, xi2_b)]:
            if 0 <= xi1 <= 1 and 0 <= xi2 <= 1 and abs(xi1 - xi2) > tol:
                return True
        
        return False
    
    def checkSymmetryPlaneIntersectionFast(self, plane, offset=0):

        # Using quick convex hull check (cheap) --> only checks if P0/P1/P2/P3 bezier points cross the symmetry plane

        # Which axis to check given symmetry plane
        j = {'xz': 1, 'yz': 0, 'xy': 2}[plane]  
        
        if self.type == 'linear':
            if(self.P0[j] <= offset and self.P1[j] <= offset):
                return False
            if(self.P0[j] >= offset and self.P1[j] >= offset):
                return False

        if self.type == 'cubic':
            if(self.P0[j] <= offset and self.P1[j] <= offset and self.P2[j] <= offset and self.P3[j] <= offset):
                return False
            if(self.P0[j] >= offset and self.P1[j] >= offset and self.P2[j] >= offset and self.P3[j] >= offset):
                return False

        return True
    
    def getArchLengthAndAreaOverSymmetryPlaneTesselation(self, n_eval_points=10):

        # using tesselation (line segments) to approximate the arch length
        length = 0     # length of curve
        area = 0       # area over symmetry plane
        u_values = np.linspace(0, 1, n_eval_points)

        for i in range(n_eval_points - 1):
            A = self.compute(u_values[i])
            B = self.compute(u_values[i+1])
            length += np.linalg.norm(B-A)
            area += np.abs(B[2] - A[2]) * np.abs(A[1] + B[1]) / 2     # A = dz * y_avg

        return length, area
    
    def getEquallySpacedYLocs(self, z_e, res = 50):

        # input: z_e: [n_points], equally spaced z-coordinates, strictly increasing
        # output: y_e: [n_points], y-coordinates along bezier curve for z_e
        # attention: res should be somewhat larger than n_points = len(z_e), otherwise the interpolation will be bad

        u_values = np.linspace(0, 1, res)
        z_compute = np.zeros(res)
        y_compute = np.zeros(res)

        for i in range(res):
            comp = self.compute(u_values[i])
            y_compute[i] = comp[1]
            z_compute[i] = comp[2]

        # sort z_compute and y_compute by z_compute (ascending)
        sort_indices = np.argsort(z_compute)
        z_compute = z_compute[sort_indices]
        y_compute = y_compute[sort_indices]

        y_e = np.interp(z_e, z_compute, y_compute)

        for i in range(len(z_e)):
            if z_e[i] < z_compute[0] or z_e[i] > z_compute[-1]:
                y_e[i] = 0

        return y_e

    
    def computeIntersectionPoint(self, origin, point):

        if self.type == 'cubic':
            a = -self.P0 + 3*self.P1 - 3*self.P2 + self.P3
            b =  3*self.P0 - 6*self.P1 + 3*self.P2
            c = -3*self.P0 + 3*self.P1
            d =  self.P0 - origin
            e =  origin - point                                   # ray-direction term

            # rearange system to eliminate k (ray variable)
            A = e[2]*a[1] - e[1]*a[2]
            B = e[2]*b[1] - e[1]*b[2]
            C = e[2]*c[1] - e[1]*c[2]
            D = e[2]*d[1] - e[1]*d[2]

            # solve A t^3 + B t^2 + C t + D = 0 and sort for real + valid (meaning: in [0,1]) roots            
            u_roots = np.roots([A, B, C, D])
            mask_real = np.isreal(u_roots)
            u_sols   = u_roots[mask_real].real
            mask_valid = (0 <= u_sols) & (u_sols <= 1)
            u_sol = u_sols[mask_valid]
            return u_sol
        
        if self.type == 'linear':
            A = np.column_stack((self.P1[1:] - self.P0[1:], - (point[1:] - origin[1:])))
            b = origin[1:] - self.P0[1:]
            [u_sol, k_inv] = np.linalg.solve(A, b)
            return u_sol

    def checkIfInsideCurve(self, origin, point, eps=1e-3):
        # using ray casting algorithm to check if a point is inside the curve
        # f = self.compute(t) - ray_direction * k - origin. if this is = 0, then the ray intersects the bezier curve
        
        point[1] = np.abs(point[1]) + 1e-6                                 # needed for correct comparison --> bezier curve always only defined for y > 0 aircraft half --> need to project point onto y > 0 if we're on the wrong side. eps for numerical stability
        
        u_sol = self.computeIntersectionPoint(origin, point)
        
        if u_sol.size > 0 and 0 <= u_sol <= 1: 
            if u_sol.size > 1: raise ValueError("Multiple intersection points found for single ray-curve intersection")

            k = np.linalg.norm(point[1:] - origin[1:]) / np.linalg.norm(self.compute(u_sol)[1:] - origin[1:])           # coordinate along ray where plane-ray intersection occurs. --> only compare yz plane coordinates, x does NOT matter!
            sd_raw = np.linalg.norm(point[1:] - origin[1:]) * (1 - 1/(k + 1e-6))                                        # actual distance from surface 

            if np.all(np.abs(1/k * (point[1:] - origin[1:]) + origin[1:] - self.compute(u_sol)[1:]) < eps):             # ensures we have a valid intersection point and don't point away from surface: compare if scaled y- and z-coordinates match
                return True, sd_raw, u_sol, k
            else:
                return False, 0, 0, 0                                                                                   # patch found is not relevant --> wrong direction
        else:
            return False, 0, 0, 0                                                                                       # patch found is not relevant --> doesn't lie in path of ray between origin
        

# ---------------------------------------------------
#                Batch Bezier Curves
# ---------------------------------------------------

class BatchBezierCurve:
    def __init__(self, type, points):
        
        assert type in ['linear', 'cubic']
        self.type = type

        self.batch_size = points[0].shape[0]

        if self.type == 'linear':
            self.P0 = points[0]        # torch tensor of shape [batchsize, 3]
            self.P1 = points[1]        # torch tensor of shape [batchsize, 3]
        
        elif self.type == 'cubic':
            self.P0 = points[0]        # torch tensor of shape [batchsize, 3]
            self.P1 = points[1]        # torch tensor of shape [batchsize, 3]
            self.P2 = points[2]        # torch tensor of shape [batchsize, 3]
            self.P3 = points[3]        # torch tensor of shape [batchsize, 3]

    def compute(self, t):

        assert t.shape == (self.batch_size, 1), "t for computation of batch Bezier curve must be batch size x scalar"            

        if(self.type == 'linear'):
            return (1-t) * self.P0 + t * self.P1
        
        elif(self.type == 'cubic'):
            return (1-t)**3 * self.P0 + 3*(1-t)**2 * t * self.P1 + 3*(1-t) * t**2 * self.P2 + t**3 * self.P3    # [batchsize, 3]
        
    
    def computeSignedCurvature(self, t):

        # t must be a tensor of [batchsize, n_compute_points]  
        assert isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[0] == self.batch_size, f"t must be a torch tensor of shape [batchsize, n_compute_points], but is type {type(t)} of shape {t.shape}"

        if self.type == 'linear':
            raise ValueError("Cannot check curvature change for linear Bezier curve")
        
        elif self.type == 'cubic':
            
            if not torch.all(self.P0[:, 0] == 0) and not torch.all(self.P1[:, 0] == 0) and not torch.all(self.P2[:, 0] == 0) and not torch.all(self.P3[:, 0] == 0):
                raise ValueError("X-components of Bezier Curve must be 0 to evaluate 2D curvature")

            # Reshape t for broadcasting: [batchsize, n_points, 1]
            t = t.unsqueeze(-1)  # [batchsize, n_points, 1]
            
            # 1st derivative - compute for all points at once
            B1 = 3 * ((1-t)**2 * (self.P1.unsqueeze(1) - self.P0.unsqueeze(1)) + 
                      2*t*(1-t) * (self.P2.unsqueeze(1) - self.P1.unsqueeze(1)) + 
                      t**2 * (self.P3.unsqueeze(1) - self.P2.unsqueeze(1)))  # [batchsize, n_points, 3]

            # 2nd derivative - compute for all points at once
            B2 = 6 * ((1-t) * (self.P2.unsqueeze(1) - 2*self.P1.unsqueeze(1) + self.P0.unsqueeze(1)) + 
                      t * (self.P3.unsqueeze(1) - 2*self.P2.unsqueeze(1) + self.P1.unsqueeze(1)))  # [batchsize, n_points, 3]

            # Compute cross product for YZ plane
            cross = B1[..., 1]*B2[..., 2] - B1[..., 2]*B2[..., 1]  # [batchsize, n_points]
            norm_B1 = torch.norm(B1, dim=-1)  # [batchsize, n_points]

            # Compute curvature 
            curvature = torch.where(
                norm_B1 != 0,
                cross / ((norm_B1**3) + 1e-6),
                torch.full_like(cross, 1e6)
            )  
            
            return curvature       # [batchsize, n_points]

    def checkSelfIntersection(self, tol=1e-3):

        if self.type == 'linear':
            return torch.zeros(self.batch_size, dtype=torch.bool, device=self.P0.device)
        
        # Translate control points to make P0 the origin
        P1, P2, P3 = self.P1 - self.P0, self.P2 - self.P0, self.P3 - self.P0        # [batchsize, 3]
        
        # build per-batch A:[B,3,2] and B:[B,3,1]
        A = torch.stack([-3*P1 + 3*P2 - P3,
                        6*P1  - 3*P2], dim=-1)            # [batchsize, 3, 2]
        B = (3*P1).unsqueeze(-1)                          # [batchsize, 3, 1]

        # normal equations: (AᵀA) sol = AᵀB
        ATA = A.transpose(1,2) @ A                       # [batchsize, 2, 2]
        ATB = A.transpose(1,2) @ B                       # [batchsize, 2, 1]
        sol = torch.linalg.solve(ATA, ATB).squeeze(-1)    # [batchsize, 2]

        # residual squared
        R = B - (A @ sol.unsqueeze(-1))                   # [batchsize, 3, 1]
        res_sq = R.squeeze(-1).pow(2).sum(dim=1)          # [batchsize]

        m1, m2 = sol.unbind(dim=1)                       # each [batchsize]
        D = 4*m1 - 3*m2*m2                                # [batchsize]
        sqrt_D = torch.sqrt(torch.clamp(D, min=0.0))     # [batchsize]

        # two candidate intersections
        xi1 = torch.stack([(m2 +  sqrt_D)/2,
                        (m2 -  sqrt_D)/2], dim=1)     # [batchsize, 2]
        xi2 = torch.stack([(m2 -  sqrt_D)/2,
                        (m2 +  sqrt_D)/2], dim=1)     # [batchsize, 2]

        # test valid range and distinctness
        in01     = (xi1 >= 0) & (xi1 <= 1) & (xi2 >= 0) & (xi2 <= 1)   # [batchsize, 2]
        distinct = (xi1 - xi2).abs() > tol                             # [batchsize, 2]

        # final mask
        mask = (D >= 0) & (res_sq <= tol**2) & (in01 & distinct).any(dim=1)
        return mask
        

    def getArchLengthAndAreaOverSymmetryPlaneTesselation(self, n_eval_points=10):
        
        # using tesselation (line segments) to approximate the arch length
        u_values = torch.linspace(0, 1, n_eval_points, device=self.P0.device).unsqueeze(0).repeat(self.batch_size, 1)  # [batch_size, n_eval_points]

        # Vectorize point calculation using vmap
        def _compute(t):
            return self.compute(t)
        
        compute_vec = torch.vmap(_compute, in_dims=0)
        
        # Calculate all points at once - reshape t values to [n_points, batch_size, 1]
        t_values = u_values.transpose(0, 1).unsqueeze(-1)  # [n_eval_points, batch_size, 1]
        points = compute_vec(t_values)  # [n_eval_points, batch_size, 3]
        
        # --- ARCH LENGTH COMPUTATION --- #
        # Calculate differences between consecutive points
        points_diff = points[1:] - points[:-1]  # [n_eval_points-1, batch_size, 3]
        
        # Calculate segment sum of p2 norms of points diff
        length = points_diff.norm(dim=-1, p=2).sum(dim=0)

        # --- AREA OVER SYMMETRY PLANE COMPUTATION --- #
        # Extract consecutive points
        points_a = points[:-1]  # [n_eval_points-1, batch_size, 3]
        points_b = points[1:]   # [n_eval_points-1, batch_size, 3]
        
        # Calculate dz values (difference in z-coordinate)
        dz = torch.abs(points_b[:, :, 2] - points_a[:, :, 2])  # [n_eval_points-1, batch_size]
        
        # Calculate y_avg values (average of y-coordinates)
        y_avg = torch.abs(points_a[:, :, 1] + points_b[:, :, 1]) / 2  # [n_eval_points-1, batch_size]
        
        # Calculate area segments and sum them using einsum
        # 'ib,ib->b' means sum over dimension i for each batch element b
        area = torch.einsum('ib,ib->b', dz, y_avg)
        
        return length, area
    

    def getEquallySpacedYLocs(self, z_e, res = 50):

        # input: z_e: [batchsize, n_points], equally spaced z-coordinates, strictly increasing
        # output: y_e: [batchsize, n_points], y-coordinates along bezier curve for z_e

        # attention: res should be somewhat larger than n_points = z_e.shape[1], otherwise the interpolation will be bad

        u_values = torch.linspace(0, 1, res, device=self.P0.device).unsqueeze(0).repeat(self.batch_size, 1)     # [batch_size, res]

        # Vectorize point calculation using vmap
        def _compute(t):
            return self.compute(t)
        compute_vec = torch.vmap(_compute, in_dims=0)
        
        t_values = u_values.transpose(0, 1).unsqueeze(-1)       # [res, batch_size, 1]
        computed_points = compute_vec(t_values)                 # [res, batch_size, 3]
        
        y_c = (computed_points[:, :, 1]).T                         # [batch_size, res]
        z_c = (computed_points[:, :, 2]).T                         # [batch_size, res]

        assert y_c.shape == z_c.shape, "y_c and z_c must have the same shape"
        assert y_c.shape[0] == self.batch_size and y_c.shape[1] == res, "y_c and z_c must have shape [batch_size, res]"

        # sort z_c and y_c by z_c (ascending) for each batch element --> this is need for the interpolation to work correctly
        sort_indices = torch.argsort(z_c, dim=1)     # sort along res dimension
        z_c = torch.take_along_dim(z_c, sort_indices, dim=1)                     # [batch_size, res]   sorted along res dimension
        y_c = torch.take_along_dim(y_c, sort_indices, dim=1)                     # [batch_size, res]   sorted along res dimension

        y_e = torch.zeros((self.batch_size, z_e.shape[1]), device=self.P0.device)
        
        # Interpolate y_e from z_e, z_c, y_c
        idx = torch.searchsorted(z_c, z_e)              # [batchsize, n_points]

        left_idx = torch.clamp(idx - 1, min=0, max=res - 2)          # [batchsize, n_points]
        right_idx = torch.clamp(idx, min=1, max=res - 1)       # [batchsize, n_points]

        z_left = z_c.gather(dim=1, index=left_idx)      # [batchsize, n_points]
        y_left = y_c.gather(dim=1, index=left_idx)      # [batchsize, n_points]
        z_right = z_c.gather(dim=1, index=right_idx)    # [batchsize, n_points]
        y_right = y_c.gather(dim=1, index=right_idx)    # [batchsize, n_points]

        if not torch.all(z_right - z_left > 1e-12):
            if not _warning_flags['z_right_z_left_small']:
                warnings.warn(f"z_right - z_left smaller than 1e-12! Clamping for division. This might occur for perfectly horizontal curves. If problem persists, check if convexity is bad.")
                _warning_flags['z_right_z_left_small'] = True

        t   = (z_e - z_left) / torch.clamp(z_right - z_left, min=1e-12)       # [batchsize, n_points]
        y_e = torch.lerp(y_left, y_right, t)    # [batchsize, n_points]

        # Set y_e to 0 if t is outside [0,1]
        y_e = torch.where((t > 1) | (t < 0), torch.zeros_like(y_e), y_e)

        # Set y_e to 0 if z_e is outside the range of z_c
        mask_outside = (z_e < z_c[:, 0].unsqueeze(1)) | (z_e > z_c[:, -1].unsqueeze(1))
        y_e = torch.where(mask_outside, torch.zeros_like(y_e), y_e)

        assert y_e.shape == z_e.shape, "y_e and z_e must have the same shape"

        return y_e      # [batchsize, n_points]

    def computeIntersectionPoints(self, origins, points):
        
        # origins, points: [batch_size, n_points, 3]
        batch_size, n_points = origins.shape[0], origins.shape[1]

        # 1) compute intersection points for each point in batch
        u_sol = torch.zeros((batch_size, n_points), device=origins.device)
        t_sol = torch.zeros((batch_size, n_points), device=origins.device)


        for i in range(n_points):
            u_sol[:, i], t_sol[:, i] = self.computeIntersectionPoint(origins[:, i], points[:, i])


    def checkIfInsideCurve(self, origins, points, n_eval_points=10):
        
        batch_size, n_points, _ = points.shape
        n_seg = n_eval_points - 1

        
        assert origins.shape == points.shape, f"Origins and points shapes must match. Got {origins.shape} and {points.shape}."
        assert torch.allclose(origins[:, :, 0], points[:, :, 0], rtol=1e-5, atol=1e-6), "x-coordinates of origins and points must match"
        
        relevance = torch.zeros((batch_size, n_points), dtype=torch.bool, device=points.device)
        signed_dist = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        u_result = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        k_result = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)

        if n_eval_points < 2:
            raise ValueError("n_eval_points must be at least 2")

        # Project points to y > 0 for symmetry (add small epsilon for numerical stability)
        points_fixed = points.clone()
        points_fixed[:, :, 1] = torch.abs(points[:, :, 1]) + 1e-6
        
        # Compute ray directions
        a_all_points = points_fixed[:, :, 1:] - origins[:, :, 1:]    # [batch_size, n_points, 2]  y- and z-coordinates of ray directions
        
        # Generate evaluation points grid
        u_lin = torch.linspace(0, 1, n_eval_points, device=points.device, dtype=points.dtype).unsqueeze(0).repeat(batch_size, 1)
    
        surface_points = torch.zeros((batch_size, n_eval_points, 3), device=points.device, dtype=points.dtype)

        u_in = u_lin.unsqueeze(-1)  # [batch_size, n_seg, 1]

        # vmap over dim=1 (the line segments of the curve), keep batch dim=0
        compute_s = torch.vmap(self.compute, in_dims=1, out_dims=1)    
        surface_points = compute_s(u_in)                               # [batch_size, n_seg, 3]

        A = surface_points[:, :-1, 1:]
        B = surface_points[:, 1:, 1:]

        u_sol = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        t_sol = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        
        # slice to yz-plane
        orig = origins[...,1:]                   # [batch_size, n_points, 2]        
        A2   = A[:, :n_seg, :]                       # [batch_size, n_seg, 2]
        B2   = B[:, :n_seg, :]                       # [batch_size, n_seg, 2]

        # build all (segment x point) combos
        a2   = a_all_points.unsqueeze(1)                # [batch_size, 1, n_points, 2]
        c2   = (B2 - A2).unsqueeze(2)                   # [batch_size, n_seg, 1, 2]
        b    = orig.unsqueeze(1) - A2.unsqueeze(2)      # [batch_size, n_seg, n_points, 2]

        # compute nominator and denominator. this solves for u, after eliminating t from the system of lin. equations
        den = a2[...,1]*c2[...,0] - a2[...,0]*c2[...,1]       # [batch_size, n_seg, n_points]
        nom = a2[...,1]*b[...,0] - b[...,1]*a2[...,0]         # [batch_size, n_seg, n_points]
        
        valid_den_mask = den.abs() > 1e-6

        u_seg = - torch.ones_like(den)    # minus one by default
        u_seg[valid_den_mask] = nom[valid_den_mask] / den[valid_den_mask]

        mask_u = valid_den_mask & (u_seg >= 0) & (u_seg <= 1)

        if torch.any(a2[...,0] == 0): print("Warning: a2[...,0] is 0: division by 0 + eps")

        # t for each seg/pt
        t_ray = torch.where(
            mask_u,
            (c2[...,0]*u_seg - b[...,0]) / (a2[...,0] + 1e-6),
            torch.zeros_like(den)
        )
        mask   = mask_u & (t_ray > 0)

        # gather first valid intersection per ray->point
        first_i = mask.int().argmax(dim=1)                 # [batch_size, P]
        has_int = mask.any(dim=1)                          # [batch_size, P]
        u_sol   = (u_seg.gather(1, first_i.unsqueeze(1))[:,0] * has_int)
        t_sol   = (t_ray.gather(1, first_i.unsqueeze(1))[:,0] * has_int)

        # For each point, check if we found any valid intersection
        valid_t_mask = t_sol > 0  # [batch_size x n_points]
        relevance = valid_t_mask

        if torch.any(t_sol[valid_t_mask] == 0): print("Warning: t_sol is 0: division by 0 + eps")

        # Compute k = 1/t where t is valid
        k_result[valid_t_mask] = 1.0 / (t_sol[valid_t_mask] + 1e-6)

        # Compute signed distance. different method than in non-batched version to avoid re-computing intersection point from u, v. sorry for the inconsistency!!
        dist_P_O = torch.norm(points - origins, p=2, dim=-1)       # [batch_size, n_points]
        sd_raw = torch.zeros(batch_size, n_points, device=points.device, dtype=points.dtype)
        sd_raw[valid_t_mask] = dist_P_O[valid_t_mask] * (1 - t_sol[valid_t_mask])     

        # Store u values where we found valid intersections
        u_result[valid_t_mask] = u_sol[valid_t_mask]

        return relevance, sd_raw, u_result, k_result



# ---------------------------------------------------
#      Bicubic Bezier Surface for curvy surfaces
# ---------------------------------------------------


class BezierSurface:
    def __init__(self, type, points):

        self.type = type

        if self.type == 'bicubic':
            if not isinstance(points, (list, np.ndarray)) or (isinstance(points, np.ndarray) and points.shape != (4, 4, 3)):
                raise ValueError("Bicubic Bezier surface requires a 4x4 matrix of 3D control points")
            self.control_points = np.array(points)
        
        else:
            raise ValueError("Invalid Bezier surface type")
    

    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):
        volume = 0
        surface_area = 0

        u_values = np.linspace(0, 1, n_eval_points)
        v_values = np.linspace(0, 1, n_eval_points)
        
        for i in range(n_eval_points - 1):
            for j in range(n_eval_points - 1):
                A = self.compute(u_values[i], v_values[j])
                B = self.compute(u_values[i+1], v_values[j])
                C = self.compute(u_values[i], v_values[j+1])
                
                # --- Surface Area --- 
                surface_area += np.linalg.norm(np.cross(B-A, C-A))

                # --- Volume --- 
                area_vector = np.cross(C-A, B-A)

                # since stepping direction of u can change, the cross product vector can change sign --> take absolute value
                # we also need to project the area onto the xz-plane --> take y-component is like taking scalar product with [0,1,0]
                area_projection = np.abs(area_vector[1])

                # volume = projected area onto xz-plane * distance from xz-plane
                y_avg = np.abs(B[1] + C[1]) / 2      
                volume += y_avg * area_projection
    
        return surface_area, volume


    def checkIfInsideSurface(self, origin, point, n_eval_points=10, eps=1e-5):

        # using ray casting algorithm to check if a point is inside the curve
        # f = self.compute(u,v) - ray_direction * k - origin. if this is = 0, then the ray intersects the bezier curve

        point[1] = np.abs(point[1]) + 1e-6       # projecting onto y > 0, and adding small epsilon for numerical stability  

        
        D = point - origin     # ray direction

        u_values = np.linspace(0, 1, n_eval_points)
        v_values = np.linspace(0, 1, n_eval_points)

        for i in range(n_eval_points - 1):
            for j in range(n_eval_points - 1):
                A = self.compute(u_values[i], v_values[j])
                B = self.compute(u_values[i+1], v_values[j])
                C = self.compute(u_values[i], v_values[j+1])
                
                E1 = B - A            # patch edges
                E2 = C - A            # patch edges

                if np.allclose(A, B) or np.allclose(A, C) or np.allclose(B, C):
                    raise ValueError("Degenerate. A == B or A == C or B == C")

                P = np.cross(D, E2)
                det  = E1.dot(P)

                if abs(det) < eps:      # Degenerate case --> ray is parallel to patch, patch is degenerate (0 area), ...
                    continue
                
                inv = 1.0 / det
                T   = origin - A
                
                u = T.dot(P) * inv
                if not (0 <= u <= 1):
                    continue
                
                Q = np.cross(T, E1)
                v = D.dot(Q) * inv
                if not (0 <= v <= 1):
                    continue
                
                s = E2.dot(Q) * inv                 # this is our ray-parameter
                if s < 0:                           # check if ray intersect in wrong path directions
                    continue   
                
                k = 1.0 / s                         # since we're in u, v [0,1] and k > 0, we know we're inside the relevantpatch

                sd_raw = np.linalg.norm(point[1:] - origin[1:]) * (1 - s) 

                return True, sd_raw, u, v, k

        return False, 0, 0, 0, 0


    def compute(self, u, v):

        if self.type == 'bicubic':

            M = np.array([[-1,  3, -3, 1],
                          [ 3, -6,  3, 0],
                          [-3,  3,  0, 0],
                          [ 1,  0,  0, 0]])
            
            # Compute the basis functions
            u_vec = np.array([[u**3, u**2, u, 1]])
            v_vec = np.array([[v**3, v**2, v, 1]])

            # Compute the surface points for each coordinate x, y, z separately
            result = np.zeros(3)
            for i in range(3):  # For each coordinate (x, y, z)
                control_points_i = self.control_points[:, :, i]  # Extract 4x4 control points for this coordinate
                result[i] = u_vec @ M @ control_points_i @ M.T @ v_vec.T
            
            return result
        
        else:
            raise ValueError("Invalid Bezier surface type")



# ---------------------------------------------------
#           Batchable Bezier Surface
# ---------------------------------------------------

class BatchBezierSurface:
    def __init__(self, type, points):

        self.type = type
        self.batch_size = points.shape[0]

        if self.type == 'bicubic':
            if not isinstance(points, torch.Tensor) or len(points.shape) != 4 or points.shape[1:] != (4, 4, 3):
                raise ValueError("Bicubic Bezier surface requires a batch_size x 4 x 4 x 3 torch tensor of control points. Actual shape: ", points.shape)
            
            self.control_points = points

        else:
            raise ValueError("Invalid Bezier surface type")
        
    def compute(self, u, v):

        assert torch.is_tensor(u) and u.shape == (self.batch_size, 1), f"u not of valid format - must be tensor of batch_size x 1, not {u.shape}"
        assert torch.is_tensor(v) and v.shape == (self.batch_size, 1), f"v not of valid format - must be tensor of batch_size x 1, not {v.shape}"

        if self.type == 'bicubic':
            
            M = torch.tensor([[-1,  3, -3, 1],
                            [ 3, -6,  3, 0],
                            [-3,  3,  0, 0],
                            [ 1,  0,  0, 0]], 
                            device=self.control_points.device, 
                            dtype=self.control_points.dtype)        # make sure we don't mix int + float
            
            # Create batch versions of u and v basis vectors
            u_batch = torch.cat([u**3, u**2, u, torch.ones_like(u)], dim=1)  # [batch_size, 4]
            v_batch = torch.cat([v**3, v**2, v, torch.ones_like(v)], dim=1)  # [batch_size, 4]

            # 1) project u and v through M:
            uM = u_batch @ M               # (b, n)
            vM = v_batch @ M               # (b, n)

            # 2) collapse control_points to do a single bmm over j:
            b, j, k, d = self.control_points.shape
            cp_flat = self.control_points.view(b, j, k * d)        # (b, j, k*d)
            tmp     = torch.bmm(uM.unsqueeze(1), cp_flat)           # (b, 1, k*d)
            tmp     = tmp.view(b, k, d)                             # (b, k, d)

            # 3) final bmm over k:
            result  = torch.bmm(vM.unsqueeze(1), tmp).squeeze(1)     # (b, d)
                        
            return result
        
        else:
            raise ValueError("Invalid Bezier surface type")


    def checkIfInsideSurface(self, origins, points, n_eval_points=10, eps=1e-5):
        
        if not torch.is_tensor(origins):
            origins = torch.tensor(origins, device=self.control_points.device, dtype=self.control_points.dtype)
        if not torch.is_tensor(points):
            points = torch.tensor(points, device=self.control_points.device, dtype=self.control_points.dtype)
            
        batch_size, n_points, _ = points.shape
        
        assert origins.shape == points.shape, f"Origins and points shapes must match. Got {origins.shape} and {points.shape}."
        
        relevance = torch.zeros((batch_size, n_points), dtype=torch.bool, device=points.device)
        signed_dist = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        u_result = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        v_result = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)
        k_result = torch.zeros((batch_size, n_points), device=points.device, dtype=points.dtype)

        if n_eval_points < 2:
            raise ValueError("n_eval_points must be at least 2")

        # Project points to y > 0 for symmetry (add small epsilon for numerical stability)
        points_fixed = points.clone()
        points_fixed[:, :, 1] = torch.abs(points[:, :, 1]) + 1e-6
        
        # Compute ray directions
        D_rays = points_fixed - origins  # [batch_size, n_points, 3]
        
        # Generate evaluation points grid
        u_lin = torch.linspace(0, 1, n_eval_points, device=self.control_points.device, dtype=self.control_points.dtype)
        v_lin = torch.linspace(0, 1, n_eval_points, device=self.control_points.device, dtype=self.control_points.dtype)

        n_patches = (n_eval_points - 1)**2

        # Define a wrapper for self.compute to be used with vmap
        def _compute_wrapper(u_scalar, v_scalar):
            # u_scalar, v_scalar are 0-dim tensors from vmap
            u_batched = u_scalar.expand(self.batch_size, 1)
            v_batched = v_scalar.expand(self.batch_size, 1)
            return self.compute(u_batched, v_batched) # Output: [batch_size, 3]

        compute_grid = torch.vmap(torch.vmap(_compute_wrapper, in_dims=(0, None)), in_dims=(None, 0))
        
        u_coords_A = u_lin[:-1]  # [N_U_steps]
        v_coords_A = v_lin[:-1]  # [N_V_steps]
        u_coords_B = u_lin[1:]   # [N_U_steps]
        v_coords_C = v_lin[1:]   # [N_V_steps]

        # Compute all A, B, C vertices for all patches
        # Output shapes e.g. A_all_verts: [N_U_steps, N_V_steps, batch_size, 3]
        A_all_verts = compute_grid(u_coords_A, v_coords_A)
        B_all_verts = compute_grid(u_coords_B, v_coords_A) # B uses u[i+1], v[j]
        C_all_verts = compute_grid(u_coords_A, v_coords_C) # C uses u[i], v[j+1]

        # Permute and reshape to [batch_size, n_patches, 3]
        A_patches = A_all_verts.permute(2,0,1,3).reshape(batch_size, n_patches, 3)
        B_patches = B_all_verts.permute(2,0,1,3).reshape(batch_size, n_patches, 3)
        C_patches = C_all_verts.permute(2,0,1,3).reshape(batch_size, n_patches, 3)

        # Expand dimensions for broadcasting:
        # A_exp: [batch_size, 1 (for n_points), n_patches, 3]
        # D_rays_exp: [batch_size, n_points, 1 (for n_patches), 3]
        A_exp = A_patches.unsqueeze(1)
        B_exp = B_patches.unsqueeze(1)
        C_exp = C_patches.unsqueeze(1)
        
        origins_exp = origins.unsqueeze(2)
        D_rays_exp = D_rays.unsqueeze(2)

        # Compute patch edges
        E1 = B_exp - A_exp  # [batch_size, n_points, n_patches, 3]
        E2 = C_exp - A_exp  # [batch_size, n_points, n_patches, 3]
        
        # Möller-Trumbore intersection algorithm components
        P = torch.cross(D_rays_exp, E2, dim=-1)  # [batch_size, n_points, n_patches, 3]
        det = torch.sum(E1 * P, dim=-1)          # [batch_size, n_points, n_patches]
        
        valid_det_mask = torch.abs(det) >= eps     # [batch_size, n_points, n_patches]
        
        inv_det = torch.zeros_like(det)
        if torch.any(det[valid_det_mask] == 0): print("Warning: det is 0: division by 0 + eps")
        inv_det[valid_det_mask] = 1.0 / (det[valid_det_mask] + 1e-6)
        
        T = origins_exp - A_exp                     # [batch_size, n_points, n_patches, 3]
        u_patch_coords = torch.sum(T * P, dim=-1) * inv_det  # [batch_size, n_points, n_patches]
        
        valid_u_mask = (u_patch_coords >= 0) & (u_patch_coords <= 1) & valid_det_mask
        
        Q = torch.cross(T, E1, dim=-1)              # [batch_size, n_points, n_patches, 3]
        v_patch_coords = torch.sum(D_rays_exp * Q, dim=-1) * inv_det # [batch_size, n_points, n_patches]

        valid_uv_mask = (v_patch_coords >= 0) & (v_patch_coords <= 1) & valid_u_mask
        
        s_param = torch.sum(E2 * Q, dim=-1) * inv_det # [batch_size, n_points, n_patches]
        
        # This is the mask for valid hits on a specific patch for a specific ray
        current_hit_valid_s_mask = (s_param > 0) & valid_uv_mask 

        # Determine the first hit patch for each ray
        patch_indices_tensor = torch.arange(n_patches, device=points.device, dtype=points.dtype).reshape(1,1,n_patches)
        # Put non-hits at a large index
        masked_patch_indices = torch.where(current_hit_valid_s_mask, patch_indices_tensor, n_patches + 1) 
        first_hit_patch_idx, _ = torch.min(masked_patch_indices, dim=2) # [batch_size, n_points]
        
        # Update overall relevance: a point is relevant if it hit any patch
        relevance_updates = first_hit_patch_idx < n_patches 
        
        # Gather results for relevant points using the first_hit_patch_idx
        # Create a safe index for gather, using 0 for non-relevant points (won't be used anyway)
        safe_first_hit_patch_idx = torch.where(relevance_updates, first_hit_patch_idx, 0).unsqueeze(-1).to(torch.int64)

        # Gather u, v, s for the first hit patch
        u_gathered = torch.gather(u_patch_coords, 2, safe_first_hit_patch_idx).squeeze(-1)
        v_gathered = torch.gather(v_patch_coords, 2, safe_first_hit_patch_idx).squeeze(-1)
        s_gathered = torch.gather(s_param, 2, safe_first_hit_patch_idx).squeeze(-1)
        
        if torch.any(s_param[current_hit_valid_s_mask] == 0): print("Warning: s_param is 0: division by 0 + eps")
        
        k_values_all_patches = torch.zeros_like(s_param)
        k_values_all_patches[current_hit_valid_s_mask] = 1.0 / (s_param[current_hit_valid_s_mask] + 1e-6)
        k_gathered = torch.gather(k_values_all_patches, 2, safe_first_hit_patch_idx).squeeze(-1)

        # Compute signed distance. different method than in non-batched version to avoid re-computing intersection point from u, v. sorry for the inconsistency!!
        dist_P_O = torch.norm(points[:, :, 1:] - origins[:, :, 1:], p=2, dim=-1)                # [batch_size, n_points]
        sd_raw = torch.zeros(batch_size, n_points, device=points.device, dtype=points.dtype)    # [batch_size, n_points]
        sd_raw = dist_P_O * (1 - s_gathered)     

        # Update final result tensors only for relevant points
        relevance[relevance_updates] = True
        signed_dist[relevance_updates] = sd_raw[relevance_updates]
        u_result[relevance_updates] = u_gathered[relevance_updates]
        v_result[relevance_updates] = v_gathered[relevance_updates]
        k_result[relevance_updates] = k_gathered[relevance_updates]

        return relevance, sd_raw, u_result, v_result, k_result


    def getSurfaceAreaAndVolumeTesselation(self, n_eval_points=10):
                
        # using tesselation (quads) to approximate the surface area and volume
        
        # Tessellate the surface into a grid of quads
        u_values = torch.linspace(0, 1, n_eval_points, device=self.control_points.device).unsqueeze(0).repeat(self.batch_size, 1)  # [batch_size, n_eval_points]
        v_values = torch.linspace(0, 1, n_eval_points, device=self.control_points.device).unsqueeze(0).repeat(self.batch_size, 1)  # [batch_size, n_eval_points]
                
        # 1) wrap compute function to maintain interface
        def _compute(u, v):
            return self.compute(u, v)
        
        # 2) make a 2D-vmap: first over i, then over j
        compute_grid = torch.vmap(torch.vmap(_compute, in_dims=(0, 0)), in_dims=(0, 0))
        
        # 3) build each "corner" grid of u,v pairs of shape (n-1, n-1, batch, 1)
        u00 = u_values[:, :-1].T   # -> (n-1, batch)
        v00 = v_values[:, :-1].T
        u00 = u00[:, None, :, None]  # -> (n-1, 1, batch, 1)
        v00 = v00[None, :, :, None]  # -> (1, n-1, batch, 1)
        u00 = u00.expand(-1, n_eval_points-1, -1, -1)
        v00 = v00.expand(n_eval_points-1, -1, -1, -1)
        
        # 4) call the batched compute once for each corner
        A = compute_grid(u00, v00)  # -> (n-1, n-1, batch, 3)
        B = compute_grid(u_values[:, 1:].T[:, None, :, None].expand(n_eval_points-1, n_eval_points-1, -1, -1),
                        v00)
        C = compute_grid(u00,
                        v_values[:, 1:].T[None, :, :, None].expand(n_eval_points-1, n_eval_points-1, -1, -1))
        
        # 5) cross product and norm
        d1 = B - A                          # (n-1, n-1, batch, 3)
        d2 = C - A
        cross = torch.linalg.cross(d1, d2, dim=-1)   # (n-1, n-1, batch, 3)

        # -- Surface Computation -- 
        area_elements_abs = torch.linalg.norm(cross, dim=-1)     # (n-1, n-1, batch)

        # sum over i,j to get total area
        surface_area = area_elements_abs.sum(dim=(0, 1))     # (batch,)

        # -- Volume Computation -- 
        area_elements = torch.abs(cross[..., 1])     # (n-1, n-1, batch)
        avg_y = (B[..., 1] + C[..., 1]) / 2     # (n-1, n-1, batch)
        
        # sum over i,j to get total volume
        volume = (area_elements * torch.abs(avg_y)).sum(dim=(0, 1))     # (batch,)

        return surface_area, volume

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D
import torch

class BezWing:
    def __init__(self, xy_raw, alpha, chord, span, Cl):
        self.alpha = alpha            # mounting Angle of Attack in deg
        self.chord = chord            # chord length [m]
        self.span = span              # span length [m]

        self.Cl = Cl                                                        # 2D lift coefficient
        self.e = 0.8                                                             # Oswald efficiency factor                  
        self.CL = Cl / (1 + Cl/(np.pi * self.e * self.span/self.chord))          # 3D lift coefficient accounting for spanwise flow

        self.initializeScaleRotationCentering(xy_raw[:,0], xy_raw[:,1])
        self.getMinimalBoundingBoxDimensions()

    def initializeScaleRotationCentering(self, x_raw, y_raw):
        x_scaled = x_raw * self.chord      # scale x coordinates by chord length
        y_scaled = y_raw * self.chord      # scale y coordinates by chord length

        alpha_rad = np.radians(self.alpha)
        x_rotated = x_scaled * np.cos(alpha_rad) + y_scaled * np.sin(alpha_rad)     # rotate by angle of attack alpha
        y_rotated = -x_scaled * np.sin(alpha_rad) + y_scaled * np.cos(alpha_rad)    # rotate by angle of attack alpha

        # Center the Points such that the bounding box origin is at the center of the bounding box
        x_points = x_rotated - (np.max(x_rotated) + np.min(x_rotated)) / 2      # center x coordinates
        y_points = y_rotated - (np.max(y_rotated) + np.min(y_rotated)) / 2      # center y coordinates

        # Store in proper coordinate system (wing section in xy, but xz needed for aircraft class)
        self.x = -x_points
        self.z = y_points

    def getMinimalBoundingBoxDimensions(self):
        # Calculate height and width of bounding box considering rotation

        a = np.abs(np.max(self.z) - np.min(self.z))
        b = np.abs(np.max(self.x) - np.min(self.x))

        return a, b
    
    def getMinimumBoundingBoxPoints(self):
        
        # ------------------------------------------------------------  
        # returns array of 4 points, each with x, y, z coordinates for plotting
        # ------------------------------------------------------------
        
        a, b = self.getMinimalBoundingBoxDimensions()
        return np.array([[b/2, 0, a/2], [-b/2, 0, a/2], [b/2, 0, -a/2], [-b/2, 0, -a/2]])
    
    def getNormalizedLift(self):
        
        # returns L / (1/2 * rho * V^2)
        return self.CL * self.chord * self.span
    
    def getLifttoDragRatio(self):
        return np.pi * self.span / self.chord * self.e / self.Cl
    
    def getWingMass(self, V, rho):

        # V in m/s, rho in kg/m^3
        # returns mass of wing [kg]

        C_mw = 4 * 1e-4         # structural efficiency factor (higher = heavier)
        C_ar = 1                # extra weight penalty on high aspect ratio wings

        M_root = rho / 2 * V**2 * self.CL * self.chord * self.span**2         # Moment at wing root
        m_wing = C_mw * M_root / 9.81 + C_ar * self.span
        
        return m_wing

    def getWingPoints(self, res):

        # ------------------------------------------------------------  
        # returns meshgrid arrays for wing surface
        # ------------------------------------------------------------

        # Sample points based on resolution while preserving first and last three points (trailing edge)
        step = int(0.3 * np.floor(192/res))
        x_points = np.concatenate([
            self.x[:3],  # First three points
            self.x[3:-3:step],  # Middle points
            self.x[-3:]  # Last three points
        ])
        z_points = np.concatenate([
            self.z[:3],  # First three points
            self.z[3:-3:step],  # Middle points
            self.z[-3:]  # Last three points
        ])

        X, Y = np.meshgrid(x_points, np.linspace(0, self.span, res))
        Z    = np.tile(z_points, (res, 1))  

        return X, Y, Z

    def getWingSurfaces(self, wingbase_xyz, dihedral_angle, ax, figure_width, side='L', res=10, alpha=0.35):

        # Linewidth heuristic based on figure width
        linewidth = 0.015 * figure_width + 0.07 * np.sqrt(figure_width)

        # ---Create wing surface ---

        # Get wing points in unrotated, untranslated wing coordinates
        X, Y, Z = self.getWingPoints(res)
        
        # Create rotation matrix for dihedral
        dihedral_rad = np.radians(dihedral_angle)
        rotation_matrix = np.array([
            [1, 0, 0],
            [0, np.cos(dihedral_rad), -np.sin(dihedral_rad)],
            [0, np.sin(dihedral_rad), np.cos(dihedral_rad)]
        ])
        
        # Apply rotation to wing points
        X_rot = X * rotation_matrix[0,0] + Y * rotation_matrix[0,1] + Z * rotation_matrix[0,2]
        Y_rot = X * rotation_matrix[1,0] + Y * rotation_matrix[1,1] + Z * rotation_matrix[1,2]
        Z_rot = X * rotation_matrix[2,0] + Y * rotation_matrix[2,1] + Z * rotation_matrix[2,2]
        
        # Apply translation to wing points
        X_rot += wingbase_xyz[0]
        Y_rot += wingbase_xyz[1]
        Z_rot += wingbase_xyz[2]

        if(side == 'R'):
            Y_rot = -Y_rot
        
        surf_wing = ax.plot_surface(X_rot, Y_rot, Z_rot, color='grey', alpha=alpha, shade=False, edgecolor='none', linewidth=0, antialiased=True)
        
        # Add airfoil-shaped edges at ends
        lines = []
        lines.extend(ax.plot(X_rot[0, :], Y_rot[0, :], Z_rot[0, :], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X_rot[-1, :], Y_rot[-1, :], Z_rot[-1, :], color='black', linewidth=linewidth, alpha=1))
    
        # Add leading and trailing edges. Loops around --> leading edge is more or less in half of the chord length.
        lines.extend(ax.plot(X_rot[:, 0], Y_rot[:, 0], Z_rot[:, 0], color='black', linewidth=linewidth, alpha=1))
        lines.extend(ax.plot(X_rot[:, X_rot.shape[1]//2], Y_rot[:, X_rot.shape[1]//2], Z_rot[:, X_rot.shape[1]//2], color='black', linewidth=linewidth, alpha=1))

        for line in lines:
            line.set_clip_on(False)

        surf_wing.set_clip_on(False)
        
        return surf_wing, None
    

# ------------------------------------------------------------
# torch compatible batchable BezWing class
# ------------------------------------------------------------

class BatchBezWing:
    def __init__(self, xy_raw, alpha, chord, span, Cl, initialize):
        self.alpha = alpha            # mounting Angle of Attack in deg
        self.chord = chord            # chord length [m]
        self.span = span              # span length [m]

        self.Cl = Cl                                                        # 2D lift coefficient
        self.e = 0.8                                                             # Oswald efficiency factor                  
        self.CL = Cl / (1 + Cl/(torch.pi * self.e * self.span/self.chord))          # 3D lift coefficient accounting for spanwise flow

        if initialize:
            self.initializeScaleRotationCentering(xy_raw[...,0], xy_raw[...,1])
    
    def initializeScaleRotationCentering(self, x_raw, y_raw):
        # For batch operations:
        # x_raw, y_raw shape: [batch_size, n_points]
        # self.chord shape: [batch_size]

        assert x_raw.shape[0] == y_raw.shape[0] == self.chord.shape[0], "x_raw, y_raw, and self.chord must have the same batch size"

        chord_reshaped = self.chord.unsqueeze(-1)      # [batch_size, 1]

        x_scaled = x_raw * chord_reshaped              # [batch_size, n_points]
        y_scaled = y_raw * chord_reshaped              # [batch_size, n_points]

        alpha_rad = self.alpha * torch.pi / 180.0      # [batch_size]

        # Rotate coordinates
        x_rotated = x_scaled * torch.cos(alpha_rad) + y_scaled * torch.sin(alpha_rad)
        y_rotated = -x_scaled * torch.sin(alpha_rad) + y_scaled * torch.cos(alpha_rad)

        # for each batch, find the minimum point in x_rotated and y_rotated
        x_min = torch.min(x_rotated, dim=1, keepdim=True)[0]
        y_min = torch.min(y_rotated, dim=1, keepdim=True)[0]


        # for each batch, find the maximum point in x_rotated and y_rotated
        x_max = torch.max(x_rotated, dim=1, keepdim=True)[0]
        y_max = torch.max(y_rotated, dim=1, keepdim=True)[0]

        # Center the Points such that the bounding box origin is at the center of the bounding box
        x_points = x_rotated - (x_min + x_max) / 2
        y_points = y_rotated - (y_min + y_max) / 2

        # Store in proper coordinate system
        self.x = -x_points
        self.z = y_points

    def getMinimalBoundingBoxDimensions(self):
        
        # Handle batched inputs properly by computing min/max along points dimension (dim=1)
        a = torch.abs(torch.max(self.z, dim=1)[0] - torch.min(self.z, dim=1)[0])
        b = torch.abs(torch.max(self.x, dim=1)[0] - torch.min(self.x, dim=1)[0])
        return a, b

    def getNormalizedLift(self):
        # returns L / (1/2 * rho * V^2)
        return self.CL * self.chord * self.span
    
    def getLifttoDragRatio(self):
        return torch.pi * self.span / self.chord * self.e / self.Cl
    
    def getWingMass(self, V, rho):
        C_mw = 4 * 1e-4                     # structural efficiency factor for root moment (higher = heavier)
        C_ar = 1                            # extra weight penalty on high aspect ratio wings

        # Calculate wing mass
        M_root = rho / 2 * V**2 * self.CL * self.chord * self.span**2  # Moment at wing root
        m_wing = C_mw * M_root / 9.81 + C_ar * self.span           
        
        return m_wing
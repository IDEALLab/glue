
import numpy as np
import torch
class Mission():
    def __init__(self, V, alt):

        self.V = V                  # cruise velocity [m/s]
        self.alt = alt              # altitude [m]

    def getDensityViscositySpeedofSound(self):

        T = 288.15 - 0.0065 * self.alt                               # temperature [K]
        rho = 1.225 * (1 - 2.25577e-5 * self.alt) ** 4.25588         # density [kg/m^3]
        mu = 1.716e-5 * (1 + (288.15/T) ** 1.5 * (1 + 61.413e-6 * self.alt) / (288.15 + 45.79e-3 * self.alt))   # viscosity [kg/m/s]
        a = np.sqrt(1.4 * 287.058 * T)                               # speed of sound [m/s]

        return rho, mu, a
    
class BatchMission():

    def __init__(self, V, alt):

        self.V = V
        self.alt = alt

    def getDensityViscositySpeedofSound(self):

        T = 288.15 - 0.0065 * self.alt                               # temperature [K]
        rho = 1.225 * (1 - 2.25577e-5 * self.alt) ** 4.25588         # density [kg/m^3]
        mu = 1.716e-5 * (1 + (288.15/T) ** 1.5 * (1 + 61.413e-6 * self.alt) / (288.15 + 45.79e-3 * self.alt))   # viscosity [kg/m/s]
        a = torch.sqrt(1.4 * 287.058 * T)                               # speed of sound [m/s]

        return rho, mu, a

if False:
    mission = Mission(V=0, alt=0)
    print("\nrho, mu, a: ", mission.getDensityViscositySpeedofSound(), "\n")

    batch_mission = BatchMission(V=torch.tensor([0, 100, 200]), alt=torch.tensor([0, 10000, 20000]))
    print("\nrho, mu, a: ", batch_mission.getDensityViscositySpeedofSound(), "\n")


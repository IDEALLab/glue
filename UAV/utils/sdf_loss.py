import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


def sdf_loss(d: torch.Tensor, inside_margin: torch.Tensor = None, return_each_ray: bool = False):

    if inside_margin is None:
        inside_margin = torch.ones_like(d) * 0.02

    # d is a tensor of shape [batchsize, n_points*4], unit: meters
    # inside_margin is a tensor of shape [batchsize], unit: meters

    # inside margin computes a shifted relu. if inside surface by inside margin, the relu is 0, otherwise it is positive
    relu = torch.relu(d + inside_margin.unsqueeze(1))
    sdf_each_ray = 1/2 * F.huber_loss(relu, torch.zeros_like(relu), delta=0.2, reduction='none')   # [batchsize, n_points*4]       

    sdf_loss_per_batch = sdf_each_ray.mean(dim=1)   # [batchsize]

    if return_each_ray:
        return sdf_loss_per_batch, sdf_each_ray
    else:
        return sdf_loss_per_batch


# Variant for non-batched bezier curve + bicubic bezier surface classes

def sdf_loss_np(d, inside_margin=0.02):
    # Non-batched version of sdf_loss for single aircraft.
    
    # Args:
    # d: numpy array or float of signed distances
    # inside_margin: scalar margin value (default 0.02)
    
    # Returns: scalar loss value

    if isinstance(d, np.ndarray):
        d_tensor = torch.from_numpy(d).unsqueeze(0)  # [1, n_points]
    elif isinstance(d, (np.float32, np.float64)):
        d_tensor = torch.tensor([d]).unsqueeze(0)  # [1, 1]
    else:
        raise ValueError("d must be a numpy array or a float")
    
    # Create inside_margin as [batchsize] tensor (single value for the batch)
    inside_margin_tensor = torch.tensor([inside_margin])
    
    return sdf_loss(d_tensor, inside_margin_tensor).item()


if __name__ == "__main__":
 
    if True:    
        d = torch.arange(-0.1, 0.2, 0.001).unsqueeze(0)
        sdf_loss_per_batch, sdf_each_ray = sdf_loss(d, return_each_ray=True)
        x = d[0].detach().cpu().numpy().reshape(-1)
        y = sdf_each_ray[0].detach().cpu().numpy().reshape(-1)
        plt.plot(x, y)
        plt.show()
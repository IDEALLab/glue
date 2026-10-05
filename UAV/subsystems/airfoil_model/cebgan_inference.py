import torch
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from .models.cgans import AirfoilAoAGenerator
from .utils.shape_plot import plot_samples, plot_grid, plot_comparision
from .utils.dataloader import NoiseGenerator
import json

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

def load_generator(gen_cfg, script_dir, checkpoint, device='cpu'):
    # old checkpoint pickles import 'models'/'utils' as top-level
    script_dir_abs = os.path.abspath(script_dir)
    added_to_path = False
    if script_dir_abs not in sys.path:
        sys.path.insert(0, script_dir_abs)
        added_to_path = True
    
    try:
        ckp = torch.load(os.path.join(script_dir, checkpoint), map_location=device, weights_only=False)
    finally:
        if added_to_path and script_dir_abs in sys.path:
            sys.path.remove(script_dir_abs)
    
    generator = AirfoilAoAGenerator(**gen_cfg).to(device)
    generator.load_state_dict(ckp['generator'])
    generator.eval()
    return generator

def read_configs(name, base_dir="./"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'configs', f"{name}.json")
    
    with open(config_path) as f:
        configs = json.load(f)
        dis_cfg = configs['dis']
        gen_cfg = configs['gen']
        egan_cfg = configs['egan']
        cz = configs['cz']
        noise_type = configs['noise_type']
    return dis_cfg, gen_cfg, egan_cfg, cz, noise_type


def initialize_cebgan_generator():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    _, gen_cfg, _, cz, _ = read_configs('cebgan')

    # normalization from the raw data
    data_dir = os.path.join(script_dir, 'data')  
    inp_paras = np.load(os.path.join(data_dir, 'inp_paras_995.npy'))

    data_mean = inp_paras.mean(0)
    data_std = inp_paras.std(0)

    generator = load_generator(gen_cfg, script_dir, 'cebgan.tar', device=device)

    return generator, data_mean, data_std, cz

def initialize_cebgan_batch_generator():
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    _, gen_cfg, _, cz, _ = read_configs('cebgan')

    data_dir = os.path.join(script_dir, 'data')  
    inp_paras = np.load(os.path.join(data_dir, 'inp_paras_995.npy'))

    data_mean = torch.tensor(inp_paras.mean(0), dtype=torch.float, device=device)
    data_std = torch.tensor(inp_paras.std(0), dtype=torch.float, device=device)

    generator = load_generator(gen_cfg, script_dir, 'cebgan.tar', device=device)

    return generator, data_mean, data_std, cz


def perform_cebgan_inference(generator, data_mean, data_std, cz, Ma, Re, Cl, noise_type):
    """Single (Ma, Re, Cl) as floats. Returns numpy airfoil points (1, n_pts, 2) and aoa (1, 1)."""
    
    if not isinstance(Ma, float) or not isinstance(Re, float) or not isinstance(Cl, float):
        raise ValueError("Ma, Re, and Cl must be floats!")
    
    input = np.array([[Ma, Re, Cl]])

    input_normalized = (input - data_mean) / data_std
    input_tensor = torch.tensor(input_normalized, dtype=torch.float, device=device)

    if noise_type == 'gaussian':
        noise_tensor = torch.randn([1, cz[0]], device=device, dtype=torch.float)
    elif noise_type == 'uniform':
        noise_tensor = torch.rand([1, cz[0]], device=device, dtype=torch.float)
    elif noise_type == 'none':
        noise_tensor = torch.zeros([1, cz[0]], device=device, dtype=torch.float)
    else:
        raise ValueError(f"Invalid noise type: {noise_type}")


    pred = generator(noise_tensor, input_tensor)[0]


    airfoil_points = pred[0].cpu().detach().numpy().transpose(0, 2, 1)
    aoas = pred[1].cpu().detach().numpy()

    return airfoil_points, aoas

def perform_cebgan_batch_inference(generator, data_mean, data_std, cz, Ma, Re, Cl, noise_type, enable_grad=True):
    """Batched version, Ma/Re/Cl are (N,) tensors. Returns airfoil points (N, n_pts, 2) and aoas (N, 1)."""
    
    if not isinstance(Ma, torch.Tensor):
        raise ValueError("Ma must be a tensor")
    if not isinstance(Re, torch.Tensor):
        raise ValueError("Re must be a tensor")
    if not isinstance(Cl, torch.Tensor):
        raise ValueError("Cl must be a tensor")
    
    batch_size = Ma.shape[0]

    # (N, 3)
    input_data = torch.stack([Ma.unsqueeze(1), Re.unsqueeze(1), Cl.unsqueeze(1)], dim=1).squeeze(2)
    
    input_normalized = (input_data - data_mean) / data_std

    expected_device = data_mean.device 

    if noise_type == 'gaussian':
        noise_tensor = torch.randn([batch_size, cz[0]], device=expected_device, dtype=torch.float)
    elif noise_type == 'uniform':
        noise_tensor = torch.rand([batch_size, cz[0]], device=expected_device, dtype=torch.float)
    elif noise_type == 'none':
        noise_tensor = torch.zeros([batch_size, cz[0]], device=expected_device, dtype=torch.float)
    else:
        raise ValueError(f"Invalid noise type: {noise_type}")

    with torch.set_grad_enabled(enable_grad):
        pred = generator(noise_tensor, input_normalized)[0] 

    # -> (N, n_pts, 2)
    airfoil_points = pred[0].squeeze(1).permute(0, 2, 1)
    aoas = pred[1]

    return airfoil_points, aoas



# quick test of the batch version

if __name__ == '__main__':

    if True:
        generator, data_mean_t, data_std_t, cz = initialize_cebgan_batch_generator()

        Ma_batch_t = torch.tensor([0.2, 0.3], dtype=torch.float, device=device)
        Re_batch_t = torch.tensor([2e7, 3e7], dtype=torch.float, device=device)
        Cl_batch_t = torch.tensor([0.8, 0.9], dtype=torch.float, device=device)

        noise_type = 'none'

        print("no grad")
        airfoil_points_no_grad, aoas_no_grad = perform_cebgan_batch_inference(
            generator, data_mean_t, data_std_t, cz, Ma_batch_t, Re_batch_t, Cl_batch_t, noise_type, enable_grad=False
        )
        print("Output airfoil tensor shape (no grad): ", airfoil_points_no_grad.shape)
        print("Output AoA tensor shape (no grad): ", aoas_no_grad.shape)
        print(f"Requires Grad (Airfoils): {airfoil_points_no_grad.requires_grad}")
        print(f"Requires Grad (AoAs): {aoas_no_grad.requires_grad}")
        
        print("\nwith grad")
        Ma_batch_t.requires_grad_(True)
        Re_batch_t.requires_grad_(True)
        Cl_batch_t.requires_grad_(True)
        
        airfoil_points_grad, aoas_grad = perform_cebgan_batch_inference(
            generator, data_mean_t, data_std_t, cz, Ma_batch_t, Re_batch_t, Cl_batch_t, noise_type, enable_grad=True
        )
        print("Output airfoil tensor shape (grad): ", airfoil_points_grad.shape)
        print("Output AoA tensor shape (grad): ", aoas_grad.shape)
        print(f"Requires Grad (Airfoils): {airfoil_points_grad.requires_grad}")
        print(f"Requires Grad (AoAs): {aoas_grad.requires_grad}")

        if airfoil_points_grad.requires_grad:
            print("\nbackprop test")
            dummy_loss = airfoil_points_grad[:, :, 0].sum()
            print(f"Dummy Loss: {dummy_loss.item()}")
            dummy_loss.backward()
            print(f"Gradient of loss w.r.t. Cl_batch_t: {Cl_batch_t.grad}")
            generator.zero_grad()
            if Ma_batch_t.grad is not None: Ma_batch_t.grad.zero_()
            if Re_batch_t.grad is not None: Re_batch_t.grad.zero_()
            if Cl_batch_t.grad is not None: Cl_batch_t.grad.zero_()



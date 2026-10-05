import torch
from .set_seed import set_seed

# ---------------------------------------------------------------
#                   Latin Hypercube Sampling
#
#   __init__: Divides n-dim space into rectangular sub-cells 
#
#   getSample: Samples points with torch.rand() within each cell
#
#   Disadvantage: batchsize must be integer^dim, where dim = dim(z_J) for joint model training
#   --> This limits the choice of batchsizes quite a bit!
# 
# ---------------------------------------------------------------


class LatinHypercubeSampler:

    def __init__(self, batchsize, dim, borders, device='cpu'):

        assert borders.shape[0] == dim, "borders must be a list of tuples or tensor of length dim"

        self.device = device
        self.batchsize = batchsize
        self.dim = dim
        self.borders = borders

        # compute # of splits per axis
        sub = int(round(batchsize**(1./dim)))
        assert sub**dim == batchsize, f"batchsize must be a perfect n_dim-th power. Got batchsize: Since dim = {dim} based on your choice of dim(zJ) and conditions case, recommended batchsizes are: {2**dim}, {3**dim}, {4**dim}, {5**dim}, {6**dim}, {7**dim}, {8**dim}, ..."
        self.sub = sub
        
        # 1D edges for each dim
        edges = [torch.linspace(borders[i, 0], borders[i, 1], sub + 1, device=self.device, requires_grad=False) for i in range(self.dim)]

        # mesh the lower and upper corners
        lo_grid = torch.stack(torch.meshgrid(*[e[:-1] for e in edges], indexing='ij'), dim=-1)
        hi_grid = torch.stack(torch.meshgrid(*[e[1:]  for e in edges], indexing='ij'), dim=-1)

        # reshape
        self.lo = lo_grid.reshape(batchsize, dim)
        self.hi = hi_grid.reshape(batchsize, dim)

    def getSample(self, epoch, seed):
        # Calculate a deterministic seed based on epoch and seed
        seed_ = (seed+1)*(epoch+1)
        assert seed_ != 0, "Seed must be non-zero"
        
        # Generate random jitter within each cell using a local generator only
        jitter_gen = torch.Generator(device=self.device).manual_seed(seed_)
        u = torch.rand(self.batchsize, self.dim, generator=jitter_gen, device=self.device, requires_grad=False)          # [batchsize, dim]
        
        pts = self.lo + u * (self.hi - self.lo)                                 # [batchsize, dim]

        assert torch.all(pts >= self.lo) and torch.all(pts <= self.hi), "Points not within borders during latin hypercube sampling"

        return pts



# ---------------------------------------------------------------
#                          Test + Plot
# ---------------------------------------------------------------

if __name__ == "__main__": 

    if False:

        import matplotlib.pyplot as plt
        import numpy as np
        from tqdm import tqdm

        dim = 3
        borders = torch.tensor([[-3.5, 3.5], [-100, 100], [0, 1]])
        batchsize = 125
        
        latinhypercubesampler = LatinHypercubeSampler(batchsize=batchsize, dim=dim, borders=borders, device='mps')

        # Create discrete colormap with 125 distinct colors
        colors = plt.cm.prism(np.linspace(0, 1, batchsize))
        # randomly permute colors
        colors = colors[np.random.permutation(batchsize)]
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        for i in tqdm(range(100), ncols=100):

            lh_samples = latinhypercubesampler.getSample(i, 1).cpu()

            for j in range(lh_samples.shape[0]):

                ax.scatter(lh_samples[j,0], lh_samples[j,1], lh_samples[j,2], color=colors[j])
        
        ax.set_title(f"Latin Hypercube Sampling - Epoch {i}")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.set_zlabel("Dimension 3")
        ax.grid(True)
        
        plt.show()
        plt.close()

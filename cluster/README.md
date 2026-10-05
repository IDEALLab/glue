# cluster

Slurm scripts for the ETH Euler cluster. They assume the repo is cloned to `$HOME/GLUE` and the venv lives at `$HOME/venv/uav-genAI-opti`. `env_setup/envsetup.sh` sets up both:

```bash
bash envsetup.sh
cp $HOME/GLUE/cluster/config.env.example $HOME/GLUE/cluster/config.env   # add W&B key and entity
```

- `I_optimization_algorithms/`: ALM-GD and TuRBO-iGD seed arrays.
- `II_data_driven/`: data-driven coordination models (seed array, distributed HPO).
- `III_data_free/`: data-free coordination model (diversity sweep, ablations).

Submit with `sbatch <file>.slurm`. Check the `#SBATCH` lines and the group/case variables at the top of each file first.

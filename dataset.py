"""Dataset of MD reference configurations."""
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

from extra import physics_norm


class MD_dataset(Dataset):
    """
    Wraps a list of configurations ("scenarios"), each an array of shape (N,6):
        columns 0-2: positions x, y, z
        columns 3-5: velocities vx, vy, vz
    N can differ between configurations.

    For each configuration, the cubic box length L is taken as the particle span rounded up to the next integer,
    rho* = N / L^3, and T* is the kinetic temperature of the configuration's velocities.
    Positions and velocities are normalised with physics_norm and then standardised with mean and std.
    """
    def __init__(self, scenarios, mean, std, seed=0):
        self.scenarios = scenarios
        self.mean = mean
        self.std = std
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.scenarios)

    def __getitem__(self, idx):
        scenario = self.scenarios[idx]
        pos_raw, vel_raw = scenario[:, :3], scenario[:, 3:6]

        span = pos_raw.max(axis=0) - pos_raw.min(axis=0)  # (3,)
        box_size = float(np.ceil(span.max()))             # cubic box

        rho = pos_raw.shape[0] / (box_size ** 3)
        pos_norm, vel_norm, t_star = physics_norm(pos_raw, vel_raw, box_size)
        x_norm = np.concatenate([pos_norm, vel_norm], axis=1)     # (N,6)
        x_out = (x_norm - self.mean) / self.std
        pos, vel = x_out[:, :3], x_out[:, 3:6]

        return SimpleNamespace(
            pos=torch.from_numpy(pos),                                 # (N,3)
            vel=torch.from_numpy(vel),                                 # (N,3)
            t_star=torch.tensor([t_star], dtype=torch.float32),        # (1,)
            rho=torch.tensor([rho], dtype=torch.float32),              # (1,)
            box_size=torch.tensor([box_size, box_size, box_size], dtype=torch.float32).unsqueeze(0),  # (1,3)
        )

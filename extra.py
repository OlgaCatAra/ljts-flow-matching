"""Helper functions: normalisation, normalisation statistics, device selection, seeding and checkpoints."""
import random
import numpy as np
import torch


# ======================================================================================================================
# Normalisation
# ======================================================================================================================
def get_T(vel):
    """Reduced kinetic temperature of a velocity array (N,3), after removing the centre-of-mass velocity (m = 1).
    Returns T* and the centre-of-mass-free velocities."""
    vel = np.asarray(vel, dtype=np.float64)
    N = vel.shape[0]

    v_cm = vel.mean(axis=0, keepdims=True)  # (1,3)
    v_rel = vel - v_cm                       # (N,3)

    K = 0.5 * np.sum(v_rel ** 2)            # kinetic energy
    dof = 3 * N - 3                          # degrees of freedom

    t_star = (2 * K) / (dof + 1e-8)
    return float(t_star), v_rel.astype(np.float32)


def physics_norm(pos, vel, box_size):
    """Scale one configuration to dimensionless form:
        positions  -> divided by the box length, range [0,1)
        velocities -> divided by sqrt(T*), unit-variance Maxwell-Boltzmann
    Returns normalised positions, normalised velocities and T*."""
    pos_norm = pos / box_size

    T_star, vel_rel = get_T(vel)
    vel_norm = vel_rel / (np.sqrt(T_star) + 1e-8)
    return pos_norm.astype(np.float32), vel_norm.astype(np.float32), T_star


def compute_mean_std(mean_file, std_file, data_list):
    """Compute and save the normalisation statistics (mean.npy, std.npy) of a list of configurations."""
    return compute_stats(data_list, mean_file, std_file)


def compute_stats(data_list, mean_filename, std_filename):
    """Mean and standard deviation over all particles and configurations, after physics_norm.
    data_list: list of (N,6) arrays (x, y, z, vx, vy, vz). Returns two arrays of shape (6,) and saves them."""
    normed = []
    for sc in data_list:
        x_np = sc.astype(np.float32)
        pos, vel = x_np[:, :3], x_np[:, 3:6]
        box_vec = pos.max(axis=0) - pos.min(axis=0)
        L = np.ceil(np.max(box_vec)).astype(np.float32)   # cubic box, integer side length assumed
        box_size = np.full(3, L, dtype=np.float32)
        pos_n, vel_n, _ = physics_norm(pos, vel, box_size)
        normed.append(np.concatenate([pos_n, vel_n], axis=1))

    all_data = np.concatenate(normed, axis=0)  # (N_total, 6)

    mean = all_data.mean(axis=0).astype(np.float32)
    std = all_data.std(axis=0).astype(np.float32) + 1e-8

    np.save(mean_filename, mean)
    np.save(std_filename, std)
    return mean, std


# ======================================================================================================================
# Device and reproducibility
# ======================================================================================================================
def select_device(accelerator="auto"):
    """Return a torch device: 'auto', 'gpu' (CUDA), 'mps' or 'cpu'."""
    accelerator = accelerator.lower()

    if accelerator == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if accelerator == "gpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("CUDA GPU requested but not available. Falling back to CPU.")
        return torch.device("cpu")

    if accelerator == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        print("MPS requested but not available. Falling back to CPU.")
        return torch.device("cpu")

    if accelerator == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unknown accelerator: {accelerator}")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================================================================================================================
# Checkpoints
# ======================================================================================================================
def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_nll):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_nll": best_val_nll,   # validation flow-matching loss (name kept for compatibility)
    }
    torch.save(ckpt, path)


def load_checkpoint(path, model, device, optimizer=None, scheduler=None, strict=True):
    """Load model weights (and optionally optimizer and scheduler states) from a checkpoint.
    With strict=False, keys missing from the checkpoint keep their initial values. Returns the checkpoint dict,
    with "_missing_keys" and "_unexpected_keys" added."""
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older PyTorch without the weights_only argument
        ckpt = torch.load(path, map_location=device)

    result = model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    ckpt["_missing_keys"] = list(getattr(result, "missing_keys", []))
    ckpt["_unexpected_keys"] = list(getattr(result, "unexpected_keys", []))

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    return ckpt

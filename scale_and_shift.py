
import torch
from stft_vae import interpolate1d
from xcorr1d import xcorr1d

def scale_and_shift(recon_signals, x, model, device, min_scaling=1.0, max_scaling=1.5, num_scalings=21, min_shift=-float('inf'), max_shift=float('inf')):
    """
    Apply temporal scaling and circular shifts to reconstructed signals to align with input signals, with shift limits enforced by masking cross-correlation.

    Args:
        recon_signals (torch.Tensor): Reconstructed signals, shape (batch_size, C, signal_length).
        x (torch.Tensor): Input signals, shape (batch_size, signal_length).
        model (nn.Module or None): STFTVAE model with signal_length and latent_dim attributes, or None to infer from recon_signals.
        device (torch.device): Device for computations ('cpu', 'cuda', 'mps').
        min_scaling (float): Minimum scaling factor for temporal scaling.
        max_scaling (float): Maximum scaling factor for temporal scaling.
        num_scalings (int): Number of scaling factors to evaluate.
        min_shift (float): Minimum allowed circular shift (negative for left shift, e.g., -25 for 25 elements left).
        max_shift (float): Maximum allowed circular shift (positive for right shift, e.g., 25 for 25 elements right).

    Returns:
        tuple: (aligned, best_scaled, best_scaling_idx, shifts)
            - aligned (torch.Tensor): Aligned signals after scaling and shifting, shape (batch_size, C, signal_length).
            - best_scaled (torch.Tensor): Signals with best scaling, shape (batch_size, C, signal_length).
            - best_scaling_idx (torch.Tensor): Indices of best scaling factors, shape (batch_size, C).
            - shifts (torch.Tensor): Circular shift amounts, shape (batch_size, C), limited to [min_shift, max_shift].
    """
    # Infer dimensions from recon_signals if model is None
    batch_size, latent_dim, signal_length = recon_signals.shape
    if model is not None:
        signal_length = model.signal_length
        latent_dim = model.latent_dim

    # Compute scalings
    scalings = torch.linspace(min_scaling, max_scaling, num_scalings, device=device)
    x_new_base = torch.arange(0, signal_length, dtype=torch.float, device=device)
    x_new = x_new_base.view(1, 1, signal_length) * (1 / scalings.view(1, num_scalings, 1))
    offset = (signal_length - signal_length / scalings.view(1, num_scalings, 1)) / 2
    x_new = offset + x_new
    x_new = x_new.unsqueeze(0).expand(batch_size, latent_dim, num_scalings, signal_length)

    # Expand and interpolate signals
    recon_expanded = recon_signals.unsqueeze(2).expand(batch_size, latent_dim, num_scalings, signal_length)
    scaled = interpolate1d(
        recon_expanded.contiguous().view(batch_size * latent_dim * num_scalings, signal_length),
        x_new.contiguous().view(batch_size * latent_dim * num_scalings, signal_length)
    )
    scaled = scaled.view(batch_size, latent_dim, num_scalings, signal_length)

    # Compute circular cross-correlation
    cross = xcorr1d(scaled, x, signal_length, num_scalings, device)
    cross = cross.reshape(batch_size, latent_dim, num_scalings * signal_length)

    # Map cross-correlation indices to shift values
    tau = torch.arange(signal_length, device=device).view(1, 1, 1, signal_length).expand(batch_size, latent_dim, num_scalings, signal_length)
    # Shift values: for tau in [0, signal_length-1], shift = -tau (left) or signal_length - tau (right)
    shift_values = torch.where(
        tau <= (signal_length - 1) / 2,
        -tau,
        signal_length - tau
    )
    shift_values = shift_values.view(batch_size, latent_dim, num_scalings * signal_length)
    # Mask cross-correlation for shifts outside [min_shift, max_shift]
    mask = (shift_values >= min_shift) & (shift_values <= max_shift)
    cross_min = cross.min(dim=-1, keepdim=True)[0]
    cross = torch.where(mask, cross, cross_min)

    # Find best scaling and shift
    best_idx = torch.argmax(cross, dim=-1)
    best_scaling_idx = best_idx // signal_length
    best_tau = best_idx % signal_length
    # Compute shifts from best_tau
    shifts = torch.where(
        best_tau <= (signal_length - 1) / 2,
        -best_tau,
        signal_length - best_tau
    )

    # Select best scaled signals
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(batch_size, latent_dim)
    channel_idx = torch.arange(latent_dim, device=device).view(1, -1).expand(batch_size, latent_dim)
    best_scaled = scaled[batch_indices, channel_idx, best_scaling_idx]

    # Apply circular shifts
    indices = torch.arange(signal_length, device=device).view(1, 1, signal_length).expand(batch_size, latent_dim, signal_length)
    indices = (indices + shifts.unsqueeze(-1)) % signal_length
    indices = indices.long()
    aligned = torch.gather(best_scaled, dim=-1, index=indices)

    return aligned, best_scaled, best_scaling_idx, shifts

# Created/Updated: 05:45 PM MDT, September 12, 2025


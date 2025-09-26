
import torch
import torch.nn.functional as F
from scale_and_shift import scale_and_shift

def vae_loss(recon_signals, x, mu, logvar, z, device, lambda_deriv=1.0, min_scaling=1.0, max_scaling=1.5, min_shift=-float('inf'), max_shift=float('inf')):
    """
    Compute VAE loss with scaling, shifting, and time-domain MSE for EEG signal reconstruction.

    Args:
        recon_signals (torch.Tensor): Reconstructed signals, shape (batch_size, C, signal_length).
        x (torch.Tensor): Input signals, shape (batch_size, signal_length).
        mu (torch.Tensor): Mean of latent distribution, shape (batch_size, latent_dim).
        logvar (torch.Tensor): Log-variance of latent distribution, shape (batch_size, latent_dim).
        z (torch.Tensor): Sampled latent vectors, shape (batch_size, latent_dim).
        device (torch.device): Device for computations ('cpu', 'cuda', 'mps').
        lambda_deriv (float): Weight for MSE of derivative differences.
        min_scaling (float): Minimum scaling factor for temporal scaling.
        max_scaling (float): Maximum scaling factor for temporal scaling.
        min_shift (float): Minimum allowed circular shift.
        max_shift (float): Maximum allowed circular shift.

    Returns:
        tuple: (loss, mse, mse_diff)
            - loss (torch.Tensor): Total loss (MSE + lambda_deriv * MSE_diff + KLD).
            - mse (float): Time-domain MSE between reconstructed and input signals.
            - mse_diff (float): MSE of the difference of derivatives.
    """
    batch_size, C, signal_length = recon_signals.shape

    # Compute scaled and shifted signals
    aligned, best_scaled, best_scaling_idx, shifts = scale_and_shift(
        recon_signals, x, model=None, device=device,
        min_scaling=min_scaling, max_scaling=max_scaling, num_scalings=21,
        min_shift=min_shift, max_shift=max_shift
    )

    # Compute reconstruction as weighted sum
    recon = torch.sum(z.unsqueeze(-1) * aligned, dim=1)  # (batch_size, signal_length)

    # Compute time-domain MSE
    mse = F.mse_loss(recon, x, reduction='sum')

    # Compute MSE of the difference of derivatives
    recon_diff = torch.diff(recon, dim=-1)  # (batch_size, signal_length-1)
    x_diff = torch.diff(x, dim=-1)  # (batch_size, signal_length-1)
    mse_diff = F.mse_loss(recon_diff, x_diff, reduction='sum')

    # Combine losses
    MSE = mse + lambda_deriv * mse_diff
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    loss = MSE + KLD

    return loss, mse, mse_diff

# Created/Updated: 05:15 PM MDT, September 12, 2025


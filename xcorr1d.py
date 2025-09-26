
import torch

def xcorr1d(scaled, x, signal_length, num_scalings, device):
    """
    Compute circular cross-correlation between scaled signals and input signals using FFT.

    Args:
        scaled (torch.Tensor): Scaled signals, shape (batch_size, C, num_scalings, signal_length).
        x (torch.Tensor): Input signals, shape (batch_size, signal_length).
        signal_length (int): Length of the signals.
        num_scalings (int): Number of scaling factors.
        device (torch.device): Device to perform computations on.

    Returns:
        torch.Tensor: Cross-correlation, shape (batch_size, C, num_scalings, signal_length).
    """
    batch_size, C, _, _ = scaled.shape
    # Compute FFT of scaled signals
    fft_s = torch.fft.fft(scaled, dim=-1)  # (batch_size, C, num_scalings, signal_length)
    # Compute FFT of input signals
    fft_x = torch.fft.fft(x.unsqueeze(1).unsqueeze(2), dim=-1)  # (batch_size, 1, 1, signal_length)
    # Compute circular cross-correlation in frequency domain
    cross = torch.fft.ifft(fft_s * fft_x.conj(), dim=-1).real  # (batch_size, C, num_scalings, signal_length)
    # Normalize
    norm_s = torch.norm(scaled, dim=-1, keepdim=True)  # (batch_size, C, num_scalings, 1)
    norm_x = torch.norm(x.unsqueeze(1).unsqueeze(2), dim=-1, keepdim=True)  # (batch_size, 1, 1, 1)
    cross = cross / (norm_s * norm_x + 1e-8)  # (batch_size, C, num_scalings, signal_length)
    return cross

# Created/Updated: 11:21 AM MDT, September 08, 2025, Artifact ID: c5463fcb-1aea-4be0-94bc-c579e401b8ae



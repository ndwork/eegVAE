
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class STFTVAE(nn.Module):
    def __init__(self, latent_dim=20, signal_length=1024, n_fft=128, hop_length=32, win_length=128):
        super(STFTVAE, self).__init__()
        self.latent_dim = latent_dim
        self.signal_length = signal_length
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer('window', torch.hann_window(self.win_length))
        # Spectrogram dimensions
        self.freq_bins = self.n_fft // 2 + 1
        self.time_frames = ((self.signal_length + (self.n_fft // 2) * 2 - self.n_fft) // self.hop_length) + 1
        # Encoder
        self.conv1 = ResidualBlock(2, 32, stride=2)
        self.conv2 = ResidualBlock(32, 64, stride=2)
        self.conv3 = ResidualBlock(64, 128, stride=2)
        # Compute output dimensions dynamically
        freq_out = math.ceil(math.ceil(math.ceil(65 / 2) / 2) / 2)
        time_out = math.ceil(math.ceil(math.ceil(self.time_frames / 2) / 2) / 2)
        self.temporal_conv = nn.Conv1d(128 * freq_out, 128, kernel_size=3, stride=1, padding=1)
        self.flatten = nn.Flatten()
        flat_size = 128 * time_out
        self.fc_mu = nn.Linear(flat_size, latent_dim)
        self.fc_logvar = nn.Linear(flat_size, latent_dim)
        # Decoder
        self.C = self.latent_dim
        decoder_out_size = self.C * self.freq_bins * self.time_frames * 2
        self.decoder_fc = nn.Linear(self.latent_dim, decoder_out_size)

    def encode(self, x):
        # STFT: (batch, time) -> complex spectrogram (batch, freq, frames)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True
        )
        # Split into real/imag channels: (batch, 2, freq, frames)
        real = spec.real.unsqueeze(1)
        imag = spec.imag.unsqueeze(1)
        x = torch.cat([real, imag], dim=1)
        # Convolutions with residual blocks
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        # Reshape for temporal conv: (batch, 128*freq_out, time_out)
        x = x.view(x.size(0), x.size(1) * x.size(2), x.size(3))
        x = F.relu(self.temporal_conv(x))
        x = self.flatten(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder_fc(z)  # Linear without activation
        x = x.view(-1, self.C, self.freq_bins, self.time_frames, 2)
        # Recombine to complex spectrogram: (batch, C, freq, time)
        real = x[..., 0]
        imag = x[..., 1]
        spec_recon = torch.complex(real, imag)
        # Reshape for batched iSTFT: (batch * C, freq, time)
        batch_size = spec_recon.size(0)
        spec_recon = spec_recon.view(batch_size * self.C, self.freq_bins, self.time_frames)
        # Apply iSTFT to all channels: (batch * C, time)
        recon_signals = torch.istft(
            spec_recon,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            onesided=True,
            length=self.signal_length
        )
        # Reshape back to (batch, C, time)
        recon_signals = recon_signals.view(batch_size, self.C, self.signal_length)
        return recon_signals

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z

def interpolate1d(y, x_new):
    batch, n = y.shape
    x = torch.arange(0, n, dtype=torch.float, device=y.device)
    idx = torch.clamp(torch.searchsorted(x, x_new, right=True) - 1, 0, n-2)
    frac = x_new - x[idx]
    left = y.gather(-1, idx)
    right = y.gather(-1, idx + 1)
    interp = left + frac * (right - left)
    mask_left = x_new < 0
    mask_right = x_new > (n - 1)
    interp = torch.where(mask_left, torch.zeros_like(interp), interp)
    interp = torch.where(mask_right, torch.zeros_like(interp), interp)
    return interp

# Created/Updated: 10:10 AM MDT, September 12, 2025, Artifact ID: 0c5700a9-26ac-44de-ba2a-bc6a289344c3


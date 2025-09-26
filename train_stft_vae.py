
import torch
import torch.optim as optim
import os
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from NPZDataset import NPZDataset
from stft_vae import STFTVAE, interpolate1d
from vae_loss import vae_loss
from xcorr1d import xcorr1d
from update_plots import update_latent_plots, update_recon_plots, update_optimal_output_plots
from scale_and_shift import scale_and_shift
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

def train_stft_vae(model, dataloader, device, num_epochs=10, learning_rate=1e-3, checkpoint_dir='checkpoints', log_dir='logs', print_interval=100, lambda_deriv=1.0, min_scaling=1.0, max_scaling=1.5, min_shift=-float('inf'), max_shift=float('inf')):
    """
    Train the STFTVAE model using the provided DataLoader, log losses to TensorBoard, and plot latent dimension iSTFT signals, input vs. optimal output comparisons, and transformed signals.
    Args:
        model (nn.Module): The STFTVAE model.
        dataloader (DataLoader): PyTorch DataLoader providing batches of shape (batch_size, signal_length).
        device (torch.device): Device to train on ('mps', 'cuda', or 'cpu').
        num_epochs (int): Number of training epochs.
        learning_rate (float): Learning rate for the Adam optimizer.
        checkpoint_dir (str): Directory to save model checkpoints.
        log_dir (str): Directory to save TensorBoard logs.
        print_interval (int): Number of batches between printing progress and updating plots.
        lambda_deriv (float): Weight for the MSE of the difference of derivatives in the loss.
        min_scaling (float): Minimum scaling factor for temporal scaling.
        max_scaling (float): Maximum scaling factor for temporal scaling.
        min_shift (float): Minimum allowed circular shift.
        max_shift (float): Maximum allowed circular shift.
    """
    # Move model to device
    model = model.to(device)
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # Create checkpoint and log directories if they don't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir=log_dir)
    # Initialize matplotlib for interactive plotting
    plt.ion()
    fig = None  # For latent dimension iSTFT plots
    axs = None
    lines = []
    fig_compare = None  # For input vs. optimal output plots
    axs_compare = None
    lines_compare = None
    fig_transformed = None  # For transformed signals plot
    axs_transformed = None
    # Training loop
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        for batch_idx, x in enumerate(dataloader):
            # Move batch to device
            x = x.to(device)  # Shape: (batch_size, signal_length)
            # Zero gradients
            optimizer.zero_grad()
            # Forward pass
            recon_signals, mu, logvar, z = model(x)
            # Compute loss
            loss, mse, mse_diff = vae_loss(
                recon_signals, x, mu, logvar, z, device,
                lambda_deriv=lambda_deriv, min_scaling=min_scaling, max_scaling=max_scaling,
                min_shift=min_shift, max_shift=max_shift
            )
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            # Track loss
            total_loss += loss.item()
            num_batches += 1
            # Log batch loss to TensorBoard and print progress (every print_interval batches)
            if (batch_idx + 1) % print_interval == 0:
                batch_loss = loss.item()
                global_step = epoch * len(dataloader) + batch_idx
                writer.add_scalar('Loss/Batch', batch_loss, global_step)
                writer.add_scalar('Loss/MSE', mse, global_step)
                writer.add_scalar('Loss/MSE_Diff', mse_diff, global_step)
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(dataloader)}], '
                      f'Batch Loss: {batch_loss:.4f}, MSE: {mse:.4f}, MSE_Deriv: {mse_diff:.4f}')
                # Update plots for decoder latent dimensions
                fig, axs, lines = update_latent_plots(model, z, fig, axs, lines, device)
                # Update optimal output and plots
                fig_compare, axs_compare, lines_compare, fig_transformed, axs_transformed = update_optimal_output_plots(
                    recon_signals, x, z, model, device, min_scaling, max_scaling, batch_idx,
                    fig_compare, axs_compare, lines_compare, fig_transformed, axs_transformed,
                    min_shift, max_shift
                )
        # Compute and log average epoch loss
        total_loss = total_loss / num_batches
        writer.add_scalar('Loss/Epoch', total_loss, epoch)
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {total_loss:.4f}')
        # Update plots for decoder latent dimensions at the end of epoch
        fig, axs, lines = update_latent_plots(model, z, fig, axs, lines, device)
        # Update optimal output and plots
        fig_compare, axs_compare, lines_compare, fig_transformed, axs_transformed = update_optimal_output_plots(
            recon_signals, x, z, model, device, min_scaling, max_scaling, batch_idx,
            fig_compare, axs_compare, lines_compare, fig_transformed, axs_transformed,
            min_shift, max_shift
        )
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f'stft_vae_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': total_loss,
            }, checkpoint_path)
            print(f'Saved checkpoint: {checkpoint_path}')
    # Close TensorBoard writer and matplotlib figures
    writer.close()
    plt.close(fig)
    plt.close(fig_compare)
    plt.close(fig_transformed)

# Main routine
if __name__ == "__main__":
    # Dynamically select device: MPS > CUDA > CPU
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    # Hyperparameters
    batch_size = 32
    latent_dim = 20
    num_epochs = 100  # Number of training epochs
    learning_rate = 1e-3
    checkpoint_dir = 'checkpoints'
    data_dir = '../event_windows'  # Directory containing .npz files
    log_dir = './logs'  # Directory for TensorBoard logs
    print_interval = 100  # Number of batches between printing progress
    signal_length = 150  # Fixed signal length after cropping center 150 elements
    lambda_deriv = 1.0  # Weight for MSE of derivative differences
    min_scaling = 0.7  # Minimum scaling factor for temporal scaling
    max_scaling = 1.5  # Maximum scaling factor for temporal scaling
    min_shift = -25  # Allow shifts up to 25 elements left
    max_shift = 25   # Allow shifts up to 25 elements right
    # Instantiate dataset and DataLoader
    dataset = NPZDataset(data_dir=data_dir, key='windows_uV', signal_length=signal_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    # Instantiate model with fixed signal_length and STFT parameters
    model = STFTVAE(
        latent_dim=latent_dim,
        signal_length=signal_length,
        n_fft=128,
        hop_length=32,
        win_length=128
    )
    # Train the model
    train_stft_vae(
        model=model,
        dataloader=dataloader,
        device=device,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        print_interval=print_interval,
        lambda_deriv=lambda_deriv,
        min_scaling=min_scaling,
        max_scaling=max_scaling,
        min_shift=min_shift,
        max_shift=max_shift
    )

# Created/Updated: 04:47 PM MDT, September 12, 2025


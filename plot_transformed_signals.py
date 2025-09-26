
import matplotlib.pyplot as plt
import torch

def plot_transformed_signals(recon_signals, best_scaled, aligned, weights, recon, x, best_scaling_idx, shifts, min_scaling, max_scaling, batch_idx, signal_length, latent_dim, fig_transformed=None, axs_transformed=None, save_fig=False):
    """
    Update or create a figure showing the transformed recon_signals for the first sample in the minibatch.
    Args:
        recon_signals: Shape (batch_size, C, signal_length), original reconstructed signals.
        best_scaled: Shape (batch_size, C, signal_length), signals after best dilation.
        aligned: Shape (batch_size, C, signal_length), signals after circular shifts.
        weights: Shape (batch_size, C), amplitude scaling factors.
        recon: Shape (batch_size, signal_length), final reconstructed signal.
        x: Shape (batch_size, signal_length), input signal.
        best_scaling_idx: Shape (batch_size, C), indices of best scaling factors.
        shifts: Shape (batch_size, C), circular shift amounts.
        min_scaling: Minimum scaling factor for temporal scaling.
        max_scaling: Maximum scaling factor for temporal scaling.
        batch_idx: Integer, current batch index.
        signal_length: Length of signals (e.g., 150).
        latent_dim: Number of channels (C, e.g., 10).
        fig_transformed: Matplotlib figure object, or None to create a new one.
        axs_transformed: Matplotlib axes array, or None to create new axes.
        save_fig: Boolean, if True, save the figure to disk instead of displaying.
    Returns:
        fig_transformed, axs_transformed: Updated or newly created figure and axes.
    """
    num_scalings = 21
    scalings = torch.linspace(min_scaling, max_scaling, steps=num_scalings, device=weights.device)
    if fig_transformed is None or axs_transformed is None:
        fig_transformed, axs_transformed = plt.subplots(5, 2, figsize=(12, 10), sharex=True, sharey=True)
        axs_transformed = axs_transformed.flatten()
        for c in range(min(latent_dim, 10)):
            # Initialize with a single line per subplot
            axs_transformed[c].plot(range(signal_length), torch.zeros(signal_length).cpu().numpy(),
                                   label=f'Ch {c}', color=plt.cm.tab10(c % 10))
            axs_transformed[c].set_ylabel('Amplitude')
            axs_transformed[c].legend()
    b = 0  # First sample
    for c in range(min(latent_dim, 10)):
        scaling_factor = scalings[best_scaling_idx[b, c]].item()
        shift_val = shifts[b, c].item()
        # Clear any existing content (text, annotations, or residual plots)
        axs_transformed[c].cla()
        # Plot transformed signal (weighted aligned signal) with distinct color
        axs_transformed[c].plot(range(signal_length),
                               (weights[b, c] * aligned[b, c]).detach().cpu().numpy(),
                               label=f'Ch {c}', color=plt.cm.tab10(c % 10))
        axs_transformed[c].set_title(f'Ch {c}: Scale={scaling_factor:.3f}, Shift={shift_val}')
        axs_transformed[c].set_ylabel('Amplitude')
        axs_transformed[c].legend()
    plt.suptitle(f'Batch {batch_idx + 1}, Sample 1: Transformed Signals')
    if save_fig:
        fig_transformed.savefig(f'batch_{batch_idx + 1}_transformed.png')
        plt.close(fig_transformed)
        return None, None
    else:
        fig_transformed.canvas.draw()
        plt.pause(0.001)
        return fig_transformed, axs_transformed

# Created/Updated: 03:10 PM MDT, September 12, 2025, Artifact ID: 0df78222-efe0-495e-8abf-73c81ddbc14c



import matplotlib.pyplot as plt
import torch
from scale_and_shift import scale_and_shift
from plot_transformed_signals import plot_transformed_signals

def update_latent_plots(model, z, fig, axs, lines, device):
    """
    Update or create plots for the decoder's latent dimension iSTFT signals, limited to the first 10 dimensions.

    Args:
        model (nn.Module): The STFTVAE model with decode method and latent_dim, signal_length attributes.
        z (torch.Tensor): Latent vectors, shape (batch_size, latent_dim).
        fig (matplotlib.figure.Figure or None): Existing figure object, or None to create a new one.
        axs (list or None): Existing list of matplotlib axes, or None to create new axes.
        lines (list): List of matplotlib Line2D objects for updating plot data.
        device (torch.device): Device where tensors reside (e.g., 'cpu', 'cuda', 'mps').

    Returns:
        tuple: (fig, axs, lines) - Updated or newly created figure, axes, and lines.
    """
    # Initialize figure and axes if not provided
    if fig is None or axs is None:
        num_rows = 5  # Fixed for up to 10 dimensions
        fig, axs = plt.subplots(num_rows, 2, figsize=(12, 2 * num_rows), sharex=True, sharey=True)
        axs = axs.flatten()[:10]  # Fixed to 10 subplots
        lines = [ax.plot(range(model.signal_length),
                        torch.zeros(model.signal_length, device=device).cpu().numpy())[0]
                 for ax in axs]
        for i, ax in enumerate(axs):
            ax.set_title(f'Latent Dimension {i}')
            ax.set_xlabel('Time')
            ax.set_ylabel('Amplitude')
        plt.tight_layout()

    # Update plots for first 10 latent dimensions
    batch_size = z.size(0)
    for i in range(min(model.latent_dim, 10)):
        z_plot = torch.zeros(batch_size, model.latent_dim, device=device)
        z_plot[:, i] = 1  # Activate one latent dimension
        spec_recon = model.decode(z_plot)  # (batch_size, C, signal_length)
        temporal = spec_recon[0, i, :]  # First sample, channel i
        lines[i].set_ydata(temporal.detach().cpu().numpy())
        lines[i].set_xdata(range(model.signal_length))
        axs[i].relim()
        axs[i].autoscale_view()

    fig.canvas.draw()
    plt.pause(0.001)
    return fig, axs, lines

def update_recon_plots(x, recon, model, device, fig_compare=None, axs_compare=None, lines_compare=None):
    """
    Initialize or update plots comparing input signals to reconstructed (optimal output) signals for the first 4 samples.

    Args:
        x (torch.Tensor): Input signals, shape (batch_size, signal_length).
        recon (torch.Tensor): Reconstructed signals, shape (batch_size, signal_length).
        model (nn.Module): STFTVAE model with signal_length attribute.
        device (torch.device): Device for tensors ('cpu', 'cuda', 'mps').
        fig_compare (matplotlib.figure.Figure or None): Existing figure object, or None to create a new one.
        axs_compare (list or None): Existing list of matplotlib axes, or None to create new axes.
        lines_compare (list or None): List of (line_in, line_out) tuples for updating plot data.

    Returns:
        tuple: (fig_compare, axs_compare, lines_compare) - Updated or newly created figure, axes, and lines.
    """
    # Initialize figure and axes if not provided
    if fig_compare is None or axs_compare is None or lines_compare is None:
        fig_compare, axs_compare = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        axs_compare = axs_compare.flatten()
        lines_compare = []
        for ax in axs_compare:
            line_in, = ax.plot(range(model.signal_length), torch.zeros(model.signal_length, device=device).cpu().numpy(), 'b-', label='Input')
            line_out, = ax.plot(range(model.signal_length), torch.zeros(model.signal_length, device=device).cpu().numpy(), 'r--', label='Optimal Output')
            lines_compare.append((line_in, line_out))
            ax.set_title('Input vs. Optimal Output')
            ax.set_xlabel('Time')
            ax.set_ylabel('Amplitude')
            ax.legend()
        plt.tight_layout()

    # Update plots for first 4 samples
    for i in range(min(4, x.shape[0])):
        lines_compare[i][0].set_ydata(x[i].detach().cpu().numpy())
        lines_compare[i][0].set_xdata(range(model.signal_length))
        lines_compare[i][1].set_ydata(recon[i].detach().cpu().numpy())
        lines_compare[i][1].set_xdata(range(model.signal_length))
        axs_compare[i].relim()
        axs_compare[i].autoscale_view()

    fig_compare.canvas.draw()
    plt.pause(0.001)
    return fig_compare, axs_compare, lines_compare

def update_optimal_output_plots(recon_signals, x, z, model, device, min_scaling, max_scaling, batch_idx, fig_compare=None, axs_compare=None, lines_compare=None, fig_transformed=None, axs_transformed=None, min_shift=-float('inf'), max_shift=float('inf')):
    """
    Compute optimal output using scale_and_shift and update input vs. reconstructed and transformed signal plots.

    Args:
        recon_signals (torch.Tensor): Reconstructed signals, shape (batch_size, C, signal_length).
        x (torch.Tensor): Input signals, shape (batch_size, signal_length).
        z (torch.Tensor): Sampled latent vectors, shape (batch_size, latent_dim).
        model (nn.Module): STFTVAE model with signal_length and latent_dim attributes.
        device (torch.device): Device for computations ('cpu', 'cuda', 'mps').
        min_scaling (float): Minimum scaling factor for temporal scaling.
        max_scaling (float): Maximum scaling factor for temporal scaling.
        batch_idx (int): Current batch index for plotting.
        fig_compare (matplotlib.figure.Figure or None): Figure for input vs. reconstructed plots.
        axs_compare (list or None): Axes for input vs. reconstructed plots.
        lines_compare (list or None): Lines for input vs. reconstructed plots.
        fig_transformed (matplotlib.figure.Figure or None): Figure for transformed signal plots.
        axs_transformed (list or None): Axes for transformed signal plots.
        min_shift (float): Minimum allowed circular shift.
        max_shift (float): Maximum allowed circular shift.

    Returns:
        tuple: (fig_compare, axs_compare, lines_compare, fig_transformed, axs_transformed)
            Updated figure and axes objects for both plot types.
    """
    # Compute optimal output using scale_and_shift
    aligned, best_scaled, best_scaling_idx, shifts = scale_and_shift(
        recon_signals, x, model, device, min_scaling, max_scaling, min_shift=min_shift, max_shift=max_shift
    )
    recon = torch.sum(z.unsqueeze(-1) * aligned, dim=1)

    # Update input vs. reconstructed plots
    fig_compare, axs_compare, lines_compare = update_recon_plots(
        x, recon, model, device, fig_compare, axs_compare, lines_compare
    )

    # Update transformed signal plots for the first sample
    fig_transformed, axs_transformed = plot_transformed_signals(
        recon_signals, best_scaled, aligned, z, recon, x,
        best_scaling_idx, shifts, min_scaling, max_scaling, batch_idx,
        model.signal_length, model.latent_dim, fig_transformed, axs_transformed
    )

    return fig_compare, axs_compare, lines_compare, fig_transformed, axs_transformed

# Created/Updated: 05:15 PM MDT, September 12, 2025



import numpy as np
import os
import torch
from torch.utils.data import Dataset

class NPZDataset(Dataset):
    def __init__(self, data_dir, key='windows_uV', signal_length=150):
        # List all .npz files in the directory that contain 'combined' and not 'COUPLED'
        self.signals = []
        self.signal_length = signal_length
        for f in os.listdir(data_dir):
            if f.endswith('.npz') and 'combined' in f and 'COUPLED' not in f:
                file_path = os.path.join(data_dir, f)
                data = np.load(file_path)
                windows_uV = data[key]  # Shape: (num_rows, original_signal_length)
                self.signals.append(windows_uV.astype(np.float32))
        # Concatenate all arrays from all files
        self.signals = np.concatenate(self.signals, axis=0)  # Shape: (total_samples, original_signal_length)

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = torch.tensor(self.signals[idx], dtype=torch.float32)
        # Normalize to [-1, 1]
        signal = 2 * (signal - signal.min()) / (signal.max() - signal.min() + 1e-8) - 1
        # Crop to center signal_length elements
        original_length = signal.shape[0]
        start_idx = (original_length - self.signal_length) // 2
        end_idx = start_idx + self.signal_length
        signal = signal[start_idx:end_idx]
        return signal

# Created/Updated: 10:33 AM MDT, September 08, 2025, Artifact ID: f6709339-acbb-4118-8cb8-c652b970d783



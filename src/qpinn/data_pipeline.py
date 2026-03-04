"""
Data pipeline for QPINN training
Loads Phase 1 data and prepares for training
"""

import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
import pandas as pd
from pathlib import Path

class JosephsonDataset(Dataset):
    """
    Dataset for Josephson junction parameters
    Features: current_span, voltage_span, is_josephson, current_noise, voltage_noise
    Targets: critical_current (Ic)
    """
    def __init__(self, h5_path, csv_path, transform=None):
        """
        h5_path: path to phase2_training_data.h5
        csv_path: path to critical_currents_classified.csv (for qubit parameters)
        """
        # Load HDF5 data
        with h5py.File(h5_path, 'r') as f:
            self.features = torch.tensor(f['features'][:], dtype=torch.float32)
            self.targets = torch.tensor(f['targets'][:], dtype=torch.float32)
            self.metadata = f['metadata'][:]
        
        # Load CSV for additional parameters
        self.df = pd.read_csv(csv_path)
        
        # Compute qubit parameters from Ic
        # ω_q ∝ √(Ic) (simplified model)
        self.qubit_freq = torch.sqrt(self.targets * 100) * 5  # Scale to GHz
        
        # Anharmonicity α ∝ 1/Ic
        self.anharmonicity = 300 / (self.targets * 1000)  # MHz
        
        # Noise rates (from voltage noise feature)
        # γ₁ (relaxation) ∝ voltage_noise
        # γ_φ (dephasing) ∝ current_noise
        voltage_noise = self.features[:, 4]
        current_noise = self.features[:, 3]
        
        # Normalize to reasonable rates (1-100 MHz)
        self.gamma_1 = 10 + 90 * (voltage_noise - voltage_noise.min()) / (voltage_noise.max() - voltage_noise.min())
        self.gamma_phi = 1 + 9 * (current_noise - current_noise.min()) / (current_noise.max() - current_noise.min())
        
        self.transform = transform
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        # Return all parameters for this sample
        return {
            'features': self.features[idx],
            'target_ic': self.targets[idx],
            'qubit_freq': self.qubit_freq[idx],
            'anharmonicity': self.anharmonicity[idx],
            'gamma_1': self.gamma_1[idx],
            'gamma_phi': self.gamma_phi[idx],
            'metadata': self.metadata[idx].decode('utf-8') if isinstance(self.metadata[idx], bytes) else self.metadata[idx],
            'junction_type': self.df.iloc[idx]['junction_type']
        }

def create_dataloaders(h5_path, csv_path, batch_size=2, train_ratio=0.6, val_ratio=0.2, seed=42):
    """
    Create train/val/test dataloaders
    """
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create dataset
    dataset = JosephsonDataset(h5_path, csv_path)
    
    # Split indices
    total = len(dataset)
    train_size = int(train_ratio * total)
    val_size = int(val_ratio * total)
    test_size = total - train_size - val_size
    
    indices = torch.randperm(total).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    print(f"Dataset split: Train={train_size}, Val={val_size}, Test={test_size}")
    print(f"Train runs: {[dataset.df.iloc[i]['run_id'] for i in train_indices]}")
    print(f"Val runs: {[dataset.df.iloc[i]['run_id'] for i in val_indices]}")
    print(f"Test runs: {[dataset.df.iloc[i]['run_id'] for i in test_indices]}")
    
    # Create subsets
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    
    return train_loader, val_loader, test_loader, dataset

if __name__ == "__main__":
    # Test the data pipeline
    h5_path = "results/processed_data/phase2_training_data.h5"
    csv_path = "results/processed_data/critical_currents_classified.csv"
    
    train_loader, val_loader, test_loader, dataset = create_dataloaders(h5_path, csv_path)
    
    # Test one batch
    for batch in train_loader:
        print("\nSample batch:")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: shape {value.shape}")
            else:
                print(f"  {key}: {value}")
        break

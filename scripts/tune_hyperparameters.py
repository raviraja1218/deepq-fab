#!/usr/bin/env python
"""
Hyperparameter tuning for QPINN
Grid search over learning rate, loss weights, architecture
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import itertools
from pathlib import Path
import json
from datetime import datetime

from src.qpinn.siren_network import QPINN_SIREN
from src.qpinn.physics_loss import CompositeLoss
from src.qpinn.data_pipeline import create_dataloaders

def train_with_params(lr, alpha, beta, gamma, hidden_dim, num_layers, device):
    """Train with specific hyperparameters"""
    
    # Create dataloaders (use small subset for tuning)
    train_loader, val_loader, _, _ = create_dataloaders(
        'results/processed_data/phase2_training_data.h5',
        'results/processed_data/critical_currents_classified.csv',
        batch_size=2,
        train_ratio=0.6,
        val_ratio=0.2
    )
    
    # Create model
    model = QPINN_SIREN(
        input_dim=5,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        output_dim=160,
        omega_0=30.0
    ).to(device)
    
    # Create loss
    loss_fn = CompositeLoss(
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        device=device
    )
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Train for 50 epochs (quick)
    best_val_loss = float('inf')
    for epoch in range(50):
        model.train()
        for batch in train_loader:
            features = batch['features'].to(device)
            qubit_freq = batch['qubit_freq'].to(device)
            anharmonicity = batch['anharmonicity'].to(device)
            gamma_1 = batch['gamma_1'].to(device)
            gamma_phi = batch['gamma_phi'].to(device)
            
            amplitude, phase = model.get_pulse_parameters(features)
            losses = loss_fn(qubit_freq, anharmonicity, gamma_1, gamma_phi, amplitude, phase)
            
            optimizer.zero_grad()
            losses['total'].backward()
            optimizer.step()
        
        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(device)
                qubit_freq = batch['qubit_freq'].to(device)
                anharmonicity = batch['anharmonicity'].to(device)
                gamma_1 = batch['gamma_1'].to(device)
                gamma_phi = batch['gamma_phi'].to(device)
                
                amplitude, phase = model.get_pulse_parameters(features)
                losses = loss_fn(qubit_freq, anharmonicity, gamma_1, gamma_phi, amplitude, phase)
                val_loss += losses['total'].item()
        
        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
    
    return best_val_loss

def main():
    print("="*60)
    print("HYPERPARAMETER TUNING")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparameter grid
    param_grid = {
        'lr': [1e-2, 1e-3, 1e-4],
        'alpha': [0.1, 1.0, 10.0],
        'beta': [1.0, 10.0, 100.0],
        'gamma': [10.0, 100.0, 1000.0],
        'hidden_dim': [256, 512],
        'num_layers': [3, 4]
    }
    
    # Generate all combinations
    keys = param_grid.keys()
    values = param_grid.values()
    combinations = list(itertools.product(*values))
    
    print(f"\n📊 Testing {len(combinations)} hyperparameter combinations")
    
    results = []
    for i, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        print(f"\n[{i+1}/{len(combinations)}] Testing: {params}")
        
        try:
            val_loss = train_with_params(
                params['lr'],
                params['alpha'],
                params['beta'],
                params['gamma'],
                params['hidden_dim'],
                params['num_layers'],
                device
            )
            
            result = params.copy()
            result['val_loss'] = val_loss
            results.append(result)
            
            print(f"   ✅ Validation loss: {val_loss:.2e}")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
    
    # Sort by validation loss
    results.sort(key=lambda x: x['val_loss'])
    
    print("\n" + "="*60)
    print("BEST HYPERPARAMETERS")
    print("="*60)
    print(f"Best config: {results[0]}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results/models/hyperparameter_tuning_{timestamp}.json"
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Results saved to {filename}")
    
    # Save best config separately
    best_config = results[0]
    with open('results/models/hyperparameters.json', 'w') as f:
        json.dump(best_config, f, indent=2)
    print(f"✅ Best config saved to results/models/hyperparameters.json")

if __name__ == "__main__":
    main()

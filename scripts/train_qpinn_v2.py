#!/usr/bin/env python
"""
V2 Training - With better optimization
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
import numpy as np
import matplotlib.pyplot as plt
import yaml
from src.qpinn.siren_network import QPINN_SIREN
from src.qpinn.physics_loss_v2 import PhysicsLossV2
from src.qpinn.data_pipeline import create_dataloaders

def train():
    device = torch.device('cuda')
    print(f"Using device: {device}")
    
    # Load data
    train_loader, val_loader, test_loader, _ = create_dataloaders(
        'results/processed_data/phase2_training_data.h5',
        'results/processed_data/critical_currents_classified.csv',
        batch_size=4,  # Increased batch size
        train_ratio=0.6,
        val_ratio=0.2,
        seed=42
    )
    
    # Model
    model = QPINN_SIREN(
        input_dim=5,
        hidden_dim=1024,  # Larger!
        num_layers=6,      # Deeper!
        output_dim=160,
        omega_0=60.0       # Higher frequency
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss
    loss_fn = PhysicsLossV2(device=device)
    
    # Optimizer with different params for different layers
    optimizer = optim.AdamW([
        {'params': model.net.parameters(), 'lr': 0.001},
        {'params': model.final_layer.parameters(), 'lr': 0.01},
        {'params': loss_fn.parameters(), 'lr': 0.1}
    ], weight_decay=1e-4)
    
    # Scheduler
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=500, T_mult=2, eta_min=1e-6)
    
    # Training loop
    best_loss = float('inf')
    history = []
    
    print("\n🚀 Starting V2 training...")
    print("="*60)
    
    for epoch in range(2000):
        # Train
        model.train()
        train_losses = []
        
        for batch in train_loader:
            features = batch['features'].to(device)
            qubit_freq = batch['qubit_freq'].to(device)
            gamma_1 = batch['gamma_1'].to(device)
            gamma_phi = batch['gamma_phi'].to(device)
            
            amp, phase = model.get_pulse_parameters(features)
            losses = loss_fn(qubit_freq, gamma_1, gamma_phi, amp, phase)
            
            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_losses.append(losses['total'].item())
        
        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(device)
                qubit_freq = batch['qubit_freq'].to(device)
                gamma_1 = batch['gamma_1'].to(device)
                gamma_phi = batch['gamma_phi'].to(device)
                
                amp, phase = model.get_pulse_parameters(features)
                losses = loss_fn(qubit_freq, gamma_1, gamma_phi, amp, phase)
                val_losses.append(losses['total'].item())
        
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history.append((train_loss, val_loss))
        
        scheduler.step()
        
        # Print progress
        if epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), 'results/models/qpinn_v2_best.pt')
            
            # Milestone announcements
            if best_loss < 0.02:
                print(f"🎯 MILESTONE: Loss < 0.02 at epoch {epoch}!")
            if best_loss < 0.01:
                print(f"🎯🎯 MILESTONE: Loss < 0.01 at epoch {epoch}!")
            if best_loss < 0.005:
                print(f"🎯🎯🎯 TARGET: Loss < 0.005 at epoch {epoch}!")
                break
    
    print(f"\n✅ Best validation loss: {best_loss:.4f}")
    plt.plot([h[0] for h in history], label='Train')
    plt.plot([h[1] for h in history], label='Val')
    plt.legend()
    plt.savefig('results/figures/fig2a_v2_training.png')
    
if __name__ == "__main__":
    train()

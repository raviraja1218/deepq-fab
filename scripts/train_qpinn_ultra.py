#!/usr/bin/env python
"""
ULTRA-OPTIMIZED QPINN Training Script
Uses OneCycleLR, Data Augmentation, and Adaptive Loss
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import yaml
import argparse

from src.qpinn.siren_network import QPINN_SIREN, count_parameters
from src.qpinn.physics_loss_advanced import PhysicsLossAdvanced
from src.qpinn.data_pipeline import create_dataloaders

class CompositeLossAdvanced(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.physics_loss_fn = PhysicsLossAdvanced(device=device)
        
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        return self.physics_loss_fn(qubit_freq, gamma_1, gamma_phi, amplitude, phase)

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def train_epoch(model, loss_fn, dataloader, optimizer, scheduler, device, epoch):
    model.train()
    losses_accum = []
    
    for batch in dataloader:
        features = batch['features'].to(device)
        qubit_freq = batch['qubit_freq'].to(device)
        gamma_1 = batch['gamma_1'].to(device)
        gamma_phi = batch['gamma_phi'].to(device)
        
        # Add small noise for augmentation (first 500 epochs)
        if epoch < 500:
            features = features + torch.randn_like(features) * 0.01
        
        amplitude, phase = model.get_pulse_parameters(features)
        losses = loss_fn(qubit_freq, gamma_1, gamma_phi, amplitude, phase)
        
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if scheduler:
            scheduler.step()
        
        losses_accum.append({k: v.item() for k, v in losses.items()})
    
    # Average losses
    avg_losses = {}
    for key in losses_accum[0].keys():
        avg_losses[key] = np.mean([l[key] for l in losses_accum])
    
    return avg_losses

def validate(model, loss_fn, dataloader, device):
    model.eval()
    losses_accum = []
    
    with torch.no_grad():
        for batch in dataloader:
            features = batch['features'].to(device)
            qubit_freq = batch['qubit_freq'].to(device)
            gamma_1 = batch['gamma_1'].to(device)
            gamma_phi = batch['gamma_phi'].to(device)
            
            amplitude, phase = model.get_pulse_parameters(features)
            losses = loss_fn(qubit_freq, gamma_1, gamma_phi, amplitude, phase)
            losses_accum.append({k: v.item() for k, v in losses.items()})
    
    avg_losses = {}
    for key in losses_accum[0].keys():
        avg_losses[key] = np.mean([l[key] for l in losses_accum])
    
    return avg_losses

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/training_config_ultra.yaml')
    args = parser.parse_args()
    
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders
    print("\n📊 Creating dataloaders...")
    train_loader, val_loader, test_loader, _ = create_dataloaders(
        config['data']['h5_path'],
        config['data']['csv_path'],
        batch_size=config['training']['batch_size'],
        train_ratio=config['data']['train_ratio'],
        val_ratio=config['data']['val_ratio'],
        seed=config['data']['seed']
    )
    
    # Create model
    print("\n🧠 Creating QPINN model...")
    model = QPINN_SIREN(
        input_dim=config['architecture']['input_dim'],
        hidden_dim=config['architecture']['hidden_dim'],
        num_layers=config['architecture']['num_layers'],
        output_dim=config['architecture']['output_dim'],
        omega_0=config['architecture']['omega_0']
    ).to(device)
    
    n_params = count_parameters(model)
    print(f"Model has {n_params:,} trainable parameters")
    
    # Create loss function with adaptive weights
    loss_fn = CompositeLossAdvanced(device=device)
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    # OneCycleLR scheduler - best for fast convergence
    total_steps = len(train_loader) * config['training']['epochs']
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config['training']['scheduler']['max_lr'],
        total_steps=total_steps,
        pct_start=config['training']['scheduler']['pct_start'],
        anneal_strategy=config['training']['scheduler']['anneal_strategy'],
        div_factor=config['training']['scheduler']['div_factor'],
        final_div_factor=config['training']['scheduler']['final_div_factor']
    )
    
    # Training history
    history = {'train': [], 'val': [], 'lr': [], 'alpha': [], 'beta': [], 'gamma': []}
    best_val_loss = float('inf')
    
    print("\n🚀 Starting ULTRA training...")
    print("="*60)
    
    for epoch in range(config['training']['epochs']):
        train_losses = train_epoch(model, loss_fn, train_loader, optimizer, scheduler, device, epoch)
        val_losses = validate(model, loss_fn, val_loader, device)
        
        # Store history
        train_losses['epoch'] = epoch
        val_losses['epoch'] = epoch
        history['train'].append(train_losses)
        history['val'].append(val_losses)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        if 'alpha' in train_losses:
            history['alpha'].append(train_losses['alpha'])
            history['beta'].append(train_losses['beta'])
            history['gamma'].append(train_losses['gamma'])
        
        # Print progress
        if epoch % config['logging']['print_frequency'] == 0:
            print(f"Epoch {epoch:4d}/{config['training']['epochs']} | "
                  f"Train: {train_losses['total']:.2e} | "
                  f"Val: {val_losses['total']:.2e} | "
                  f"α: {train_losses.get('alpha', 0):.2e} | "
                  f"LR: {history['lr'][-1]:.2e}")
        
        # Save best model
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            torch.save(model.state_dict(), 'results/models/qpinn_ultra_best.pt')
            
            # Print when we hit milestones
            if best_val_loss < 0.01:
                print(f"🎯 MILESTONE: Loss < 0.01 at epoch {epoch}!")
            if best_val_loss < 0.001:
                print(f"🎯🎯 TARGET ACHIEVED: Loss < 0.001 at epoch {epoch}!")
                break
        
        # Save checkpoints
        if epoch % config['training']['checkpoint_frequency'] == 0 and epoch > 0:
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'history': history
            }, f'results/models/checkpoint_ultra_{epoch}.pt')
    
    print("\n" + "="*60)
    print("✅ ULTRA Training Complete!")
    print(f"Best validation loss: {best_val_loss:.2e}")
    
    # Save final model
    torch.save(model.state_dict(), 'results/models/qpinn_ultra_final.pt')
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.semilogy([h['total'] for h in history['train']], label='Train')
    plt.semilogy([h['total'] for h in history['val']], label='Val')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.title('Total Loss')
    
    plt.subplot(1, 3, 2)
    plt.plot(history['lr'])
    plt.xlabel('Epoch'); plt.ylabel('LR'); plt.grid(True, alpha=0.3)
    plt.title('Learning Rate')
    
    if history['alpha']:
        plt.subplot(1, 3, 3)
        plt.plot(history['alpha'], label='α (physics)')
        plt.plot(history['beta'], label='β (gate)')
        plt.plot(history['gamma'], label='γ (norm)')
        plt.xlabel('Epoch'); plt.ylabel('Weight'); plt.legend(); plt.grid(True, alpha=0.3)
        plt.title('Adaptive Loss Weights')
    
    plt.tight_layout()
    plt.savefig('results/figures/fig2a_ultra_training.png', dpi=300)
    plt.savefig('results/figures/fig2a_ultra_training.pdf')
    print(f"\n✅ Training plots saved to results/figures/fig2a_ultra_training.png")
    
    # Test on test set
    print("\n🧪 Testing on test set...")
    test_losses = validate(model, loss_fn, test_loader, device)
    print(f"Test loss: {test_losses['total']:.2e}")
    print(f"Test physics loss: {test_losses.get('physics', 0):.2e}")
    print(f"Test gate loss: {test_losses.get('gate', 0):.2e}")
    print(f"Test norm loss: {test_losses.get('norm', 0):.2e}")
    
    return history

if __name__ == "__main__":
    history = main()

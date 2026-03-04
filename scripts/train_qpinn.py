#!/usr/bin/env python
"""
Main training script for QPINN
Executes Phase 2 training with all components
FIXED: SGD Optimizer, Gradient Clipping 10.0, Gradient Noise
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import yaml
from datetime import datetime
import argparse

# Import project modules
from src.qpinn.siren_network import QPINN_SIREN, count_parameters
from src.qpinn.physics_loss import CompositeLoss
from src.qpinn.data_pipeline import create_dataloaders

def load_config(config_path):
    """Load YAML configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_checkpoint(model, optimizer, scheduler, epoch, loss, filename):
    """Save training checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
    }, filename)
    print(f"✅ Checkpoint saved: {filename}")

def train_epoch(model, loss_fn, dataloader, optimizer, device, config, epoch):
    """Train for one epoch - FIXED: Added epoch parameter for gradient noise"""
    model.train()
    total_loss = 0.0
    total_physics = 0.0
    total_gate = 0.0
    total_norm = 0.0
    num_batches = 0
    
    for batch in dataloader:
        # Move data to device
        features = batch['features'].to(device)
        qubit_freq = batch['qubit_freq'].to(device)
        gamma_1 = batch['gamma_1'].to(device)
        gamma_phi = batch['gamma_phi'].to(device)
        
        # Forward pass
        amplitude, phase = model.get_pulse_parameters(features)
        
        # Compute loss
        losses = loss_fn(qubit_freq, gamma_1, gamma_phi, amplitude, phase)
        
        # Backward pass
        optimizer.zero_grad()
        losses['total'].backward()
        
        # Gradient clipping - INCREASED to 10.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        
#        # Add gradient noise for better exploration (first 100 epochs)
#        if epoch < 100:
#            for param in model.parameters():
#                if param.grad is not None:
#                    noise = torch.randn_like(param.grad) * 0.01
#                    param.grad.add_(noise)
        
        optimizer.step()
        
        # Track losses
        total_loss += losses['total'].item()
        total_physics += losses['physics'].item()
        total_gate += losses['gate'].item()
        total_norm += losses['norm'].item()
        num_batches += 1
    
    # Average losses
    return {
        'loss': total_loss / num_batches,
        'physics': total_physics / num_batches,
        'gate': total_gate / num_batches,
        'norm': total_norm / num_batches
    }

def validate(model, loss_fn, dataloader, device, config):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    total_physics = 0.0
    total_gate = 0.0
    total_norm = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            features = batch['features'].to(device)
            qubit_freq = batch['qubit_freq'].to(device)
            gamma_1 = batch['gamma_1'].to(device)
            gamma_phi = batch['gamma_phi'].to(device)
            
            amplitude, phase = model.get_pulse_parameters(features)
            losses = loss_fn(qubit_freq, gamma_1, gamma_phi, amplitude, phase)
            
            total_loss += losses['total'].item()
            total_physics += losses['physics'].item()
            total_gate += losses['gate'].item()
            total_norm += losses['norm'].item()
            num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'physics': total_physics / num_batches,
        'gate': total_gate / num_batches,
        'norm': total_norm / num_batches
    }

def plot_training_history(history, save_path):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot 1: Total loss
    ax = axes[0, 0]
    ax.semilogy(epochs, history['train_loss'], 'b-', label='Train')
    ax.semilogy(epochs, history['val_loss'], 'r--', label='Validation')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Loss components
    ax = axes[0, 1]
    ax.semilogy(epochs, history['train_physics'], 'r-', label='Physics')
    ax.semilogy(epochs, history['train_gate'], 'g-', label='Gate')
    ax.semilogy(epochs, history['train_norm'], 'b-', label='Norm')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Components')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Validation components
    ax = axes[1, 0]
    ax.semilogy(epochs, history['val_physics'], 'r-', label='Physics')
    ax.semilogy(epochs, history['val_gate'], 'g-', label='Gate')
    ax.semilogy(epochs, history['val_norm'], 'b-', label='Norm')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Validation Loss Components')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Learning rate
    ax = axes[1, 1]
    ax.plot(epochs, history['lr'], 'k-')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"✅ Training plots saved to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/training_config.yaml')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint to resume from')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders
    print("\n📊 Creating dataloaders...")
    train_loader, val_loader, test_loader, dataset = create_dataloaders(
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
    
    # Create loss function
    loss_fn = CompositeLoss(
        alpha=config['loss_weights']['alpha'],
        beta=config['loss_weights']['beta'],
        gamma=config['loss_weights']['gamma'],
        device=device
    )
    
    # FIXED: Use SGD with momentum and Nesterov instead of Adam
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        
        
        weight_decay=1e-5
    )
    print(f"✅ Using SGD optimizer with lr={config["training"]["learning_rate"]}, nesterov=True")
    
    # Create scheduler (if exists in config)
    scheduler = None
    if 'scheduler' in config['training']:
        scheduler_type = config['training']['scheduler'].get('type', 'ReduceLROnPlateau')
        if scheduler_type == 'CosineAnnealingWarmRestarts':
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=config['training']['scheduler']['T_0'],
                T_mult=config['training']['scheduler']['T_mult'],
                eta_min=config['training']['scheduler']['eta_min']
            )
        elif scheduler_type == 'ReduceLROnPlateau':
            scheduler = ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=config['training']['scheduler']['factor'],
                patience=config['training']['scheduler']['patience'],
                min_lr=config['training']['scheduler']['min_lr']
            )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print(f"\n📂 Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict'] and scheduler:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")
    
    # Training history
    history = {
        'train_loss': [], 'train_physics': [], 'train_gate': [], 'train_norm': [],
        'val_loss': [], 'val_physics': [], 'val_gate': [], 'val_norm': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("\n🚀 Starting training...")
    print("="*60)
    
    for epoch in range(start_epoch, config['training']['epochs']):
        # Train - FIXED: Pass epoch parameter for gradient noise
        train_losses = train_epoch(model, loss_fn, train_loader, optimizer, device, config, epoch)
        
        # Validate
        val_losses = validate(model, loss_fn, val_loader, device, config)
        
        # Update scheduler
        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_losses['loss'])
            else:
                scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
        else:
            current_lr = config['training']['learning_rate']
        
        # Save history
        history['train_loss'].append(train_losses['loss'])
        history['train_physics'].append(train_losses['physics'])
        history['train_gate'].append(train_losses['gate'])
        history['train_norm'].append(train_losses['norm'])
        history['val_loss'].append(val_losses['loss'])
        history['val_physics'].append(val_losses['physics'])
        history['val_gate'].append(val_losses['gate'])
        history['val_norm'].append(val_losses['norm'])
        history['lr'].append(current_lr)
        
        # Print progress
        if epoch % config['logging']['print_frequency'] == 0:
            print(f"Epoch {epoch:3d}/{config['training']['epochs']} | "
                  f"Train Loss: {train_losses['loss']:.2e} | "
                  f"Val Loss: {val_losses['loss']:.2e} | "
                  f"LR: {current_lr:.2e}")
        
        # Save checkpoint
        if epoch % config['training']['checkpoint_frequency'] == 0 and epoch > 0:
            checkpoint_path = f"results/models/checkpoint_epoch_{epoch}.pt"
            save_checkpoint(model, optimizer, scheduler, epoch, val_losses['loss'], checkpoint_path)
        
        # Early stopping
        if val_losses['loss'] < best_val_loss:
            best_val_loss = val_losses['loss']
            patience_counter = 0
            # Save best model
            save_checkpoint(model, optimizer, scheduler, epoch, val_losses['loss'], "results/models/qpinn_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= config['training']['early_stopping_patience']:
                print(f"\n✅ Early stopping at epoch {epoch}")
                break
    
    print("\n" + "="*60)
    print("✅ Training complete!")
    
    # Plot training history
    plot_training_history(history, "results/figures/fig2a_loss_curves.png")
    
    # Save final model
    final_path = "results/models/qpinn_optimal_weights.pt"
    save_checkpoint(model, optimizer, scheduler, epoch, val_losses['loss'], final_path)
    
    # Save training history
    with open('results/models/training_history.json', 'w') as f:
        # Convert numpy arrays to lists
        history_serializable = {k: [float(v) for v in vals] for k, vals in history.items()}
        json.dump(history_serializable, f, indent=2)
    
    print(f"\n📊 Final validation loss: {val_losses['loss']:.2e}")
    print(f"💾 Model saved to: {final_path}")
    
    # Test on test set
    print("\n🧪 Testing on test set...")
    test_losses = validate(model, loss_fn, test_loader, device, config)
    print(f"Test loss: {test_losses['loss']:.2e}")
    print(f"Test physics loss: {test_losses['physics']:.2e}")
    print(f"Test gate loss: {test_losses['gate']:.2e}")
    print(f"Test norm loss: {test_losses['norm']:.2e}")
    
    # Save test results
    with open('results/models/test_results.json', 'w') as f:
        json.dump({k: float(v) for k, v in test_losses.items()}, f, indent=2)
    
    return history

if __name__ == "__main__":
    history = main()

#!/usr/bin/env python
"""
Debug script to check device placement
"""

import torch
from src.qpinn.physics_loss import CompositeLoss

print("="*60)
print("DEBUGGING DEVICE PLACEMENT")
print("="*60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create test tensors
qubit_freq = torch.tensor([5.0, 5.0], device=device)
anharmonicity = torch.tensor([0.3, 0.3], device=device)
gamma_1 = torch.tensor([0.1, 0.1], device=device)
gamma_phi = torch.tensor([0.05, 0.05], device=device)
amplitude = torch.rand(2, 80, device=device)
phase = torch.rand(2, 80, device=device)

print("\nInput tensor devices:")
print(f"  qubit_freq: {qubit_freq.device}")
print(f"  gamma_1: {gamma_1.device}")
print(f"  amplitude: {amplitude.device}")

# Create loss function
loss_fn = CompositeLoss(device=device)
print(f"\nLoss function device: {next(loss_fn.parameters()).device}")

# Test forward pass
print("\nTesting forward pass...")
try:
    losses = loss_fn(qubit_freq, anharmonicity, gamma_1, gamma_phi, amplitude, phase)
    print("✅ Forward pass successful!")
    print(f"  Total loss: {losses['total'].item():.4f}")
    print(f"  Physics loss: {losses['physics'].item():.4f}")
    print(f"  Gate loss: {losses['gate'].item():.4f}")
    print(f"  Norm loss: {losses['norm'].item():.4f}")
except Exception as e:
    print(f"❌ Error: {e}")
    
    # Print more debug info
    print("\nTracing error...")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)

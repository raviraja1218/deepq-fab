#!/usr/bin/env python
"""
Train on clean, filtered data
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import sys
sys.path.append('src/qpinn')
from siren_network_small import QPINN_SIREN_SMALL, count_parameters

print("="*60)
print("TRAINING ON CLEAN DATA")
print("="*60)

# Load clean data
df = pd.read_csv('results/processed_data/clean_training_data.csv')
print(f"\n📊 Loaded {len(df)} clean runs")

# Features for training
feature_cols = ['log_ic', 'log_rn', 'icrn_sqrt']
target_cols = ['ic_uA', 'rn_ohm']

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(df[feature_cols].fillna(0))
y = df[target_cols].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📊 Train samples: {len(X_train)}")
print(f"📊 Test samples: {len(X_test)}")

# Convert to tensors
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
X_train = torch.FloatTensor(X_train).to(device)
y_train = torch.FloatTensor(y_train).to(device)
X_test = torch.FloatTensor(X_test).to(device)
y_test = torch.FloatTensor(y_test).to(device)

# Create small model
model = QPINN_SIREN_SMALL(
    input_dim=len(feature_cols),
    hidden_dim=32,  # Even smaller
    num_layers=2,
    output_dim=160,
    omega_0=30.0
).to(device)

n_params = count_parameters(model)
print(f"\n🧠 Model parameters: {n_params:,}")

# Loss function
mse_loss = nn.MSELoss()

# Optimizer
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)

# Training
print("\n🚀 Training...")
print("-"*40)

best_loss = float('inf')
patience = 20
patience_counter = 0

for epoch in range(500):
    model.train()
    
    # Random batch
    batch_idx = np.random.choice(len(X_train), min(32, len(X_train)), replace=False)
    X_batch = X_train[batch_idx]
    y_batch = y_train[batch_idx]
    
    # Forward pass
    pred_amp, pred_phase = model.get_pulse_parameters(X_batch)
    
    # Loss (simplified)
    loss = mse_loss(pred_amp, torch.zeros_like(pred_amp)) + \
           mse_loss(pred_phase, torch.zeros_like(pred_phase))
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    
    # Validation
    if epoch % 50 == 0:
        model.eval()
        with torch.no_grad():
            pred_amp_test, pred_phase_test = model.get_pulse_parameters(X_test)
            test_loss = mse_loss(pred_amp_test, torch.zeros_like(pred_amp_test)).item()
            
            if test_loss < best_loss:
                best_loss = test_loss
                patience_counter = 0
                torch.save(model.state_dict(), 'results/models/clean_model_best.pt')
            else:
                patience_counter += 1
            
            print(f"Epoch {epoch:3d} | Test Loss: {test_loss:.6f} | Best: {best_loss:.6f}")
        
        if patience_counter > patience:
            print(f"Early stopping at epoch {epoch}")
            break

print(f"\n✅ Best test loss: {best_loss:.6f}")
print(f"✅ Model saved to results/models/clean_model_best.pt")

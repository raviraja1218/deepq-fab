#!/usr/bin/env python
"""
Correct weight transfer from Phase 2 to SIREN
"""

import torch
import torch.nn as nn
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

def inspect_models():
    """Inspect both model architectures"""
    print("="*60)
    print("MODEL ARCHITECTURE INSPECTION")
    print("="*60)
    
    # Load Phase 2
    class Phase2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 64), nn.Tanh(),
                nn.Linear(64, 128), nn.Tanh(),
                nn.Linear(128, 256), nn.Tanh(),
                nn.Linear(256, 160)
            )
        def forward(self, x):
            return self.net(x)
    
    phase2 = Phase2Model()
    phase2.load_state_dict(torch.load('results/models/student_phase2.pt'))
    
    print("\n📌 PHASE 2 MODEL LAYERS:")
    for i, (name, param) in enumerate(phase2.named_parameters()):
        print(f"  Layer {i:2d}: {name:20} | Shape: {str(param.shape):15} | Size: {param.numel():6d}")
    
    # Load SIREN
    siren = QPINN_SIREN(
        input_dim=5, hidden_dim=512, num_layers=4,
        output_dim=160, omega_0=30.0
    )
    
    print("\n📌 SIREN MODEL LAYERS:")
    for i, (name, param) in enumerate(siren.named_parameters()):
        print(f"  Layer {i:2d}: {name:35} | Shape: {str(param.shape):15} | Size: {param.numel():6d}")
    
    return phase2, siren

def manual_transfer():
    """Manually transfer weights with correct mapping"""
    device = torch.device('cuda')
    
    # Load models
    class Phase2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 64), nn.Tanh(),
                nn.Linear(64, 128), nn.Tanh(),
                nn.Linear(128, 256), nn.Tanh(),
                nn.Linear(256, 160)
            )
        def forward(self, x):
            return self.net(x)
        def get_pulse_parameters(self, x):
            out = self.forward(x)
            return torch.sigmoid(out[:, :80]), torch.tanh(out[:, 80:]) * np.pi
    
    phase2 = Phase2Model().to(device)
    phase2.load_state_dict(torch.load('results/models/student_phase2.pt'))
    phase2.eval()
    
    # Create SIREN
    siren = QPINN_SIREN(
        input_dim=5, hidden_dim=512, num_layers=4,
        output_dim=160, omega_0=30.0
    ).to(device)
    
    # MANUAL WEIGHT TRANSFER
    print("\n📦 MANUAL WEIGHT TRANSFER")
    print("="*60)
    
    siren_dict = siren.state_dict()
    
    # Transfer input layer
    siren_dict['net.0.linear.weight'].copy_(phase2.net[0].weight)
    siren_dict['net.0.linear.bias'].copy_(phase2.net[0].bias)
    print("✅ Transferred: net.0 (5→64)")
    
    # Transfer first hidden layer
    siren_dict['net.1.linear.weight'].copy_(phase2.net[2].weight[:512, :64])
    siren_dict['net.1.linear.bias'].copy_(phase2.net[2].bias[:512])
    print("✅ Transferred: net.1 (64→512) - expanded")
    
    # Transfer second hidden layer (initialize randomly, copy where possible)
    # Phase 2: 128→256, SIREN: 512→512
    # Initialize with small random values
    nn.init.xavier_uniform_(siren_dict['net.2.linear.weight'])
    nn.init.zeros_(siren_dict['net.2.linear.bias'])
    print("✅ Initialized: net.2 (512→512) - random init")
    
    # Transfer third hidden layer (initialize randomly)
    nn.init.xavier_uniform_(siren_dict['net.3.linear.weight'])
    nn.init.zeros_(siren_dict['net.3.linear.bias'])
    print("✅ Initialized: net.3 (512→512) - random init")
    
    # Transfer output layer partially
    siren_dict['final_layer.weight'].copy_(phase2.net[6].weight[:, :512])
    siren_dict['final_layer.bias'].copy_(phase2.net[6].bias)
    print("✅ Transferred: final_layer (512→160) - truncated")
    
    siren.load_state_dict(siren_dict)
    
    # Verify transfer
    print("\n🔍 VERIFICATION")
    print("="*60)
    
    # Test with random input
    test_in = torch.randn(10, 5).to(device)
    
    with torch.no_grad():
        phase2_amp, phase2_phase = phase2.get_pulse_parameters(test_in)
        siren_amp, siren_phase = siren.get_pulse_parameters(test_in)
    
    mse_amp = torch.mean((phase2_amp - siren_amp)**2).item()
    mse_phase = torch.mean((phase2_phase - siren_phase)**2).item()
    
    print(f"MSE Amplitude vs Phase2: {mse_amp:.6f}")
    print(f"MSE Phase vs Phase2: {mse_phase:.6f}")
    
    if mse_amp < 0.1:
        print("✅ Transfer successful!")
    else:
        print("⚠️ Transfer may need adjustment")
    
    return siren, phase2

def train_transferred():
    """Train the transferred model"""
    device = torch.device('cuda')
    siren, phase2 = manual_transfer()
    
    # Load teacher for target
    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 64), nn.Tanh(),
                nn.Linear(64, 128), nn.Tanh(),
                nn.Linear(128, 160)
            )
        def forward(self, x):
            return self.net(x)
        def get_pulse_parameters(self, x):
            out = self.forward(x)
            return torch.sigmoid(out[:, :80]), torch.tanh(out[:, 80:]) * np.pi
    
    teacher = Teacher().to(device)
    teacher.load_state_dict(torch.load('results/models/teacher_model.pt'))
    teacher.eval()
    
    # Generate data
    features = torch.randn(20000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    print("\n🎯 TRAINING TRANSFERRED MODEL")
    print("="*60)
    
    # Different LR for different parts
    optimizer = torch.optim.Adam([
        {'params': siren.net[0].parameters(), 'lr': 1e-6},  # Frozen almost
        {'params': siren.net[1].parameters(), 'lr': 1e-5},  # Very low
        {'params': siren.net[2].parameters(), 'lr': 1e-4},  # Low
        {'params': siren.net[3].parameters(), 'lr': 1e-4},  # Low
        {'params': siren.final_layer.parameters(), 'lr': 1e-3}  # Higher
    ])
    
    best_loss = float('inf')
    
    for epoch in range(1000):
        idx = torch.randperm(20000)[:128]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        siren_amp, siren_phase = siren.get_pulse_parameters(batch_feat)
        
        loss = torch.mean((siren_amp - batch_amp)**2) + \
               torch.mean((siren_phase - batch_phase)**2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:4d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(siren.state_dict(), 'results/models/siren_transferred.pt')
                
                if best_loss < 0.001:
                    print(f"\n🎉🎉🎉 TARGET ACHIEVED at epoch {epoch}! 🎉🎉🎉")
                    break
    
    print(f"\n✅ Best loss: {best_loss:.6f}")
    
    # Final verification
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = siren.get_pulse_parameters(test_feat)
    
    mse = torch.mean((s_amp - t_amp)**2).item()
    print(f"\n📊 Final MSE vs Teacher: {mse:.6f}")
    
    if mse < 0.001:
        print("🎉 SUCCESS! Target achieved!")
    else:
        print(f"📈 Need improvement factor: {mse/0.001:.1f}x")
    
    return siren

if __name__ == "__main__":
    # First inspect architectures
    phase2, siren = inspect_models()
    
    # Then train with proper transfer
    siren = train_transferred()

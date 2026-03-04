#!/usr/bin/env python
"""
Final fine-tuning: Use Phase 2 weights to initialize SIREN
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

def transfer_weights(phase2_dict, siren_model):
    """Transfer weights from Phase 2 model to SIREN"""
    siren_dict = siren_model.state_dict()
    
    # Map Phase 2 layer names to SIREN layer names
    mapping = {
        'net.0.weight': 'net.0.linear.weight',
        'net.0.bias': 'net.0.linear.bias',
        'net.2.weight': 'net.1.linear.weight',
        'net.2.bias': 'net.1.linear.bias',
        'net.4.weight': 'net.2.linear.weight',
        'net.4.bias': 'net.2.linear.bias',
        'net.6.weight': 'net.3.linear.weight',
        'net.6.bias': 'net.3.linear.bias',
        'net.8.weight': 'final_layer.weight',
        'net.8.bias': 'final_layer.bias',
    }
    
    for phase2_name, siren_name in mapping.items():
        if phase2_name in phase2_dict and siren_name in siren_dict:
            if phase2_dict[phase2_name].shape == siren_dict[siren_name].shape:
                siren_dict[siren_name].copy_(phase2_dict[phase2_name])
                print(f"✅ Transferred: {phase2_name} -> {siren_name}")
    
    siren_model.load_state_dict(siren_dict)
    return siren_model

def main():
    device = torch.device('cuda')
    
    # Load teacher for verification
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
    
    # Load Phase 2 model (best so far: loss 0.0019)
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
    
    # Create SIREN model
    siren = QPINN_SIREN(
        input_dim=5,
        hidden_dim=512,
        num_layers=4,
        output_dim=160,
        omega_0=30.0
    ).to(device)
    
    # Transfer weights from Phase 2
    print("\n📦 Transferring Phase 2 weights to SIREN...")
    siren = transfer_weights(phase2.state_dict(), siren)
    
    # Generate training data
    features = torch.randn(20000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Phase 3.1: Fine-tune with very low learning rate
    print("\n🎯 PHASE 3.1: Fine-tuning SIREN (LR=1e-5)")
    print("="*60)
    
    optimizer = optim.Adam(siren.parameters(), lr=1e-5)
    best_loss = float('inf')
    
    for epoch in range(500):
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
        
        if epoch % 50 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:3d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(siren.state_dict(), 'results/models/siren_finetuned.pt')
    
    print(f"\n✅ Fine-tuned loss: {best_loss:.6f}")
    
    # Phase 3.2: Progressive unfreezing
    print("\n🎯 PHASE 3.2: Progressive unfreezing")
    print("="*60)
    
    # Freeze all layers first
    for param in siren.parameters():
        param.requires_grad = False
    
    # Unfreeze final layer
    for param in siren.final_layer.parameters():
        param.requires_grad = True
    
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, siren.parameters()), lr=1e-4)
    
    for epoch in range(200):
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
    
    # Unfreeze last hidden layer
    for param in siren.net[-1].parameters():
        param.requires_grad = True
    
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, siren.parameters()), lr=5e-5)
    
    for epoch in range(200):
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
    
    # Finally, unfreeze all
    for param in siren.parameters():
        param.requires_grad = True
    
    optimizer = optim.Adam(siren.parameters(), lr=1e-5)
    
    for epoch in range(300):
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
            print(f"Unfrozen all - Epoch {epoch:3d} | Loss: {loss.item():.6f}")
    
    # Final evaluation
    print("\n📊 FINAL EVALUATION")
    print("="*60)
    
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = siren.get_pulse_parameters(test_feat)
    
    mse = torch.mean((s_amp - t_amp)**2).item()
    mae = torch.mean(torch.abs(s_amp - t_amp)).item()
    
    print(f"Final MSE vs Teacher: {mse:.6f}")
    print(f"Final MAE vs Teacher: {mae:.6f}")
    
    if mse < 0.001:
        print("\n🎉🎉🎉 SUCCESS! Target achieved! 🎉🎉🎉")
        torch.save(siren.state_dict(), 'results/models/qpinn_target_achieved.pt')
    else:
        print(f"\n📈 Need to improve by factor: {mse/0.001:.1f}x")
    
    return siren

if __name__ == "__main__":
    siren = main()

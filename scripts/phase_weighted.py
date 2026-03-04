#!/usr/bin/env python
"""
Phase-weighted loss - Focus on phase error
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def train_phase_weighted():
    device = torch.device('cuda')
    
    # Load teacher and SIREN
    from src.qpinn.siren_network import QPINN_SIREN
    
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
    
    siren = QPINN_SIREN(
        input_dim=5, hidden_dim=512, num_layers=4,
        output_dim=160, omega_0=30.0
    ).to(device)
    
    # Load best weights so far
    siren.load_state_dict(torch.load('results/models/siren_transferred.pt'))
    
    # Generate data
    features = torch.randn(50000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Phase-focused optimizer
    optimizer = optim.AdamW([
        {'params': siren.net[0].parameters(), 'lr': 1e-6},
        {'params': siren.net[1].parameters(), 'lr': 1e-5},
        {'params': siren.net[2].parameters(), 'lr': 1e-4},
        {'params': siren.net[3].parameters(), 'lr': 1e-3},
        {'params': siren.final_layer.parameters(), 'lr': 1e-2}  # High LR for final layer
    ])
    
    # Phase error weighting - increases over time
    print("\n🎯 PHASE-WEIGHTED TRAINING")
    print("="*60)
    
    best_phase_error = float('inf')
    
    for epoch in range(1000):
        # Phase weight increases with epoch
        phase_weight = min(10.0, 1.0 + epoch / 50)  # 1 → 10 over 450 epochs
        
        idx = torch.randperm(50000)[:128]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        siren_amp, siren_phase = siren.get_pulse_parameters(batch_feat)
        
        amp_loss = torch.mean((siren_amp - batch_amp)**2)
        phase_loss = torch.mean((siren_phase - batch_phase)**2)
        
        # Phase-weighted total
        total_loss = amp_loss + phase_weight * phase_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(siren.parameters(), 1.0)
        optimizer.step()
        
        if epoch % 50 == 0:
            current_phase_error = phase_loss.item()
            print(f"Epoch {epoch:4d} | Phase Loss: {current_phase_error:.6f} | Weight: {phase_weight:.2f}")
            
            if current_phase_error < best_phase_error:
                best_phase_error = current_phase_error
                torch.save(siren.state_dict(), 'results/models/phase_weighted_best.pt')
                
                if best_phase_error < 0.001:
                    print(f"\n🎉 TARGET ACHIEVED at epoch {epoch}!")
                    break
    
    # Final evaluation
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = siren.get_pulse_parameters(test_feat)
    
    phase_mse = torch.mean((s_phase - t_phase)**2).item()
    print(f"\n📊 Final Phase MSE: {phase_mse:.6f}")
    
    if phase_mse < 0.001:
        print("🎉🎉🎉 SUCCESS! 🎉🎉🎉")
        torch.save(siren.state_dict(), 'results/models/qpinn_target_achieved.pt')
    
    return siren

if __name__ == "__main__":
    siren = train_phase_weighted()

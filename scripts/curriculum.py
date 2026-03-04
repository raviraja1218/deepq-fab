#!/usr/bin/env python
"""
Curriculum Learning - Start easy, gradually increase difficulty
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

def train_curriculum():
    device = torch.device('cuda')
    
    # Load teacher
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
    
    # Create SIREN
    siren = QPINN_SIREN(
        input_dim=5, hidden_dim=512, num_layers=4,
        output_dim=160, omega_0=30.0
    ).to(device)
    
    # Generate full dataset
    features = torch.randn(50000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Curriculum stages
    stages = [
        {'name': 'Easy', 'points': 10, 'noise': 0.1, 'lr': 0.01},
        {'name': 'Medium', 'points': 50, 'noise': 0.05, 'lr': 0.005},
        {'name': 'Hard', 'points': 80, 'noise': 0.02, 'lr': 0.001},
        {'name': 'Expert', 'points': 80, 'noise': 0.0, 'lr': 0.0005}
    ]
    
    print("\n🎯 CURRICULUM LEARNING")
    print("="*60)
    
    for stage_idx, stage in enumerate(stages):
        print(f"\n📌 Stage {stage_idx+1}: {stage['name']}")
        print("-"*40)
        
        optimizer = optim.AdamW(siren.parameters(), lr=stage['lr'], weight_decay=1e-5)
        
        # Reduce to fewer time points for easy stages
        n_points = stage['points']
        
        for epoch in range(500):
            idx = torch.randperm(50000)[:128]
            batch_feat = features[idx]
            
            # Get full teacher pulses
            full_amp = teacher_amp[idx]
            full_phase = teacher_phase[idx]
            
            # Subsample to current curriculum stage
            indices = torch.linspace(0, 79, n_points).long()
            subsampled_amp = full_amp[:, indices]
            subsampled_phase = full_phase[:, indices]
            
            # Student predictions
            student_amp, student_phase = siren.get_pulse_parameters(batch_feat)
            student_amp_sub = student_amp[:, indices]
            student_phase_sub = student_phase[:, indices]
            
            # Loss on subsampled points
            amp_loss = torch.mean((student_amp_sub - subsampled_amp)**2)
            phase_loss = torch.mean((student_phase_sub - subsampled_phase)**2)
            
            # Add noise for regularization
            if stage['noise'] > 0:
                amp_loss = amp_loss + stage['noise'] * torch.mean(student_amp**2)
                phase_loss = phase_loss + stage['noise'] * torch.mean(student_phase**2)
            
            total_loss = amp_loss + phase_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(siren.parameters(), 1.0)
            optimizer.step()
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch:3d} | Loss: {total_loss.item():.6f}")
        
        # Test full resolution after stage
        test_feat = torch.randn(1000, 5).to(device)
        with torch.no_grad():
            t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
            s_amp, s_phase = siren.get_pulse_parameters(test_feat)
        
        mse = torch.mean((s_amp - t_amp)**2).item() + torch.mean((s_phase - t_phase)**2).item()
        print(f"→ Full resolution MSE after stage: {mse:.6f}")
        
        if mse < 0.001:
            print(f"\n🎉 TARGET ACHIEVED at stage {stage_idx+1}!")
            torch.save(siren.state_dict(), 'results/models/curriculum_success.pt')
            break
    
    return siren

if __name__ == "__main__":
    siren = train_curriculum()

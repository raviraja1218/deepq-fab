#!/usr/bin/env python
"""
Force student to learn from perfect teacher
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

def main():
    device = torch.device('cuda')
    
    # Load perfect teacher
    class SimpleTeacher(nn.Module):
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
    
    teacher = SimpleTeacher().to(device)
    teacher.load_state_dict(torch.load('results/models/teacher_model.pt'))
    teacher.eval()
    
    # Create student (same architecture as before)
    student = QPINN_SIREN(
        input_dim=5, hidden_dim=1024, num_layers=6, 
        output_dim=160, omega_0=60.0
    ).to(device)
    
    # Force distillation - NO smoothness loss, ONLY teacher matching
    optimizer = optim.Adam(student.parameters(), lr=0.001)
    
    print("\n🎯 FORCED DISTILLATION TRAINING")
    print("="*60)
    
    # Generate fixed training data from teacher
    features = torch.randn(10000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    best_loss = float('inf')
    
    for epoch in range(1000):
        # Random batch
        idx = torch.randperm(10000)[:32]
        batch_feat = features[idx]
        batch_target_amp = teacher_amp[idx]
        batch_target_phase = teacher_phase[idx]
        
        # Student predictions
        student_amp, student_phase = student.get_pulse_parameters(batch_feat)
        
        # ONLY distillation loss - NO other terms!
        loss = torch.mean((student_amp - batch_target_amp)**2) + \
               torch.mean((student_phase - batch_target_phase)**2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:4d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(student.state_dict(), 'results/models/student_forced_best.pt')
                
                if best_loss < 0.001:
                    print(f"🎯 TARGET ACHIEVED: Loss < 0.001 at epoch {epoch}!")
                    break
    
    print(f"\n✅ Best forced student loss: {best_loss:.6f}")
    
    # Verify by comparing with teacher
    test_feat = torch.randn(100, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = student.get_pulse_parameters(test_feat)
    
    mse = torch.mean((s_amp - t_amp)**2).item()
    print(f"\n📊 Verification MSE vs Teacher: {mse:.6f}")
    
    if mse < 0.001:
        print("✅ Student successfully copied teacher!")

if __name__ == "__main__":
    main()

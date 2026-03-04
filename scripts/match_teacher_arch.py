#!/usr/bin/env python
"""
Match teacher architecture exactly - then gradually increase complexity
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

def create_matching_student():
    """Create student that exactly matches teacher architecture"""
    class MatchingStudent(nn.Module):
        def __init__(self):
            super().__init__()
            # EXACT same architecture as teacher
            self.net = nn.Sequential(
                nn.Linear(5, 64),
                nn.Tanh(),
                nn.Linear(64, 128),
                nn.Tanh(),
                nn.Linear(128, 160)
            )
            
        def forward(self, x):
            return self.net(x)
            
        def get_pulse_parameters(self, x):
            out = self.forward(x)
            amp = torch.sigmoid(out[:, :80])
            phase = torch.tanh(out[:, 80:]) * np.pi
            return amp, phase
    
    return MatchingStudent()

def progressive_training():
    """Train with progressively harder tasks"""
    device = torch.device('cuda')
    
    # Load perfect teacher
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
    
    # Phase 1: Train matching student (same architecture)
    print("\n📌 PHASE 1: Training student with identical architecture")
    print("="*60)
    
    student1 = create_matching_student().to(device)
    optimizer = optim.Adam(student1.parameters(), lr=0.001)
    
    # Generate training data
    features = torch.randn(10000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Train
    best_loss = float('inf')
    for epoch in range(500):
        idx = torch.randperm(10000)[:64]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        student_amp, student_phase = student1.get_pulse_parameters(batch_feat)
        
        loss = torch.mean((student_amp - batch_amp)**2) + \
               torch.mean((student_phase - batch_phase)**2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:3d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(student1.state_dict(), 'results/models/student_matching.pt')
    
    print(f"\n✅ Phase 1 best loss: {best_loss:.6f}")
    
    # Phase 2: Add one more layer
    print("\n📌 PHASE 2: Adding complexity gradually")
    print("="*60)
    
    class StudentPhase2(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 64),
                nn.Tanh(),
                nn.Linear(64, 128),
                nn.Tanh(),
                nn.Linear(128, 256),  # Extra layer
                nn.Tanh(),
                nn.Linear(256, 160)
            )
        def forward(self, x):
            return self.net(x)
        def get_pulse_parameters(self, x):
            out = self.forward(x)
            return torch.sigmoid(out[:, :80]), torch.tanh(out[:, 80:]) * np.pi
    
    student2 = StudentPhase2().to(device)
    # Initialize with phase 1 weights where possible
    student2_dict = student2.state_dict()
    pretrained = torch.load('results/models/student_matching.pt')
    
    # Copy matching layer weights
    for name, param in pretrained.items():
        if name in student2_dict and param.shape == student2_dict[name].shape:
            student2_dict[name].copy_(param)
    
    student2.load_state_dict(student2_dict)
    
    optimizer = optim.Adam(student2.parameters(), lr=0.0005)  # Lower LR
    
    best_loss = float('inf')
    for epoch in range(500):
        idx = torch.randperm(10000)[:64]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        student_amp, student_phase = student2.get_pulse_parameters(batch_feat)
        
        loss = torch.mean((student_amp - batch_amp)**2) + \
               torch.mean((student_phase - batch_phase)**2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:3d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(student2.state_dict(), 'results/models/student_phase2.pt')
    
    print(f"\n✅ Phase 2 best loss: {best_loss:.6f}")
    
    # Phase 3: Final SIREN architecture
    print("\n📌 PHASE 3: Final SIREN architecture")
    print("="*60)
    
    from src.qpinn.siren_network import QPINN_SIREN
    
    student3 = QPINN_SIREN(
        input_dim=5, hidden_dim=512, num_layers=4,
        output_dim=160, omega_0=30.0
    ).to(device)
    
    optimizer = optim.Adam(student3.parameters(), lr=0.0001)
    
    best_loss = float('inf')
    for epoch in range(1000):
        idx = torch.randperm(10000)[:64]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        student_amp, student_phase = student3.get_pulse_parameters(batch_feat)
        
        loss = torch.mean((student_amp - batch_amp)**2) + \
               torch.mean((student_phase - batch_phase)**2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:4d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(student3.state_dict(), 'results/models/student_final.pt')
                
                if best_loss < 0.001:
                    print(f"🎯 TARGET ACHIEVED at epoch {epoch}!")
                    break
    
    print(f"\n✅ Final best loss: {best_loss:.6f}")
    
    # Final verification
    print("\n📊 FINAL VERIFICATION")
    print("="*60)
    
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = student3.get_pulse_parameters(test_feat)
    
    mse = torch.mean((s_amp - t_amp)**2).item()
    mae = torch.mean(torch.abs(s_amp - t_amp)).item()
    
    print(f"MSE vs Teacher: {mse:.6f}")
    print(f"MAE vs Teacher: {mae:.6f}")
    
    if mse < 0.001:
        print("✅🎉 SUCCESS! Student has learned teacher's knowledge!")
    
    # Plot comparison
    plt.figure(figsize=(15, 5))
    
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.plot(t_amp[i].cpu().numpy(), 'b-', label='Teacher', alpha=0.7)
        plt.plot(s_amp[i].cpu().numpy(), 'r--', label='Student', alpha=0.7)
        plt.title(f'Sample {i+1} Amplitude')
        plt.xlabel('Time')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/teacher_student_comparison.png', dpi=300)
    print("\n✅ Comparison plot saved")

if __name__ == "__main__":
    progressive_training()

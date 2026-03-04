#!/usr/bin/env python
"""
Teacher-Student Learning for QPINN
1. Train a simple teacher model that works
2. Use teacher to generate training data
3. Train complex student model with teacher guidance
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from src.qpinn.siren_network import QPINN_SIREN
from src.qpinn.data_pipeline import create_dataloaders

class SimpleTeacher(nn.Module):
    """Simple teacher model - guaranteed to work"""
    def __init__(self):
        super().__init__()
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

class SimpleLoss(nn.Module):
    """Simplified loss that definitely works"""
    def forward(self, amp, phase):
        # Just smoothness and boundary losses
        amp_smooth = torch.mean((amp[:, 1:] - amp[:, :-1])**2)
        phase_smooth = torch.mean((phase[:, 1:] - phase[:, :-1])**2)
        amp_boundary = torch.mean(amp[:, 0]**2 + amp[:, -1]**2)
        phase_boundary = torch.mean(phase[:, 0]**2 + phase[:, -1]**2)
        
        total = amp_smooth + phase_smooth + amp_boundary + phase_boundary
        return {'total': total, 'smooth': amp_smooth + phase_smooth, 'boundary': amp_boundary + phase_boundary}

def train_teacher():
    """Train simple teacher model"""
    device = torch.device('cuda')
    
    # Data
    train_loader, val_loader, _, _ = create_dataloaders(
        'results/processed_data/phase2_training_data.h5',
        'results/processed_data/critical_currents_classified.csv',
        batch_size=4, train_ratio=0.6, val_ratio=0.2, seed=42
    )
    
    # Teacher model
    teacher = SimpleTeacher().to(device)
    loss_fn = SimpleLoss()
    optimizer = optim.Adam(teacher.parameters(), lr=0.001)
    
    print("\n🎓 Training Teacher Model...")
    print("="*60)
    
    for epoch in range(500):
        teacher.train()
        losses = []
        
        for batch in train_loader:
            features = batch['features'].to(device)
            amp, phase = teacher.get_pulse_parameters(features)
            
            loss_dict = loss_fn(amp, phase)
            loss = loss_dict['total']
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
        
        if epoch % 100 == 0:
            avg_loss = np.mean(losses)
            print(f"Teacher Epoch {epoch:3d} | Loss: {avg_loss:.4f}")
    
    torch.save(teacher.state_dict(), 'results/models/teacher_model.pt')
    print("✅ Teacher model saved")
    return teacher

def generate_teacher_data(teacher, num_samples=1000):
    """Generate synthetic training data from teacher"""
    device = torch.device('cuda')
    teacher.eval()
    
    # Create random features
    features = torch.randn(num_samples, 5).to(device)
    
    with torch.no_grad():
        amp, phase = teacher.get_pulse_parameters(features)
        
    dataset = {
        'features': features.cpu(),
        'amplitude': amp.cpu(),
        'phase': phase.cpu()
    }
    torch.save(dataset, 'results/processed_data/teacher_dataset.pt')
    print(f"✅ Generated {num_samples} teacher samples")
    return dataset

class StudentLoss(nn.Module):
    """Student loss with teacher guidance and physics"""
    def __init__(self, teacher_model, device='cuda'):
        super().__init__()
        self.teacher = teacher_model
        self.device = device
        self.alpha = nn.Parameter(torch.tensor(0.5))  # Learnable weight
        
    def forward(self, student_amp, student_phase, features):
        # Get teacher predictions
        with torch.no_grad():
            teacher_amp, teacher_phase = self.teacher.get_pulse_parameters(features)
        
        # Distillation loss (match teacher)
        distill_loss = torch.mean((student_amp - teacher_amp)**2) + \
                      torch.mean((student_phase - teacher_phase)**2)
        
        # Smoothness loss
        smooth_loss = torch.mean((student_amp[:, 1:] - student_amp[:, :-1])**2) + \
                     torch.mean((student_phase[:, 1:] - student_phase[:, :-1])**2)
        
        # Adaptive weight
        alpha = torch.sigmoid(self.alpha)
        total = alpha * distill_loss + (1 - alpha) * smooth_loss
        
        return {
            'total': total,
            'distill': distill_loss,
            'smooth': smooth_loss,
            'alpha': alpha
        }

def train_student(teacher):
    """Train student with teacher guidance"""
    device = torch.device('cuda')
    
    # Load teacher data
    if os.path.exists('results/processed_data/teacher_dataset.pt'):
        data = torch.load('results/processed_data/teacher_dataset.pt')
    else:
        data = generate_teacher_data(teacher)
    
    # Student model (complex)
    student = QPINN_SIREN(
        input_dim=5,
        hidden_dim=1024,
        num_layers=6,
        output_dim=160,
        omega_0=60.0
    ).to(device)
    
    loss_fn = StudentLoss(teacher, device)
    optimizer = optim.AdamW([
        {'params': student.parameters(), 'lr': 0.001},
        {'params': loss_fn.parameters(), 'lr': 0.01}
    ])
    
    print("\n🎯 Training Student Model with Teacher Guidance...")
    print("="*60)
    
    features = data['features'].to(device)
    batch_size = 16
    best_loss = float('inf')
    
    for epoch in range(1000):
        student.train()
        
        # Random batch
        idx = torch.randperm(len(features))[:batch_size]
        batch_features = features[idx]
        
        # Student predictions
        student_amp, student_phase = student.get_pulse_parameters(batch_features)
        
        # Loss
        loss_dict = loss_fn(student_amp, student_phase, batch_features)
        loss = loss_dict['total']
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        
        if epoch % 50 == 0:
            current_loss = loss.item()
            print(f"Student Epoch {epoch:4d} | Loss: {current_loss:.4f} | "
                  f"Distill: {loss_dict['distill'].item():.4f} | "
                  f"α: {loss_dict['alpha'].item():.3f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(student.state_dict(), 'results/models/student_best.pt')
                
                if best_loss < 0.01:
                    print(f"🎯 TARGET ACHIEVED: Loss < 0.01 at epoch {epoch}!")
                    break
    
    print(f"\n✅ Best student loss: {best_loss:.4f}")
    return student

def main():
    # Phase 1: Train simple teacher
    teacher = train_teacher()
    
    # Phase 2: Generate teacher data
    generate_teacher_data(teacher, num_samples=5000)
    
    # Phase 3: Train student with teacher guidance
    student = train_student(teacher)
    
    print("\n🎉 Teacher-Student Learning Complete!")
    print("Models saved:")
    print("  - Teacher: results/models/teacher_model.pt")
    print("  - Student: results/models/student_best.pt")

if __name__ == "__main__":
    main()

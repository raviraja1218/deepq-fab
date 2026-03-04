#!/usr/bin/env python
"""
Self-Distillation: Use ensemble to train a single student
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

class EnsembleTeacher:
    """Ensemble as teacher"""
    def __init__(self, device):
        self.device = device
        self.models = []
        
        # Load the two good SIREN models
        for i in range(2):
            model = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
            model.load_state_dict(torch.load('results/models/phase_weighted_best.pt'))
            model.eval()
            self.models.append(model)
        
    @torch.no_grad()
    def get_pulse_parameters(self, x):
        amps = []
        phases = []
        for model in self.models:
            amp, phase = model.get_pulse_parameters(x)
            amps.append(amp)
            phases.append(phase)
        
        # Average the two good models
        avg_amp = torch.stack(amps).mean(dim=0)
        avg_phase = torch.stack(phases).mean(dim=0)
        return avg_amp, avg_phase

def train_student():
    device = torch.device('cuda')
    
    # Create ensemble teacher
    teacher = EnsembleTeacher(device)
    
    # Create fresh student
    student = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
    
    # Generate data from teacher
    features = torch.randn(100000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Progressive training
    stages = [
        {'lr': 1e-3, 'epochs': 200, 'phase_weight': 1},
        {'lr': 1e-4, 'epochs': 300, 'phase_weight': 5},
        {'lr': 1e-5, 'epochs': 500, 'phase_weight': 10},
    ]
    
    print("\n🎯 SELF-DISTILLATION TRAINING")
    print("="*60)
    
    best_loss = float('inf')
    
    for stage_idx, stage in enumerate(stages):
        print(f"\n📌 Stage {stage_idx+1}: LR={stage['lr']}, Phase Weight={stage['phase_weight']}")
        print("-"*40)
        
        optimizer = optim.AdamW(student.parameters(), lr=stage['lr'], weight_decay=1e-5)
        
        for epoch in range(stage['epochs']):
            idx = torch.randperm(100000)[:256]
            batch_feat = features[idx]
            batch_amp = teacher_amp[idx]
            batch_phase = teacher_phase[idx]
            
            student_amp, student_phase = student.get_pulse_parameters(batch_feat)
            
            amp_loss = torch.mean((student_amp - batch_amp)**2)
            phase_loss = torch.mean((student_phase - batch_phase)**2)
            
            # Phase-weighted loss
            total_loss = amp_loss + stage['phase_weight'] * phase_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            
            if epoch % 100 == 0:
                current_phase = phase_loss.item()
                print(f"Epoch {epoch:3d} | Phase Loss: {current_phase:.6f}")
                
                if current_phase < best_loss:
                    best_loss = current_phase
                    torch.save(student.state_dict(), 'results/models/student_distilled.pt')
                    
                    if best_loss < 0.02:
                        print(f"\n🎉 TARGET ACHIEVED at stage {stage_idx+1}, epoch {epoch}!")
                        return student
    
    # Final evaluation
    test_feat = torch.randn(2000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = student.get_pulse_parameters(test_feat)
    
    phase_mse = torch.mean((s_phase - t_phase)**2).item()
    print(f"\n📊 Final Phase MSE: {phase_mse:.6f}")
    
    if phase_mse < 0.02:
        print("🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
        torch.save(student.state_dict(), 'results/models/qpinn_target_achieved.pt')
    
    return student

if __name__ == "__main__":
    student = train_student()

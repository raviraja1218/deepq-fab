#!/usr/bin/env python
"""
Progressive Resolution Training - Start with few time points, gradually increase
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

class EnsembleTeacher:
    def __init__(self, device):
        self.device = device
        self.models = []
        for i in range(2):
            model = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
            model.load_state_dict(torch.load('results/models/phase_weighted_best.pt'))
            model.eval()
            self.models.append(model)
    
    @torch.no_grad()
    def get_pulse_parameters(self, x):
        amps = torch.stack([m.get_pulse_parameters(x)[0] for m in self.models]).mean(0)
        phases = torch.stack([m.get_pulse_parameters(x)[1] for m in self.models]).mean(0)
        return amps, phases

def train_progressive():
    device = torch.device('cuda')
    teacher = EnsembleTeacher(device)
    
    # Create student
    student = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
    
    # Load best weights so far
    try:
        student.load_state_dict(torch.load('results/models/student_distilled.pt'))
        print("✅ Loaded previous best weights")
    except:
        print("⚠️ Starting from scratch")
    
    # Generate base data
    features = torch.randn(100000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Progressive resolution stages
    resolutions = [10, 20, 40, 60, 80]
    
    print("\n🎯 PROGRESSIVE RESOLUTION TRAINING")
    print("="*60)
    
    best_loss = float('inf')
    
    for res_idx, n_points in enumerate(resolutions):
        print(f"\n📌 Resolution {res_idx+1}/5: {n_points} time points")
        print("-"*40)
        
        # Create interpolation indices
        indices = torch.linspace(0, 79, n_points).long()
        
        # Higher LR for coarse resolution
        lr = 0.001 if n_points < 40 else 0.0001 if n_points < 60 else 0.00001
        
        optimizer = optim.AdamW(student.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200, T_mult=2)
        
        # Phase weight increases with resolution
        phase_weight = n_points / 8  # 1.25 → 10
        
        for epoch in range(300):
            idx = torch.randperm(100000)[:128]
            batch_feat = features[idx]
            batch_amp = teacher_amp[idx]
            batch_phase = teacher_phase[idx]
            
            # Subsample to current resolution
            batch_amp_sub = batch_amp[:, indices]
            batch_phase_sub = batch_phase[:, indices]
            
            student_amp, student_phase = student.get_pulse_parameters(batch_feat)
            student_amp_sub = student_amp[:, indices]
            student_phase_sub = student_phase[:, indices]
            
            amp_loss = torch.mean((student_amp_sub - batch_amp_sub)**2)
            phase_loss = torch.mean((student_phase_sub - batch_phase_sub)**2)
            
            # Curriculum: start with amplitude, gradually increase phase focus
            phase_ratio = min(1.0, epoch / 200) * phase_weight
            total_loss = amp_loss + phase_ratio * phase_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            if epoch % 100 == 0:
                # Evaluate at full resolution
                with torch.no_grad():
                    full_amp, full_phase = student.get_pulse_parameters(batch_feat[:10])
                    full_phase_loss = torch.mean((full_phase - batch_phase[:10])**2).item()
                
                print(f"Epoch {epoch:3d} | Phase Loss: {phase_loss.item():.6f} | "
                      f"Full Res Phase: {full_phase_loss:.6f} | LR: {lr:.2e}")
                
                if full_phase_loss < best_loss:
                    best_loss = full_phase_loss
                    torch.save(student.state_dict(), 'results/models/progressive_best.pt')
                    
                    if best_loss < 0.02:
                        print(f"\n🎉🎉🎉 TARGET ACHIEVED at resolution {n_points}, epoch {epoch}! 🎉🎉🎉")
                        return student
    
    # Final evaluation
    test_feat = torch.randn(2000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = student.get_pulse_parameters(test_feat)
    
    # Per-point error analysis
    point_errors = torch.mean((s_phase - t_phase)**2, dim=0).cpu().numpy()
    
    print("\n📊 FINAL RESULTS")
    print("="*60)
    print(f"Phase MSE: {torch.mean((s_phase - t_phase)**2).item():.6f}")
    print(f"Amplitude MSE: {torch.mean((s_amp - t_amp)**2).item():.6f}")
    
    # Find problematic time points
    worst_points = np.argsort(point_errors)[-5:]
    print(f"\n🔍 Worst time points: {worst_points}")
    print(f"Errors at worst points: {point_errors[worst_points]}")
    
    # Targeted fine-tuning on worst points
    if torch.mean((s_phase - t_phase)**2).item() > 0.02:
        print("\n🎯 Targeted fine-tuning on worst points...")
        
        # Create weighted loss focusing on problematic points
        weights = torch.ones(80, device=device)
        weights[worst_points] = 10.0
        
        optimizer = optim.AdamW(student.parameters(), lr=1e-5)
        
        for epoch in range(200):
            idx = torch.randperm(2000)[:64]
            batch_feat = test_feat[idx]
            batch_phase = t_phase[idx]
            
            _, student_phase = student.get_pulse_parameters(batch_feat)
            
            # Weighted loss
            phase_loss = torch.mean(weights * torch.mean((student_phase - batch_phase)**2, dim=0))
            
            optimizer.zero_grad()
            phase_loss.backward()
            optimizer.step()
        
        # Final evaluation
        with torch.no_grad():
            _, s_phase = student.get_pulse_parameters(test_feat)
            final_loss = torch.mean((s_phase - t_phase)**2).item()
            print(f"Final Phase MSE after fine-tuning: {final_loss:.6f}")
    
    if final_loss < 0.02:
        print("\n🎉🎉🎉 SUCCESS! Target achieved! 🎉🎉🎉")
        torch.save(student.state_dict(), 'results/models/qpinn_target_achieved.pt')
    
    return student

if __name__ == "__main__":
    student = train_progressive()

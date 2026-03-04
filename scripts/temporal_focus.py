#!/usr/bin/env python
"""
Temporal Focused Learning - Focus on problematic time regions
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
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

def train_temporal():
    device = torch.device('cuda')
    teacher = EnsembleTeacher(device)
    
    # Create student
    student = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
    student.load_state_dict(torch.load('results/models/progressive_best.pt'))
    
    # Generate evaluation data
    test_feat = torch.randn(5000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = student.get_pulse_parameters(test_feat)
    
    # Calculate per-time-point errors
    point_errors = torch.mean((s_phase - t_phase)**2, dim=0).cpu().numpy()
    
    # Identify temporal regions
    early_region = slice(0, 20)    # First 20 points
    mid_region = slice(20, 60)      # Middle 40 points
    late_region = slice(60, 80)      # Last 20 points
    
    print("\n📊 TEMPORAL ERROR ANALYSIS")
    print("="*60)
    print(f"Early region (0-19): {point_errors[early_region].mean():.6f}")
    print(f"Mid region (20-59): {point_errors[mid_region].mean():.6f}")
    print(f"Late region (60-79): {point_errors[late_region].mean():.6f}")
    
    # Create temporal weights
    weights = torch.ones(80, device=device)
    weights[late_region] = 5.0    # 5× weight on late region
    weights[78:80] = 10.0          # 10× weight on very end
    
    print(f"\n🎯 Temporal weights: Early:1x, Mid:1x, Late:5x, End:10x")
    
    # Generate training data
    features = torch.randn(100000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Phase 1: Focus on late region
    print("\n📌 PHASE 1: Late Region Focus")
    print("-"*40)
    
    optimizer = optim.AdamW(student.parameters(), lr=1e-5)
    
    for epoch in range(500):
        idx = torch.randperm(100000)[:128]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        student_amp, student_phase = student.get_pulse_parameters(batch_feat)
        
        # Weighted loss
        amp_loss = torch.mean((student_amp - batch_amp)**2)
        phase_loss = torch.mean(weights * torch.mean((student_phase - batch_phase)**2, dim=0))
        
        # Focus 90% on phase
        total_loss = amp_loss + 10 * phase_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
        optimizer.step()
        
        if epoch % 100 == 0:
            # Evaluate
            with torch.no_grad():
                _, s_phase_test = student.get_pulse_parameters(test_feat)
                late_error = torch.mean((s_phase_test[:, 60:] - t_phase[:, 60:])**2).item()
                total_error = torch.mean((s_phase_test - t_phase)**2).item()
            
            print(f"Epoch {epoch:3d} | Late Error: {late_error:.6f} | Total: {total_error:.6f}")
            
            if total_error < 0.05:
                print(f"\n🎉 MILESTONE: Total Error < 0.05 at epoch {epoch}!")
    
    # Phase 2: Adaptive weighting based on current errors
    print("\n📌 PHASE 2: Adaptive Temporal Weighting")
    print("-"*40)
    
    for cycle in range(5):
        # Recalculate errors
        with torch.no_grad():
            _, s_phase = student.get_pulse_parameters(test_feat)
            current_errors = torch.mean((s_phase - t_phase)**2, dim=0)
        
        # Update weights based on current errors (higher weight on larger errors)
        adaptive_weights = current_errors / current_errors.mean()
        adaptive_weights = torch.clamp(adaptive_weights, 0.5, 5.0)
        
        print(f"\nCycle {cycle+1}: Adaptive weights - min:{adaptive_weights.min():.2f}, max:{adaptive_weights.max():.2f}")
        
        optimizer = optim.AdamW(student.parameters(), lr=1e-5)
        
        for epoch in range(200):
            idx = torch.randperm(100000)[:128]
            batch_feat = features[idx]
            batch_phase = teacher_phase[idx]
            
            _, student_phase = student.get_pulse_parameters(batch_feat)
            
            # Adaptive weighted loss
            phase_loss = torch.mean(adaptive_weights * torch.mean((student_phase - batch_phase)**2, dim=0))
            
            optimizer.zero_grad()
            phase_loss.backward()
            optimizer.step()
    
    # Final evaluation
    print("\n📊 FINAL EVALUATION")
    print("="*60)
    
    with torch.no_grad():
        _, s_phase = student.get_pulse_parameters(test_feat)
        
        # Region-wise errors
        early_error = torch.mean((s_phase[:, 0:20] - t_phase[:, 0:20])**2).item()
        mid_error = torch.mean((s_phase[:, 20:60] - t_phase[:, 20:60])**2).item()
        late_error = torch.mean((s_phase[:, 60:80] - t_phase[:, 60:80])**2).item()
        total_error = torch.mean((s_phase - t_phase)**2).item()
        
        print(f"Early region (0-19): {early_error:.6f}")
        print(f"Mid region (20-59): {mid_error:.6f}")
        print(f"Late region (60-79): {late_error:.6f}")
        print(f"TOTAL ERROR: {total_error:.6f}")
    
    # Visualize
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    sample_idx = 0
    plt.plot(t_phase[sample_idx].cpu().numpy(), 'b-', label='Teacher', linewidth=2)
    plt.plot(s_phase[sample_idx].cpu().numpy(), 'r--', label='Student', linewidth=2)
    plt.axvspan(60, 80, alpha=0.2, color='yellow', label='Focus Region')
    plt.xlabel('Time Point')
    plt.ylabel('Phase (rad)')
    plt.legend()
    plt.title('Phase Prediction - Sample')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    errors = torch.mean((s_phase - t_phase)**2, dim=0).cpu().numpy()
    plt.plot(errors, 'k-', linewidth=2)
    plt.axvspan(60, 80, alpha=0.2, color='yellow')
    plt.xlabel('Time Point')
    plt.ylabel('MSE')
    plt.title('Per-Point Error Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/temporal_analysis.png', dpi=300)
    print("\n✅ Temporal analysis plot saved")
    
    if total_error < 0.02:
        print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
        torch.save(student.state_dict(), 'results/models/qpinn_target_achieved.pt')
    else:
        print(f"\n📈 Need improvement factor: {total_error/0.02:.1f}x")
    
    return student

if __name__ == "__main__":
    student = train_temporal()

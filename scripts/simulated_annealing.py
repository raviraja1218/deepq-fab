#!/usr/bin/env python
"""
Simulated Annealing + Random Restarts to escape local minimum
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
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

def add_noise_to_model(model, noise_level):
    """Add Gaussian noise to model parameters"""
    with torch.no_grad():
        for param in model.parameters():
            noise = torch.randn_like(param) * noise_level * param.std()
            param.add_(noise)

def train_with_annealing():
    device = torch.device('cuda')
    teacher = EnsembleTeacher(device)
    
    # Generate fixed datasets
    train_features = torch.randn(100000, 5).to(device)
    val_features = torch.randn(10000, 5).to(device)
    
    with torch.no_grad():
        train_amp, train_phase = teacher.get_pulse_parameters(train_features)
        val_amp, val_phase = teacher.get_pulse_parameters(val_features)
    
    best_overall_loss = float('inf')
    best_overall_model = None
    
    # Random restarts
    for restart in range(10):
        print(f"\n{'='*60}")
        print(f"🔄 RANDOM RESTART {restart + 1}/10")
        print('='*60)
        
        # Create fresh student
        student = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
        
        # Initialize with small random noise
        add_noise_to_model(student, 0.1)
        
        # Simulated annealing parameters
        temperature = 1.0
        cooling_rate = 0.95
        best_loss = float('inf')
        best_state = None
        
        for epoch in range(500):
            # Training step
            student.train()
            idx = torch.randperm(100000)[:256]
            batch_feat = train_features[idx]
            batch_phase = train_phase[idx]
            
            _, student_phase = student.get_pulse_parameters(batch_feat)
            loss = torch.mean((student_phase - batch_phase)**2)
            
            optimizer = optim.AdamW(student.parameters(), lr=1e-4 * temperature)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            
            # Validation
            student.eval()
            with torch.no_grad():
                _, val_phase = student.get_pulse_parameters(val_features)
                val_loss = torch.mean((val_phase - val_phase)**2).item()
            
            # Simulated annealing - accept worse solutions with probability
            if val_loss < best_loss or np.random.random() < np.exp((best_loss - val_loss) / temperature):
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = copy.deepcopy(student.state_dict())
            else:
                # Revert to best state
                student.load_state_dict(best_state)
            
            # Cool down
            temperature *= cooling_rate
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch:3d} | Loss: {val_loss:.6f} | Temp: {temperature:.3f}")
                
                if val_loss < 0.05:
                    print(f"🎉 MILESTONE: Loss < 0.05 at restart {restart}, epoch {epoch}!")
        
        print(f"\n📊 Restart {restart + 1} best loss: {best_loss:.6f}")
        
        if best_loss < best_overall_loss:
            best_overall_loss = best_loss
            best_overall_model = best_state
            torch.save(best_state, 'results/models/annealing_best.pt')
            
            if best_loss < 0.02:
                print(f"\n🎉🎉🎉 TARGET ACHIEVED in restart {restart + 1}! 🎉🎉🎉")
                break
    
    # Final evaluation
    print("\n" + "="*60)
    print("🎯 FINAL EVALUATION")
    print("="*60)
    
    student.load_state_dict(best_overall_model)
    
    with torch.no_grad():
        _, final_phase = student.get_pulse_parameters(val_features)
        final_loss = torch.mean((final_phase - val_phase)**2).item()
        
        # Region-wise analysis
        early_loss = torch.mean((final_phase[:, :20] - val_phase[:, :20])**2).item()
        mid_loss = torch.mean((final_phase[:, 20:60] - val_phase[:, 20:60])**2).item()
        late_loss = torch.mean((final_phase[:, 60:] - val_phase[:, 60:])**2).item()
    
    print(f"\n📊 Final Results:")
    print(f"  Early region (0-19): {early_loss:.6f}")
    print(f"  Mid region (20-59): {mid_loss:.6f}")
    print(f"  Late region (60-79): {late_loss:.6f}")
    print(f"  TOTAL LOSS: {final_loss:.6f}")
    
    if final_loss < 0.02:
        print("\n🎉🎉🎉 SUCCESS! Target achieved! 🎉🎉🎉")
        torch.save(best_overall_model, 'results/models/qpinn_target_achieved.pt')
    else:
        print(f"\n📈 Need improvement factor: {final_loss/0.02:.1f}x")
    
    return student

if __name__ == "__main__":
    student = train_with_annealing()

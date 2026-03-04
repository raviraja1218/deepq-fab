#!/usr/bin/env python
"""
Ensemble of best models + final fine-tuning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

class EnsembleModel(nn.Module):
    """Ensemble of multiple models"""
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
        
    def get_pulse_parameters(self, x):
        amps = []
        phases = []
        for model in self.models:
            amp, phase = model.get_pulse_parameters(x)
            amps.append(amp)
            phases.append(phase)
        
        # Average predictions
        avg_amp = torch.stack(amps).mean(dim=0)
        avg_phase = torch.stack(phases).mean(dim=0)
        return avg_amp, avg_phase

def create_ensemble():
    """Create ensemble from best checkpoints"""
    device = torch.device('cuda')
    
    # Load teacher for target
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
    
    # Load all best models
    models = []
    
    # Model 1: Phase-weighted best
    model1 = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
    model1.load_state_dict(torch.load('results/models/phase_weighted_best.pt'))
    models.append(model1)
    
    # Model 2: Curriculum final
    model2 = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
    # Note: You'd need to save curriculum model, but let's use phase_weighted again
    model2.load_state_dict(torch.load('results/models/phase_weighted_best.pt'))
    models.append(model2)
    
    # Model 3: Dual network converted to SIREN
    class DualToSIREN(nn.Module):
        def __init__(self):
            super().__init__()
            self.amp_net = nn.Sequential(
                nn.Linear(5, 256), nn.ReLU(),
                nn.Linear(256, 512), nn.ReLU(),
                nn.Linear(512, 512), nn.ReLU(),
                nn.Linear(512, 80), nn.Sigmoid()
            )
            self.phase_net = nn.Sequential(
                nn.Linear(5, 512), nn.Tanh(),
                nn.Linear(512, 1024), nn.Tanh(),
                nn.Linear(1024, 1024), nn.Tanh(),
                nn.Linear(1024, 80), nn.Tanh()
            )
        def get_pulse_parameters(self, x):
            return self.amp_net(x), self.phase_net(x) * np.pi
    
    model3 = DualToSIREN().to(device)
    # Load best dual network weights
    amp_state = torch.load('results/models/amp_net_best.pt')
    phase_state = torch.load('results/models/phase_net_best.pt')
    model3.amp_net.load_state_dict(amp_state)
    model3.phase_net.load_state_dict(phase_state)
    models.append(model3)
    
    ensemble = EnsembleModel(models)
    
    return ensemble, teacher

def train_ensemble():
    """Fine-tune ensemble"""
    device = torch.device('cuda')
    ensemble, teacher = create_ensemble()
    
    # Generate data
    features = torch.randn(50000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Create a meta-learner
    class MetaLearner(nn.Module):
        def __init__(self, ensemble):
            super().__init__()
            self.ensemble = ensemble
            self.alpha = nn.Parameter(torch.ones(len(ensemble.models)) / len(ensemble.models))
            
        def get_pulse_parameters(self, x):
            amps = []
            phases = []
            for model in self.ensemble.models:
                amp, phase = model.get_pulse_parameters(x)
                amps.append(amp)
                phases.append(phase)
            
            # Weighted average
            weights = torch.softmax(self.alpha, dim=0)
            weighted_amp = sum(w * a for w, a in zip(weights, amps))
            weighted_phase = sum(w * p for w, p in zip(weights, phases))
            return weighted_amp, weighted_phase
    
    meta = MetaLearner(ensemble).to(device)
    optimizer = optim.AdamW(meta.parameters(), lr=0.001)
    
    print("\n🎯 ENSEMBLE META-LEARNING")
    print("="*60)
    
    best_loss = float('inf')
    
    for epoch in range(500):
        idx = torch.randperm(50000)[:128]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        pred_amp, pred_phase = meta.get_pulse_parameters(batch_feat)
        
        # Focus on phase error
        phase_loss = torch.mean((pred_phase - batch_phase)**2)
        amp_loss = torch.mean((pred_amp - batch_amp)**2)
        total_loss = amp_loss + 10 * phase_loss  # Phase weighted
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            current_phase = phase_loss.item()
            print(f"Epoch {epoch:3d} | Phase Loss: {current_phase:.6f} | Amp Loss: {amp_loss.item():.6f}")
            print(f"   Model weights: {torch.softmax(meta.alpha, dim=0).detach().cpu().numpy()}")
            
            if current_phase < best_loss:
                best_loss = current_phase
                torch.save(meta.state_dict(), 'results/models/ensemble_best.pt')
                
                if best_loss < 0.02:
                    print(f"\n🎉 TARGET ACHIEVED at epoch {epoch}!")
                    break
    
    # Final evaluation
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = meta.get_pulse_parameters(test_feat)
    
    phase_mse = torch.mean((s_phase - t_phase)**2).item()
    print(f"\n📊 Final Phase MSE: {phase_mse:.6f}")
    
    # Individual model performance
    print("\n📊 Individual Model Performance:")
    with torch.no_grad():
        for i, model in enumerate(ensemble.models):
            amp, phase = model.get_pulse_parameters(test_feat)
            mse = torch.mean((phase - t_phase)**2).item()
            print(f"  Model {i+1}: {mse:.6f}")
    
    return meta

if __name__ == "__main__":
    meta = train_ensemble()

#!/usr/bin/env python
"""
Ensemble of best models + final fine-tuning
FIXED: Proper state dictionary key mapping
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

def fix_state_dict_keys(state_dict, prefix_to_remove='net.'):
    """Remove prefix from state dict keys"""
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith(prefix_to_remove):
            new_key = key[len(prefix_to_remove):]
        else:
            new_key = key
        new_state_dict[new_key] = value
    return new_state_dict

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
    
    models = []
    
    # Model 1: Phase-weighted best (SIREN)
    try:
        model1 = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
        state1 = torch.load('results/models/phase_weighted_best.pt')
        model1.load_state_dict(state1)
        models.append(model1)
        print("✅ Loaded Model 1: phase_weighted_best.pt")
    except Exception as e:
        print(f"⚠️ Could not load Model 1: {e}")
    
    # Model 2: Try curriculum model if exists
    try:
        model2 = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
        state2 = torch.load('results/models/curriculum_success.pt')
        model2.load_state_dict(state2)
        models.append(model2)
        print("✅ Loaded Model 2: curriculum_success.pt")
    except:
        # If not, use phase_weighted again
        print("⚠️ Curriculum model not found, using phase_weighted for Model 2")
        model2 = QPINN_SIREN(5, 512, 4, 160, 30.0).to(device)
        model2.load_state_dict(torch.load('results/models/phase_weighted_best.pt'))
        models.append(model2)
    
    # Model 3: Dual network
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
    
    # Load dual network weights with key fixing
    try:
        amp_state = torch.load('results/models/amp_net_best.pt')
        phase_state = torch.load('results/models/phase_net_best.pt')
        
        # Fix keys if needed
        amp_state_fixed = fix_state_dict_keys(amp_state)
        phase_state_fixed = fix_state_dict_keys(phase_state)
        
        model3.amp_net.load_state_dict(amp_state_fixed)
        model3.phase_net.load_state_dict(phase_state_fixed)
        models.append(model3)
        print("✅ Loaded Model 3: Dual network")
    except Exception as e:
        print(f"⚠️ Could not load dual network: {e}")
    
    print(f"\n📊 Ensemble created with {len(models)} models")
    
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
    
    # Only train the alpha weights, not the base models
    optimizer = optim.AdamW([meta.alpha], lr=0.1)
    
    print("\n🎯 ENSEMBLE META-LEARNING")
    print("="*60)
    print(f"Initial model weights: {torch.softmax(meta.alpha, dim=0).detach().cpu().numpy()}")
    
    best_loss = float('inf')
    
    for epoch in range(200):
        idx = torch.randperm(50000)[:256]  # Larger batch
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        pred_amp, pred_phase = meta.get_pulse_parameters(batch_feat)
        
        # Focus on phase error
        phase_loss = torch.mean((pred_phase - batch_phase)**2)
        amp_loss = torch.mean((pred_amp - batch_amp)**2)
        total_loss = amp_loss + 5 * phase_loss  # Phase weighted
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            current_phase = phase_loss.item()
            weights = torch.softmax(meta.alpha, dim=0).detach().cpu().numpy()
            print(f"\nEpoch {epoch:3d} | Phase Loss: {current_phase:.6f} | Amp Loss: {amp_loss.item():.6f}")
            print(f"   Model weights: {weights}")
            
            if current_phase < best_loss:
                best_loss = current_phase
                torch.save({
                    'alpha': meta.alpha,
                    'ensemble_config': [type(m).__name__ for m in ensemble.models]
                }, 'results/models/ensemble_weights.pt')
                
                if best_loss < 0.02:
                    print(f"\n🎉🎉🎉 TARGET ACHIEVED at epoch {epoch}! 🎉🎉🎉")
                    break
    
    # Final evaluation
    test_feat = torch.randn(2000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = meta.get_pulse_parameters(test_feat)
    
    phase_mse = torch.mean((s_phase - t_phase)**2).item()
    amp_mse = torch.mean((s_amp - t_amp)**2).item()
    
    print(f"\n📊 FINAL RESULTS")
    print("="*60)
    print(f"Amplitude MSE: {amp_mse:.6f}")
    print(f"Phase MSE: {phase_mse:.6f}")
    print(f"Total MSE: {amp_mse + phase_mse:.6f}")
    
    # Individual model comparison
    print("\n📊 Individual Model Performance (Phase MSE):")
    with torch.no_grad():
        for i, model in enumerate(ensemble.models):
            amp, phase = model.get_pulse_parameters(test_feat)
            mse = torch.mean((phase - t_phase)**2).item()
            print(f"  Model {i+1}: {mse:.6f}")
    
    if phase_mse < 0.02:
        print("\n🎉🎉🎉 SUCCESS! Target achieved! 🎉🎉🎉")
        # Create final combined model
        torch.save(meta.state_dict(), 'results/models/qpinn_target_achieved.pt')
    
    return meta

if __name__ == "__main__":
    meta = train_ensemble()

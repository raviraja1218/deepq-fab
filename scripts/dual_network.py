#!/usr/bin/env python
"""
Dual Network Architecture - Separate networks for amplitude and phase
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

class AmplitudeNetwork(nn.Module):
    """Specialized for amplitude prediction"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 80),
            nn.Sigmoid()  # Amplitude between 0 and 1
        )
    
    def forward(self, x):
        return self.net(x)

class PhaseNetwork(nn.Module):
    """Specialized for phase prediction"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 512),
            nn.Tanh(),
            nn.Linear(512, 1024),
            nn.Tanh(),
            nn.Linear(1024, 1024),
            nn.Tanh(),
            nn.Linear(1024, 80),
            nn.Tanh()  # Phase between -1 and 1 (will multiply by π)
        )
    
    def forward(self, x):
        return self.net(x) * np.pi

def train_dual():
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
    
    # Create dual networks
    amp_net = AmplitudeNetwork().to(device)
    phase_net = PhaseNetwork().to(device)
    
    # Generate data
    features = torch.randn(50000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    # Optimizers with different LRs
    amp_optimizer = optim.AdamW(amp_net.parameters(), lr=0.001, weight_decay=1e-5)
    phase_optimizer = optim.AdamW(phase_net.parameters(), lr=0.01, weight_decay=1e-5)
    
    # Schedulers
    amp_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(amp_optimizer, T_0=500, T_mult=2)
    phase_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(phase_optimizer, T_0=500, T_mult=2)
    
    print("\n🎯 DUAL NETWORK TRAINING")
    print("="*60)
    
    best_amp_loss = float('inf')
    best_phase_loss = float('inf')
    
    for epoch in range(2000):
        # Train amplitude
        amp_net.train()
        idx = torch.randperm(50000)[:256]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        
        pred_amp = amp_net(batch_feat)
        amp_loss = torch.mean((pred_amp - batch_amp)**2)
        
        amp_optimizer.zero_grad()
        amp_loss.backward()
        torch.nn.utils.clip_grad_norm_(amp_net.parameters(), 1.0)
        amp_optimizer.step()
        amp_scheduler.step()
        
        # Train phase
        phase_net.train()
        idx = torch.randperm(50000)[:256]
        batch_feat = features[idx]
        batch_phase = teacher_phase[idx]
        
        pred_phase = phase_net(batch_feat)
        phase_loss = torch.mean((pred_phase - batch_phase)**2)
        
        phase_optimizer.zero_grad()
        phase_loss.backward()
        torch.nn.utils.clip_grad_norm_(phase_net.parameters(), 1.0)
        phase_optimizer.step()
        phase_scheduler.step()
        
        # Track best
        if amp_loss.item() < best_amp_loss:
            best_amp_loss = amp_loss.item()
            torch.save(amp_net.state_dict(), 'results/models/amp_net_best.pt')
        
        if phase_loss.item() < best_phase_loss:
            best_phase_loss = phase_loss.item()
            torch.save(phase_net.state_dict(), 'results/models/phase_net_best.pt')
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | Amp Loss: {amp_loss.item():.6f} | Phase Loss: {phase_loss.item():.6f}")
            
            if best_phase_loss < 0.001:
                print(f"\n🎉 PHASE TARGET ACHIEVED at epoch {epoch}!")
    
    print(f"\n✅ Best Amplitude Loss: {best_amp_loss:.6f}")
    print(f"✅ Best Phase Loss: {best_phase_loss:.6f}")
    
    # Combine into final model
    class CombinedModel(nn.Module):
        def __init__(self, amp_net, phase_net):
            super().__init__()
            self.amp_net = amp_net
            self.phase_net = phase_net
        def get_pulse_parameters(self, x):
            return self.amp_net(x), self.phase_net(x)
    
    final_model = CombinedModel(amp_net, phase_net)
    torch.save(final_model.state_dict(), 'results/models/dual_network_final.pt')
    
    # Final evaluation
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        p_amp = amp_net(test_feat)
        p_phase = phase_net(test_feat)
    
    amp_mse = torch.mean((p_amp - t_amp)**2).item()
    phase_mse = torch.mean((p_phase - t_phase)**2).item()
    
    print(f"\n📊 Final - Amp MSE: {amp_mse:.6f}, Phase MSE: {phase_mse:.6f}")
    
    if phase_mse < 0.001:
        print("🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
    
    return final_model

if __name__ == "__main__":
    model = train_dual()

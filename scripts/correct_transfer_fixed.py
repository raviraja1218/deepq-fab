#!/usr/bin/env python
"""
Correct weight transfer with dimension matching via repetition
"""

import torch
import torch.nn as nn
import numpy as np
from src.qpinn.siren_network import QPINN_SIREN

def repeat_weights(weight, target_dim, source_dim):
    """Repeat weights to match target dimension"""
    # weight shape: [source_dim, input_dim]
    repeats = target_dim // source_dim
    remainder = target_dim % source_dim
    
    # Repeat the weights
    repeated = weight.repeat(repeats, 1)
    
    # Add remainder if needed
    if remainder > 0:
        repeated = torch.cat([repeated, weight[:remainder]], dim=0)
    
    return repeated

def repeat_bias(bias, target_dim, source_dim):
    """Repeat bias to match target dimension"""
    repeats = target_dim // source_dim
    remainder = target_dim % source_dim
    
    repeated = bias.repeat(repeats)
    if remainder > 0:
        repeated = torch.cat([repeated, bias[:remainder]])
    
    return repeated

def manual_transfer():
    """Manually transfer weights with dimension matching"""
    device = torch.device('cuda')
    
    # Load Phase 2
    class Phase2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 64), nn.Tanh(),
                nn.Linear(64, 128), nn.Tanh(),
                nn.Linear(128, 256), nn.Tanh(),
                nn.Linear(256, 160)
            )
        def forward(self, x):
            return self.net(x)
        def get_pulse_parameters(self, x):
            out = self.forward(x)
            return torch.sigmoid(out[:, :80]), torch.tanh(out[:, 80:]) * np.pi
    
    phase2 = Phase2Model().to(device)
    phase2.load_state_dict(torch.load('results/models/student_phase2.pt'))
    phase2.eval()
    
    # Create SIREN
    siren = QPINN_SIREN(
        input_dim=5, hidden_dim=512, num_layers=4,
        output_dim=160, omega_0=30.0
    ).to(device)
    
    siren_dict = siren.state_dict()
    
    print("\n📦 MANUAL WEIGHT TRANSFER WITH REPETITION")
    print("="*60)
    
    # Layer 0: 5→64 (Phase2) -> 5→512 (SIREN)
    # Repeat the 64-dim weights 8 times to get 512
    w0 = phase2.net[0].weight  # [64, 5]
    b0 = phase2.net[0].bias    # [64]
    
    siren_dict['net.0.linear.weight'].copy_(repeat_weights(w0, 512, 64))
    siren_dict['net.0.linear.bias'].copy_(repeat_bias(b0, 512, 64))
    print("✅ Layer 0: 5→64 repeated to 5→512")
    
    # Layer 1: 64→128 (Phase2) -> 512→512 (SIREN)
    # Take first 512 of the 128-dim? No, we need to expand carefully
    w1 = phase2.net[2].weight  # [128, 64]
    b1 = phase2.net[2].bias    # [128]
    
    # First, expand the input dimension (64→512)
    w1_expanded = repeat_weights(w1.T, 512, 64).T  # [128, 512]
    
    # Then expand the output dimension (128→512)
    w1_final = repeat_weights(w1_expanded, 512, 128)
    siren_dict['net.1.linear.weight'].copy_(w1_final)
    
    b1_final = repeat_bias(b1, 512, 128)
    siren_dict['net.1.linear.bias'].copy_(b1_final)
    print("✅ Layer 1: 64→128 expanded to 512→512")
    
    # Layer 2: 128→256 (Phase2) -> 512→512 (SIREN)
    w2 = phase2.net[4].weight  # [256, 128]
    b2 = phase2.net[4].bias    # [256]
    
    # Expand input (128→512)
    w2_expanded = repeat_weights(w2.T, 512, 128).T  # [256, 512]
    
    # Expand output (256→512)
    w2_final = repeat_weights(w2_expanded, 512, 256)
    siren_dict['net.2.linear.weight'].copy_(w2_final)
    
    b2_final = repeat_bias(b2, 512, 256)
    siren_dict['net.2.linear.bias'].copy_(b2_final)
    print("✅ Layer 2: 128→256 expanded to 512→512")
    
    # Layer 3: 256→160 (Phase2) -> 512→512 (SIREN)
    # This is output layer in Phase2, but hidden in SIREN
    # Initialize randomly with small noise
    nn.init.xavier_uniform_(siren_dict['net.3.linear.weight'])
    nn.init.zeros_(siren_dict['net.3.linear.bias'])
    print("✅ Layer 3: Random init (512→512)")
    
    # Final layer: 256→160 (Phase2 last layer) -> 512→160 (SIREN final)
    w_final = phase2.net[6].weight  # [160, 256]
    b_final = phase2.net[6].bias    # [160]
    
    # Expand input (256→512)
    w_final_expanded = repeat_weights(w_final.T, 512, 256).T  # [160, 512]
    siren_dict['final_layer.weight'].copy_(w_final_expanded)
    siren_dict['final_layer.bias'].copy_(b_final)
    print("✅ Final layer: 256→160 expanded to 512→160")
    
    siren.load_state_dict(siren_dict)
    
    # Verify transfer
    print("\n🔍 VERIFICATION")
    print("="*60)
    
    test_in = torch.randn(10, 5).to(device)
    
    with torch.no_grad():
        phase2_amp, phase2_phase = phase2.get_pulse_parameters(test_in)
        siren_amp, siren_phase = siren.get_pulse_parameters(test_in)
    
    mse_amp = torch.mean((phase2_amp - siren_amp)**2).item()
    mse_phase = torch.mean((phase2_phase - siren_phase)**2).item()
    
    print(f"MSE Amplitude vs Phase2: {mse_amp:.6f}")
    print(f"MSE Phase vs Phase2: {mse_phase:.6f}")
    
    return siren, phase2

def train_transferred():
    """Train the transferred model"""
    device = torch.device('cuda')
    siren, phase2 = manual_transfer()
    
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
    
    # Generate data
    features = torch.randn(20000, 5).to(device)
    with torch.no_grad():
        teacher_amp, teacher_phase = teacher.get_pulse_parameters(features)
    
    print("\n🎯 TRAINING TRANSFERRED MODEL")
    print("="*60)
    
    # Layer-specific learning rates
    optimizer = torch.optim.Adam([
        {'params': siren.net[0].parameters(), 'lr': 1e-6},  # Almost frozen
        {'params': siren.net[1].parameters(), 'lr': 5e-6},  # Very low
        {'params': siren.net[2].parameters(), 'lr': 1e-5},  # Low
        {'params': siren.net[3].parameters(), 'lr': 1e-4},  # Medium
        {'params': siren.final_layer.parameters(), 'lr': 1e-3}  # Higher
    ])
    
    best_loss = float('inf')
    
    for epoch in range(1000):
        idx = torch.randperm(20000)[:128]
        batch_feat = features[idx]
        batch_amp = teacher_amp[idx]
        batch_phase = teacher_phase[idx]
        
        siren_amp, siren_phase = siren.get_pulse_parameters(batch_feat)
        
        loss = torch.mean((siren_amp - batch_amp)**2) + \
               torch.mean((siren_phase - batch_phase)**2)
        
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(siren.parameters(), 1.0)
        
        optimizer.step()
        
        if epoch % 100 == 0:
            current_loss = loss.item()
            print(f"Epoch {epoch:4d} | Loss: {current_loss:.6f}")
            
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(siren.state_dict(), 'results/models/siren_transferred.pt')
                
                if best_loss < 0.001:
                    print(f"\n🎉🎉🎉 TARGET ACHIEVED at epoch {epoch}! 🎉🎉🎉")
                    break
    
    print(f"\n✅ Best loss: {best_loss:.6f}")
    
    # Final verification
    test_feat = torch.randn(1000, 5).to(device)
    with torch.no_grad():
        t_amp, t_phase = teacher.get_pulse_parameters(test_feat)
        s_amp, s_phase = siren.get_pulse_parameters(test_feat)
    
    mse = torch.mean((s_amp - t_amp)**2).item()
    print(f"\n📊 Final MSE vs Teacher: {mse:.6f}")
    
    if mse < 0.001:
        print("🎉 SUCCESS! Target achieved!")
        torch.save(siren.state_dict(), 'results/models/qpinn_target_achieved.pt')
    else:
        print(f"📈 Need improvement factor: {mse/0.001:.1f}x")
    
    return siren

if __name__ == "__main__":
    siren = train_transferred()

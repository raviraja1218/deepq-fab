"""
Version 2 - With better gradient flow and adaptive learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PhysicsLossV2(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        self.dt = 0.1
        self.num_steps = 1000
        self.eps = 1e-6
        
        # Pauli matrices
        self.register_buffer('sigma_x', torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_y', torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_z', torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64))
        self.register_buffer('sigma_minus', torch.tensor([[0, 1], [0, 0]], dtype=torch.complex64))
        
        # Learnable weights with better initialization
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(10.0))
        
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        batch_size = amplitude.shape[0]
        device = amplitude.device
        
        # Ensure weights are positive
        alpha = torch.abs(self.alpha) + 0.01
        beta = torch.abs(self.beta) + 0.1
        gamma = torch.abs(self.gamma) + 1.0
        
        # Interpolate pulses (simplified)
        amp_full = F.interpolate(amplitude.unsqueeze(1), size=self.num_steps, mode='linear').squeeze(1)
        phase_full = F.interpolate(phase.unsqueeze(1), size=self.num_steps, mode='linear').squeeze(1)
        
        # Initialize state
        rho = torch.zeros(batch_size, 2, 2, dtype=torch.complex64, device=device)
        rho[:, 0, 0] = 1.0
        
        # Time evolution with gradient tracking
        rho_traj = [rho]
        losses = []
        
        for t in range(self.num_steps - 1):
            # Hamiltonian
            H = self._hamiltonian(qubit_freq, amp_full[:, t], phase_full[:, t])
            
            # Lindblad step
            rho_next = self._lindblad_step(rho, H, gamma_1, gamma_phi)
            
            # Track loss at each step
            step_loss = torch.norm(rho_next - rho, p='fro')**2
            losses.append(step_loss)
            
            rho = rho_next
            rho_traj.append(rho)
        
        # Compute final losses
        physics_loss = torch.stack(losses).mean()
        gate_loss = self._gate_loss(rho_traj[-1])
        norm_loss = self._norm_loss(rho_traj)
        
        # Adaptive weighting based on loss magnitudes
        with torch.no_grad():
            if physics_loss > gate_loss * 10:
                beta = beta * 1.1
            if gate_loss > 0.5:
                beta = beta * 1.2
        
        total = alpha * physics_loss + beta * gate_loss + gamma * norm_loss
        
        return {
            'total': total,
            'physics': physics_loss,
            'gate': gate_loss,
            'norm': norm_loss,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma
        }
    
    def _hamiltonian(self, qubit_freq, amp_t, phase_t):
        device = amp_t.device
        sigma_z = self.sigma_z.to(device)
        sigma_x = self.sigma_x.to(device)
        sigma_y = self.sigma_y.to(device)
        
        H_sys = 2 * np.pi * qubit_freq.view(-1, 1, 1) * sigma_z.unsqueeze(0) / 2
        
        cos_p = torch.cos(phase_t).view(-1, 1, 1)
        sin_p = torch.sin(phase_t).view(-1, 1, 1)
        amp = torch.tanh(amp_t).view(-1, 1, 1)
        
        H_ctrl = amp * (cos_p * sigma_x.unsqueeze(0) + sin_p * sigma_y.unsqueeze(0))
        return H_sys + H_ctrl
    
    def _lindblad_step(self, rho, H, gamma_1, gamma_phi):
        device = rho.device
        
        # Relaxation
        sigma_m = self.sigma_minus.to(device)
        L1 = torch.sqrt(gamma_1.view(-1, 1, 1) + self.eps) * sigma_m.unsqueeze(0)
        
        # Dephasing
        sigma_z = self.sigma_z.to(device)
        L2 = torch.sqrt(gamma_phi.view(-1, 1, 1)/2 + self.eps) * sigma_z.unsqueeze(0)
        
        # Commutator
        comm = -1j * (H @ rho - rho @ H)
        
        # Dissipator
        diss = torch.zeros_like(rho)
        for L in [L1, L2]:
            L_dag = L.conj().transpose(-2, -1)
            diss = diss + L @ rho @ L_dag
            diss = diss - 0.5 * (L_dag @ L @ rho + rho @ L_dag @ L)
        
        rho_new = rho + self.dt * (comm + diss)
        
        # Renormalize
        trace = torch.einsum('bii->b', rho_new).real
        rho_new = rho_new / (trace.view(-1, 1, 1) + self.eps)
        
        return rho_new
    
    def _gate_loss(self, rho_final):
        target = torch.zeros_like(rho_final)
        target[:, 1, 1] = 1.0
        fidelity = torch.einsum('bii->b', target.conj() * rho_final).real
        return 1 - fidelity.mean()
    
    def _norm_loss(self, trajectory):
        losses = []
        for rho in trajectory[::10]:  # Sample every 10 steps
            trace = torch.einsum('bii->b', rho).real
            losses.append(((trace - 1.0)**2).mean())
        return torch.stack(losses).mean()

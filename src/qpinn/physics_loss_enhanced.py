"""
Enhanced Physics Loss with Gradient Scaling for Faster Convergence
"""

import torch
import torch.nn as nn
import numpy as np

class PhysicsLossEnhanced(nn.Module):
    def __init__(self, device='cuda', dt=0.5, total_time=50.0):
        super().__init__()
        self.device = device
        self.dt = dt
        self.total_time = total_time
        self.num_steps = int(total_time / dt)
        
        # Register buffers
        self.register_buffer('sigma_x', torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_y', torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_z', torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64))
        self.register_buffer('sigma_minus', torch.tensor([[0, 1], [0, 0]], dtype=torch.complex64))
        
        # Learnable temperature parameter for loss scaling
        self.temperature = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        batch_size = amplitude.shape[0]
        device = amplitude.device
        
        # Interpolate pulses
        time_points = torch.linspace(0, 1, 80, device=device)
        full_time = torch.linspace(0, 1, self.num_steps, device=device)
        
        amplitude_full = torch.zeros(batch_size, self.num_steps, device=device)
        phase_full = torch.zeros(batch_size, self.num_steps, device=device)
        
        for b in range(batch_size):
            amplitude_full[b] = self._interpolate(full_time, time_points, amplitude[b])
            phase_full[b] = self._interpolate(full_time, time_points, phase[b])
        
        # Initialize state
        rho = torch.zeros(batch_size, 2, 2, dtype=torch.complex64, device=device)
        rho[:, 0, 0] = 1.0
        
        # Get Lindblad operators
        L_list = self._lindblad_operators(gamma_1, gamma_phi)
        
        # Time evolution with gradient tracking
        rho_trajectory = [rho]
        for t in range(self.num_steps - 1):
            H = self._hamiltonian(qubit_freq, amplitude_full[:, t], phase_full[:, t])
            rho = self._lindblad_step(rho, H, L_list)
            rho_trajectory.append(rho)
        
        # Compute losses with temperature scaling
        physics_loss = self._compute_physics_loss(rho_trajectory)
        gate_loss = self._compute_gate_loss(rho_trajectory[-1])
        norm_loss = self._compute_norm_loss(rho_trajectory)
        
        # Apply temperature scaling for better gradient flow
        scaled_physics = physics_loss * torch.exp(self.temperature)
        
        return {
            'total': scaled_physics + 10*gate_loss + 100*norm_loss,
            'physics': physics_loss.detach(),
            'gate': gate_loss.detach(),
            'norm': norm_loss.detach()
        }
    
    def _interpolate(self, x, xp, fp):
        """Linear interpolation"""
        indices = torch.searchsorted(xp, x)
        left_idx = torch.clamp(indices - 1, 0, len(xp)-1)
        right_idx = torch.clamp(indices, 0, len(xp)-1)
        
        x_left = xp[left_idx]
        x_right = xp[right_idx]
        fp_left = fp[left_idx]
        fp_right = fp[right_idx]
        
        x_diff = torch.where(x_right - x_left == 0, 
                            torch.ones_like(x_left), 
                            x_right - x_left)
        
        weights = (x - x_left) / x_diff
        return fp_left + weights * (fp_right - fp_left)
    
    def _hamiltonian(self, qubit_freq, amp_t, phase_t):
        device = amp_t.device
        sigma_z = self.sigma_z.to(device)
        sigma_x = self.sigma_x.to(device)
        sigma_y = self.sigma_y.to(device)
        
        H_sys = 2 * np.pi * qubit_freq.view(-1, 1, 1) * sigma_z.unsqueeze(0) / 2
        
        cos_phase = torch.cos(phase_t).view(-1, 1, 1)
        sin_phase = torch.sin(phase_t).view(-1, 1, 1)
        amp = torch.tanh(amp_t).view(-1, 1, 1)  # Bound amplitude
        
        H_control = amp * (cos_phase * sigma_x.unsqueeze(0) + 
                          sin_phase * sigma_y.unsqueeze(0))
        
        return H_sys + H_control
    
    def _lindblad_operators(self, gamma_1, gamma_phi):
        device = gamma_1.device
        sigma_minus = self.sigma_minus.to(device)
        sigma_z = self.sigma_z.to(device)
        
        L1 = torch.sqrt(gamma_1 + 1e-8).view(-1, 1, 1) * sigma_minus.unsqueeze(0)
        L2 = torch.sqrt(gamma_phi/2 + 1e-8).view(-1, 1, 1) * sigma_z.unsqueeze(0)
        
        return [L1, L2]
    
    def _lindblad_step(self, rho, H, L_list):
        comm = -1j * (H @ rho - rho @ H)
        
        dissipator = torch.zeros_like(rho)
        for L in L_list:
            L_dag = L.conj().transpose(-2, -1)
            dissipator = dissipator + L @ rho @ L_dag
            dissipator = dissipator - 0.5 * (L_dag @ L @ rho + rho @ L_dag @ L)
        
        rho_new = rho + self.dt * (comm + dissipator)
        
        # Ensure Hermiticity and trace 1
        rho_new = (rho_new + rho_new.conj().transpose(-2, -1)) / 2
        trace = torch.einsum('bii->b', rho_new).real
        rho_new = rho_new / (trace.view(-1, 1, 1) + 1e-8)
        
        return rho_new
    
    def _compute_physics_loss(self, trajectory):
        loss = 0
        for t in range(len(trajectory)-1):
            diff = trajectory[t+1] - trajectory[t]
            loss = loss + torch.norm(diff, p='fro')**2
        return loss / len(trajectory)
    
    def _compute_gate_loss(self, rho_final):
        target = torch.zeros_like(rho_final)
        target[:, 1, 1] = 1.0
        fidelity = torch.einsum('bii->b', target.conj() * rho_final).real
        return 1 - fidelity.mean()
    
    def _compute_norm_loss(self, trajectory):
        loss = 0
        for rho in trajectory:
            trace = torch.einsum('bii->b', rho).real
            loss = loss + ((trace - 1.0)**2).mean()
        return loss / len(trajectory)

class CompositeLossEnhanced(nn.Module):
    def __init__(self, alpha=10.0, beta=100.0, gamma=1000.0, device='cuda'):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.physics_loss_fn = PhysicsLossEnhanced(device=device)
        
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        losses = self.physics_loss_fn(qubit_freq, gamma_1, gamma_phi, amplitude, phase)
        
        total = self.alpha * losses['physics'] + self.beta * losses['gate'] + self.gamma * losses['norm']
        
        return {
            'total': total,
            'physics': losses['physics'],
            'gate': losses['gate'],
            'norm': losses['norm']
        }

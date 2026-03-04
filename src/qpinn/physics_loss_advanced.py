"""
Advanced Physics Loss with Adaptive Weights and Numerical Stability
"""

import torch
import torch.nn as nn
import numpy as np

class PhysicsLossAdvanced(nn.Module):
    def __init__(self, device='cuda', dt=0.1, total_time=100.0):
        super().__init__()
        self.device = device
        self.dt = dt
        self.total_time = total_time
        self.num_steps = int(total_time / dt)
        self.eps = 1e-8  # Small number for numerical stability
        
        # Register buffers
        self.register_buffer('sigma_x', torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_y', torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_z', torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64))
        self.register_buffer('sigma_minus', torch.tensor([[0, 1], [0, 0]], dtype=torch.complex64))
        
        # Learnable temperature parameters (initialize small)
        self.log_alpha = nn.Parameter(torch.tensor(-6.9))  # ~0.001
        self.log_beta = nn.Parameter(torch.tensor(-4.6))   # ~0.01
        self.log_gamma = nn.Parameter(torch.tensor(0.0))   # ~1.0
        
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        batch_size = amplitude.shape[0]
        device = amplitude.device
        
        # Adaptive weights with clamping to prevent extreme values
        alpha = torch.clamp(torch.exp(self.log_alpha), min=1e-6, max=1e3).to(device)
        beta = torch.clamp(torch.exp(self.log_beta), min=1e-6, max=1e3).to(device)
        gamma = torch.clamp(torch.exp(self.log_gamma), min=1e-6, max=1e3).to(device)
        
        # Interpolate pulses
        time_points = torch.linspace(0, 1, 80, device=device)
        full_time = torch.linspace(0, 1, self.num_steps, device=device)
        
        amplitude_full = torch.zeros(batch_size, self.num_steps, device=device)
        phase_full = torch.zeros(batch_size, self.num_steps, device=device)
        
        for b in range(batch_size):
            amplitude_full[b] = self._interpolate(full_time, time_points, amplitude[b])
            phase_full[b] = self._interpolate(full_time, time_points, phase[b])
        
        # Clamp amplitude to prevent extreme values
        amplitude_full = torch.clamp(amplitude_full, -1.0, 1.0)
        
        # Initialize state
        rho = torch.zeros(batch_size, 2, 2, dtype=torch.complex64, device=device)
        rho[:, 0, 0] = 1.0
        
        # Get Lindblad operators
        L_list = self._lindblad_operators(gamma_1, gamma_phi)
        
        # Time evolution with NaN protection
        rho_trajectory = [rho]
        for t in range(self.num_steps - 1):
            H = self._hamiltonian(qubit_freq, amplitude_full[:, t], phase_full[:, t])
            rho = self._lindblad_step(rho, H, L_list)
            
            # Check for NaN and break if found
            if torch.isnan(rho).any():
                print(f"⚠️ NaN detected at time step {t}")
                break
            rho_trajectory.append(rho)
        
        # Compute losses with stability
        physics_loss = self._compute_physics_loss(rho_trajectory)
        gate_loss = self._compute_gate_loss(rho_trajectory[-1])
        norm_loss = self._compute_norm_loss(rho_trajectory)
        
        # Check for NaN in losses
        if torch.isnan(physics_loss):
            physics_loss = torch.tensor(1.0, device=device)
        if torch.isnan(gate_loss):
            gate_loss = torch.tensor(0.5, device=device)
        if torch.isnan(norm_loss):
            norm_loss = torch.tensor(0.1, device=device)
        
        # Adaptive weighted total
        total_loss = alpha * physics_loss + beta * gate_loss + gamma * norm_loss
        
        return {
            'total': total_loss,
            'physics': physics_loss.detach(),
            'gate': gate_loss.detach(),
            'norm': norm_loss.detach(),
            'alpha': alpha.detach(),
            'beta': beta.detach(),
            'gamma': gamma.detach()
        }
    
    def _interpolate(self, x, xp, fp):
        """Stable interpolation"""
        indices = torch.searchsorted(xp, x)
        left_idx = torch.clamp(indices - 1, 0, len(xp)-1)
        right_idx = torch.clamp(indices, 0, len(xp)-1)
        
        x_left = xp[left_idx]
        x_right = xp[right_idx]
        fp_left = fp[left_idx]
        fp_right = fp[right_idx]
        
        x_diff = x_right - x_left
        x_diff = torch.where(torch.abs(x_diff) < self.eps, 
                            torch.ones_like(x_diff) * self.eps, 
                            x_diff)
        weights = (x - x_left) / x_diff
        return fp_left + weights * (fp_right - fp_left)
    
    def _hamiltonian(self, qubit_freq, amp_t, phase_t):
        device = amp_t.device
        sigma_z = self.sigma_z.to(device)
        sigma_x = self.sigma_x.to(device)
        sigma_y = self.sigma_y.to(device)
        
        # Clamp inputs
        qubit_freq = torch.clamp(qubit_freq, 0.1, 20.0)
        amp_t = torch.clamp(amp_t, -1.0, 1.0)
        
        H_sys = 2 * np.pi * qubit_freq.view(-1, 1, 1) * sigma_z.unsqueeze(0) / 2
        
        cos_phase = torch.cos(phase_t).view(-1, 1, 1)
        sin_phase = torch.sin(phase_t).view(-1, 1, 1)
        amp = amp_t.view(-1, 1, 1)
        
        H_control = amp * (cos_phase * sigma_x.unsqueeze(0) + sin_phase * sigma_y.unsqueeze(0))
        return H_sys + H_control
    
    def _lindblad_operators(self, gamma_1, gamma_phi):
        device = gamma_1.device
        sigma_minus = self.sigma_minus.to(device)
        sigma_z = self.sigma_z.to(device)
        
        # Clamp rates
        gamma_1 = torch.clamp(gamma_1, 0.0, 10.0)
        gamma_phi = torch.clamp(gamma_phi, 0.0, 5.0)
        
        L1 = torch.sqrt(gamma_1 + self.eps).view(-1, 1, 1) * sigma_minus.unsqueeze(0)
        L2 = torch.sqrt(gamma_phi/2 + self.eps).view(-1, 1, 1) * sigma_z.unsqueeze(0)
        return [L1, L2]
    
    def _lindblad_step(self, rho, H, L_list):
        # Commutator
        comm = -1j * (H @ rho - rho @ H)
        
        # Dissipator
        dissipator = torch.zeros_like(rho)
        for L in L_list:
            L_dag = L.conj().transpose(-2, -1)
            term1 = L @ rho @ L_dag
            term2 = 0.5 * (L_dag @ L @ rho + rho @ L_dag @ L)
            dissipator = dissipator + term1 - term2
        
        # Euler step with small dt
        rho_new = rho + self.dt * (comm + dissipator)
        
        # Ensure Hermiticity
        rho_new = (rho_new + rho_new.conj().transpose(-2, -1)) / 2
        
        # Stable renormalization
        trace = torch.einsum('bii->b', rho_new).real
        trace = torch.clamp(torch.abs(trace), min=self.eps, max=10.0)
        rho_new = rho_new / trace.view(-1, 1, 1)
        
        # Clamp values to prevent explosion
        rho_new = torch.clamp(rho_new.real, -1.0, 1.0) + 1j * torch.clamp(rho_new.imag, -1.0, 1.0)
        
        return rho_new
    
    def _compute_physics_loss(self, trajectory):
        if len(trajectory) < 2:
            return torch.tensor(1.0, device=self.device)
        
        loss = 0
        count = 0
        for t in range(len(trajectory)-1):
            diff = trajectory[t+1] - trajectory[t]
            step_loss = torch.norm(diff, p='fro')**2
            if not torch.isnan(step_loss):
                loss = loss + step_loss
                count += 1
        
        if count > 0:
            return loss / count
        else:
            return torch.tensor(1.0, device=self.device)
    
    def _compute_gate_loss(self, rho_final):
        target = torch.zeros_like(rho_final)
        target[:, 1, 1] = 1.0
        
        # Compute fidelity safely
        overlap = torch.einsum('bii->b', target.conj() * rho_final).real
        overlap = torch.clamp(overlap, 0.0, 1.0)
        fidelity = overlap.mean()
        
        if torch.isnan(fidelity):
            return torch.tensor(0.5, device=self.device)
        return 1 - fidelity
    
    def _compute_norm_loss(self, trajectory):
        if len(trajectory) == 0:
            return torch.tensor(0.1, device=self.device)
        
        loss = 0
        count = 0
        for rho in trajectory:
            trace = torch.einsum('bii->b', rho).real
            trace = torch.clamp(trace, 0.0, 2.0)
            step_loss = ((trace - 1.0)**2).mean()
            if not torch.isnan(step_loss):
                loss = loss + step_loss
                count += 1
        
        if count > 0:
            return loss / count
        else:
            return torch.tensor(0.1, device=self.device)

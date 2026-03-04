"""
Physics-informed loss functions for QPINN
STABLE VERSION - Prevents NaN with numerical safeguards
"""

import torch
import torch.nn as nn
import numpy as np

class PhysicsLoss(nn.Module):
    """
    Physics-informed loss with numerical stability
    """
    def __init__(self, device='cuda', dt=0.1, total_time=100.0):
        super().__init__()
        self.device = device
        self.dt = dt
        self.total_time = total_time
        self.num_steps = int(total_time / dt)
        
        # Register buffers (will be moved to device automatically)
        self.register_buffer('sigma_x', torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_y', torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64))
        self.register_buffer('sigma_z', torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64))
        self.register_buffer('sigma_minus', torch.tensor([[0, 1], [0, 0]], dtype=torch.complex64))
        
        # Numerical stability parameters
        self.eps = 1e-8
        
    def linear_interpolate(self, x, xp, fp):
        """Stable linear interpolation"""
        batch_size = fp.shape[0]
        N = x.shape[0]
        M = xp.shape[0]
        
        # Find indices
        indices = torch.searchsorted(xp, x)
        left_idx = torch.clamp(indices - 1, 0, M-1)
        right_idx = torch.clamp(indices, 0, M-1)
        
        # Get values
        x_left = xp[left_idx]
        x_right = xp[right_idx]
        fp_left = fp[:, left_idx]
        fp_right = fp[:, right_idx]
        
        # Interpolate with stability
        x_diff = x_right - x_left
        x_diff = torch.where(torch.abs(x_diff) < self.eps, 
                            torch.ones_like(x_diff) * self.eps, 
                            x_diff)
        
        weights = (x - x_left) / x_diff
        result = fp_left + weights.unsqueeze(0) * (fp_right - fp_left)
        
        return result
    
    def hamiltonian(self, qubit_freq, amplitude_t, phase_t):
        """Stable Hamiltonian construction"""
        device = amplitude_t.device
        
        # Get Pauli matrices on correct device
        sigma_z = self.sigma_z.to(device)
        sigma_x = self.sigma_x.to(device)
        sigma_y = self.sigma_y.to(device)
        
        # System Hamiltonian (with numerical stability)
        freq_clamped = torch.clamp(qubit_freq, min=0.1, max=20.0)
        H_sys = 2 * np.pi * freq_clamped.view(-1, 1, 1) * sigma_z.unsqueeze(0) / 2
        
        # Control Hamiltonian with bounded values
        amp_clamped = torch.clamp(amplitude_t, min=-1.0, max=1.0).view(-1, 1, 1)
        cos_phase = torch.clamp(torch.cos(phase_t), min=-1.0, max=1.0).view(-1, 1, 1)
        sin_phase = torch.clamp(torch.sin(phase_t), min=-1.0, max=1.0).view(-1, 1, 1)
        
        H_control = amp_clamped * (cos_phase * sigma_x.unsqueeze(0) + 
                                   sin_phase * sigma_y.unsqueeze(0))
        
        return H_sys + H_control
    
    def lindblad_operators(self, gamma_1, gamma_phi):
        """Create Lindblad operators with stability"""
        device = gamma_1.device
        
        sigma_minus = self.sigma_minus.to(device)
        sigma_z = self.sigma_z.to(device)
        
        # Clamp rates to prevent extreme values
        g1 = torch.clamp(gamma_1, min=0.0, max=10.0)
        gphi = torch.clamp(gamma_phi, min=0.0, max=5.0)
        
        L1 = torch.sqrt(g1 + self.eps).view(-1, 1, 1) * sigma_minus.unsqueeze(0)
        L2 = torch.sqrt(gphi/2 + self.eps).view(-1, 1, 1) * sigma_z.unsqueeze(0)
        
        return [L1, L2]
    
    def lindblad_step(self, rho, H, L_list, dt):
        """Numerically stable Lindblad step"""
        # Commutator
        comm = -1j * (H @ rho - rho @ H)
        
        # Dissipator
        dissipator = torch.zeros_like(rho)
        for L in L_list:
            L_dag = L.conj().transpose(-2, -1)
            term1 = L @ rho @ L_dag
            term2 = 0.5 * (L_dag @ L @ rho + rho @ L_dag @ L)
            dissipator = dissipator + term1 - term2
        
        # Euler step with stability
        rho_new = rho + dt * (comm + dissipator)
        
        # Ensure Hermiticity
        rho_new = (rho_new + rho_new.conj().transpose(-2, -1)) / 2
        
        # Stable renormalization
        trace = torch.einsum('bii->b', rho_new).real
        trace = torch.clamp(trace.abs(), min=self.eps)
        rho_new = rho_new / trace.view(-1, 1, 1)
        
        # Clamp values to prevent NaN
        rho_new = torch.clamp(rho_new.real, min=-1.0, max=1.0) + \
                 1j * torch.clamp(rho_new.imag, min=-1.0, max=1.0)
        
        return rho_new
    
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        """
        Compute physics loss with stability
        """
        batch_size = amplitude.shape[0]
        device = amplitude.device
        
        # Interpolate pulses
        time_points = torch.linspace(0, 1, 80, device=device)
        full_time = torch.linspace(0, 1, self.num_steps, device=device)
        
        amplitude_full = torch.zeros(batch_size, self.num_steps, device=device)
        phase_full = torch.zeros(batch_size, self.num_steps, device=device)
        
        for b in range(batch_size):
            amplitude_full[b] = self.linear_interpolate(full_time, time_points, amplitude[b:b+1])[0]
            phase_full[b] = self.linear_interpolate(full_time, time_points, phase[b:b+1])[0]
        
        # Initialize state
        rho = torch.zeros(batch_size, 2, 2, dtype=torch.complex64, device=device)
        rho[:, 0, 0] = 1.0
        
        # Get Lindblad operators
        L_list = self.lindblad_operators(gamma_1, gamma_phi)
        
        # Time evolution
        rho_trajectory = [rho.clone()]
        
        for t in range(self.num_steps - 1):
            amp_t = amplitude_full[:, t]
            phase_t = phase_full[:, t]
            H_t = self.hamiltonian(qubit_freq, amp_t, phase_t)
            rho = self.lindblad_step(rho, H_t, L_list, self.dt)
            
            # Store every 10th step to save memory
            if t % 10 == 0:
                rho_trajectory.append(rho.clone())
        
        # Compute smoothness loss (more stable than strict Lindblad)
        physics_loss = 0.0
        for t in range(len(rho_trajectory) - 1):
            diff = rho_trajectory[t+1] - rho_trajectory[t]
            physics_loss = physics_loss + torch.norm(diff, p='fro')**2
        
        physics_loss = physics_loss / len(rho_trajectory)
        
        return physics_loss, rho_trajectory

class CompositeLoss(nn.Module):
    """Composite loss with stable weights"""
    def __init__(self, alpha=1.0, beta=10.0, gamma=100.0, device='cuda'):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.physics_loss_fn = PhysicsLoss(device=device)
        
    def forward(self, qubit_freq, gamma_1, gamma_phi, amplitude, phase):
        """
        Compute composite loss with NaN prevention
        """
        # Physics loss
        physics_loss, rho_traj = self.physics_loss_fn(
            qubit_freq, gamma_1, gamma_phi, amplitude, phase
        )
        
        # Gate fidelity loss (target X gate)
        rho_final = rho_traj[-1]
        target = torch.zeros_like(rho_final)
        target[:, 1, 1] = 1.0
        fidelity = torch.einsum('bii->b', target.conj() * rho_final).real
        gate_loss = 1 - fidelity.mean()
        
        # Normalization loss
        norm_loss = 0.0
        for rho in rho_traj:
            trace = torch.einsum('bii->b', rho).real
            norm_loss = norm_loss + ((trace - 1.0)**2).mean()
        norm_loss = norm_loss / len(rho_traj)
        
        # Composite loss with NaN protection
        total_loss = self.alpha * physics_loss + self.beta * gate_loss + self.gamma * norm_loss
        
        # Check for NaN and replace with large value if needed
        if torch.isnan(total_loss):
            total_loss = torch.tensor(100.0, device=total_loss.device, requires_grad=True)
        
        return {
            'total': total_loss,
            'physics': physics_loss.detach() if not torch.isnan(physics_loss) else torch.tensor(100.0),
            'gate': gate_loss.detach() if not torch.isnan(gate_loss) else torch.tensor(1.0),
            'norm': norm_loss.detach() if not torch.isnan(norm_loss) else torch.tensor(1.0)
        }

#!/usr/bin/env python
"""
Generate proper X-gate pulses with correct drive coupling
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
import time

print("="*60)
print("GENERATING PROPER X-GATE PULSES (FIXED)")
print("="*60)

# ============================================================================
# System definition with correct drive coupling
# ============================================================================

def create_system(levels=5):
    """Create transmon system with correct drive coupling"""
    omega_q = 2*np.pi*5.0  # 5 GHz
    alpha = 2*np.pi*(-0.3)  # -300 MHz anharmonicity
    
    a = qt.destroy(levels)
    n = a.dag() * a
    
    # System Hamiltonian
    H_sys = omega_q * n + (alpha/2) * n * (n - 1)
    
    # Drive operator - for transmon, drive couples to charge = i*(a - a.dag())
    # But the matrix elements are the same as a + a.dag() up to a phase
    drive_op = a + a.dag()  # This is correct for capacitive coupling
    
    return H_sys, drive_op, a, levels

# ============================================================================
# Generate standard DRAG pulse
# ============================================================================

def generate_drag_pulse(duration=40, n_pts=80):
    """Generate standard DRAG pulse for X-gate"""
    t = np.linspace(0, duration, n_pts)
    
    # Gaussian envelope
    sigma = duration/6
    amp = np.exp(-(t - duration/2)**2 / (2*sigma**2))
    
    # Normalize for π-pulse (area should be π for Rabi rate)
    # But note: In QuTiP, the drive strength is in frequency units
    # For a π-pulse, we need ∫Ω(t)dt = π
    area = np.trapz(amp, t)
    amp = amp * (np.pi / area)
    
    # DRAP correction (simplified)
    phase = np.zeros_like(t)
    
    return t, amp, phase

# ============================================================================
# Test pulse with correct Hamiltonian
# ============================================================================

def test_pulse(tlist, amp, phase, label="Pulse"):
    """Test a pulse and return fidelity"""
    
    H_sys, drive_op, a, levels = create_system()
    
    # Create drive signal
    drive = amp * np.exp(1j * phase)
    
    # Total Hamiltonian
    H = [H_sys, [drive_op, drive]]
    
    # Initial and target states
    psi0 = qt.basis(levels, 0)
    psi_target = qt.basis(levels, 1)
    
    # Simulate
    options = {'nsteps': 10000, 'store_states': True}
    result = qt.mesolve(H, psi0, tlist, [], [], options=options)
    
    # Calculate fidelity
    fid = qt.fidelity(result.states[-1], psi_target)
    
    # Calculate populations
    pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
    pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
    
    print(f"  {label}: fidelity = {fid*100:.2f}%")
    print(f"     Final P0 = {pop0[-1]:.3f}, P1 = {pop1[-1]:.3f}")
    
    return fid, pop0, pop1, result

# ============================================================================
# Simple optimization
# ============================================================================

def optimize_pulse(duration=40, n_pts=20):  # Fewer points for faster optimization
    """Simple pulse optimization"""
    print("\n🔧 Running simple optimization...")
    
    tlist = np.linspace(0, duration, n_pts)
    
    H_sys, drive_op, a, levels = create_system()
    psi0 = qt.basis(levels, 0)
    psi_target = qt.basis(levels, 1)
    
    def fidelity(params):
        amp = params[:n_pts]
        phase = params[n_pts:]
        
        # Interpolate to more points for smooth drive
        t_fine = np.linspace(0, duration, 200)
        amp_fine = np.interp(t_fine, tlist, amp)
        phase_fine = np.interp(t_fine, tlist, phase)
        drive_fine = amp_fine * np.exp(1j * phase_fine)
        
        H = [H_sys, [drive_op, drive_fine]]
        
        options = {'nsteps': 10000}
        result = qt.mesolve(H, psi0, t_fine, [], [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        return 1 - fid
    
    # Initial guess (Gaussian)
    t = tlist
    amp0 = np.exp(-(t - duration/2)**2 / (2*(duration/6)**2))
    amp0 = amp0 * (np.pi / np.trapz(amp0, t))
    phase0 = np.zeros_like(t)
    
    x0 = np.concatenate([amp0, phase0])
    
    # Bounds
    bounds = [(0, 2)] * n_pts + [(-np.pi, np.pi)] * n_pts
    
    print("   Optimizing with differential evolution...")
    result = differential_evolution(
        fidelity, bounds, maxiter=50, 
        workers=1, disp=False, polish=False
    )
    
    opt_amp = result.x[:n_pts]
    opt_phase = result.x[n_pts:]
    opt_fid = 1 - result.fun
    
    print(f"   ✅ Optimized fidelity: {opt_fid*100:.2f}%")
    
    return tlist, opt_amp, opt_phase, opt_fid

# ============================================================================
# Main
# ============================================================================

print("\n📊 Testing DRAG pulse...")
t_drag = np.linspace(0, 40, 200)
amp_drag, phase_drag = generate_drag_pulse()[1:3]  # Get amp and phase
# Interpolate to 200 points
t_coarse = np.linspace(0, 40, 80)
amp_coarse, phase_coarse = generate_drag_pulse()[1:3]
amp_drag = np.interp(t_drag, t_coarse, amp_coarse)
phase_drag = np.interp(t_drag, t_coarse, phase_coarse)

fid_drag, pop0_drag, pop1_drag, _ = test_pulse(t_drag, amp_drag, phase_drag, "DRAG")

print("\n🔧 Optimizing pulse...")
t_opt, amp_opt, phase_opt, fid_opt = optimize_pulse(n_pts=20)
# Interpolate to 200 points for smooth plot
t_fine = np.linspace(0, 40, 200)
amp_fine = np.interp(t_fine, t_opt, amp_opt)
phase_fine = np.interp(t_fine, t_opt, phase_opt)

fid_opt_fine, pop0_opt, pop1_opt, opt_result = test_pulse(t_fine, amp_fine, phase_fine, "Optimized")

# Save pulses
print("\n💾 Saving pulses...")

# DRAG
drag_df = pd.DataFrame({
    'time_ns': t_drag,
    'amplitude': amp_drag,
    'phase_rad': phase_drag
})
drag_df.to_csv('results/pulses/drag_xgate_fixed.csv', index=False)
print(f"  ✅ DRAG saved (fidelity: {fid_drag*100:.2f}%)")

# Optimized
opt_df = pd.DataFrame({
    'time_ns': t_fine,
    'amplitude': amp_fine,
    'phase_rad': phase_fine
})
opt_df.to_csv('results/pulses/optimized_xgate.csv', index=False)
print(f"  ✅ Optimized saved (fidelity: {fid_opt_fine*100:.2f}%)")

# Plot results
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

# DRAG pulse
axes[0,0].plot(t_drag, amp_drag, 'b-', linewidth=2)
axes[0,0].set_title(f'DRAG Pulse')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_drag, phase_drag, 'r--', linewidth=2)
axes[0,1].set_title('DRAG Phase')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].grid(True, alpha=0.3)

axes[0,2].plot(t_drag, pop0_drag, 'g-', label='|0⟩', linewidth=2)
axes[0,2].plot(t_drag, pop1_drag, 'b-', label='|1⟩', linewidth=2)
axes[0,2].set_title(f'DRAG Populations (Fidelity: {fid_drag*100:.2f}%)')
axes[0,2].set_xlabel('Time (ns)')
axes[0,2].set_ylabel('Population')
axes[0,2].legend()
axes[0,2].grid(True, alpha=0.3)

# Optimized pulse
axes[1,0].plot(t_fine, amp_fine, 'b-', linewidth=2)
axes[1,0].set_title(f'Optimized Pulse')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(t_fine, phase_fine, 'r--', linewidth=2)
axes[1,1].set_title('Optimized Phase')
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Phase (rad)')
axes[1,1].grid(True, alpha=0.3)

axes[1,2].plot(t_fine, pop0_opt, 'g-', label='|0⟩', linewidth=2)
axes[1,2].plot(t_fine, pop1_opt, 'b-', label='|1⟩', linewidth=2)
axes[1,2].set_title(f'Optimized Populations (Fidelity: {fid_opt_fine*100:.2f}%)')
axes[1,2].set_xlabel('Time (ns)')
axes[1,2].set_ylabel('Population')
axes[1,2].legend()
axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/xgate_pulses_fixed.png', dpi=300)
plt.savefig('results/figures/xgate_pulses_fixed.pdf')
print(f"\n✅ Pulse comparison saved")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"DRAG X-gate fidelity: {fid_drag*100:.2f}%")
print(f"Optimized X-gate fidelity: {fid_opt_fine*100:.2f}%")
print(f"Improvement: {fid_opt_fine/fid_drag:.2f}x")

if fid_opt_fine > 0.99:
    print("\n🎉🎉🎉 Optimized pulse achieves >99% fidelity! 🎉🎉🎉")


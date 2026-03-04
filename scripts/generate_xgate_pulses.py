#!/usr/bin/env python
"""
Generate proper X-gate pulses from scratch
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import minimize
import time

print("="*60)
print("GENERATING PROPER X-GATE PULSES")
print("="*60)

# ============================================================================
# System definition
# ============================================================================

def create_system(levels=5):
    """Create transmon system"""
    omega_q = 2*np.pi*5.0  # 5 GHz
    alpha = 2*np.pi*(-0.3)  # -300 MHz anharmonicity
    
    a = qt.destroy(levels)
    n = a.dag() * a
    H_sys = omega_q * n + (alpha/2) * n * (n - 1)
    
    return H_sys, a, levels

# ============================================================================
# GRAPE optimal control
# ============================================================================

def grape_xgate(duration=40, n_pts=80, n_iters=100):
    """
    Simple GRAPE algorithm for X-gate
    """
    print("\n🍇 Running GRAPE optimization...")
    
    # Time points
    tlist = np.linspace(0, duration, n_pts)
    dt = tlist[1] - tlist[0]
    
    # System
    H_sys, a, levels = create_system()
    
    # Target: X-gate in computational subspace
    # For a transmon, X-gate should swap |0⟩ and |1⟩
    psi0 = qt.basis(levels, 0)
    psi_target = qt.basis(levels, 1)
    
    # Initial random pulse
    amp = np.random.randn(n_pts) * 0.1
    phase = np.random.randn(n_pts) * 0.1
    
    def fidelity(pulse_params):
        """Calculate gate fidelity for given pulse"""
        amp = pulse_params[:n_pts]
        phase = pulse_params[n_pts:]
        
        # Create drive
        drive = amp * np.exp(1j * phase)
        
        # Simulate
        H_drive = [a + a.dag(), drive]
        H = [H_sys, H_drive]
        
        options = {'nsteps': 10000}
        result = qt.mesolve(H, psi0, tlist, [], [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        return 1 - fid  # Minimize infidelity
    
    # Optimize
    x0 = np.concatenate([amp, phase])
    
    # Simple gradient-free optimization
    from scipy.optimize import differential_evolution
    
    bounds = [(-1, 1)] * n_pts + [(-np.pi, np.pi)] * n_pts
    
    print("   Optimizing (this may take a few minutes)...")
    result = differential_evolution(
        fidelity, bounds, maxiter=n_iters, 
        workers=1, disp=False
    )
    
    # Extract optimized pulse
    opt_amp = result.x[:n_pts]
    opt_phase = result.x[n_pts:]
    
    # Final fidelity
    final_fid = 1 - result.fun
    
    print(f"   ✅ Optimized fidelity: {final_fid*100:.2f}%")
    
    return tlist, opt_amp, opt_phase, final_fid

# ============================================================================
# Generate standard DRAG pulse
# ============================================================================

def generate_drag_pulse(duration=40, n_pts=80):
    """Generate standard DRAG pulse for X-gate"""
    t = np.linspace(0, duration, n_pts)
    
    # Gaussian envelope
    sigma = duration/6
    amp = np.exp(-(t - duration/2)**2 / (2*sigma**2))
    
    # DRAG correction (derivative)
    drag = -0.5 * np.gradient(amp, t)
    
    # Combine
    amp_final = amp
    phase_final = drag / (amp_final + 1e-10)
    
    # Normalize for π-pulse (area = π)
    area = np.trapz(amp_final, t)
    amp_final = amp_final * (np.pi / area)
    
    return t, amp_final, phase_final

# ============================================================================
# Main execution
# ============================================================================

# Generate DRAG pulse
print("\n📊 Generating DRAG pulse...")
t_drag, amp_drag, phase_drag = generate_drag_pulse()
drag_area = np.trapz(amp_drag, t_drag)
print(f"  DRAG area: {drag_area:.3f} (target π = {np.pi:.3f})")

# Verify DRAG pulse
H_sys, a, levels = create_system()
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

# Simulate DRAG
drive_drag = amp_drag * np.exp(1j * phase_drag)
H_drive = [a + a.dag(), drive_drag]
H = [H_sys, H_drive]
tlist = t_drag

options = {'nsteps': 10000}
result_drag = qt.mesolve(H, psi0, tlist, [], [], options=options)
fid_drag = qt.fidelity(result_drag.states[-1], psi_target)
print(f"  DRAG fidelity: {fid_drag*100:.2f}%")

# Generate GRAPE pulse
t_grape, amp_grape, phase_grape, fid_grape = grape_xgate()

# Save pulses
print("\n💾 Saving pulses...")

# DRAG pulse
drag_df = pd.DataFrame({
    'time_ns': t_drag,
    'amplitude': amp_drag,
    'phase_rad': phase_drag
})
drag_df.to_csv('results/pulses/drag_xgate.csv', index=False)
print(f"  ✅ DRAG saved (fidelity: {fid_drag*100:.2f}%)")

# GRAPE pulse
grape_df = pd.DataFrame({
    'time_ns': t_grape,
    'amplitude': amp_grape,
    'phase_rad': phase_grape
})
grape_df.to_csv('results/pulses/grape_xgate.csv', index=False)
print(f"  ✅ GRAPE saved (fidelity: {fid_grape*100:.2f}%)")

# Plot comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# DRAG
axes[0,0].plot(t_drag, amp_drag, 'b-', linewidth=2)
axes[0,0].set_title(f'DRAG Pulse (Fidelity: {fid_drag*100:.2f}%)')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_drag, phase_drag/np.pi, 'r--', linewidth=2)
axes[0,1].set_title('DRAG Phase')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase/π')
axes[0,1].grid(True, alpha=0.3)

# GRAPE
axes[1,0].plot(t_grape, amp_grape, 'g-', linewidth=2)
axes[1,0].set_title(f'GRAPE Optimal Pulse (Fidelity: {fid_grape*100:.2f}%)')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(t_grape, phase_grape/np.pi, 'm--', linewidth=2)
axes[1,1].set_title('GRAPE Phase')
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Phase/π')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/xgate_pulses.png', dpi=300)
plt.savefig('results/figures/xgate_pulses.pdf')
print(f"\n✅ Pulse comparison saved")

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"DRAG X-gate fidelity: {fid_drag*100:.2f}%")
print(f"GRAPE X-gate fidelity: {fid_grape*100:.2f}%")
print(f"Improvement: {fid_grape/fid_drag:.2f}x")

if fid_grape > 0.99:
    print("\n🎉🎉🎉 GRAPE achieves >99% fidelity! 🎉🎉🎉")
    print("\n✅ This is the baseline your QPINN should match/beat")


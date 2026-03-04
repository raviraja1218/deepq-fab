#!/usr/bin/env python
"""
Generate proper X-gate pulses with CORRECT drive coupling
The key issue: drive amplitude needs to be scaled by the coupling strength
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
import time

print("="*60)
print("GENERATING X-GATE PULSES - FINAL FIXED VERSION")
print("="*60)

# ============================================================================
# System definition with correct coupling
# ============================================================================

def create_system(levels=5, coupling_strength=0.1):
    """
    Create transmon system with correct drive coupling
    coupling_strength: how strongly drive couples to qubit (in GHz)
    Typical values: 0.01-0.1 GHz
    """
    omega_q = 2*np.pi*5.0  # 5 GHz
    alpha = 2*np.pi*(-0.3)  # -300 MHz anharmonicity
    
    a = qt.destroy(levels)
    n = a.dag() * a
    
    # System Hamiltonian
    H_sys = omega_q * n + (alpha/2) * n * (n - 1)
    
    # Drive operator - for transmon, drive couples to charge
    # The matrix elements are <i|(a + a.dag())|j>
    drive_op = a + a.dag()
    
    # The actual Hamiltonian is H_drive = Ω(t) * drive_op
    # where Ω(t) is the drive amplitude in GHz
    # To get a π-pulse, we need ∫Ω(t)dt = π/coupling_strength? No, coupling is already in drive_op
    
    return H_sys, drive_op, a, levels

# ============================================================================
# Generate standard DRAG pulse with correct amplitude
# ============================================================================

def generate_drag_pulse(duration=40, n_pts=200):
    """Generate standard DRAG pulse with correct amplitude for π-rotation"""
    t = np.linspace(0, duration, n_pts)
    
    # Gaussian envelope
    sigma = duration/6
    amp = np.exp(-(t - duration/2)**2 / (2*sigma**2))
    
    # For a π-pulse, the Rabi frequency Ω should satisfy ∫Ω dt = π
    # In QuTiP, if H_drive = Ω(t) * (a + a.dag()), then the Rabi frequency is Ω(t)
    # So we need ∫Ω dt = π
    area = np.trapz(amp, t)
    amp = amp * (np.pi / area)
    
    # Phase (zero for now, can add DRAG correction later)
    phase = np.zeros_like(t)
    
    print(f"  DRAG pulse area: {np.trapz(amp, t):.3f} (target π = {np.pi:.3f})")
    print(f"  Max amplitude: {np.max(amp):.3f} GHz")
    
    return t, amp, phase

# ============================================================================
# Test pulse and print detailed info
# ============================================================================

def test_pulse(tlist, amp, phase, label="Pulse", levels=5):
    """Test a pulse and return fidelity with detailed output"""
    
    H_sys, drive_op, a, _ = create_system(levels=levels)
    
    # Create drive signal
    drive = amp * np.exp(1j * phase)
    
    # Total Hamiltonian
    H = [H_sys, [drive_op, drive]]
    
    # Initial and target states
    psi0 = qt.basis(levels, 0)
    psi_target = qt.basis(levels, 1)
    
    # Simulate with smaller time steps
    t_fine = np.linspace(0, tlist[-1], 1000)
    
    # Interpolate drive to fine time grid
    amp_fine = np.interp(t_fine, tlist, amp)
    phase_fine = np.interp(t_fine, tlist, phase)
    drive_fine = amp_fine * np.exp(1j * phase_fine)
    
    H_fine = [H_sys, [drive_op, drive_fine]]
    
    options = {'nsteps': 10000, 'store_states': True}
    result = qt.mesolve(H_fine, psi0, t_fine, [], [], options=options)
    
    # Calculate fidelity
    fid = qt.fidelity(result.states[-1], psi_target)
    
    # Calculate populations
    pop = []
    for i in range(min(levels, 3)):
        pop.append([qt.expect(qt.fock_dm(levels, i), s) for s in result.states])
    
    # Print drive strength info
    max_rabi = np.max(amp_fine)
    print(f"\n  {label}:")
    print(f"    Max Rabi frequency: {max_rabi:.3f} GHz")
    print(f"    Fidelity: {fid*100:.2f}%")
    print(f"    Final P0 = {pop[0][-1]:.3f}, P1 = {pop[1][-1]:.3f}")
    if levels > 2:
        print(f"    Final P2 = {pop[2][-1]:.3f}")
    
    return fid, pop, t_fine, result

# ============================================================================
# Simple optimization with correct scaling
# ============================================================================

def optimize_pulse(duration=40, n_pts=30, max_iter=100):
    """Simple pulse optimization with correct amplitude scaling"""
    print("\n🔧 Running pulse optimization...")
    
    t_coarse = np.linspace(0, duration, n_pts)
    
    H_sys, drive_op, a, levels = create_system()
    psi0 = qt.basis(levels, 0)
    psi_target = qt.basis(levels, 1)
    
    def fidelity(params):
        amp = np.abs(params[:n_pts])  # Ensure positive amplitudes
        phase = params[n_pts:]
        
        # Interpolate to fine grid
        t_fine = np.linspace(0, duration, 500)
        amp_fine = np.interp(t_fine, t_coarse, amp)
        phase_fine = np.interp(t_fine, t_coarse, phase)
        drive_fine = amp_fine * np.exp(1j * phase_fine)
        
        H = [H_sys, [drive_op, drive_fine]]
        
        options = {'nsteps': 10000}
        result = qt.mesolve(H, psi0, t_fine, [], [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        return 1 - fid
    
    # Initial guess (Gaussian with correct area)
    t = t_coarse
    amp0 = np.exp(-(t - duration/2)**2 / (2*(duration/6)**2))
    area0 = np.trapz(amp0, t)
    amp0 = amp0 * (np.pi / area0)  # Scale for π-pulse
    phase0 = np.zeros_like(t)
    
    x0 = np.concatenate([amp0, phase0])
    
    # Bounds: amplitude 0-2 GHz, phase -π to π
    bounds = [(0, 2)] * n_pts + [(-np.pi, np.pi)] * n_pts
    
    print(f"   Initial fidelity estimate: {1-fidelity(x0):.2%}")
    print("   Optimizing (may take a minute)...")
    
    result = differential_evolution(
        fidelity, bounds, maxiter=max_iter, 
        workers=1, disp=False, polish=True
    )
    
    opt_amp = result.x[:n_pts]
    opt_phase = result.x[n_pts:]
    opt_fid = 1 - result.fun
    
    print(f"   ✅ Optimized fidelity: {opt_fid*100:.2f}%")
    
    return t_coarse, opt_amp, opt_phase, opt_fid

# ============================================================================
# Main
# ============================================================================

print("\n📊 Testing DRAG pulse with correct coupling...")
t_drag, amp_drag, phase_drag = generate_drag_pulse(n_pts=200)
fid_drag, pop_drag, t_fine, drag_result = test_pulse(t_drag, amp_drag, phase_drag, "DRAG", levels=5)

print("\n🔧 Optimizing pulse...")
t_opt, amp_opt, phase_opt, fid_opt = optimize_pulse(n_pts=20, max_iter=50)

# Test optimized pulse with fine resolution
t_fine_opt = np.linspace(0, 40, 500)
amp_opt_fine = np.interp(t_fine_opt, t_opt, amp_opt)
phase_opt_fine = np.interp(t_fine_opt, t_opt, phase_opt)
fid_opt_fine, pop_opt, t_fine_opt, opt_result = test_pulse(t_fine_opt, amp_opt_fine, phase_opt_fine, "Optimized", levels=5)

# Save pulses
print("\n💾 Saving pulses...")

# DRAG
drag_df = pd.DataFrame({
    'time_ns': t_drag,
    'amplitude': amp_drag,
    'phase_rad': phase_drag
})
drag_df.to_csv('results/pulses/drag_xgate_final.csv', index=False)
print(f"  ✅ DRAG saved (fidelity: {fid_drag*100:.2f}%)")

# Optimized
opt_df = pd.DataFrame({
    'time_ns': t_fine_opt,
    'amplitude': amp_opt_fine,
    'phase_rad': phase_opt_fine
})
opt_df.to_csv('results/pulses/optimized_xgate_final.csv', index=False)
print(f"  ✅ Optimized saved (fidelity: {fid_opt_fine*100:.2f}%)")

# Plot results
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# DRAG pulse
axes[0,0].plot(t_drag, amp_drag, 'b-', linewidth=2)
axes[0,0].set_title('DRAG Pulse Amplitude')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude (GHz)')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_drag, phase_drag, 'r--', linewidth=2)
axes[0,1].set_title('DRAG Phase')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].grid(True, alpha=0.3)

axes[0,2].plot(t_fine, pop_drag[0], 'g-', label='|0⟩', linewidth=2)
axes[0,2].plot(t_fine, pop_drag[1], 'b-', label='|1⟩', linewidth=2)
if len(pop_drag) > 2:
    axes[0,2].plot(t_fine, pop_drag[2], 'r-', label='|2⟩', linewidth=2)
axes[0,2].set_title(f'DRAG Populations (Fidelity: {fid_drag*100:.2f}%)')
axes[0,2].set_xlabel('Time (ns)')
axes[0,2].set_ylabel('Population')
axes[0,2].legend()
axes[0,2].grid(True, alpha=0.3)

# Optimized pulse
axes[1,0].plot(t_fine_opt, amp_opt_fine, 'b-', linewidth=2)
axes[1,0].set_title('Optimized Pulse Amplitude')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude (GHz)')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(t_fine_opt, phase_opt_fine, 'r--', linewidth=2)
axes[1,1].set_title('Optimized Phase')
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Phase (rad)')
axes[1,1].grid(True, alpha=0.3)

axes[1,2].plot(t_fine_opt, pop_opt[0], 'g-', label='|0⟩', linewidth=2)
axes[1,2].plot(t_fine_opt, pop_opt[1], 'b-', label='|1⟩', linewidth=2)
if len(pop_opt) > 2:
    axes[1,2].plot(t_fine_opt, pop_opt[2], 'r-', label='|2⟩', linewidth=2)
axes[1,2].set_title(f'Optimized Populations (Fidelity: {fid_opt_fine*100:.2f}%)')
axes[1,2].set_xlabel('Time (ns)')
axes[1,2].set_ylabel('Population')
axes[1,2].legend()
axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/xgate_pulses_final.png', dpi=300)
plt.savefig('results/figures/xgate_pulses_final.pdf')
print(f"\n✅ Pulse comparison saved")

print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"DRAG X-gate fidelity: {fid_drag*100:.2f}%")
print(f"Optimized X-gate fidelity: {fid_opt_fine*100:.2f}%")

if fid_drag > 0.99:
    print("\n✅ DRAG achieves >99% fidelity - Hamiltonian is correct!")
elif fid_opt_fine > 0.99:
    print("\n✅ Optimized pulse achieves >99% fidelity - X-gate is possible!")
else:
    print("\n⚠️ Still not working - need to check Hamiltonian parameters")


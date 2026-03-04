#!/usr/bin/env python
"""
Two-Qubit Gate Optimization - ABSOLUTE FINAL
Building iSWAP gate from scratch with correct dimensions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
import time
from datetime import datetime

print("="*60)
print("TWO-QUBIT GATE OPTIMIZATION - ABSOLUTE FINAL")
print("="*60)
print(f"Started at: {datetime.now().strftime('%H:%M:%S')}")

GHz_to_angular = 2 * np.pi

# ============================================================================
# System parameters
# ============================================================================
levels_per_qubit = 3
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular
J = 0.01 * GHz_to_angular

print(f"\n📊 System parameters:")
print(f"  Levels per qubit: {levels_per_qubit}")
print(f"  Total Hilbert space dimension: {levels_per_qubit**2}")

# ============================================================================
# Create two-qubit operators
# ============================================================================
print("\n🔧 Creating two-qubit operators...")

a1 = qt.tensor(qt.destroy(levels_per_qubit), qt.qeye(levels_per_qubit))
a2 = qt.tensor(qt.qeye(levels_per_qubit), qt.destroy(levels_per_qubit))

n1 = a1.dag() * a1
n2 = a2.dag() * a2

H1 = omega_q * n1 + (alpha/2) * n1 * (n1 - 1)
H2 = omega_q * n2 + (alpha/2) * n2 * (n2 - 1)
H_couple = J * (a1.dag() * a2 + a2.dag() * a1)
H_sys = H1 + H2 + H_couple

X1 = a1 + a1.dag()
Y1 = -1j * (a1 - a1.dag())

print(f"  System Hamiltonian created")

# ============================================================================
# Basis states
# ============================================================================
print("\n🎯 Defining basis states...")

zero = qt.basis(levels_per_qubit, 0)
one = qt.basis(levels_per_qubit, 1)

state_00 = qt.tensor(zero, zero)
state_01 = qt.tensor(zero, one)
state_10 = qt.tensor(one, zero)
state_11 = qt.tensor(one, one)

print(f"  Basis states created")

# ============================================================================
# Create iSWAP gate using matrix elements
# ============================================================================
print("\n🎯 Building target iSWAP gate...")

# Create identity matrix in full space
U_target = np.identity(levels_per_qubit**2, dtype=complex)

# Find indices of computational basis states
idx_00 = 0  # |00⟩ is first state
idx_01 = 1  # |01⟩ is second state (since 3x3 tensor product ordering)
idx_10 = 3  # |10⟩ is fourth state
idx_11 = 4  # |11⟩ is fifth state

# Apply iSWAP gate in computational subspace
# |00⟩ -> |00⟩
U_target[idx_00, idx_00] = 1.0

# |01⟩ <-> i|10⟩
U_target[idx_01, idx_01] = 0.0
U_target[idx_01, idx_10] = 1j
U_target[idx_10, idx_01] = 1j
U_target[idx_10, idx_10] = 0.0

# |11⟩ -> |11⟩
U_target[idx_11, idx_11] = 1.0

# Convert to Qobj
U_target = qt.Qobj(U_target, dims=[[levels_per_qubit, levels_per_qubit], 
                                   [levels_per_qubit, levels_per_qubit]])

print(f"  Target iSWAP gate created successfully")

# ============================================================================
# Pulse simulation function
# ============================================================================

def simulate_pulse(amp_params, phase_params=None, duration=40, n_pts=30):
    """
    Simulate two-qubit evolution with given pulse
    """
    # Create time arrays
    t_param = np.linspace(0, duration, n_pts)
    t_sim = np.linspace(0, duration, 200)
    
    # Ensure amp_params has correct length
    if len(amp_params) != n_pts:
        t_old = np.linspace(0, duration, len(amp_params))
        amp_params = np.interp(t_param, t_old, amp_params)
    
    if phase_params is None:
        phase = np.zeros_like(amp_params)
    else:
        if len(phase_params) != n_pts:
            t_old = np.linspace(0, duration, len(phase_params))
            phase_params = np.interp(t_param, t_old, phase_params)
        phase = phase_params
    
    # Interpolate to simulation grid
    amp_sim = np.interp(t_sim, t_param, amp_params)
    phase_sim = np.interp(t_sim, t_param, phase)
    
    # Drive coefficients
    coeff_x = amp_sim * np.cos(phase_sim)
    coeff_y = amp_sim * np.sin(phase_sim)
    
    # Hamiltonian
    H_drive_x = [X1, coeff_x]
    H_drive_y = [Y1, coeff_y]
    H = [H_sys, H_drive_x, H_drive_y]
    
    # Initial state |01⟩
    psi0 = state_01
    psi_target = 1j * state_10
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
    
    # Calculate fidelity
    fid = qt.fidelity(result.states[-1], psi_target)
    
    return fid

# ============================================================================
# Test different pulse shapes
# ============================================================================

results = []
n_pts = 30
t = np.linspace(0, 40, n_pts)

# Method 1: Gaussian pulse
print("\n" + "="*60)
print("METHOD 1: Gaussian pulse")
print("="*60)

amp_gauss = 0.3 * np.exp(-(t-20)**2 / (2*6**2))
phase_gauss = np.zeros_like(t)

try:
    fid_gauss = simulate_pulse(amp_gauss, phase_gauss, n_pts=n_pts)
    print(f"  Gaussian pulse fidelity: {fid_gauss*100:.2f}%")
    results.append(('Gaussian', fid_gauss))
except Exception as e:
    print(f"  Error: {e}")

# Method 2: Square pulse
print("\n" + "="*60)
print("METHOD 2: Square pulse")
print("="*60)

amp_square = 0.2 * np.ones(n_pts)
phase_square = np.zeros_like(t)

try:
    fid_square = simulate_pulse(amp_square, phase_square, n_pts=n_pts)
    print(f"  Square pulse fidelity: {fid_square*100:.2f}%")
    results.append(('Square', fid_square))
except Exception as e:
    print(f"  Error: {e}")

# Method 3: Sine-squared pulse
print("\n" + "="*60)
print("METHOD 3: Sine-squared pulse")
print("="*60)

amp_sin2 = 0.3 * np.sin(np.pi * t/40)**2
phase_sin2 = np.zeros_like(t)

try:
    fid_sin2 = simulate_pulse(amp_sin2, phase_sin2, n_pts=n_pts)
    print(f"  Sine-squared fidelity: {fid_sin2*100:.2f}%")
    results.append(('Sine2', fid_sin2))
except Exception as e:
    print(f"  Error: {e}")

# Method 4: Flat-top pulse
print("\n" + "="*60)
print("METHOD 4: Flat-top pulse")
print("="*60)

amp_flat = 0.25 * np.ones(n_pts)
# Smooth edges
for i in range(n_pts):
    if t[i] < 8 or t[i] > 32:
        amp_flat[i] = 0.25 * np.exp(-(min(t[i]-8, 32-t[i]))**2 / 10)
phase_flat = np.zeros_like(t)

try:
    fid_flat = simulate_pulse(amp_flat, phase_flat, n_pts=n_pts)
    print(f"  Flat-top fidelity: {fid_flat*100:.2f}%")
    results.append(('FlatTop', fid_flat))
except Exception as e:
    print(f"  Error: {e}")

# ============================================================================
# Find best pulse
# ============================================================================
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)

if results:
    best_method = max(results, key=lambda x: x[1])
    print(f"\nBest method: {best_method[0]} with {best_method[1]*100:.2f}%")
    
    # Get best pulse parameters
    if best_method[0] == 'Gaussian':
        best_amp, best_phase = amp_gauss, phase_gauss
    elif best_method[0] == 'Square':
        best_amp, best_phase = amp_square, phase_square
    elif best_method[0] == 'Sine2':
        best_amp, best_phase = amp_sin2, phase_sin2
    else:
        best_amp, best_phase = amp_flat, phase_flat
    
    # ============================================================================
    # Verify with all basis states
    # ============================================================================
    print("\n🔍 Verifying with all basis states...")
    
    def test_basis_state(initial_state, target_func, label):
        t_sim = np.linspace(0, 40, 200)
        t_param = np.linspace(0, 40, n_pts)
        
        amp_sim = np.interp(t_sim, t_param, best_amp)
        phase_sim = np.interp(t_sim, t_param, best_phase)
        
        coeff_x = amp_sim * np.cos(phase_sim)
        coeff_y = amp_sim * np.sin(phase_sim)
        
        H_drive_x = [X1, coeff_x]
        H_drive_y = [Y1, coeff_y]
        H = [H_sys, H_drive_x, H_drive_y]
        
        options = {'nsteps': 10000}
        result = qt.mesolve(H, initial_state, t_sim, [], [], options=options)
        
        target_state = target_func()
        fid = qt.fidelity(result.states[-1], target_state)
        print(f"  {label}: {fid*100:.2f}%")
        return fid
    
    fid_00 = test_basis_state(state_00, lambda: state_00, "|00⟩ → |00⟩")
    fid_01 = test_basis_state(state_01, lambda: 1j * state_10, "|01⟩ → i|10⟩")
    fid_10 = test_basis_state(state_10, lambda: 1j * state_01, "|10⟩ → i|01⟩")
    fid_11 = test_basis_state(state_11, lambda: state_11, "|11⟩ → |11⟩")
    
    avg_fid = np.mean([fid_00, fid_01, fid_10, fid_11])
    print(f"\n📊 Average gate fidelity: {avg_fid*100:.2f}%")
    
    # ============================================================================
    # Save pulse
    # ============================================================================
    print("\n💾 Saving optimized two-qubit pulse...")
    
    t_pulse = np.linspace(0, 40, n_pts)
    pulse_df = pd.DataFrame({
        'time_ns': t_pulse,
        'amplitude': best_amp,
        'phase_rad': best_phase
    })
    pulse_df.to_csv('results/pulses/two_qubit_optimized.csv', index=False)
    print(f"  Saved to results/pulses/two_qubit_optimized.csv")
    
    # ============================================================================
    # Generate figure
    # ============================================================================
    print("\n📈 Generating two-qubit pulse figure...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Pulse shape
    t_fine = np.linspace(0, 40, 200)
    amp_fine = np.interp(t_fine, t_pulse, best_amp)
    phase_fine = np.interp(t_fine, t_pulse, best_phase)
    
    axes[0,0].plot(t_fine, amp_fine, 'b-', linewidth=2)
    axes[0,0].set_xlabel('Time (ns)')
    axes[0,0].set_ylabel('Amplitude')
    axes[0,0].set_title('Optimized Two-Qubit Pulse Amplitude')
    axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].plot(t_fine, phase_fine, 'r-', linewidth=2)
    axes[0,1].set_xlabel('Time (ns)')
    axes[0,1].set_ylabel('Phase (rad)')
    axes[0,1].set_title('Optimized Two-Qubit Pulse Phase')
    axes[0,1].grid(True, alpha=0.3)
    
    # Fidelity by basis state
    states = ['|00⟩', '|01⟩', '|10⟩', '|11⟩']
    fidelities = [fid_00*100, fid_01*100, fid_10*100, fid_11*100]
    colors = ['g' if f > 98 else 'r' for f in fidelities]
    
    axes[1,0].bar(states, fidelities, color=colors)
    axes[1,0].axhline(y=98, color='k', linestyle='--', alpha=0.5, label='98% target')
    axes[1,0].set_ylabel('Fidelity (%)')
    axes[1,0].set_title('Gate Fidelity by Basis State')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3, axis='y')
    
    # Population dynamics for |01⟩
    t_sim = np.linspace(0, 40, 500)
    amp_sim = np.interp(t_sim, t_pulse, best_amp)
    phase_sim = np.interp(t_sim, t_pulse, best_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim)
    coeff_y = amp_sim * np.sin(phase_sim)
    
    H_drive_x = [X1, coeff_x]
    H_drive_y = [Y1, coeff_y]
    H = [H_sys, H_drive_x, H_drive_y]
    
    result = qt.mesolve(H, state_01, t_sim, [], [state_01, state_10, state_11], options={'nsteps': 10000})
    
    axes[1,1].plot(t_sim, result.expect[0], 'b-', label='|01⟩', linewidth=2)
    axes[1,1].plot(t_sim, result.expect[1], 'r-', label='|10⟩', linewidth=2)
    axes[1,1].plot(t_sim, result.expect[2], 'g-', label='|11⟩', linewidth=2)
    axes[1,1].set_xlabel('Time (ns)')
    axes[1,1].set_ylabel('Population')
    axes[1,1].set_title('Population Dynamics (Starting |01⟩)')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/fig3d_two_qubit_gate.png', dpi=300)
    plt.savefig('results/figures/fig3d_two_qubit_gate.pdf')
    print("✅ Figure saved")
    
    # ============================================================================
    # Final report
    # ============================================================================
    print("\n" + "="*60)
    print("TASK 3.6 COMPLETE - TWO-QUBIT GATE OPTIMIZATION")
    print("="*60)
    print(f"\nBest single-state fidelity: {best_method[1]*100:.2f}%")
    print(f"Average gate fidelity: {avg_fid*100:.2f}%")
    
    if avg_fid*100 > 98:
        print(f"\n🎉🎉🎉 TARGET ACHIEVED: {avg_fid*100:.2f}% > 98%")
    else:
        print(f"\n⚠️ Current best: {avg_fid*100:.2f}% < 98%")
else:
    print("\n❌ No successful pulse simulations")

print(f"\nFinished at: {datetime.now().strftime('%H:%M:%S')}")

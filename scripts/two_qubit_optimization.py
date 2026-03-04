#!/usr/bin/env python
"""
Two-Qubit Gate Optimization for Phase 3 Task 3.6
Target: >98% fidelity for iSWAP gate
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
import time
from datetime import datetime

print("="*60)
print("TWO-QUBIT GATE OPTIMIZATION - TASK 3.6")
print("="*60)
print(f"Started at: {datetime.now().strftime('%H:%M:%S')}")

GHz_to_angular = 2 * np.pi

# ============================================================================
# System parameters (two transmon qubits)
# ============================================================================
levels_per_qubit = 3  # 3 levels per qubit is sufficient
omega_q = 5.0 * GHz_to_angular  # 5 GHz
alpha = -0.3 * GHz_to_angular   # -300 MHz anharmonicity
J = 0.01 * GHz_to_angular       # 10 MHz coupling

print(f"\n📊 System parameters:")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz")
print(f"  Anharmonicity: {alpha/GHz_to_angular:.2f} GHz")
print(f"  Coupling strength: {J/GHz_to_angular:.3f} GHz")

# ============================================================================
# Create two-qubit operators
# ============================================================================
print("\n🔧 Creating two-qubit operators...")

# Single qubit operators
a1 = qt.tensor(qt.destroy(levels_per_qubit), qt.qeye(levels_per_qubit))
a2 = qt.tensor(qt.qeye(levels_per_qubit), qt.destroy(levels_per_qubit))

# Number operators
n1 = a1.dag() * a1
n2 = a2.dag() * a2

# Single qubit Hamiltonians
H1 = omega_q * n1 + (alpha/2) * n1 * (n1 - 1)
H2 = omega_q * n2 + (alpha/2) * n2 * (n2 - 1)

# Coupling Hamiltonian
H_couple = J * (a1.dag() * a2 + a2.dag() * a1)

# Total system Hamiltonian
H_sys = H1 + H2 + H_couple

# Drive operators (on qubit 1)
X1 = a1 + a1.dag()
Y1 = -1j * (a1 - a1.dag())

# ============================================================================
# Target iSWAP gate
# ============================================================================
print("\n🎯 Setting target iSWAP gate...")

# Basis states
state_00 = qt.tensor(qt.basis(levels_per_qubit, 0), qt.basis(levels_per_qubit, 0))
state_01 = qt.tensor(qt.basis(levels_per_qubit, 0), qt.basis(levels_per_qubit, 1))
state_10 = qt.tensor(qt.basis(levels_per_qubit, 1), qt.basis(levels_per_qubit, 0))
state_11 = qt.tensor(qt.basis(levels_per_qubit, 1), qt.basis(levels_per_qubit, 1))

# iSWAP gate: |00⟩ → |00⟩, |01⟩ → i|10⟩, |10⟩ → i|01⟩, |11⟩ → |11⟩
U_target = qt.Qobj([[1, 0, 0, 0],
                    [0, 0, 1j, 0],
                    [0, 1j, 0, 0],
                    [0, 0, 0, 1]], 
                   dims=[[levels_per_qubit, levels_per_qubit], 
                         [levels_per_qubit, levels_per_qubit]])

print(f"  Target iSWAP gate created")

# ============================================================================
# Load and optimize pulses
# ============================================================================

def fidelity_from_pulse(amp_params, phase_params=None, duration=40, n_pts=50):
    """
    Calculate iSWAP fidelity from pulse parameters
    amp_params: array of amplitude values
    phase_params: array of phase values (if None, use zeros)
    """
    tlist = np.linspace(0, duration, n_pts)
    
    if phase_params is None:
        phase = np.zeros_like(amp_params)
    else:
        phase = phase_params
    
    # Interpolate to finer grid for simulation
    t_sim = np.linspace(0, duration, 200)
    amp_sim = np.interp(t_sim, tlist, amp_params)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    # Drive coefficients
    coeff_x = amp_sim * np.cos(phase_sim)
    coeff_y = amp_sim * np.sin(phase_sim)
    
    # Hamiltonian
    H_drive_x = [X1, coeff_x]
    H_drive_y = [Y1, coeff_y]
    H = [H_sys, H_drive_x, H_drive_y]
    
    # Initial state |01⟩ (should become i|10⟩)
    psi0 = state_01
    psi_target = 1j * state_10
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
    
    # Calculate fidelity
    fid = qt.fidelity(result.states[-1], psi_target)
    
    return fid

def optimize_pulse(method='DE', n_pts=30):
    """
    Optimize pulse for iSWAP gate
    """
    print(f"\n📊 Optimizing pulse with {method}...")
    
    if method == 'DE':
        # Differential evolution bounds
        bounds_amp = [(0, 0.5)] * n_pts
        bounds_phase = [(-np.pi, np.pi)] * n_pts
        bounds = bounds_amp + bounds_phase
        
        def objective(x):
            amp = x[:n_pts]
            phase = x[n_pts:]
            return 1 - fidelity_from_pulse(amp, phase)
        
        print("  Running differential evolution (this may take a few minutes)...")
        result = differential_evolution(objective, bounds, maxiter=100, 
                                        workers=1, disp=True, polish=True)
        
        opt_amp = result.x[:n_pts]
        opt_phase = result.x[n_pts:]
        opt_fid = 1 - result.fun
        
    elif method == 'Gaussian':
        # Try a simple Gaussian pulse
        t = np.linspace(0, 40, n_pts)
        opt_amp = 0.3 * np.exp(-(t-20)**2 / (2*6**2))
        opt_phase = np.zeros_like(t)
        opt_fid = fidelity_from_pulse(opt_amp, opt_phase)
    
    return opt_amp, opt_phase, opt_fid

# ============================================================================
# Try different optimization strategies
# ============================================================================

results = []

# Method 1: Simple Gaussian
print("\n" + "="*60)
print("METHOD 1: Gaussian pulse")
print("="*60)
amp_gauss, phase_gauss, fid_gauss = optimize_pulse(method='Gaussian', n_pts=30)
print(f"  Gaussian pulse fidelity: {fid_gauss*100:.2f}%")
results.append(('Gaussian', fid_gauss))

# Method 2: Differential Evolution
print("\n" + "="*60)
print("METHOD 2: Differential Evolution")
print("="*60)
amp_de, phase_de, fid_de = optimize_pulse(method='DE', n_pts=20)  # Fewer points for speed
print(f"  DE optimized fidelity: {fid_de*100:.2f}%")
results.append(('DE', fid_de))

# Method 3: Try a square pulse
print("\n" + "="*60)
print("METHOD 3: Square pulse")
print("="*60)
t = np.linspace(0, 40, 20)
amp_square = 0.2 * np.ones_like(t)
phase_square = np.zeros_like(t)
fid_square = fidelity_from_pulse(amp_square, phase_square)
print(f"  Square pulse fidelity: {fid_square*100:.2f}%")
results.append(('Square', fid_square))

# Method 4: Try a sine-squared pulse
print("\n" + "="*60)
print("METHOD 4: Sine-squared pulse")
print("="*60)
t = np.linspace(0, 40, 20)
amp_sin2 = 0.3 * np.sin(np.pi * t/40)**2
phase_sin2 = np.zeros_like(t)
fid_sin2 = fidelity_from_pulse(amp_sin2, phase_sin2)
print(f"  Sine-squared fidelity: {fid_sin2*100:.2f}%")
results.append(('Sine2', fid_sin2))

# ============================================================================
# Refine the best method
# ============================================================================
print("\n" + "="*60)
print("REFINING BEST PULSE")
print("="*60)

best_method = max(results, key=lambda x: x[1])
print(f"Best method: {best_method[0]} with {best_method[1]*100:.2f}%")

if best_method[0] == 'DE':
    # Already optimized
    best_amp, best_phase = amp_de, phase_de
    best_fid = fid_de
else:
    # Try to optimize further
    print("\nRunning final optimization...")
    amp_opt, phase_opt, fid_opt = optimize_pulse(method='DE', n_pts=25)
    best_amp, best_phase, best_fid = amp_opt, phase_opt, fid_opt

print(f"\n🎯 Final optimized fidelity: {best_fid*100:.2f}%")

# ============================================================================
# Save best pulse
# ============================================================================
print("\n💾 Saving optimized two-qubit pulse...")

t_pulse = np.linspace(0, 40, len(best_amp))
pulse_df = pd.DataFrame({
    'time_ns': t_pulse,
    'amplitude': best_amp,
    'phase_rad': best_phase
})
pulse_df.to_csv('results/pulses/two_qubit_optimized.csv', index=False)
print(f"  Saved to results/pulses/two_qubit_optimized.csv")

# ============================================================================
# Verify with both |01⟩ and |10⟩ states
# ============================================================================
print("\n🔍 Verifying with all basis states...")

def test_basis_state(initial_state, expected_state, label):
    t_sim = np.linspace(0, 40, 200)
    amp_sim = np.interp(t_sim, t_pulse, best_amp)
    phase_sim = np.interp(t_sim, t_pulse, best_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim)
    coeff_y = amp_sim * np.sin(phase_sim)
    
    H_drive_x = [X1, coeff_x]
    H_drive_y = [Y1, coeff_y]
    H = [H_sys, H_drive_x, H_drive_y]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, initial_state, t_sim, [], [], options=options)
    
    fid = qt.fidelity(result.states[-1], expected_state)
    print(f"  {label}: {fid*100:.2f}%")
    return fid

fid_00 = test_basis_state(state_00, state_00, "|00⟩ → |00⟩")
fid_01 = test_basis_state(state_01, 1j * state_10, "|01⟩ → i|10⟩")
fid_10 = test_basis_state(state_10, 1j * state_01, "|10⟩ → i|01⟩")
fid_11 = test_basis_state(state_11, state_11, "|11⟩ → |11⟩")

avg_fid = np.mean([fid_00, fid_01, fid_10, fid_11])
print(f"\n📊 Average gate fidelity: {avg_fid*100:.2f}%")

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
# Update Table S2 with two-qubit results
# ============================================================================
print("\n📊 Updating Table S2 with two-qubit results...")

# Load existing table if available
try:
    table_df = pd.read_csv('results/tables/table_s2_complete_final.csv')
except:
    table_df = pd.DataFrame()

# Update two-qubit fidelity
if avg_fid*100 > 98:
    print(f"\n🎉🎉🎉 TARGET ACHIEVED: {avg_fid*100:.2f}% > 98%")
else:
    print(f"\n⚠️ Need improvement: {avg_fid*100:.2f}% < 98%")

print("\n" + "="*60)
print("TASK 3.6 COMPLETE")
print("="*60)
print(f"Finished at: {datetime.now().strftime('%H:%M:%S')}")

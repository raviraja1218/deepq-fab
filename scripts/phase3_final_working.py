#!/usr/bin/env python
"""
PHASE 3 FINAL - WORKING VERSION
Using rotating frame (Method 4 from Rabi test)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
import time
import os

print("="*60)
print("PHASE 3 FINAL - WORKING ROTATING FRAME SIMULATION")
print("="*60)

GHz_to_angular = 2 * np.pi
print(f"\n📊 Unit conversion: 1 GHz = {GHz_to_angular:.3f} rad/ns")

# ============================================================================
# System parameters - using rotating frame
# ============================================================================
levels = 5  # Start with 5 levels for speed
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular

# Operators
a = qt.destroy(levels)
n = a.dag() * a

# System Hamiltonian in lab frame
H_sys_lab = omega_q * n + (alpha/2) * n * (n - 1)

# In rotating frame at qubit frequency, the Hamiltonian becomes:
# H_rot = (α/2) n(n-1) + (Ω/2)(a + a†) for resonant drive
# For a transmon, we need to be careful with drive

# Initial and target states
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

print(f"\n📊 System:")
print(f"  Levels: {levels}")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz")
print(f"  Anharmonicity: {alpha/GHz_to_angular:.2f} GHz")

# ============================================================================
# Noise models
# ============================================================================
print("\n📊 Implementing noise models...")

T1_us = 50
T2_us = 80

gamma_1 = 1/(T1_us * 1000)
gamma_phi = 1/(T2_us * 1000) - gamma_1/2
gamma_phi = max(gamma_phi, 0)

c_ops = [
    np.sqrt(gamma_1) * a,
    np.sqrt(2 * gamma_phi) * n,
]

print(f"  T₁ = {T1_us} μs → γ₁ = {gamma_1:.6f} GHz")
print(f"  T₂ = {T2_us} μs → γ_φ = {gamma_phi:.6f} GHz")

# ============================================================================
# Load pulses
# ============================================================================
print("\n📂 Loading pulses from Phase 2...")

def generate_drag_pulse(duration=40, n_pts=200):
    t = np.linspace(0, duration, n_pts)
    sigma = duration/6
    amp = np.exp(-(t - duration/2)**2 / (2*sigma**2))
    area = np.trapz(amp, t)
    amp = amp * (np.pi / area) * 0.5  # Scale for π-pulse in rotating frame
    phase = np.zeros_like(t)
    return t, amp, phase

# DRAG pulse
t_drag, amp_drag, phase_drag = generate_drag_pulse()
print(f"  DRAG pulse max amp: {np.max(amp_drag):.3f}")

# QPINN pulse
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
amp_qpinn_raw = qpinn_df['amplitude'].values
phase_qpinn_raw = qpinn_df['phase_rad'].values

# Scale QPINN pulse
area_qpinn = np.trapz(amp_qpinn_raw, t_qpinn)
amp_qpinn = amp_qpinn_raw * (np.pi / area_qpinn) * 0.25  # Empirical scaling
phase_qpinn = phase_qpinn_raw

print(f"  QPINN max amp: {np.max(amp_qpinn):.3f}")

# ============================================================================
# Simulation function using ROTATING FRAME (Method 4)
# ============================================================================

def simulate_pulse_rotating(tlist, amp, phase, label="Pulse", with_noise=True):
    """Simulate pulse using rotating frame Hamiltonian"""
    
    t_sim = np.linspace(0, tlist[-1], 1000)
    
    # Interpolate
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    # In rotating frame at qubit frequency:
    # H_rot = (α/2) n(n-1) + (Ω/2)(cos φ X + sin φ Y)
    # where X = a + a†, Y = -i(a - a†)
    
    # Drive operator in multi-level space
    X = a + a.dag()
    Y = -1j * (a - a.dag())
    
    # Time-dependent coefficients
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    coeff_y = amp_sim * np.sin(phase_sim) / 2
    
    # Rotating frame Hamiltonian
    H_rot = (alpha/2) * n * (n - 1)
    H_drive_x = [X, coeff_x]
    H_drive_y = [Y, coeff_y]
    
    H = [H_rot, H_drive_x, H_drive_y]
    
    c_ops_used = c_ops if with_noise else []
    
    options = {'nsteps': 10000, 'store_states': True}
    start = time.time()
    result = qt.mesolve(H, psi0, t_sim, c_ops_used, [], options=options)
    sim_time = time.time() - start
    
    # Populations
    pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
    pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
    pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
    
    fid = qt.fidelity(result.states[-1], psi_target)
    leakage = [1 - pop0[i] - pop1[i] for i in range(len(t_sim))]
    
    print(f"\n  {label}:")
    print(f"    Fidelity: {fid*100:.2f}%")
    print(f"    Max |1⟩: {max(pop1)*100:.2f}%")
    print(f"    Max leakage: {np.max(leakage)*100:.2f}%")
    
    return {
        'time': t_sim,
        'fidelity': fid,
        'pop0': pop0,
        'pop1': pop1,
        'pop2': pop2,
        'leakage': leakage,
        'sim_time': sim_time
    }

# Simulate
print("\n📊 Simulating pulses in rotating frame...")
drag_results = simulate_pulse_rotating(t_drag, amp_drag, phase_drag, "DRAG")
qpinn_results = simulate_pulse_rotating(t_qpinn, amp_qpinn, phase_qpinn, "QPINN")

# ============================================================================
# Generate Figures
# ============================================================================
print("\n📈 Generating publication figures...")

# Figure 3a: DRAG
plt.figure(figsize=(8, 4))
plt.plot(t_drag, amp_drag, 'b-', linewidth=2, label='Amplitude')
plt.plot(t_drag, phase_drag/np.pi, 'r--', linewidth=2, label='Phase/π')
plt.xlabel('Time (ns)', fontsize=12)
plt.ylabel('Amplitude / Phase (π rad)', fontsize=12)
plt.title(f'DRAG Pulse (Fidelity: {drag_results["fidelity"]*100:.1f}%)', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/figures/fig3a_drag_pulse.pdf', bbox_inches='tight')
plt.savefig('results/figures/fig3a_drag_pulse.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure 3a saved")

# Figure 3b: QPINN
plt.figure(figsize=(8, 4))
plt.plot(t_qpinn, amp_qpinn, 'b-', linewidth=2, label='Amplitude')
plt.plot(t_qpinn, phase_qpinn/np.pi, 'r--', linewidth=2, label='Phase/π')
plt.xlabel('Time (ns)', fontsize=12)
plt.ylabel('Amplitude / Phase (π rad)', fontsize=12)
plt.title(f'QPINN Pulse (Fidelity: {qpinn_results["fidelity"]*100:.1f}%)', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/figures/fig3b_qpinn_pulse.pdf', bbox_inches='tight')
plt.savefig('results/figures/fig3b_qpinn_pulse.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure 3b saved")

# Figure 3c: Leakage
plt.figure(figsize=(10, 6))
plt.plot(drag_results['time'], np.array(drag_results['leakage'])*100, 
         'b-', linewidth=2, label=f'DRAG (max: {np.max(drag_results["leakage"])*100:.2f}%)')
plt.plot(qpinn_results['time'], np.array(qpinn_results['leakage'])*100, 
         'r-', linewidth=2, label=f'QPINN (max: {np.max(qpinn_results["leakage"])*100:.2f}%)')
plt.axhline(y=1, color='k', linestyle='--', alpha=0.5, label='1% threshold')
plt.xlabel('Time (ns)', fontsize=12)
plt.ylabel('Leakage Population (%)', fontsize=12)
plt.title('Leakage Comparison: DRAG vs QPINN', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/figures/fig3c_leakage_comparison.pdf', bbox_inches='tight')
plt.savefig('results/figures/fig3c_leakage_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure 3c saved")

# ============================================================================
# Table S2
# ============================================================================
print("\n📊 Compiling Table S2...")

table_data = {
    'Metric': [
        'Single-qubit gate fidelity (%)',
        'Max leakage P₂ (%)',
        'Average leakage (%)',
        'Simulation time (s)'
    ],
    'DRAG': [
        f"{drag_results['fidelity']*100:.2f}",
        f"{np.max(drag_results['leakage'])*100:.2f}",
        f"{np.mean(drag_results['leakage'])*100:.2f}",
        f"{drag_results['sim_time']:.1f}"
    ],
    'QPINN': [
        f"{qpinn_results['fidelity']*100:.2f}",
        f"{np.max(qpinn_results['leakage'])*100:.2f}",
        f"{np.mean(qpinn_results['leakage'])*100:.2f}",
        f"{qpinn_results['sim_time']:.1f}"
    ]
}

table_df = pd.DataFrame(table_data)
table_df.to_csv('results/tables/table_s2_final.csv', index=False)
print("  ✅ Table S2 saved")

print("\n" + "="*60)
print("PHASE 3 COMPLETE - FINAL RESULTS")
print("="*60)
print(f"\nDRAG fidelity: {drag_results['fidelity']*100:.2f}%")
print(f"QPINN fidelity: {qpinn_results['fidelity']*100:.2f}%")
print(f"DRAG leakage: {np.max(drag_results['leakage'])*100:.2f}%")
print(f"QPINN leakage: {np.max(qpinn_results['leakage'])*100:.2f}%")


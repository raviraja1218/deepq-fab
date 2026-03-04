#!/usr/bin/env python
"""
PHASE 3 - WORKING VERSION with correct RWA implementation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d

print("="*60)
print("PHASE 3 - WORKING QUANTUM SIMULATION")
print("="*60)

GHz_to_angular = 2 * np.pi
print(f"\n📊 Unit conversion: 1 GHz = {GHz_to_angular:.3f} rad/ns")

# ============================================================================
# System parameters
# ============================================================================
levels = 5
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular

# Operators
a = qt.destroy(levels)
n = a.dag() * a

# System Hamiltonian
H_sys = omega_q * n + (alpha/2) * n * (n - 1)

# Drive operator (in lab frame)
drive_op = a + a.dag()

# Initial and target states
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

print(f"\n📊 System:")
print(f"  Levels: {levels}")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz")
print(f"  Anharmonicity: {alpha/GHz_to_angular:.2f} GHz")

# ============================================================================
# Load pulses
# ============================================================================

print("\n📂 Loading pulses from Phase 2...")

def generate_drag_pulse(duration=40, n_pts=200):
    t = np.linspace(0, duration, n_pts)
    sigma = duration/6
    amp = np.exp(-(t - duration/2)**2 / (2*sigma**2))
    area = np.trapz(amp, t)
    amp = amp * (np.pi / area)
    phase = np.zeros_like(t)
    return t, amp, phase

t_drag, amp_drag, phase_drag = generate_drag_pulse()
print(f"  DRAG pulse area: {np.trapz(amp_drag, t_drag):.3f}")

# QPINN pulse
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
amp_qpinn_raw = qpinn_df['amplitude'].values
phase_qpinn_raw = qpinn_df['phase_rad'].values

# Scale QPINN pulse
area_qpinn = np.trapz(amp_qpinn_raw, t_qpinn)
amp_qpinn = amp_qpinn_raw * (np.pi / area_qpinn) * 0.5
phase_qpinn = phase_qpinn_raw

print(f"  QPINN scaled area: {np.trapz(amp_qpinn, t_qpinn):.3f}")

# ============================================================================
# CORRECT RWA IMPLEMENTATION
# ============================================================================

def simulate_pulse_rwa(tlist, amp, phase, label="Pulse"):
    """
    Simulate using Rotating Wave Approximation
    In the rotating frame, the Hamiltonian is:
    H_rot = (Δ/2) σz + (Ω/2)(cos φ σx + sin φ σy)
    For resonant drive, Δ = 0
    """
    
    # Time grid
    t_sim = np.linspace(0, tlist[-1], 1000)
    
    # Interpolate
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    # In RWA, the drive couples only between |0⟩ and |1⟩
    # Create projection operators
    P01 = qt.projection(levels, 0, 1) + qt.projection(levels, 1, 0)  # σx in subspace
    P02 = qt.projection(levels, 0, 2) + qt.projection(levels, 2, 0)  # Leakage terms
    P12 = qt.projection(levels, 1, 2) + qt.projection(levels, 2, 1)
    
    # RWA Hamiltonian in multi-level space
    # H_rwa = (Ω/2)(cos φ σx + sin φ σy) in the qubit subspace
    H_x = P01  # σx in qubit subspace
    H_y = -1j * (qt.projection(levels, 0, 1) - qt.projection(levels, 1, 0))  # σy
    
    # Time-dependent coefficients
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    coeff_y = amp_sim * np.sin(phase_sim) / 2
    
    # Total Hamiltonian (system + drive in RWA)
    H = [H_sys,
         [H_x, coeff_x],
         [H_y, coeff_y]]
    
    options = {'nsteps': 10000, 'store_states': True}
    result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
    
    # Calculate populations
    pop = []
    for i in range(min(levels, 3)):
        pop.append([qt.expect(qt.fock_dm(levels, i), s) for s in result.states])
    
    # Fidelity with target
    fid = qt.fidelity(result.states[-1], psi_target)
    
    print(f"\n  {label}:")
    print(f"    Final fidelity: {fid*100:.2f}%")
    print(f"    Final |0⟩: {pop[0][-1]:.3f}, |1⟩: {pop[1][-1]:.3f}")
    if len(pop) > 2:
        print(f"    Max |2⟩: {np.max(pop[2]):.3f}")
    
    return {
        'time': t_sim,
        'fidelity': fid,
        'pop0': pop[0],
        'pop1': pop[1],
        'pop2': pop[2] if len(pop) > 2 else None
    }

# Simulate both pulses
print("\n📊 Simulating DRAG pulse (RWA)...")
drag_results = simulate_pulse_rwa(t_drag, amp_drag, phase_drag, "DRAG")

print("\n📊 Simulating QPINN pulse (RWA)...")
qpinn_results = simulate_pulse_rwa(t_qpinn, amp_qpinn, phase_qpinn, "QPINN")

# ============================================================================
# Generate figures
# ============================================================================

print("\n📈 Generating figures...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# DRAG
axes[0,0].plot(t_drag, amp_drag, 'b-', linewidth=2)
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].set_title('DRAG Amplitude')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_drag, phase_drag, 'r--', linewidth=2)
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].set_title('DRAG Phase')
axes[0,1].grid(True, alpha=0.3)

axes[0,2].plot(drag_results['time'], drag_results['pop0'], 'g-', label='|0⟩', linewidth=2)
axes[0,2].plot(drag_results['time'], drag_results['pop1'], 'b-', label='|1⟩', linewidth=2)
if drag_results['pop2'] is not None:
    axes[0,2].plot(drag_results['time'], drag_results['pop2'], 'r-', label='|2⟩', linewidth=2)
axes[0,2].set_xlabel('Time (ns)')
axes[0,2].set_ylabel('Population')
axes[0,2].set_title(f'DRAG (Fidelity: {drag_results["fidelity"]*100:.2f}%)')
axes[0,2].legend()
axes[0,2].grid(True, alpha=0.3)

# QPINN
axes[1,0].plot(t_qpinn, amp_qpinn, 'b-', linewidth=2)
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].set_title('QPINN Amplitude')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(t_qpinn, phase_qpinn, 'r--', linewidth=2)
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Phase (rad)')
axes[1,1].set_title('QPINN Phase')
axes[1,1].grid(True, alpha=0.3)

axes[1,2].plot(qpinn_results['time'], qpinn_results['pop0'], 'g-', label='|0⟩', linewidth=2)
axes[1,2].plot(qpinn_results['time'], qpinn_results['pop1'], 'b-', label='|1⟩', linewidth=2)
if qpinn_results['pop2'] is not None:
    axes[1,2].plot(qpinn_results['time'], qpinn_results['pop2'], 'r-', label='|2⟩', linewidth=2)
axes[1,2].set_xlabel('Time (ns)')
axes[1,2].set_ylabel('Population')
axes[1,2].set_title(f'QPINN (Fidelity: {qpinn_results["fidelity"]*100:.2f}%)')
axes[1,2].legend()
axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/fig3_working.png', dpi=300)
plt.savefig('results/figures/fig3_working.pdf')
print("  ✅ Figure saved")

# Results table
results_table = pd.DataFrame({
    'Metric': ['Gate Fidelity (%)', 'Max |2⟩ Population (%)'],
    'DRAG': [f"{drag_results['fidelity']*100:.2f}", 
             f"{np.max(drag_results['pop2'])*100:.2f}" if drag_results['pop2'] is not None else '0.00'],
    'QPINN': [f"{qpinn_results['fidelity']*100:.2f}", 
              f"{np.max(qpinn_results['pop2'])*100:.2f}" if qpinn_results['pop2'] is not None else '0.00']
})

results_table.to_csv('results/tables/table_s3_working.csv', index=False)
print("  ✅ Table saved")

print("\n" + "="*60)
print("PHASE 3 SUMMARY")
print("="*60)
print(f"DRAG fidelity: {drag_results['fidelity']*100:.2f}%")
print(f"QPINN fidelity: {qpinn_results['fidelity']*100:.2f}%")


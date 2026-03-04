#!/usr/bin/env python
"""
Phase 3 Simulation using REAL qubit parameters from dataset
Using advanced scaled parameters (ωq = 5 GHz)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
import time
from pathlib import Path

print("="*60)
print("PHASE 3 SIMULATION - CORRECTED DATASET-DERIVED PARAMETERS")
print("="*60)

GHz_to_angular = 2 * np.pi

# ============================================================================
# Load the CORRECT dataset-derived qubit parameters (advanced version)
# ============================================================================
params_file = Path('results/processed_data/qubit_params_advanced.csv')
if not params_file.exists():
    print(f"❌ Error: {params_file} not found")
    print("Please run src/simulation/derive_qubit_params_advanced.py first")
    exit(1)

params_df = pd.read_csv(params_file)
print(f"\n📊 Loaded parameters for {len(params_df)} devices (advanced scaling)")

# Select representative device (first one - they all have ωq=5 GHz)
device_params = params_df.iloc[0]

print("\n📊 Using device Run {}:".format(device_params['run_id']))
print(f"  ωq = {device_params['omega_final_GHz']:.2f} GHz")
print(f"  EJ = {device_params['EJ_final_GHz']:.2f} GHz")
print(f"  EC = {device_params['EC_MHz']:.0f} MHz")
print(f"  α = {device_params['alpha_final_MHz']:.0f} MHz")
print(f"  EJ/EC = {device_params['EJ_EC_ratio_final']:.1f}")
print(f"  T1 = {device_params['T1_us']:.1f} μs")
print(f"  T2 = {device_params['T2_us']:.1f} μs")

# ============================================================================
# Convert to simulation parameters
# ============================================================================
omega_q = device_params['omega_final_GHz'] * GHz_to_angular
alpha = device_params['alpha_final_GHz'] * GHz_to_angular
gamma_1 = 1/(device_params['T1_us'] * 1000)  # Convert μs to ns, then to GHz
gamma_phi = 1/(device_params['T2_us'] * 1000) - gamma_1/2
gamma_phi = max(gamma_phi, 0)

print(f"\n📊 Simulation parameters:")
print(f"  ωq = {omega_q/GHz_to_angular:.2f} GHz")
print(f"  α = {alpha/GHz_to_angular:.3f} GHz")
print(f"  γ₁ = {gamma_1:.6f} GHz")
print(f"  γ_φ = {gamma_phi:.6f} GHz")

# ============================================================================
# Create system with REAL parameters
# ============================================================================
levels = 5
a = qt.destroy(levels)
n = a.dag() * a

# System Hamiltonian
H_sys = omega_q * n + (alpha/2) * n * (n - 1)

# Noise operators
c_ops = [
    np.sqrt(gamma_1) * a,
    np.sqrt(2 * gamma_phi) * n,
]

# Initial and target states
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

# Drive operator
X = a + a.dag()

# ============================================================================
# Load pulses
# ============================================================================
print("\n📂 Loading pulses from Phase 2...")

# DRAG pulse (optimized)
drag_df = pd.read_csv('results/pulses/drag_optimized.csv')
t_drag = drag_df['time_ns'].values
amp_drag = drag_df['amplitude'].values
phase_drag = drag_df['phase_rad'].values

# QPINN pulse
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
amp_qpinn = qpinn_df['amplitude'].values
phase_qpinn = qpinn_df['phase_rad'].values

# ============================================================================
# Simulation function
# ============================================================================
def simulate_pulse(tlist, amp, phase, label="Pulse"):
    """Simulate pulse with REAL qubit parameters"""
    
    t_sim = np.linspace(0, tlist[-1], 1000)
    
    # Interpolate
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    # Rotating frame Hamiltonian
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000, 'store_states': True}
    start = time.time()
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    sim_time = time.time() - start
    
    # Populations
    pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
    pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
    pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
    
    fid = qt.fidelity(result.states[-1], psi_target)
    leakage = [1 - pop0[i] - pop1[i] for i in range(len(t_sim))]
    
    print(f"\n  {label}:")
    print(f"    Fidelity: {fid*100:.2f}%")
    print(f"    Max leakage: {np.max(leakage)*100:.2f}%")
    print(f"    Time: {sim_time:.2f}s")
    
    return {
        'time': t_sim,
        'fidelity': fid,
        'pop0': pop0,
        'pop1': pop1,
        'pop2': pop2,
        'leakage': leakage,
        'sim_time': sim_time
    }

# Simulate both pulses
print("\n📊 Simulating with REAL parameters (ωq = 5 GHz)...")
drag_results = simulate_pulse(t_drag, amp_drag, phase_drag, "DRAG")
qpinn_results = simulate_pulse(t_qpinn, amp_qpinn, phase_qpinn, "QPINN")

# ============================================================================
# Generate comparison figure
# ============================================================================
print("\n📈 Generating figure...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Pulse waveforms
axes[0,0].plot(t_drag, amp_drag, 'b-', label='DRAG')
axes[0,0].plot(t_qpinn, amp_qpinn, 'r-', label='QPINN')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].set_title('Pulse Amplitude')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_drag, phase_drag, 'b--', label='DRAG')
axes[0,1].plot(t_qpinn, phase_qpinn, 'r--', label='QPINN')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].set_title('Pulse Phase')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Populations
axes[1,0].plot(drag_results['time'], drag_results['pop1'], 'b-', label='DRAG')
axes[1,0].plot(qpinn_results['time'], qpinn_results['pop1'], 'r-', label='QPINN')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('|1⟩ Population')
axes[1,0].set_title(f'X-gate Dynamics (ωq = 5 GHz)')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Leakage
axes[1,1].plot(drag_results['time'], np.array(drag_results['leakage'])*100, 'b-', 
               label=f'DRAG (max: {np.max(drag_results["leakage"])*100:.2f}%)')
axes[1,1].plot(qpinn_results['time'], np.array(qpinn_results['leakage'])*100, 'r-',
               label=f'QPINN (max: {np.max(qpinn_results["leakage"])*100:.2f}%)')
axes[1,1].axhline(y=1, color='k', linestyle='--', alpha=0.5, label='1% threshold')
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Leakage (%)')
axes[1,1].set_title('Leakage Comparison')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/fig3_final.png', dpi=300)
plt.savefig('results/figures/fig3_final.pdf')
print("✅ Figure saved")

# ============================================================================
# Update results table
# ============================================================================
print("\n📊 Compiling results with real parameters...")

results_table = pd.DataFrame({
    'Metric': ['Single-qubit fidelity (%)', 'Max leakage (%)', 'Device Run ID', 'ωq (GHz)'],
    'DRAG': [f"{drag_results['fidelity']*100:.2f}", 
             f"{np.max(drag_results['leakage'])*100:.2f}",
             f"{device_params['run_id']}",
             f"{device_params['omega_final_GHz']:.1f}"],
    'QPINN': [f"{qpinn_results['fidelity']*100:.2f}", 
              f"{np.max(qpinn_results['leakage'])*100:.2f}",
              f"{device_params['run_id']}",
              f"{device_params['omega_final_GHz']:.1f}"]
})

results_table.to_csv('results/tables/table_final.csv', index=False)
print("✅ Results saved")

print("\n" + "="*60)
print("✅ PHASE 3 COMPLETE - REAL PARAMETERS")
print("="*60)
print(f"\nDRAG fidelity: {drag_results['fidelity']*100:.2f}%")
print(f"QPINN fidelity: {qpinn_results['fidelity']*100:.2f}%")
print(f"Leakage reduction: {np.max(drag_results['leakage'])/np.max(qpinn_results['leakage']):.1f}x")

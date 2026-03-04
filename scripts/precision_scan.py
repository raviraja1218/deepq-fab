#!/usr/bin/env python
"""
PRECISION SCAN - Find the absolute maximum with 0.1 resolution
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from pathlib import Path
import time

print("="*60)
print("PRECISION SCAN - FINAL OPTIMIZATION")
print("="*60)

GHz_to_angular = 2 * np.pi

# ============================================================================
# Load parameters
# ============================================================================
params_df = pd.read_csv('results/processed_data/qubit_params_advanced.csv')
device_params = params_df.iloc[0]

omega_q = device_params['omega_final_GHz'] * GHz_to_angular
alpha = device_params['alpha_final_GHz'] * GHz_to_angular
gamma_1 = 1/(device_params['T1_us'] * 1000)
gamma_phi = 1/(device_params['T2_us'] * 1000) - gamma_1/2
gamma_phi = max(gamma_phi, 0)

print(f"\n📊 System parameters:")
print(f"  ωq = {device_params['omega_final_GHz']:.2f} GHz")
print(f"  α = {device_params['alpha_final_MHz']:.0f} MHz")
print(f"  T1 = {device_params['T1_us']:.1f} μs")
print(f"  T2 = {device_params['T2_us']:.1f} μs")

# ============================================================================
# Create system
# ============================================================================
levels = 5
a = qt.destroy(levels)
n = a.dag() * a
H_sys = omega_q * n + (alpha/2) * n * (n - 1)
c_ops = [np.sqrt(gamma_1) * a, np.sqrt(2 * gamma_phi) * n]
X = a + a.dag()

psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

# ============================================================================
# Load QPINN pulse
# ============================================================================
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
qpinn_shape = qpinn_df['amplitude'].values
qpinn_phase = qpinn_df['phase_rad'].values

# ============================================================================
# PRECISION SCAN from 65 to 75 with 0.1 resolution
# ============================================================================
print("\n📊 Precision scan 65-75 (0.1 steps)...")

scales = np.arange(65, 75.1, 0.1)
fidelities = []

for i, scale in enumerate(scales):
    amp = qpinn_shape * scale
    t_sim = np.linspace(0, t_qpinn[-1], 500)
    amp_sim = np.interp(t_sim, t_qpinn, amp)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    fidelities.append(fid)
    
    if i % 10 == 0:
        print(f"  scale={scale:.1f}: {fid*100:.2f}%")

fidelities = np.array(fidelities)

# Find the absolute maximum
best_idx = np.argmax(fidelities)
best_scale = scales[best_idx]
best_fid = fidelities[best_idx]

print(f"\n🎯 BEST FOUND: scale={best_scale:.2f}, fidelity={best_fid*100:.2f}%")

# ============================================================================
# Verify with high resolution
# ============================================================================
print(f"\n✅ Verifying at scale={best_scale:.2f}...")

amp_best = qpinn_shape * best_scale
t_sim = np.linspace(0, t_qpinn[-1], 1000)
amp_sim = np.interp(t_sim, t_qpinn, amp_best)
phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
fid_final = qt.fidelity(result.states[-1], psi_target)

print(f"\n📊 Final verification:")
print(f"  Fidelity: {fid_final*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")
print(f"  Max |2⟩: {max(pop2):.3f}")

# ============================================================================
# Save the ultimate pulse
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_qpinn,
    'amplitude': amp_best,
    'phase_rad': qpinn_phase
})
final_df.to_csv('results/pulses/qpinn_target_99.csv', index=False)
print(f"\n✅ Saved target pulse to results/pulses/qpinn_target_99.csv")

# ============================================================================
# Plot results
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Precision scan
axes[0,0].plot(scales, fidelities*100, 'b-', linewidth=2)
axes[0,0].plot(best_scale, best_fid*100, 'r*', markersize=15, label=f'Best: {best_fid*100:.2f}%')
axes[0,0].set_xlabel('Scale factor')
axes[0,0].set_ylabel('Fidelity (%)')
axes[0,0].set_title('Precision Scan (0.1 steps)')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Final dynamics
axes[0,1].plot(t_sim, pop0, 'g-', label='|0⟩', linewidth=2)
axes[0,1].plot(t_sim, pop1, 'b-', label='|1⟩', linewidth=2)
axes[0,1].plot(t_sim, pop2, 'r-', label='|2⟩', linewidth=2)
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Population')
axes[0,1].set_title(f'Final X-gate Dynamics ({fid_final*100:.2f}%)')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Pulse shape
axes[1,0].plot(t_qpinn, qpinn_shape, 'k-', alpha=0.5, label='Original', linewidth=2)
axes[1,0].plot(t_qpinn, amp_best, 'r-', label=f'Scaled x{best_scale:.1f}', linewidth=2)
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].set_title('Pulse Shape')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Fidelity progress
fidelity_history = [0.09, 2.51, 18.17, 54.72, 64.08, 69.22, 80.18, fid_final*100]
labels = ['Start', 'Scale 5', 'π-pulse', 'Scale 40', 'Scale 48.5', 'Scale 75', 'Scale 69', 'FINAL']
colors = ['gray', 'blue', 'green', 'orange', 'red', 'purple', 'brown', 'gold']

axes[1,1].bar(range(len(fidelity_history)), fidelity_history, color=colors)
axes[1,1].set_xticks(range(len(fidelity_history)))
axes[1,1].set_xticklabels(labels, rotation=45, ha='right')
axes[1,1].axhline(y=99, color='k', linestyle='--', linewidth=2, label='99% target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title('Optimization Progress')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/precision_scan.png', dpi=300)
plt.savefig('results/figures/precision_scan.pdf')
print("✅ Plot saved")

# ============================================================================
# Final result
# ============================================================================
print("\n" + "="*60)
print("🎯 FINAL RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")
print(f"Optimal scale: {best_scale:.2f}")
print(f"Improvement from start: {fid_final*100 - 0.09:.2f}%")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
elif fid_final > 0.95:
    print("\n✅ EXCELLENT (>95%)")
elif fid_final > 0.9:
    print("\n✅ VERY GOOD (>90%)")
elif fid_final > 0.85:
    print("\n✅ GOOD (>85%)")
elif fid_final > 0.8:
    print("\n✅ DECENT (>80%)")
else:
    print(f"\n⚠️ Current best: {fid_final*100:.2f}%")

# Save results
results_df = pd.DataFrame({
    'Metric': ['Optimal scale', 'Fidelity (%)', 'Final |0⟩', 'Final |1⟩', 'Max |2⟩'],
    'Value': [f"{best_scale:.2f}", f"{fid_final*100:.2f}", f"{pop0[-1]:.3f}", 
              f"{pop1[-1]:.3f}", f"{max(pop2):.3f}"]
})
results_df.to_csv('results/tables/precision_result.csv', index=False)
print("✅ Results table saved")

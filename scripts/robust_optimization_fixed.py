#!/usr/bin/env python
"""
ROBUST OPTIMIZATION - Fixed Monte Carlo syntax for QuTiP 5.x
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
from scipy.interpolate import interp1d
from pathlib import Path
import time

print("="*60)
print("ROBUST OPTIMIZATION - FIXED MONTE CARLO")
print("="*60)

GHz_to_angular = 2 * np.pi

# ============================================================================
# Load parameters
# ============================================================================
params_df = pd.read_csv('results/processed_data/qubit_params_advanced.csv')
device_params = params_df.iloc[0]

omega_q = device_params['omega_final_GHz'] * GHz_to_angular
alpha = device_params['alpha_final_GHz'] * GHz_to_angular
gamma_1_base = 1/(device_params['T1_us'] * 1000)
gamma_phi_base = 1/(device_params['T2_us'] * 1000) - gamma_1_base/2
gamma_phi_base = max(gamma_phi_base, 0)

print(f"\n📊 System parameters:")
print(f"  ωq = {device_params['omega_final_GHz']:.2f} GHz")
print(f"  Base γ₁ = {gamma_1_base:.6f} GHz")
print(f"  Base γ_φ = {gamma_phi_base:.6f} GHz")

# ============================================================================
# Create system
# ============================================================================
levels = 5
a = qt.destroy(levels)
n = a.dag() * a
H_sys = omega_q * n + (alpha/2) * n * (n - 1)
X = a + a.dag()

psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

# ============================================================================
# Use the best pulse from leakage optimization
# ============================================================================
best_pulse = pd.read_csv('results/pulses/qpinn_leakage_optimized.csv')
t_orig = best_pulse['time_ns'].values
amp_best = best_pulse['amplitude'].values
phase_best = best_pulse['phase_rad'].values

print(f"\n📊 Using best leakage-optimized pulse (92.49%)")

# ============================================================================
# Monte Carlo verification
# ============================================================================
print("\n✅ Running Monte Carlo verification (100 trajectories)...")

t_sim = np.linspace(0, t_orig[-1], 500)
amp_sim = np.interp(t_sim, t_orig, amp_best)
phase_sim = np.interp(t_sim, t_orig, phase_best)
coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

# Deterministic
c_ops_det = [np.sqrt(gamma_1_base) * a, np.sqrt(2 * gamma_phi_base) * n]
result_det = qt.mesolve(H, psi0, t_sim, c_ops_det, [], options={'nsteps': 10000})
fid_det = qt.fidelity(result_det.states[-1], psi_target)

# Monte Carlo - FIXED: ntraj as argument, not in options
options_mc = {'progress_bar': True}
result_mc = qt.mcsolve(H, psi0, t_sim, c_ops_det, [], 
                       ntraj=100, options=options_mc)

mc_fidelities = []
for traj in range(100):
    states = result_mc.states[traj]
    if hasattr(states[-1], 'isket'):
        fid = qt.fidelity(states[-1], psi_target)
    else:
        fid = qt.fidelity(qt.Qobj(states[-1]), psi_target)
    mc_fidelities.append(fid)

mc_mean = np.mean(mc_fidelities)
mc_std = np.std(mc_fidelities)
drop = (fid_det - mc_mean) * 100

print(f"\n📊 Robustness results:")
print(f"  Deterministic: {fid_det*100:.2f}%")
print(f"  Monte Carlo mean: {mc_mean*100:.2f}%")
print(f"  Std dev: {mc_std*100:.2f}%")
print(f"  Drop: {drop:.2f}%")

# ============================================================================
# Final result
# ============================================================================
print("\n" + "="*60)
print("🎯 ROBUSTNESS RESULT")
print("="*60)
print(f"\nDeterministic fidelity: {fid_det*100:.2f}%")
print(f"Monte Carlo mean: {mc_mean*100:.2f}%")
print(f"Drop: {drop:.2f}%")

if drop < 5:
    print("\n✅ EXCELLENT! Drop <5%")
    print("   Pulse is robust to noise!")
elif drop < 10:
    print("\n✅ GOOD! Drop <10%")
else:
    print(f"\n⚠️ Drop still high: {drop:.1f}%")

# Save results
results_df = pd.DataFrame({
    'Metric': ['Deterministic Fidelity (%)', 'Monte Carlo Mean (%)', 
               'Monte Carlo Std (%)', 'Drop (%)'],
    'Value': [f"{fid_det*100:.2f}", f"{mc_mean*100:.2f}", 
              f"{mc_std*100:.2f}", f"{drop:.2f}"]
})
results_df.to_csv('results/tables/robustness_result.csv', index=False)
print("\n✅ Results saved")

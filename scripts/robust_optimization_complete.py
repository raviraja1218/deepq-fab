#!/usr/bin/env python
"""
ROBUST OPTIMIZATION - Fix Monte Carlo drop
Aim: <5% drop between deterministic and Monte Carlo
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
print("ROBUST OPTIMIZATION - MONTE CARLO STABILITY")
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
# Pulse parameterization
# ============================================================================
n_time = 25
t_min, t_max = 0, 40
t_points = np.linspace(t_min, t_max, n_time)
t_sim = np.linspace(t_min, t_max, 300)  # Faster for optimization

def params_to_pulse(params):
    amp_points = params[:n_time]
    phase_points = params[n_time:]
    amp_points = np.abs(amp_points)
    
    amp_interp = interp1d(t_points, amp_points, kind='cubic', 
                          fill_value='extrapolate')
    phase_interp = interp1d(t_points, phase_points, kind='cubic',
                           fill_value='extrapolate')
    
    amp = amp_interp(t_sim)
    phase = phase_interp(t_sim)
    
    return amp, phase

def robust_fidelity(params):
    """Average fidelity over multiple noise realizations"""
    amp, phase = params_to_pulse(params)
    coeff_x = amp * np.cos(phase) / 2
    H = [H_sys, [X, coeff_x]]
    
    fidelities = []
    # Run 3 Monte Carlo trajectories during optimization
    for seed in range(3):
        np.random.seed(seed)
        # Vary noise by ±10%
        gamma_1 = gamma_1_base * (1 + 0.1 * np.random.randn())
        gamma_phi = gamma_phi_base * (1 + 0.1 * np.random.randn())
        gamma_1 = max(gamma_1, 0)
        gamma_phi = max(gamma_phi, 0)
        
        c_ops = [np.sqrt(gamma_1) * a, np.sqrt(2 * gamma_phi) * n]
        
        options = {'nsteps': 5000}
        result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        fidelities.append(fid)
    
    return -np.mean(fidelities)  # Maximize average

# Initial guess
t_center = (t_min + t_max) / 2
sigma = (t_max - t_min) / 6
amp_init = 30 * np.exp(-(t_points - t_center)**2 / (2 * sigma**2))
phase_init = np.zeros_like(t_points)
x0 = np.concatenate([amp_init, phase_init])

bounds_amp = [(0, 100)] * n_time
bounds_phase = [(-np.pi, np.pi)] * n_time
bounds = bounds_amp + bounds_phase

print(f"\n🚀 Running robust optimization...")
print(f"  Parameters: {len(x0)}")
print(f"  Objective: average over 3 noise realizations")

result = differential_evolution(
    robust_fidelity,
    bounds,
    maxiter=40,
    popsize=12,
    workers=1,
    disp=True,
    seed=42
)

# ============================================================================
# Extract and verify
# ============================================================================
best_amp, best_phase = params_to_pulse(result.x)
best_avg_fid = -result.fun

print(f"\n🎯 Best average fidelity: {best_avg_fid*100:.2f}%")

# Final verification with 100 Monte Carlo trajectories
print("\n✅ Final Monte Carlo verification (100 trajectories)...")

t_verify = np.linspace(t_min, t_max, 1000)
amp_verify = np.interp(t_verify, t_sim, best_amp)
phase_verify = np.interp(t_verify, t_sim, best_phase)
coeff_x = amp_verify * np.cos(phase_verify) / 2
H = [H_sys, [X, coeff_x]]

# Deterministic
result_det = qt.mesolve(H, psi0, t_verify, [np.sqrt(gamma_1_base)*a, 
                        np.sqrt(2*gamma_phi_base)*n], [], 
                        options={'nsteps': 10000})
fid_det = qt.fidelity(result_det.states[-1], psi_target)

# Monte Carlo
options_mc = {'ntraj': 100, 'progress_bar': True}
result_mc = qt.mcsolve(H, psi0, t_verify, 
                       [np.sqrt(gamma_1_base)*a, np.sqrt(2*gamma_phi_base)*n], 
                       [], ntraj=100, options=options_mc)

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
drop = fid_det - mc_mean

print(f"\n📊 Robustness results:")
print(f"  Deterministic: {fid_det*100:.2f}%")
print(f"  Monte Carlo mean: {mc_mean*100:.2f}%")
print(f"  Std dev: {mc_std*100:.2f}%")
print(f"  Drop: {drop*100:.2f}%")

# Save
final_df = pd.DataFrame({
    'time_ns': t_verify,
    'amplitude': amp_verify,
    'phase_rad': phase_verify
})
final_df.to_csv('results/pulses/qpinn_robust.csv', index=False)
print(f"\n✅ Saved robust pulse")

print("\n" + "="*60)
print("🎯 ROBUSTNESS RESULT")
print("="*60)
print(f"\nDeterministic fidelity: {fid_det*100:.2f}%")
print(f"Monte Carlo mean: {mc_mean*100:.2f}%")
print(f"Drop: {drop*100:.2f}%")

if drop*100 < 5:
    print("\n✅ EXCELLENT! Drop <5%")
elif drop*100 < 10:
    print("\n✅ Good! Drop <10%")
else:
    print(f"\n⚠️ Drop still high: {drop*100:.1f}%")

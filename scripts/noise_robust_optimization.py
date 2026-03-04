#!/usr/bin/env python
"""
NOISE-ROBUST OPTIMIZATION - Optimize for Monte Carlo performance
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
print("NOISE-ROBUST OPTIMIZATION")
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
t_sim = np.linspace(t_min, t_max, 300)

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

def monte_carlo_fidelity(params, n_traj=5):
    """Fast Monte Carlo estimation during optimization"""
    amp, phase = params_to_pulse(params)
    coeff_x = amp * np.cos(phase) / 2
    H = [H_sys, [X, coeff_x]]
    
    fidelities = []
    for seed in range(n_traj):
        np.random.seed(seed)
        # Add ±20% noise to rates
        gamma_1 = gamma_1_base * (1 + 0.2 * np.random.randn())
        gamma_phi = gamma_phi_base * (1 + 0.2 * np.random.randn())
        gamma_1 = max(gamma_1, 0)
        gamma_phi = max(gamma_phi, 0)
        
        c_ops = [np.sqrt(gamma_1) * a, np.sqrt(2 * gamma_phi) * n]
        
        options = {'nsteps': 5000}
        result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        fidelities.append(fid)
    
    return -np.mean(fidelities)

# Initial guess from leakage-optimized pulse
best_leakage = pd.read_csv('results/pulses/qpinn_leakage_optimized.csv')
t_orig = best_leakage['time_ns'].values
amp_orig = best_leakage['amplitude'].values
phase_orig = best_leakage['phase_rad'].values

amp_points_init = np.interp(t_points, t_orig, amp_orig)
phase_points_init = np.interp(t_points, t_orig, phase_orig)
x0 = np.concatenate([amp_points_init, phase_points_init])

bounds_amp = [(0, 100)] * n_time
bounds_phase = [(-np.pi, np.pi)] * n_time
bounds = bounds_amp + bounds_phase

print(f"\n🚀 Running noise-robust optimization...")
print(f"  Parameters: {len(x0)}")
print(f"  Evaluating with 5 Monte Carlo trajectories per step")

result = differential_evolution(
    monte_carlo_fidelity,
    bounds,
    maxiter=50,
    popsize=15,
    workers=1,
    disp=True,
    seed=42
)

# ============================================================================
# Final verification with 100 Monte Carlo trajectories
# ============================================================================
print("\n✅ Final Monte Carlo verification (100 trajectories)...")

best_amp, best_phase = params_to_pulse(result.x)
t_verify = np.linspace(t_min, t_max, 1000)
amp_verify = np.interp(t_verify, t_sim, best_amp)
phase_verify = np.interp(t_verify, t_sim, best_phase)
coeff_x = amp_verify * np.cos(phase_verify) / 2
H = [H_sys, [X, coeff_x]]

# Deterministic
c_ops_det = [np.sqrt(gamma_1_base) * a, np.sqrt(2 * gamma_phi_base) * n]
result_det = qt.mesolve(H, psi0, t_verify, c_ops_det, [], options={'nsteps': 10000})
fid_det = qt.fidelity(result_det.states[-1], psi_target)

# Monte Carlo
options_mc = {'progress_bar': True}
result_mc = qt.mcsolve(H, psi0, t_verify, c_ops_det, [], 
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
# Save
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_verify,
    'amplitude': amp_verify,
    'phase_rad': phase_verify
})
final_df.to_csv('results/pulses/qpinn_noise_robust.csv', index=False)
print(f"\n✅ Saved noise-robust pulse")

print("\n" + "="*60)
print("🎯 NOISE-ROBUST RESULT")
print("="*60)
print(f"\nDeterministic fidelity: {fid_det*100:.2f}%")
print(f"Monte Carlo mean: {mc_mean*100:.2f}%")
print(f"Drop: {drop:.2f}%")

if drop < 5:
    print("\n✅ EXCELLENT! Drop <5%")
    print("   Pulse is truly noise-robust!")
elif drop < 10:
    print("\n✅ GOOD! Drop <10%")
elif drop < 20:
    print("\n⚠️ Acceptable: Drop <20%")
else:
    print(f"\n❌ Still too sensitive: {drop:.1f}% drop")

# Plot
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(t_verify, amp_verify, 'b-')
plt.xlabel('Time (ns)')
plt.ylabel('Amplitude')
plt.title('Noise-Robust Pulse')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.hist(np.array(mc_fidelities)*100, bins=30, edgecolor='black')
plt.axvline(x=fid_det*100, color='r', linestyle='--', label=f'Deterministic: {fid_det*100:.1f}%')
plt.axvline(x=mc_mean*100, color='g', linestyle='--', label=f'MC mean: {mc_mean*100:.1f}%')
plt.xlabel('Fidelity (%)')
plt.ylabel('Count')
plt.title('Monte Carlo Distribution')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.bar(['Drop'], [drop], color='orange')
plt.axhline(y=5, color='g', linestyle='--', label='5% target')
plt.axhline(y=10, color='y', linestyle='--', label='10% limit')
plt.ylabel('Drop (%)')
plt.title(f'Drop: {drop:.1f}%')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/noise_robust_result.png', dpi=300)
print("\n✅ Plot saved")

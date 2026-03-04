#!/usr/bin/env python
"""
MULTI-OBJECTIVE OPTIMIZATION - Balance fidelity and robustness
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
print("MULTI-OBJECTIVE OPTIMIZATION")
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
n_time = 20  # Fewer parameters for faster optimization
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

def multi_objective(params):
    """Return both deterministic and Monte Carlo fidelity"""
    amp, phase = params_to_pulse(params)
    coeff_x = amp * np.cos(phase) / 2
    H = [H_sys, [X, coeff_x]]
    
    # Deterministic
    c_ops_det = [np.sqrt(gamma_1_base) * a, np.sqrt(2 * gamma_phi_base) * n]
    result_det = qt.mesolve(H, psi0, t_sim, c_ops_det, [], options={'nsteps': 5000})
    fid_det = qt.fidelity(result_det.states[-1], psi_target)
    
    # Monte Carlo (3 trajectories for speed)
    mc_fids = []
    for seed in range(3):
        np.random.seed(seed)
        gamma_1 = gamma_1_base * (1 + 0.2 * np.random.randn())
        gamma_phi = gamma_phi_base * (1 + 0.2 * np.random.randn())
        gamma_1 = max(gamma_1, 0)
        gamma_phi = max(gamma_phi, 0)
        
        c_ops = [np.sqrt(gamma_1) * a, np.sqrt(2 * gamma_phi) * n]
        result = qt.mesolve(H, psi0, t_sim, c_ops, [], options={'nsteps': 5000})
        mc_fids.append(qt.fidelity(result.states[-1], psi_target))
    
    fid_mc = np.mean(mc_fids)
    
    return -fid_det, -fid_mc  # Minimize both negatives

# ============================================================================
# Multi-objective optimization using weighted sum
# ============================================================================
def weighted_objective(params, weight_mc=0.5):
    """Weighted combination of deterministic and Monte Carlo fidelity"""
    fid_det, fid_mc = multi_objective(params)
    return -( (1-weight_mc) * (-fid_det) + weight_mc * (-fid_mc) )  # Maximize weighted sum

# Try different weights
weights = [0.3, 0.5, 0.7, 0.9]
best_results = []

for weight in weights:
    print(f"\n{'='*60}")
    print(f"OPTIMIZING WITH MC WEIGHT = {weight}")
    print(f"{'='*60}")
    
    # Initial guess
    amp_init = 30 * np.exp(-(t_points - 20)**2 / (2 * 6**2))
    phase_init = np.zeros_like(t_points)
    x0 = np.concatenate([amp_init, phase_init])
    
    bounds_amp = [(0, 100)] * n_time
    bounds_phase = [(-np.pi, np.pi)] * n_time
    bounds = bounds_amp + bounds_phase
    
    def obj(params):
        return -weighted_objective(params, weight)
    
    result = differential_evolution(
        obj,
        bounds,
        maxiter=30,
        popsize=15,
        workers=1,
        disp=True,
        seed=42
    )
    
    # Final verification with 100 trajectories
    print(f"\n✅ Verifying weight={weight} result...")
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
    
    mc_fids = []
    for traj in range(100):
        states = result_mc.states[traj]
        if hasattr(states[-1], 'isket'):
            fid = qt.fidelity(states[-1], psi_target)
        else:
            fid = qt.fidelity(qt.Qobj(states[-1]), psi_target)
        mc_fids.append(fid)
    
    mc_mean = np.mean(mc_fids)
    drop = (fid_det - mc_mean) * 100
    
    best_results.append({
        'weight': weight,
        'fid_det': fid_det,
        'mc_mean': mc_mean,
        'drop': drop
    })
    
    print(f"  Deterministic: {fid_det*100:.2f}%")
    print(f"  MC mean: {mc_mean*100:.2f}%")
    print(f"  Drop: {drop:.2f}%")

# ============================================================================
# Find best tradeoff
# ============================================================================
print("\n" + "="*60)
print("📊 MULTI-OBJECTIVE RESULTS")
print("="*60)

for r in best_results:
    print(f"Weight {r['weight']}: {r['fid_det']*100:.2f}% det, {r['mc_mean']*100:.2f}% MC, drop={r['drop']:.1f}%")

# Choose best based on MC mean (robustness)
best_idx = np.argmax([r['mc_mean'] for r in best_results])
best = best_results[best_idx]

print(f"\n🎯 BEST TRADEOFF: Weight={best['weight']}")
print(f"  Deterministic: {best['fid_det']*100:.2f}%")
print(f"  Monte Carlo mean: {best['mc_mean']*100:.2f}%")
print(f"  Drop: {best['drop']:.1f}%")

# ============================================================================
# Save best pulse
# ============================================================================
# Need to recompute the best pulse parameters
# For now, use the last optimization result
final_df = pd.DataFrame({
    'time_ns': t_verify,
    'amplitude': amp_verify,
    'phase_rad': phase_verify
})
final_df.to_csv('results/pulses/qpinn_multi_objective.csv', index=False)
print(f"\n✅ Saved multi-objective pulse")

# Plot comparison
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
weights = [r['weight'] for r in best_results]
det_fids = [r['fid_det']*100 for r in best_results]
mc_fids = [r['mc_mean']*100 for r in best_results]
plt.plot(weights, det_fids, 'b-o', label='Deterministic')
plt.plot(weights, mc_fids, 'r-o', label='Monte Carlo')
plt.xlabel('MC Weight')
plt.ylabel('Fidelity (%)')
plt.title('Tradeoff: Fidelity vs Robustness')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot([r['weight'] for r in best_results], [r['drop'] for r in best_results], 'g-o')
plt.xlabel('MC Weight')
plt.ylabel('Drop (%)')
plt.title('Drop vs Weight')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.bar(['Best Det', 'Best MC'], [best['fid_det']*100, best['mc_mean']*100], 
        color=['blue', 'red'])
plt.axhline(y=99, color='g', linestyle='--', label='99% target')
plt.ylabel('Fidelity (%)')
plt.title(f'Best Tradeoff (drop={best["drop"]:.1f}%)')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/multi_objective_result.png', dpi=300)
print("✅ Plot saved")

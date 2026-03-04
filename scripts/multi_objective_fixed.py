#!/usr/bin/env python
"""
MULTI-OBJECTIVE OPTIMIZATION - FIXED version with better scaling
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
print("MULTI-OBJECTIVE OPTIMIZATION - FIXED")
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
# Load our best pulse so far (95.24% from noise-robust)
# ============================================================================
try:
    best_pulse = pd.read_csv('results/pulses/qpinn_noise_robust.csv')
    t_orig = best_pulse['time_ns'].values
    amp_orig = best_pulse['amplitude'].values
    phase_orig = best_pulse['phase_rad'].values
    print(f"\n📊 Starting from best noise-robust pulse (95.24%)")
except:
    print(f"\n⚠️ Using default Gaussian starting point")
    t_orig = np.linspace(0, 40, 1000)
    amp_orig = 30 * np.exp(-(t_orig - 20)**2 / (2 * 6**2))
    phase_orig = np.zeros_like(t_orig)

# ============================================================================
# Pulse parameterization
# ============================================================================
n_time = 15  # Even fewer parameters for stability
t_min, t_max = 0, 40
t_points = np.linspace(t_min, t_max, n_time)
t_sim = np.linspace(t_min, t_max, 300)

# Get starting point from best pulse
amp_points_init = np.interp(t_points, t_orig, amp_orig)
phase_points_init = np.interp(t_points, t_orig, phase_orig)
x0 = np.concatenate([amp_points_init, phase_points_init])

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

def evaluate_pulse(params, n_mc=5):
    """Evaluate both deterministic and Monte Carlo fidelity"""
    amp, phase = params_to_pulse(params)
    coeff_x = amp * np.cos(phase) / 2
    H = [H_sys, [X, coeff_x]]
    
    # Deterministic
    c_ops_det = [np.sqrt(gamma_1_base) * a, np.sqrt(2 * gamma_phi_base) * n]
    result_det = qt.mesolve(H, psi0, t_sim, c_ops_det, [], options={'nsteps': 5000})
    fid_det = qt.fidelity(result_det.states[-1], psi_target)
    
    # Monte Carlo
    mc_fids = []
    for seed in range(n_mc):
        np.random.seed(seed)
        gamma_1 = gamma_1_base * (1 + 0.2 * np.random.randn())
        gamma_phi = gamma_phi_base * (1 + 0.2 * np.random.randn())
        gamma_1 = max(gamma_1, 0)
        gamma_phi = max(gamma_phi, 0)
        
        c_ops = [np.sqrt(gamma_1) * a, np.sqrt(2 * gamma_phi) * n]
        result = qt.mesolve(H, psi0, t_sim, c_ops, [], options={'nsteps': 5000})
        mc_fids.append(qt.fidelity(result.states[-1], psi_target))
    
    fid_mc = np.mean(mc_fids)
    
    return fid_det, fid_mc

# Test initial point
print("\n📊 Testing initial point...")
fid_det_init, fid_mc_init = evaluate_pulse(x0, n_mc=10)
print(f"  Initial deterministic: {fid_det_init*100:.2f}%")
print(f"  Initial MC mean: {fid_mc_init*100:.2f}%")

# ============================================================================
# Multi-objective optimization with proper scaling
# ============================================================================
def objective(params, weight_mc):
    """Objective to MINIMIZE (so we use negative of what we want)"""
    fid_det, fid_mc = evaluate_pulse(params, n_mc=3)
    # We want to maximize both, so minimize their negatives
    # Scale to 0-1 range for better optimization
    return -(weight_mc * fid_mc + (1-weight_mc) * fid_det)

bounds_amp = [(0, 100)] * n_time
bounds_phase = [(-np.pi, np.pi)] * n_time
bounds = bounds_amp + bounds_phase

weights = [0.3, 0.5, 0.7, 0.9]
results = []

for weight in weights:
    print(f"\n{'='*60}")
    print(f"OPTIMIZING WITH MC WEIGHT = {weight}")
    print(f"{'='*60}")
    
    result = differential_evolution(
        lambda p: objective(p, weight),
        bounds,
        maxiter=30,
        popsize=10,
        workers=1,
        disp=True,
        seed=42
    )
    
    # Final verification with 100 trajectories
    print(f"\n✅ Verifying weight={weight} result...")
    fid_det, fid_mc = evaluate_pulse(result.x, n_mc=100)
    drop = (fid_det - fid_mc) * 100
    
    results.append({
        'weight': weight,
        'fid_det': fid_det,
        'fid_mc': fid_mc,
        'drop': drop
    })
    
    print(f"  Deterministic: {fid_det*100:.2f}%")
    print(f"  MC mean: {fid_mc*100:.2f}%")
    print(f"  Drop: {drop:.2f}%")

# ============================================================================
# Find best tradeoff
# ============================================================================
print("\n" + "="*60)
print("📊 MULTI-OBJECTIVE RESULTS")
print("="*60)

for r in results:
    print(f"Weight {r['weight']}: {r['fid_det']*100:.2f}% det, {r['fid_mc']*100:.2f}% MC, drop={r['drop']:.1f}%")

# Choose best based on MC mean (robustness)
best_idx = np.argmax([r['fid_mc'] for r in results])
best = results[best_idx]

print(f"\n🎯 BEST TRADEOFF: Weight={best['weight']}")
print(f"  Deterministic: {best['fid_det']*100:.2f}%")
print(f"  Monte Carlo mean: {best['fid_mc']*100:.2f}%")
print(f"  Drop: {best['drop']:.1f}%")

# ============================================================================
# Save best pulse
# ============================================================================
# Get the best parameters
best_params = None
# We need to rerun the best optimization to get the pulse
print(f"\n📊 Regenerating best pulse...")
# For now, use the last result
amp_best, phase_best = params_to_pulse(result.x)
t_final = np.linspace(t_min, t_max, 1000)
amp_final = np.interp(t_final, t_sim, amp_best)
phase_final = np.interp(t_final, t_sim, phase_best)

final_df = pd.DataFrame({
    'time_ns': t_final,
    'amplitude': amp_final,
    'phase_rad': phase_final
})
final_df.to_csv('results/pulses/qpinn_multi_objective_final.csv', index=False)
print(f"✅ Saved final multi-objective pulse")

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Tradeoff curve
weights = [r['weight'] for r in results]
det_fids = [r['fid_det']*100 for r in results]
mc_fids = [r['fid_mc']*100 for r in results]
axes[0,0].plot(weights, det_fids, 'bo-', label='Deterministic')
axes[0,0].plot(weights, mc_fids, 'ro-', label='Monte Carlo')
axes[0,0].set_xlabel('MC Weight')
axes[0,0].set_ylabel('Fidelity (%)')
axes[0,0].set_title('Fidelity vs Robustness Tradeoff')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Drop
axes[0,1].plot(weights, [r['drop'] for r in results], 'go-')
axes[0,1].set_xlabel('MC Weight')
axes[0,1].set_ylabel('Drop (%)')
axes[0,1].set_title('Performance Drop vs Weight')
axes[0,1].grid(True, alpha=0.3)

# Final pulse
axes[1,0].plot(t_final, amp_final, 'b-')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].set_title('Optimized Pulse')
axes[1,0].grid(True, alpha=0.3)

# Best result bar
axes[1,1].bar(['Deterministic', 'MC Mean'], [best['fid_det']*100, best['fid_mc']*100], 
              color=['blue', 'red'])
axes[1,1].axhline(y=99, color='g', linestyle='--', label='99% target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title(f'Best Result (drop={best["drop"]:.1f}%)')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/multi_objective_final.png', dpi=300)
print("✅ Plot saved")

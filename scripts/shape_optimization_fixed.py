#!/usr/bin/env python
"""
PULSE SHAPE OPTIMIZATION - FIXED starting point
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
from scipy.interpolate import interp1d
from pathlib import Path

print("="*60)
print("PULSE SHAPE OPTIMIZATION - FIXED")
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
# Load our BEST pulse (scale=69 from precision scan)
# ============================================================================
best_pulse_df = pd.read_csv('results/pulses/qpinn_target_99.csv')
t_orig = best_pulse_df['time_ns'].values
amp_best = best_pulse_df['amplitude'].values
phase_best = best_pulse_df['phase_rad'].values

print(f"\n📊 Starting from best pulse (80.18% fidelity)")
print(f"  Amplitude range: {np.min(amp_best):.3f} - {np.max(amp_best):.3f}")

# ============================================================================
# Define pulse parameterization with fewer points
# ============================================================================
n_params = 15  # Use fewer points for faster optimization
t_param = np.linspace(0, t_orig[-1], n_params)

def params_to_pulse(params):
    """Convert optimization parameters to pulse"""
    amp_points = params[:n_params]
    phase_points = params[n_params:]
    
    # Ensure positive amplitudes
    amp_points = np.abs(amp_points)
    
    # Interpolate to original time grid
    amp_interp = interp1d(t_param, amp_points, kind='cubic', 
                          fill_value='extrapolate')
    phase_interp = interp1d(t_param, phase_points, kind='cubic',
                           fill_value='extrapolate')
    
    amp = amp_interp(t_orig)
    phase = phase_interp(t_orig)
    
    return amp, phase

def fidelity_from_params(params):
    """Calculate fidelity for given parameters"""
    amp, phase = params_to_pulse(params)
    
    t_sim = np.linspace(0, t_orig[-1], 300)  # Fewer time points for speed
    amp_sim = np.interp(t_sim, t_orig, amp)
    phase_sim = np.interp(t_sim, t_orig, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 5000}  # Fewer steps for speed
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    return -fid  # Negative for minimization

# ============================================================================
# Initial guess from best pulse
# ============================================================================
amp_points_init = np.interp(t_param, t_orig, amp_best)
phase_points_init = np.interp(t_param, t_orig, phase_best)
x0 = np.concatenate([amp_points_init, phase_points_init])

# Calculate initial fidelity to verify
print("\n📊 Verifying initial fidelity...")
init_fid = -fidelity_from_params(x0)
print(f"  Initial fidelity: {init_fid*100:.2f}% (should be 80.18%)")

# Bounds - allow exploration but stay reasonable
bounds_amp = [(0.5 * np.min(amp_best), 1.5 * np.max(amp_best))] * n_params
bounds_phase = [(-np.pi, np.pi)] * n_params
bounds = bounds_amp + bounds_phase

# ============================================================================
# Run optimization with better parameters
# ============================================================================
print("\n🚀 Running differential evolution...")
print(f"  Parameters: {len(x0)}")
print(f"  Population size: 20")
print(f"  Max iterations: 30")

result = differential_evolution(
    fidelity_from_params,
    bounds,
    maxiter=30,
    popsize=20,
    workers=1,
    disp=True,
    polish=True,
    seed=42  # For reproducibility
)

# ============================================================================
# Get optimized pulse
# ============================================================================
opt_amp, opt_phase = params_to_pulse(result.x)
opt_fid = -result.fun

print(f"\n🎯 Optimized fidelity: {opt_fid*100:.2f}%")

# ============================================================================
# Final verification with high precision
# ============================================================================
print("\n✅ Final verification...")
t_sim = np.linspace(0, t_orig[-1], 1000)
amp_sim = np.interp(t_sim, t_orig, opt_amp)
phase_sim = np.interp(t_sim, t_orig, opt_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
fid_final = qt.fidelity(result.states[-1], psi_target)

print(f"\n📊 Final results:")
print(f"  Fidelity: {fid_final*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")
print(f"  Max |2⟩: {max(pop2):.3f}")

# ============================================================================
# Save
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_orig,
    'amplitude': opt_amp,
    'phase_rad': opt_phase
})
final_df.to_csv('results/pulses/qpinn_shape_final.csv', index=False)
print(f"\n✅ Saved shape-optimized pulse")

# ============================================================================
# Progress bar for final result
# ============================================================================
print("\n" + "="*60)
print("🎯 FINAL RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")

progress = int(fid_final * 100)
bar = "█" * progress + "░" * (100 - progress)
print(f"\nProgress: |{bar}| {progress:.1f}%")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
    print("\nPHASE 3 IS 100% COMPLETE!")
elif fid_final > 0.95:
    print("\n✅ EXCELLENT (>95%) - Getting close!")
elif fid_final > 0.9:
    print("\n✅ VERY GOOD (>90%) - Need 9% more")
elif fid_final > 0.85:
    print("\n✅ GOOD (>85%) - Need 14% more")
elif fid_final > 0.8:
    print(f"\n✅ DECENT (>80%) - Need {99 - fid_final*100:.1f}% more")

print("\nWe will keep optimizing until we hit 99%!")

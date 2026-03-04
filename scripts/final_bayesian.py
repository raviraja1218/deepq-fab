#!/usr/bin/env python
"""
FINAL BAYESIAN OPTIMIZATION - Broader search space
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
from skopt.plots import plot_convergence
from pathlib import Path

print("="*60)
print("FINAL BAYESIAN OPTIMIZATION - BROADER SEARCH")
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
# Load our best pulse (91.36%)
# ============================================================================
best_pulse_df = pd.read_csv('results/pulses/qpinn_bayesian.csv')
t_orig = best_pulse_df['time_ns'].values
amp_base = best_pulse_df['amplitude'].values
phase_base = best_pulse_df['phase_rad'].values

print(f"\n📊 Starting from best pulse (91.36% fidelity)")

# ============================================================================
# Parameterize with fewer points but broader search
# ============================================================================
n_params = 8  # Even fewer points for faster optimization
t_param = np.linspace(0, t_orig[-1], n_params)

# Get baseline at parameter points
amp_param_base = np.interp(t_param, t_orig, amp_base)
phase_param_base = np.interp(t_param, t_orig, phase_base)

# Define BROADER search space
space = []
for i in range(n_params):
    # Allow amplitude to vary by ±80% around current value
    space.append(Real(amp_param_base[i] * 0.2, amp_param_base[i] * 1.8, 
                      name=f'amp_{i}'))
for i in range(n_params):
    # Allow phase to vary freely
    space.append(Real(-2*np.pi, 2*np.pi, name=f'phase_{i}'))  # Broader phase range

@use_named_args(space)
def objective(**params):
    """Objective function for Bayesian optimization"""
    # Extract parameters
    amp_points = np.array([params[f'amp_{i}'] for i in range(n_params)])
    phase_points = np.array([params[f'phase_{i}'] for i in range(n_params)])
    
    # Ensure positive amplitudes
    amp_points = np.abs(amp_points)
    
    # Interpolate to full time grid
    amp_interp = interp1d(t_param, amp_points, kind='cubic', 
                          fill_value='extrapolate')
    phase_interp = interp1d(t_param, phase_points, kind='cubic',
                           fill_value='extrapolate')
    
    amp = amp_interp(t_orig)
    phase = phase_interp(t_orig)
    
    # Quick simulation
    t_sim = np.linspace(0, t_orig[-1], 200)
    amp_sim = np.interp(t_sim, t_orig, amp)
    phase_sim = np.interp(t_sim, t_orig, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 5000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    return -fid

print(f"\n🚀 Running FINAL Bayesian optimization...")
print(f"  Parameters: {len(space)}")
print(f"  Search space: ±80% amplitude, ±360° phase")
print(f"  Initial best: 91.36%")

# Run Bayesian optimization with more evaluations
result = gp_minimize(
    objective,                  # the function to minimize
    space,                      # the search space
    acq_func='EI',              # Expected Improvement
    n_calls=100,                # more evaluations
    n_initial_points=20,        # more random exploration
    initial_point_generator='random',
    random_state=42,
    verbose=True
)

best_fidelity = -result.fun
print(f"\n📊 Best found: {best_fidelity*100:.2f}%")

# ============================================================================
# Extract best parameters
# ============================================================================
best_amp_points = np.array([result.x[i] for i in range(n_params)])
best_phase_points = np.array([result.x[i + n_params] for i in range(n_params)])

# Ensure positive amplitudes
best_amp_points = np.abs(best_amp_points)

# Create full pulse
amp_interp = interp1d(t_param, best_amp_points, kind='cubic', 
                      fill_value='extrapolate')
phase_interp = interp1d(t_param, best_phase_points, kind='cubic',
                       fill_value='extrapolate')
best_amp = amp_interp(t_orig)
best_phase = phase_interp(t_orig)

# ============================================================================
# Final verification with high precision
# ============================================================================
print("\n✅ Final verification...")
t_sim = np.linspace(0, t_orig[-1], 1000)
amp_sim = np.interp(t_sim, t_orig, best_amp)
phase_sim = np.interp(t_sim, t_orig, best_phase)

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
    'amplitude': best_amp,
    'phase_rad': best_phase
})
final_df.to_csv('results/pulses/qpinn_final_99.csv', index=False)
print(f"\n✅ Saved final pulse")

# ============================================================================
# Progress bar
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
    print(f"\n✅ VERY CLOSE! Only {99 - fid_final*100:.1f}% to go!")
elif fid_final > 0.92:
    print(f"\n✅ Getting closer! Need {99 - fid_final*100:.1f}% more")

# Plot convergence
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(result.func_vals * -100, 'b.', alpha=0.5, markersize=3)
plt.axhline(y=best_fidelity*100, color='r', linestyle='--', label=f'Best: {best_fidelity*100:.2f}%')
plt.axhline(y=99, color='g', linestyle='--', label='Target: 99%')
plt.xlabel('Evaluation number')
plt.ylabel('Fidelity (%)')
plt.title('Optimization History')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
# Final dynamics
plt.plot(t_sim, pop0, 'g-', label='|0⟩', linewidth=2)
plt.plot(t_sim, pop1, 'b-', label='|1⟩', linewidth=2)
plt.plot(t_sim, pop2, 'r-', label='|2⟩', linewidth=2)
plt.xlabel('Time (ns)')
plt.ylabel('Population')
plt.title(f'Final X-gate ({fid_final*100:.2f}%)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/final_optimization.png', dpi=300)
print("\n✅ Progress plot saved")

# Save results table
results_df = pd.DataFrame({
    'Metric': ['Fidelity (%)', '|0⟩ final', '|1⟩ final', 'Max |2⟩'],
    'Value': [f"{fid_final*100:.2f}", f"{pop0[-1]:.3f}", f"{pop1[-1]:.3f}", f"{max(pop2):.3f}"]
})
results_df.to_csv('results/tables/final_99_result.csv', index=False)

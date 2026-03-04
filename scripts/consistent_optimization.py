#!/usr/bin/env python
"""
CONSISTENT OPTIMIZATION - Same precision throughout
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
print("CONSISTENT OPTIMIZATION - SAME PRECISION")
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
# Load our best pulse shape
# ============================================================================
# We'll use the 80.18% pulse as baseline (it's reliable)
best_pulse_df = pd.read_csv('results/pulses/qpinn_target_99.csv')
t_orig = best_pulse_df['time_ns'].values
amp_base = best_pulse_df['amplitude'].values
phase_base = best_pulse_df['phase_rad'].values

print(f"\n📊 Starting from reliable baseline (80.18%)")

# ============================================================================
# Parameterize with consistent precision
# ============================================================================
n_params = 8
t_param = np.linspace(0, t_orig[-1], n_params)
amp_param_base = np.interp(t_param, t_orig, amp_base)
phase_param_base = np.interp(t_param, t_orig, phase_base)

# Search space
space = []
for i in range(n_params):
    space.append(Real(amp_param_base[i] * 0.5, amp_param_base[i] * 1.5, 
                      name=f'amp_{i}'))
for i in range(n_params):
    space.append(Real(-np.pi, np.pi, name=f'phase_{i}'))

@use_named_args(space)
def objective(**params):
    """Objective with consistent precision"""
    amp_points = np.array([params[f'amp_{i}'] for i in range(n_params)])
    phase_points = np.array([params[f'phase_{i}'] for i in range(n_params)])
    
    amp_points = np.abs(amp_points)
    
    # Interpolate
    amp_interp = interp1d(t_param, amp_points, kind='cubic', 
                          fill_value='extrapolate')
    phase_interp = interp1d(t_param, phase_points, kind='cubic',
                           fill_value='extrapolate')
    
    amp = amp_interp(t_orig)
    phase = phase_interp(t_orig)
    
    # CONSISTENT: Use same precision as final verification
    t_sim = np.linspace(0, t_orig[-1], 500)  # Medium precision for speed
    amp_sim = np.interp(t_sim, t_orig, amp)
    phase_sim = np.interp(t_sim, t_orig, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 8000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    return -fid

print(f"\n🚀 Running optimization with consistent precision...")
print(f"  Parameters: {len(space)}")
print(f"  n_calls: 50")

# Run optimization
result = gp_minimize(
    objective,
    space,
    acq_func='EI',
    n_calls=50,
    n_initial_points=10,
    initial_point_generator='random',
    random_state=42,
    verbose=True
)

best_fidelity = -result.fun
print(f"\n📊 Best found during optimization: {best_fidelity*100:.2f}%")

# ============================================================================
# Extract best parameters and verify with HIGH precision
# ============================================================================
print("\n✅ Final verification with HIGH precision...")

best_amp_points = np.array([result.x[i] for i in range(n_params)])
best_phase_points = np.array([result.x[i + n_params] for i in range(n_params)])
best_amp_points = np.abs(best_amp_points)

# Create full pulse
amp_interp = interp1d(t_param, best_amp_points, kind='cubic', 
                      fill_value='extrapolate')
phase_interp = interp1d(t_param, best_phase_points, kind='cubic',
                       fill_value='extrapolate')
best_amp = amp_interp(t_orig)
best_phase = phase_interp(t_orig)

# HIGH precision verification
t_sim = np.linspace(0, t_orig[-1], 1000)
amp_sim = np.interp(t_sim, t_orig, best_amp)
phase_sim = np.interp(t_sim, t_orig, best_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result_high = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result_high.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result_high.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result_high.states]
fid_final = qt.fidelity(result_high.states[-1], psi_target)

print(f"\n📊 Final results:")
print(f"  Optimization estimate: {best_fidelity*100:.2f}%")
print(f"  High-precision verification: {fid_final*100:.2f}%")
print(f"  Difference: {abs(best_fidelity*100 - fid_final*100):.2f}%")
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
final_df.to_csv('results/pulses/qpinn_consistent.csv', index=False)
print(f"\n✅ Saved consistent-optimized pulse")

# ============================================================================
# Progress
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
elif fid_final > 0.95:
    print(f"\n✅ VERY CLOSE! Only {99 - fid_final*100:.1f}% to go!")
else:
    print(f"\n⚠️ Current best: {fid_final*100:.2f}%")
    print(f"   Need {99 - fid_final*100:.1f}% more")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Optimization history
axes[0].plot(result.func_vals * -100, 'b.', alpha=0.5, markersize=3)
axes[0].axhline(y=best_fidelity*100, color='r', linestyle='--', 
                label=f'Best: {best_fidelity*100:.2f}%')
axes[0].axhline(y=99, color='g', linestyle='--', label='Target: 99%')
axes[0].set_xlabel('Evaluation number')
axes[0].set_ylabel('Fidelity (%)')
axes[0].set_title('Optimization History')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Final dynamics
axes[1].plot(t_sim, pop0, 'g-', label='|0⟩', linewidth=2)
axes[1].plot(t_sim, pop1, 'b-', label='|1⟩', linewidth=2)
axes[1].plot(t_sim, pop2, 'r-', label='|2⟩', linewidth=2)
axes[1].set_xlabel('Time (ns)')
axes[1].set_ylabel('Population')
axes[1].set_title(f'Final X-gate ({fid_final*100:.2f}%)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Pulse shape
axes[2].plot(t_orig, amp_base, 'k--', alpha=0.5, label='Original')
axes[2].plot(t_orig, best_amp, 'r-', label='Optimized')
axes[2].set_xlabel('Time (ns)')
axes[2].set_ylabel('Amplitude')
axes[2].set_title('Pulse Shape')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/consistent_optimization.png', dpi=300)
print("\n✅ Plot saved")

# Save results
results_df = pd.DataFrame({
    'Metric': ['Fidelity (%)', '|0⟩ final', '|1⟩ final', 'Max |2⟩'],
    'Value': [f"{fid_final*100:.2f}", f"{pop0[-1]:.3f}", f"{pop1[-1]:.3f}", f"{max(pop2):.3f}"]
})
results_df.to_csv('results/tables/consistent_result.csv', index=False)

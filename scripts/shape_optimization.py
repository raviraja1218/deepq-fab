#!/usr/bin/env python
"""
OPTIMIZE PULSE SHAPE - Not just scaling, but modifying the shape
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
from scipy.interpolate import interp1d
from pathlib import Path

print("="*60)
print("PULSE SHAPE OPTIMIZATION")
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
# Load original pulse as starting point
# ============================================================================
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_orig = qpinn_df['time_ns'].values
amp_orig = qpinn_df['amplitude'].values
phase_orig = qpinn_df['phase_rad'].values

# Our best scaling so far
best_scale = 69.0
amp_best = amp_orig * best_scale

print(f"\n📊 Starting from best scaled pulse (scale={best_scale})")

# ============================================================================
# Define pulse parameterization with fewer points for optimization
# ============================================================================
n_params = 20  # Number of control points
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
    
    t_sim = np.linspace(0, t_orig[-1], 500)
    amp_sim = np.interp(t_sim, t_orig, amp)
    phase_sim = np.interp(t_sim, t_orig, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    return -fid  # Negative for minimization

# ============================================================================
# Initial guess from best scaled pulse
# ============================================================================
amp_points_init = np.interp(t_param, t_orig, amp_best)
phase_points_init = np.interp(t_param, t_orig, phase_orig)
x0 = np.concatenate([amp_points_init, phase_points_init])

# Bounds
bounds_amp = [(0, 5)] * n_params  # Allow amplitude up to 5
bounds_phase = [(-np.pi, np.pi)] * n_params
bounds = bounds_amp + bounds_phase

# ============================================================================
# Run optimization
# ============================================================================
print("\n🚀 Running differential evolution (this will take time)...")
print(f"  Parameters: {len(x0)}")
print(f"  Max iterations: 50")

result = differential_evolution(
    fidelity_from_params,
    bounds,
    maxiter=50,
    workers=1,
    disp=True,
    polish=True
)

# ============================================================================
# Get optimized pulse
# ============================================================================
opt_amp, opt_phase = params_to_pulse(result.x)
opt_fid = -result.fun

print(f"\n🎯 Optimized fidelity: {opt_fid*100:.2f}%")

# ============================================================================
# Verify
# ============================================================================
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

print(f"\n✅ Verified: {fid_final*100:.2f}%")

# ============================================================================
# Save
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_orig,
    'amplitude': opt_amp,
    'phase_rad': opt_phase
})
final_df.to_csv('results/pulses/qpinn_shape_optimized.csv', index=False)
print(f"\n✅ Saved shape-optimized pulse")

# ============================================================================
# Plot
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Pulse comparison
axes[0,0].plot(t_orig, amp_best, 'b-', alpha=0.5, label=f'Scaled (80.18%)')
axes[0,0].plot(t_orig, opt_amp, 'r-', label=f'Shape opt ({fid_final*100:.2f}%)')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].set_title('Pulse Shape Comparison')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_orig, phase_orig, 'k-', alpha=0.5, label='Original phase')
axes[0,1].plot(t_orig, opt_phase, 'r-', label='Optimized phase')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].set_title('Phase Comparison')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Dynamics
axes[1,0].plot(t_sim, pop0, 'g-', label='|0⟩')
axes[1,0].plot(t_sim, pop1, 'b-', label='|1⟩')
axes[1,0].plot(t_sim, pop2, 'r-', label='|2⟩')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Population')
axes[1,0].set_title(f'Optimized Dynamics ({fid_final*100:.2f}%)')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Fidelity bar
axes[1,1].bar(['Scaled', 'Shape Opt'], [80.18, fid_final*100], 
              color=['blue', 'red'])
axes[1,1].axhline(y=99, color='k', linestyle='--', label='99% target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title('Improvement')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/shape_optimization.png', dpi=300)
print("✅ Plot saved")

print("\n" + "="*60)
print("🎯 RESULT")
print("="*60)
print(f"\nScaled pulse: 80.18%")
print(f"Shape optimized: {fid_final*100:.2f}%")
print(f"Improvement: {fid_final*100 - 80.18:.2f}%")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
else:
    print(f"\n⚠️ Need {99 - fid_final*100:.2f}% more")

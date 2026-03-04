#!/usr/bin/env python
"""
GENETIC ALGORITHM - Full pulse optimization
Completely free pulse shape, not just scaling
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
from scipy.optimize import differential_evolution
from pathlib import Path
import time

print("="*60)
print("GENETIC ALGORITHM - FULL PULSE OPTIMIZATION")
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
# Define pulse with many free parameters
# ============================================================================
n_time = 40  # 40 time points (more freedom)
t_min, t_max = 0, 40
t_points = np.linspace(t_min, t_max, n_time)
t_sim = np.linspace(t_min, t_max, 500)

def params_to_pulse(params):
    """Convert 2*n_time parameters to amplitude and phase"""
    amp_points = params[:n_time]
    phase_points = params[n_time:]
    
    # Ensure positive amplitudes
    amp_points = np.abs(amp_points)
    
    # Smooth interpolation
    amp_interp = interp1d(t_points, amp_points, kind='cubic', 
                          fill_value='extrapolate')
    phase_interp = interp1d(t_points, phase_points, kind='cubic',
                           fill_value='extrapolate')
    
    amp = amp_interp(t_sim)
    phase = phase_interp(t_sim)
    
    return amp, phase

def fidelity_from_params(params):
    """Calculate fidelity for given pulse parameters"""
    amp, phase = params_to_pulse(params)
    
    coeff_x = amp * np.cos(phase) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 8000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    return -fid

# ============================================================================
# Initial guess - Gaussian pulse
# ============================================================================
t_center = (t_min + t_max) / 2
sigma = (t_max - t_min) / 6
amp_init = np.exp(-(t_points - t_center)**2 / (2 * sigma**2))
amp_init = amp_init * 30  # Scale to reasonable amplitude
phase_init = np.zeros_like(t_points)

x0 = np.concatenate([amp_init, phase_init])

print(f"\n🚀 Starting genetic optimization...")
print(f"  Parameters: {len(x0)}")
print(f"  Time points: {n_time}")
print(f"  Search space: amplitude 0-100, phase -π to π")

# Bounds
bounds_amp = [(0, 100)] * n_time
bounds_phase = [(-np.pi, np.pi)] * n_time
bounds = bounds_amp + bounds_phase

# Run differential evolution
result = differential_evolution(
    fidelity_from_params,
    bounds,
    maxiter=100,
    popsize=20,
    workers=1,
    disp=True,
    polish=True,
    seed=42
)

# ============================================================================
# Extract best pulse
# ============================================================================
best_amp, best_phase = params_to_pulse(result.x)
best_fid = -result.fun

print(f"\n🎯 Best fidelity: {best_fid*100:.2f}%")

# ============================================================================
# Final high-precision verification
# ============================================================================
print("\n✅ Final verification...")

t_verify = np.linspace(t_min, t_max, 1000)
amp_verify = np.interp(t_verify, t_sim, best_amp)
phase_verify = np.interp(t_verify, t_sim, best_phase)

coeff_x = amp_verify * np.cos(phase_verify) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_verify, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
fid_final = qt.fidelity(result.states[-1], psi_target)

print(f"\n📊 Final results:")
print(f"  Optimization: {best_fid*100:.2f}%")
print(f"  Verification: {fid_final*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")
print(f"  Max |2⟩: {max(pop2):.3f}")

# ============================================================================
# Save
# ============================================================================
pulse_df = pd.DataFrame({
    'time_ns': t_verify,
    'amplitude': amp_verify,
    'phase_rad': phase_verify
})
pulse_df.to_csv('results/pulses/qpinn_genetic.csv', index=False)
print(f"\n✅ Saved genetic-optimized pulse")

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
    print(f"\n✅ EXCELLENT! Only {99 - fid_final*100:.1f}% to go!")
elif fid_final > 0.9:
    print(f"\n✅ GOOD! Need {99 - fid_final*100:.1f}% more")
elif fid_final > 0.85:
    print(f"\n✅ DECENT! Need {99 - fid_final*100:.1f}% more")
else:
    print(f"\n⚠️ Current best: {fid_final*100:.2f}%")

# Plot
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Pulse shape
axes[0,0].plot(t_verify, amp_verify, 'r-', linewidth=2)
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].set_title('Optimized Pulse Amplitude')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_verify, phase_verify, 'b-', linewidth=2)
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].set_title('Optimized Pulse Phase')
axes[0,1].grid(True, alpha=0.3)

# Dynamics
axes[1,0].plot(t_verify, pop0, 'g-', label='|0⟩')
axes[1,0].plot(t_verify, pop1, 'b-', label='|1⟩')
axes[1,0].plot(t_verify, pop2, 'r-', label='|2⟩')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Population')
axes[1,0].set_title(f'X-gate ({fid_final*100:.2f}%)')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Fidelity bar
axes[1,1].bar(['Fidelity'], [fid_final*100], color='purple')
axes[1,1].axhline(y=99, color='g', linestyle='--', label='Target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title('Result')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/genetic_optimization.png', dpi=300)
print("\n✅ Plot saved")

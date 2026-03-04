#!/usr/bin/env python
"""
LEAKAGE-PENALIZED OPTIMIZATION - Complete working version
Aim: 99% fidelity with <5% leakage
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
print("LEAKAGE-PENALIZED OPTIMIZATION - COMPLETE")
print("="*60)

GHz_to_angular = 2 * np.pi

# ============================================================================
# Load parameters (using our best device)
# ============================================================================
params_df = pd.read_csv('results/processed_data/qubit_params_advanced.csv')
device_params = params_df.iloc[0]  # Use Run 4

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
# Pulse parameterization
# ============================================================================
n_time = 30  # 30 time points (good balance)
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

def leakage_penalized_fidelity(params):
    """Fidelity with leakage penalty"""
    amp, phase = params_to_pulse(params)
    
    coeff_x = amp * np.cos(phase) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 8000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    # Calculate fidelity
    fid = qt.fidelity(result.states[-1], psi_target)
    
    # Calculate leakage (population outside |0⟩,|1⟩)
    pop0 = qt.expect(qt.fock_dm(levels, 0), result.states[-1])
    pop1 = qt.expect(qt.fock_dm(levels, 1), result.states[-1])
    leakage = 1 - pop0 - pop1
    
    # Penalized objective: maximize fidelity - 5*leakage
    return -(fid - 5 * leakage)  # Weight leakage penalty

# ============================================================================
# Initial guess - smooth Gaussian
# ============================================================================
t_center = (t_min + t_max) / 2
sigma = (t_max - t_min) / 6
amp_init = 30 * np.exp(-(t_points - t_center)**2 / (2 * sigma**2))
phase_init = np.zeros_like(t_points)

x0 = np.concatenate([amp_init, phase_init])

# Bounds
bounds_amp = [(0, 100)] * n_time
bounds_phase = [(-np.pi, np.pi)] * n_time
bounds = bounds_amp + bounds_phase

print(f"\n🚀 Running leakage-penalized optimization...")
print(f"  Parameters: {len(x0)}")
print(f"  Time points: {n_time}")
print(f"  Objective: fidelity - 5*leakage")

# Run optimization
result = differential_evolution(
    leakage_penalized_fidelity,
    bounds,
    maxiter=50,
    popsize=15,
    workers=1,
    disp=True,
    seed=42
)

# ============================================================================
# Extract best pulse
# ============================================================================
best_amp, best_phase = params_to_pulse(result.x)
best_fid = -result.fun

print(f"\n🎯 Best penalized objective: {best_fid:.4f}")

# ============================================================================
# Final high-precision verification
# ============================================================================
print("\n✅ Final verification with high precision...")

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
leakage_final = 1 - pop0[-1] - pop1[-1]

print(f"\n📊 Final results:")
print(f"  Fidelity: {fid_final*100:.2f}%")
print(f"  Leakage: {leakage_final*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")
print(f"  Max |2⟩: {max(pop2):.3f}")

# ============================================================================
# Save
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_verify,
    'amplitude': amp_verify,
    'phase_rad': phase_verify
})
final_df.to_csv('results/pulses/qpinn_leakage_optimized.csv', index=False)
print(f"\n✅ Saved optimized pulse")

# ============================================================================
# Progress
# ============================================================================
print("\n" + "="*60)
print("🎯 LEAKAGE-OPTIMIZED RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")
print(f"Leakage: {leakage_final*100:.2f}%")

if fid_final > 99:
    print("\n🎉🎉🎉 99% TARGET ACHIEVED! 🎉🎉🎉")
elif leakage_final < 5 and fid_final > 97:
    print("\n✅ Good balance: >97% fidelity, <5% leakage")
else:
    print(f"\n⚠️ Tradeoff: {fid_final*100:.1f}% fidelity, {leakage_final*100:.1f}% leakage")

# Plot
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0,0].plot(t_verify, amp_verify, 'r-')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Amplitude')
axes[0,0].set_title('Optimized Pulse')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_verify, phase_verify, 'b-')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Phase (rad)')
axes[0,1].set_title('Pulse Phase')
axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(t_verify, pop0, 'g-', label='|0⟩')
axes[1,0].plot(t_verify, pop1, 'b-', label='|1⟩')
axes[1,0].plot(t_verify, pop2, 'r-', label='|2⟩')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Population')
axes[1,0].set_title(f'Dynamics ({fid_final*100:.2f}%)')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

axes[1,1].bar(['Fidelity', 'Leakage'], [fid_final*100, leakage_final*100], 
              color=['green', 'red'])
axes[1,1].axhline(y=99, color='g', linestyle='--', label='99% target')
axes[1,1].axhline(y=5, color='r', linestyle='--', label='5% leakage')
axes[1,1].set_ylabel('Percentage (%)')
axes[1,1].set_title('Final Result')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/leakage_optimized.png', dpi=300)
print("\n✅ Plot saved")

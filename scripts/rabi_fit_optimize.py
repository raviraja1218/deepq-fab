#!/usr/bin/env python
"""
Advanced Rabi oscillation fitting and optimization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import curve_fit, minimize
from scipy.signal import find_peaks
from pathlib import Path

print("="*60)
print("ADVANCED RABI FITTING AND OPTIMIZATION")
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
# Load QPINN pulse
# ============================================================================
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
qpinn_shape = qpinn_df['amplitude'].values
qpinn_phase = qpinn_df['phase_rad'].values

# ============================================================================
# Our calibration data from previous scans
# ============================================================================
# From find_fundamental_pulse.py
scales_data = np.array([12.0, 19.5, 25.0, 29.5, 33.5, 37.0, 40.0, 43.0, 46.0, 48.5])
fids_data = np.array([0.1817, 0.2975, 0.3736, 0.4156, 0.4816, 0.4923, 0.5472, 0.5810, 0.6339, 0.6408])

print("\n📊 Calibration data:")
for s, f in zip(scales_data, fids_data):
    print(f"  scale={s:.1f}: {f*100:.2f}%")

# ============================================================================
# Fit to Rabi oscillation model: P = A * sin²(θ/2) * exp(-t/τ)
# But here scale is proportional to time, so: P = A * sin²(k * scale) * exp(-scale/τ)
# ============================================================================
def rabi_model(scale, A, k, tau, offset):
    """Rabi oscillation model with decay"""
    return A * np.sin(k * scale)**2 * np.exp(-scale/tau) + offset

# Fit the data
p0 = [0.8, 0.1, 50, 0.1]  # Initial guess
bounds = ([0, 0, 10, 0], [1, 1, 200, 0.5])
popt, pcov = curve_fit(rabi_model, scales_data, fids_data, p0=p0, bounds=bounds)

A_fit, k_fit, tau_fit, offset_fit = popt
print(f"\n📊 Fit parameters:")
print(f"  Amplitude A = {A_fit:.3f}")
print(f"  k = {k_fit:.3f}")
print(f"  Decay τ = {tau_fit:.1f}")
print(f"  Offset = {offset_fit:.3f}")

# Find peaks of the fitted function
fit_scales = np.linspace(0, 60, 1000)
fit_fids = rabi_model(fit_scales, *popt)

# Find all peaks
peaks, _ = find_peaks(fit_fids, height=0.1)
peak_scales = fit_scales[peaks]
peak_fids = fit_fids[peaks]

print("\n📊 Predicted peaks:")
for i, (s, f) in enumerate(zip(peak_scales[:5], peak_fids[:5])):
    print(f"  Peak {i+1}: scale={s:.1f}, fidelity={f*100:.2f}%")

# The highest peak is the optimal
best_idx = np.argmax(peak_fids[:5])  # Look at first 5 peaks
best_scale_pred = peak_scales[best_idx]
best_fid_pred = peak_fids[best_idx]

print(f"\n🎯 Predicted optimal scale = {best_scale_pred:.1f}")
print(f"   Expected fidelity = {best_fid_pred*100:.2f}%")

# ============================================================================
# Verify at predicted optimal scale
# ============================================================================
print(f"\n✅ Verifying at scale = {best_scale_pred:.1f}...")

amp = qpinn_shape * best_scale_pred
t_sim = np.linspace(0, t_qpinn[-1], 1000)
amp_sim = np.interp(t_sim, t_qpinn, amp)
phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
fid_actual = qt.fidelity(result.states[-1], psi_target)

print(f"\n📊 Actual result:")
print(f"  Fidelity: {fid_actual*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")

# ============================================================================
# Local optimization around the predicted peak
# ============================================================================
print(f"\n🔧 Local optimization around {best_scale_pred:.1f}...")

def fidelity_func(scale):
    amp = qpinn_shape * scale[0]
    t_sim = np.linspace(0, t_qpinn[-1], 500)
    amp_sim = np.interp(t_sim, t_qpinn, amp)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    return -qt.fidelity(result.states[-1], psi_target)

# Optimize
result = minimize(fidelity_func, [best_scale_pred], bounds=[(best_scale_pred-2, best_scale_pred+2)])
opt_scale = result.x[0]
opt_fid = -result.fun

print(f"\n✅ Optimized: scale={opt_scale:.2f}, fidelity={opt_fid*100:.2f}%")

# ============================================================================
# Final verification
# ============================================================================
amp_final = qpinn_shape * opt_scale
t_sim = np.linspace(0, t_qpinn[-1], 1000)
amp_sim = np.interp(t_sim, t_qpinn, amp_final)
phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0_final = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1_final = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
fid_final = qt.fidelity(result.states[-1], psi_target)

print("\n" + "="*60)
print("🎯 FINAL OPTIMIZED RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")
print(f"Optimal scale: {opt_scale:.2f}")
print(f"Final |0⟩: {pop0_final[-1]:.3f}")
print(f"Final |1⟩: {pop1_final[-1]:.3f}")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
elif fid_final > 0.95:
    print("\n✅ Excellent fidelity (>95%)")
elif fid_final > 0.9:
    print("\n✅ Good fidelity (>90%)")
else:
    print(f"\n⚠️ Need improvement: {99 - fid_final*100:.2f}%")

# ============================================================================
# Save final pulse
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_qpinn,
    'amplitude': amp_final,
    'phase_rad': qpinn_phase
})
final_df.to_csv('results/pulses/qpinn_rabi_optimized.csv', index=False)
print(f"\n✅ Saved optimized pulse to results/pulses/qpinn_rabi_optimized.csv")

# ============================================================================
# Plot everything
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Calibration data and fit
axes[0,0].plot(scales_data, fids_data*100, 'bo', label='Data', markersize=8)
axes[0,0].plot(fit_scales, fit_fids*100, 'r-', label='Rabi fit', linewidth=2)
axes[0,0].axvline(x=opt_scale, color='g', linestyle='--', linewidth=2, label=f'Optimal ({opt_scale:.1f})')
axes[0,0].set_xlabel('Scale factor')
axes[0,0].set_ylabel('Fidelity (%)')
axes[0,0].set_title('Rabi Oscillation Fit')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Final dynamics
axes[0,1].plot(t_sim, pop0_final, 'g-', label='|0⟩', linewidth=2)
axes[0,1].plot(t_sim, pop1_final, 'b-', label='|1⟩', linewidth=2)
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Population')
axes[0,1].set_title(f'Final X-gate Dynamics ({fid_final*100:.2f}%)')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Pulse shape
axes[1,0].plot(t_qpinn, qpinn_shape, 'k-', alpha=0.5, label='Original', linewidth=2)
axes[1,0].plot(t_qpinn, amp_final, 'r-', label=f'Scaled x{opt_scale:.1f}', linewidth=2)
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].set_title('Pulse Shape')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Final fidelity bar
axes[1,1].bar(['QPINN'], [fid_final*100], color='green', alpha=0.8)
axes[1,1].axhline(y=99, color='k', linestyle='--', linewidth=2, label='99% target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title('Final Result')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')
axes[1,1].set_ylim([0, 100])

plt.tight_layout()
plt.savefig('results/figures/rabi_optimized.png', dpi=300)
plt.savefig('results/figures/rabi_optimized.pdf')
print("✅ Plot saved")

# ============================================================================
# Save results table
# ============================================================================
results_df = pd.DataFrame({
    'Metric': ['Optimal scale', 'Fidelity (%)', 'Final |0⟩', 'Final |1⟩', 'Predicted by fit'],
    'Value': [f"{opt_scale:.2f}", f"{fid_final*100:.2f}", f"{pop0_final[-1]:.3f}", 
              f"{pop1_final[-1]:.3f}", f"{best_fid_pred*100:.2f}%"]
})
results_df.to_csv('results/tables/rabi_optimized_result.csv', index=False)
print("✅ Results table saved")

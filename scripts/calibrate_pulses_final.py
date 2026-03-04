#!/usr/bin/env python
"""
Recalibrate pulses for the dataset-derived parameters (ωq = 5 GHz)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import minimize_scalar
from pathlib import Path

print("="*60)
print("FINAL PULSE CALIBRATION FOR DATASET-DERIVED PARAMETERS")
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
# Load pulse shapes (we'll keep the shape, scale the amplitude)
# ============================================================================
drag_df = pd.read_csv('results/pulses/drag_optimized.csv')
t_drag = drag_df['time_ns'].values
drag_shape = drag_df['amplitude'].values
drag_phase = drag_df['phase_rad'].values

qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
qpinn_shape = qpinn_df['amplitude'].values
qpinn_phase = qpinn_df['phase_rad'].values

# ============================================================================
# Calibration function
# ============================================================================
def fidelity_for_scale(scale, tlist, shape, phase, label):
    """Calculate fidelity for a given amplitude scale"""
    amp = shape * scale
    t_sim = np.linspace(0, tlist[-1], 500)
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    return -fid  # Negative for minimization

# Calibrate DRAG
print("\n📊 Calibrating DRAG pulse...")
result_drag = minimize_scalar(
    lambda s: fidelity_for_scale(s, t_drag, drag_shape, drag_phase, "DRAG"),
    bounds=(0, 5), method='bounded'
)
drag_scale = result_drag.x
drag_fid = -result_drag.fun

print(f"  Optimal scale: {drag_scale:.3f}")
print(f"  Fidelity: {drag_fid*100:.2f}%")

# Calibrate QPINN
print("\n📊 Calibrating QPINN pulse...")
result_qpinn = minimize_scalar(
    lambda s: fidelity_for_scale(s, t_qpinn, qpinn_shape, qpinn_phase, "QPINN"),
    bounds=(0, 5), method='bounded'
)
qpinn_scale = result_qpinn.x
qpinn_fid = -result_qpinn.fun

print(f"  Optimal scale: {qpinn_scale:.3f}")
print(f"  Fidelity: {qpinn_fid*100:.2f}%")

# ============================================================================
# Save calibrated pulses
# ============================================================================
print("\n💾 Saving calibrated pulses...")

drag_calibrated = drag_shape * drag_scale
drag_cal_df = pd.DataFrame({
    'time_ns': t_drag,
    'amplitude': drag_calibrated,
    'phase_rad': drag_phase
})
drag_cal_df.to_csv('results/pulses/drag_final.csv', index=False)

qpinn_calibrated = qpinn_shape * qpinn_scale
qpinn_cal_df = pd.DataFrame({
    'time_ns': t_qpinn,
    'amplitude': qpinn_calibrated,
    'phase_rad': qpinn_phase
})
qpinn_cal_df.to_csv('results/pulses/qpinn_final.csv', index=False)

print(f"  DRAG final amplitude max: {np.max(drag_calibrated):.3f}")
print(f"  QPINN final amplitude max: {np.max(qpinn_calibrated):.3f}")

# ============================================================================
# Final verification
# ============================================================================
print("\n✅ FINAL VERIFICATION")
print("="*60)

# Quick simulation with calibrated pulses
def quick_sim(amp, phase, tlist):
    t_sim = np.linspace(0, tlist[-1], 500)
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    return qt.fidelity(result.states[-1], psi_target)

drag_final = quick_sim(drag_calibrated, drag_phase, t_drag)
qpinn_final = quick_sim(qpinn_calibrated, qpinn_phase, t_qpinn)

print(f"\nDRAG final fidelity: {drag_final*100:.2f}%")
print(f"QPINN final fidelity: {qpinn_final*100:.2f}%")

if qpinn_final > drag_final:
    print("\n✅ QPINN outperforms DRAG!")
else:
    print("\n⚠️ DRAG still better - further optimization needed")

# Update final table
table_df = pd.DataFrame({
    'Metric': ['Single-qubit fidelity (%)', 'Pulse scale'],
    'DRAG': [f"{drag_final*100:.2f}", f"{drag_scale:.3f}"],
    'QPINN': [f"{qpinn_final*100:.2f}", f"{qpinn_scale:.3f}"]
})
table_df.to_csv('results/tables/table_final_calibrated.csv', index=False)
print("\n✅ Final table saved")

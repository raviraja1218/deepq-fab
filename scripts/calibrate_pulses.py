#!/usr/bin/env python
"""
Calibrate pulses for π-rotation by sweeping amplitude
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
import time

print("="*60)
print("PULSE CALIBRATION FOR π-ROTATION")
print("="*60)

# Load pulses
drag_df = pd.read_csv('results/pulses/drag_pulse_I_Q.csv')
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')

time_ns = drag_df['time_ns'].values
drag_amp = drag_df['amplitude'].values
drag_phase = drag_df['phase_rad'].values
qpinn_amp = qpinn_df['amplitude'].values
qpinn_phase = qpinn_df['phase_rad'].values

# Calculate raw areas
drag_area = np.trapz(drag_amp, time_ns)
qpinn_area = np.trapz(qpinn_amp, time_ns)

print(f"\n📊 Raw pulse areas:")
print(f"  DRAG area: {drag_area:.3f}")
print(f"  QPINN area: {qpinn_area:.3f}")
print(f"  Target π area: {np.pi:.3f}")

# Create system for calibration
def create_system(levels=5):
    omega_q = 2*np.pi*5.0
    alpha = 2*np.pi*(-0.3)
    a = qt.destroy(levels)
    n = a.dag() * a
    H_sys = omega_q * n + (alpha/2) * n * (n - 1)
    return H_sys, a, levels

def simulate_with_scale(pulse_amp, pulse_phase, time_ns, scale, t_sim=None):
    """Simulate with scaled amplitude"""
    if t_sim is None:
        t_sim = np.linspace(0, 40, 400)
    
    # Scale amplitude
    amp_scaled = pulse_amp * scale
    
    # Interpolate
    amp_interp = interp1d(time_ns, amp_scaled, kind='cubic', fill_value='extrapolate')
    phase_interp = interp1d(time_ns, pulse_phase, kind='cubic', fill_value='extrapolate')
    
    amp_sim = amp_interp(t_sim)
    phase_sim = phase_interp(t_sim)
    drive = amp_sim * np.exp(1j * phase_sim)
    
    # Setup system
    H_sys, a, levels = create_system()
    H_drive = [a + a.dag(), drive]
    H = [H_sys, H_drive]
    
    psi0 = qt.basis(levels, 0)
    psi_target = qt.basis(levels, 1)
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
    
    fidelity = qt.fidelity(result.states[-1], psi_target)
    return fidelity

# Calibrate DRAG pulse
print("\n🔍 Calibrating DRAG pulse...")
scales = np.linspace(0, 2, 20)
drag_fidelities = []

for i, scale in enumerate(scales):
    fid = simulate_with_scale(drag_amp, drag_phase, time_ns, scale)
    drag_fidelities.append(fid)
    if i % 5 == 0:
        print(f"  scale={scale:.2f} -> fidelity={fid*100:.1f}%")

best_drag_scale = scales[np.argmax(drag_fidelities)]
best_drag_fid = max(drag_fidelities)

print(f"\n✅ Best DRAG scale: {best_drag_scale:.3f} -> fidelity={best_drag_fid*100:.2f}%")

# Calibrate QPINN pulse
print("\n🔍 Calibrating QPINN pulse...")
qpinn_fidelities = []

for i, scale in enumerate(scales):
    fid = simulate_with_scale(qpinn_amp, qpinn_phase, time_ns, scale)
    qpinn_fidelities.append(fid)
    if i % 5 == 0:
        print(f"  scale={scale:.2f} -> fidelity={fid*100:.1f}%")

best_qpinn_scale = scales[np.argmax(qpinn_fidelities)]
best_qpinn_fid = max(qpinn_fidelities)

print(f"\n✅ Best QPINN scale: {best_qpinn_scale:.3f} -> fidelity={best_qpinn_fid*100:.2f}%")

# Plot calibration curves
plt.figure(figsize=(10, 6))
plt.plot(scales, np.array(drag_fidelities)*100, 'b-o', label='DRAG', markersize=4)
plt.plot(scales, np.array(qpinn_fidelities)*100, 'r-o', label='QPINN', markersize=4)
plt.axhline(y=99, color='k', linestyle='--', alpha=0.5, label='99% target')
plt.xlabel('Amplitude Scale Factor')
plt.ylabel('Gate Fidelity (%)')
plt.title('Pulse Calibration: Finding π-pulse Amplitude')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('results/figures/calibration_curve.png', dpi=300)
plt.savefig('results/figures/calibration_curve.pdf')
print(f"\n✅ Calibration curve saved")

# Save calibrated pulses
print("\n💾 Saving calibrated pulses...")

# DRAG calibrated
drag_calibrated = drag_amp * best_drag_scale
drag_cal_df = pd.DataFrame({
    'time_ns': time_ns,
    'amplitude': drag_calibrated,
    'phase_rad': drag_phase
})
drag_cal_df.to_csv('results/pulses/drag_pulse_calibrated.csv', index=False)

# QPINN calibrated
qpinn_calibrated = qpinn_amp * best_qpinn_scale
qpinn_cal_df = pd.DataFrame({
    'time_ns': time_ns,
    'amplitude': qpinn_calibrated,
    'phase_rad': qpinn_phase
})
qpinn_cal_df.to_csv('results/pulses/qpinn_pulse_calibrated.csv', index=False)

print(f"  DRAG scale factor: {best_drag_scale:.3f}")
print(f"  QPINN scale factor: {best_qpinn_scale:.3f}")

# Final verification with best scales
print("\n✅ Final verification with best scales:")
final_drag = simulate_with_scale(drag_amp, drag_phase, time_ns, best_drag_scale)
final_qpinn = simulate_with_scale(qpinn_amp, qpinn_phase, time_ns, best_qpinn_scale)

print(f"  DRAG final fidelity: {final_drag*100:.2f}%")
print(f"  QPINN final fidelity: {final_qpinn*100:.2f}%")

if final_qpinn > 0.99:
    print("\n🎉🎉🎉 QPINN ACHIEVES >99% FIDELITY! 🎉🎉🎉")
else:
    print(f"\n⚠️ QPINN needs {(0.99/final_qpinn):.2f}x improvement")


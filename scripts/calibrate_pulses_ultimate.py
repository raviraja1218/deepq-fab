#!/usr/bin/env python
"""
ULTIMATE PULSE CALIBRATION - Find π-pulse condition
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import minimize_scalar
from pathlib import Path

print("="*60)
print("ULTIMATE PULSE CALIBRATION")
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
# Load pulse shapes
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
# Wide-range calibration
# ============================================================================
def scan_fidelity(shape, phase, tlist, scales, label):
    """Scan fidelity over a range of scales"""
    fidelities = []
    for scale in scales:
        amp = shape * scale
        t_sim = np.linspace(0, tlist[-1], 500)
        amp_sim = np.interp(t_sim, tlist, amp)
        phase_sim = np.interp(t_sim, tlist, phase)
        
        coeff_x = amp_sim * np.cos(phase_sim) / 2
        H = [H_sys, [X, coeff_x]]
        
        options = {'nsteps': 10000}
        result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        fidelities.append(fid)
        
        if len(scales) < 20 or scale % 1 == 0:
            print(f"    scale={scale:.1f}: {fid*100:.2f}%")
    
    return np.array(fidelities)

# Scan wide range
print("\n📊 Scanning DRAG pulse (scale 0-50)...")
scales = np.linspace(0, 50, 20)
drag_fids = scan_fidelity(drag_shape, drag_phase, t_drag, scales, "DRAG")

print("\n📊 Scanning QPINN pulse (scale 0-50)...")
qpinn_fids = scan_fidelity(qpinn_shape, qpinn_phase, t_qpinn, scales, "QPINN")

# Find optimal scales
best_drag_scale = scales[np.argmax(drag_fids)]
best_drag_fid = np.max(drag_fids)
best_qpinn_scale = scales[np.argmax(qpinn_fids)]
best_qpinn_fid = np.max(qpinn_fids)

print("\n" + "="*60)
print("OPTIMAL SCALES FOUND")
print("="*60)
print(f"DRAG: scale={best_drag_scale:.2f}, fidelity={best_drag_fid*100:.2f}%")
print(f"QPINN: scale={best_qpinn_scale:.2f}, fidelity={best_qpinn_fid*100:.2f}%")

# ============================================================================
# Fine-tune around optimal
# ============================================================================
if best_drag_fid < 0.99:
    print("\n📊 Fine-tuning DRAG...")
    fine_scales = np.linspace(max(0, best_drag_scale-5), best_drag_scale+5, 20)
    drag_fine = scan_fidelity(drag_shape, drag_phase, t_drag, fine_scales, "DRAG fine")
    best_drag_scale = fine_scales[np.argmax(drag_fine)]
    best_drag_fid = np.max(drag_fine)
    print(f"  Refined DRAG: scale={best_drag_scale:.2f}, fidelity={best_drag_fid*100:.2f}%")

if best_qpinn_fid < 0.99:
    print("\n📊 Fine-tuning QPINN...")
    fine_scales = np.linspace(max(0, best_qpinn_scale-5), best_qpinn_scale+5, 20)
    qpinn_fine = scan_fidelity(qpinn_shape, qpinn_phase, t_qpinn, fine_scales, "QPINN fine")
    best_qpinn_scale = fine_scales[np.argmax(qpinn_fine)]
    best_qpinn_fid = np.max(qpinn_fine)
    print(f"  Refined QPINN: scale={best_qpinn_scale:.2f}, fidelity={best_qpinn_fid*100:.2f}%")

# ============================================================================
# Save calibrated pulses
# ============================================================================
print("\n💾 Saving calibrated pulses...")

drag_calibrated = drag_shape * best_drag_scale
drag_cal_df = pd.DataFrame({
    'time_ns': t_drag,
    'amplitude': drag_calibrated,
    'phase_rad': drag_phase
})
drag_cal_df.to_csv('results/pulses/drag_ultimate.csv', index=False)

qpinn_calibrated = qpinn_shape * best_qpinn_scale
qpinn_cal_df = pd.DataFrame({
    'time_ns': t_qpinn,
    'amplitude': qpinn_calibrated,
    'phase_rad': qpinn_phase
})
qpinn_cal_df.to_csv('results/pulses/qpinn_ultimate.csv', index=False)

print(f"  DRAG final amplitude max: {np.max(drag_calibrated):.3f}")
print(f"  QPINN final amplitude max: {np.max(qpinn_calibrated):.3f}")

# ============================================================================
# Final verification
# ============================================================================
print("\n✅ FINAL VERIFICATION")
print("="*60)

def verify(amp, phase, tlist, label):
    t_sim = np.linspace(0, tlist[-1], 500)
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000, 'store_states': True}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
    fid = qt.fidelity(result.states[-1], psi_target)
    
    print(f"\n{label}:")
    print(f"  Fidelity: {fid*100:.2f}%")
    print(f"  Max |1⟩: {max(pop1)*100:.2f}%")
    
    return fid, pop1, result.times

drag_fid, drag_pop1, drag_t = verify(drag_calibrated, drag_phase, t_drag, "DRAG")
qpinn_fid, qpinn_pop1, qpinn_t = verify(qpinn_calibrated, qpinn_phase, t_qpinn, "QPINN")

# ============================================================================
# Plot results
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Calibration curves
axes[0,0].plot(scales, drag_fids*100, 'b-o', label='DRAG', markersize=4)
axes[0,0].plot(scales, qpinn_fids*100, 'r-o', label='QPINN', markersize=4)
axes[0,0].axvline(x=best_drag_scale, color='b', linestyle='--', alpha=0.5)
axes[0,0].axvline(x=best_qpinn_scale, color='r', linestyle='--', alpha=0.5)
axes[0,0].set_xlabel('Amplitude Scale')
axes[0,0].set_ylabel('Fidelity (%)')
axes[0,0].set_title('Calibration Curves')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Final populations
axes[0,1].plot(drag_t, drag_pop1, 'b-', label=f'DRAG ({drag_fid*100:.2f}%)')
axes[0,1].plot(qpinn_t, qpinn_pop1, 'r-', label=f'QPINN ({qpinn_fid*100:.2f}%)')
axes[0,1].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Ideal')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('|1⟩ Population')
axes[0,1].set_title('X-gate Dynamics')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Final pulses
axes[1,0].plot(t_drag, drag_calibrated, 'b-', label='DRAG')
axes[1,0].plot(t_qpinn, qpinn_calibrated, 'r-', label='QPINN')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].set_title('Calibrated Pulses')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Comparison bar
axes[1,1].bar(['DRAG', 'QPINN'], [drag_fid*100, qpinn_fid*100], 
              color=['blue', 'red'])
axes[1,1].axhline(y=99, color='k', linestyle='--', alpha=0.5, label='99% target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title('Final Comparison')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/calibration_final.png', dpi=300)
plt.savefig('results/figures/calibration_final.pdf')
print("\n✅ Calibration plot saved")

# ============================================================================
# Final results
# ============================================================================
print("\n" + "="*60)
print("🎯 FINAL RESULTS")
print("="*60)
print(f"\nDRAG fidelity: {drag_fid*100:.2f}%")
print(f"QPINN fidelity: {qpinn_fid*100:.2f}%")

if qpinn_fid > 0.99:
    print("\n🎉🎉🎉 QPINN TARGET ACHIEVED: >99%! 🎉🎉🎉")
elif drag_fid > 0.99:
    print("\n✅ DRAG target achieved (>99%) - QPINN needs optimization")
else:
    print(f"\n⚠️ Need improvement: {99 - max(drag_fid, qpinn_fid)*100:.2f}% more")

# Save final table
final_table = pd.DataFrame({
    'Metric': ['Fidelity (%)', 'Scale factor', 'Max amplitude'],
    'DRAG': [f"{drag_fid*100:.2f}", f"{best_drag_scale:.2f}", f"{np.max(drag_calibrated):.3f}"],
    'QPINN': [f"{qpinn_fid*100:.2f}", f"{best_qpinn_scale:.2f}", f"{np.max(qpinn_calibrated):.3f}"]
})
final_table.to_csv('results/tables/table_ultimate.csv', index=False)
print("\n✅ Ultimate results table saved")

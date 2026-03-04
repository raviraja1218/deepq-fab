#!/usr/bin/env python
"""
Final optimization - use the best peak from our scan
"""

import numpy as np
import pandas as pd  # Fixed: was "aspd" now "as pd"
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import minimize_scalar
from pathlib import Path

print("="*60)
print("FINAL OPTIMIZATION - BEST PEAK")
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
# Use the best peak from our scan (scale=46)
# ============================================================================
best_scale = 46.0
print(f"\n📊 Using best peak scale = {best_scale}")

amp = qpinn_shape * best_scale
t_sim = np.linspace(0, t_qpinn[-1], 1000)
amp_sim = np.interp(t_sim, t_qpinn, amp)
phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
fid = qt.fidelity(result.states[-1], psi_target)

print(f"\n📊 Results at scale={best_scale}:")
print(f"  Fidelity: {fid*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")
print(f"  Max |2⟩: {max(pop2):.3f}")

# ============================================================================
# Fine-tune around this peak
# ============================================================================
print("\n📊 Fine-tuning around best peak...")

def fidelity(scale):
    amp = qpinn_shape * scale
    t_sim = np.linspace(0, t_qpinn[-1], 500)
    amp_sim = np.interp(t_sim, t_qpinn, amp)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    return -qt.fidelity(result.states[-1], psi_target)

# Scan around the peak
scales = np.linspace(best_scale-5, best_scale+5, 21)
fids = []
for scale in scales:
    fid = -fidelity(scale)
    fids.append(fid)
    print(f"  scale={scale:.1f}: {fid*100:.2f}%")

best_idx = np.argmax(fids)
best_scale_fine = scales[best_idx]
best_fid = fids[best_idx]

print(f"\n✅ Best after fine-tuning: scale={best_scale_fine:.2f}, fidelity={best_fid*100:.2f}%")

# ============================================================================
# Final verification
# ============================================================================
amp_final = qpinn_shape * best_scale_fine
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
print("🎯 FINAL RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")
print(f"Final |0⟩: {pop0_final[-1]:.3f}")
print(f"Final |1⟩: {pop1_final[-1]:.3f}")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
elif fid_final > 0.9:
    print("\n✅ Excellent fidelity (>90%)")
elif fid_final > 0.8:
    print("\n✅ Good fidelity (>80%)")
else:
    print(f"\n⚠️ Need improvement: {99 - fid_final*100:.2f}% more")

# ============================================================================
# Save final pulse
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_qpinn,
    'amplitude': amp_final,
    'phase_rad': qpinn_phase
})
final_df.to_csv('results/pulses/qpinn_final_optimized.csv', index=False)
print(f"\n✅ Saved final pulse to results/pulses/qpinn_final_optimized.csv")

# ============================================================================
# Plot
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0,0].plot(scales, np.array(fids)*100, 'b-o')
axes[0,0].axvline(x=best_scale_fine, color='r', linestyle='--')
axes[0,0].set_xlabel('Scale factor')
axes[0,0].set_ylabel('Fidelity (%)')
axes[0,0].set_title('Fine-tuning around best peak')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(t_sim, pop0_final, 'g-', label='|0⟩')
axes[0,1].plot(t_sim, pop1_final, 'b-', label='|1⟩')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Population')
axes[0,1].set_title(f'Final X-gate (fidelity={fid_final*100:.2f}%)')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(t_qpinn, qpinn_shape, 'k-', alpha=0.5, label='Original')
axes[1,0].plot(t_qpinn, amp_final, 'r-', label=f'Scaled x{best_scale_fine:.1f}')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Amplitude')
axes[1,0].set_title('Pulse shape')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

axes[1,1].bar(['Fidelity'], [fid_final*100], color='green')
axes[1,1].axhline(y=99, color='k', linestyle='--', label='99% target')
axes[1,1].set_ylabel('Fidelity (%)')
axes[1,1].set_title('Final result')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/final_optimization.png', dpi=300)
print("✅ Plot saved")

# ============================================================================
# Update results table
# ============================================================================
table_df = pd.DataFrame({
    'Metric': ['QPINN X-gate fidelity (%)', 'Scale factor', 'Max amplitude'],
    'Value': [f"{fid_final*100:.2f}", f"{best_scale_fine:.2f}", f"{np.max(amp_final):.3f}"]
})
table_df.to_csv('results/tables/final_result.csv', index=False)
print("✅ Results table saved")

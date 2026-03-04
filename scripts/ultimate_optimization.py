#!/usr/bin/env python
"""
ULTIMATE OPTIMIZATION - Brute force with adaptive sampling
No models, no assumptions - just find the maximum
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import minimize_scalar
from pathlib import Path
import time

print("="*60)
print("ULTIMATE BRUTE FORCE OPTIMIZATION")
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
# STEP 1: Coarse scan to identify regions of interest
# ============================================================================
print("\n📊 STEP 1: Coarse scan (0-100)...")

scales_coarse = np.linspace(0, 100, 21)
fids_coarse = []

for i, scale in enumerate(scales_coarse):
    amp = qpinn_shape * scale
    t_sim = np.linspace(0, t_qpinn[-1], 500)
    amp_sim = np.interp(t_sim, t_qpinn, amp)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    fids_coarse.append(fid)
    
    print(f"  scale={scale:.1f}: {fid*100:.2f}%")

fids_coarse = np.array(fids_coarse)

# Find peaks in coarse scan
from scipy.signal import find_peaks
peaks, properties = find_peaks(fids_coarse, height=0.1)
peak_scales_coarse = scales_coarse[peaks]
peak_fids_coarse = fids_coarse[peaks]

print(f"\n📊 Found {len(peaks)} peaks in coarse scan:")
for s, f in zip(peak_scales_coarse, peak_fids_coarse):
    print(f"  Peak at scale={s:.1f}, fidelity={f*100:.2f}%")

# ============================================================================
# STEP 2: Fine scan around each peak
# ============================================================================
print("\n📊 STEP 2: Fine scans around peaks...")

all_fine_scales = []
all_fine_fids = []

for peak_idx, (center, fid_peak) in enumerate(zip(peak_scales_coarse, peak_fids_coarse)):
    print(f"\n  Scanning around peak {peak_idx+1} at scale={center:.1f}...")
    
    fine_scales = np.linspace(center-10, center+10, 21)
    fine_fids = []
    
    for scale in fine_scales:
        amp = qpinn_shape * scale
        t_sim = np.linspace(0, t_qpinn[-1], 500)
        amp_sim = np.interp(t_sim, t_qpinn, amp)
        phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
        
        coeff_x = amp_sim * np.cos(phase_sim) / 2
        H = [H_sys, [X, coeff_x]]
        
        options = {'nsteps': 10000}
        result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
        
        fid = qt.fidelity(result.states[-1], psi_target)
        fine_fids.append(fid)
        
    all_fine_scales.extend(fine_scales)
    all_fine_fids.extend(fine_fids)

all_fine_scales = np.array(all_fine_scales)
all_fine_fids = np.array(all_fine_fids)

# Find the absolute best from fine scans
best_idx = np.argmax(all_fine_fids)
best_scale = all_fine_scales[best_idx]
best_fid = all_fine_fids[best_idx]

print(f"\n🎯 Best from fine scans: scale={best_scale:.2f}, fidelity={best_fid*100:.2f}%")

# ============================================================================
# STEP 3: Ultra-fine scan around the best
# ============================================================================
print(f"\n📊 STEP 3: Ultra-fine scan around {best_scale:.1f}...")

ultra_scales = np.linspace(best_scale-2, best_scale+2, 21)
ultra_fids = []

for scale in ultra_scales:
    amp = qpinn_shape * scale
    t_sim = np.linspace(0, t_qpinn[-1], 500)
    amp_sim = np.interp(t_sim, t_qpinn, amp)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    ultra_fids.append(fid)
    
    print(f"  scale={scale:.2f}: {fid*100:.2f}%")

ultra_fids = np.array(ultra_fids)
best_idx_ultra = np.argmax(ultra_fids)
best_scale_ultra = ultra_scales[best_idx_ultra]
best_fid_ultra = ultra_fids[best_idx_ultra]

print(f"\n🎯 FINAL RESULT: scale={best_scale_ultra:.2f}, fidelity={best_fid_ultra*100:.2f}%")

# ============================================================================
# Final verification
# ============================================================================
amp_final = qpinn_shape * best_scale_ultra
t_sim = np.linspace(0, t_qpinn[-1], 1000)
amp_sim = np.interp(t_sim, t_qpinn, amp_final)
phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
fid_final = qt.fidelity(result.states[-1], psi_target)

print("\n" + "="*60)
print("🎯 ABSOLUTE FINAL RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")
print(f"Optimal scale: {best_scale_ultra:.2f}")
print(f"Final |0⟩: {pop0[-1]:.3f}")
print(f"Final |1⟩: {pop1[-1]:.3f}")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
elif fid_final > 0.95:
    print("\n✅ EXCELLENT (>95%)")
elif fid_final > 0.9:
    print("\n✅ VERY GOOD (>90%)")
elif fid_final > 0.8:
    print("\n✅ GOOD (>80%)")
elif fid_final > 0.7:
    print("\n✅ DECENT (>70%)")
else:
    print(f"\n⚠️ Best achievable: {fid_final*100:.2f}%")

# ============================================================================
# Save final pulse
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_qpinn,
    'amplitude': amp_final,
    'phase_rad': qpinn_phase
})
final_df.to_csv('results/pulses/qpinn_ultimate.csv', index=False)
print(f"\n✅ Saved ultimate pulse to results/pulses/qpinn_ultimate.csv")

# ============================================================================
# Plot everything
# ============================================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Coarse scan
axes[0,0].plot(scales_coarse, fids_coarse*100, 'bo-', label='Coarse', markersize=4)
axes[0,0].plot(peak_scales_coarse, peak_fids_coarse*100, 'ro', markersize=8, label='Peaks')
axes[0,0].set_xlabel('Scale factor')
axes[0,0].set_ylabel('Fidelity (%)')
axes[0,0].set_title('Coarse Scan (0-100)')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Fine scans
axes[0,1].plot(all_fine_scales, all_fine_fids*100, 'go', markersize=3, alpha=0.5, label='Fine scans')
axes[0,1].plot(best_scale, best_fid*100, 'r*', markersize=15, label=f'Best: {best_fid*100:.1f}%')
axes[0,1].set_xlabel('Scale factor')
axes[0,1].set_ylabel('Fidelity (%)')
axes[0,1].set_title('Fine Scans Around Peaks')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Ultra-fine scan
axes[0,2].plot(ultra_scales, ultra_fids*100, 'm-o', linewidth=2, markersize=6)
axes[0,2].plot(best_scale_ultra, best_fid_ultra*100, 'r*', markersize=15)
axes[0,2].set_xlabel('Scale factor')
axes[0,2].set_ylabel('Fidelity (%)')
axes[0,2].set_title(f'Ultra-fine Scan (Best: {best_fid_ultra*100:.2f}%)')
axes[0,2].grid(True, alpha=0.3)

# Final dynamics
axes[1,0].plot(t_sim, pop0, 'g-', label='|0⟩', linewidth=2)
axes[1,0].plot(t_sim, pop1, 'b-', label='|1⟩', linewidth=2)
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Population')
axes[1,0].set_title(f'Final X-gate Dynamics')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Pulse shape
axes[1,1].plot(t_qpinn, qpinn_shape, 'k-', alpha=0.5, label='Original', linewidth=2)
axes[1,1].plot(t_qpinn, amp_final, 'r-', label=f'Scaled x{best_scale_ultra:.1f}', linewidth=2)
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Amplitude')
axes[1,1].set_title('Pulse Shape')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)

# Final fidelity
axes[1,2].bar(['QPINN'], [fid_final*100], color='green', alpha=0.8)
axes[1,2].axhline(y=99, color='k', linestyle='--', linewidth=2, label='99% target')
axes[1,2].set_ylabel('Fidelity (%)')
axes[1,2].set_title('Final Result')
axes[1,2].legend()
axes[1,2].grid(True, alpha=0.3, axis='y')
axes[1,2].set_ylim([0, 100])

plt.tight_layout()
plt.savefig('results/figures/ultimate_optimization.png', dpi=300)
plt.savefig('results/figures/ultimate_optimization.pdf')
print("✅ Plot saved")

# ============================================================================
# Save results table
# ============================================================================
results_df = pd.DataFrame({
    'Metric': ['Optimal scale', 'Fidelity (%)', 'Final |0⟩', 'Final |1⟩'],
    'Value': [f"{best_scale_ultra:.2f}", f"{fid_final*100:.2f}", f"{pop0[-1]:.3f}", f"{pop1[-1]:.3f}"]
})
results_df.to_csv('results/tables/ultimate_result.csv', index=False)
print("✅ Results table saved")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*60)
print("OPTIMIZATION COMPLETE")
print("="*60)
print(f"\nBest fidelity found: {fid_final*100:.2f}%")
print(f"Scan range: 0-100")
print(f"Total simulations: {len(scales_coarse) + len(all_fine_fids) + len(ultra_fids)}")

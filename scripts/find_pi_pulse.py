#!/usr/bin/env python
"""
Find the fundamental π-pulse by analyzing the Rabi oscillation pattern
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import curve_fit
from pathlib import Path

print("="*60)
print("FINDING FUNDAMENTAL π-PULSE")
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
# High-resolution scan from 0 to 50
# ============================================================================
print("\n📊 High-resolution scan 0-50...")

scales = np.linspace(0, 50, 101)
fidelities = []

for i, scale in enumerate(scales):
    amp = qpinn_shape * scale
    t_sim = np.linspace(0, t_qpinn[-1], 500)
    amp_sim = np.interp(t_sim, t_qpinn, amp)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    fidelities.append(fid)
    
    if i % 20 == 0:
        print(f"  scale={scale:.1f}: {fid*100:.2f}%")

fidelities = np.array(fidelities)

# ============================================================================
# Find all peaks
# ============================================================================
from scipy.signal import find_peaks
peaks, properties = find_peaks(fidelities, height=0.1, distance=5)
peak_scales = scales[peaks]
peak_fids = fidelities[peaks]

print("\n📊 Peaks found:")
for i, (scale, fid) in enumerate(zip(peak_scales, peak_fids)):
    print(f"  Peak {i+1}: scale={scale:.1f}, fidelity={fid*100:.2f}%")

# ============================================================================
# The first peak is the π-pulse
# ============================================================================
if len(peak_scales) > 0:
    pi_scale = peak_scales[0]
    pi_fid = peak_fids[0]
    
    print("\n" + "="*60)
    print(f"🎯 FUNDAMENTAL π-PULSE FOUND at scale = {pi_scale:.1f}")
    print("="*60)
    print(f"  Fidelity: {pi_fid*100:.2f}%")
    
    # Verify
    amp_pi = qpinn_shape * pi_scale
    t_sim = np.linspace(0, t_qpinn[-1], 1000)
    amp_sim = np.interp(t_sim, t_qpinn, amp_pi)
    phase_sim = np.interp(t_sim, t_qpinn, qpinn_phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 10000, 'store_states': True}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
    pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
    fid_final = qt.fidelity(result.states[-1], psi_target)
    
    print(f"\n✅ Verification:")
    print(f"  Final |0⟩: {pop0[-1]:.3f}")
    print(f"  Final |1⟩: {pop1[-1]:.3f}")
    print(f"  Fidelity: {fid_final*100:.2f}%")
    
    # Save
    final_df = pd.DataFrame({
        'time_ns': t_qpinn,
        'amplitude': amp_pi,
        'phase_rad': qpinn_phase
    })
    final_df.to_csv('results/pulses/qpinn_pi_pulse.csv', index=False)
    print(f"\n✅ Saved π-pulse to results/pulses/qpinn_pi_pulse.csv")
    
    # ============================================================================
    # Plot
    # ============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0,0].plot(scales, fidelities*100, 'b-')
    axes[0,0].plot(peak_scales, peak_fids*100, 'ro', label='Peaks')
    axes[0,0].axvline(x=pi_scale, color='g', linestyle='--', linewidth=2, label=f'π-pulse')
    axes[0,0].set_xlabel('Scale factor')
    axes[0,0].set_ylabel('Fidelity (%)')
    axes[0,0].set_title('Rabi Oscillations')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].plot(t_sim, pop0, 'g-', label='|0⟩')
    axes[0,1].plot(t_sim, pop1, 'b-', label='|1⟩')
    axes[0,1].set_xlabel('Time (ns)')
    axes[0,1].set_ylabel('Population')
    axes[0,1].set_title(f'π-pulse Dynamics ({fid_final*100:.2f}%)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    axes[1,0].plot(t_qpinn, qpinn_shape, 'k-', alpha=0.5, label='Original')
    axes[1,0].plot(t_qpinn, amp_pi, 'r-', label=f'Scaled x{pi_scale:.1f}')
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
    plt.savefig('results/figures/pi_pulse_found.png', dpi=300)
    print("✅ Plot saved")
    
    # ============================================================================
    # Final result
    # ============================================================================
    print("\n" + "="*60)
    print("🎯 FINAL RESULT")
    print("="*60)
    print(f"\nQPINN π-pulse fidelity: {fid_final*100:.2f}%")
    
    if fid_final > 0.99:
        print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
    else:
        print(f"\n⚠️ Need improvement: {99 - fid_final*100:.2f}%")
        print("\nThe pulse shape may need to be re-optimized for this specific qubit")
        
else:
    print("\n❌ No peaks found")

# Save results table
results_df = pd.DataFrame({
    'Parameter': ['π-pulse scale', 'Fidelity (%)', 'Max |0⟩', 'Max |1⟩'],
    'Value': [f"{pi_scale:.1f}", f"{fid_final*100:.2f}", f"{1-pop0[-1]:.3f}", f"{pop1[-1]:.3f}"]
}) if len(peak_scales) > 0 else pd.DataFrame()
results_df.to_csv('results/tables/pi_pulse_result.csv', index=False)

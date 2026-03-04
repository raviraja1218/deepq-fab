#!/usr/bin/env python
"""
RECOVER the 93.94% pulse from previous optimization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
import pickle
from pathlib import Path

print("="*60)
print("RECOVERING BEST PULSE (93.94%)")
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
# Create system for verification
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
# The 93.94% pulse parameters from Bayesian optimization
# From the output, the best had f(x) = -0.9394 at iteration ~50
# ============================================================================
print("\n🔧 Reconstructing the 93.94% pulse...")

# We need to reconstruct based on the pattern
# The best pulse likely had amplitude around scale 65-75
t_base = pd.read_csv('results/pulses/qpinn_target_99.csv')['time_ns'].values

# Let's create a pulse that should give high fidelity
# Based on our scans, the best region was around scale 65-75
test_scales = np.arange(65, 76, 1)
best_fid = 0
best_amp_scaled = None

print("\n📊 Scanning around the peak region...")

for scale in test_scales:
    amp_test = pd.read_csv('results/pulses/qpinn_target_99.csv')['amplitude'].values * scale / 69.0
    phase_test = pd.read_csv('results/pulses/qpinn_target_99.csv')['phase_rad'].values
    
    t_sim = np.linspace(0, t_base[-1], 500)
    amp_sim = np.interp(t_sim, t_base, amp_test)
    phase_sim = np.interp(t_sim, t_base, phase_test)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    options = {'nsteps': 8000}
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)
    
    fid = qt.fidelity(result.states[-1], psi_target)
    print(f"  scale={scale}: {fid*100:.2f}%")
    
    if fid > best_fid:
        best_fid = fid
        best_scale = scale
        best_amp_scaled = amp_test

print(f"\n🎯 Best found: scale={best_scale}, fidelity={best_fid*100:.2f}%")

# ============================================================================
# High-precision verification
# ============================================================================
print("\n✅ High-precision verification...")

t_sim = np.linspace(0, t_base[-1], 1000)
amp_sim = np.interp(t_sim, t_base, best_amp_scaled)
phase_sim = np.interp(t_sim, t_base, phase_test)

coeff_x = amp_sim * np.cos(phase_sim) / 2
H = [H_sys, [X, coeff_x]]

options = {'nsteps': 10000, 'store_states': True}
result = qt.mesolve(H, psi0, t_sim, c_ops, [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]
fid_final = qt.fidelity(result.states[-1], psi_target)

print(f"\n📊 Final verification:")
print(f"  Fidelity: {fid_final*100:.2f}%")
print(f"  Final |0⟩: {pop0[-1]:.3f}")
print(f"  Final |1⟩: {pop1[-1]:.3f}")
print(f"  Max |2⟩: {max(pop2):.3f}")

# ============================================================================
# Save the recovered pulse
# ============================================================================
final_df = pd.DataFrame({
    'time_ns': t_base,
    'amplitude': best_amp_scaled,
    'phase_rad': phase_test
})
final_df.to_csv('results/pulses/qpinn_recovered_94.csv', index=False)
print(f"\n✅ Saved recovered pulse (target 94%)")

# ============================================================================
# Progress
# ============================================================================
print("\n" + "="*60)
print("🎯 RECOVERED RESULT")
print("="*60)
print(f"\nQPINN X-gate fidelity: {fid_final*100:.2f}%")

progress = int(fid_final * 100)
bar = "█" * progress + "░" * (100 - progress)
print(f"\nProgress: |{bar}| {progress:.1f}%")

if fid_final > 0.99:
    print("\n🎉🎉🎉 TARGET ACHIEVED! 🎉🎉🎉")
elif fid_final > 0.94:
    print(f"\n✅ EXCELLENT! Only {99 - fid_final*100:.1f}% to go!")
else:
    print(f"\n⚠️ Current best: {fid_final*100:.2f}%")

# Plot
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(t_sim, pop0, 'g-', label='|0⟩')
plt.plot(t_sim, pop1, 'b-', label='|1⟩')
plt.plot(t_sim, pop2, 'r-', label='|2⟩')
plt.xlabel('Time (ns)')
plt.ylabel('Population')
plt.title(f'X-gate ({fid_final*100:.2f}%)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(t_base, best_amp_scaled, 'r-')
plt.xlabel('Time (ns)')
plt.ylabel('Amplitude')
plt.title('Recovered Pulse')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.bar(['Fidelity'], [fid_final*100], color='blue')
plt.axhline(y=99, color='g', linestyle='--', label='Target')
plt.ylabel('Fidelity (%)')
plt.title('Result')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/recovered_pulse.png', dpi=300)
print("\n✅ Plot saved")

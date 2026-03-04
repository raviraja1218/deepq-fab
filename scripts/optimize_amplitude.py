#!/usr/bin/env python
"""
Optimize pulse amplitude for maximum fidelity
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
import pandas as pd
from scipy.interpolate import interp1d

print("="*60)
print("AMPLITUDE OPTIMIZATION")
print("="*60)

GHz_to_angular = 2 * np.pi

# System parameters
levels = 5
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular

# Operators
a = qt.destroy(levels)
n = a.dag() * a
X = a + a.dag()
Y = -1j * (a - a.dag())

# Rotating frame Hamiltonian
H_rot = (alpha/2) * n * (n - 1)

# Initial and target states
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

# Load DRAG pulse (shape only, we'll scale amplitude)
t_drag = np.linspace(0, 40, 200)
sigma = 40/6
amp_shape = np.exp(-(t_drag - 20)**2 / (2*sigma**2))
area = np.trapz(amp_shape, t_drag)
amp_shape = amp_shape / area  # Normalize to unit area

# Sweep scaling factors
scales = np.linspace(0.5, 3.0, 20)
fidelities = []

print("\n📊 Sweeping amplitude scale...")
for i, scale in enumerate(scales):
    # Scale amplitude
    amp = amp_shape * scale * np.pi  # Target π-pulse
    
    # Simulate in rotating frame
    t_sim = np.linspace(0, 40, 500)
    amp_sim = np.interp(t_sim, t_drag, amp)
    
    coeff_x = amp_sim / 2  # No phase modulation for DRAG
    H_drive = [X, coeff_x]
    H = [H_rot, H_drive]
    
    result = qt.mesolve(H, psi0, t_sim, [], [], options={'nsteps': 10000})
    fid = qt.fidelity(result.states[-1], psi_target)
    fidelities.append(fid)
    
    if i % 5 == 0:
        print(f"  Scale {scale:.2f}: {fid*100:.2f}%")

# Find optimal scale
opt_scale = scales[np.argmax(fidelities)]
opt_fid = max(fidelities)

print(f"\n✅ Optimal scale: {opt_scale:.2f} -> Fidelity: {opt_fid*100:.2f}%")

# Plot results
plt.figure(figsize=(10, 6))
plt.plot(scales, np.array(fidelities)*100, 'b-o', linewidth=2)
plt.axvline(x=opt_scale, color='r', linestyle='--', label=f'Optimal: {opt_scale:.2f}')
plt.axhline(y=99, color='g', linestyle='--', alpha=0.5, label='99% target')
plt.xlabel('Amplitude Scale Factor')
plt.ylabel('Gate Fidelity (%)')
plt.title('DRAG Pulse Amplitude Optimization')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('results/figures/amplitude_optimization.png', dpi=300)
print("\n✅ Plot saved")

# Save optimal pulse
opt_amp = amp_shape * opt_scale * np.pi
opt_df = pd.DataFrame({
    'time_ns': t_drag,
    'amplitude': opt_amp,
    'phase_rad': np.zeros_like(t_drag)
})
opt_df.to_csv('results/pulses/drag_optimized.csv', index=False)
print("✅ Optimized DRAG pulse saved")


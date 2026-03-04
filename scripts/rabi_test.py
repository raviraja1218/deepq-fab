#!/usr/bin/env python
"""
Simple Rabi oscillation test to verify QuTiP is working
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

print("="*60)
print("RABI OSCILLATION TEST")
print("="*60)

GHz_to_angular = 2 * np.pi

# Simple qubit
omega_q = 5.0 * GHz_to_angular  # 5 GHz
Omega = 0.1 * GHz_to_angular     # 0.1 GHz drive

print(f"\n📊 Parameters:")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz")
print(f"  Drive amplitude: {Omega/GHz_to_angular:.2f} GHz")
print(f"  π-pulse time: {np.pi/Omega:.2f} ns")

# Hamiltonians
H0 = (omega_q/2) * qt.sigmaz()
H1 = Omega * qt.sigmax()

H = [H0, H1]

# Initial state
psi0 = qt.basis(2, 0)

# Time evolution
tlist = np.linspace(0, 50, 500)  # 50 ns

options = {'nsteps': 10000}
result = qt.mesolve(H, psi0, tlist, [], [qt.sigmaz(), qt.sigmax()], options=options)

sz = result.expect[0]
sx = result.expect[1]

# Calculate population in |1⟩
pop1 = [(1 - sz[i])/2 for i in range(len(tlist))]

print(f"\n📊 Results:")
print(f"  Max |1⟩ population: {max(pop1)*100:.2f}%")
print(f"  Min |1⟩ population: {min(pop1)*100:.2f}%")

# Plot
plt.figure(figsize=(10, 6))
plt.plot(tlist, pop1, 'b-', linewidth=2, label='|1⟩ population')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50%')
plt.axhline(y=1.0, color='g', linestyle='--', alpha=0.5, label='100%')
plt.xlabel('Time (ns)', fontsize=12)
plt.ylabel('Population', fontsize=12)
plt.title(f'Rabi Oscillation (Max: {max(pop1)*100:.1f}%)', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('results/figures/rabi_test.png', dpi=300)
plt.savefig('results/figures/rabi_test.pdf')
print("\n✅ Plot saved to results/figures/rabi_test.png")

if max(pop1) > 0.99:
    print("\n✅ SUCCESS! Rabi oscillation working perfectly!")
elif max(pop1) > 0.5:
    print("\n⚠️ Partial oscillation detected - check drive amplitude")
else:
    print("\n❌ No Rabi oscillation - QuTiP may not be working correctly")


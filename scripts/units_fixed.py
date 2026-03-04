#!/usr/bin/env python
"""
QuTiP test with CORRECT units (angular frequency)
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

print("="*60)
print("QuTiP TEST WITH CORRECT UNITS")
print("="*60)
print(f"QuTiP version: {qt.__version__}")

# CORRECT UNIT CONVERSION:
# In QuTiP, frequency is in angular units (rad/ns)
# 1 GHz = 2π rad/ns
# 1 MHz = 0.002π rad/ns

GHz_to_angular = 2 * np.pi  # 1 GHz = 2π rad/ns

print(f"\n📊 Unit conversion:")
print(f"  1 GHz = {GHz_to_angular:.3f} rad/ns")

# Test 1: Rabi oscillation with correct units
print("\n📊 Test: Rabi oscillation with correct units")

# Qubit frequency: 5 GHz = 31.4 rad/ns
omega_q = 5.0 * GHz_to_angular
# Drive amplitude: 0.1 GHz = 0.628 rad/ns (Rabi frequency)
Omega = 0.1 * GHz_to_angular

print(f"  Qubit frequency: {omega_q:.3f} rad/ns")
print(f"  Rabi frequency: {Omega:.3f} rad/ns")
print(f"  π-pulse time: {np.pi/Omega:.3f} ns")

# Simple qubit
H0 = (omega_q/2) * qt.sigmaz()  # Note: sigmaz()/2 gives proper splitting
H1 = Omega * qt.sigmax()

H = [H0, H1]  # Total Hamiltonian

psi0 = qt.basis(2, 0)
tlist = np.linspace(0, 100, 1000)  # 100 ns

options = {'nsteps': 10000}
result = qt.mesolve(H, psi0, tlist, [], [qt.sigmaz(), qt.sigmax()], options=options)

sz = result.expect[0]
sx = result.expect[1]

print(f"\n  Results:")
print(f"  ⟨σz⟩ final: {sz[-1]:.3f}")
print(f"  ⟨σx⟩ final: {sx[-1]:.3f}")
print(f"  Min ⟨σz⟩: {np.min(sz):.3f}")
print(f"  Max ⟨σx⟩: {np.max(sx):.3f}")

# Check if we got Rabi oscillations
if np.min(sz) < -0.9 and np.max(sx) > 0.9:
    print("\n  ✅ SUCCESS! Rabi oscillations working!")
    rabi_period = 2*np.pi/Omega
    print(f"  Expected Rabi period: {rabi_period:.1f} ns")
    
    # Count zero crossings to verify period
    zero_crossings = np.where(np.diff(np.signbit(sx)))[0]
    if len(zero_crossings) > 0:
        measured_period = 2 * tlist[zero_crossings[1]] - tlist[zero_crossings[0]]
        print(f"  Measured period: {measured_period:.1f} ns")
else:
    print("\n  ❌ Still not working. Let's plot to see what's happening.")

# Plot results
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

ax1.plot(tlist, sz, 'b-', label='⟨σz⟩', linewidth=2)
ax1.set_xlabel('Time (ns)')
ax1.set_ylabel('⟨σz⟩')
ax1.set_title('Rabi Oscillations')
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(tlist, sx, 'r-', label='⟨σx⟩', linewidth=2)
ax2.set_xlabel('Time (ns)')
ax2.set_ylabel('⟨σx⟩')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('results/figures/rabi_test.png', dpi=300)
print("\n✅ Plot saved to results/figures/rabi_test.png")

# Test 2: Now try with the transmon (but simpler)
print("\n" + "="*60)
print("Testing transmon with correct units")
print("="*60)

levels = 3  # Start with just 3 levels
a = qt.destroy(levels)
n = a.dag() * a

# Transmon Hamiltonian with correct units
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular  # -300 MHz anharmonicity

H_sys = omega_q * n + (alpha/2) * n * (n - 1)

print(f"\nTransmon energy levels (GHz):")
evals = H_sys.eigenenergies()
for i, e in enumerate(evals):
    print(f"  |{i}⟩: {e/GHz_to_angular:.3f} GHz")
    if i > 0:
        print(f"    ω_{i-1}{i}: {(e - evals[i-1])/GHz_to_angular:.3f} GHz")

# Drive operator
drive_op = a + a.dag()

# Constant drive at qubit frequency
drive_amp = 0.05 * GHz_to_angular  # 50 MHz drive

print(f"\nDrive amplitude: {drive_amp/GHz_to_angular:.3f} GHz")
print(f"π-pulse time: {np.pi/drive_amp:.1f} ns")

H_drive = [drive_op, drive_amp]  # Constant drive
H = [H_sys, H_drive]

psi0 = qt.basis(levels, 0)
tlist = np.linspace(0, 200, 2000)  # Longer time to see oscillations

result = qt.mesolve(H, psi0, tlist, [], [], options=options)

# Populations
pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]

print(f"\nFinal populations:")
print(f"  |0⟩: {pop0[-1]:.3f}")
print(f"  |1⟩: {pop1[-1]:.3f}")
print(f"  |2⟩: {pop2[-1]:.3f}")

if pop1[-1] > 0.9:
    print("\n✅ Transmon works! We can now do X-gates.")
elif np.max(pop1) > 0.5:
    print("\n⚠️ Partial oscillation detected, but not full π-pulse.")
else:
    print("\n❌ Transmon still not working.")

# Plot transmon
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(tlist, pop0, 'g-', label='|0⟩', linewidth=2)
ax.plot(tlist, pop1, 'b-', label='|1⟩', linewidth=2)
ax.plot(tlist, pop2, 'r-', label='|2⟩', linewidth=2)
ax.set_xlabel('Time (ns)')
ax.set_ylabel('Population')
ax.set_title('Transmon Dynamics with Constant Drive')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/figures/transmon_test.png', dpi=300)
print("\n✅ Transmon plot saved")


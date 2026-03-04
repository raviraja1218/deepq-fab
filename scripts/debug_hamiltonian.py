#!/usr/bin/env python
"""
Debug the Hamiltonian and drive coupling
"""

import numpy as np
import qutip as qt

print("="*60)
print("HAMILTONIAN DEBUG")
print("="*60)

levels = 5
omega_q = 2*np.pi*5.0
alpha = 2*np.pi*(-0.3)

a = qt.destroy(levels)
n = a.dag() * a

# System Hamiltonian
H_sys = omega_q * n + (alpha/2) * n * (n - 1)

print(f"\n📊 System Hamiltonian eigenvalues (GHz):")
evals = H_sys.eigenenergies()
for i, e in enumerate(evals):
    print(f"  |{i}⟩ energy: {e/(2*np.pi):.3f} GHz")
    if i > 0:
        print(f"    ω_{i-1}{i}: {(e - evals[i-1])/(2*np.pi):.3f} GHz")

# Drive operator
drive_op = a + a.dag()

print(f"\n📊 Drive operator matrix elements <i|(a + a.dag())|j>:")
drive_matrix = drive_op.full()
for i in range(levels):
    for j in range(levels):
        if abs(drive_matrix[i,j]) > 1e-6:
            print(f"  <{i}|(a+a†)|{j}> = {drive_matrix[i,j]:.3f}")

# Check if drive can cause transitions
print(f"\n📊 Transition rates (proportional to |<i|drive|j>|²):")
for i in range(levels):
    for j in range(i+1, levels):
        rate = abs(drive_matrix[i,j])**2
        if rate > 1e-6:
            print(f"  |{i}⟩ → |{j}⟩: {rate:.3f}")

# Simulate a simple constant drive to see if it works
print(f"\n📊 Testing constant drive at resonance...")

# Constant drive at qubit frequency
tlist = np.linspace(0, 40, 1000)
drive_const = 0.188 * np.ones_like(tlist)  # Same amplitude as DRAG

H = [H_sys, [drive_op, drive_const]]
psi0 = qt.basis(levels, 0)

options = {'nsteps': 10000}
result = qt.mesolve(H, psi0, tlist, [], [], options=options)

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]

print(f"  Final P0 = {pop0[-1]:.3f}")
print(f"  Final P1 = {pop1[-1]:.3f}")

if pop1[-1] > 0.9:
    print("\n✅ Constant drive works! Problem is in pulse shape.")
else:
    print("\n❌ Constant drive doesn't work. Problem is fundamental.")


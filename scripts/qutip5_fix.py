#!/usr/bin/env python
"""
Correct QuTiP 5.x time-dependent Hamiltonian syntax
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

print("="*60)
print("QuTiP 5.x TIME-DEPENDENT HAMILTONIAN TEST")
print("="*60)

# System parameters
levels = 5
omega_q = 2*np.pi*5.0
alpha = 2*np.pi*(-0.3)

# Operators
a = qt.destroy(levels)
n = a.dag() * a

# System Hamiltonian
H_sys = omega_q * n + (alpha/2) * n * (n - 1)

# Drive operator
drive_op = a + a.dag()

# Initial and target states
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

# Time points
tlist = np.linspace(0, 40, 1000)

# METHOD 1: Constant drive using list format
print("\n📊 Method 1: Constant drive using list format")
drive_const = 0.188  # Constant amplitude

# In QuTiP 5.x, time-dependent Hamiltonian is specified as:
# [H_sys, [drive_op, drive_func]] or [H_sys, [drive_op, drive_array]]
H1 = [H_sys, [drive_op, drive_const]]

options = {'nsteps': 10000}
result1 = qt.mesolve(H1, psi0, tlist, [], [], options=options)

pop0_1 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result1.states]
pop1_1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result1.states]

print(f"  Final P0 = {pop0_1[-1]:.3f}")
print(f"  Final P1 = {pop1_1[-1]:.3f}")

# METHOD 2: Constant drive using function
print("\n📊 Method 2: Constant drive using function")

def drive_func(t, args):
    return 0.188

H2 = [H_sys, [drive_op, drive_func]]

result2 = qt.mesolve(H2, psi0, tlist, [], [], options=options)

pop0_2 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result2.states]
pop1_2 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result2.states]

print(f"  Final P0 = {pop0_2[-1]:.3f}")
print(f"  Final P1 = {pop1_2[-1]:.3f}")

# METHOD 3: Time-dependent array
print("\n📊 Method 3: Time-dependent array")
drive_array = 0.188 * np.ones_like(tlist)

H3 = [H_sys, [drive_op, drive_array]]

result3 = qt.mesolve(H3, psi0, tlist, [], [], options=options)

pop0_3 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result3.states]
pop1_3 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result3.states]

print(f"  Final P0 = {pop0_3[-1]:.3f}")
print(f"  Final P1 = {pop1_3[-1]:.3f}")

# METHOD 4: Using string format (old style, still works?)
print("\n📊 Method 4: String format")
H4 = [H_sys, [drive_op, '0.188']]

result4 = qt.mesolve(H4, psi0, tlist, [], [], options=options)

pop0_4 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result4.states]
pop1_4 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result4.states]

print(f"  Final P0 = {pop0_4[-1]:.3f}")
print(f"  Final P1 = {pop1_4[-1]:.3f}")

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0,0].plot(tlist, pop0_1, 'g-', label='|0⟩')
axes[0,0].plot(tlist, pop1_1, 'b-', label='|1⟩')
axes[0,0].set_title('Method 1: Constant value')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Population')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(tlist, pop0_2, 'g-', label='|0⟩')
axes[0,1].plot(tlist, pop1_2, 'b-', label='|1⟩')
axes[0,1].set_title('Method 2: Function')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Population')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(tlist, pop0_3, 'g-', label='|0⟩')
axes[1,0].plot(tlist, pop1_3, 'b-', label='|1⟩')
axes[1,0].set_title('Method 3: Array')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Population')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(tlist, pop0_4, 'g-', label='|0⟩')
axes[1,1].plot(tlist, pop1_4, 'b-', label='|1⟩')
axes[1,1].set_title('Method 4: String')
axes[1,1].set_xlabel('Time (ns)')
axes[1,1].set_ylabel('Population')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/qutip5_test.png', dpi=300)
print("\n✅ Test plot saved")

# Find which method works
working_methods = []
if pop1_1[-1] > 0.9:
    working_methods.append("Method 1")
if pop1_2[-1] > 0.9:
    working_methods.append("Method 2")
if pop1_3[-1] > 0.9:
    working_methods.append("Method 3")
if pop1_4[-1] > 0.9:
    working_methods.append("Method 4")

print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
if working_methods:
    print(f"✅ Working methods: {', '.join(working_methods)}")
    print("\nUse this syntax in your simulation!")
else:
    print("❌ No methods work. Check QuTiP installation/version.")
    print(f"QuTiP version: {qt.__version__}")


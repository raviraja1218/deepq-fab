#!/usr/bin/env python
"""
Test with resonant drive (drive frequency = qubit frequency)
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

print("="*60)
print("RESONANT DRIVE TEST")
print("="*60)

GHz_to_angular = 2 * np.pi
print(f"\n📊 Unit conversion: 1 GHz = {GHz_to_angular:.3f} rad/ns")

# Parameters
omega_q = 5.0 * GHz_to_angular  # Qubit frequency (rad/ns)
Omega = 0.1 * GHz_to_angular     # Drive amplitude (rad/ns)
omega_d = omega_q                 # Resonant drive

print(f"\n📊 Parameters:")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz = {omega_q:.2f} rad/ns")
print(f"  Drive amplitude: {Omega/GHz_to_angular:.2f} GHz = {Omega:.2f} rad/ns")
print(f"  Drive frequency: {omega_d/GHz_to_angular:.2f} GHz (resonant)")
print(f"  π-pulse time: {np.pi/Omega:.2f} ns")

# METHOD 1: Use rotating wave approximation (RWA) - simplest
print("\n📊 Method 1: Rotating Wave Approximation")
print("-"*40)

# In RWA, the Hamiltonian in the rotating frame is simply:
# H_RWA = (Δ/2) σz + (Ω/2) σx  where Δ = ω_q - ω_d
# For resonant drive, Δ = 0, so H_RWA = (Ω/2) σx

H_rwa = (Omega/2) * qt.sigmax()

psi0 = qt.basis(2, 0)
tlist = np.linspace(0, 50, 1000)  # 50 ns

result_rwa = qt.mesolve(H_rwa, psi0, tlist, [], [qt.sigmaz(), qt.sigmax()])

sz_rwa = result_rwa.expect[0]
sx_rwa = result_rwa.expect[1]

print(f"  Results:")
print(f"    ⟨σz⟩ final: {sz_rwa[-1]:.3f}")
print(f"    Min ⟨σz⟩: {np.min(sz_rwa):.3f}")
print(f"    Max ⟨σx⟩: {np.max(sx_rwa):.3f}")

if np.min(sz_rwa) < -0.9:
    print("  ✅ RWA works! Full inversion achieved.")
else:
    print("  ❌ RWA failed.")

# METHOD 2: Full Hamiltonian with time-dependent drive
print("\n📊 Method 2: Full Hamiltonian with time-dependent drive")
print("-"*40)

# H = (ω_q/2) σz + Ω cos(ω_d t) σx
# Note: In QuTiP, we need to specify the time-dependence

H0 = (omega_q/2) * qt.sigmaz()

def drive_coeff(t, args):
    return Omega * np.cos(omega_d * t)

H1 = [qt.sigmax(), drive_coeff]

H_full = [H0, H1]

result_full = qt.mesolve(H_full, psi0, tlist, [], [qt.sigmaz(), qt.sigmax()])

sz_full = result_full.expect[0]
sx_full = result_full.expect[1]

print(f"  Results:")
print(f"    ⟨σz⟩ final: {sz_full[-1]:.3f}")
print(f"    Min ⟨σz⟩: {np.min(sz_full):.3f}")
print(f"    Max ⟨σx⟩: {np.max(sx_full):.3f}")

if np.min(sz_full) < -0.9:
    print("  ✅ Full Hamiltonian works!")
else:
    print("  ❌ Full Hamiltonian failed.")

# METHOD 3: Use the interaction picture via transformation
print("\n📊 Method 3: Transformed Hamiltonian")
print("-"*40)

# Transform to rotating frame: H_rot = U H U† + i U̇ U†
# For resonant drive, this gives H_rot = (Ω/2) σx
# But we need to apply the transformation to the initial state

def U_rot(t):
    return (-1j * (omega_d/2) * t * qt.sigmaz()).expm()

# Initial state in rotating frame
psi0_rot = U_rot(0) * psi0

# Evolve with RWA Hamiltonian
result_rot = qt.mesolve(H_rwa, psi0_rot, tlist, [], [])

# Transform back to lab frame at final time
psi_final_lab = U_rot(tlist[-1]).dag() * result_rot.states[-1]
fid = qt.fidelity(psi_final_lab, qt.basis(2, 1))

print(f"  Final fidelity with |1⟩: {fid:.3f}")

if fid > 0.99:
    print("  ✅ Transformation method works!")

# Plot comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0,0].plot(tlist, sz_rwa, 'b-', label='⟨σz⟩', linewidth=2)
axes[0,0].plot(tlist, sx_rwa, 'r-', label='⟨σx⟩', linewidth=2)
axes[0,0].set_title('RWA Hamiltonian')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('Expectation')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(tlist, sz_full, 'b-', label='⟨σz⟩', linewidth=2)
axes[0,1].plot(tlist, sx_full, 'r-', label='⟨σx⟩', linewidth=2)
axes[0,1].set_title('Full Hamiltonian')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('Expectation')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Population in |1⟩ for transmon with resonant drive
print("\n" + "="*60)
print("Testing transmon with resonant drive")
print("="*60)

levels = 3
a = qt.destroy(levels)
n = a.dag() * a

# Transmon Hamiltonian
H_sys = omega_q * n + ((-0.3 * GHz_to_angular)/2) * n * (n - 1)

# Drive operator
drive_op = a + a.dag()

# Resonant drive at qubit frequency
def transmon_drive(t, args):
    return Omega * np.cos(omega_q * t)

H_transmon = [H_sys, [drive_op, transmon_drive]]

psi0 = qt.basis(levels, 0)
tlist = np.linspace(0, 100, 2000)

result = qt.mesolve(H_transmon, psi0, tlist, [], [], options={'nsteps': 10000})

pop0 = [qt.expect(qt.fock_dm(levels, 0), s) for s in result.states]
pop1 = [qt.expect(qt.fock_dm(levels, 1), s) for s in result.states]
pop2 = [qt.expect(qt.fock_dm(levels, 2), s) for s in result.states]

print(f"\nFinal populations:")
print(f"  |0⟩: {pop0[-1]:.3f}")
print(f"  |1⟩: {pop1[-1]:.3f}")
print(f"  |2⟩: {pop2[-1]:.3f}")
print(f"  Max |1⟩: {np.max(pop1):.3f}")

if np.max(pop1) > 0.9:
    print("\n✅ Transmon with resonant drive works!")
else:
    print("\n❌ Transmon still not working.")

axes[1,0].plot(tlist, pop0, 'g-', label='|0⟩', linewidth=2)
axes[1,0].plot(tlist, pop1, 'b-', label='|1⟩', linewidth=2)
axes[1,0].plot(tlist, pop2, 'r-', label='|2⟩', linewidth=2)
axes[1,0].set_title('Transmon with Resonant Drive')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('Population')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Hide empty subplot
axes[1,1].axis('off')

plt.tight_layout()
plt.savefig('results/figures/resonant_drive_test.png', dpi=300)
print("\n✅ Plot saved")


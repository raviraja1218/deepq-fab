#!/usr/bin/env python
"""
Alternative Rabi oscillation test with different syntax
"""

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

print("="*60)
print("ALTERNATIVE RABI OSCILLATION TEST")
print("="*60)

GHz_to_angular = 2 * np.pi

# Parameters
omega_q = 5.0 * GHz_to_angular
Omega = 0.1 * GHz_to_angular

print(f"\n📊 Parameters:")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz")
print(f"  Drive amplitude: {Omega/GHz_to_angular:.2f} GHz")

# Method 1: Using list format with constant drive
print("\n📊 Method 1: List format with constant drive")
H0 = (omega_q/2) * qt.sigmaz()
H1 = Omega * qt.sigmax()
H = [H0, H1]

psi0 = qt.basis(2, 0)
tlist = np.linspace(0, 50, 500)

result1 = qt.mesolve(H, psi0, tlist, [], [qt.sigmaz()])
sz1 = result1.expect[0]
pop1_1 = [(1 - sz1[i])/2 for i in range(len(tlist))]
print(f"  Max |1⟩: {max(pop1_1)*100:.2f}%")

# Method 2: Using string format
print("\n📊 Method 2: String format")
H_str = f"{omega_q/2} * sigmaz() + {Omega} * sigmax()"
print(f"  Hamiltonian string: {H_str}")

# Method 3: Using function
print("\n📊 Method 3: Function format")
def H_func(t, args):
    return (omega_q/2) * qt.sigmaz() + Omega * np.cos(omega_q * t) * qt.sigmax()

tlist2 = np.linspace(0, 50, 500)
result3 = qt.mesolve(H_func, psi0, tlist2, [], [qt.sigmaz()])
sz3 = result3.expect[0]
pop1_3 = [(1 - sz3[i])/2 for i in range(len(tlist2))]
print(f"  Max |1⟩: {max(pop1_3)*100:.2f}%")

# Method 4: Using rotating frame
print("\n📊 Method 4: Rotating frame")
H_rot = (Omega/2) * qt.sigmax()
result4 = qt.mesolve(H_rot, psi0, tlist, [], [qt.sigmaz()])
sz4 = result4.expect[0]
pop1_4 = [(1 - sz4[i])/2 for i in range(len(tlist))]
print(f"  Max |1⟩: {max(pop1_4)*100:.2f}%")

# Plot all methods
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0,0].plot(tlist, pop1_1, 'b-')
axes[0,0].set_title(f'Method 1 (Max: {max(pop1_1)*100:.1f}%)')
axes[0,0].set_xlabel('Time (ns)')
axes[0,0].set_ylabel('|1⟩ Population')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(tlist2, pop1_3, 'r-')
axes[0,1].set_title(f'Method 3 (Max: {max(pop1_3)*100:.1f}%)')
axes[0,1].set_xlabel('Time (ns)')
axes[0,1].set_ylabel('|1⟩ Population')
axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(tlist, pop1_4, 'g-')
axes[1,0].set_title(f'Method 4 (Max: {max(pop1_4)*100:.1f}%)')
axes[1,0].set_xlabel('Time (ns)')
axes[1,0].set_ylabel('|1⟩ Population')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].axis('off')

plt.tight_layout()
plt.savefig('results/figures/rabi_test_alt.png', dpi=300)
print("\n✅ Plot saved")

# Check if any method works
max_fid = max(max(pop1_1), max(pop1_3), max(pop1_4))
if max_fid > 0.99:
    print(f"\n✅ SUCCESS! Method achieves {max_fid*100:.1f}%")
elif max_fid > 0.5:
    print(f"\n⚠️ Partial success: {max_fid*100:.1f}%")
else:
    print("\n❌ All methods failed - QuTiP installation may be broken")


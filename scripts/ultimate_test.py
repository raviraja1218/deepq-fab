#!/usr/bin/env python
"""
Ultra-simple QuTiP test - just check if anything works
"""

import numpy as np
import qutip as qt

print("="*60)
print("ULTIMATE QuTiP TEST")
print("="*60)
print(f"QuTiP version: {qt.__version__}")

# Test 1: Can we create states?
print("\n📊 Test 1: State creation")
try:
    psi0 = qt.basis(2, 0)
    psi1 = qt.basis(2, 1)
    print(f"  ✅ States created: |0⟩ and |1⟩")
    print(f"  <0|1> = {psi0.dag() * psi1}")
except Exception as e:
    print(f"  ❌ Failed: {e}")

# Test 2: Simple Hamiltonian evolution
print("\n📊 Test 2: Simple Hamiltonian evolution")
try:
    H = 2*np.pi*5.0 * qt.sigmaz()/2  # Simple qubit Hamiltonian
    tlist = np.linspace(0, 10, 100)
    psi0 = qt.basis(2, 0)
    
    result = qt.mesolve(H, psi0, tlist, [], [])
    print(f"  ✅ Evolution completed")
    print(f"  Final state fidelity with |0⟩: {qt.fidelity(result.states[-1], psi0):.3f}")
except Exception as e:
    print(f"  ❌ Failed: {e}")

# Test 3: Rabi oscillation with constant drive
print("\n📊 Test 3: Rabi oscillation")
try:
    # Simple qubit
    H0 = 2*np.pi*5.0 * qt.sigmaz()/2
    H1 = 2*np.pi*0.1 * qt.sigmax()  # Constant drive
    
    H = [H0, H1]  # Total Hamiltonian
    
    psi0 = qt.basis(2, 0)
    tlist = np.linspace(0, 100, 1000)
    
    result = qt.mesolve(H, psi0, tlist, [], [qt.sigmaz(), qt.sigmax()])
    
    # Should see oscillations
    sz = result.expect[0]
    sx = result.expect[1]
    
    print(f"  ✅ Evolution completed")
    print(f"  ⟨σz⟩ final: {sz[-1]:.3f}")
    print(f"  ⟨σx⟩ final: {sx[-1]:.3f}")
    print(f"  Max ⟨σx⟩: {np.max(sx):.3f}")
    
    if np.max(np.abs(sx)) > 0.5:
        print("  ✅ Rabi oscillations detected!")
    else:
        print("  ❌ No Rabi oscillations")
        
except Exception as e:
    print(f"  ❌ Failed: {e}")

# Test 4: Try with different solver
print("\n📊 Test 4: Using sesolve instead of mesolve")
try:
    H = 2*np.pi*5.0 * qt.sigmaz()/2 + 2*np.pi*0.1 * qt.sigmax()
    psi0 = qt.basis(2, 0)
    tlist = np.linspace(0, 100, 1000)
    
    result = qt.sesolve(H, psi0, tlist, [qt.sigmaz(), qt.sigmax()])
    
    sz = result.expect[0]
    print(f"  ✅ sesolve worked")
    print(f"  ⟨σz⟩ final: {sz[-1]:.3f}")
    print(f"  Min ⟨σz⟩: {np.min(sz):.3f}")
    
    if np.min(sz) < -0.5:
        print("  ✅ Full inversion detected!")
    else:
        print("  ❌ No inversion")
        
except Exception as e:
    print(f"  ❌ Failed: {e}")

print("\n" + "="*60)
print("If all tests fail, QuTiP installation is broken.")
print("Try: conda install -c conda-forge qutip=5.2.3 --force-reinstall")
print("="*60)

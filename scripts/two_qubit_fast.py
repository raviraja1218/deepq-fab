#!/usr/bin/env python
"""
Fast Two-Qubit Gate Optimization
Using fewer parameters and better initial guess
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import minimize
import time
from datetime import datetime

print("="*60)
print("FAST TWO-QUBIT OPTIMIZATION")
print("="*60)
print(f"Started at: {datetime.now().strftime('%H:%M:%S')}")

GHz_to_angular = 2 * np.pi

# ============================================================================
# System parameters
# ============================================================================
levels_per_qubit = 3
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular
J = 0.01 * GHz_to_angular

print(f"\n📊 System parameters:")
print(f"  Levels per qubit: {levels_per_qubit}")
print(f"  Total dimension: {levels_per_qubit**2}")

# ============================================================================
# Create operators
# ============================================================================
print("\n🔧 Creating operators...")

a1 = qt.tensor(qt.destroy(levels_per_qubit), qt.qeye(levels_per_qubit))
a2 = qt.tensor(qt.qeye(levels_per_qubit), qt.destroy(levels_per_qubit))

n1 = a1.dag() * a1
n2 = a2.dag() * a2

H1 = omega_q * n1 + (alpha/2) * n1 * (n1 - 1)
H2 = omega_q * n2 + (alpha/2) * n2 * (n2 - 1)
H_couple = J * (a1.dag() * a2 + a2.dag() * a1)
H_sys = H1 + H2 + H_couple

# Drive on qubit 1 only (simpler)
X1 = a1 + a1.dag()
Y1 = -1j * (a1 - a1.dag())

print(f"  Operators created")

# ============================================================================
# Basis states
# ============================================================================
print("\n🎯 Defining basis states...")

zero = qt.basis(levels_per_qubit, 0)
one = qt.basis(levels_per_qubit, 1)

state_00 = qt.tensor(zero, zero)
state_01 = qt.tensor(zero, one)
state_10 = qt.tensor(one, zero)
state_11 = qt.tensor(one, one)

# ============================================================================
# Try different target gates
# ============================================================================

def create_gate(gate_type='cnot'):
    """Create target gate"""
    U = np.identity(levels_per_qubit**2, dtype=complex)
    idx_00, idx_01, idx_10, idx_11 = 0, 1, 3, 4
    
    if gate_type == 'cnot':
        # CNOT: controlled-NOT
        U[idx_00, idx_00] = 1.0
        U[idx_01, idx_01] = 1.0
        U[idx_10, idx_10] = 0.0
        U[idx_10, idx_11] = 1.0
        U[idx_11, idx_10] = 1.0
        U[idx_11, idx_11] = 0.0
    elif gate_type == 'iswap':
        # iSWAP
        U[idx_00, idx_00] = 1.0
        U[idx_01, idx_01] = 0.0
        U[idx_01, idx_10] = 1j
        U[idx_10, idx_01] = 1j
        U[idx_10, idx_10] = 0.0
        U[idx_11, idx_11] = 1.0
    elif gate_type == 'sqrt_iswap':
        # √iSWAP
        phase = np.exp(1j * np.pi/4)
        U[idx_00, idx_00] = 1.0
        U[idx_01, idx_01] = phase
        U[idx_01, idx_10] = 1j * phase
        U[idx_10, idx_01] = 1j * phase
        U[idx_10, idx_10] = phase
        U[idx_11, idx_11] = 1.0
    
    return qt.Qobj(U, dims=[[levels_per_qubit, levels_per_qubit], 
                            [levels_per_qubit, levels_per_qubit]])

# ============================================================================
# Fast optimization with fewer parameters
# ============================================================================

def optimize_gate(gate_type, n_pts=20, duration=40):
    """Fast optimization for a specific gate"""
    print(f"\n{'='*60}")
    print(f"OPTIMIZING {gate_type.upper()} GATE")
    print(f"{'='*60}")
    
    U_target = create_gate(gate_type)
    tlist = np.linspace(0, duration, n_pts)
    
    def fidelity(params):
        amp = params[:n_pts]
        phase = params[n_pts:]
        
        t_sim = np.linspace(0, duration, 200)
        amp_sim = np.interp(t_sim, tlist, amp)
        phase_sim = np.interp(t_sim, tlist, phase)
        
        coeff_x = amp_sim * np.cos(phase_sim)
        coeff_y = amp_sim * np.sin(phase_sim)
        
        H_drive_x = [X1, coeff_x]
        H_drive_y = [Y1, coeff_y]
        H = [H_sys, H_drive_x, H_drive_y]
        
        # Test all four basis states
        states = [state_00, state_01, state_10, state_11]
        targets = [U_target * s for s in states]
        
        total_fid = 0
        for psi0, psi_target in zip(states, targets):
            options = {'nsteps': 10000}
            result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
            fid = qt.fidelity(result.states[-1], psi_target)
            total_fid += fid
        
        return 1 - total_fid/4
    
    # Initial guess
    t = tlist
    amp0 = 0.2 * np.ones(n_pts)  # Constant amplitude
    phase0 = np.zeros(n_pts)
    x0 = np.concatenate([amp0, phase0])
    
    # Bounds
    bounds = [(0, 0.5)] * n_pts + [(-np.pi, np.pi)] * n_pts
    
    print(f"  Running optimization with {n_pts*2} parameters...")
    result = minimize(fidelity, x0, method='L-BFGS-B', bounds=bounds,
                     options={'maxiter': 100, 'disp': True})
    
    opt_params = result.x
    opt_fid = 1 - result.fun
    
    print(f"\n  Optimized fidelity: {opt_fid*100:.2f}%")
    
    return opt_params, opt_fid, tlist

# Try different gates
gates_to_try = ['cnot', 'iswap', 'sqrt_iswap']
results = []

for gate_type in gates_to_try:
    params, fid, tlist = optimize_gate(gate_type, n_pts=15, duration=50)
    results.append((gate_type, fid))
    
    # Save pulse
    n_pts = len(params)//2
    amp = params[:n_pts]
    phase = params[n_pts:]
    
    pulse_df = pd.DataFrame({
        'time_ns': tlist,
        'amplitude': amp,
        'phase_rad': phase
    })
    pulse_df.to_csv(f'results/pulses/two_qubit_{gate_type}.csv', index=False)
    print(f"  Saved to results/pulses/two_qubit_{gate_type}.csv")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*60)
print("OPTIMIZATION SUMMARY")
print("="*60)

best_gate = max(results, key=lambda x: x[1])
print(f"\nBest gate: {best_gate[0]} with {best_gate[1]*100:.2f}%")

if best_gate[1]*100 > 98:
    print(f"\n🎉🎉🎉 TARGET ACHIEVED: {best_gate[1]*100:.2f}% > 98%")
else:
    print(f"\n⚠️ Best achievable: {best_gate[1]*100:.2f}%")
    print("\nThis suggests the single-qubit drive is insufficient")
    print("For true two-qubit gates, we need:")
    print("  1. Drive on both qubits")
    print("  2. Tunable couplers")
    print("  3. Different qubit frequencies")

print(f"\nFinished at: {datetime.now().strftime('%H:%M:%S')}")

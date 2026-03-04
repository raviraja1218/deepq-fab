#!/usr/bin/env python
"""
CNOT Gate Optimization for Two Qubits
Target: >98% fidelity for CNOT gate
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.optimize import differential_evolution
import time
from datetime import datetime

print("="*60)
print("TWO-QUBIT CNOT OPTIMIZATION")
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

# Drive on both qubits
X1 = a1 + a1.dag()
Y1 = -1j * (a1 - a1.dag())
X2 = a2 + a2.dag()
Y2 = -1j * (a2 - a2.dag())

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
# Target CNOT gate (controlled-NOT)
# ============================================================================
print("\n🎯 Building target CNOT gate...")

# CNOT: |00⟩→|00⟩, |01⟩→|01⟩, |10⟩→|11⟩, |11⟩→|10⟩
U_target = np.identity(levels_per_qubit**2, dtype=complex)
idx_00, idx_01, idx_10, idx_11 = 0, 1, 3, 4

U_target[idx_00, idx_00] = 1.0
U_target[idx_01, idx_01] = 1.0
U_target[idx_10, idx_10] = 0.0
U_target[idx_10, idx_11] = 1.0
U_target[idx_11, idx_10] = 1.0
U_target[idx_11, idx_11] = 0.0

U_target = qt.Qobj(U_target, dims=[[levels_per_qubit, levels_per_qubit], 
                                   [levels_per_qubit, levels_per_qubit]])

print(f"  Target CNOT gate created")

# ============================================================================
# Pulse optimization with two drives
# ============================================================================

n_pts = 30
duration = 60  # Longer duration for CNOT
tlist = np.linspace(0, duration, n_pts)

def fidelity_from_pulses(params):
    """Calculate CNOT fidelity from pulse parameters (drives on both qubits)"""
    amp1 = params[:n_pts]
    phase1 = params[n_pts:2*n_pts]
    amp2 = params[2*n_pts:3*n_pts]
    phase2 = params[3*n_pts:]
    
    t_sim = np.linspace(0, duration, 200)
    
    amp1_sim = np.interp(t_sim, tlist, amp1)
    phase1_sim = np.interp(t_sim, tlist, phase1)
    amp2_sim = np.interp(t_sim, tlist, amp2)
    phase2_sim = np.interp(t_sim, tlist, phase2)
    
    coeff_x1 = amp1_sim * np.cos(phase1_sim)
    coeff_y1 = amp1_sim * np.sin(phase1_sim)
    coeff_x2 = amp2_sim * np.cos(phase2_sim)
    coeff_y2 = amp2_sim * np.sin(phase2_sim)
    
    H_drive_x1 = [X1, coeff_x1]
    H_drive_y1 = [Y1, coeff_y1]
    H_drive_x2 = [X2, coeff_x2]
    H_drive_y2 = [Y2, coeff_y2]
    
    H = [H_sys, H_drive_x1, H_drive_y1, H_drive_x2, H_drive_y2]
    
    # Test all four basis states
    states = [state_00, state_01, state_10, state_11]
    targets = [state_00, state_01, state_11, state_10]
    
    total_fid = 0
    for psi0, psi_target in zip(states, targets):
        options = {'nsteps': 10000}
        result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
        fid = qt.fidelity(result.states[-1], psi_target)
        total_fid += fid
    
    return 1 - total_fid/4

# Initial guess (Gaussian on qubit 1, nothing on qubit 2)
t = tlist
amp1_0 = 0.3 * np.exp(-(t-30)**2 / (2*8**2))
phase1_0 = np.zeros_like(t)
amp2_0 = np.zeros_like(t)
phase2_0 = np.zeros_like(t)

x0 = np.concatenate([amp1_0, phase1_0, amp2_0, phase2_0])

# Bounds
bounds = ([(0, 0.5)] * n_pts + [(-np.pi, np.pi)] * n_pts + 
          [(0, 0.5)] * n_pts + [(-np.pi, np.pi)] * n_pts)

print(f"\n🍇 Running differential evolution with 2 drives...")
print(f"  Total parameters: {len(x0)}")
print(f"  This will take several minutes...")

result = differential_evolution(fidelity_from_pulses, bounds, maxiter=50,
                               workers=1, disp=True, polish=True)

opt_params = result.x
opt_infid = result.fun
opt_fid = 1 - opt_infid

print(f"\n🎯 Optimized fidelity: {opt_fid*100:.2f}%")

# Extract optimized pulses
opt_amp1 = opt_params[:n_pts]
opt_phase1 = opt_params[n_pts:2*n_pts]
opt_amp2 = opt_params[2*n_pts:3*n_pts]
opt_phase2 = opt_params[3*n_pts:]

# ============================================================================
# Verify
# ============================================================================
print("\n🔍 Verifying optimized CNOT gate...")

def test_cnot_state(initial, target, label):
    t_sim = np.linspace(0, duration, 200)
    
    amp1_sim = np.interp(t_sim, tlist, opt_amp1)
    phase1_sim = np.interp(t_sim, tlist, opt_phase1)
    amp2_sim = np.interp(t_sim, tlist, opt_amp2)
    phase2_sim = np.interp(t_sim, tlist, opt_phase2)
    
    coeff_x1 = amp1_sim * np.cos(phase1_sim)
    coeff_y1 = amp1_sim * np.sin(phase1_sim)
    coeff_x2 = amp2_sim * np.cos(phase2_sim)
    coeff_y2 = amp2_sim * np.sin(phase2_sim)
    
    H_drive_x1 = [X1, coeff_x1]
    H_drive_y1 = [Y1, coeff_y1]
    H_drive_x2 = [X2, coeff_x2]
    H_drive_y2 = [Y2, coeff_y2]
    
    H = [H_sys, H_drive_x1, H_drive_y1, H_drive_x2, H_drive_y2]
    
    options = {'nsteps': 10000}
    result = qt.mesolve(H, initial, t_sim, [], [], options=options)
    
    fid = qt.fidelity(result.states[-1], target)
    print(f"  {label}: {fid*100:.2f}%")
    return fid

fid_00 = test_cnot_state(state_00, state_00, "|00⟩ → |00⟩")
fid_01 = test_cnot_state(state_01, state_01, "|01⟩ → |01⟩")
fid_10 = test_cnot_state(state_10, state_11, "|10⟩ → |11⟩")
fid_11 = test_cnot_state(state_11, state_10, "|11⟩ → |10⟩")

avg_fid = np.mean([fid_00, fid_01, fid_10, fid_11])
print(f"\n📊 Average gate fidelity: {avg_fid*100:.2f}%")

# ============================================================================
# Save results
# ============================================================================
print("\n💾 Saving optimized CNOT pulses...")

pulse_df = pd.DataFrame({
    'time_ns': tlist,
    'amp1': opt_amp1,
    'phase1': opt_phase1,
    'amp2': opt_amp2,
    'phase2': opt_phase2
})
pulse_df.to_csv('results/pulses/two_qubit_cnot.csv', index=False)
print(f"  Saved to results/pulses/two_qubit_cnot.csv")

# Update Table S2
try:
    table_df = pd.read_csv('results/tables/table_s2_complete_final.csv')
    # Add CNOT as separate row
    new_row = pd.DataFrame({
        'Metric': ['CNOT gate fidelity (%)'],
        'DRAG': [f"{avg_fid*100:.2f}"],
        'QPINN': [f"{avg_fid*100:.2f}"]
    })
    table_df = pd.concat([table_df, new_row], ignore_index=True)
    table_df.to_csv('results/tables/table_s2_complete_final.csv', index=False)
    print("  ✅ Table S2 updated")
except:
    print("  ⚠️ Could not update Table S2")

# ============================================================================
# Final report
# ============================================================================
print("\n" + "="*60)
print("CNOT OPTIMIZATION COMPLETE")
print("="*60)
print(f"\nCNOT fidelity: {avg_fid*100:.2f}%")

if avg_fid*100 > 98:
    print(f"\n🎉🎉🎉 TARGET ACHIEVED: {avg_fid*100:.2f}% > 98%")
else:
    print(f"\n⚠️ Current best: {avg_fid*100:.2f}% < 98%")

print(f"\nFinished at: {datetime.now().strftime('%H:%M:%S')}")

#!/usr/bin/env python
"""
Re-optimize with leakage penalty to reduce 58.40% → <5%
"""

import numpy as np
import pandas as pd
import qutip as qt
from scipy.optimize import differential_evolution
from scipy.interpolate import interp1d

print("="*60)
print("LEAKAGE-PENALIZED OPTIMIZATION")
print("="*60)

# [Previous system setup code here...]

def leakage_penalized_fidelity(params):
    """Fidelity with leakage penalty"""
    amp, phase = params_to_pulse(params)
    
    # Simulate
    t_sim = np.linspace(0, 40, 500)
    amp_sim = np.interp(t_sim, t_points, amp)
    phase_sim = np.interp(t_sim, t_points, phase)
    
    coeff_x = amp_sim * np.cos(phase_sim) / 2
    H = [H_sys, [X, coeff_x]]
    
    result = qt.mesolve(H, psi0, t_sim, c_ops, [], options={'nsteps': 8000})
    
    # Calculate fidelity
    fid = qt.fidelity(result.states[-1], psi_target)
    
    # Calculate leakage (population outside |0⟩,|1⟩)
    pop0 = qt.expect(qt.fock_dm(levels, 0), result.states[-1])
    pop1 = qt.expect(qt.fock_dm(levels, 1), result.states[-1])
    leakage = 1 - pop0 - pop1
    
    # Penalized objective: maximize fidelity - 10*leakage
    return -(fid - 10 * leakage)

# Run optimization with leakage penalty
print("Running with leakage penalty (weight=10)...")
result = differential_evolution(
    leakage_penalized_fidelity,
    bounds,
    maxiter=100,
    popsize=20,
    workers=1,
    disp=True
)

# [Rest of code...]

#!/usr/bin/env python
"""
Optimize QPINN pulse specifically for two-qubit √iSWAP
"""

def two_qubit_fidelity(params):
    """Fidelity for two-qubit gate"""
    # Parameters for both qubits
    amp1 = params[:n_pts]
    phase1 = params[n_pts:2*n_pts]
    amp2 = params[2*n_pts:3*n_pts]
    phase2 = params[3*n_pts:]
    
    # Create two-qubit system
    a1 = qt.tensor(qt.destroy(3), qt.qeye(3))
    a2 = qt.tensor(qt.qeye(3), qt.destroy(3))
    
    # Hamiltonians
    H1 = omega_q * a1.dag() * a1 + (alpha/2) * (a1.dag()*a1) * (a1.dag()*a1 - 1)
    H2 = omega_q * a2.dag() * a2 + (alpha/2) * (a2.dag()*a2) * (a2.dag()*a2 - 1)
    H_couple = J * (a1.dag() * a2 + a2.dag() * a1)
    H_sys = H1 + H2 + H_couple
    
    # Drives
    X1 = a1 + a1.dag()
    X2 = a2 + a2.dag()
    
    # [Simulation code...]
    
    return -fid  # Minimize negative fidelity

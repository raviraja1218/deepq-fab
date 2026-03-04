#!/usr/bin/env python
"""
Optimize for robustness under noise (fix Monte Carlo drop)
"""

def robust_fidelity(params):
    """Average fidelity over multiple noise realizations"""
    amp, phase = params_to_pulse(params)
    
    fidelities = []
    # Run 5 Monte Carlo trajectories during optimization
    for seed in range(5):
        np.random.seed(seed)
        # Slightly vary noise rates
        gamma_1_noisy = gamma_1 * (1 + 0.1 * np.random.randn())
        gamma_phi_noisy = gamma_phi * (1 + 0.1 * np.random.randn())
        c_ops_noisy = [
            np.sqrt(max(gamma_1_noisy, 0)) * a,
            np.sqrt(2 * max(gamma_phi_noisy, 0)) * n
        ]
        
        # Simulate
        t_sim = np.linspace(0, 40, 300)
        amp_sim = np.interp(t_sim, t_points, amp)
        phase_sim = np.interp(t_sim, t_points, phase)
        
        coeff_x = amp_sim * np.cos(phase_sim) / 2
        H = [H_sys, [X, coeff_x]]
        
        result = qt.mesolve(H, psi0, t_sim, c_ops_noisy, [], 
                           options={'nsteps': 5000})
        
        fid = qt.fidelity(result.states[-1], psi_target)
        fidelities.append(fid)
    
    return -np.mean(fidelities)  # Maximize average fidelity

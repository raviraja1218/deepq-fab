#!/usr/bin/env python
"""
Complete Hilbert space scaling study with memory tracking
"""

import psutil
import os

def memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024**3  # GB

results = []
for levels in [3, 5, 7, 10, 12, 15, 20]:
    mem_before = memory_usage()
    start = time.time()
    
    # Create system
    a = qt.destroy(levels)
    H = omega_q * a.dag() * a + (alpha/2) * (a.dag()*a) * (a.dag()*a - 1)
    
    # Simulate
    t_sim = np.linspace(0, 40, 500)
    result = qt.mesolve(H, psi0, t_sim, [], [], options={'nsteps': 5000})
    
    mem_after = memory_usage()
    sim_time = time.time() - start
    
    results.append({
        'levels': levels,
        'time': sim_time,
        'memory': mem_after - mem_before,
        'fidelity': qt.fidelity(result.states[-1], psi_target)
    })
    
    print(f"Levels {levels}: {sim_time:.2f}s, {mem_after-mem_before:.3f}GB")

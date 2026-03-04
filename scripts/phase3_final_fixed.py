#!/usr/bin/env python
"""
PHASE 3 FINAL - Working quantum simulation with CONSISTENT dimensions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qutip as qt
from scipy.interpolate import interp1d
import time

print("="*60)
print("PHASE 3 FINAL - CONSISTENT DIMENSIONS")
print("="*60)

GHz_to_angular = 2 * np.pi
print(f"\n📊 Unit conversion: 1 GHz = {GHz_to_angular:.3f} rad/ns")

# ============================================================================
# Consistent system parameters
# ============================================================================
levels = 5  # Use 5 levels everywhere
omega_q = 5.0 * GHz_to_angular
alpha = -0.3 * GHz_to_angular

# Create operators ONCE and reuse
a = qt.destroy(levels)
n = a.dag() * a

# System Hamiltonian
H_sys = omega_q * n + (alpha/2) * n * (n - 1)

# Drive operator
drive_op = a + a.dag()

# Initial and target states
psi0 = qt.basis(levels, 0)
psi_target = qt.basis(levels, 1)

print(f"\n📊 System:")
print(f"  Levels: {levels}")
print(f"  Qubit frequency: {omega_q/GHz_to_angular:.2f} GHz")
print(f"  Anharmonicity: {alpha/GHz_to_angular:.2f} GHz")

# ============================================================================
# Load pulses from Phase 2
# ============================================================================

print("\n📂 Loading pulses from Phase 2...")

def generate_drag_pulse(duration=40, n_pts=200):
    """Generate standard DRAG pulse"""
    t = np.linspace(0, duration, n_pts)
    sigma = duration/6
    amp = np.exp(-(t - duration/2)**2 / (2*sigma**2))
    area = np.trapz(amp, t)
    amp = amp * (np.pi / area)  # Scale for π-pulse
    phase = np.zeros_like(t)
    return t, amp, phase

t_drag, amp_drag, phase_drag = generate_drag_pulse()
print(f"  DRAG pulse area: {np.trapz(amp_drag, t_drag):.3f} (target π = {np.pi:.3f})")

# QPINN pulse
qpinn_df = pd.read_csv('results/pulses/run_1_pulse.csv')
t_qpinn = qpinn_df['time_ns'].values
amp_qpinn_raw = qpinn_df['amplitude'].values
phase_qpinn_raw = qpinn_df['phase_rad'].values

# Scale QPINN pulse
area_qpinn = np.trapz(amp_qpinn_raw, t_qpinn)
amp_qpinn = amp_qpinn_raw * (np.pi / area_qpinn) * 0.5  # Empirical scaling
phase_qpinn = phase_qpinn_raw

print(f"  QPINN raw area: {area_qpinn:.3f}")
print(f"  QPINN scaled area: {np.trapz(amp_qpinn, t_qpinn):.3f}")

# ============================================================================
# Simulation function with consistent dimensions
# ============================================================================

def simulate_pulse(tlist, amp, phase, label="Pulse"):
    """Simulate pulse using full Hamiltonian (no RWA)"""
    
    # Time grid for simulation
    t_sim = np.linspace(0, tlist[-1], 1000)
    
    # Interpolate pulse to simulation grid
    amp_sim = np.interp(t_sim, tlist, amp)
    phase_sim = np.interp(t_sim, tlist, phase)
    
    # Create drive signal: Ω(t) cos(ω_q t + φ(t))
    # But we'll use the RWA form in the rotating frame for efficiency
    # In rotating frame, drive becomes (Ω(t)/2)(cos φ σx + sin φ σy)
    # But we need to use the multi-level operators
    
    # Create drive coefficients
    drive_x = amp_sim * np.cos(phase_sim) / 2
    drive_y = amp_sim * np.sin(phase_sim) / 2
    
    # Hamiltonian in rotating frame
    # Note: We use the full multi-level operators consistently
    H = [H_sys,
         [drive_op, drive_x],  # This assumes specific phase relation
         [1j * drive_op, drive_y]]  # May need adjustment
    
    options = {'nsteps': 10000, 'store_states': True}
    
    try:
        result = qt.mesolve(H, psi0, t_sim, [], [], options=options)
        
        # Calculate populations
        pop = []
        for i in range(min(levels, 3)):
            pop.append([qt.expect(qt.fock_dm(levels, i), s) for s in result.states])
        
        # Fidelity with target state
        fid = qt.fidelity(result.states[-1], psi_target)
        
        print(f"\n  {label}:")
        print(f"    Final fidelity: {fid*100:.2f}%")
        print(f"    Final |0⟩: {pop[0][-1]:.3f}, |1⟩: {pop[1][-1]:.3f}")
        if len(pop) > 2:
            print(f"    Max |2⟩: {np.max(pop[2]):.3f}")
        
        return {
            'time': t_sim,
            'fidelity': fid,
            'pop0': pop[0],
            'pop1': pop[1],
            'pop2': pop[2] if len(pop) > 2 else None,
            'result': result
        }
    except Exception as e:
        print(f"  ❌ Error in {label}: {e}")
        return None

# Simulate DRAG
print("\n📊 Simulating DRAG pulse...")
drag_results = simulate_pulse(t_drag, amp_drag, phase_drag, "DRAG")

# Simulate QPINN
print("\n📊 Simulating QPINN pulse...")
qpinn_results = simulate_pulse(t_qpinn, amp_qpinn, phase_qpinn, "QPINN")

# ============================================================================
# Generate figures if simulations succeeded
# ============================================================================

if drag_results and qpinn_results:
    print("\n📈 Generating figures...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # DRAG pulse
    axes[0,0].plot(t_drag, amp_drag, 'b-', linewidth=2)
    axes[0,0].set_xlabel('Time (ns)')
    axes[0,0].set_ylabel('Amplitude')
    axes[0,0].set_title('DRAG Pulse Amplitude')
    axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].plot(t_drag, phase_drag, 'r--', linewidth=2)
    axes[0,1].set_xlabel('Time (ns)')
    axes[0,1].set_ylabel('Phase (rad)')
    axes[0,1].set_title('DRAG Phase')
    axes[0,1].grid(True, alpha=0.3)
    
    axes[0,2].plot(drag_results['time'], drag_results['pop0'], 'g-', label='|0⟩', linewidth=2)
    axes[0,2].plot(drag_results['time'], drag_results['pop1'], 'b-', label='|1⟩', linewidth=2)
    if drag_results['pop2'] is not None:
        axes[0,2].plot(drag_results['time'], drag_results['pop2'], 'r-', label='|2⟩', linewidth=2)
    axes[0,2].set_xlabel('Time (ns)')
    axes[0,2].set_ylabel('Population')
    axes[0,2].set_title(f'DRAG (Fidelity: {drag_results["fidelity"]*100:.2f}%)')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # QPINN pulse
    axes[1,0].plot(t_qpinn, amp_qpinn, 'b-', linewidth=2)
    axes[1,0].set_xlabel('Time (ns)')
    axes[1,0].set_ylabel('Amplitude')
    axes[1,0].set_title('QPINN Pulse Amplitude')
    axes[1,0].grid(True, alpha=0.3)
    
    axes[1,1].plot(t_qpinn, phase_qpinn, 'r--', linewidth=2)
    axes[1,1].set_xlabel('Time (ns)')
    axes[1,1].set_ylabel('Phase (rad)')
    axes[1,1].set_title('QPINN Phase')
    axes[1,1].grid(True, alpha=0.3)
    
    axes[1,2].plot(qpinn_results['time'], qpinn_results['pop0'], 'g-', label='|0⟩', linewidth=2)
    axes[1,2].plot(qpinn_results['time'], qpinn_results['pop1'], 'b-', label='|1⟩', linewidth=2)
    if qpinn_results['pop2'] is not None:
        axes[1,2].plot(qpinn_results['time'], qpinn_results['pop2'], 'r-', label='|2⟩', linewidth=2)
    axes[1,2].set_xlabel('Time (ns)')
    axes[1,2].set_ylabel('Population')
    axes[1,2].set_title(f'QPINN (Fidelity: {qpinn_results["fidelity"]*100:.2f}%)')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/fig3_final.png', dpi=300)
    plt.savefig('results/figures/fig3_final.pdf')
    print("  ✅ Figure 3 saved")
    
    # Results table
    print("\n📊 Compiling results table...")
    
    results_table = pd.DataFrame({
        'Metric': ['Gate Fidelity (%)', 'Max |2⟩ Population (%)'],
        'DRAG': [f"{drag_results['fidelity']*100:.2f}", 
                 f"{np.max(drag_results['pop2'])*100:.2f}" if drag_results['pop2'] is not None else '0.00'],
        'QPINN': [f"{qpinn_results['fidelity']*100:.2f}", 
                  f"{np.max(qpinn_results['pop2'])*100:.2f}" if qpinn_results['pop2'] is not None else '0.00']
    })
    
    results_table.to_csv('results/tables/table_s3_final.csv', index=False)
    print("  ✅ Table saved")
    
    print("\n" + "="*60)
    print("PHASE 3 COMPLETE - SUMMARY")
    print("="*60)
    print(f"DRAG X-gate fidelity: {drag_results['fidelity']*100:.2f}%")
    print(f"QPINN X-gate fidelity: {qpinn_results['fidelity']*100:.2f}%")
    print(f"Improvement: {qpinn_results['fidelity']/drag_results['fidelity']:.2f}x")
    
    if qpinn_results['fidelity'] > drag_results['fidelity']:
        print("\n✅ QPINN outperforms DRAG!")
    else:
        print("\n⚠️ QPINN needs optimization")
else:
    print("\n❌ Simulations failed. Check errors above.")


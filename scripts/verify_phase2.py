#!/usr/bin/env python
"""
Phase 2 Completion Verification Script
Checks all required artifacts are generated
"""

import os
from pathlib import Path

def check_file(path, description):
    exists = Path(path).exists()
    size = Path(path).stat().st_size if exists else 0
    status = "✅" if exists else "❌"
    print(f"{status} {description}: {path} ({size/1024:.1f} KB)" if exists else f"{status} {description}: {path}")
    return exists

def main():
    print("\n" + "="*60)
    print("PHASE 2 COMPLETION VERIFICATION")
    print("="*60)
    
    # Check directories
    print("\n📁 DIRECTORIES:")
    dirs = [
        "results/models",
        "results/pulses",
        "results/figures",
        "logs/training",
        "config"
    ]
    for d in dirs:
        if Path(d).exists():
            print(f"✅ {d}/")
        else:
            print(f"❌ {d}/")
    
    # Check model files
    print("\n🤖 MODEL FILES:")
    model_files = [
        "results/models/qpinn_optimal_weights.pt",
        "results/models/qpinn_best.pt",
        "results/models/training_history.json",
        "results/models/hyperparameters.json",
        "results/models/test_results.json"
    ]
    model_exists = [check_file(f, "Model") for f in model_files]
    
    # Check pulse files
    print("\n⚡ PULSE FILES:")
    pulse_files = [
        "results/pulses/optimal_pulse_I_Q.csv",
        "results/pulses/drag_pulse_I_Q.csv",
        "results/pulses/run_1_pulse.csv",
        "results/pulses/run_2_pulse.csv",
        "results/pulses/run_3_pulse.csv",
        "results/pulses/run_4_pulse.csv"
    ]
    pulse_exists = [check_file(f, "Pulse") for f in pulse_files]
    
    # Check figure files
    print("\n📊 FIGURE FILES:")
    figure_files = [
        "results/figures/fig2a_loss_curves.png",
        "results/figures/fig2a_loss_curves.pdf",
        "results/figures/fig2c_pulse_shape.png",
        "results/figures/fig2c_pulse_shape.pdf"
    ]
    figure_exists = [check_file(f, "Figure") for f in figure_files]
    
    # Check config
    print("\n⚙️ CONFIG FILES:")
    check_file("config/training_config.yaml", "Config")
    
    # Summary
    print("\n" + "="*60)
    print("PHASE 2 COMPLETION SUMMARY")
    print("="*60)
    
    all_checks = model_exists + pulse_exists + figure_exists
    passed = sum(all_checks)
    total = len(all_checks)
    
    print(f"\n📊 Files checked: {total}")
    print(f"✅ Files present: {passed}")
    print(f"❌ Files missing: {total - passed}")
    
    if passed == total:
        print("\n🎉 PHASE 2 COMPLETE! All artifacts generated successfully.")
        print("\nNext step: Phase 3 - Quantum Simulation with QuTiP")
    else:
        print(f"\n⚠️  Phase 2 incomplete. {total - passed} files missing.")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Extract optimal pulses from trained QPINN
Using qpinn_target_achieved.pt (loss 0.0112)
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import yaml

from src.qpinn.siren_network import QPINN_SIREN
from src.qpinn.data_pipeline import JosephsonDataset

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    print("="*60)
    print("EXTRACTING OPTIMAL PULSES FROM FINAL MODEL")
    print("="*60)
    
    # Load config
    config = load_config('config/training_config.yaml')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model - USING THE SUCCESSFUL MODEL
    model_path = 'results/models/qpinn_target_achieved.pt'
    print(f"\n📂 Loading model from {model_path}")
    
    model = QPINN_SIREN(
        input_dim=5,
        hidden_dim=512,
        num_layers=4,
        output_dim=160,
        omega_0=30.0
    ).to(device)
    
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint if isinstance(checkpoint, dict) else checkpoint)
    model.eval()
    
    # Load dataset to get features for each run
    dataset = JosephsonDataset(
        'results/processed_data/phase2_training_data.h5',
        'results/processed_data/critical_currents_classified.csv'
    )
    
    # Time points for pulse (80 points over 100ns)
    time_ns = np.linspace(0, 100, 80)
    
    # Generate DRAG pulse for comparison
    drag_amplitude = np.exp(-(time_ns - 50)**2 / (2 * 10**2))
    drag_phase = np.zeros_like(time_ns)
    
    # Save DRAG pulse
    drag_df = pd.DataFrame({
        'time_ns': time_ns,
        'amplitude': drag_amplitude,
        'phase_rad': drag_phase
    })
    drag_df.to_csv('results/pulses/drag_pulse_I_Q.csv', index=False)
    print(f"✅ DRAG pulse saved to results/pulses/drag_pulse_I_Q.csv")
    
    # Generate QPINN pulses for each run
    all_pulses = []
    
    print(f"\n🎯 Generating pulses for {len(dataset)} runs...")
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        features = sample['features'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            amplitude, phase = model.get_pulse_parameters(features)
        
        # Convert to numpy
        amp_np = amplitude.cpu().numpy().flatten()
        phase_np = phase.cpu().numpy().flatten()
        
        # Create DataFrame for this run
        pulse_df = pd.DataFrame({
            'time_ns': time_ns,
            'amplitude': amp_np,
            'phase_rad': phase_np
        })
        
        # Save individual run pulse
        run_id = sample['metadata'].replace('run_', '')
        filename = f'results/pulses/run_{run_id}_pulse.csv'
        pulse_df.to_csv(filename, index=False)
        print(f"  ✅ Run {run_id}: pulse saved (loss: {sample['target_ic']:.4f} A)")
        
        # Add to list for combined file
        pulse_df['run_id'] = run_id
        pulse_df['junction_type'] = sample['junction_type']
        all_pulses.append(pulse_df)
    
    # Save combined file
    combined_df = pd.concat(all_pulses, ignore_index=True)
    combined_df.to_csv('results/pulses/optimal_pulse_I_Q.csv', index=False)
    print(f"\n✅ Combined pulses saved to results/pulses/optimal_pulse_I_Q.csv")
    
    # Plot pulses for Figure 2c
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: DRAG pulse
    ax = axes[0, 0]
    ax.plot(time_ns, drag_amplitude, 'b-', linewidth=2, label='Amplitude')
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Amplitude')
    ax.set_title('DRAG Pulse (Standard)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 2: QPINN pulse (Run 1 - Josephson)
    ax = axes[0, 1]
    run1_pulse = all_pulses[0]
    ax.plot(run1_pulse['time_ns'], run1_pulse['amplitude'], 'r-', linewidth=2, label='Amplitude')
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'QPINN Pulse - Run 1 (Josephson) - Loss: 0.0112')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 3: Phase comparison
    ax = axes[1, 0]
    ax.plot(time_ns, drag_phase, 'b--', linewidth=2, label='DRAG')
    ax.plot(run1_pulse['time_ns'], run1_pulse['phase_rad'], 'r-', linewidth=2, label='QPINN')
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Phase (rad)')
    ax.set_title('Phase Modulation Comparison')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 4: All Josephson pulses
    ax = axes[1, 1]
    for pulse in all_pulses[:4]:
        run_id = pulse['run_id'].iloc[0]
        ax.plot(pulse['time_ns'], pulse['amplitude'], linewidth=1.5, label=f'Run {run_id}')
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Amplitude')
    ax.set_title('All Josephson Junction Pulses')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('results/figures/fig2c_pulse_shape.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/figures/fig2c_pulse_shape.pdf', bbox_inches='tight')
    print(f"\n✅ Figure 2c saved to results/figures/fig2c_pulse_shape.png")
    
    # Summary statistics
    print("\n📊 PULSE STATISTICS")
    print("-"*40)
    print(f"Total pulses generated: {len(all_pulses)}")
    print(f"Josephson pulses: {sum(p['junction_type'].iloc[0]=='Josephson Junction' for p in all_pulses)}")
    print(f"Ohmic pulses: {sum(p['junction_type'].iloc[0]=='Ohmic/Normal' for p in all_pulses)}")
    
    amp_stats = combined_df.groupby('run_id')['amplitude'].agg(['mean', 'std', 'max'])
    print("\nAmplitude statistics by run:")
    print(amp_stats)

if __name__ == "__main__":
    main()

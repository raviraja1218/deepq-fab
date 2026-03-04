#!/bin/bash
# Phase 3 Numerical Values Verification Script - FIXED
# Checks all saved numbers are correct and match the report

echo "=================================================================================="
echo "PHASE 3 NUMERICAL VALUES VERIFICATION (FIXED)"
echo "=================================================================================="
echo ""

cd ~/projects/deepq-fab

# ------------------------------------------------------------------------------------
# SECTION 1: Check Pulse Files Exist
# ------------------------------------------------------------------------------------
echo "[1] PULSE FILE VERIFICATION"
echo "-----------------------------------------------------------------------------------"

pulse_files=(
    "results/pulses/drag_optimized.csv"
    "results/pulses/run_1_pulse.csv"
    "results/pulses/two_qubit_sqrt_iswap.csv"
    "results/pulses/two_qubit_optimized.csv"
    "results/pulses/two_qubit_cnot.csv"
    "results/pulses/two_qubit_iswap.csv"
)

for file in "${pulse_files[@]}"; do
    if [ -f "$file" ]; then
        SIZE=$(du -h "$file" | cut -f1)
        LINES=$(wc -l < "$file")
        echo "✅ $file ($SIZE, $LINES lines)"
    else
        echo "❌ $file MISSING"
    fi
done
echo ""

# ------------------------------------------------------------------------------------
# SECTION 2: Verify DRAG Optimized Pulse Values
# ------------------------------------------------------------------------------------
echo "[2] DRAG OPTIMIZED PULSE VALUES"
echo "-----------------------------------------------------------------------------------"

if [ -f "results/pulses/drag_optimized.csv" ]; then
    python3 << EOF
import pandas as pd
import numpy as np
df = pd.read_csv('results/pulses/drag_optimized.csv')
print(f"  DRAG pulse statistics:")
print(f"    Time range: {df['time_ns'].min():.1f} - {df['time_ns'].max():.1f} ns")
print(f"    Amplitude - Mean: {df['amplitude'].mean():.6f}, Std: {df['amplitude'].std():.6f}")
print(f"    Amplitude - Min: {df['amplitude'].min():.6f}, Max: {df['amplitude'].max():.6f}")
print(f"    Phase - Mean: {df['phase_rad'].mean():.6f}, Std: {df['phase_rad'].std():.6f}")
print(f"    Points: {len(df)}")

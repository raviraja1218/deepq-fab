#!/bin/bash
# Phase 2 Complete Validation Script - FIXED
# Checks all numerical values and files are correct and saved

echo "=================================================================================="
echo "PHASE 2 COMPLETE VALIDATION REPORT (FIXED)"
echo "=================================================================================="
echo ""

cd ~/projects/deepq-fab

# ------------------------------------------------------------------------------------
# SECTION 1: Check Model Files and Loss Values
# ------------------------------------------------------------------------------------
echo "[1] MODEL FILES & LOSS VALUES"
echo "-----------------------------------------------------------------------------------"

# Check final model exists
if [ -f "results/models/qpinn_target_achieved.pt" ]; then
    SIZE=$(du -h "results/models/qpinn_target_achieved.pt" | cut -f1)
    echo "✅ Final model: qpinn_target_achieved.pt ($SIZE)"
    
    # Check model size and type
    python3 << EOF
import torch
import sys
try:
    checkpoint = torch.load('results/models/qpinn_target_achieved.pt', map_location='cpu')
    if isinstance(checkpoint, dict):
        print(f"   Model type: State dict with {len(checkpoint)} keys")
        total_params = sum([v.numel() for v in checkpoint.values()])
        print(f"   Total parameters: {total_params:,}")
    else:
        print(f"   Model type: {type(checkpoint)}")
    print("   ✅ Model file loads correctly")
except Exception as e:
    print(f"   ❌ Error loading model: {e}")

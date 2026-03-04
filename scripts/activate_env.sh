#!/bin/bash
# Quick environment activation

echo "Activating deepq-fab environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate deepq-fab

echo "Environment active: $(which python)"
echo "GPU status:"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null

cd ~/projects/deepq-fab
echo "In project: $(pwd)"

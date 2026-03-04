#!/bin/bash
# Launch Phase 1: Data Extraction from QCoDeS database

echo "========================================="
echo "Phase 1: Data Extraction & Processing"
echo "========================================="

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate deepq-fab

cd ~/projects/deepq-fab

# Check if extraction notebook exists
if [ -f "notebooks/01b_qcodes_extraction.ipynb" ]; then
    echo "✅ Extraction notebook found"
    echo "Launching Jupyter..."
    echo ""
    echo "Run the notebook: 01b_qcodes_extraction.ipynb"
    echo ""
    jupyter notebook notebooks/01b_qcodes_extraction.ipynb
else
    echo "❌ Extraction notebook not found"
    echo "Creating it now..."
    
    # The notebook content was provided earlier
    echo "Please run the notebook creation command first"
fi

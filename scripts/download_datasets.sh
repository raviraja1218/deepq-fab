#!/bin/bash
# Script to download required datasets for DeepQ-Fab

echo "Downloading Josephson Junction AFM Datasets..."

# Navigate to dataset directory
cd ~/Research/Datasets/Quantum/JosephsonJunction_AFM

# Download AFM/EDX datasets (example DOIs - replace with actual from your research)
# Note: You'll need to find actual Zenodo records for Josephson junction AFM data

# Example download (replace with actual URLs from your literature review)
# wget https://zenodo.org/record/XXXXXX/files/dataset.h5

echo "Downloading QDataSet for validation..."
cd ~/Research/Datasets/Quantum/QDataSet

# Clone QDataSet repository
git clone https://github.com/eperrier/QDataSet.git .

echo "Datasets downloaded successfully!"

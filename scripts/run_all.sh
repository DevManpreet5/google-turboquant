#!/bin/bash
# Run complete TurboQuant protein benchmark pipeline

set -e  # Exit on error

echo "========================================="
echo "TurboQuant Protein Embedding Benchmark"
echo "========================================="

# Step 1: Download data
echo -e "\n[1/4] Downloading data..."
python scripts/01_download_data.py

# Step 2: Run TurboQuant
echo -e "\n[2/4] Running TurboQuant..."
python scripts/02_run_turboquant.py

# Step 3: Run baselines
echo -e "\n[3/4] Running baselines..."
python scripts/03_run_baselines.py

# Step 4: Compare results
echo -e "\n[4/4] Generating comparison..."
python scripts/04_compare.py

echo -e "\n✓ Complete! Check results/ directory"

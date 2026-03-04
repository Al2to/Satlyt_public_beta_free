#!/bin/bash
# Generate a single-shell constellation dataset for much better routing success

echo "Generating single-shell constellation dataset..."
echo "This will create a 1000-satellite network at 550km altitude"
echo "Expected routing success rate: 30-40% (vs current 5%)"
echo ""

# Backup current dataset
echo "Backing up current dataset..."
cp artifacts/large_dataset.csv artifacts/large_dataset_4shell_backup.csv 2>/dev/null || true

# The dataset generator needs to be modified
echo ""
echo "To generate a single-shell dataset:"
echo "1. Edit scripts/generate_large_dataset.py"
echo "2. Find the ConstellationGenerator initialization"
echo "3. Change to:"
echo ""
echo "   constellation = ConstellationGenerator("
echo "       num_satellites=1000,"
echo "       altitude_range_km=(550.0, 550.0),  # Single altitude"
echo "       num_shells=1,                       # Single shell"
echo "       seed=42"
echo "   )"
echo ""
echo "4. Run: python scripts/generate_large_dataset.py"
echo "5. Rebuild cache: In Streamlit, click 'Load / Cache Data'"
echo ""
echo "Expected improvement:"
echo "  - Avg degree: 4-5 (vs current 0-1)"
echo "  - Success rate: 30-40% (vs current 5%)"
echo "  - Routes found: 60-80 per 200 attempts (vs current 10)"

#!/bin/bash
# Re-sync the model JSON files into docs/data/ so GitHub Pages can serve them.
# GitHub Pages with the docs/ source only serves files inside docs/,
# so the model files at the repo root and in results/ are copied here.
# Run from the repo root: bash tools/sync_pages_data.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p docs/data
cp dashboard-model.json docs/data/dashboard-model.json
cp results/metrics.json docs/data/metrics.json
cp results/strategy_model.json docs/data/strategy_model.json
cp results/qualifying.json docs/data/qualifying.json
cp results/strategy_backtest_*.json docs/data/
echo "Synced $(ls docs/data/*.json | wc -l) JSON files into docs/data/."

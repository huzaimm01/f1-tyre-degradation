# docs/data

Copies of the model JSON files, synced from the repo so GitHub Pages can serve them.

GitHub Pages with the docs/ source only serves files inside docs/. The model files live at the repo root (dashboard-model.json) and in results/, so they are copied here. The frontend loads them by relative path (data/dashboard-model.json and so on).

Files here:
- dashboard-model.json: 69-race linear model (copy of the repo root file)
- metrics.json: training metrics (copy of results/metrics.json)
- strategy_model.json: per-race baselines, wear slopes, and compound offsets (copy of results/strategy_model.json)
- qualifying.json: qualifying pace offsets (copy of results/qualifying.json)
- strategy_backtest_*.json: strategy backtests (copies of results/strategy_backtest_*.json)

Re-sync after retraining with: bash tools/sync_pages_data.sh

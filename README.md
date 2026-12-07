[![tests](https://github.com/huzaimm01/f1-tyre-degradation/actions/workflows/ci.yml/badge.svg)](https://github.com/huzaimm01/f1-tyre-degradation/actions/workflows/ci.yml)

# F1 Tyre Degradation Model

How much slower does an F1 car get as its tyres wear? This project predicts lap time from tyre age and compound using real race data from [tif1](https://tif1.tracinginsights.com/) (timing data generated with FastF1 and published as static files, so no F1TV account is needed) and compares a small neural network against two simpler baselines.

**Stack:** Python, tif1, pandas, scikit-learn, TensorFlow/Keras, matplotlib, pytest.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m tyremodel --year 2024 --event Monza
python -m pytest
```

Options: `--drivers VER NOR` to use specific drivers, `--target raw` to predict raw lap time instead of the fuel-corrected one, `--seed N`, `--out DIR`. The first run downloads the race data from the tif1 CDN (cached locally by tif1, no account needed).

Results go to `results/`, which is committed so the plots show up on GitHub: `metrics.json`, `predicted_vs_actual.png`, and `degradation_by_compound.png`. Training also saves the fitted models there (`model_linear.pkl`, `model_nn.keras`, `model_mean.pkl`, `model_meta.json`) so they can be used for prediction.

## Train from CSVs

The model can learn from any race you have as a CSV, instead of (or as well as) downloading with tif1:

```bash
python -m tyremodel --csv data/2024-monza.csv --csv data/2024-japanese-grand-prix.csv
```

Each file is one race. Repeat `--csv` for more races; the model learns a baseline lap time and a wear slope per race, so one model can cover several circuits. `data/` has every Grand Prix from 2023–2025 (70 races). To train on all of them:

```bash
python -m tyremodel $(for f in data/*.csv; do echo "--csv $f"; done)
```

A CSV needs these columns:

| Column | What it is |
|---|---|
| Driver | Three-letter code, e.g. `VER` |
| LapNumber | Lap of the race, e.g. `14` |
| LapTime | Lap time, either a timedelta string (`0 days 00:01:21.123000`, as `laps.to_csv` writes it) or seconds as a number (`81.123`) |
| Stint | Stint number for that driver |
| Compound | `SOFT`, `MEDIUM`, or `HARD` |
| TyreLife | Age of the tyre in laps |
| PitInTime, PitOutTime | Optional; empty means the lap is not an in/out lap |
| TrackStatus | Optional; defaults to `1` (green flag) |
| IsAccurate | Optional; defaults to `True` |
| Race | Optional; names the race. Without it the file name is used, so `2024-suzuka.csv` becomes the race `2024-suzuka` |

A CSV exported from FastF1 or tif1 laps (`laps.to_csv("2024-monza.csv", index=False)`) already has all of these. Cleaning, fuel correction, and the stint split work exactly as they do for downloaded data. Fuel correction uses each race's own total lap count, and stints are kept separate per race.

## Predict

After training, ask a saved model for lap times at given tyre ages:

```bash
python -m tyremodel predict --model-dir results --model "Linear regression" \
    --race "2024 Monza" --compound MEDIUM --tyre-life 0 5 10 15 20
```

That prints the predicted fuel-corrected lap time at each tyre age. `--model` can also be `Neural network` or `Mean baseline`. The race must be one the model trained on. For a race it never saw there is no baseline lap time to predict from, so it refuses instead of guessing. Train on a CSV of that race first.

## Method

**Data.** Every lap of one race session (default: 2024 Italian Grand Prix), loaded with tif1 from FastF1-generated timing data.

**Cleaning.** A lap is kept only if all of these hold:
- It is not an in-lap or out-lap (no pit entry or exit time).
- Track status is `1` (green flag, no safety car or yellow).
- The data marks the lap as accurate.
- Lap time, compound, tyre age, and stint are present.
- The compound is soft, medium, or hard.

**Fuel correction.** Cars get faster as fuel burns off, which would hide tyre wear. The default target subtracts 0.03 s for each lap of fuel still to burn. That figure is an approximation and varies by circuit (`FUEL_SECONDS_PER_LAP` in `features.py`).

**Features.** Tyre age in laps and a one-hot compound. With `--target raw`, lap number is added so a model can learn fuel burn itself. With more than one race, a one-hot race column is added per race (tracks run very different base lap times) and each race gets its own tyre-age slope, since tracks wear tyres differently.

**Split.** 75/25 by stint, so every lap from a given driver's stint lands entirely in train or in test. Laps in a stint are strongly correlated, so a random split by row would leak information into the test set.

**Models.**
1. Mean baseline: always predicts the training average.
2. Linear regression.
3. Neural network: two hidden layers (32 and 16 units, ReLU), Adam, early stopping on a validation slice of the training laps.

All three are scored by mean absolute error (MAE) in seconds on the held-out stints.

## Results

Multi-year training, 2023–2025. 70 race CSVs in `data/` (77,720 laps); 69 races in training. 2024 São Paulo has no clean dry laps and is excluded. 46,841 train laps (2,411 stints) and 15,617 test laps (804 stints), split by stint. Fuel-corrected lap time. Values are from `results/metrics.json`.

| Model | MAE (s) |
|---|---|
| Mean baseline | 9.102 |
| Linear regression | 0.885 |
| Neural network | 2.113 |

Linear regression won again, and by more this time. The mean baseline is useless across 69 circuits: it predicts the global average lap time for every race, so it is off by seconds wherever the track is fast or slow. The neural network is worse than linear regression and unreliable on multi-year data. Its 2025 MAE is 4.327 s, worst 12.941 s at 2025 São Paulo, while linear regression is 0.916 s for 2025. Do not use the neural network for predictions.

Per-year linear regression MAE (mean of per-race MAE): 2023 0.981 s, 2024 0.971 s, 2025 0.916 s. Medians are lower (2023 0.786, 2024 0.899, 2025 0.696). A few bad races pull the mean up.

Best races (linear regression): 2025 Las Vegas 0.462 s, 2025 São Paulo 0.462 s, 2023 Monza 0.467 s. Worst: 2023 Dutch 3.004 s, 2025 British 2.827 s, 2025 Australian 2.378 s, 2024 Canadian 2.146 s, 2024 British 1.887 s. The worst five are all wet or mixed-condition races. The cleaning removes wet laps, but the dry laps that remain come from a drying track, so a single wear slope does not hold.

Per-compound degradation rates are noisy. MEDIUM and HARD average about +0.02 to +0.05 s/lap per year, but roughly a third of the per-race per-compound fits come out negative (tyres appearing to get faster with age), and the linear model's per-race wear slope is negative at 23 of 69 races. SOFT is the noisiest. Few clean SOFT laps in most races, so its fit is unstable. The pooled rate across all races is negative for all three compounds and meaningless: it mixes tracks with different base lap times. Use per-race rates only, and do not use a negative rate in a strategy simulation.

Comparison with the 2024 Monza-only model: linear regression was 0.600 s MAE on Monza alone. The multi-year 0.885 s covers 69 circuits including wet and mixed races, so it is not directly comparable. The multi-year model is the one that generalises. At Monza itself the multi-year model gives 0.467 s (2023), 0.929 s (2024), 0.615 s (2025).

Per-race baselines and wear slopes in a form a strategy layer can use are in `results/strategy_model.json` (and the full linear coefficients in `dashboard-model.json`).

![](results/predicted_vs_actual.png)

![](results/degradation_by_compound.png)

## Limitations

- Wet and mixed-condition races are the worst fits (2023 Dutch 3.004 s, 2025 British 2.827 s, 2025 Australian 2.378 s, 2024 Canadian 2.146 s, 2024 British 1.887 s). The cleaning removes wet laps, but the dry laps that remain come from a drying track with changing grip, so a single wear slope and a fixed fuel correction do not hold.
- The neural network is unreliable on multi-year data (2025 MAE 4.327 s, worst 12.941 s). Use linear regression.
- Per-compound degradation rates are noisy: about a third of per-race per-compound fits are negative, and the linear model's per-race wear slope is negative at 23 of 69 races. Negative rates are fit noise from short stints, mixed conditions, and traffic, not real tyre behaviour. Do not use a negative rate in a strategy simulation.
- The pooled degradation rate across all races is meaningless (it mixes tracks) and comes out negative for all three compounds. Use per-race rates only.
- Suzuka 2024 is still a bad fit (MAE 1.428 s, HARD -0.008, MEDIUM -0.0016, SOFT -0.4259 s/lap), but it is specific to 2024: 2023 Suzuka is fine (MAE 0.806 s, HARD +0.0927, MEDIUM +0.0595) and 2025 Suzuka is fine on MAE (0.834 s). So it is a 2024-Suzuka data issue, not a circuit issue. Something in the 2024 Suzuka data (or the fuel correction there) still needs investigating before its predictions are trusted.
- 2024 São Paulo has no clean dry laps (the whole race ran on intermediates and wets) and is not in training.
- Track evolution, weather, and traffic are not modelled.
- The fuel correction is a fixed estimate (0.03 s/lap), not measured per car or per circuit.
- Tyre age is the only wear signal. Driving style and car setup are ignored.
- The model has no team or driver input: same compound and tyre age gives the same prediction for every driver. This is the key gap for predicting a winner.
- The model predicts lap time, not tyre life. Tyre life (laps until a tyre is done) can only be derived from a degradation rate once you pick a threshold, e.g. laps until the car is 1 s/lap slower, and the rates show why that needs care.
- The linear model has one tyre-age slope per race shared across compounds, while the per-compound degradation rates are fitted separately. The two can disagree.
- The degradation plot is one panel per race (70 panels) and reads as a contact sheet at this scale.
- The model is trained on 2022-regulation cars (2023–2025). The 2026 regulations change the cars, so per-driver and per-team pace from this data will not transfer directly to 2027. The degradation shape may transfer better than absolute pace, but that is untested.

## Race predictions (2027 goal)

The longer goal is a model good enough to predict a 2027 race before it happens: lap by lap, when each driver will pit, to what compound, and who will likely win, then compare against the actual result.

What this model provides for that: per-race baseline lap times and wear slopes per compound, in `results/strategy_model.json` (and the full linear coefficients in `dashboard-model.json`).

What the prediction layer still needs:

- Per-driver pace offsets. This model has no driver term, so it cannot rank drivers. Derive offsets from qualifying times or recent race pace.
- Pit loss time per circuit (time lost by pitting versus staying out). Measurable from pit in/out laps in the data.
- Compound performance: pace offset between compounds when new, and the crossover where a fresh tyre beats an old one. The per-compound rates are noisy (see Limitations), so crossovers need care.
- A stint simulator: lap-by-lap total time = sum of predicted lap times + pit losses, for a given strategy (pit laps + compounds).
- A winner: the lowest simulated total time. Needs per-driver pace and a strategy for each driver.
- A strategy search: try 1-stop vs 2-stop, different compounds and pit laps, and pick the fastest per driver.

Data needed beyond the lap-time CSVs: pit stop durations, starting grid and starting compounds, per-driver pace (qualifying), 2026 season data to recalibrate under the new regulations, and safety car / VSC history for scenario modelling.

Honest assessment: a 0.885 s MAE is fine for degradation (it tells you how much slower tyres get) but it is too coarse on its own to call a pit window or a winner. A pit window is decided by differences of a few tenths of a second per lap over a stint, and the degradation slopes are noisy (a third are negative). The winner is decided by per-driver pace, which this model does not have. So the degradation model is a necessary component of the prediction layer, not a sufficient one. A realistic first version: given each driver's starting compound and a chosen strategy, predict total race time and rank the drivers. Choosing the optimal strategy, predicting the winner before knowing strategies, and handling safety cars, traffic, and weather all need more work.

## Tests

`pytest` covers the cleaning rules, fuel correction, feature construction, and the stint-level split, using small synthetic tables. CI runs it on every push.

## Layout

```
tyremodel/
  data.py       download laps with tif1, load/export race CSVs
  features.py   cleaning, fuel correction, features, split
  models.py     baseline, linear regression, neural network
  evaluate.py   MAE, degradation rates, plots
  persist.py    save/load trained models for prediction
  cli.py        training and prediction commands
data/           race CSVs: every Grand Prix 2023–2025 (70 files)
tests/          pytest tests for the data code
```

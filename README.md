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

Predict a race (pit stops, compounds, finishing order) with the strategy layer:

```bash
python -m tyremodel predict-race --race "2025 Monza" --backtest --leave-one-out
```

See "Race predictions" below for what it does and how it scored.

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

## Race predictions

`tyremodel/strategy.py` turns the linear model into a race prediction: for
each driver it searches 1-stop vs 2-stop strategies (pit laps and compounds),
simulates the race lap by lap, and ranks drivers by simulated total time.
Linear regression only. The neural network is never used here.

```bash
python -m tyremodel predict-race --race "2025 Monza"
python -m tyremodel predict-race --race "2024 Monza" --backtest --leave-one-out
python -m tyremodel predict-race --csv data/2025-monza.csv --backtest
```

`--race` takes a name from `results/strategy_model.json`; `--csv` takes a laps
CSV instead. The command prints a wet-race warning when the race is wet or
mixed, and an in-sample note whenever the model trained on that race.

**Prediction formula.** The strategy model gives, per race, a baseline
(fuel-corrected lap time for a MEDIUM tyre at age 0), a wear slope, and a
compound offset per compound. I verified these reproduce the fitted linear
model exactly (baseline = intercept + race coefficient, zero mismatches
across all 69 races):

```
corrected_s = baseline + compound_offset[compound] + tyre_age * wear_slope + driver_offset
raw_s       = corrected_s + 0.03 * (total_laps - lap_number)
```

Tyre age follows the `TyreLife` convention the model trained on: 1 on the
first lap of a stint, +1 per lap. The fuel correction is inverted rather than
retraining a raw model: the inversion is the exact inverse of the correction
applied in training. The fuel term summed over a race is a constant
independent of strategy, so it never changes which strategy wins.

**Wear slope.** The simulator uses the race's shared wear slope, clipped at
zero. The per-compound rates are fitted separately, noisier, sometimes
missing, and would break the coherence of the single regression that produced
the baseline and offsets, so they are diagnostics only. A negative slope is
fit noise, not real behaviour. At 2025 Monza the slope is -0.0025 and clips
to 0, which makes long stints look free. That is reported, not hidden.

**Compound offsets are the weak point.** The fitted offsets say HARD is
0.18 s/lap faster than MEDIUM when new, which is backwards. They come from a
collinear regression, so only their differences are fitted, and those are
confounded with stint position. The search uses them as fitted (no
hand-tuning), and the backtest below shows what that costs.

**Driver pace offsets.** From qualifying, via tif1, cached in
`results/qualifying.json` (best lap of Q1/Q2/Q3 per driver, minus the field
mean). Qualifying happens before the race, so this is not lookahead. Limits:
quali pace is not race pace, the field spreads more in quali than in a race
(2025 Monza: VER -0.67 to LAW +0.82, a 1.49 s/lap spread), traffic is ignored,
and a bad quali misstates a driver. No shrinkage is applied; the offsets are
used as measured. If qualifying is unavailable, the fallback is the race's own
clean-lap pace, flagged as in-sample when used.

**Pit loss.** Measured from the race CSVs: for each stop, (in-lap + out-lap)
minus twice the driver's median clean lap within 8 laps of the stop. The
median across stops is the race's pit loss. At Monza it is about 25 s every
year: 2023 median 24.90 s (25 stops, range 23.14-35.22), 2024 median 25.47 s
(30 stops, range 23.44-41.23), 2025 median 25.10 s (19 stops, range
23.35-38.79). The cross-check (PitOutTime minus PitInTime) agrees within
about 1 s. The spread is mostly slow stops, so the median, not the mean, is
used. Stops whose in-lap or out-lap ran under safety car, VSC, or red flag
are dropped (a red-flag stop can look like a 40-minute pit loss), as are
losses outside 5-90 s. At wet 2023 Zandvoort that drops 38 of 101 stops and
the median is still 29.54 s against a 20.23 s cross-check, so the pit loss
is inflated there too: another reason wet races are flagged, not trusted.

**Simulator and search.** `simulate()` runs a strategy lap by lap and
returns per-lap times plus, for every lap, the decision data a replay mode
needs: predicted lap time if staying out, predicted lap time if pitting to
each compound, the net gain of pitting, and the crossover lap (first lap
where the fresh tyre's gain over the rest of the stint first exceeds the pit
loss). `search_strategy()` grids every legal 1-stop and 2-stop plan (every
pit lap, every compound choice, minimum 5-lap stints, at least two different
compounds per the dry-race rule) and picks the lowest simulated total time,
returning the best strategy and every alternative considered. The winner is
the lowest simulated total time. Grid position does not enter the time model:
no traffic, overtaking, safety car, or weather is modelled.

**Backtest (Monza 2023-2025).** This is IN-SAMPLE: the linear model trained
on these races, so the baseline, wear slope, and offsets were fitted on the
laps being predicted. It is a sanity check, not a clean prediction. The
leave-one-out column refits the linear model without the race (baseline from
the race's own clean laps, practice-style; wear slope from the median of the
same circuit's other years; pit loss from other years at Monza). Only the
leave-one-out rows are predictions from a model that had not seen the race,
and even there only the wear slope, compound offsets, and pit loss are
genuinely out-of-sample: the baseline still comes from the race's own clean
laps. The plain rows are in-sample and must not be presented as clean
predictions. Results are in `results/strategy_backtest_<race>.json`.

| Race | Winner (pred / actual) | Top 3 | Mean abs total-time error | Mean abs pit-lap error | Mean abs stop-count error |
|---|---|---|---|---|---|
| 2023 Monza | SAI / VER | 2/3 | 23.3 s (16 drivers) | 6.1 laps | 0.40 |
| 2023 Monza, leave-one-out | SAI / VER | 2/3 | 22.9 s | 5.4 laps | 0.40 |
| 2024 Monza | NOR / LEC | 2/3 | 17.8 s (13 drivers) | 8.7 laps | 0.55 |
| 2024 Monza, leave-one-out | NOR / LEC | 2/3 | 17.9 s | 9.2 laps | 0.55 |
| 2025 Monza | VER / VER | 3/3 | 10.7 s (14 drivers) | 19.0 laps | 0.10 |
| 2025 Monza, leave-one-out | VER / VER | 3/3 | 18.2 s | 11.2 laps | 0.10 |

Total-time error is over full-distance drivers only (lapped finishers and
DNFs run fewer laps, so their totals are not comparable). Pit-lap error uses
the simulator's convention (first lap on the new compound = actual in-lap +
1). What the backtest actually showed:

- Winner 1 of 3. The predicted order is close to the qualifying order, and
  the winner is decided by tenths in the quali offsets: 2023 SAI beat VER by
  0.7 s in predicted total (offsets -1.16 vs -1.14) and lost the real race by
  11.2 s. 2024 is the sharpest miss: LEC won on a one-stop long HARD stint
  while the McLarens two-stopped, and the model ranks LEC 4th on pace alone.
  Strategy, not pace, decided that race, and the model cannot see it.
- Pit laps are late when wear is positive (2023: predicted lap 25 vs actual
  20-22; 2024: predicted lap 23 vs actual 15-20) and degenerate when wear
  clips to zero (2025: predicted lap 6 for MEDIUM starters, the earliest
  legal lap, and lap 49 for HARD starters, the latest legal lap, because the
  HARD-faster offset says spend as much of the race on HARD as the rule
  allows; actual stops were mostly laps 19-47). The model has no undercut or
  track-position term, so it cannot explain why teams pit when they do.
- Predicted totals are systematically fast, by 10-25 s, worse further back:
  no lap-1 start loss and no traffic. 2023 midfield errors reach -44 s (ALB)
  and -66 s (PIA, who also two-stopped in reality).
- Stop counts are mostly right: nearly everyone is predicted 1 stop, and
  nearly everyone did 1 stop. The misses are the real 2-stoppers (nine
  drivers in 2024: NOR, PIA, RUS, HAM, VER, PER, HUL, ALO, GAS) and the
  late SOFT gambles (2025 NOR, PIA to SOFT on laps 46-47), which the model
  never predicts.
- Leave-one-out barely changes anything: same winners, same top-3 counts,
  similar errors. The misses come from the pace offsets and the strategy
  logic, not from overfitting the baseline.

**Limits.** Safety car / VSC and rain are now modelled (see "Race
conditions" above), but with limits: one wet phase to the end, no
drying, no second wet stop, VSC pit loss uses the safety-car number,
and field bunching is only the cheap pit stop (no track position).
Traffic, overtaking, and lap-1 start loss are still not modelled.
Driver pace offsets are qualifying pace, not race pace. Compound
offsets are not credible as pace differences (HARD fastest when new).
Wet and mixed races are flagged low-confidence and should not be
presented like dry races. The model is trained on 2022-regulation
cars: 2027 predictions need a recalibration on 2026 season data first.

**Skeleton mode: lap-by-lap replay.** A prediction can look good just
because the model trained on the race and already knows how it played out.
`--skeleton` replays the predicted race lap by lap and shows the model's
thinking at each lap, so a reader can check it instead of trusting it.

```bash
python -m tyremodel predict-race --race "2023 Monza" --skeleton
python -m tyremodel predict-race --race "2023 Monza" --skeleton --leave-one-out
python -m tyremodel predict-race --race "2023 Monza" --skeleton --verbose
```

At each lap, for each driver with a decision, it shows the compound, tyre
age, predicted lap time, the stay-out vs pit-to-each-compound times, the net
gain, and the crossover, with the reason in plain words and specific numbers.
A pit call names the fresh-tyre gain over the new stint, the pit loss, and
the net gain, plus the next-best alternatives (different pit lap, different
compound, different stop count) with their total times. A stay-out names the
crossover that has not been reached yet. Laps with no decisions get one
compact line (consecutive identical lines collapse into a range). `--verbose`
shows every driver on every lap instead.

No lookahead: the reasoning at lap N uses only the state at lap N (compound,
tyre age, pace offset) and the race parameters (baseline, wear slope,
compound offsets, pit loss, total laps). It never uses the actual lap times
after lap N, the actual pit stops after lap N, or the actual finishing order.
The decisions come from the strategy layer's own simulation, which is a pure
function of the parameters, the chosen strategy, and the driver offset. The
actual result is only used for comparison after the fact (the backtest). This
is tested: `tests/test_skeleton.py` checks that the decision at lap N is
identical for two strategies that agree up to lap N and differ only after it,
and that the pit-call arithmetic matches a hand computation.

Training overlap, labelled, not hidden: if the model trained on the race
being replayed, the header says IN-SAMPLE and the parameters (baseline, wear
slope, compound offsets) were fitted on the whole race, including laps after
lap N. That is overlap in the parameters, not lookahead in the decision
logic, but it means the parameters know the race. The clean version is
`--leave-one-out`, which refits the linear model without the race: the header
says LEAVE-ONE-OUT, the wear slope and compound offsets come from other
races, the baseline comes from the race's own clean laps (practice-like), and
pit loss comes from other years at the same circuit. Do not present an
in-sample skeleton as a clean prediction. Only the leave-one-out rows in the
backtest table above (Monza 2023, 2024, 2025) were predicted with a model
that had not seen the race.

What the skeleton showed at Monza: at 2025 Monza (wear clipped to zero) the
pit at lap 6 does not pay for itself (fresh HARD gains 8.6 s over the new
stint, pit loss 25.1 s, net -16.5 s) and is made only because the
two-compound rule requires a stop, with lap 6 the cheapest legal lap to get
onto the faster HARD. At 2023 Monza (wear 0.0615 s/lap) the pit at lap 25
pays for itself (fresh HARD gains 44.7 s, pit loss 24.9 s, net +19.8 s).
Same command, opposite reasons, both visible in the numbers.

## Race conditions: safety car / VSC and rain

`tyremodel/conditions.py` makes the prediction react when race
conditions change mid-race. A safety car bunches the field and makes a
pit stop much cheaper, so a stop that loses time under green can win
time under the safety car. Rain forces a switch to intermediate or wet
tyres and changes the pace. All numbers are measured from the data,
not invented; where a number cannot be measured it is labelled as a
fallback.

```bash
python -m tyremodel predict-race --race "2023 Singapore Grand Prix" --backtest --conditions-from-csv
python -m tyremodel predict-race --race "2023 Dutch Grand Prix" --backtest --conditions-from-csv
python -m tyremodel predict-race --race "2025 Monza" --sc "20-22" --rain "40:light"
```

`--conditions-from-csv` detects safety-car / VSC periods and rain from
the race CSV. `--sc "20-22"` and `--rain "61:light"` set a scenario by
hand instead (a safety car on laps 20-22, rain from lap 61, light
meaning intermediates, heavy meaning wets).

**Detection.** Safety car: laps where more than half the drivers carry
the SC flag (4) or the VSC flag (5) in TrackStatus. Rain: laps where
more than 30% of the field is on INTERMEDIATE or WET tyres. When a
race has several wet phases with drying in between, the modelled onset
is the rain period that runs to the end of the race (2023 Dutch rained
on laps 2-10 and again from lap 61; the model uses lap 61). The early
phase is not modelled: the model assumes rain from the onset to the
end, with no drying.

**Safety car.** The pit loss is lap-dependent: a stop whose pit lap
falls inside a safety-car or VSC period costs the safety-car pit
loss, not the green one. Measured across 2023-2025: median 11.75 s
over 203 safety-car stops, against ~25 s green. A race's own number
is used only when at least 8 safety-car stops were measured there
(2023 Singapore: 14 stops, 14.90 s); otherwise the global median is
used and labelled as a fallback (2023 Dutch: 5 stops, so 11.75 s).
VSC uses the safety-car pit loss: only 20 clean VSC stops exist and
their median is 0.0 s, which is not credible. Laps under a safety car
run slower (median safety-car lap is 28-42 s slower than a green lap,
measured per race) and that delta is added to predicted lap times, so
totals stay comparable; it is the same for every driver, so it never
changes which strategy wins. The field bunching itself is not
modelled (the model has no track position); the cheap pit stop is
how the bunching shows up in the numbers.

**Rain.** From the rain lap to the end of the race the running
compound is the wet compound (INTERMEDIATE for light rain, WET for
heavy) at a measured pace penalty: the median fuel-corrected wet lap
minus the driver's median dry lap (2023 Dutch INTERMEDIATE +7.63 s,
2025 British +11.42 s, 2024 Canadian +8.72 s; WET +14.53 s at 2024
Canada, +20.22 s at 2023 Monaco). A race with no wet laps of that
compound uses the global median (INTERMEDIATE 8.7 s, WET 17.4 s),
labelled as a fallback. Staying out on dry tyres in the rain costs
the measured slicks penalty (2023 Dutch +17.81 s/lap over 51 laps,
2025 British +8.58 s, 2024 Canadian +5.61 s; fallback 8.6 s), which
is why the switch is forced: the search only considers strategies
that pit to the wet compound at the rain lap. The dry part before the
rain is searched over 0 or 1 stops, and the wet part is a single
stint to the end (no second wet stop in this version). The
two-compound rule is satisfied by the wet tyre, as in the real
rules. Wet predictions are low-confidence: the degradation model is
unreliable on wet/mixed races, and the wet wear slope is the dry
one (wet tyre wear is not measured separately).

**Backtest with conditions (in-sample, conditions detected from the
race CSV).** Results are in
`results/strategy_backtest_<race>.json`.

| Race | Winner (pred / actual) | Top 3 | SC pits (pred / actual) | Rain switch (pred / actual) | Mean abs total-time error |
|---|---|---|---|---|---|
| 2023 Singapore, SC laps 20-22 | SAI / SAI | 1/3 | 19 / 15 | - | 88.3 s |
| 2023 Dutch, rain lap 61, SC 16-21 | VER / VER | 1/3 | 0 / 6 | 20 / 18, 0.7 laps | 337.9 s |

What the backtest showed:

- Singapore: the safety car works. The model pits 19 drivers at lap
  22, right under the safety car, against 15 actually; the winner is
  right (SAI). The skeleton names the reason at lap 21: the pit loss
  is 14.90 s under the safety car, not 28.68 s green, and the fresh
  HARD gains 29.3 s over the new stint, net +0.6 s, so the stop
  barely pays for itself. Without the safety car it would not.
- Dutch: the rain switch works. The model switches all 20 drivers to
  INTERMEDIATE at lap 61, against 18 actually, with a 0.7-lap mean
  switch error. The skeleton names the reason: staying out on SOFT
  in the rain costs +17.81 s/lap, the fresh INTERMEDIATE costs
  +7.63 s/lap, so the switch is forced. The winner is right (VER).
- Dutch also shows the limits. The model pits nobody under the first
  safety car (laps 16-21) against 6 actually: the Dutch wear slope
  is negative (clipped to zero), so there is no wear signal, and the
  stop decision falls back on the HARD-faster fit artefact, which
  flips with the pit-loss number. It also misses the second wet stops
  (17 drivers pitted again under the VSC on laps 63-64 and the safety
  car on laps 65-66): the rain search allows only one wet stint.
  And the early rain (laps 2-10) is not modelled, so the stint ages
  going into the first safety car are wrong. Total times run 338 s
  fast at Dutch, mostly the early rain plus traffic and no lap-1
  start loss.
- A red-flag suspension is not racing time: the 2023 Dutch GP has a
  2625 s lap (the red flag on lap 65). Laps over 300 s are excluded
  from actual total times in the backtest and counted separately;
  before that fix the Dutch total-time error was 2399 s.

**Limits.** One wet phase to the end of the race, no drying, no
second wet stop. The early rain phase of a multi-phase wet race is
not modelled. VSC pit loss uses the safety-car number. No track
position, so field bunching is only the cheap pit stop, not gaps.
Wet wear uses the dry slope. The model is trained on
2022-regulation cars: 2027 predictions need a recalibration on 2026
season data first.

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
- The degradation model has no team or driver input: same compound and tyre
  age gives the same prediction for every driver. The strategy layer adds
  per-driver pace offsets from qualifying on top (see "Race predictions"),
  but those are qualifying pace, not race pace, and the underlying model
  still has no driver term.
- The model predicts lap time, not tyre life. Tyre life (laps until a tyre is done) can only be derived from a degradation rate once you pick a threshold, e.g. laps until the car is 1 s/lap slower, and the rates show why that needs care.
- The linear model has one tyre-age slope per race shared across compounds, while the per-compound degradation rates are fitted separately. The two can disagree.
- The degradation plot is one panel per race (70 panels) and reads as a contact sheet at this scale.
- The model is trained on 2022-regulation cars (2023–2025). The 2026 regulations change the cars, so per-driver and per-team pace from this data will not transfer directly to 2027. The degradation shape may transfer better than absolute pace, but that is untested.

## Race predictions (2027 goal)

The longer goal is a model good enough to predict a 2027 race before it happens: lap by lap, when each driver will pit, to what compound, and who will likely win, then compare against the actual result.

What the strategy layer now provides (see "Race predictions" above):
`tyremodel/strategy.py` plus `python -m tyremodel predict-race`. Per-driver
pace offsets from qualifying, pit loss per circuit measured from the data, a
lap-by-lap stint simulator with per-lap decision data (stay-out vs pit-to
each compound, crossover, net gain), a 1-stop vs 2-stop strategy search, a
winner by lowest simulated total time, and a backtest against actual results
with a leave-one-out refit. Backtested on Monza 2023-2025. `tyremodel/
skeleton.py` plus `--skeleton` replays a predicted race lap by lap and shows
the model's thinking at each lap, with no lookahead: the decisions use only
the state at that lap, and the header says plainly whether the model trained
on the race (in-sample) or not (leave-one-out).

What is still missing:

- Credible compound pace offsets. The fitted offsets say HARD is fastest
  when new, which is backwards, and that alone can drive the search to a
  degenerate strategy (2025 Monza: pit on lap 6). Fixing this needs a
  cleaner identification of new-tyre pace per compound, not a hand-tuned
  constant.
- Race pace offsets, not qualifying pace. Qualifying overstates the gaps
  between drivers and misses race-pace differences (2023 SAI vs VER).
  Recent clean race pace per driver is the better input; it is not built yet.
- Traffic, overtaking, the undercut, and lap-1 start loss. Predicted totals
  run 10-25 s fast, worse further back, and predicted pit laps run late.
  Without track position, the model cannot explain why teams pit when they
  do, and it cannot call a race like 2024 Monza, where strategy beat pace.
- Safety car / VSC and weather are now modelled for one wet phase to the
  end of the race (see "Race conditions"), but not drying, not a second
  wet stop, and not an early rain phase in a multi-phase wet race.
- 2026 season data to recalibrate under the new regulations. Nothing here
  is validated for 2027 until that recalibration happens.

Data still needed beyond the lap-time CSVs: 2026 season data and
per-driver recent race pace.

Honest assessment, updated: the first version exists and runs end to end,
and the backtest is blunt about where it stands. Winner 1 of 3 at Monza,
top 3 mostly right, stop counts mostly right, but pit laps off by 5-19 laps
and total times systematically fast. A 0.885 s MAE is fine for degradation
(it tells you how much slower tyres get) but it is too coarse on its own to
call a pit window or a winner. A pit window is decided by differences of a
few tenths of a second per lap over a stint, and the degradation slopes are
noisy (a third are negative). The winner is decided by per-driver pace and by
strategy calls, and this model has qualifying pace only and no track
position. So the degradation model plus this strategy layer is a working
first version, not a sufficient one. The next work is compound offsets,
race-pace offsets, and traffic, in that order.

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
  strategy.py   race predictions: pace offsets, pit loss, stint simulator,
                strategy search, backtest, leave-one-out refit
  conditions.py race conditions: safety-car / VSC and rain detection,
                measured pit loss and pace effects, rain-aware search
  skeleton.py   lap-by-lap replay of a race prediction: the model's
                thinking at each lap, with the numbers, and no lookahead
  cli.py        training, prediction, predict-race, and skeleton commands
data/           race CSVs: every Grand Prix 2023–2025 (70 files)
results/        metrics.json, strategy_model.json, qualifying.json (cached
                tif1 qualifying times, grid, and classification for the
                backtested races), strategy_backtest_<race>.json
tests/          pytest tests for the data code and the strategy layer
```

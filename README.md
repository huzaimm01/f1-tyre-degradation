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

## Recalibration for 2027

2027 predictions are unvalidated until the model is retrained on 2026
season data. When the 2026 race CSVs arrive in `data/`, one command
does the recalibration:

```bash
python -m tyremodel recalibrate --data-dir data --years 2023-2026
python -m tyremodel recalibrate --data-dir data --years 2023-2026 --apply
```

The first run is a dry run: it retrains, compares against the current
outputs, and writes nothing. The second writes the new outputs, but
only because 2026 data is present: `--apply` refuses to overwrite the
current 2023-2025 outputs when no 2026 data is found, unless `--force`
is given. Use `--out` to write to a different directory instead of
`results/`.

What it does: loads every race CSV in the year range, retrains the
linear regression (mean baseline alongside it; the neural network is
not retrained by default, it is never used for predictions, pass
`--with-neural-network` for metrics parity), recomputes per-race
baselines, wear slopes and per-compound degradation rates, recalibrates
the per-driver pace offsets from clean race laps (median fuel-corrected
clean lap per driver minus the race median, stored in
`results/driver_pace_offsets.json`) and the compound offsets measured
from fresh-tyre laps (`tyremodel/strategy.py: measure_compound_offsets`,
not the refit regression coefficients, which say HARD is fastest when
new), and regenerates `dashboard-model.json`,
`results/strategy_model.json` and `results/metrics.json` in the same
format as the current files, plus `results/recalibration_report.json`.

The reg-change warning: the 2022-regulation pace will not transfer
directly. `calibration-2021-22.json` shows a reg change scrambles
teammate-relative pace by about 0.1-0.2 s/lap (SD 0.192, IQR 0.144
across six teammate pairs), so the pipeline reports that band on every
run, and the recalibrated pace offsets are the ones to trust for 2027,
not the 2023-2025 ones. Nothing here is validated for 2027 until that
recalibration happens. The dry run against the existing 2023-2025 data
reproduces the current outputs (same per-race baselines, wear slopes
and MAEs, and the same measured compound offsets as
`results/strategy_model.json`, SOFT -0.2012 / MEDIUM 0.0561 / HARD
0.0561; the only other difference is the dashboard note now spells the
excluded race with its accent, as in the data), which proves the
pipeline works before 2026 data exists.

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

**Compound offsets.** The offsets are measured from fresh-tyre laps
(`tyremodel/strategy.py: measure_compound_offsets`), not taken from the
training regression. The fitted offsets said HARD is 0.18 s/lap faster
than MEDIUM when new, which is backwards: they come from a collinear
regression, and the gap is a race-phase artefact. Fresh HARD laps run
at mean lap fraction 0.47 against 0.32 for MEDIUM, and best-lap pace
improves about 1.7 s over a race as the track rubbers in, so the
later-starting HARD looks faster.

Method: for each stint, fresh pace is the 25th percentile of its
fuel-corrected clean laps at tyre age 2-11 (a low quantile: the mean
prices the traffic SOFT stints run in, not the tyre; the single best
lap is a noisy extreme). The gaps are fitted twice, with
driver-within-race fixed effects and deciles of the absolute stint
start lap as a race-phase control: once on all stints, once on
post-pit stints only. The two designs bracket the race-start
selection effect in opposite directions (including the race start
makes both compounds look slower; excluding it makes both look
faster), so the adopted values are their mean. On 2023-2025 the two
fits give SOFT -0.14 / -0.37 and HARD +0.13 / -0.19 vs MEDIUM, from
2,953 and 959 contributing stints.

Adopted values (in `results/strategy_model.json`, MEDIUM anchored at
its fitted offset so MEDIUM-paced laps are unchanged): SOFT -0.26 s,
MEDIUM 0.00, HARD 0.00 vs MEDIUM (stored as SOFT -0.2012, MEDIUM
0.0561, HARD 0.0561). The HARD mean of -0.03 s is far inside the
design spread (about 0.15 s), so it is reported as zero: the data
does not support a HARD gap either way. The leave-one-out refit uses
the same measured global offsets, so they are not out-of-sample for
the held-out race. Per-race offsets are not attempted: most races
have under 10 fresh SOFT laps, so a per-race gap is noise.

What changed: SOFT is now fastest when new, and a fresh MEDIUM no
longer prices slower than an old HARD (at 2025 Monza, where wear
clips to zero, both price 82.97 s). The 2025 Monza lap-6 pit is no
longer a pit to HARD: MEDIUM and HARD starters now pit at lap 6 to
SOFT, and the SOFT starter stays out to lap 49. The lap-6 pit itself
remains, because with wear clipped to zero the earliest pit to the
fastest tyre is still the cheapest legal stop: the fresh SOFT gains
12.3 s over the new stint against 25.1 s of pit loss, net -12.8 s
(was -16.5 s to HARD). It still does not pay for itself; the rule
forces it. That is a zero-wear problem, not a compound problem.

**Driver pace offsets.** A 50/50 blend of this race's qualifying and
the most recent dry previous race's clean-lap pace (see "Race-pace
offsets" below). Qualifying happens before the race, and so does the
previous race, so neither is lookahead. `--pace race` uses previous-race
pace only, `--pace qualifying` the old qualifying-only path. If
qualifying is unavailable, the fallback is the race's own clean-lap pace,
flagged as in-sample when used. The offset source is printed on every
run and carried into the skeleton header, so a replay says where the
pace number came from.

**Race-pace offsets.** Qualifying overstates the gaps between drivers: a
quali lap is a single flying lap on low fuel with fresh tyres, while race
pace compresses the field (fuel, tyre management, traffic). The race-pace
offset for a driver is the median fuel-corrected clean lap per driver
minus the race median, taken from the most recent dry previous race in
the same season (`tyremodel/strategy.py: previous_race_pace_offsets`,
calendar in `results/race_calendar.json`). The previous race is found
from the calendar, never from the race being predicted. Rules:

- Wet previous races are skipped, not used: a wet race gives noisy pace
  (2023 Dutch: SAR +12.58 s from a handful of slow laps before crashing
  out). For 2023 Monza the previous race is wet 2023 Dutch, so the pace
  comes from 2023 Belgian, two races back.
- Drivers with fewer than 10 clean laps in that race are dropped (a DNF
  driver's median is one or two laps) and fall back to qualifying in the
  blend, or to 0.0 in `--pace race`.
- A season opener has no previous race in the season and falls back to
  qualifying. The previous season's last race is never used: winter team
  moves make it stale.
- A driver who changed teams mid-season (LAW/TSU in 2025) carries the
  old car's pace in the race-pace half; the CSVs carry no team column,
  so this cannot be detected, and the blend halves the damage.
- Offsets are re-centred to mean zero before use. They arrive
  median-referenced, but the strategy baseline is a mean-referenced
  regression fit and qualifying offsets are mean-zero by construction,
  so an uncentred set shifts every predicted total by its mean times
  the lap count (2024 Dutch pace has mean -0.174 s, about -9 s over a
  race). Re-centring changes no gaps between drivers.
- Qualifying is dropped from the blend when its spread exceeds 3.0 s.
  A dry qualifying spread is 1.5-2.6 s on record; a wider spread means
  the best-of-Q1/Q2/Q3 laps mix wet and dry sessions (2023 Dutch:
  12.85 s, Q1 wet and Q3 dry, Q3 drivers near -5 s and Q1 eliminees
  near +5 s), so qualifying does not measure pace there. At 2023 Dutch
  the blend is race pace alone.
- When `results/driver_pace_offsets.json` exists (written by the
  recalibration pipeline), the offsets are read from it instead of
  computed from the CSVs; the walk-back, wet skip, and clean-lap floor
  still apply.

Spread comparison (range and standard deviation of the offsets).
Qualifying vs own-race clean-lap pace at the same race: 2023 Monza 2.57
(SD 0.83) vs 1.36 (0.44), 2024 Monza 2.12 (0.67) vs 3.28 (0.87), 2025
Monza 1.49 (0.41) vs 1.56 (0.43), 2023 Singapore 2.41 (0.75) vs 1.36
(0.43). So the field does compress in race pace at three of the four dry
races, but not always: at 2024 Monza the race-pace spread is wider than
the qualifying spread, driven by one outlier (TSU +1.86 s). Across all
61 dry races the mean own-race-pace spread is range 2.72 (SD 0.73)
against a mean qualifying range of 2.15 (SD 0.67) over the four dry
cached races, so the compression is real at a given race but small on
average, and a single bad race for one driver can reverse it. The
previous race's pace predicts a race's own clean-lap pace with mean abs
error 0.39 s on dry races (qualifying 0.35 s, blend 0.29 s over the dry
cached races), and 0.64 s over all six cached races including the wet
ones (qualifying 1.39 s, blend 0.83 s): the blend is the best pace
predictor on dry races, and previous-race pace alone is the best when
qualifying was wet.

Backtest verdict: the blend did not improve the dry-race backtest. It
fixed the 2023 Monza winner (VER, was SAI) and kept the other winners,
but it lost the 2025 Monza winner (NOR, was VER), dropped the 2024
Monza top 3 from 2/3 to 1/3, and total-time errors rose slightly at all
four dry races (see the table below). The reason is circuit transfer:
qualifying is measured at the same circuit, on the same weekend, with
the same car setup, while previous-race pace is a different circuit, and
cars that are quick at a high-downforce track are not always quick at a
low-drag one (at 2025 Monza the blend rates the McLarens ahead of VER
on 2025 Dutch pace; at Monza VER was fastest). The one large win is
2023 Dutch, where qualifying itself was broken (the 12.85 s spread
above) and the blend's spread guard drops it: total-time error fell
from 337.9 s to 141.3 s in-sample and from 324.7 s to 87.5 s
leave-one-out. Pure previous-race pace (`--pace race`) is worse than
the blend on every dry race (2023 Monza winner fixed but total-time
error 38.8 s; 2025 Monza winner lost and 19.3 s), so the blend, not
race pace alone, is the default. Pace is a small part of the total-time
error anyway: traffic, lap-1 start loss, and strategy dominate it, so a
better pace estimate does not show up in that column.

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

**Lap-1 start loss.** The first lap is slower for everyone, and more
so further back on the grid: a standing start, the run to the first
corner, and the accordion through it. Measured from the race CSVs:
lap-1 fuel-corrected time minus the driver's median corrected clean
lap, by grid position, over the four races with a cached grid
(2023/2024/2025 Monza, 2023 Singapore; 76 driver-races). The linear
fit is loss = 2.65 + 0.40 s per grid slot (R2 0.68, residual std 1.6 s):
pole loses about 3.1 s, P10 about 6.7 s, P20 about 10.7 s. The level
agrees with the per-race medians across all 61 dry races (median of
medians 7.6 s), but 13 races have a lap-1 incident or safety car with
a median loss over 15 s, up to 37 s: the model prices a clean start
only and does not capture those. A driver with no grid in the cache
gets the mean-grid loss, 6.9 s. The loss is charged on lap 1 in
simulate(), in the analytic totals, and in the joint race sim. It is
the same for every strategy of a driver, so it never changes which
strategy wins; it changes the ranking across drivers and it is most
of why predicted totals used to run 10-25 s fast.

**Traffic and overtaking.** A driver behind a slower car loses time
in dirty air until they pass. Measured from the race CSVs by
reconstructing the running order from cumulative lap times: laps run
within 1.0 s of a car ahead that is slower than the follower's median
pace run a median +0.51 s/lap against the follower's own median clean
lap, while clean-air laps (gap over 3 s, or leading) run -0.12 s/lap
(61 dry races, 8,532 following laps, 25,001 clean-air laps). The
model charges 0.5 s/lap, the median following delta itself, when a
driver is within 1.0 s of a car that is slower than them on that lap.
No cost on lap 1 (the start loss covers it), on safety-car laps, or
on a lap where either car pits. The pass rule is an estimate, not
measured: after 3 laps behind the same car, when the follower is at
least 0.2 s/lap faster, the cost is waived and the gap closes at the
pace advantage, so a car 0.1 s/lap faster is not stuck behind the
leader forever. The 3 laps and the 0.2 s/lap are estimates; the 0.5
s/lap and the 1.0 s gap are measured.

**Running order, undercut, and the re-rank.** `simulate_race` in
strategy.py runs all drivers lap by lap in running order (lap 1 by
grid, then by cumulative time) and prices the traffic cost above, so
a driver who pits early on fresh tyres closes on the cars ahead on
old tyres and passes them: that is the undercut, and it shows up in
the totals and the finishing order. Each pit records an undercut
event: position before the pit, position 10 laps later, the cars that
were ahead at the pit and are behind 10 laps later (whether passed on
track on fresh tyres or because they pitted a few laps later and
rejoined behind), and the gap to the car that was immediately ahead,
at the pit and 10 laps later. The finishing order is ranked by the
joint totals, not the independent search totals. Between the two joint
sims, each driver's strategy is re-ranked against the fixed field:
the top 30 analytic candidates are re-priced with the traffic they
would meet, so a pit call can move because of track position
(typically a pit lap that rejoins the driver into a train versus one
that rejoins them into clean air). That is one best-response step
against the first pass, not an equilibrium: the field is fixed while
one driver is re-priced. The skeleton names the undercut on pit
calls and says when track position moved a call off the analytic
best, with the amount given up (see "Skeleton mode" below).

**Simulator and search.** `simulate()` runs a strategy lap by lap and
returns per-lap times plus, for every lap, the decision data a replay mode
needs: predicted lap time if staying out, predicted lap time if pitting to
each compound, the net gain of pitting, and the crossover lap (first lap
where the fresh tyre's gain over the rest of the stint first exceeds the pit
loss). `search_strategy()` grids every legal 1-stop and 2-stop plan (every
pit lap, every compound choice, minimum 5-lap stints, at least two different
compounds per the dry-race rule) and picks the lowest simulated total time,
returning the best strategy and every alternative considered. The winner is
the lowest simulated total time. Grid position enters through the lap-1
start loss, and the joint race sim (see "Traffic and track position"
above) models traffic, overtaking, and the undercut; safety car and
weather are modelled in conditions.py. The per-driver strategy search
itself is still tyre arithmetic; track position moves a call only
through the re-rank, and the finishing order only through the joint
totals.

**Backtest (Monza 2023-2025).** This is IN-SAMPLE: the linear model trained
on these races, so the baseline, wear slope, and offsets were fitted on the
laps being predicted. It is a sanity check, not a clean prediction. The
leave-one-out column refits the linear model without the race (baseline from
the race's own clean laps, practice-style; wear slope from the median of the
same circuit's other years; pit loss from other years at Monza). Only the
leave-one-out rows are predictions from a model that had not seen the race,
and even there only the wear slope and pit loss are genuinely out-of-sample:
the baseline still comes from the race's own clean laps, and the compound
offsets are the measured global ones (measured on all races, including the
held-out one). The plain rows are in-sample and must not be presented as clean
predictions. Results are in `results/strategy_backtest_<race>.json`.

| Race | Winner (pred / actual) | Top 3 | Mean abs total-time error | Mean abs pit-lap error | Mean abs stop-count error |
|---|---|---|---|---|---|
| 2023 Monza | VER / VER | 2/3 -> 2/3 | 27.9 -> 20.2 s (16 drivers) | 5.3 -> 5.1 laps | 0.40 -> 0.40 |
| 2023 Monza, leave-one-out | VER / VER | 2/3 -> 2/3 | 32.0 -> 24.2 s | 6.1 -> 9.7 laps | 0.40 -> 0.40 |
| 2024 Monza | NOR / LEC | 1/3 -> 2/3 | 20.1 -> 16.8 s (13 drivers) | 6.7 -> 6.5 laps | 0.55 -> 0.55 |
| 2024 Monza, leave-one-out | NOR / LEC | 1/3 -> 1/3 | 25.9 -> 19.5 s | 7.8 -> 7.0 laps | 0.55 -> 0.55 |
| 2025 Monza | PIA / VER (was NOR) | 3/3 -> 3/3 | 12.3 -> 9.4 s (14 drivers) | 29.7 -> 26.0 laps | 0.10 -> 0.10 |
| 2025 Monza, leave-one-out | PIA / VER (was NOR) | 3/3 -> 3/3 | 29.2 -> 20.2 s | 13.3 -> 13.9 laps | 0.10 -> 0.10 |

Each cell is before -> after adding traffic and track position (lap-1
start loss, traffic cost, joint race sim, traffic-aware re-rank).
Total-time errors fell at 9 of the 10 rows; the one that got worse is
2023 Dutch in-sample, in the conditions table below.

Total-time error is over full-distance drivers only (lapped finishers and
DNFs run fewer laps, so their totals are not comparable). Pit-lap error uses
the simulator's convention (first lap on the new compound = actual in-lap +
1). What the backtest actually showed:

- Winner 1 of 3 at Monza, same count as before traffic, but the misses
  moved. 2025 flipped from NOR to PIA, both wrong against VER: the flip
  is a tie-break, not an improvement. NOR and PIA had identical pace
  offsets (-0.90 each) and identical analytic totals, and the traffic
  term picked PIA by 4.3 s (the re-rank moved NOR's pit to lap 7, PIA
  stayed at 6). 2024 is still the sharpest miss and it is still a miss:
  LEC won on a one-stop long HARD stint while the McLarens two-stopped,
  and the model still picks NOR. The top 3 improved there (2/3
  in-sample, PIA joins it), but LEC dropped from 4th to 5th and the gap
  to NOR widened from 12.5 s to 17.9 s: LEC pays 4.0 s of traffic
  following the McLarens in the joint sim while NOR pays 0.0 s leading
  in clean air, and LEC's own predicted total got worse (error +0.7 s
  before, +9.2 s now). In reality LEC was ahead after the McLarens'
  second stops (laps 33/39) and ran in clean air; the model gives the
  McLarens a 1-stop, so in the sim they stay ahead of LEC and he
  follows them. What would fix it: the model would need the McLarens
  to two-stop (a team call it cannot see from pace), or the search
  itself to price a second stop as costing track position. That is the
  next step, not this one.
- Pit laps: the re-rank moved calls at 2024 Monza (HAM 21 to 12, RUS 21
  to 16, LEC 21 to 18, OCO 21 to 16, STR 21 to 19), and LEC's predicted
  stop is now 2 laps from the actual 16, was 5. Mean pit-lap error
  barely moved at Monza (2023: 5.3 to 5.1 laps, leave-one-out 6.1 to
  9.7, worse; 2024: 6.7 to 6.5, leave-one-out 7.8 to 7.0; 2025: 29.7 to
  26.0, leave-one-out 13.3 to 13.9). The 2025 in-sample lap-6 pit is
  still there: with wear clipped to zero all pit laps tie analytically,
  so the re-rank's traffic term (a few tenths) picks the lap, which is
  noise against actual stops on laps 19-52. The model still cannot
  explain why teams pit when they do at a zero-wear race, and with zero
  wear it cannot price a long SOFT stint as risky at all.
- Predicted totals still run fast at the dry races, but less so: mean
  signed error at Monza moved from -19.7 to -11.3 s (2023), -18.5 to
  -10.9 s (2024), -9.7 to +0.9 s (2025) in-sample, and from -24.4 to
  -16.2, -25.5 to -16.6, -29.2 to -20.2 leave-one-out. The lap-1 loss
  adds 3-11 s per driver by grid and traffic adds 0-5.5 s per driver
  (29.0 s total at 2024 Monza), which is most of the correction; the
  rest of the fast bias is pace and strategy the model still misses.
  At 2023 Dutch the totals were already slow in-sample (+141.3 s, the
  early rain the model does not cover), and lap-1 plus traffic made
  them slower (+151.4 s); leave-one-out improved there (87.5 to 77.8 s)
  because its totals ran fast (-67.2 to -55.4 s signed).
- Stop counts are mostly right: nearly everyone is predicted 1 stop, and
  nearly everyone did 1 stop. The misses are the real 2-stoppers (nine
  drivers in 2024: NOR, PIA, RUS, HAM, VER, PER, HUL, ALO, GAS) and the
  late SOFT gambles (2025 NOR, PIA to SOFT on laps 46-47), which the model
  never predicts.
- Leave-one-out still gives the same winners as in-sample at all three
  Monza races, and the same top-3 counts except 2024 (1/3 leave-one-out
  against 2/3 in-sample). Its total-time errors are still larger than
  in-sample (24.2 vs 20.2, 19.5 vs 16.8, 20.2 vs 9.4 s), mostly the
  baseline drop from the race-pace fix rather than worse strategies:
  the leave-one-out pit-lap errors (9.7, 7.0, 13.9 laps) are close to
  the in-sample ones (5.1, 6.5 laps) except at 2025, where the positive
  leave-one-out wear slope is what keeps the stops off lap 6.

**Limits.** Safety car / VSC and rain are now modelled (see "Race
conditions" above), but with limits: one wet phase per race, drying
detected from the race rather than forecast, the second wet stop only
pays when the measured wet wear covers the pit loss, VSC pit loss
falls back to the safety-car number when it cannot be measured (which
is the case on 2023-2025 data), and field bunching is only the cheap
pit stop (no track position). Traffic, overtaking, lap-1 start loss,
and the undercut are now modelled (see "Traffic and track position"
above), with limits: the pass rule (3 laps, 0.2 s/lap) is an estimate,
not measured; the running order is by cumulative time, not on-track
position with blue flags or lapped traffic; a driver who is passed
loses no time for it, only the follower pays while behind; and the
re-rank is one best-response step against a fixed field, not an
equilibrium. Driver pace offsets are a blend of
qualifying and previous-race pace (see "Race-pace offsets"), and the
blend did not improve the dry backtest: pace from another circuit is
not pace at this one. Compound offsets are global, not per circuit, and the
HARD gap is set to zero inside a 0.15 s design spread. There is no
per-compound wear, so a 48-lap SOFT stint still looks free when the
shared slope clips to zero.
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
pit at lap 6 does not pay for itself (fresh SOFT gains 12.3 s over the new
stint, pit loss 25.1 s, net -12.8 s) and is made only because the
two-compound rule requires a stop, with lap 6 the cheapest legal lap to get
onto the fastest tyre; pitting to HARD at lap 6 instead would cost 12.3 s
more. At 2023 Monza (wear 0.0615 s/lap) the pit at lap 24 pays for itself
(fresh SOFT gains 46.8 s, pit loss 24.9 s, net +21.9 s). Same command,
opposite reasons, both visible in the numbers. At 2024 Monza the skeleton
now names track position on pit calls: HAM's lap-12 pit undercuts LEC,
PIA, RUS, SAI, VER (P7 to P2 over the next 10 laps), and it says when
track position moved a call off the analytic best (on tyre arithmetic
alone lap 21 was 1.8 s cheaper).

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
on laps 2-10 and again from lap 61; the model uses lap 61). The
modelled rain period also has an end: the last wet lap, and the drying
lap, the first lap after it on which more than half the field is back
on dry compounds (2025 Britain: rain laps 1-42, dry from lap 43).
The early phase of a multi-phase wet race is not modelled: the model
assumes dry running before the onset.

**Safety car.** The pit loss is lap-dependent: a stop whose pit lap
falls inside a safety-car period costs the safety-car pit loss, and a
stop under a VSC costs the VSC pit loss, not the green one. Measured
across 2023-2025: safety-car median 16.52 s over 143 stops, against
~25 s green. A race's own number is used only when at least 8
safety-car stops were measured there (2023 Singapore: 13 stops,
14.17 s); otherwise the global median is used and labelled as a
fallback (2023 Dutch: 5 stops, so 16.52 s). The reference laps exclude
the stop's own in-lap and out-lap: the out-lap carries the stationary
stop, so including it understated the loss (the old method gave
11.75 s over 203 stops, with impossible per-race medians as low as
0.32 s). VSC pit loss is measured separately when at least 8 clean
VSC stops exist with a positive median; otherwise it falls back to
the safety-car number and says so. On 2023-2025 data it never fires:
no clean VSC stop exists once pit laps are excluded from the
reference (the only VSC stops are at 2023 Dutch, where the 2-lap VSC
left no clean reference lap, and 2024 Sao Paulo, 2 stops), and the
old 0.0 s median was the artefact of a 2-lap reference, not a
measurement. Laps under a safety car run slower (median safety-car
lap is 28-42 s slower than a green lap, measured per race) and that
delta is added to predicted lap times, so totals stay comparable; it
is the same for every driver, so it never changes which strategy
wins. The field bunching itself is not modelled (the model has no
track position); the cheap pit stop is how the bunching shows up in
the numbers.

**Rain.** From the rain lap the running compound is the wet compound
(INTERMEDIATE for light rain, WET for heavy) at a measured pace
penalty: the median fuel-corrected wet lap minus the driver's median
dry lap (2023 Dutch INTERMEDIATE +7.63 s, 2025 British +11.42 s,
2024 Canadian +8.72 s; WET +14.53 s at 2024 Canada, +20.22 s at 2023
Monaco). A race with no wet laps of that compound uses the global
median (INTERMEDIATE 8.7 s, WET 17.4 s), labelled as a fallback.
Staying out on dry tyres in the rain costs the measured slicks
penalty (2023 Dutch +17.81 s/lap over 51 laps, 2025 British +8.58 s,
2024 Canadian +5.61 s; fallback 8.6 s), which is why the switch is
forced: the search only considers strategies that pit to the wet
compound at the rain lap. The dry part before the rain is searched
over 0 or 1 stops. The wet part is searched over three shapes: a
single wet stint to the end; a second wet stop (fresh wet tyres, the
same compound or the other wet compound, e.g. intermediates then
wets); and, when the track dries, a switch back to slicks at or after
the drying lap. Wet stints use a shorter minimum (3 laps) than dry
stints (5): wet stops are often reactive, and at 2023 Dutch the
second wet stops followed a 3-lap wet stint. A race whose rain starts
on lap 1 starts on the wet compound (the old search raised an error
there: no dry stint exists to build). The two-compound rule is
satisfied by the wet tyre, as in the real rules.

**Drying.** After the rain stops, the wet pace penalty shrinks as
the track dries: the slope of the per-lap median wet delta over the
rain period is -0.19 s/lap at 2024 Canada, -0.21 at 2025 Britain,
-0.04 at 2025 Australia (2023 Dutch is flat: the rain kept falling).
The switch back to slicks is dated from the field (the first lap more
than half the field is back on dry compounds), not from the rate; the
rate is the supporting measurement. For a future race the drying lap
would have to be forecast from the rate, which is not built: in a
backtest the drying lap is detected from the race, like the rain
start and the safety-car periods. A race whose rain runs to the end
never dries.

**Wet wear.** Wet stints use the wear slope measured from wet laps,
not the dry slope. The slope is a regression of fuel-corrected wet
lap time on tyre age after removing the per-lap median wet lap (the
drying track, fuel, and evolution) and each driver's own median, so
what is left varies with tyre age across drivers on the same lap.
Measured: 2023 Dutch -0.00, 2024 Canada +0.00, 2025 Britain +0.00,
2024 Sao Paulo +0.01 s/lap. A naive regression without that removal
gives -0.06 s/lap at 2023 Dutch, -0.31 at 2024 Canada, -0.22 at 2025
Britain, -0.83 at 2023 Monaco: that is the drying track, not the
tyres, because lap times improve as the track dries faster than the
tyres wear. Negative slopes clip to zero, as for dry wear. Wet
predictions are low-confidence: the degradation model is unreliable
on wet/mixed races. One gap remains: the lap-by-lap simulator prices
wet laps through `corrected_lap_time`, which still uses the dry wear
slope for wet compounds; the analytic totals used to rank strategies
use the wet slope, so the two can differ by the slope gap over a wet
stint.

**Backtest with conditions (in-sample, conditions detected from the
race CSV).** Results are in
`results/strategy_backtest_<race>.json`. Leave-one-out refits the
linear model without the race; only the leave-one-out rows are
predictions from a model that had not seen the race, and even there
the baseline still comes from the race's own clean laps (see "Race
predictions" above).

| Race | Winner (pred / actual) | Top 3 | SC pits (pred / actual) | Rain switch (pred / actual) | 2nd wet stops (pred / actual) | Mean abs total-time error |
|---|---|---|---|---|---|---|
| 2023 Singapore, SC laps 20-22 | SAI / SAI | 1/3 | 19 / 15 | - | - | 83.7 s |
| 2023 Singapore, leave-one-out | SAI / SAI | 1/3 | 19 / 15 | - | - | 91.3 s |
| 2023 Dutch, rain lap 61, SC 16-21 | VER / VER | 1/3 | 0 / 6 | 20 / 18, 0.7 laps | 0 / 17 | 151.4 s |
| 2023 Dutch, leave-one-out | VER / VER | 1/3 | 1 / 6 | 20 / 18, 0.7 laps | 0 / 17 | 77.8 s |
| 2025 British, rain laps 1-42, dry lap 43 | RUS / NOR | 0/3 | 0 / 3 | 6 / 18, 10.0 laps | 6 / 14 | 93.4 s (3 drivers) |

The 2025 British row covers only the 6 drivers who started on dry
tyres; the other 14 started on intermediates and are skipped by the
entries builder ("started on wet tyres, model has no wet compound"),
so the winner and top-3 there are over 6 drivers, not 20. Its value
is the drying check: all 6 switch back to a dry compound at lap 43.

What the backtest showed:

- Singapore: the safety car works. The model pits 19 drivers at lap
  20, under the safety car, against 15 actually; the winner is right
  (SAI). The skeleton names the reason at lap 19: the pit loss is
  14.17 s under the safety car, not 28.68 s green, and the fresh SOFT
  gains 18.8 s over the new stint versus the old MEDIUM, minus the
  14.17 s pit loss, net +4.7 s, so the stop pays for itself. Without
  the safety car it would not.
- Dutch: the rain switch works. The model switches all 20 drivers to
  INTERMEDIATE at lap 61, against 18 actually, with a 0.7-lap mean
  switch error. The skeleton names the reason: staying out on SOFT
  in the rain costs +17.81 s/lap, the fresh INTERMEDIATE costs
  +7.63 s/lap, so the switch is forced. The winner is right (VER).
- Dutch also shows the limits. The model pits nobody under the first
  safety car (laps 16-21) against 6 actually: the Dutch wear slope
  is negative (clipped to zero), so there is no wear signal, and the
  compound gain does not cover the 16.52 s safety-car pit loss (HAM's
  MEDIUM-to-SOFT switch gains 0.26 s/lap over the remaining dry laps,
  11.6 s against a 16.52 s loss). It still misses the second wet stops (0
  predicted, 17 actual under the VSC on laps 63-64 and the safety car
  on laps 65-66), even though the search now allows them: the measured
  wet wear slope at Dutch is -0.00 s/lap (clipped to zero), so a fresh
  set of intermediates gains about 0 s, and the VSC stop costs the
  16.52 s fallback (VSC pit loss cannot be measured at Dutch: no clean
  VSC lap exists). The real drivers pitted because the rain
  intensified and for the red-flag restart, neither of which the model
  measures. And the early rain (laps 2-10) is not modelled, so the
  stint ages going into the first safety car are wrong. Total times
  now run about 151 s slow at Dutch in-sample (mean abs error 151.4 s,
  up from 141.3 s: the totals were already slow before traffic, and
  lap-1 plus traffic added about 10 s more slowness) and 77.8 s
  leave-one-out (down from 87.5 s, where the totals ran fast).
- Britain shows the drying fix working. The old search raised an error
  on a race whose rain starts on lap 1 (no dry stint exists to build);
  the new search starts on the wet compound and switches all 6
  predicted drivers back to SOFT at lap 43, the measured drying lap
  (LEC actually switched to SOFT at 43, BEA to MEDIUM at 42). The
  10.0-lap switch error is the wet-start approximation: the model puts
  everyone on intermediates from lap 1, while 4 of the 6 dry-starters
  actually started on slicks and pitted to intermediates at lap 11.
- A red-flag suspension is not racing time: the 2023 Dutch GP has a
  2625 s lap (the red flag on lap 65). Laps over 300 s are excluded
  from actual total times in the backtest and counted separately;
  before that fix the Dutch total-time error was 2399 s.

**Limits.** One wet phase per race (the early rain phase of a
multi-phase wet race is not modelled). Drying is detected from the
race, not forecast: for a future race the drying lap would have to be
predicted from the drying rate, which is not built. The second wet
stop is searched but only pays when the measured wet wear (or a
measured switch to the other wet compound) covers the pit loss; at
2023 Dutch it does not, so the model still misses those stops. VSC
pit loss is measured separately when the data supports it, which it
does not on 2023-2025 data, so it falls back to the safety-car
number. No track position, so field bunching is only the cheap pit
stop, not gaps. The lap-by-lap simulator still prices wet laps with
the dry wear slope; only the strategy ranking uses the measured wet
slope. The model is trained on 2022-regulation cars: 2027 predictions
need a recalibration on 2026 season data first.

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
  per-driver pace offsets on top (see "Race predictions"), a 50/50 blend of
  qualifying and the most recent dry previous race's clean-lap pace, but
  the underlying model still has no driver term.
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

- Per-compound wear. The simulator uses one shared wear slope, so a
  48-lap SOFT stint looks as durable as a 48-lap HARD stint, and at
  2025 Monza, where the shared slope clips to zero, the search still
  pits at lap 6 to spend the whole race on SOFT. The compound offsets
  are now measured (see "Race predictions"), but until wear is
  per-compound the lap-6 pit at a zero-wear race stays.
- Race pace offsets are built (see "Race-pace offsets"), but the backtest
  says they did not improve the dry races: the blend is the best predictor
  of a race's own clean-lap pace, yet qualifying is measured at the same
  circuit and transfers better to the finishing order and total times.
  What is still missing is a circuit-transfer term: pace from another
  circuit is not pace at this one.
- The search pricing track position. Traffic, overtaking, the undercut,
  and lap-1 start loss are now modelled (see "Traffic and track
  position"), and predicted totals run less fast than before, but the
  search still picks strategies by tyre arithmetic and the joint sim
  only ranks them: a second stop does not cost track position in the
  choice itself. That is why 2024 Monza still picks NOR over LEC. The
  next step is a search that prices the positions a stop costs and
  gains, not just the seconds.
- Safety car / VSC and weather are now modelled for one wet phase per
  race, with drying, a second wet stop, and a wet wear slope (see "Race
  conditions"), but not an early rain phase in a multi-phase wet race,
  and not a forecast drying lap for a future race.
- 2026 season data to recalibrate under the new regulations. The
  pipeline is ready (see "Recalibration for 2027" above); nothing here
  is validated for 2027 until it has been run on that data.

Data still needed beyond the lap-time CSVs: 2026 season data and
per-driver recent race pace.

Honest assessment, updated: the first version exists and runs end to end,
and the backtest is blunt about where it stands. Winner 1 of 3 at Monza,
top 3 mostly right, stop counts mostly right, but pit laps off by 5-30 laps
and total times still systematically fast at the dry races, by 10-20 s
in-sample (down from 18-28 s before traffic). A 0.885 s MAE is fine for degradation
(it tells you how much slower tyres get) but it is too coarse on its own to
call a pit window or a winner. A pit window is decided by differences of a
few tenths of a second per lap over a stint, and the degradation slopes are
noisy (a third are negative). The winner is decided by per-driver pace and by
strategy calls, and this model has a qualifying and previous-race pace
blend plus a traffic model that ranks by joint totals but does not choose
strategies by position. So the degradation model plus this strategy
layer is a working first version, not a sufficient one. The next work is
per-compound wear and a search that prices track position, in that order:
race-pace offsets are built and did not move the dry backtest, so they are
not next, and traffic is built and narrowed the total-time error but did
not call 2024 Monza.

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
  recalibrate.py retrain on 2023-2026 CSVs and regenerate the model
                files for 2027, dry-run by default
  cli.py        training, prediction, predict-race, recalibrate, and skeleton commands
data/           race CSVs: every Grand Prix 2023–2025 (70 files)
results/        metrics.json, strategy_model.json, qualifying.json (cached
                tif1 qualifying times, grid, and classification for the
                backtested races), race_calendar.json (chronological race
                order, for the previous-race pace lookup),
                strategy_backtest_<race>.json
tests/          pytest tests for the data code and the strategy layer
```

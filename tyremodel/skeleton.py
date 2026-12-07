"""Skeleton mode: lap-by-lap replay of a race prediction.

The point is transparency. A race prediction can look good just because
the linear model was trained on the race being predicted and already
knows how it played out. The skeleton mode answers that by showing the
model's thinking at each lap and why it makes each prediction, using
only the state at that lap.

What the model knows at lap N (and only that):
- driver, compound, tyre age, driver pace offset
- the race parameters: baseline lap time, wear slope, compound offsets,
  pit loss, total laps
- the remaining laps

What it does NOT know at lap N:
- the actual lap times after lap N
- the actual pit stops after lap N
- the actual finishing order

The decisions come from the strategy layer's own lap-by-lap simulation
(``simulate`` in strategy.py), which is a pure function of the race
parameters, the chosen strategy, and the driver offset. It never reads
the actual race laps. The actual result is only used for comparison
after the fact (the backtest), never to make a decision. That is the
no-lookahead guarantee, and it is tested: see
``tests/test_skeleton.py``.

Two honest limits, labelled in the output:
- If the model was trained on the race being replayed (in-sample), the
  race parameters (baseline, wear slope, compound offsets) were fitted
  on the whole race, including laps after lap N. That is training
  overlap, not lookahead in the decision logic, but it means the
  parameters know the race. The clean version is leave-one-race-out:
  refit the linear model without the race, so the parameters come from
  other races. Use ``--leave-one-out`` for that.
- Pit loss is measured from the race's own pit stops in the in-sample
  path (so it knows the race's stops), and from other years at the same
  circuit in the leave-one-out path (clean). The header says which.
"""

from dataclasses import dataclass, field

from .strategy import best_pit_gain, pit_gain

IN_SAMPLE_NOTE = (
    "IN-SAMPLE: the linear model was trained on this race, so the "
    "baseline and wear slope were fitted on these laps, and the "
    "compound offsets were measured on all 69 races including this "
    "one. The decisions at each lap use only the state at that lap, "
    "but the parameters know the race. This is a sanity check, not a "
    "clean prediction."
)
LEAVE_ONE_OUT_NOTE = (
    "LEAVE-ONE-OUT: the linear model was refit WITHOUT this race. The "
    "wear slope comes from other races; the compound offsets are the "
    "measured global ones (measured on all races, including this "
    "one); the baseline comes from this race's own clean laps "
    "(practice-like); pit loss comes from other years at this "
    "circuit. The decisions at each lap use only the state at that "
    "lap."
)


@dataclass
class SkeletonLapDriver:
    """One driver's decision data at one lap, with the reason in words.

    ``lap`` is the lap just completed; the decision is about the next
    lap (lap + 1). ``fresh_gain_s`` is the gross fresh-tyre gain over
    the horizon named in the reason, ``net_gain_over_stint_s`` is that
    gain minus the pit loss, so gross = net + pit loss and a reader can
    check the arithmetic.
    """

    driver: str
    lap: int
    compound: str
    tyre_age: int
    predicted_lap_time_s: float
    stay_out_next_s: float
    pit_to_s: dict
    best_pit_compound: str
    best_pit_s: float
    net_gain_next_lap_s: float
    crossover_lap: int | None
    crossover_gain_s: float | None
    stint_end_lap: int
    fresh_gain_s: float | None
    net_gain_over_stint_s: float | None
    pit_loss_s: float
    pit_loss_green_s: float
    is_sc_pit: bool
    is_rain_switch: bool
    is_pit_call: bool
    pit_compound: str | None
    decision: str
    reason: str
    chosen_total_s: float | None = None
    strategy_alternatives: list = field(default_factory=list)
    undercut_text: str = ""


@dataclass
class SkeletonLapBlock:
    lap: int
    drivers: list  # SkeletonLapDriver with a decision at this lap
    compact: str  # one-line summary (also shown under a decision block)


@dataclass
class Skeleton:
    race: str
    total_laps: int
    in_training: bool
    model_note: str
    baseline_corrected_s: float
    wear_slope_raw: float
    wear_slope_used: float
    wear_clipped: bool
    compound_offset_s: dict
    linear_mae_s: float
    pit_loss_s: float
    pit_loss_source: str
    offset_source: str
    wet_note: str
    strategies: list  # [(driver, strategy description, total_s, predicted position)]
    lap_blocks: list  # SkeletonLapBlock, one per lap (1..total_laps - 1)
    n_pit_calls: int
    condition_notes: dict = field(default_factory=dict)  # lap -> condition note
    traffic_note: str = ""  # lap-1 loss and traffic cost per driver, from the joint sim


def _nearest_alternatives(search, chosen):
    """Nearest alternatives to the chosen strategy, by what changes.

    Returns a list of (label, total_s, delta_s) sorted by delta, so the
    reader can see why this pit lap and compound won. Only the closest
    alternative in each category is kept: a different pit lap, a
    different compound at the same pit lap, and a different stop count.
    """
    chosen_pits = chosen.pit_laps
    chosen_compounds = chosen.compounds
    by_lap, by_compound, by_stops = None, None, None
    for strat, total in search.alternatives:
        if strat is chosen:
            continue
        delta = round(total - search.best_total_time_s, 2)
        if strat.n_stops != chosen.n_stops:
            if by_stops is None or delta < by_stops[2]:
                by_stops = (f"{strat.n_stops}-stop ({strat.describe()})", total, delta)
        elif strat.pit_laps != chosen_pits:
            if by_lap is None or delta < by_lap[2]:
                label = (f"pit at lap {strat.pit_laps[0]} to {strat.compounds[1]}"
                         if strat.pit_laps else "no stop")
                by_lap = (label, total, delta)
        elif strat.compounds != chosen_compounds:
            if by_compound is None or delta < by_compound[2]:
                label = (f"{strat.compounds[1]} at lap {strat.pit_laps[0]}"
                         if strat.pit_laps else strat.describe())
                by_compound = (label, total, delta)
    out = [a for a in (by_lap, by_compound, by_stops) if a is not None]
    out.sort(key=lambda a: a[2])
    return out


def _stint_containing(strategy, lap):
    for stint in strategy.stints:
        if stint.start_lap <= lap <= stint.end_lap:
            return stint
    return strategy.stints[-1]


def _reason_stay_out(d):
    """Plain-words reason for staying out, with the specific numbers."""
    laps_left = d.stint_end_lap - d.lap
    if d.crossover_lap is None:
        return (
            f"Stay out. Next lap on {d.compound} age {d.tyre_age + 1} costs "
            f"{d.stay_out_next_s:.3f} s; pitting to {d.best_pit_compound} "
            f"(fresh) costs {d.best_pit_s:.3f} s including {d.pit_loss_s:.2f} s "
            f"pit loss, so pitting loses {abs(d.net_gain_next_lap_s):.3f} s on "
            f"the lap alone. Over the remaining {laps_left} laps of this "
            f"stint (to lap {d.stint_end_lap}), a fresh {d.best_pit_compound} "
            f"gains {d.fresh_gain_s:.1f} s, minus {d.pit_loss_s:.2f} s pit "
            f"loss = net {d.net_gain_over_stint_s:+.1f} s, so pitting now "
            f"loses. No crossover before the end of this stint: staying out "
            f"wins to lap {d.stint_end_lap}."
        )
    if d.crossover_lap <= d.lap:
        return (
            f"Stay out. Next lap on {d.compound} age {d.tyre_age + 1} costs "
            f"{d.stay_out_next_s:.3f} s; pitting to {d.best_pit_compound} "
            f"(fresh) costs {d.best_pit_s:.3f} s including {d.pit_loss_s:.2f} s "
            f"pit loss. Over the remaining {laps_left} laps of this stint, "
            f"a fresh {d.best_pit_compound} gains {d.fresh_gain_s:.1f} s, "
            f"minus {d.pit_loss_s:.2f} s pit loss = net "
            f"{d.net_gain_over_stint_s:+.1f} s. The crossover for this "
            f"stint was lap {d.crossover_lap} (net "
            f"{d.crossover_gain_s:+.1f} s), already passed, but the "
            f"strategy stays out until lap {d.stint_end_lap + 1} because "
            f"the full-race search finds that faster overall than "
            f"pitting at the crossover."
        )
    return (
        f"Stay out. Next lap on {d.compound} age {d.tyre_age + 1} costs "
        f"{d.stay_out_next_s:.3f} s; pitting to {d.best_pit_compound} "
        f"(fresh) costs {d.best_pit_s:.3f} s including {d.pit_loss_s:.2f} s "
        f"pit loss, so pitting loses {abs(d.net_gain_next_lap_s):.3f} s on "
        f"the lap alone. Over the remaining {laps_left} laps of this "
        f"stint (to lap {d.stint_end_lap}), a fresh {d.best_pit_compound} "
        f"gains {d.fresh_gain_s:.1f} s, minus {d.pit_loss_s:.2f} s pit "
        f"loss = net {d.net_gain_over_stint_s:+.1f} s, so pitting now "
        f"loses. Crossover is lap {d.crossover_lap} (net "
        f"{d.crossover_gain_s:+.1f} s); not reached yet."
    )


def _reason_pit_call(d):
    """Plain-words reason for a pit call, with the specific numbers.

    The search comparison comes first: it is the real reason this pit
    lap and compound won. The one-lap and new-stint numbers follow so
    the reader can check the arithmetic. When the net gain over the
    new stint is negative, the pit does not pay for itself; it is made
    because the two-compound rule requires a stop, and this lap
    minimizes the cost. That is stated, not hidden. When the pit is
    under a safety car, the reduced pit loss is named: it is the
    reason the stop is cheap enough to make now.
    """
    sc_text = ""
    if d.is_sc_pit:
        sc_text = (f" This pit is under a safety car, so the pit loss is "
                   f"{d.pit_loss_s:.2f} s, not {d.pit_loss_green_s:.2f} s "
                   f"under green: that is what makes the stop cheap "
                   f"enough to make now.")
    alt_text = ""
    if d.strategy_alternatives:
        parts = [f"{label} costs {total:.1f} s ({delta:+.1f} s)"
                 for label, total, delta in d.strategy_alternatives]
        alt_text = " Next best: " + "; ".join(parts) + "."
    total_text = (f"Total race time {d.chosen_total_s:.1f} s. "
                  if d.chosen_total_s is not None else "")
    if d.net_gain_over_stint_s is not None and d.net_gain_over_stint_s >= 0:
        payoff = (f"Over the new stint, the fresh {d.pit_compound} gains "
                  f"{d.fresh_gain_s:.1f} s versus the old {d.compound}, "
                  f"minus {d.pit_loss_s:.2f} s pit loss = net "
                  f"{d.net_gain_over_stint_s:+.1f} s, so the pit pays for "
                  f"itself.")
    elif d.fresh_gain_s is not None and d.fresh_gain_s < 0:
        payoff = (f"Over the new stint, the fresh {d.pit_compound} is "
                  f"{abs(d.fresh_gain_s):.1f} s SLOWER than the old "
                  f"{d.compound} (the fitted offsets say {d.pit_compound} "
                  f"is slower than {d.compound} when new), and the pit "
                  f"loss is {d.pit_loss_s:.2f} s, so the pit costs "
                  f"{abs(d.net_gain_over_stint_s):.1f} s over the new "
                  f"stint. It is made only because the two-compound rule "
                  f"requires a stop, and this lap minimizes the time on "
                  f"the slower compound.")
    else:
        payoff = (f"Over the new stint, the fresh {d.pit_compound} gains "
                  f"{d.fresh_gain_s:.1f} s versus the old {d.compound}, "
                  f"minus {d.pit_loss_s:.2f} s pit loss = net "
                  f"{d.net_gain_over_stint_s:+.1f} s, so the pit does not "
                  f"pay for itself over the new stint. It is made because "
                  f"the two-compound rule requires a stop, and this lap "
                  f"minimizes the cost.")
    return (
        f"Pit at lap {d.lap + 1} to {d.pit_compound}. {total_text}"
        f"On the lap itself, staying out on {d.compound} age "
        f"{d.tyre_age + 1} costs {d.stay_out_next_s:.3f} s; pitting to "
        f"{d.pit_compound} (fresh) costs {d.best_pit_s:.3f} s including "
        f"{d.pit_loss_s:.2f} s pit loss, so the pit loses "
        f"{abs(d.net_gain_next_lap_s):.3f} s on that lap. {payoff}{sc_text}{alt_text}"
        f"{d.undercut_text}"
    )


def _reason_rain_switch(d, rain_start_lap, rain_level, wet_delta_s, slicks_penalty_s):
    """Plain-words reason for a forced switch to wet tyres.

    The rain, not the pit-loss arithmetic, is the reason: staying out
    on dry tyres in the rain costs the measured slicks penalty per
    lap, so the switch is forced. The wet pace number is named so the
    reader can check it.
    """
    return (
        f"Rain starts lap {rain_start_lap} ({rain_level}). Pit at lap "
        f"{d.lap + 1} to {d.pit_compound}. Staying out on {d.compound} "
        f"in the rain costs +{slicks_penalty_s:.2f} s/lap (measured "
        f"slicks-in-the-rain penalty), while the fresh {d.pit_compound} "
        f"costs +{wet_delta_s:.2f} s/lap versus dry pace, so the switch "
        f"is forced, not a free choice. The pit loss is "
        f"{d.pit_loss_s:.2f} s."
        + (f" This pit is under a safety car, so the pit loss is "
           f"{d.pit_loss_s:.2f} s, not {d.pit_loss_green_s:.2f} s under "
           f"green." if d.is_sc_pit else "")
    )


def _undercut_text(ev):
    """Plain-words track-position consequence of a pit call, from the joint sim.

    Names the cars the pit undercuts and the gap to the car that was
    ahead at the pit lap, or says the pit costs positions. Empty when
    the pit changes nothing about track position.
    """
    if ev.cars_undercut:
        names = ", ".join(ev.cars_undercut)
        if ev.gap_to_ahead_after_s is not None and ev.gap_to_ahead_after_s < 0:
            after = (f"{abs(ev.gap_to_ahead_after_s):.1f} s ahead of "
                     f"{ev.ahead_driver}")
        elif ev.gap_to_ahead_after_s is not None:
            after = (f"{ev.gap_to_ahead_after_s:.1f} s behind "
                     f"{ev.ahead_driver}")
        else:
            after = ""
        return (
            f" Track position: this pit undercuts {names} "
            f"(P{ev.position_before} to P{ev.position_after} over the "
            f"next 10 laps). At the pit you were "
            f"{ev.gap_to_ahead_at_pit_s:.1f} s behind {ev.ahead_driver} "
            f"on {ev.ahead_tyre_age}-lap-old {ev.ahead_compound}"
            + (f"; 10 laps later you are {after}." if after else ".")
        )
    if ev.position_after > ev.position_before:
        return (
            f" Track position: this pit costs "
            f"{ev.position_after - ev.position_before} positions "
            f"(P{ev.position_before} to P{ev.position_after} 10 laps "
            f"later); no car undercut."
        )
    if ev.position_after < ev.position_before:
        return (
            f" Track position: you gain "
            f"{ev.position_before - ev.position_after} positions "
            f"(P{ev.position_before} to P{ev.position_after} 10 laps "
            f"later) as cars ahead pit; no car undercut."
        )
    return ""


def _driver_decision(prediction_driver, params, lap):
    """One driver's decision data at one lap, or None if no lap data.

    Pure function of the driver's simulated strategy and the race
    parameters. It never reads the actual race laps.
    """
    p = prediction_driver
    sim = p.search.best_simulation
    if lap - 1 >= len(sim.decisions):
        return None
    dec = sim.decisions[lap - 1]
    if dec.lap != lap:
        return None
    strategy = p.search.best
    stint = _stint_containing(strategy, lap)
    is_pit_call = (lap + 1) in strategy.pit_laps
    pit_compound = None
    if is_pit_call:
        for s in strategy.stints:
            if s.start_lap == lap + 1:
                pit_compound = s.compound
                break
    if is_pit_call:
        new_stint = _stint_containing(strategy, lap + 1)
        gain = pit_gain(params, stint, lap + 1, pit_compound,
                        new_stint.end_lap, p.offset_s)
        gross = gain + params.pit_loss_s
        net = gain
    else:
        _, gain = best_pit_gain(params, stint, lap + 1, stint.end_lap, p.offset_s)
        gross = gain + params.pit_loss_s
        net = gain
    lap_row = sim.laps[lap - 1] if lap - 1 < len(sim.laps) else None
    pred_lap_time = lap_row.raw_s if lap_row is not None else dec.stay_out_s
    cond = params.conditions
    is_sc_pit = bool(is_pit_call and cond is not None and cond.is_sc_lap(lap + 1))
    is_rain_switch = bool(
        is_pit_call and cond is not None
        and cond.rain_start_lap is not None and lap + 1 == cond.rain_start_lap
        and pit_compound == cond.wet_compound
    )
    undercut_text = ""
    if is_pit_call:
        for ev in getattr(p, "undercut_events", []):
            if ev.pit_lap == lap + 1:
                undercut_text = _undercut_text(ev)
                break
    d = SkeletonLapDriver(
        driver=p.driver,
        lap=lap,
        compound=dec.compound,
        tyre_age=dec.tyre_age,
        predicted_lap_time_s=round(float(pred_lap_time), 3),
        stay_out_next_s=dec.stay_out_s,
        pit_to_s=dict(dec.pit_to_s),
        best_pit_compound=dec.best_pit_compound,
        best_pit_s=dec.best_pit_s,
        net_gain_next_lap_s=dec.net_gain_s,
        crossover_lap=dec.crossover_lap,
        crossover_gain_s=dec.crossover_gain_s,
        stint_end_lap=stint.end_lap,
        fresh_gain_s=round(float(gross), 2),
        net_gain_over_stint_s=round(float(net), 2),
        pit_loss_s=params.pit_loss_at(lap + 1),
        pit_loss_green_s=params.pit_loss_s or 0.0,
        is_sc_pit=is_sc_pit,
        is_rain_switch=is_rain_switch,
        is_pit_call=is_pit_call,
        pit_compound=pit_compound,
        decision=(f"pit to {pit_compound}" if is_pit_call else "stay out"),
        reason="",
        chosen_total_s=p.predicted_total_s if is_pit_call else None,
        strategy_alternatives=[],
        undercut_text=undercut_text,
    )
    if is_pit_call:
        d.strategy_alternatives = _nearest_alternatives(p.search, strategy)
        if is_rain_switch:
            d.reason = _reason_rain_switch(
                d, cond.rain_start_lap, cond.rain_level,
                cond.wet_delta_s, cond.slicks_penalty_s)
        else:
            d.reason = _reason_pit_call(d)
        # The re-rank can move a call off the analytic best: tyre
        # arithmetic alone preferred a different pit lap, and track
        # position overruled it. Say so, with the amount given up.
        if p.search.alternatives:
            analytic_best, analytic_total = p.search.alternatives[0]
            if analytic_best is not strategy:
                given_up = p.search.best_total_time_s - analytic_total
                d.reason += (
                    f" Track position moved this call: on tyre "
                    f"arithmetic alone {analytic_best.describe()} was "
                    f"{given_up:.1f} s cheaper, but the joint race sim "
                    f"prices this call cheaper once traffic is counted."
                )
    else:
        d.reason = _reason_stay_out(d)
    return d


def _has_decision(d):
    """Whether this driver has a decision worth showing at this lap."""
    if d.is_pit_call:
        return True
    if d.crossover_lap is not None and d.crossover_lap == d.lap + 1:
        return True  # crossover reached at the next lap
    if d.crossover_lap is not None and d.crossover_lap == d.lap:
        return True  # crossover just passed, still out (search overrides it)
    return False


def _compact_line(lap, decisions):
    """One-line summary for a lap with no shown decisions (no lap prefix).

    The caller adds the lap number or range. Identical consecutive
    lines are collapsed into a range when rendered.
    """
    if not decisions:
        return "no pit calls."
    upcoming = [d for d in decisions
                if d.crossover_lap is not None and d.crossover_lap > lap]
    if upcoming:
        first = min(upcoming, key=lambda d: d.crossover_lap)
        return (f"no pit calls. {len(decisions)} drivers stay "
                f"out. Earliest crossover: {first.driver} lap "
                f"{first.crossover_lap} (net {first.crossover_gain_s:+.1f} s).")
    closest = min(decisions, key=lambda d: d.net_gain_over_stint_s)
    return (f"no pit calls. {len(decisions)} drivers stay out. "
            f"No crossover before the end of any current stint; closest "
            f"to pitting is {closest.driver} (net "
            f"{closest.net_gain_over_stint_s:+.1f} s over the rest of the "
            f"stint).")


def _others_summary(lap, others):
    """Summary of the drivers not shown at a decision lap."""
    if not others:
        return ""
    upcoming = [d for d in others
                if d.crossover_lap is not None and d.crossover_lap > lap]
    if upcoming:
        first = min(upcoming, key=lambda d: d.crossover_lap)
        return (f"{len(others)} other drivers stay out; earliest crossover "
                f"among them: {first.driver} lap {first.crossover_lap} "
                f"(net {first.crossover_gain_s:+.1f} s).")
    return (f"{len(others)} other drivers stay out; no crossover before "
            f"the end of any current stint.")


def build_skeleton(prediction, params, offset_source, pit_loss_source,
                   wet_note=""):
    """Build the lap-by-lap skeleton from a RacePrediction.

    Only the prediction and the race parameters are used. The actual
    race laps are never read here, so no decision can depend on them.
    """
    total_laps = params.total_laps
    in_training = bool(getattr(params, "in_training", True))
    strategies = [(p.driver, p.search.best.describe(),
                   p.search.best_total_time_s, p.predicted_position)
                  for p in prediction.drivers]
    # Condition notes: one line at the lap a safety car / VSC starts
    # and at the rain lap, so the replay shows why the prediction
    # changed there. A note is shown even when nobody pits on that
    # lap: the condition itself is what changed.
    condition_notes = {}
    cond = params.conditions
    if cond is not None:
        for start, end, kind in cond.sc_periods:
            label = "SAFETY CAR" if kind == "SC" else "VIRTUAL SAFETY CAR"
            condition_notes[start] = (
                f"{label} laps {start}-{end}: pit loss "
                f"{cond.pit_loss_for_kind(kind):.2f} s, not "
                f"{params.pit_loss_s:.2f} s under green; laps run "
                f"{cond.sc_pace_delta_s:.2f} s slower."
            )
        if cond.rain_start_lap is not None:
            condition_notes[cond.rain_start_lap] = (
                f"RAIN from lap {cond.rain_start_lap} "
                f"({cond.rain_level}): switch to {cond.wet_compound}, "
                f"wet pace +{cond.wet_delta_s:.2f} s/lap "
                f"({cond.wet_delta_source}); dry tyres in the rain run "
                f"+{cond.slicks_penalty_s:.2f} s/lap "
                f"({cond.slicks_penalty_source})."
            )
            if cond.dry_lap is not None:
                condition_notes[cond.dry_lap] = (
                    f"DRYING: track dry enough for slicks from lap "
                    f"{cond.dry_lap} (rain ended lap {cond.rain_end_lap})."
                )
    lap_blocks = []
    n_pit_calls = 0
    for lap in range(1, total_laps):
        all_decisions = []
        for p in prediction.drivers:
            d = _driver_decision(p, params, lap)
            if d is not None:
                all_decisions.append(d)
        shown = [d for d in all_decisions if _has_decision(d)]
        others = [d for d in all_decisions if d not in shown]
        n_pit_calls += sum(1 for d in shown if d.is_pit_call)
        if shown:
            compact = _others_summary(lap, others)
        else:
            compact = _compact_line(lap, all_decisions)
        lap_blocks.append(SkeletonLapBlock(lap=lap, drivers=shown, compact=compact))
    # Lap-1 loss and traffic cost per driver, from the joint race sim
    # that produced the finishing order (see strategy.simulate_race).
    # Empty when the prediction was built without a joint sim (tests).
    traffic_note = ""
    if getattr(prediction, "race_simulation", None) is not None:
        lap1s = [p.lap1_loss_s for p in prediction.drivers]
        trafs = [p.traffic_cost_total_s for p in prediction.drivers]
        traffic_note = (
            f"Track position (joint race sim): lap-1 start loss "
            f"{min(lap1s):.1f}-{max(lap1s):.1f} s by grid "
            f"(P1 {min(lap1s):.1f} s, last {max(lap1s):.1f} s); traffic "
            f"cost {min(trafs):.1f}-{max(trafs):.1f} s per driver "
            f"({sum(trafs):.1f} s total, 0.5 s/lap within 1.0 s of a "
            f"slower car). The finishing order above is ranked by the "
            f"joint totals, not the independent search totals."
        )
    return Skeleton(
        race=prediction.race,
        total_laps=total_laps,
        in_training=in_training,
        model_note=IN_SAMPLE_NOTE if in_training else LEAVE_ONE_OUT_NOTE,
        baseline_corrected_s=params.baseline_corrected_s,
        wear_slope_raw=params.wear_slope_raw,
        wear_slope_used=params.wear_slope_used,
        wear_clipped=params.clipped,
        compound_offset_s=dict(params.compound_offset_s),
        linear_mae_s=params.linear_mae_s,
        pit_loss_s=params.pit_loss_s,
        pit_loss_source=pit_loss_source,
        offset_source=offset_source,
        wet_note=wet_note,
        strategies=strategies,
        lap_blocks=lap_blocks,
        n_pit_calls=n_pit_calls,
        condition_notes=condition_notes,
        traffic_note=traffic_note,
    )


def build_skeleton_verbose(prediction, params):
    """Every driver's decision at every lap, for the verbose table."""
    out = []
    for lap in range(1, params.total_laps):
        for p in prediction.drivers:
            d = _driver_decision(p, params, lap)
            if d is not None:
                out.append((lap, d))
    return out


def _header_lines(skeleton):
    lines = []
    lines.append(f"  {skeleton.model_note}")
    lines.append(f"  Baseline {skeleton.baseline_corrected_s:.3f} s "
                 f"(fuel-corrected, MEDIUM age 0); wear slope raw "
                 f"{skeleton.wear_slope_raw:+.4f} s/lap, used "
                 f"{skeleton.wear_slope_used:+.4f} s/lap"
                 + (" (CLIPPED from negative)" if skeleton.wear_clipped else ""))
    lines.append(f"  Compound offsets: {skeleton.compound_offset_s} "
                 "(measured from fresh-tyre laps, see README)")
    lines.append(f"  Pit loss: {skeleton.pit_loss_s:.2f} s "
                 f"({skeleton.pit_loss_source})")
    lines.append(f"  Linear MAE for this race: {skeleton.linear_mae_s:.3f} s")
    lines.append(f"  Driver pace offsets from: {skeleton.offset_source}")
    if skeleton.traffic_note:
        lines.append(f"  {skeleton.traffic_note}")
    if skeleton.wet_note:
        lines.append(f"  WARNING: {skeleton.wet_note}")
    lines.append("  How to read this: at each lap, the model knows only the "
                 "state at that lap (compound, tyre age, pace) and the race "
                 "parameters above. It does not know the actual laps after "
                 "this one. A pit call names the fresh-tyre gain, the pit "
                 "loss, and the net gain; a stay-out names the crossover "
                 "that has not been reached yet.")
    return lines


def render_skeleton(skeleton):
    """Render the skeleton as readable text (default view)."""
    lines = [f"Skeleton replay: {skeleton.race} ({skeleton.total_laps} laps)"]
    lines.extend(_header_lines(skeleton))
    lines.append("")
    lines.append("Predicted strategies:")
    for driver, desc, total, pos in skeleton.strategies:
        lines.append(f"  P{pos} {driver}: {desc} ({total:.1f} s)")
    lines.append("")
    blocks = skeleton.lap_blocks
    i = 0
    while i < len(blocks):
        block = blocks[i]
        note = skeleton.condition_notes.get(block.lap)
        if note:
            lines.append(f"  [{note}]")
        if block.drivers:
            lines.append(f"Lap {block.lap}:")
            for d in block.drivers:
                lines.append(f"  {d.driver}: {d.compound} age {d.tyre_age}, "
                             f"predicted lap {d.predicted_lap_time_s:.3f} s. "
                             f"Decision: {d.decision}.")
                lines.append(f"    {d.reason}")
            if block.compact:
                lines.append(f"  ({block.compact})")
            i += 1
            continue
        # Compact-only lap: group consecutive laps whose summary text is
        # identical, so a long quiet stretch reads as one line. A lap
        # with a condition note breaks the group, so the note is shown.
        j = i
        while (j + 1 < len(blocks) and not blocks[j + 1].drivers
               and blocks[j + 1].compact == block.compact
               and (j + 1) not in skeleton.condition_notes):
            j += 1
        if j == i:
            lines.append(f"  Lap {block.lap}: {block.compact}")
        else:
            lines.append(f"  Laps {block.lap}-{blocks[j].lap}: {block.compact}")
        i = j + 1
    return "\n".join(lines)


def render_skeleton_verbose(skeleton, all_decisions):
    """Full per-driver per-lap table (replaces the default lap blocks)."""
    lines = [f"Skeleton replay (verbose): {skeleton.race} "
             f"({skeleton.total_laps} laps)"]
    lines.extend(_header_lines(skeleton))
    lines.append("")
    lines.append("Predicted strategies:")
    for driver, desc, total, pos in skeleton.strategies:
        lines.append(f"  P{pos} {driver}: {desc} ({total:.1f} s)")
    lines.append("")
    lines.append(f"  {'Lap':>3}  {'Drv':<4} {'Compound':<7} {'Age':>3}  "
                 f"{'PredLap':>7}  {'StayOut':>7}  {'BestPit':<14} "
                 f"{'NetNext':>7}  {'Xover':>5}  Decision")
    for _, d in sorted(all_decisions, key=lambda t: (t[0], t[1].driver)):
        lines.append(
            f"  {d.lap:>3}  {d.driver:<4} {d.compound:<7} {d.tyre_age:>3}  "
            f"{d.predicted_lap_time_s:>7.3f}  {d.stay_out_next_s:>7.3f}  "
            f"{d.best_pit_compound} {d.best_pit_s:>7.3f}  "
            f"{d.net_gain_next_lap_s:>+7.3f}  "
            f"{str(d.crossover_lap or '-'):>5}  {d.decision}")
    return "\n".join(lines)

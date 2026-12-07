"""Tests for the skeleton (lap-by-lap replay) mode.

Two properties matter most, and both are tested here:
- No lookahead: the reasoning at lap N uses only the state at lap N
  and the race parameters. It must not depend on later laps, later
  stints, or the actual race result.
- Pit-call arithmetic: the fresh-tyre gain, the pit loss, and the net
  gain the skeleton reports must match a hand computation.
"""
import pytest

from tyremodel import skeleton as sk
from tyremodel import strategy as st
from tyremodel.strategy import (
    DriverPrediction,
    RaceParams,
    RacePrediction,
    SearchResult,
    simulate,
    strategy_from_stops,
)


def make_params(baseline=80.0, wear=0.05, pit_loss=25.0, total_laps=20,
                offsets=None, in_training=True):
    return RaceParams(
        race="Test Grand Prix",
        baseline_corrected_s=baseline,
        wear_slope_raw=wear,
        wear_slope_used=max(wear, 0.0),
        clipped=wear < 0,
        compound_offset_s=offsets or {"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0},
        degradation_by_compound={"MEDIUM": wear},
        linear_mae_s=0.5,
        total_laps=total_laps,
        pit_loss_s=pit_loss,
        in_training=in_training,
    )


def make_prediction(params, entries):
    """Build a RacePrediction from (driver, start_compound, offset, strategy)."""
    preds = []
    for driver, start_compound, offset, strategy in entries:
        sim = simulate(params, driver, strategy, offset)
        search = SearchResult(driver, start_compound, strategy,
                              sim.total_time_s, sim, [], 0, strategy.n_stops)
        preds.append(DriverPrediction(driver, None, start_compound, offset, search))
    preds.sort(key=lambda p: p.search.best_total_time_s)
    for i, p in enumerate(preds):
        p.predicted_position = i + 1
    return RacePrediction(params.race, params, preds, {}, params.in_training)


def test_decision_at_lap_n_ignores_later_stints():
    """No lookahead: the decision at lap N depends only on the state at
    lap N and the parameters, not on what the strategy does after lap N.

    Two strategies share the same first stint (MEDIUM laps 1-10) and
    differ only after lap 10. Their decisions at laps 5 and 9 must be
    identical: same stay-out time, same pit options, same net gain,
    same crossover, same fresh-tyre gain, same reason text.
    """
    params = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat_a = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    strat_b = strategy_from_stops("MEDIUM", [(11, "HARD"), (16, "SOFT")], 20)
    pred_a = make_prediction(params, [("VER", "MEDIUM", 0.0, strat_a)])
    pred_b = make_prediction(params, [("VER", "MEDIUM", 0.0, strat_b)])
    for lap in (5, 9):
        da = sk._driver_decision(pred_a.drivers[0], params, lap)
        db = sk._driver_decision(pred_b.drivers[0], params, lap)
        assert da is not None and db is not None
        assert da.compound == db.compound == "MEDIUM"
        assert da.tyre_age == db.tyre_age == lap
        assert da.stay_out_next_s == db.stay_out_next_s
        assert da.pit_to_s == db.pit_to_s
        assert da.net_gain_next_lap_s == db.net_gain_next_lap_s
        assert da.crossover_lap == db.crossover_lap
        assert da.crossover_gain_s == db.crossover_gain_s
        assert da.fresh_gain_s == db.fresh_gain_s
        assert da.net_gain_over_stint_s == db.net_gain_over_stint_s
        assert da.decision == db.decision
        assert da.reason == db.reason


def test_pit_call_arithmetic_matches_hand_computation():
    """Pit-call arithmetic: fresh gain, pit loss, net gain.

    Synthetic race: baseline 80.0, wear 0.5 s/lap, pit loss 25.0 s,
    offsets all zero, 20 laps. Strategy MEDIUM laps 1-10 -> HARD laps
    11-20, so the pit call is at lap 11 (decision after lap 10).
    Hand computation for the new stint (laps 11-20, 10 laps):
    - old MEDIUM at lap q has age q, fresh HARD at lap q has age q-10.
    - per-lap difference is (q - (q-10)) * 0.5 = 5.0 s.
    - gross fresh gain over 10 laps is 50.0 s; net is 50.0 - 25.0 = 25.0 s.
    One lap alone: staying out on MEDIUM age 11 costs 80 + 11*0.5 = 85.5
    corrected, + 0.03*(20-11) = 85.77 raw. Pitting to HARD age 1 costs
    80 + 1*0.5 = 80.5 corrected, + 0.27 = 80.77 raw, + 25.0 pit loss =
    105.77. Net on the lap alone is 85.77 - 105.77 = -20.0 s.
    """
    params = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    pred = make_prediction(params, [("VER", "MEDIUM", 0.0, strat)])
    d = sk._driver_decision(pred.drivers[0], params, 10)
    assert d is not None
    assert d.is_pit_call
    assert d.decision == "pit to HARD"
    assert d.pit_compound == "HARD"
    assert d.pit_loss_s == pytest.approx(25.0)
    assert d.fresh_gain_s == pytest.approx(50.0)
    assert d.net_gain_over_stint_s == pytest.approx(25.0)
    assert d.fresh_gain_s - d.pit_loss_s == pytest.approx(d.net_gain_over_stint_s)
    assert d.stay_out_next_s == pytest.approx(85.77)
    assert d.pit_to_s["HARD"] == pytest.approx(105.77)
    assert d.net_gain_next_lap_s == pytest.approx(-20.0)
    assert "50.0 s" in d.reason
    assert "25.00 s pit loss" in d.reason
    assert "net +25.0 s" in d.reason


def test_stay_out_reason_names_crossover_not_reached():
    """Stay-out reasoning names the crossover that has not been reached.

    Same synthetic race as above, but at lap 5 (mid-stint, no pit at
    lap 6). The crossover for the stint is lap 4 (from the strategy
    tests: gain at pit lap 4 is 0.5*3*17 - 25 = 0.5 > 0, at lap 3 it is
    not), which is already passed by lap 5, so the reason must say the
    crossover was already passed and the strategy stays out anyway.
    At lap 2, the crossover (lap 4) has not been reached yet, so the
    reason must name it as not reached.
    """
    params = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat = strategy_from_stops("MEDIUM", [], 20)
    pred = make_prediction(params, [("VER", "MEDIUM", 0.0, strat)])
    d2 = sk._driver_decision(pred.drivers[0], params, 2)
    assert d2 is not None
    assert d2.decision == "stay out"
    assert d2.crossover_lap == 4
    assert "Crossover is lap 4" in d2.reason
    assert "not reached yet" in d2.reason
    d5 = sk._driver_decision(pred.drivers[0], params, 5)
    assert d5 is not None
    assert d5.decision == "stay out"
    assert d5.crossover_lap == 4
    assert "already passed" in d5.reason


def test_skeleton_labels_in_sample_and_leave_one_out():
    """The header says plainly whether the model saw this race."""
    params_in = make_params(in_training=True)
    params_loo = make_params(in_training=False)
    strat = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    pred_in = make_prediction(params_in, [("VER", "MEDIUM", 0.0, strat)])
    pred_loo = make_prediction(params_loo, [("VER", "MEDIUM", 0.0, strat)])
    text_in = sk.render_skeleton(sk.build_skeleton(
        pred_in, params_in, "test", "test"))
    text_loo = sk.render_skeleton(sk.build_skeleton(
        pred_loo, params_loo, "test", "test"))
    assert "IN-SAMPLE" in text_in
    assert "LEAVE-ONE-OUT" not in text_in
    assert "LEAVE-ONE-OUT" in text_loo
    assert "IN-SAMPLE" not in text_loo


def test_default_shows_decisions_only_verbose_shows_everyone():
    """Default view shows only drivers with a decision at a lap;
    verbose shows every driver on every lap."""
    params = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    pred = make_prediction(params, [("VER", "MEDIUM", 0.0, strat),
                                    ("NOR", "MEDIUM", 0.5, strat)])
    skel = sk.build_skeleton(pred, params, "test", "test")
    text = sk.render_skeleton(skel)
    # Lap 10 has a pit call (both drivers pit at lap 11), so it is a block.
    assert "Lap 10:" in text
    assert "Decision: pit to HARD" in text
    # Quiet laps are compact lines, not driver blocks.
    assert "no pit calls" in text
    # Verbose has a row for every driver on every lap: 19 laps x 2 drivers.
    all_dec = sk.build_skeleton_verbose(pred, params)
    assert len(all_dec) == 19 * 2
    verbose_text = sk.render_skeleton_verbose(skel, all_dec)
    assert verbose_text.count("stay out") + verbose_text.count("pit to HARD") == 19 * 2


def test_skeleton_needs_no_actual_race_data():
    """The skeleton is built from the prediction and parameters only.

    No CSV, no actual laps, no classification is passed in. This is
    the structural guarantee behind no lookahead: there is no channel
    for actual future laps to reach a decision.
    """
    params = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    pred = make_prediction(params, [("VER", "MEDIUM", 0.0, strat)])
    skel = sk.build_skeleton(pred, params, "test", "test")
    assert skel.race == "Test Grand Prix"
    assert len(skel.lap_blocks) == 19
    assert skel.n_pit_calls == 1
    text = sk.render_skeleton(skel)
    assert "VER" in text
    assert "pit to HARD" in text


def test_pit_gain_matches_crossover_arithmetic():
    """pit_gain at the crossover lap equals the crossover gain."""
    params = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat = strategy_from_stops("MEDIUM", [], 20)
    sim = simulate(params, "VER", strat)
    d0 = sim.decisions[0]
    assert d0.crossover_lap == 4
    # Gain of pitting at lap 4 to the best compound over laps 4..20.
    best_compound, gain = st.best_pit_gain(params, strat.stints[0], 4, 20, 0.0)
    assert gain == pytest.approx(d0.crossover_gain_s)
    # One lap earlier the gain is not positive.
    _, gain3 = st.best_pit_gain(params, strat.stints[0], 3, 20, 0.0)
    assert gain3 <= 0

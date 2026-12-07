"""Tests for traffic and track position: lap-1 loss, traffic cost,
undercut, running order, and the traffic-aware re-rank."""
import pytest

from tyremodel import skeleton as sk
from tyremodel import strategy as st
from tyremodel.strategy import (
    DriverEntry,
    RaceParams,
    SearchResult,
    DriverPrediction,
    RacePrediction,
    UndercutEvent,
    _lap_rows,
    lap1_loss_s,
    predict_race,
    search_strategy,
    simulate,
    simulate_race,
    strategy_from_stops,
    strategy_total_time_corrected,
    traffic_cost_against_field,
    _rerank_against_field,
    _traffic_cost_for_lap,
)


def make_params(baseline=80.0, wear=0.05, pit_loss=25.0, total_laps=20,
                offsets=None):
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
    )


def test_lap1_loss_grows_with_grid_position():
    # Measured fit: loss = 2.65 + 0.40 * grid.
    assert lap1_loss_s(1) == pytest.approx(3.05)
    assert lap1_loss_s(10) == pytest.approx(6.65)
    assert lap1_loss_s(20) == pytest.approx(10.65)
    # No grid: the mean-grid loss.
    assert lap1_loss_s(None) == pytest.approx(6.9)


def test_simulate_charges_lap1_loss_on_lap_one_only():
    p = make_params(total_laps=20)
    strat = strategy_from_stops("MEDIUM", [], 20)
    sim = simulate(p, "VER", strat, driver_offset_s=0.0, lap1_loss_s=5.0)
    # Lap 1 raw: 80.05 corrected + 0.57 fuel + 5.0 start loss.
    assert sim.laps[0].raw_s == pytest.approx(85.62)
    # Lap 2 has no start loss: 80.10 corrected + 0.54 fuel.
    assert sim.laps[1].raw_s == pytest.approx(80.64)
    # Total is the no-loss total plus exactly the start loss.
    fuel_const = 0.03 * sum(20 - lap for lap in range(1, 21))
    analytic = strategy_total_time_corrected(p, strat, 0.0) + fuel_const
    assert sim.total_time_s == pytest.approx(analytic + 5.0, abs=0.05)
    assert strategy_total_time_corrected(p, strat, 0.0, 5.0) == pytest.approx(
        strategy_total_time_corrected(p, strat, 0.0) + 5.0)


def test_lap_rows_match_simulate():
    p = make_params(total_laps=20)
    strat = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    rows, total = _lap_rows(p, strat, 0.0, 3.05)
    sim = simulate(p, "VER", strat, 0.0, lap1_loss_s=3.05)
    assert len(rows) == len(sim.laps) == 20
    for row, lap in zip(rows, sim.laps):
        assert row.raw_s == lap.raw_s
        assert row.compound == lap.compound
        assert row.tyre_age == lap.tyre_age
    assert sim.total_time_s == pytest.approx(total, abs=0.01)


def test_traffic_cost_rule():
    # No cost in clean air, no cost behind a faster car, cost behind a
    # slower car within 1 s, waived from the third lap when 0.2 s/lap
    # faster (the pass is on).
    assert _traffic_cost_for_lap(2.0, 80.0, 80.5, 1) == 0.0
    assert _traffic_cost_for_lap(0.5, 80.5, 80.0, 1) == 0.0
    assert _traffic_cost_for_lap(0.5, 80.0, 80.5, 1) == pytest.approx(0.5)
    assert _traffic_cost_for_lap(0.5, 80.0, 80.5, 2) == pytest.approx(0.5)
    assert _traffic_cost_for_lap(0.5, 80.0, 80.3, 3) == 0.0
    assert _traffic_cost_for_lap(0.5, 80.0, 80.1, 3) == pytest.approx(0.5)


def test_faster_driver_behind_pays_traffic_then_passes():
    # A leads (grid 1, offset 0), B follows (grid 2, 0.3 s/lap faster).
    # Lap 1 leaves B 0.10 s behind A; B pays 0.5 s/lap on laps 2-3,
    # the pass is waived from lap 4, and B is ahead by lap 5.
    p = make_params(total_laps=20)
    strat_a = strategy_from_stops("MEDIUM", [], 20)
    strat_b = strategy_from_stops("MEDIUM", [], 20)
    plans = [("A", strat_a, 0.0, 1, lap1_loss_s(1)),
             ("B", strat_b, -0.3, 2, lap1_loss_s(2))]
    sim = simulate_race(p, plans)
    assert sim.traffic_cost_s["A"] == pytest.approx(0.0)
    assert sim.traffic_cost_s["B"] == pytest.approx(1.0)
    assert sim.laps["B"][1].traffic_cost_s == pytest.approx(0.5)  # lap 2
    assert sim.laps["B"][2].traffic_cost_s == pytest.approx(0.5)  # lap 3
    assert sim.laps["B"][3].traffic_cost_s == pytest.approx(0.0)  # lap 4, pass on
    assert sim.positions["B"] == 1
    assert sim.positions["A"] == 2
    # Joint total is the solo total plus the traffic cost.
    solo_b = simulate(p, "B", strat_b, -0.3, lap1_loss_s=lap1_loss_s(2))
    assert sim.totals_s["B"] == pytest.approx(solo_b.total_time_s + 1.0, abs=0.05)


def test_undercut_event_records_a_pass_after_a_pit():
    # Cheap pit loss (5 s) and heavy wear (0.5 s/lap) so the undercut
    # lands inside the 5-lap window: B pits at lap 6 to SOFT, rejoins
    # about 5 s behind A on old MEDIUMs, and passes A by lap 8.
    p = make_params(wear=0.5, pit_loss=5.0, total_laps=20,
                    offsets={"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.0})
    strat_a = strategy_from_stops("MEDIUM", [], 20)
    strat_b = strategy_from_stops("MEDIUM", [(6, "SOFT")], 20)
    # Same pace as A before the pit (offset 0), so B is still behind A
    # at the pit lap; the fresh SOFT plus A's worn MEDIUMs do the
    # passing after the stop.
    plans = [("A", strat_a, 0.0, 1, lap1_loss_s(1)),
             ("B", strat_b, 0.0, 2, lap1_loss_s(2))]
    sim = simulate_race(p, plans)
    events = sim.undercuts["B"]
    assert len(events) == 1
    ev = events[0]
    assert ev.pit_lap == 6
    assert ev.pit_compound == "SOFT"
    assert ev.cars_undercut == ["A"]
    assert ev.position_before == 2
    assert ev.position_after == 1
    assert ev.ahead_driver == "A"
    assert ev.ahead_compound == "MEDIUM"
    assert ev.gap_to_ahead_at_pit_s > 0  # B was behind A at the pit
    assert ev.gap_to_ahead_after_s < 0  # B is ahead 5 laps later
    assert sim.positions["B"] == 1


def test_traffic_cost_against_field_matches_joint_sim():
    # Pricing a driver against the joint sim's own field must reproduce
    # the traffic the joint sim charged: same laps, same gaps.
    p = make_params(total_laps=20)
    strat_a = strategy_from_stops("MEDIUM", [], 20)
    strat_b = strategy_from_stops("MEDIUM", [], 20)
    plans = [("A", strat_a, 0.0, 1, lap1_loss_s(1)),
             ("B", strat_b, -0.3, 2, lap1_loss_s(2))]
    sim = simulate_race(p, plans)
    cost = traffic_cost_against_field(p, strat_b, -0.3, lap1_loss_s(2), sim, "B")
    assert cost == pytest.approx(sim.traffic_cost_s["B"])
    # A strategy that pits at lap 6 still pays the same traffic for the
    # laps before the pit (laps 2-3 behind A); the pit itself rejoins
    # B into clean air, so no traffic after it.
    strat_clean = strategy_from_stops("MEDIUM", [(6, "HARD")], 20)
    cost_clean = traffic_cost_against_field(
        p, strat_clean, -0.3, lap1_loss_s(2), sim, "B")
    assert cost_clean == pytest.approx(1.0)


def test_rerank_switches_to_lower_traffic_aware_total(monkeypatch):
    # Mechanism test: the re-rank picks the candidate with the lowest
    # analytic total + traffic cost, even when that is not the
    # analytic best. Traffic costs are stubbed so the test checks the
    # plumbing, not the dynamics.
    p = make_params(total_laps=20)
    res = search_strategy(p, "VER", "MEDIUM", 0.0)
    analytic_best = res.best
    runner_up = res.alternatives[1][0]
    assert runner_up is not analytic_best
    costs = {id(analytic_best): 10.0, id(runner_up): 0.0}

    def fake_cost(params, strat, offset, loss, field, driver):
        return costs.get(id(strat), 0.0)

    monkeypatch.setattr(st, "traffic_cost_against_field", fake_cost)
    pred = DriverPrediction("VER", 1, "MEDIUM", 0.0, res)
    field = simulate_race(p, [("VER", analytic_best, 0.0, 1, 0.0)])
    _rerank_against_field(p, [pred], field)
    assert pred.search.best is runner_up


def test_predict_race_sets_joint_totals_and_traffic():
    p = make_params(total_laps=20)
    entries = [
        DriverEntry("VER", 1, "MEDIUM", -0.5),
        DriverEntry("NOR", 2, "MEDIUM", 0.0),
        DriverEntry("LAW", 3, "MEDIUM", 0.8),
    ]
    pred = predict_race(p, entries)
    assert [d.driver for d in pred.drivers] == ["VER", "NOR", "LAW"]
    assert [d.predicted_position for d in pred.drivers] == [1, 2, 3]
    assert pred.race_simulation is not None
    for d, grid in zip(pred.drivers, (1, 2, 3)):
        assert d.lap1_loss_s == pytest.approx(lap1_loss_s(grid))
        assert d.traffic_cost_total_s >= 0.0
        assert d.predicted_total_s == pytest.approx(
            pred.race_simulation.totals_s[d.driver])
    # The leader in clean air pays no traffic.
    assert pred.drivers[0].traffic_cost_total_s == pytest.approx(0.0)


def test_skeleton_pit_call_names_the_undercut():
    # A pit call whose joint-sim undercut passes a car names it.
    p = make_params(wear=0.5, pit_loss=5.0, total_laps=20,
                    offsets={"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.0})
    strat_b = strategy_from_stops("MEDIUM", [(6, "SOFT")], 20)
    sim = simulate(p, "B", strat_b, -0.3, lap1_loss_s=lap1_loss_s(2))
    search = SearchResult("B", "MEDIUM", strat_b, sim.total_time_s, sim,
                          [], 0, strat_b.n_stops)
    ev = UndercutEvent(
        driver="B", pit_lap=6, pit_compound="SOFT",
        position_before=2, position_after=1, cars_undercut=["A"],
        ahead_driver="A", ahead_compound="MEDIUM", ahead_tyre_age=5,
        gap_to_ahead_at_pit_s=0.4, gap_to_ahead_after_s=-2.1)
    pred_driver = DriverPrediction("B", 2, "MEDIUM", -0.3, search,
                                   undercut_events=[ev])
    pred = RacePrediction(p.race, p, [pred_driver], {}, True)
    d = sk._driver_decision(pred_driver, p, 5)
    assert d is not None
    assert d.is_pit_call
    assert "undercuts A" in d.reason
    assert "P2 to P1" in d.reason
    assert "0.4 s behind A" in d.reason
    assert "2.1 s ahead of A" in d.reason


def test_joint_sim_handles_missing_grid():
    p = make_params(total_laps=20)
    strat = strategy_from_stops("MEDIUM", [], 20)
    plans = [("A", strat, 0.0, None, lap1_loss_s(None)),
             ("B", strat, 0.0, 1, lap1_loss_s(1))]
    sim = simulate_race(p, plans)
    assert sim.lap1_loss_s["A"] == pytest.approx(6.9)
    assert sim.totals_s["A"] > sim.totals_s["B"]  # A loses more on lap 1
    assert sim.positions["B"] == 1

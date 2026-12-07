// F1 Tyre Degradation Model frontend.
// Loads the model JSON files by relative path and renders them.
// No build step, no server, plain JavaScript.
// Lap time formula (from strategy_model.json note):
//   predicted fuel-corrected lap time =
//   race baseline + compound offset + tyre age * wear slope.
// The wear slope is clipped at 0: negative fitted slopes are noise
// and are never used in the strategy simulation.

(function () {
  "use strict";

  var DATA = "data/";
  var BACKTESTS = [
    { file: "strategy_backtest_2023-monza.json", label: "2023 Monza" },
    { file: "strategy_backtest_2023-monza_loo.json", label: "2023 Monza (leave-one-out)" },
    { file: "strategy_backtest_2024-monza.json", label: "2024 Monza" },
    { file: "strategy_backtest_2024-monza_loo.json", label: "2024 Monza (leave-one-out)" },
    { file: "strategy_backtest_2025-monza.json", label: "2025 Monza" },
    { file: "strategy_backtest_2025-monza_loo.json", label: "2025 Monza (leave-one-out)" },
    { file: "strategy_backtest_2023-singapore-grand-prix.json", label: "2023 Singapore Grand Prix" },
    { file: "strategy_backtest_2023-singapore-grand-prix_loo.json", label: "2023 Singapore Grand Prix (leave-one-out)" },
    { file: "strategy_backtest_2023-dutch-grand-prix.json", label: "2023 Dutch Grand Prix" }
  ];
  var COMPOUNDS = [
    { name: "SOFT", color: "#c0392b" },
    { name: "MEDIUM", color: "#b7791f" },
    { name: "HARD", color: "#555555" }
  ];
  var MAX_AGE = 30;

  var strategyModel = null;
  var metrics = null;

  function fmt(n, decimals) {
    if (n === null || n === undefined || isNaN(n)) return "-";
    return Number(n).toFixed(decimals);
  }

  function fmtSigned(n, decimals) {
    if (n === null || n === undefined || isNaN(n)) return "-";
    var v = Number(n);
    return (v > 0 ? "+" : "") + v.toFixed(decimals);
  }

  function fetchJson(path) {
    return fetch(path).then(function (r) {
      if (!r.ok) throw new Error("Failed to load " + path + " (" + r.status + ")");
      return r.json();
    });
  }

  function el(id) { return document.getElementById(id); }

  // ---------- Summary ----------

  function renderSummary() {
    var mae = metrics.mae_seconds || {};
    var stats = [
      { value: fmt(mae["Linear regression"], 3) + " s", label: "Linear regression MAE" },
      { value: fmt(mae["Mean baseline"], 3) + " s", label: "Mean baseline MAE" },
      { value: fmt(mae["Neural network"], 3) + " s", label: "Neural network MAE (not used)" },
      { value: String((metrics.races || []).length), label: "Races in training" },
      { value: Number(metrics.laps_train || 0).toLocaleString("en-US"), label: "Train laps" },
      { value: Number(metrics.laps_test || 0).toLocaleString("en-US"), label: "Test laps" }
    ];
    el("summary-stats").innerHTML = stats.map(function (s) {
      return '<div class="stat"><span class="value">' + s.value +
        '</span><span class="label">' + s.label + "</span></div>";
    }).join("");
  }

  // ---------- Lap time vs tyre age chart ----------

  function predictLap(raceData, compound, age) {
    var slope = Math.max(0, raceData.wear_slope_s_per_lap || 0);
    var offset = (strategyModel.compound_offset_s || {})[compound] || 0;
    return raceData.baseline_corrected_s + offset + age * slope;
  }

  function buildChart(raceData) {
    var width = 880, height = 420;
    var padL = 64, padR = 16, padT = 16, padB = 44;
    var innerW = width - padL - padR, innerH = height - padT - padB;

    var minY = Infinity, maxY = -Infinity;
    COMPOUNDS.forEach(function (c) {
      for (var age = 0; age <= MAX_AGE; age++) {
        var v = predictLap(raceData, c.name, age);
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    });
    var pad = Math.max(0.5, (maxY - minY) * 0.15);
    minY -= pad; maxY += pad;

    function x(age) { return padL + (age / MAX_AGE) * innerW; }
    function y(v) { return padT + (1 - (v - minY) / (maxY - minY)) * innerH; }

    var svg = '<svg viewBox="0 0 ' + width + " " + height + '" role="img" aria-label="Predicted lap time versus tyre age">';
    var yStep = (maxY - minY) > 4 ? 1 : 0.5;
    for (var gv = Math.ceil(minY / yStep) * yStep; gv <= maxY; gv += yStep) {
      svg += '<line x1="' + padL + '" y1="' + y(gv) + '" x2="' + (width - padR) + '" y2="' + y(gv) +
        '" stroke="#e0e0e0" stroke-width="1"/>';
      svg += '<text x="' + (padL - 8) + '" y="' + (y(gv) + 4) + '" text-anchor="end" font-size="12" fill="#444">' +
        fmt(gv, 1) + "</text>";
    }
    for (var age = 0; age <= MAX_AGE; age += 5) {
      svg += '<line x1="' + x(age) + '" y1="' + padT + '" x2="' + x(age) + '" y2="' + (height - padB) +
        '" stroke="#e0e0e0" stroke-width="1"/>';
      svg += '<text x="' + x(age) + '" y="' + (height - padB + 20) + '" text-anchor="middle" font-size="12" fill="#444">' +
        age + "</text>";
    }
    svg += '<text x="' + (padL + innerW / 2) + '" y="' + (height - 6) +
      '" text-anchor="middle" font-size="12" fill="#444">Tyre age (laps)</text>';
    svg += '<text x="16" y="' + (padT + innerH / 2) +
      '" text-anchor="middle" font-size="12" fill="#444" transform="rotate(-90 16 ' + (padT + innerH / 2) + ')">Predicted lap time (s, fuel-corrected)</text>';

    COMPOUNDS.forEach(function (c) {
      var pts = [];
      for (var a = 0; a <= MAX_AGE; a++) {
        pts.push(x(a).toFixed(1) + "," + y(predictLap(raceData, c.name, a)).toFixed(1));
      }
      svg += '<polyline points="' + pts.join(" ") + '" fill="none" stroke="' + c.color +
        '" stroke-width="2"/>';
      [0, 10, 20, 30].forEach(function (a) {
        var v = predictLap(raceData, c.name, a);
        svg += '<circle cx="' + x(a) + '" cy="' + y(v) + '" r="3.5" fill="' + c.color + '">' +
          "<title>" + c.name + ", age " + a + ": " + fmt(v, 3) + " s</title></circle>";
      });
    });
    svg += "</svg>";

    var legend = '<div class="legend">' + COMPOUNDS.map(function (c) {
      return '<span><span class="swatch" style="background:' + c.color + '"></span>' + c.name + "</span>";
    }).join("") + "</div>";

    el("chart").innerHTML = svg + legend;
  }

  function renderRace(raceName) {
    var raceData = strategyModel.races[raceName];
    if (!raceData) return;
    var rawSlope = raceData.wear_slope_s_per_lap;
    var usedSlope = Math.max(0, rawSlope || 0);
    var clipped = rawSlope !== null && rawSlope < 0;
    var rates = raceData.degradation_by_compound_s_per_lap || {};
    el("race-info").innerHTML =
      "<p><strong>" + raceName + "</strong>: baseline " + fmt(raceData.baseline_corrected_s, 3) +
      " s, wear slope fitted " + fmtSigned(rawSlope, 4) + " s/lap, used " + fmt(usedSlope, 4) +
      " s/lap" + (clipped ? " (negative slope clipped at 0)" : "") +
      ", linear MAE " + fmt(raceData.linear_mae_s, 3) + " s.</p>";
    el("compound-rates").innerHTML =
      "<p>Per-compound degradation rates (separate fits, s/lap): Hard " + fmt(rates.HARD, 4) +
      ", Medium " + fmt(rates.MEDIUM, 4) + ", Soft " + fmt(rates.SOFT, 4) +
      ". Negative rates are shown as fitted; they are noise and are not used in the strategy simulation.</p>";
    buildChart(raceData);
  }

  function populateRaceSelect() {
    var select = el("race-select");
    var races = Object.keys(strategyModel.races);
    races.forEach(function (name) {
      var opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      select.appendChild(opt);
    });
    select.value = "2025 Monza";
    if (select.value !== "2025 Monza" && races.length) select.value = races[0];
    select.addEventListener("change", function () { renderRace(select.value); });
    renderRace(select.value);
  }

  // ---------- Accuracy table ----------

  function renderMaeTable(sortMode) {
    var rows = Object.keys(strategyModel.races).map(function (name) {
      var r = strategyModel.races[name];
      var rates = r.degradation_by_compound_s_per_lap || {};
      return {
        race: name,
        wear: r.wear_slope_s_per_lap,
        hard: rates.HARD,
        medium: rates.MEDIUM,
        soft: rates.SOFT,
        mae: r.linear_mae_s
      };
    });
    if (sortMode === "mae-asc") rows.sort(function (a, b) { return a.mae - b.mae; });
    else if (sortMode === "mae-desc") rows.sort(function (a, b) { return b.mae - a.mae; });
    else rows.sort(function (a, b) { return a.race.localeCompare(b.race); });

    el("mae-table").querySelector("tbody").innerHTML = rows.map(function (r) {
      return "<tr><td>" + r.race + "</td><td>" + fmtSigned(r.wear, 4) + "</td><td>" +
        fmt(r.hard, 4) + "</td><td>" + fmt(r.medium, 4) + "</td><td>" + fmt(r.soft, 4) +
        "</td><td>" + fmt(r.mae, 3) + "</td></tr>";
    }).join("");
  }

  // ---------- Strategy backtests ----------

  function populateBacktestSelect() {
    var select = el("backtest-select");
    BACKTESTS.forEach(function (b) {
      var opt = document.createElement("option");
      opt.value = b.file;
      opt.textContent = b.label;
      select.appendChild(opt);
    });
    select.addEventListener("change", function () { loadBacktest(select.value); });
    loadBacktest(select.value);
  }

  function loadBacktest(file) {
    el("backtest-summary").innerHTML = "<p>Loading backtest.</p>";
    el("backtest-table").querySelector("tbody").innerHTML = "";
    fetchJson(DATA + file).then(function (b) {
      var wet = b.wet_check || {};
      var top3 = b.top3_correct;
      var top3Text = top3 === null || top3 === undefined ? "-" : top3 + " of 3";
      var overlap = b.in_training
        ? "In-sample: the model was trained on this race. This is a sanity check, not a clean prediction."
        : "Leave-one-out: the model was trained without this race.";
      var wetText = wet.is_wet
        ? " Wet race, low confidence (linear MAE " + fmt(wet.linear_mae_s, 3) + " s)."
        : " Dry race (linear MAE " + fmt(wet.linear_mae_s, 3) + " s).";
      el("backtest-summary").innerHTML =
        "<p><strong>" + b.race + "</strong> (" + (b.params ? b.params.total_laps : "-") + " laps, pit loss " +
        fmt(b.params ? b.params.pit_loss_s : null, 1) + " s). " + overlap + wetText + "</p>" +
        "<p>Predicted winner: <strong>" + b.predicted_winner + "</strong>, actual winner: <strong>" +
        b.actual_winner + "</strong> " +
        (b.winner_correct
          ? '<span class="correct">correct</span>'
          : '<span class="wrong">wrong</span>') +
        ". Predicted top 3: " + (b.predicted_top3 || []).join(", ") +
        ". Actual top 3: " + (b.actual_top3 || []).join(", ") +
        ". Top 3 correct: " + top3Text + ".</p>" +
        (b.training_overlap_note ? "<p class=\"note\">" + b.training_overlap_note + "</p>" : "");

      var rows = (b.rows || []).slice().sort(function (a, c) {
        return a.predicted_position - c.predicted_position;
      });
      el("backtest-table").querySelector("tbody").innerHTML = rows.map(function (r) {
        return "<tr><td>" + r.driver + "</td><td>" + r.grid + "</td><td>" +
          fmtSigned(r.offset_s, 3) + "</td><td>" + r.predicted_position + "</td><td>" +
          r.actual_position + "</td><td>" + r.predicted_stops + "</td><td>" +
          (r.predicted_pit_laps || []).join(", ") + "</td><td>" +
          (r.predicted_compounds || []).join(" to ") + "</td><td>" + r.actual_stops + "</td><td>" +
          (r.actual_pit_laps || []).join(", ") + "</td><td>" +
          (r.actual_compounds || []).join(" to ") + "</td><td>" +
          fmt(r.total_time_error_s, 1) + "</td></tr>";
      }).join("");
    }).catch(function (err) {
      el("backtest-summary").innerHTML = "<p>Could not load " + file + ": " + err.message + "</p>";
    });
  }

  // ---------- Init ----------

  Promise.all([
    fetchJson(DATA + "strategy_model.json"),
    fetchJson(DATA + "metrics.json")
  ]).then(function (results) {
    strategyModel = results[0];
    metrics = results[1];
    renderSummary();
    populateRaceSelect();
    var sortSelect = el("sort-select");
    sortSelect.addEventListener("change", function () { renderMaeTable(sortSelect.value); });
    renderMaeTable(sortSelect.value);
    populateBacktestSelect();
  }).catch(function (err) {
    el("summary-stats").innerHTML = "<p>Could not load model data: " + err.message + "</p>";
  });
})();

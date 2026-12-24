"use strict";
/* MemROI Leaderboard pure model: validation of the Space snapshots, the MemROI
   Index (one distance-to-ideal index with three axes) and the independent axis
   sort helper. DOM-free so the same code runs in the page and under Node in
   tests/test_leaderboard_model.js.

   All prices on the page are simulated empty-cache prices from
   data/cost-simulated.json (summary v4 via tools/cost_snapshot.py); the
   judge is excluded.

   Accuracy comes solely from the independent rubric review of recorded
   values (reviewer: opencode/deepseek-v4.1-flash, 2026-12-15; honcho re-runs 2026-12-17; mnemocore v8.0.0 repeats 2026-12-24, superseding the 2026-12-22 v7.5.0 review; kyb_journal repeats 2026-12-23; ledgermind 5.10.0 repeats 2026-12-24; unified strict re-audit 2026-12-24), not from a
   human audit. */

const CANONICAL_DATASET = "memroi/memroi-benchmark";
const HISTORICAL_DATASET = "memroi/memroi-runs";
const DATASET_ALIASES = [CANONICAL_DATASET, HISTORICAL_DATASET];
const FIELDS_DEFAULT = 110;
const GENERATED_BY = "tools/cost_snapshot.py";
const SCHEMA_VERSION = 1;
const MEAN_TOLERANCE = 1e-6;
const TOTAL_TOLERANCE = 1e-8;
const INDEX_DEFAULTS = { lambda: 10, k: 1 };
const INDEX_LAMBDA_PRESETS = [2, 5, 10, 20];
const INDEX_K_PRESETS = [1, 10, 40];
const ROUNDS_TOTAL = 323;

function canonicalDataset(id) {
  return id === HISTORICAL_DATASET ? CANONICAL_DATASET : (id || CANONICAL_DATASET);
}

function isNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && !Number.isNaN(value);
}

function num(value, what) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(what + ": expected a finite number, got " + JSON.stringify(value));
  }
  if (value < 0) throw new Error(what + ": negative cost " + value);
  return value;
}

function roleOf(arm) {
  if (arm === "raw_history") return "baseline";
  if (arm === "no_memory") return "calibration";
  return "memory";
}

function validateOutcomes(lb, fo) {
  if (!fo || !Array.isArray(fo.arms)) throw new Error("field-outcomes: missing arms");
  const F = Number(fo.fields_total) || FIELDS_DEFAULT;
  if (F !== FIELDS_DEFAULT) {
    throw new Error("field-outcomes: fields_total must be " + FIELDS_DEFAULT);
  }
  if (fo.dataset != null && DATASET_ALIASES.indexOf(fo.dataset) === -1) {
    throw new Error("field-outcomes: unexpected dataset " + JSON.stringify(fo.dataset));
  }
  if (fo.dataset_revision != null && lb.dataset_revision != null &&
      fo.dataset_revision !== lb.dataset_revision) {
    throw new Error("field-outcomes: dataset_revision differs from leaderboard.json");
  }
  const byArm = new Map();
  for (const entry of fo.arms) byArm.set(entry.arm, entry);
  const out = new Map();
  for (const arm of lb.arms || []) {
    const o = byArm.get(arm.arm);
    if (!o) throw new Error("field-outcomes: missing arm " + arm.arm);
    const P = Number(o.correct_mean), W = Number(o.incorrect_mean), U = Number(o.unknown_mean);
    if (!Number.isFinite(P) || !Number.isFinite(W) || !Number.isFinite(U)) {
      throw new Error("field-outcomes: non-numeric means for " + arm.arm);
    }
    if (Math.abs(P + W + U - F) > 0.001) {
      throw new Error("field-outcomes: outcomes do not sum to " + F + " for " + arm.arm);
    }
    const expectedP = Number(arm.manual_fields_correct_mean);
    if (!Number.isFinite(expectedP) || Math.abs(P - expectedP) > 0.001) {
      throw new Error("field-outcomes: correct mean mismatch for " + arm.arm);
    }
    const repeats = Number(lb.repeats_per_arm) || 5;
    for (const key of ["correct_per_repeat", "incorrect_per_repeat", "unknown_per_repeat"]) {
      if (!Array.isArray(o[key]) || o[key].length !== repeats) {
        throw new Error("field-outcomes: " + key + " must have " + repeats + " entries for " + arm.arm);
      }
      for (let i = 0; i < repeats; i++) {
        const v = o[key][i];
        if (!isNumber(v)) {
          throw new Error("field-outcomes: invalid " + key + " values for " + arm.arm +
            ": " + key + "[" + i + "] expected a finite number, got " + JSON.stringify(v));
        }
        if (v < 0 || v > F) {
          throw new Error("field-outcomes: invalid " + key + " values for " + arm.arm +
            ": " + key + "[" + i + "] must be within 0.." + F + ", got " + v);
        }
      }
    }
    for (let i = 0; i < repeats; i++) {
      const sum = Number(o.correct_per_repeat[i]) + Number(o.incorrect_per_repeat[i]) + Number(o.unknown_per_repeat[i]);
      if (Math.abs(sum - F) > 0.001) {
        throw new Error("field-outcomes: per-repeat outcomes do not sum to " + F + " for " + arm.arm + " repeat " + (i + 1));
      }
    }
    const means = {
      correct: meanOf(o.correct_per_repeat),
      incorrect: meanOf(o.incorrect_per_repeat),
      unknown: meanOf(o.unknown_per_repeat),
    };
    if (Math.abs(means.correct - P) > 1e-6 || Math.abs(means.incorrect - W) > 1e-6 ||
        Math.abs(means.unknown - U) > 1e-6) {
      throw new Error("field-outcomes: means do not match per-repeat values for " + arm.arm);
    }
    const keys = ["correct_per_repeat", "incorrect_per_repeat", "unknown_per_repeat"];
    for (const key of keys) {
      if (typeof o[key] === "string") throw new Error("field-outcomes: " + key + " must be numbers");
    }
    out.set(arm.arm, o);
  }
  out.fields_total = F;
  return out;
}

function validateSimulated(lb, sim) {
  if (!sim || typeof sim !== "object" || Array.isArray(sim)) {
    throw new Error("cost-simulated: snapshot must be a JSON object");
  }
  if (sim.schema_version !== SCHEMA_VERSION) {
    throw new Error("cost-simulated: schema_version " + JSON.stringify(sim.schema_version) + " != " + SCHEMA_VERSION);
  }
  if (DATASET_ALIASES.indexOf(sim.dataset) === -1) {
    throw new Error("cost-simulated: dataset " + JSON.stringify(sim.dataset) + " is not " + CANONICAL_DATASET);
  }
  if (sim.dataset_revision !== lb.dataset_revision) {
    throw new Error("cost-simulated: dataset_revision differs from leaderboard.json");
  }
  if (sim.generated_by !== GENERATED_BY) {
    throw new Error("cost-simulated: generated_by must be " + GENERATED_BY + ", got " + JSON.stringify(sim.generated_by));
  }
  for (const key of ["cost_model", "derived_from", "source_tree"]) {
    if (typeof sim[key] !== "string" || !sim[key].trim()) {
      throw new Error("cost-simulated: missing provenance field " + key);
    }
  }
  const provenance = (String(sim.cost_model) + " " + String(sim.derived_from)).toLowerCase();
  if (provenance.indexOf("transcribed") !== -1 || provenance.indexOf("table") !== -1) {
    throw new Error("cost-simulated: derived_from/cost_model must not cite a transcribed table");
  }
  if (provenance.indexOf("summary v4") === -1) {
    throw new Error("cost-simulated: derived_from/cost_model must cite summary v4");
  }
  if (provenance.indexOf(String(sim.dataset_revision || "")) === -1) {
    throw new Error("cost-simulated: derived_from/cost_model must cite the dataset revision");
  }
  const expected = (lb.arms || []).map((a) => a.arm);
  const repeats = Number(lb.repeats_per_arm) || 5;
  if (!Array.isArray(sim.arms)) throw new Error("cost-simulated: missing arms list");
  const names = sim.arms.map((a) => (a && a.arm));
  if (JSON.stringify(names) !== JSON.stringify(expected)) {
    throw new Error("cost-simulated: arms differ from leaderboard.json (expected order " + expected.join(", ") + ")");
  }
  for (const entry of sim.arms) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new Error("cost-simulated: arm entry must be an object");
    }
    const arm = entry.arm;
    if (entry.repeats !== repeats) {
      throw new Error("cost-simulated: " + arm + " repeats " + JSON.stringify(entry.repeats) + " != " + repeats);
    }
    const means = {};
    for (const key of ["memory", "agent", "total"]) {
      means[key] = num(entry[key + "_usd_mean"], "cost-simulated: " + arm + " " + key + "_usd_mean");
      const values = entry[key + "_usd_per_repeat"];
      if (!Array.isArray(values) || values.length !== repeats) {
        throw new Error("cost-simulated: " + arm + " " + key + "_usd_per_repeat must list " + repeats + " prices");
      }
      const parsed = values.map((v, i) => num(v, "cost-simulated: " + arm + " " + key + "_usd_per_repeat[" + i + "]"));
      if (Math.abs(meanOf(parsed) - means[key]) > MEAN_TOLERANCE) {
        throw new Error("cost-simulated: " + arm + " " + key + "_usd_mean does not match per-repeat values");
      }
      for (const v of values) {
        if (typeof v === "boolean") throw new Error("cost-simulated: boolean price for " + arm);
      }
    }
    const ids = entry.repeat_ids;
    if (!Array.isArray(ids) || ids.length !== repeats || ids.some((v) => !Number.isInteger(v))) {
      throw new Error("cost-simulated: " + arm + " repeat_ids must be " + repeats + " integers");
    }
    const sorted = ids.slice().sort((a, b) => a - b);
    if (JSON.stringify(sorted) !== JSON.stringify(Array.from({ length: repeats }, (_, i) => i + 1))) {
      throw new Error("cost-simulated: " + arm + " repeat_ids must be 1.." + repeats);
    }
    const sources = entry.source_runs;
    if (!Array.isArray(sources) || sources.length !== repeats ||
        !sources.every((s) => typeof s === "string" && s.trim())) {
      throw new Error("cost-simulated: " + arm + " source_runs must list " + repeats + " paths");
    }
    if (new Set(sources).size !== sources.length) {
      throw new Error("cost-simulated: " + arm + " duplicate source_runs entries");
    }
    if (sources.some((s) => s.startsWith("/") || s.startsWith("\\") || /^[A-Za-z]:[\\/]/.test(s))) {
      throw new Error("cost-simulated: " + arm + " source_runs must be relative paths");
    }
    if (Math.abs(means.memory + means.agent - means.total) > TOTAL_TOLERANCE) {
      throw new Error("cost-simulated: " + arm + " memory_usd_mean + agent_usd_mean != total_usd_mean");
    }
    for (let i = 0; i < repeats; i++) {
      const mem = num(entry.memory_usd_per_repeat[i], "cost-simulated: " + arm + " memory");
      const agent = num(entry.agent_usd_per_repeat[i], "cost-simulated: " + arm + " agent");
      const total = num(entry.total_usd_per_repeat[i], "cost-simulated: " + arm + " total");
      if (Math.abs(mem + agent - total) > TOTAL_TOLERANCE) {
        throw new Error("cost-simulated: " + arm + " total_usd_per_repeat[" + i + "] != memory + agent");
      }
    }
  }
  const byArm = new Map(sim.arms.map((a) => [a.arm, a]));
  for (const arm of ["raw_history", "no_memory", "sqlite_fts5"]) {
    const entry = byArm.get(arm);
    if (!entry) continue;
    if (Number(entry.memory_usd_mean) !== 0 || entry.memory_usd_per_repeat.some((v) => Number(v) !== 0)) {
      throw new Error("cost-simulated: " + arm + " memory price must be 0");
    }
  }
  return byArm;
}

/* Optional stale-split snapshot (data/stale-split.json): per-arm stale means
   (superseded-value answers, a subset of the wrong fields) and the four-way
   presence split. This is display-only data loading: it does not enter the
   index, Q or the P + W + U validation above. Returns a Map keyed by arm
   (entry -> normalized means), with .fields_total and .arms (file order). */
function parseStaleSplit(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("stale-split: snapshot must be a JSON object");
  }
  if (!Array.isArray(raw.arms)) throw new Error("stale-split: missing arms");
  const F = raw.fields_total == null ? FIELDS_DEFAULT : Number(raw.fields_total);
  if (F !== FIELDS_DEFAULT) {
    throw new Error("stale-split: fields_total must be " + FIELDS_DEFAULT);
  }
  const byArm = new Map();
  const arms = [];
  const meanKeys = ["stale_mean", "store_only_old_mean", "both_present_mean", "neither_mean", "ambiguous_mean"];
  for (const entry of raw.arms) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry) || typeof entry.arm !== "string" || !entry.arm) {
      throw new Error("stale-split: each arm entry must have an arm name");
    }
    const out = { arm: entry.arm };
    for (const key of meanKeys) {
      const v = Number(entry[key]);
      if (!Number.isFinite(v) || v < 0 || v > F) {
        throw new Error("stale-split: " + entry.arm + " " + key + " must be a finite number within 0.." + F);
      }
      out[key] = v;
    }
    const split = out.store_only_old_mean + out.both_present_mean + out.neither_mean + out.ambiguous_mean;
    if (Math.abs(split - out.stale_mean) > 0.11) {
      throw new Error("stale-split: " + entry.arm + " split means do not sum to stale_mean");
    }
    const perRun = entry.stale_per_run;
    if (perRun != null) {
      if (!Array.isArray(perRun)) {
        throw new Error("stale-split: " + entry.arm + " stale_per_run must be an array");
      }
      out.stale_per_run = perRun.map((v, i) => {
        const n = Number(v);
        if (!Number.isFinite(n) || n < 0 || n > F) {
          throw new Error("stale-split: " + entry.arm + " stale_per_run[" + i + "] must be within 0.." + F);
        }
        return n;
      });
    } else {
      out.stale_per_run = [];
    }
    byArm.set(entry.arm, out);
    arms.push(out);
  }
  byArm.fields_total = F;
  byArm.arms = arms;
  return byArm;
}

function meanOf(arr) {
  if (!arr || !arr.length) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += Number(arr[i]);
  return s / arr.length;
}
function minOf(arr) { return Math.min.apply(null, arr); }
function maxOf(arr) { return Math.max.apply(null, arr); }

/* ---------- MemROI Index (§01): distance to the ideal memory ----------
   The ideal memory scores 100: the accuracy of raw_history (Q = 1), a local
   build at $0 (C_build = 0) and the agent cost of no_memory (C_agent = C_no).
   For each arm (F fields; mean fields P correct, W incorrect, U unknown):
     Q      = (F - U - lambda * W) / F
     agentX = C_agent / C_no                          (target 1)
     buildX = C_build / (R * k * C_no)                (target 0)
     turnX  = max(agentX + buildX, 1)                 (one agent turn with its build share)
     index  = Q > 0 ? 100 * Q / sqrt(turnX) : Q < 0 ? 100 * Q * sqrt(turnX) : 0
   R = ROUNDS_TOTAL / probes_total (323 source rounds over 24 probes: each round is
   an agent turn, probes sample those turns, memory is built once). k = agent-model
   price / memory-model price; k = 1 is the measured setting (one model for both).
   Per-repeat ranges use the same C_no, R and k. There are no medians: an arm
   depends only on its own outcomes and costs and on C_no. */

function indexValue(q, m) {
  if (q > 0) return (100 * q) / Math.sqrt(m);
  if (q < 0) return 100 * q * Math.sqrt(m);
  return 0;
}

function indexRangeOf(values) {
  return { min: minOf(values), max: maxOf(values) };
}

function compareIndexRows(a, b) {
  for (const pair of [["a", a], ["b", b]]) {
    const label = pair[0], row = pair[1];
    if (!row || typeof row !== "object" || Array.isArray(row)) {
      throw new Error("compareIndexRows: " + label + " must be an index row object");
    }
    for (const key of ["index", "Q", "turnX"]) {
      if (!isNumber(row[key])) {
        throw new Error("compareIndexRows: " + label + "." + key + " must be a finite number, got " +
          JSON.stringify(row[key]));
      }
    }
    if (typeof row.arm !== "string" || !row.arm) {
      throw new Error("compareIndexRows: " + label + ".arm must be a non-empty string");
    }
  }
  return (b.index - a.index) || (b.Q - a.Q) || (a.turnX - b.turnX) || a.arm.localeCompare(b.arm);
}

function indexArmLookup(collection, what) {
  if (collection instanceof Map) return collection;
  if (collection && typeof collection === "object" && !Array.isArray(collection) &&
      Array.isArray(collection.arms)) {
    return new Map(collection.arms.map((entry) => [entry && entry.arm, entry]));
  }
  throw new Error("memroiIndex: " + what + " must be a Map or an object with an arms list");
}

function finiteIndexNumber(value, what) {
  if (!isNumber(value)) {
    throw new Error("memroiIndex: " + what + ": expected a finite number, got " + JSON.stringify(value));
  }
  return value;
}

function indexRepeatArray(entry, key, arm, repeatCount, F, what) {
  const arr = entry ? entry[key] : undefined;
  if (!Array.isArray(arr) || arr.length === 0) {
    throw new Error("memroiIndex: " + arm + " " + key + " must be a non-empty array of finite numbers");
  }
  if (repeatCount != null && arr.length !== repeatCount) {
    throw new Error("memroiIndex: " + arm + " " + key + " must have " + repeatCount + " entries");
  }
  const out = [];
  for (let j = 0; j < arr.length; j++) {
    const v = finiteIndexNumber(arr[j], arm + " " + key + "[" + j + "]");
    if (what === "outcome") {
      if (v < 0 || v > F) {
        throw new Error("memroiIndex: " + arm + " " + key + " must be within 0.." + F + ", got " + v);
      }
    } else if (v < 0) {
      throw new Error("memroiIndex: " + arm + " " + key + " must be >= 0, got " + v);
    }
    out.push(v);
  }
  return out;
}

function indexMean(entry, key, arm, F, what) {
  const v = finiteIndexNumber(entry ? entry[key] : undefined, arm + " " + key);
  if (what === "outcome") {
    if (v < 0 || v > F) {
      throw new Error("memroiIndex: " + arm + " " + key + " must be within 0.." + F + ", got " + v);
    }
  } else if (v < 0) {
    throw new Error("memroiIndex: " + arm + " " + key + " must be >= 0, got " + v);
  }
  return v;
}

/* Biggest lever: the index of each memory arm with one axis made ideal.
   Ties keep the earlier axis: accuracy, then build, then agent. */
function leverOf(ifAccuracy, ifBuild, ifAgent) {
  let best = { axis: "accuracy", index: ifAccuracy };
  if (ifBuild > best.index) best = { axis: "build", index: ifBuild };
  if (ifAgent > best.index) best = { axis: "agent", index: ifAgent };
  return best;
}

function memroiIndex(leaderboard, outcomes, simulated, options) {
  const opts = options == null ? {} : options;
  if (typeof opts !== "object" || Array.isArray(opts)) {
    throw new Error("memroiIndex: options must be an object");
  }
  const lambda = opts.lambda == null ? INDEX_DEFAULTS.lambda : opts.lambda;
  if (!isNumber(lambda) || lambda < 1) {
    throw new Error("memroiIndex: lambda must be a finite number >= 1, got " + JSON.stringify(opts.lambda));
  }
  const k = opts.k == null ? INDEX_DEFAULTS.k : opts.k;
  if (!isNumber(k) || !(k > 0)) {
    throw new Error("memroiIndex: k must be a finite number > 0, got " + JSON.stringify(opts.k));
  }
  if (!leaderboard || typeof leaderboard !== "object" || Array.isArray(leaderboard) ||
      !Array.isArray(leaderboard.arms) || !leaderboard.arms.length) {
    throw new Error("memroiIndex: leaderboard must list arms");
  }
  if (!leaderboard.arms.some((entry) => entry && entry.arm === "no_memory")) {
    throw new Error("memroiIndex: leaderboard must list no_memory (the C_no anchor)");
  }
  const probesTotal = leaderboard.probes_total;
  if (!isNumber(probesTotal) || !(probesTotal > 0)) {
    throw new Error("memroiIndex: probes_total must be a finite number > 0, got " + JSON.stringify(probesTotal));
  }
  const outcomeByArm = indexArmLookup(outcomes, "outcomes");
  const simByArm = indexArmLookup(simulated, "simulated");
  const noMemorySim = simByArm.get("no_memory");
  if (!noMemorySim || typeof noMemorySim !== "object" || Array.isArray(noMemorySim)) {
    throw new Error("memroiIndex: missing simulated price for no_memory (the C_no anchor)");
  }
  const noMemoryAgentUsd = noMemorySim.agent_usd_mean;
  if (!isNumber(noMemoryAgentUsd) || !(noMemoryAgentUsd > 0)) {
    throw new Error("memroiIndex: no_memory agent_usd_mean (C_no) must be a finite number > 0, got " +
      JSON.stringify(noMemoryAgentUsd));
  }
  const rawFT = outcomes && outcomes.fields_total != null
    ? outcomes.fields_total
    : (leaderboard.fields_total != null ? leaderboard.fields_total : FIELDS_DEFAULT);
  if (!isNumber(rawFT) || !(rawFT > 0)) {
    throw new Error("memroiIndex: fields_total must be a positive finite number, got " + JSON.stringify(rawFT));
  }
  const F = rawFT;
  let repeats;
  if (leaderboard.repeats_per_arm != null) {
    const rawRepeats = leaderboard.repeats_per_arm;
    const n = typeof rawRepeats === "boolean" ? NaN : Number(rawRepeats);
    if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1) {
      throw new Error("memroiIndex: repeats_per_arm must be a positive integer, got " + JSON.stringify(rawRepeats));
    }
    repeats = n;
  }
  const rawRows = leaderboard.arms.map((lbArm) => {
    if (!lbArm || typeof lbArm !== "string" && typeof lbArm.arm !== "string" || !lbArm.arm) {
      throw new Error("memroiIndex: leaderboard arm entry must have a name");
    }
    const arm = lbArm.arm;
    const out = outcomeByArm.get(arm);
    if (!out) throw new Error("memroiIndex: missing outcome for " + arm);
    if (typeof out !== "object" || Array.isArray(out)) {
      throw new Error("memroiIndex: outcome for " + arm + " must be an object");
    }
    const simArm = simByArm.get(arm);
    if (!simArm) throw new Error("memroiIndex: missing simulated price for " + arm);
    if (typeof simArm !== "object" || Array.isArray(simArm)) {
      throw new Error("memroiIndex: simulated price for " + arm + " must be an object");
    }
    const pRepeat = indexRepeatArray(out, "correct_per_repeat", arm, repeats, F, "outcome");
    const repeatCount = pRepeat.length;
    const wRepeat = indexRepeatArray(out, "incorrect_per_repeat", arm, repeatCount, F, "outcome");
    const uRepeat = indexRepeatArray(out, "unknown_per_repeat", arm, repeatCount, F, "outcome");
    const buildRepeat = indexRepeatArray(simArm, "memory_usd_per_repeat", arm, repeatCount, F, "cost");
    const agentRepeat = indexRepeatArray(simArm, "agent_usd_per_repeat", arm, repeatCount, F, "cost");
    const P = indexMean(out, "correct_mean", arm, F, "outcome");
    const W = indexMean(out, "incorrect_mean", arm, F, "outcome");
    const U = indexMean(out, "unknown_mean", arm, F, "outcome");
    const C_build = indexMean(simArm, "memory_usd_mean", arm, F, "cost");
    const C_agent = indexMean(simArm, "agent_usd_mean", arm, F, "cost");
    const role = roleOf(arm);
    const statusRaw = Array.isArray(lbArm.memory_cost_status) ? lbArm.memory_cost_status : [];
    return {
      arm: arm,
      role: role,
      rank: null,
      F: F,
      repeats: repeatCount,
      P: P, W: W, U: U,
      C_build: C_build,
      C_agent: C_agent,
      localBuild: role === "memory" && statusRaw.indexOf("not_applicable") !== -1,
      pRepeat: pRepeat,
      wRepeat: wRepeat,
      uRepeat: uRepeat,
      buildRepeat: buildRepeat,
      agentRepeat: agentRepeat,
    };
  });
  const turnsPerProbe = ROUNDS_TOTAL / probesTotal;
  const buildDivisor = turnsPerProbe * k * noMemoryAgentUsd;
  const all = rawRows.map((r) => {
    const Q = (F - r.U - lambda * r.W) / F;
    const agentX = r.C_agent / noMemoryAgentUsd;
    const buildX = r.C_build / buildDivisor;
    const turnX = Math.max(agentX + buildX, 1);
    const QR = [], agentXR = [], buildXR = [], indexR = [];
    for (let j = 0; j < r.repeats; j++) {
      const qr = (F - r.uRepeat[j] - lambda * r.wRepeat[j]) / F;
      const agentXr = r.agentRepeat[j] / noMemoryAgentUsd;
      const buildXr = r.buildRepeat[j] / buildDivisor;
      QR.push(qr);
      agentXR.push(agentXr);
      buildXR.push(buildXr);
      indexR.push(indexValue(qr, Math.max(agentXr + buildXr, 1)));
    }
    r.accuracy = r.P / F;
    r.errors = r.W / F;
    r.unknown = r.U / F;
    r.Q = Q;
    r.agentX = agentX;
    r.buildX = buildX;
    r.turnX = turnX;
    r.index = indexValue(Q, turnX);
    r.indexRange = indexRangeOf(indexR);
    r.QRange = indexRangeOf(QR);
    r.agentXRange = indexRangeOf(agentXR);
    r.buildXRange = indexRangeOf(buildXR);
    r.ifAccuracy = null;
    r.ifBuild = null;
    r.ifAgent = null;
    r.lever = null;
    if (r.role === "memory") {
      r.ifAccuracy = 100 / Math.sqrt(turnX);
      r.ifBuild = indexValue(Q, Math.max(agentX, 1));
      r.ifAgent = indexValue(Q, Math.max(1 + buildX, 1));
      r.lever = leverOf(r.ifAccuracy, r.ifBuild, r.ifAgent);
    }
    r.lambda = lambda;
    r.k = k;
    return r;
  });
  const ranked = all.filter((r) => r.role === "memory").slice().sort(compareIndexRows);
  ranked.forEach((r, i) => { r.rank = i + 1; });
  const anchors = all.filter((r) => r.role !== "memory");
  return {
    rows: ranked.concat(anchors),
    ranked: ranked,
    anchors: anchors,
    lambda: lambda,
    t: 1 - 1 / lambda,
    k: k,
    fieldsTotal: F,
    roundsTotal: ROUNDS_TOTAL,
    probesTotal: probesTotal,
    turnsPerProbe: turnsPerProbe,
    noMemoryAgentUsd: noMemoryAgentUsd,
  };
}

/* sortAxisRows(rows, axis, dir): independent sorting for the §02 axis panels.
   axis "accuracy" sorts by Q (default "desc": best left); "agent" sorts by agentX
   and "build" by buildX (default "asc": best = smallest first). dir overrides the
   default. Does not mutate rows; returns a new array. Ties break by arm name. */
const AXIS_SORT_KEYS = {
  accuracy: { key: "Q", dir: "desc" },
  agent: { key: "agentX", dir: "asc" },
  build: { key: "buildX", dir: "asc" },
};

function sortAxisRows(rows, axis, dir) {
  if (!Array.isArray(rows)) {
    throw new Error("sortAxisRows: rows must be an array");
  }
  if (typeof axis !== "string" || !Object.prototype.hasOwnProperty.call(AXIS_SORT_KEYS, axis)) {
    throw new Error("sortAxisRows: axis must be \"accuracy\", \"agent\" or \"build\", got " + JSON.stringify(axis));
  }
  const key = AXIS_SORT_KEYS[axis].key;
  const direction = dir === undefined ? AXIS_SORT_KEYS[axis].dir : dir;
  if (direction !== "desc" && direction !== "asc") {
    throw new Error("sortAxisRows: dir must be \"desc\" or \"asc\", got " + JSON.stringify(dir));
  }
  const validated = rows.map((row, index) => {
    if (!row || typeof row !== "object" || Array.isArray(row)) {
      throw new Error("sortAxisRows: rows[" + index + "] must be an index row object");
    }
    if (!isNumber(row[key])) {
      throw new Error("sortAxisRows: rows[" + index + "]." + key + " must be a finite number, got " +
        JSON.stringify(row[key]));
    }
    if (typeof row.arm !== "string" || !row.arm) {
      throw new Error("sortAxisRows: rows[" + index + "].arm must be a non-empty string");
    }
    return row;
  });
  return validated.slice().sort((a, b) => {
    const va = a[key], vb = b[key];
    const cmp = va < vb ? -1 : va > vb ? 1 : 0;
    if (cmp !== 0) return direction === "desc" ? -cmp : cmp;
    return a.arm.localeCompare(b.arm);
  });
}

const model = {
  CANONICAL_DATASET, HISTORICAL_DATASET, DATASET_ALIASES, FIELDS_DEFAULT,
  GENERATED_BY, SCHEMA_VERSION,
  canonicalDataset, roleOf, meanOf, minOf, maxOf,
  validateOutcomes, validateSimulated, parseStaleSplit,
  INDEX_DEFAULTS, INDEX_LAMBDA_PRESETS, INDEX_K_PRESETS, ROUNDS_TOTAL,
  compareIndexRows, indexValue, indexRangeOf,
  memroiIndex, sortAxisRows,
};

if (typeof module !== "undefined" && module.exports) module.exports = model;
if (typeof window !== "undefined") window.MemROIModel = model;
if (typeof globalThis !== "undefined") globalThis.MemROIModel = model;

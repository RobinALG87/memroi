"use strict";
/* MemROI Leaderboard pure model: validation of the Space snapshots and the
   ROI / payback formulas. DOM-free so the same code runs in the page and
   under Node in tests/test_leaderboard_model.js.

   All prices on the page are simulated empty-cache prices from
   data/cost-simulated.json (summary v4 via tools/cost_snapshot.py); the
   judge is excluded. Booked prices from leaderboard.json are only used by
   bookedComparison() for the §04 comparison table.

   Accuracy comes solely from the independent rubric review of recorded
   values (reviewer: opencode/deepseek-v4.1-flash, 2026-12-15), not from a
   human audit. */

const CANONICAL_DATASET = "memroi/memroi-benchmark";
const HISTORICAL_DATASET = "memroi/memroi-runs";
const DATASET_ALIASES = [CANONICAL_DATASET, HISTORICAL_DATASET];
const LAYER1 = { lambda: 10, N: 10, k: 1, priceSource: "simulated" };
const FIELDS_DEFAULT = 110;
const GENERATED_BY = "tools/cost_snapshot.py";
const SCHEMA_VERSION = 1;
const MEAN_TOLERANCE = 1e-6;
const TOTAL_TOLERANCE = 1e-8;
const LAMBDA_AXIS = [1, 2, 5, 10, 20];
const INDEX_DEFAULTS = { lambda: 10, w: 0.5 };
const INDEX_LAMBDA_PRESETS = [2, 5, 10, 20];
const INDEX_W_PRESETS = [0.5, 0.75, 0.25];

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

function baselineOf(simulated, fieldsTotal, k) {
  const F = Number(fieldsTotal) || FIELDS_DEFAULT;
  const raw = (simulated.arms || []).find((a) => a.arm === "raw_history");
  if (!raw) throw new Error("cost-simulated: missing raw_history baseline");
  const C_R0 = Number(raw.agent_usd_mean);
  if (!(C_R0 > 0)) throw new Error("cost-simulated: raw_history agent_usd_mean must be > 0");
  const agentPrice = k == null ? 1 : Number(k);
  const C_R = agentPrice * C_R0;
  // V is the simulated baseline price of one field (and of abstention, lambda_A).
  const V0 = C_R0 / F;
  const V = C_R / F;
  return { F, C_R0, C_R, V0, V, CPCF_R: V, k: agentPrice, source: "simulated" };
}

function bookedBaselineOf(leaderboard, fieldsTotal, k) {
  const F = Number(fieldsTotal) || FIELDS_DEFAULT;
  const raw = (leaderboard.arms || []).find((a) => a.arm === "raw_history");
  if (!raw) throw new Error("leaderboard: missing raw_history baseline");
  const C_R0 = Number(raw.cost_agent_usd_mean);
  if (!(C_R0 > 0)) throw new Error("leaderboard: raw_history cost_agent_usd_mean must be > 0");
  const agentPrice = k == null ? 1 : Number(k);
  const C_R = agentPrice * C_R0;
  const V0 = C_R0 / F;
  const V = C_R / F;
  return { F, C_R0, C_R, V0, V, CPCF_R: V, k: agentPrice, source: "provider_bill" };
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

function meanOf(arr) {
  if (!arr || !arr.length) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += Number(arr[i]);
  return s / arr.length;
}
function minOf(arr) { return Math.min.apply(null, arr); }
function maxOf(arr) { return Math.max.apply(null, arr); }

function ceilNStar(v) {
  if (v == null || !Number.isFinite(Number(v))) return null;
  return Math.ceil(Number(v) - 1e-9);
}

/* Direct per-repeat simulated costs (already aligned to repeat_ids 1..R)
   scaled by the agent price multiplier k; C_build is never scaled. */
function perRepeatSpread(simArm, k, repeats) {
  const R = repeats || simArm.repeats || 5;
  const ids = simArm.repeat_ids || Array.from({ length: R }, (_, i) => i + 1);
  const idxByRepeat = {};
  for (let i = 0; i < ids.length; i++) idxByRepeat[ids[i]] = i;
  const build = [], agent = [], total = [];
  for (let r = 1; r <= R; r++) {
    const idx = idxByRepeat[r];
    if (idx == null) throw new Error("cost-simulated: missing repeat " + r + " for " + simArm.arm);
    const b = Number(simArm.memory_usd_per_repeat[idx]);
    const a0 = Number(simArm.agent_usd_per_repeat[idx]);
    const a = k * a0;
    build.push(b);
    agent.push(a);
    total.push(b + a);
  }
  return {
    perRepeatBuild: build,
    perRepeatAgent: agent,
    perRepeatTotal: total,
    buildRange: [minOf(build), maxOf(build)],
    agentRange: [minOf(agent), maxOf(agent)],
    totalRange: [minOf(total), maxOf(total)],
  };
}

function perRepeatRoi(rows, baseK, N, lam, k) {
  const memoryRows = rows.filter((r) => r.role === "memory");
  const ranks = new Map();
  const scored = [];
  for (const r of memoryRows) {
    const rois = [];
    for (let i = 0; i < r.repeats; i++) {
      const q = r.perRepeatQ[i];
      const c = r.perRepeatBuild[i] / N + r.perRepeatAgent[i];
      rois.push(c > 0 ? (q * baseK.V) / c - 1 : null);
    }
    r.perRepeatRoi = rois;
    rois.forEach((roi, i) => {
      if (roi == null) return;
      scored.push({ arm: r.arm, repeat: i, roi, P: r.P });
    });
  }
  for (let i = 0; i < (memoryRows[0] ? memoryRows[0].repeats : 0); i++) {
    const atRepeat = scored.filter((s) => s.repeat === i).sort((a, b) =>
      (b.roi - a.roi) || (b.P - a.P) || a.arm.localeCompare(b.arm));
    atRepeat.forEach((s, idx) => {
      if (!ranks.has(s.arm)) ranks.set(s.arm, new Array(memoryRows[0].repeats).fill(null));
      ranks.get(s.arm)[i] = idx + 1;
    });
  }
  for (const r of memoryRows) {
    r.rankPerRepeat = ranks.get(r.arm) || [];
    const vals = r.perRepeatRoi.filter((v) => v != null);
    if (vals.length) {
      r.roiRange = [minOf(vals), maxOf(vals)];
    } else {
      r.roiRange = [null, null];
    }
    const rks = r.rankPerRepeat.filter((v) => v != null);
    r.rankRange = rks.length ? [minOf(rks), maxOf(rks)] : [null, null];
  }
  return rows;
}

function deriveArm(lbArm, simArm, outcomesEntry, baseK, N, lam, k) {
  const arm = lbArm.arm;
  const F = baseK.F;
  if (!outcomesEntry) throw new Error("missing outcomes for " + arm);
  const P = Number(outcomesEntry.correct_mean);
  const W = Number(outcomesEntry.incorrect_mean);
  const U = Number(outcomesEntry.unknown_mean);
  const Q = F - U - lam * W;
  const A = F > 0 ? P / F : 0;
  const buildUsed = Number(simArm.memory_usd_mean);
  const agent0 = Number(simArm.agent_usd_mean);
  const agent = k * agent0;
  const total = buildUsed + agent;
  const role = roleOf(arm);
  const cAtN = buildUsed / N + agent;
  const cpcfAtN = P > 0 ? cAtN / P : null;
  const roi = role === "baseline" ? 0 : (cAtN > 0 ? (Q * baseK.V) / cAtN - 1 : null);
  const roiForSort = roi == null ? -Infinity : roi;
  const roiAt1 = role === "baseline" ? 0 : ((buildUsed + agent) > 0 ? (Q * baseK.V) / (buildUsed + agent) - 1 : null);
  const roiInf = role === "baseline" ? 0 : (agent > 0 ? (Q * baseK.V) / agent - 1 : null);
  const D = Q * baseK.V - agent;
  const deltaAtN = N * D - buildUsed;
  const destructive = role === "memory" && Q <= 0;
  const lambdaStar = W > 0 ? (F - U - cAtN / baseK.V) / W : null;
  const statusRaw = Array.isArray(lbArm.memory_cost_status) ? lbArm.memory_cost_status : [];
  const localBuild = role === "memory" && statusRaw.indexOf("not_applicable") !== -1;
  let nstarKind, nstarValue, nstarForSort;
  if (role === "baseline") {
    nstarKind = "baseline"; nstarValue = null; nstarForSort = Infinity;
  } else if (!(D > 0) || destructive) {
    nstarKind = "never"; nstarValue = null; nstarForSort = Infinity;
  } else if (buildUsed === 0) {
    nstarKind = "zero"; nstarValue = 0; nstarForSort = 0;
  } else {
    nstarKind = "value"; nstarValue = buildUsed / D; nstarForSort = nstarValue;
  }
  const repeats = Number(simArm.repeats) || Number(lbArm.repeats) || 5;
  const ids = simArm.repeat_ids || Array.from({ length: repeats }, (_, i) => i + 1);
  const idxByRepeat = {};
  for (let i = 0; i < ids.length; i++) idxByRepeat[ids[i]] = i;
  const outcomesPerRepeat = [];
  const perRepeatQ = [];
  const outcomes = outcomesEntry;
  for (let r = 1; r <= repeats; r++) {
    const idx = idxByRepeat[r];
    if (idx == null) throw new Error("cost-simulated: missing repeat " + r + " for " + arm);
    const outcomeIndex = r - 1;
    const o = {
      correct: Number(outcomes.correct_per_repeat[outcomeIndex]),
      wrong: Number(outcomes.incorrect_per_repeat[outcomeIndex]),
      unknown: Number(outcomes.unknown_per_repeat[outcomeIndex]),
    };
    outcomesPerRepeat.push(o);
    perRepeatQ.push(F - o.unknown - lam * o.wrong);
  }
  const spread = perRepeatSpread(simArm, k, repeats);
  const correctPerRepeat = (outcomes.correct_per_repeat || []).map((v) => Number(v));
  const correctRange = correctPerRepeat.length ? [minOf(correctPerRepeat), maxOf(correctPerRepeat)] : [P, P];
  const rawP = baseK.rawP == null ? F : baseK.rawP;
  return {
    arm: arm,
    repeats: repeats,
    role: role,
    F: F,
    P: P, W: W, U: U, Q: Q, A: A,
    buildUsed: buildUsed,
    localBuild: localBuild,
    agent0: agent0,
    agent: agent,
    total: total,
    cAtN: cAtN,
    cpcfAtN: cpcfAtN,
    roi: roi,
    roiForSort: roiForSort,
    roiAt1: roiAt1,
    roiInf: roiInf,
    deltaAtN: deltaAtN,
    D: D,
    destructive: destructive,
    lambdaStar: lambdaStar,
    nstarKind: nstarKind,
    nstarValue: nstarValue,
    nstarForSort: nstarForSort,
    correctRange: correctRange,
    perRepeatOutcomes: outcomesPerRepeat,
    perRepeatQ: perRepeatQ,
    perRepeatBuild: spread.perRepeatBuild,
    perRepeatAgent: spread.perRepeatAgent,
    perRepeatTotal: spread.perRepeatTotal,
    buildRange: spread.buildRange,
    agentRange: spread.agentRange,
    totalRange: spread.totalRange,
    perRepeatRoi: [],
    rankPerRepeat: [],
    roiRange: [null, null],
    rankRange: [null, null],
    memoryStatus: statusRaw.join(", "),
    repeatIds: ids.slice(),
    sourceRuns: Array.isArray(simArm.source_runs) ? simArm.source_runs.slice() : [],
    agentRatioRaw: baseK.C_R0 > 0 ? agent0 / baseK.C_R0 : null,
    agentVsRaw: baseK.C_R0 > 0 ? agent0 / baseK.C_R0 : null,
    agentDeltaRaw: agent - baseK.C_R,
    correctVsRaw: P - rawP,
    rank: null,
  };
}

function deriveArms(leaderboard, outcomes, simulated, N, lam, k) {
  const fieldsTotal = (outcomes && outcomes.fields_total) || FIELDS_DEFAULT;
  const base = baselineOf(simulated, fieldsTotal, k);
  const baseK = { ...base };
  const byArm = simulated.arms ? new Map(simulated.arms.map((a) => [a.arm, a])) : simulated;
  const rawOut = outcomes instanceof Map ? outcomes.get("raw_history") : (outcomes || {})["raw_history"];
  baseK.rawP = rawOut ? Number(rawOut.correct_mean) : fieldsTotal;
  const rows = leaderboard.arms.map((arm) => {
    const simArm = byArm.get(arm.arm);
    if (!simArm) throw new Error("cost-simulated: missing arm " + arm.arm);
    const o = outcomes instanceof Map ? outcomes.get(arm.arm) : (outcomes || {})[arm.arm];
    return deriveArm(arm, simArm, o, baseK, N, lam, k);
  });
  const memory = rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (b.roiForSort - a.roiForSort) || (b.P - a.P) || a.arm.localeCompare(b.arm));
  memory.forEach((r, i) => { r.rank = i + 1; });
  perRepeatRoi(rows, baseK, N, lam, k);
  for (const r of rows) {
    r.baseK = baseK;
    r.V = baseK.V;
  }
  return rows;
}

/* ---------- MemROI Index (§01): three dimensionless indices ----------
   For each arm (F fields):
     Q = (F - U - lambda * W) / F                (normalised effective fields)
     D_build = 1 + C_build / M_build             (M_* medians over the 13 memory arms)
     D_agent = 1 + C_agent / M_agent
     S_build = Q >= 0 ? 100 * Q / D_build : 100 * Q * D_build
     S_agent = same with D_agent
     I_final = Q === 0 ? 0 : sign(Q) * |S_build|^(1-w) * |S_agent|^w
   Medians M_build / M_agent are computed from the mean fields of the 13
   role === "memory" arms only (raw_history and no_memory anchors excluded).
   Per-repeat values use the same fixed medians from the mean fields.
   Headline S_build / S_agent / I_final are computed from the mean fields.
   Purely associative relative to the loaded base snapshots; independent of
   N, k, filter and sort controls. */

function median(values) {
  if (!Array.isArray(values) || !values.length) {
    throw new Error("median: expected a non-empty array of finite numbers");
  }
  const nums = [];
  for (let i = 0; i < values.length; i++) {
    if (!isNumber(values[i])) {
      throw new Error("median: values[" + i + "]: expected a finite number, got " + JSON.stringify(values[i]));
    }
    nums.push(values[i]);
  }
  nums.sort((a, b) => a - b);
  const mid = Math.floor(nums.length / 2);
  return nums.length % 2 ? nums[mid] : (nums[mid - 1] + nums[mid]) / 2;
}

function compareIndexRows(a, b) {
  for (const pair of [["a", a], ["b", b]]) {
    const label = pair[0], row = pair[1];
    if (!row || typeof row !== "object" || Array.isArray(row)) {
      throw new Error("compareIndexRows: " + label + " must be an index row object");
    }
    for (const key of ["I_final", "S_build", "S_agent"]) {
      if (!isNumber(row[key])) {
        throw new Error("compareIndexRows: " + label + "." + key + " must be a finite number, got " +
          JSON.stringify(row[key]));
      }
    }
    if (typeof row.arm !== "string" || !row.arm) {
      throw new Error("compareIndexRows: " + label + ".arm must be a non-empty string");
    }
  }
  return (b.I_final - a.I_final) || (b.S_build - a.S_build) ||
    (b.S_agent - a.S_agent) || a.arm.localeCompare(b.arm);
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

function signSafeIndex(q, d) {
  return q >= 0 ? (100 * q) / d : 100 * q * d;
}

function combineIndex(sBuild, sAgent, q, w) {
  if (q === 0) return 0;
  return Math.sign(q) * Math.pow(Math.abs(sBuild), 1 - w) * Math.pow(Math.abs(sAgent), w);
}

function indexRangeOf(values) {
  return { min: minOf(values), max: maxOf(values) };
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
  const w = opts.w == null ? INDEX_DEFAULTS.w : opts.w;
  if (!isNumber(w) || w < 0 || w > 1) {
    throw new Error("memroiIndex: w must be a finite number in [0, 1], got " + JSON.stringify(opts.w));
  }
  if (!leaderboard || typeof leaderboard !== "object" || Array.isArray(leaderboard) ||
      !Array.isArray(leaderboard.arms) || !leaderboard.arms.length) {
    throw new Error("memroiIndex: leaderboard must list arms");
  }
  const outcomeByArm = indexArmLookup(outcomes, "outcomes");
  const simByArm = indexArmLookup(simulated, "simulated");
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
  const rawAgentEntry = simByArm.get("raw_history");
  const rawAgent = rawAgentEntry && isNumber(rawAgentEntry.agent_usd_mean) && rawAgentEntry.agent_usd_mean > 0
    ? rawAgentEntry.agent_usd_mean : null;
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
  const memoryRaw = rawRows.filter((r) => r.role === "memory");
  if (!memoryRaw.length) {
    throw new Error("memroiIndex: no memory arms to compute medians");
  }
  const M_build = median(memoryRaw.map((r) => r.C_build));
  const M_agent = median(memoryRaw.map((r) => r.C_agent));
  if (!(M_build > 0)) {
    throw new Error("memroiIndex: M_build median must be > 0, got " + JSON.stringify(M_build));
  }
  if (!(M_agent > 0)) {
    throw new Error("memroiIndex: M_agent median must be > 0, got " + JSON.stringify(M_agent));
  }
  const t = 1 - 1 / lambda;
  for (const r of rawRows) {
    const Q = (F - r.U - lambda * r.W) / F;
    const D_build = 1 + r.C_build / M_build;
    const D_agent = 1 + r.C_agent / M_agent;
    const S_build = signSafeIndex(Q, D_build);
    const S_agent = signSafeIndex(Q, D_agent);
    const I_final = combineIndex(S_build, S_agent, Q, w);
    const Q_r = [], S_build_r = [], S_agent_r = [], I_final_r = [];
    for (let j = 0; j < r.repeats; j++) {
      const qr = (F - r.uRepeat[j] - lambda * r.wRepeat[j]) / F;
      const dbr = 1 + r.buildRepeat[j] / M_build;
      const dar = 1 + r.agentRepeat[j] / M_agent;
      const sbr = signSafeIndex(qr, dbr);
      const sar = signSafeIndex(qr, dar);
      Q_r.push(qr);
      S_build_r.push(sbr);
      S_agent_r.push(sar);
      I_final_r.push(combineIndex(sbr, sar, qr, w));
    }
    r.P = r.P; r.W = r.W; r.U = r.U;
    r.accuracy = r.P / F;
    r.errors = r.W / F;
    r.unknown = r.U / F;
    r.Q = Q;
    r.lambda = lambda;
    r.w = w;
    r.t = t;
    r.M_build = M_build;
    r.M_agent = M_agent;
    r.D_build = D_build;
    r.D_agent = D_agent;
    r.buildMult = r.C_build / M_build;
    r.agentMult = r.C_agent / M_agent;
    r.S_build = S_build;
    r.S_agent = S_agent;
    r.I_final = I_final;
    r.Q_r = Q_r;
    r.S_build_r = S_build_r;
    r.S_agent_r = S_agent_r;
    r.I_final_r = I_final_r;
    r.S_buildRange = indexRangeOf(S_build_r);
    r.S_agentRange = indexRangeOf(S_agent_r);
    r.I_finalRange = indexRangeOf(I_final_r);
    r.C_build_r = r.buildRepeat.slice();
    r.C_agent_r = r.agentRepeat.slice();
    r.agentRatioRaw = rawAgent != null ? r.C_agent / rawAgent : null;
    delete r.pRepeat;
    delete r.wRepeat;
    delete r.uRepeat;
    delete r.buildRepeat;
    delete r.agentRepeat;
  }
  const ranked = rawRows.filter((r) => r.role === "memory").slice().sort(compareIndexRows);
  ranked.forEach((r, i) => { r.rank = i + 1; });
  const anchors = rawRows.filter((r) => r.role !== "memory");
  return {
    rows: ranked.concat(anchors),
    ranked: ranked,
    anchors: anchors,
    medians: { build: M_build, agent: M_agent },
    lambda: lambda,
    w: w,
    t: t,
    fieldsTotal: F,
  };
}

function bookedComparison(leaderboard, outcomes, simulated, opts) {
  const o = opts || {};
  const N = o.N == null ? LAYER1.N : o.N;
  const lam = o.lambda == null ? LAYER1.lambda : o.lambda;
  const k = o.k == null ? LAYER1.k : o.k;
  const fieldsTotal = (outcomes && outcomes.fields_total) || FIELDS_DEFAULT;
  const baseBooked = bookedBaselineOf(leaderboard, fieldsTotal, k);
  const baseSim = baselineOf(simulated, fieldsTotal, k);
  const simByArm = new Map(simulated.arms.map((a) => [a.arm, a]));
  const outcomesByArm = outcomes instanceof Map ? outcomes : new Map((outcomes.arms || []).map((a) => [a.arm, a]));
  const lbref = leaderboard.arms.find((a) => a.arm === "raw_history");
  const simRef = simByArm.get("raw_history");
  const rows = leaderboard.arms.filter((a) => a.arm !== "no_memory").map((lbArm) => {
    const arm = lbArm.arm;
    const simArm = simByArm.get(arm);
    if (!simArm) throw new Error("cost-simulated: missing arm " + arm);
    const out = outcomesByArm.get(arm);
    if (!out) throw new Error("field-outcomes: missing arm " + arm);
    const P = Number(out.correct_mean), W = Number(out.incorrect_mean), U = Number(out.unknown_mean);
    const Q = fieldsTotal - U - lam * W;
    const role = roleOf(arm);
    const bookedStatus = Array.isArray(lbArm.memory_cost_status) ? lbArm.memory_cost_status : [];
    const bookedBuildRaw = lbArm.memory_cost_usd_mean;
    const bookedMissing = bookedBuildRaw == null || bookedStatus.indexOf("not_applicable") !== -1;
    const bookedLocalBuild = role === "memory" && bookedMissing;
    const buildBooked = bookedMissing ? 0 : Number(bookedBuildRaw);
    const agentBooked0 = Number(lbArm.cost_agent_usd_mean);
    const agentBooked = k * agentBooked0;
    const buildSim = Number(simArm.memory_usd_mean);
    const agentSim0 = Number(simArm.agent_usd_mean);
    const agentSim = k * agentSim0;
    const cBooked = buildBooked / N + agentBooked;
    const cSim = buildSim / N + agentSim;
    const roiBooked = role === "baseline" ? 0 : (cBooked > 0 ? (Q * baseBooked.V) / cBooked - 1 : null);
    const roiSim = role === "baseline" ? 0 : (cSim > 0 ? (Q * baseSim.V) / cSim - 1 : null);
    return {
      arm: arm,
      role: role,
      P: P,
      bookedBuild: buildBooked,
      bookedLocalBuild: bookedLocalBuild,
      simBuild: buildSim,
      bookedAgent: agentBooked,
      simAgent: agentSim,
      roiBooked: roiBooked,
      roiSim: roiSim,
      rankBooked: null,
      rankSim: null,
      localBuild: bookedLocalBuild,
    };
  });
  const rankColumn = (key) => {
    const memory = rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
      ((b[key] == null ? -Infinity : b[key]) - (a[key] == null ? -Infinity : a[key])) ||
      (b.P - a.P) || a.arm.localeCompare(b.arm));
    memory.forEach((r, i) => { r["rank" + (key === "roiBooked" ? "Booked" : "Sim")] = i + 1; });
  };
  rankColumn("roiBooked");
  rankColumn("roiSim");
  const profitable = (key) => rows.filter((r) => r.role === "memory" && r[key] > 0).length;
  const byName = new Map(rows.map((r) => [r.arm, r]));
  return {
    N: N,
    lambda: lam,
    k: k,
    fieldsTotal: fieldsTotal,
    C_R_booked: baseBooked.C_R,
    C_R_sim: baseSim.C_R,
    V_booked: baseBooked.V,
    V_sim: baseSim.V,
    bookedProfitable: profitable("roiBooked"),
    simProfitable: profitable("roiSim"),
    memoryArms: rows.filter((r) => r.role === "memory").length,
    rows: rows,
    byArm: byName,
    baseline: {
      arm: "raw_history",
      bookedBuild: 0,
      simBuild: 0,
      bookedAgent: baseBooked.C_R,
      simAgent: baseSim.C_R,
      roiBooked: 0,
      roiSim: 0,
    },
  };
}

function lambdaSensitivity(leaderboard, outcomes, simulated, N, k, lambdas) {
  const axis = lambdas || LAMBDA_AXIS;
  const results = {};
  for (const lam of axis) {
    results[lam] = deriveArms(leaderboard, outcomes, simulated, N, lam, k);
  }
  return results;
}

function verdictKind(row, N) {
  if (row.role === "baseline") return "baseline";
  if (row.role === "calibration") return "calibration";
  if (row.destructive) return "destructive";
  if (row.nstarKind === "never") return "never";
  if (row.nstarKind === "zero") return "zero-build";
  if (row.nstarValue <= 1) return "first-use";
  if (row.nstarValue <= N) return "from-reuse";
  return "not-yet";
}

function verdictText(row, N, lam) {
  if (row.role === "baseline") return "Baseline — ROI 0% by definition";
  if (row.role === "calibration") return "Calibration — not ranked (Q = 0)";
  const kind = verdictKind(row, N);
  if (kind === "destructive") return "Destroys value at λ=" + lam + " (Q ≤ 0); N* never";
  if (kind === "never") return "Never pays back (D ≤ 0)";
  if (kind === "zero-build") return "Pays back from the 1st use; C_build = $0";
  if (kind === "first-use") return "Pays back from the 1st use";
  if (kind === "from-reuse") return "Pays back from reuse " + ceilNStar(row.nstarValue);
  return "Not yet at N=" + N + " — pays back at reuse " + ceilNStar(row.nstarValue);
}

function csvCell(v) {
  const s = v == null ? "" : String(v);
  return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

function csvView(rows, layer1Rows, opts) {
  const o = opts || {};
  const horizon = o.horizon == null ? LAYER1.N : o.horizon;
  const lambda = o.lambda == null ? LAYER1.lambda : o.lambda;
  const k = o.k == null ? LAYER1.k : o.k;
  const layer1 = new Map((layer1Rows || []).map((r) => [r.arm, r]));
  const header = [
    "rank_roi", "arm", "group", "layer", "layer1_roi_at_10", "layer1_n_star", "layer1_verdict",
    "verdict", "correct_mean", "wrong_mean", "unknown_mean", "q_effective_fields",
    "lambda_error", "horizon_n", "agent_price_multiplier",
    "c_build_usd_used", "c_build_usd_mean", "agent_usd_mean", "c_agent_usd_k", "c_total_usd",
    "roi_at_1", "roi_at_n", "roi_at_inf", "n_star", "delta_usd_at_n", "cpcf_at_n", "lambda_star_at_n",
    "destructive", "local_build", "agent_pct_of_raw_history", "agent_vs_raw_history", "correct_vs_raw_history",
    "correct_min", "correct_max", "c_build_per_repeat_min", "c_build_per_repeat_max",
    "c_agent_per_repeat_min", "c_agent_per_repeat_max", "c_total_per_repeat_min", "c_total_per_repeat_max",
    "repeat_ids", "source_runs", "q_per_repeat", "roi_at_n_per_repeat", "rank_per_repeat",
  ];
  const lines = rows.map((r) => {
    const l1 = layer1.get(r.arm);
    const nstar = (r.nstarKind === "value" || r.nstarKind === "zero") ? r.nstarValue
      : (r.nstarKind === "baseline" ? "baseline" : "never");
    return [
      r.rank, r.arm, r.group, "layer2", l1 ? l1.roi : "", l1 ? (l1.nstarValue == null ? l1.nstarKind : l1.nstarValue) : "",
      l1 ? verdictText(l1, LAYER1.N, LAYER1.lambda) : "",
      verdictText(r, horizon, lambda),
      r.P, r.W, r.U, r.Q, lambda, horizon, k,
      r.buildUsed, r.buildUsed, r.agent0, r.agent, r.total,
      r.roiAt1, r.roi, r.roiInf, nstar, r.deltaAtN, r.cpcfAtN == null ? "" : r.cpcfAtN,
      r.lambdaStar == null ? "" : r.lambdaStar,
      r.destructive ? "true" : "false", r.localBuild ? "true" : "false",
      r.agentRatioRaw, r.agentRatioRaw, r.correctVsRaw,
      r.correctRange[0], r.correctRange[1],
      r.buildRange[0], r.buildRange[1],
      r.agentRange[0], r.agentRange[1],
      r.totalRange[0], r.totalRange[1],
      r.repeatIds.join("|"), r.sourceRuns.join("|"),
      r.perRepeatQ.join("|"), r.perRepeatRoi.join("|"), r.rankPerRepeat.join("|"),
    ].map(csvCell).join(",");
  });
  const safeK = String(k).replace(/[^0-9A-Za-z._-]/g, "_");
  return {
    header: header,
    lines: [header.join(",")].concat(lines),
    filename: "memroi-roi-at-n" + horizon + "-lambda" + lambda + "-agentx" + safeK + ".csv",
  };
}

const model = {
  CANONICAL_DATASET, HISTORICAL_DATASET, DATASET_ALIASES, LAYER1, FIELDS_DEFAULT,
  LAMBDA_AXIS, GENERATED_BY,
  canonicalDataset, roleOf, meanOf, minOf, maxOf, ceilNStar,
  baselineOf, bookedBaselineOf, validateOutcomes, validateSimulated,
  perRepeatSpread, perRepeatRoi, deriveArm, deriveArms,
  bookedComparison, lambdaSensitivity, verdictKind, verdictText,
  csvCell, csvView, INDEX_DEFAULTS, INDEX_LAMBDA_PRESETS, INDEX_W_PRESETS,
  median, compareIndexRows, memroiIndex,
};

if (typeof module !== "undefined" && module.exports) module.exports = model;
if (typeof window !== "undefined") window.MemROIModel = model;
if (typeof globalThis !== "undefined") globalThis.MemROIModel = model;

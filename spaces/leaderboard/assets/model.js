"use strict";
/* MemROI Leaderboard pure model: validation of the Space snapshots and the
   three dimensionless MemROI indices (S_build, S_agent, I_final), plus the
   independent plane sort helper. DOM-free so the same code runs in the page
   and under Node in tests/test_leaderboard_model.js.

   All prices on the page are simulated empty-cache prices from
   data/cost-simulated.json (summary v4 via tools/cost_snapshot.py); the
   judge is excluded.

   Accuracy comes solely from the independent rubric review of recorded
   values (reviewer: opencode/deepseek-v4.1-flash, 2026-12-15; honcho re-runs 2026-12-17), not from a
   human audit. */

const CANONICAL_DATASET = "memroi/memroi-benchmark";
const HISTORICAL_DATASET = "memroi/memroi-runs";
const DATASET_ALIASES = [CANONICAL_DATASET, HISTORICAL_DATASET];
const FIELDS_DEFAULT = 110;
const GENERATED_BY = "tools/cost_snapshot.py";
const SCHEMA_VERSION = 1;
const MEAN_TOLERANCE = 1e-6;
const TOTAL_TOLERANCE = 1e-8;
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
   sort controls. */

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

/* sortPlaneRows(rows, key, dir): independent sorting for the §02 planes.
   key is "S_build" or "S_agent"; dir is "desc" (default: best left first) or
   "asc". Does not mutate rows; returns a new array. Ties break by arm name. */
function sortPlaneRows(rows, key, dir) {
  if (!Array.isArray(rows)) {
    throw new Error("sortPlaneRows: rows must be an array");
  }
  if (key !== "S_build" && key !== "S_agent") {
    throw new Error("sortPlaneRows: key must be \"S_build\" or \"S_agent\", got " + JSON.stringify(key));
  }
  const direction = dir === undefined ? "desc" : dir;
  if (direction !== "desc" && direction !== "asc") {
    throw new Error("sortPlaneRows: dir must be \"desc\" or \"asc\", got " + JSON.stringify(dir));
  }
  const validated = rows.map((row, index) => {
    if (!row || typeof row !== "object" || Array.isArray(row)) {
      throw new Error("sortPlaneRows: rows[" + index + "] must be an index row object");
    }
    if (!isNumber(row[key])) {
      throw new Error("sortPlaneRows: rows[" + index + "]." + key + " must be a finite number, got " +
        JSON.stringify(row[key]));
    }
    if (typeof row.arm !== "string" || !row.arm) {
      throw new Error("sortPlaneRows: rows[" + index + "].arm must be a non-empty string");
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
  validateOutcomes, validateSimulated,
  INDEX_DEFAULTS, INDEX_LAMBDA_PRESETS, INDEX_W_PRESETS,
  median, compareIndexRows, signSafeIndex, combineIndex, indexRangeOf,
  memroiIndex, sortPlaneRows,
};

if (typeof module !== "undefined" && module.exports) module.exports = model;
if (typeof window !== "undefined") window.MemROIModel = model;
if (typeof globalThis !== "undefined") globalThis.MemROIModel = model;

/* Node tests for spaces/leaderboard/assets/model.js (three MemROI indices and
   the independent plane sort helper).
   Run with: node tests/test_leaderboard_model.js
   Loads the committed Space data files and cross-checks every formula,
   rank, per-repeat range, λ/w grid and validator independently. */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
await import(path.join(ROOT, "spaces/leaderboard/assets/model.js"));
const M = globalThis.MemROIModel;
if (!M) throw new Error("model.js did not register globalThis.MemROIModel");

const DATA = path.join(ROOT, "spaces/leaderboard/data");
const lb = JSON.parse(fs.readFileSync(path.join(DATA, "leaderboard.json"), "utf8"));
const fo = JSON.parse(fs.readFileSync(path.join(DATA, "field-outcomes.json"), "utf8"));
const sim = JSON.parse(fs.readFileSync(path.join(DATA, "cost-simulated.json"), "utf8"));
const F = fo.fields_total;

let passed = 0;
function ok(cond, message) {
  if (!cond) throw new Error("FAIL: " + message);
  passed += 1;
}
function approx(a, b, tol, message) {
  const ta = tol == null ? 1e-9 : tol;
  if (a == null || b == null || Math.abs(Number(a) - Number(b)) > ta) {
    throw new Error("FAIL: " + message + " (got " + a + ", expected " + b + ", tol " + ta + ")");
  }
  passed += 1;
}
function throws(fn, re, message) {
  let err = null;
  try { fn(); } catch (e) { err = e; }
  ok(err != null, message + " should throw");
  if (re) ok(re.test(String(err.message)), message + " error text: " + err.message);
}

const outcomes = M.validateOutcomes(lb, fo);
M.validateSimulated(lb, sim);
const simByArm = new Map(sim.arms.map((a) => [a.arm, a]));

/* ---------- §01–§02 MemROI indices: S_build, S_agent, I_final ---------- */
for (const fn of ["memroiIndex", "median", "compareIndexRows", "sortPlaneRows",
  "validateOutcomes", "validateSimulated", "signSafeIndex", "combineIndex", "indexRangeOf",
  "roleOf", "meanOf", "minOf", "maxOf", "canonicalDataset"]) {
  ok(typeof M[fn] === "function", fn + " exported");
}
ok(M.CANONICAL_DATASET === "memroi/memroi-benchmark" && M.FIELDS_DEFAULT === 110 &&
  M.GENERATED_BY === "tools/cost_snapshot.py", "model constants exported");
ok(M.INDEX_DEFAULTS && M.INDEX_DEFAULTS.lambda === 10 && M.INDEX_DEFAULTS.w === 0.5, "INDEX_DEFAULTS");
ok(JSON.stringify(M.INDEX_LAMBDA_PRESETS) === JSON.stringify([2, 5, 10, 20]), "INDEX_LAMBDA_PRESETS");
ok(JSON.stringify(M.INDEX_W_PRESETS) === JSON.stringify([0.5, 0.75, 0.25]), "INDEX_W_PRESETS");
for (const oldExport of ["LAYER1", "LAMBDA_AXIS", "baselineOf", "bookedBaselineOf", "ceilNStar",
  "perRepeatSpread", "perRepeatRoi", "deriveArm", "deriveArms", "bookedComparison",
  "lambdaSensitivity", "verdictKind", "verdictText", "csvCell", "csvView",
  "lowerIsBetterScore", "lowerIsBetterRepeatScore", "INDEX_RANGE_ZERO_SCORE"]) {
  ok(M[oldExport] === undefined, "old export removed: " + oldExport);
}
ok(M.signSafeIndex(0.5, 2) === 25 && M.signSafeIndex(-0.5, 2) === -100, "signSafeIndex formula");
ok(M.combineIndex(36, 49, 0.5, 0.5) === 42 && M.combineIndex(1, 1, 0, 0.5) === 0 &&
  M.combineIndex(-4, 9, -0.5, 0.5) === -6, "combineIndex formula");
ok(JSON.stringify(M.indexRangeOf([3, -2, 7])) === JSON.stringify({ min: -2, max: 7 }), "indexRangeOf");

function medianRef(values) {
  const a = values.slice().sort((x, y) => x - y);
  const m = Math.floor(a.length / 2);
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}
function rangeRef(values) { return { min: Math.min.apply(null, values), max: Math.max.apply(null, values) }; }
function signSafeRef(q, d) { return q >= 0 ? (100 * q) / d : 100 * q * d; }
function combineRef(sb, sa, q, w) {
  if (q === 0) return 0;
  return Math.sign(q) * Math.pow(Math.abs(sb), 1 - w) * Math.pow(Math.abs(sa), w);
}
function independentMemroiIndex(lbArg, foArg, simArg, opts) {
  const o = opts || {};
  const lambda = o.lambda == null ? 10 : o.lambda;
  const w = o.w == null ? 0.5 : o.w;
  const fields = foArg.fields_total;
  const outBy = new Map(foArg.arms.map((a) => [a.arm, a]));
  const simBy = new Map(simArg.arms.map((a) => [a.arm, a]));
  const rawRows = lbArg.arms.map((a) => {
    const arm = a.arm;
    const out = outBy.get(arm), sim = simBy.get(arm);
    const role = arm === "raw_history" ? "baseline" : arm === "no_memory" ? "calibration" : "memory";
    const P = out.correct_mean, W = out.incorrect_mean, U = out.unknown_mean;
    const C_build = sim.memory_usd_mean, C_agent = sim.agent_usd_mean;
    const status = Array.isArray(a.memory_cost_status) ? a.memory_cost_status : [];
    return {
      arm, role, rank: null, P, W, U, C_build, C_agent,
      localBuild: role === "memory" && status.indexOf("not_applicable") !== -1,
      out, sim,
    };
  });
  const memory = rawRows.filter((r) => r.role === "memory");
  const M_build = medianRef(memory.map((r) => r.C_build));
  const M_agent = medianRef(memory.map((r) => r.C_agent));
  const rawSim = simBy.get("raw_history");
  const rawAgent = rawSim && rawSim.agent_usd_mean > 0 ? rawSim.agent_usd_mean : null;
  for (const r of rawRows) {
    const Q = (fields - r.U - lambda * r.W) / fields;
    const D_build = 1 + r.C_build / M_build;
    const D_agent = 1 + r.C_agent / M_agent;
    const S_build = signSafeRef(Q, D_build);
    const S_agent = signSafeRef(Q, D_agent);
    const I_final = combineRef(S_build, S_agent, Q, w);
    const Q_r = [], S_build_r = [], S_agent_r = [], I_final_r = [];
    const n = r.out.correct_per_repeat.length;
    for (let j = 0; j < n; j++) {
      const qr = (fields - r.out.unknown_per_repeat[j] - lambda * r.out.incorrect_per_repeat[j]) / fields;
      const dbr = 1 + r.sim.memory_usd_per_repeat[j] / M_build;
      const dar = 1 + r.sim.agent_usd_per_repeat[j] / M_agent;
      const sbr = signSafeRef(qr, dbr), sar = signSafeRef(qr, dar);
      Q_r.push(qr); S_build_r.push(sbr); S_agent_r.push(sar);
      I_final_r.push(combineRef(sbr, sar, qr, w));
    }
    Object.assign(r, {
      F: fields, repeats: n,
      accuracy: r.P / fields, errors: r.W / fields, unknown: r.U / fields,
      Q, lambda, w, t: 1 - 1 / lambda,
      M_build, M_agent, D_build, D_agent,
      buildMult: r.C_build / M_build, agentMult: r.C_agent / M_agent,
      S_build, S_agent, I_final,
      Q_r, S_build_r, S_agent_r, I_final_r,
      S_buildRange: rangeRef(S_build_r), S_agentRange: rangeRef(S_agent_r),
      I_finalRange: rangeRef(I_final_r),
      C_build_r: r.sim.memory_usd_per_repeat.slice(),
      C_agent_r: r.sim.agent_usd_per_repeat.slice(),
      agentRatioRaw: rawAgent == null ? null : r.C_agent / rawAgent,
    });
    delete r.out; delete r.sim;
  }
  const ranked = rawRows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (b.I_final - a.I_final) || (b.S_build - a.S_build) || (b.S_agent - a.S_agent) ||
    a.arm.localeCompare(b.arm));
  ranked.forEach((r, i) => { r.rank = i + 1; });
  const anchors = rawRows.filter((r) => r.role !== "memory");
  return {
    rows: ranked.concat(anchors), ranked, anchors,
    medians: { build: M_build, agent: M_agent },
    lambda, w, t: 1 - 1 / lambda, fieldsTotal: fields,
  };
}
function compareIndexResult(got, ref, label, tol) {
  const ta = tol == null ? 1e-9 : tol;
  ok(got.ranked.length === ref.ranked.length && got.rows.length === ref.rows.length &&
    got.anchors.length === ref.anchors.length, label + " row counts");
  ok(JSON.stringify(got.ranked.map((r) => r.arm)) === JSON.stringify(ref.ranked.map((r) => r.arm)),
    label + " ranked order");
  ok(JSON.stringify(got.anchors.map((r) => r.arm)) === JSON.stringify(ref.anchors.map((r) => r.arm)),
    label + " anchors order");
  approx(got.medians.build, ref.medians.build, ta, label + " M_build");
  approx(got.medians.agent, ref.medians.agent, ta, label + " M_agent");
  approx(got.lambda, ref.lambda, 1e-12, label + " lambda");
  approx(got.w, ref.w, 1e-12, label + " w");
  approx(got.t, ref.t, 1e-12, label + " t");
  ok(got.fieldsTotal === ref.fieldsTotal, label + " fieldsTotal");
  const refBy = new Map(ref.rows.map((r) => [r.arm, r]));
  for (const r of got.rows) {
    const e = refBy.get(r.arm);
    const l = label + " " + r.arm;
    ok(r.role === e.role, l + " role");
    if (e.rank == null) ok(r.rank == null, l + " rank null");
    else ok(r.rank === e.rank, l + " rank");
    approx(r.P, e.P, ta, l + " P");
    approx(r.W, e.W, ta, l + " W");
    approx(r.U, e.U, ta, l + " U");
    approx(r.accuracy, e.accuracy, ta, l + " accuracy");
    approx(r.errors, e.errors, ta, l + " errors");
    approx(r.unknown, e.unknown, ta, l + " unknown");
    approx(r.Q, e.Q, ta, l + " Q");
    approx(r.lambda, e.lambda, 1e-12, l + " row lambda");
    approx(r.w, e.w, 1e-12, l + " row w");
    approx(r.t, e.t, 1e-12, l + " row t");
    approx(r.C_build, e.C_build, ta, l + " C_build");
    approx(r.C_agent, e.C_agent, ta, l + " C_agent");
    approx(r.M_build, e.M_build, ta, l + " M_build");
    approx(r.M_agent, e.M_agent, ta, l + " M_agent");
    approx(r.D_build, e.D_build, ta, l + " D_build");
    approx(r.D_agent, e.D_agent, ta, l + " D_agent");
    approx(r.buildMult, e.buildMult, ta, l + " buildMult");
    approx(r.agentMult, e.agentMult, ta, l + " agentMult");
    approx(r.S_build, e.S_build, ta, l + " S_build");
    approx(r.S_agent, e.S_agent, ta, l + " S_agent");
    approx(r.I_final, e.I_final, ta, l + " I_final");
    ok(r.localBuild === e.localBuild, l + " localBuild");
    if (e.agentRatioRaw == null) ok(r.agentRatioRaw == null, l + " agentRatioRaw null");
    else approx(r.agentRatioRaw, e.agentRatioRaw, ta, l + " agentRatioRaw");
    ok(Array.isArray(r.Q_r) && r.Q_r.length === e.repeats, l + " Q_r length");
    ok(Array.isArray(r.S_build_r) && r.S_build_r.length === e.repeats, l + " S_build_r length");
    ok(Array.isArray(r.S_agent_r) && r.S_agent_r.length === e.repeats, l + " S_agent_r length");
    ok(Array.isArray(r.I_final_r) && r.I_final_r.length === e.repeats, l + " I_final_r length");
    ok(Array.isArray(r.C_build_r) && r.C_build_r.length === e.repeats, l + " C_build_r length");
    ok(Array.isArray(r.C_agent_r) && r.C_agent_r.length === e.repeats, l + " C_agent_r length");
    for (let j = 0; j < e.repeats; j++) {
      approx(r.Q_r[j], e.Q_r[j], ta, l + " Q_r[" + j + "]");
      approx(r.S_build_r[j], e.S_build_r[j], ta, l + " S_build_r[" + j + "]");
      approx(r.S_agent_r[j], e.S_agent_r[j], ta, l + " S_agent_r[" + j + "]");
      approx(r.I_final_r[j], e.I_final_r[j], ta, l + " I_final_r[" + j + "]");
      approx(r.C_build_r[j], e.C_build_r[j], ta, l + " C_build_r[" + j + "]");
      approx(r.C_agent_r[j], e.C_agent_r[j], ta, l + " C_agent_r[" + j + "]");
    }
    for (const key of ["S_buildRange", "S_agentRange", "I_finalRange"]) {
      approx(r[key].min, e[key].min, ta, l + " " + key + ".min");
      approx(r[key].max, e[key].max, ta, l + " " + key + ".max");
      ok(r[key].min <= r[key].max, l + " " + key + " ordered");
    }
    ok(r.I_finalRange.min <= r.I_final && r.I_final <= r.I_finalRange.max, l + " I_final inside range");
    ok(!("A" in r) && !("B" in r) && !("G" in r) && !("I" in r) && !("iPerRepeat" in r) &&
      !("iRange" in r), l + " no old index fields");
  }
}
function meanOfArray(a) { return a.reduce((s, v) => s + v, 0) / a.length; }
function sampleSd(a) {
  const m = meanOfArray(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / (a.length - 1));
}

/* Default (λ=10, w=0.5): all 15 rows vs independent implementation */
const idx = M.memroiIndex(lb, outcomes, sim);
const idxRef = independentMemroiIndex(lb, fo, sim);
compareIndexResult(idx, idxRef, "default index", 1e-9);
ok(idx.lambda === 10 && idx.w === 0.5 && idx.t === 0.9, "default lambda/w/t");
approx(idx.medians.build, 0.29414218, 1e-9, "M_build median reference");
approx(idx.medians.agent, 0.02068598, 1e-9, "M_agent median reference");
ok(!("ranges" in idx) && !("weights" in idx) && !("reference" in idx), "old index result fields removed");
const idxBy = new Map(idx.rows.map((r) => [r.arm, r]));
const newIndexOrder = ["ledgermind", "langmem", "claude_mem", "hindsight", "honcho", "reme", "graphiti", "mem0_oss", "letta", "memobase", "sqlite_fts5", "cognee", "supermemory"];
ok(JSON.stringify(idx.ranked.map((r) => r.arm)) === JSON.stringify(newIndexOrder), "new index rank order");
ok(idx.ranked.every((r, i) => r.rank === i + 1), "ranks 1..13 without gaps");
ok(idx.anchors.length === 2 && idx.anchors.every((r) => r.rank === null), "anchors unranked");
ok(idx.rows.length === 15, "15 index rows");

/* Control points (λ=10, w=0.5) from the plan */
const controlI = {
  ledgermind: 42.083, langmem: 40.989, claude_mem: 38.835, hindsight: 32.846,
  honcho: 17.176, reme: 11.052, graphiti: 10.030, mem0_oss: 9.266,
  letta: 7.780, memobase: -2.089, sqlite_fts5: -6.142, cognee: -60.016,
  supermemory: -751.512, raw_history: 27.949, no_memory: 0,
};
for (const [arm, expected] of Object.entries(controlI)) {
  approx(idxBy.get(arm).I_final, expected, 0.002, arm + " control I_final");
}
const ctrl = {
  ledgermind: { S_build: 44.340, S_agent: 39.940, Qpct: 78.727, buildMult: 0.776, agentMult: 0.971 },
  langmem: { S_build: 38.592, S_agent: 43.534, Qpct: 82.545 },
  claude_mem: { S_build: 38.651, S_agent: 39.021, Qpct: 93.091 },
  hindsight: { S_build: 31.557, S_agent: 34.188, Qpct: 55.818 },
  sqlite_fts5: { S_build: -4.364, S_agent: -8.644, C_build: 0 },
  supermemory: { S_build: -815.590, S_agent: -692.468, Qpct: -184.909 },
};
for (const [arm, e] of Object.entries(ctrl)) {
  const r = idxBy.get(arm);
  if (e.S_build != null) approx(r.S_build, e.S_build, 0.002, arm + " control S_build");
  if (e.S_agent != null) approx(r.S_agent, e.S_agent, 0.002, arm + " control S_agent");
  if (e.Qpct != null) approx(100 * r.Q, e.Qpct, 0.002, arm + " control Q %");
  if (e.buildMult != null) approx(r.buildMult, e.buildMult, 0.002, arm + " control buildMult");
  if (e.agentMult != null) approx(r.agentMult, e.agentMult, 0.002, arm + " control agentMult");
  if (e.C_build != null) approx(r.C_build, e.C_build, 1e-12, arm + " control C_build");
}
const rawIdx = idxBy.get("raw_history"), noIdx = idxBy.get("no_memory");
approx(rawIdx.I_final, 27.949, 0.002, "raw_history I_final");
approx(rawIdx.S_build, 100, 1e-9, "raw_history S_build");
approx(rawIdx.S_agent, 7.811, 0.002, "raw_history S_agent");
approx(rawIdx.Q, 1, 1e-12, "raw_history Q");
approx(rawIdx.D_build, 1, 1e-12, "raw_history D_build");
approx(rawIdx.D_agent, 12.802, 0.002, "raw_history D_agent");
ok(noIdx.I_final === 0 && noIdx.S_build === 0 && noIdx.S_agent === 0 && noIdx.Q === 0, "no_memory Q=0 -> I_final=0");
ok(idxBy.get("sqlite_fts5").localBuild === true && idxBy.get("sqlite_fts5").C_build === 0, "sqlite local build C_build=0");
ok(idxBy.get("ledgermind").localBuild === false, "ledgermind not localBuild");
const rawPct = idxBy.get("ledgermind").agentRatioRaw;
approx(rawPct, simByArm.get("ledgermind").agent_usd_mean / simByArm.get("raw_history").agent_usd_mean, 1e-12, "agentRatioRaw");
approx(idxBy.get("raw_history").agentRatioRaw, 1, 1e-12, "raw_history agentRatioRaw 100%");

/* λ/w grid vs independent implementation */
for (const lam of [2, 5, 10, 20]) {
  for (const w of [0.25, 0.5, 0.75]) {
    const got = M.memroiIndex(lb, outcomes, sim, { lambda: lam, w });
    const ref = independentMemroiIndex(lb, fo, sim, { lambda: lam, w });
    compareIndexResult(got, ref, "index λ=" + lam + " w=" + w, 1e-9);
  }
}
/* λ=1 is a valid custom setting (t=0) */
const idxLam1 = M.memroiIndex(lb, outcomes, sim, { lambda: 1, w: 0.5 });
ok(idxLam1.lambda === 1 && idxLam1.t === 0, "λ=1 t=0 accepted");
compareIndexResult(idxLam1, independentMemroiIndex(lb, fo, sim, { lambda: 1, w: 0.5 }), "index λ=1", 1e-9);
ok(Number.isFinite(idxLam1.ranked[0].I_final), "λ=1 finite index");

/* Raw_history w behaviour and no_memory=0 for any w */
for (const [w, expected] of [[0.25, 52.867], [0.5, 27.949], [0.75, 14.776]]) {
  const res = M.memroiIndex(lb, outcomes, sim, { lambda: 10, w });
  approx(res.rows.find((r) => r.arm === "raw_history").I_final, expected, 0.002, "raw_history w=" + w);
  ok(res.rows.find((r) => r.arm === "no_memory").I_final === 0, "no_memory 0 at w=" + w);
}
/* λ effects */
for (const [lam, expected] of [[2, 6.397], [5, -215.77], [10, -751.512], [20, -1822.99]]) {
  const res = M.memroiIndex(lb, outcomes, sim, { lambda: lam, w: 0.5 });
  approx(res.rows.find((r) => r.arm === "supermemory").I_final, expected, 0.05, "supermemory λ=" + lam);
}
const lam2Idx = M.memroiIndex(lb, outcomes, sim, { lambda: 2, w: 0.5 });
ok(lam2Idx.rows.find((r) => r.arm === "supermemory").I_final > 0, "supermemory positive at λ=2");
const lam20Idx = M.memroiIndex(lb, outcomes, sim, { lambda: 20, w: 0.5 });
ok(lam20Idx.ranked[0].arm === "claude_mem", "λ=20 top-1 claude_mem");
approx(lam20Idx.ranked[0].I_final, 36.56, 0.01, "λ=20 claude_mem I_final");
approx(lam20Idx.rows.find((r) => r.arm === "ledgermind").I_final, 31.39, 0.01, "λ=20 ledgermind I_final");

/* Per-repeat statistics of the top 4 (λ=10, w=0.5), sample SD, headline from mean fields */
const perRepeatControl = {
  ledgermind: {
    S_build: [39.488, 44.338, 50.724, 4.514],
    S_agent: [34.906, 39.945, 44.185, 3.956],
    I_final: [37.127, 42.080, 47.342, 4.171],
  },
  langmem: {
    S_build: [36.904, 38.582, 41.581, 2.016],
    S_agent: [40.096, 43.552, 47.259, 2.835],
    I_final: [38.467, 40.990, 44.329, 2.384],
  },
  claude_mem: {
    S_build: [36.846, 38.654, 41.111, 1.973],
    S_agent: [35.759, 39.068, 41.957, 2.728],
    I_final: [36.405, 38.858, 41.532, 2.320],
  },
  hindsight: {
    S_build: [26.925, 31.557, 38.264, 4.694],
    S_agent: [28.629, 34.226, 41.655, 5.375],
    I_final: [27.764, 32.864, 39.924, 5.021],
  },
};
for (const [arm, stats] of Object.entries(perRepeatControl)) {
  const r = idxBy.get(arm);
  for (const [key, arrKey] of [["S_build", "S_build_r"], ["S_agent", "S_agent_r"], ["I_final", "I_final_r"]]) {
    const vals = r[arrKey];
    approx(Math.min(...vals), stats[key][0], 0.005, arm + " " + key + " min");
    approx(meanOfArray(vals), stats[key][1], 0.005, arm + " " + key + " mean");
    approx(Math.max(...vals), stats[key][2], 0.005, arm + " " + key + " max");
    approx(sampleSd(vals), stats[key][3], 0.005, arm + " " + key + " sample SD");
  }
}
/* Headline from mean fields, not mean(I_r); top-3 ranges overlap */
const led = idxBy.get("ledgermind");
ok(Math.abs(meanOfArray(led.I_final_r) - led.I_final) > 1e-4, "headline I_final is not mean(I_r)");
approx(led.I_final, 42.083, 0.002, "headline ledgermind from mean fields");
const overlap = (a, b) => a.min <= b.max && b.min <= a.max;
const rLed = led.I_finalRange, rLang = idxBy.get("langmem").I_finalRange, rClaude = idxBy.get("claude_mem").I_finalRange;
ok(overlap(rLed, rLang) && overlap(rLed, rClaude) && overlap(rLang, rClaude), "top-3 I_final ranges overlap");
ok(overlap(idxBy.get("hindsight").I_finalRange, rClaude), "hindsight range overlaps claude_mem range");

/* Synthetic flat / equal-cost / zero-build / Q=0 / negative-Q rows */
const synthLb = {
  fields_total: 110,
  repeats_per_arm: 5,
  arms: [
    { arm: "raw_history", memory_cost_status: ["not_applicable"] },
    { arm: "a", memory_cost_status: ["not_applicable"] },
    { arm: "b", memory_cost_status: ["metered_proxy"] },
    { arm: "z", memory_cost_status: ["metered_proxy"] },
    { arm: "no_memory", memory_cost_status: ["not_applicable"] },
  ],
};
function synthOutcome(arm, P, W, U, pRep) {
  return {
    arm,
    correct_mean: P, incorrect_mean: W, unknown_mean: U,
    correct_per_repeat: pRep || [P, P, P, P, P],
    incorrect_per_repeat: [W, W, W, W, W],
    unknown_per_repeat: [U, U, U, U, U],
  };
}
const synthFo = {
  fields_total: 110,
  arms: [
    synthOutcome("raw_history", 110, 0, 0),
    synthOutcome("a", 55, 0, 55),         // Q = 0.5
    synthOutcome("b", 22, 44, 44),        // Q = (110 - 44 - 10*44)/110 = -3.4
    synthOutcome("z", 99, 11, 0),         // Q = 0 at λ=10
    synthOutcome("no_memory", 0, 0, 110),
  ],
};
function synthSimArm(arm, build, agent) {
  return {
    arm,
    memory_usd_mean: build, agent_usd_mean: agent,
    memory_usd_per_repeat: [build, build, build, build, build],
    agent_usd_per_repeat: [agent, agent, agent, agent, agent],
  };
}
const synthSim = {
  arms: [
    synthSimArm("raw_history", 0, 5),
    synthSimArm("a", 0, 1),      // zero build, local build
    synthSimArm("b", 0.2, 10),   // equal build to z? b build 0.2; equal cost a? we test equal agent/different; use z 0.4
    synthSimArm("z", 0.4, 100),
    synthSimArm("no_memory", 0, 0),
  ],
};
const synthIdx = M.memroiIndex(synthLb, synthFo, synthSim, { lambda: 10, w: 0.5 });
const synthRef = independentMemroiIndex(synthLb, synthFo, synthSim, { lambda: 10, w: 0.5 });
compareIndexResult(synthIdx, synthRef, "synthetic index", 1e-12);
approx(synthIdx.medians.build, 0.2, 1e-12, "synthetic M_build excludes anchors");
approx(synthIdx.medians.agent, 10, 1e-12, "synthetic M_agent excludes anchors");
const synBy = new Map(synthIdx.rows.map((r) => [r.arm, r]));
const synA = synBy.get("a"), synB = synBy.get("b"), synZ = synBy.get("z");
approx(synA.Q, 0.5, 1e-12, "synthetic a Q");
approx(synA.D_build, 1, 1e-12, "synthetic zero-build D_build");
ok(synA.localBuild === true && synA.C_build === 0, "synthetic zero build localBuild");
approx(synB.Q, -3.4, 1e-12, "synthetic negative Q");
ok(synB.S_build < 0 && synB.S_agent < 0 && synB.I_final < 0, "synthetic negative Q stays negative");
approx(synZ.Q, 0, 1e-12, "synthetic Q=0");
ok(synZ.I_final === 0 && synZ.S_build === 0 && synZ.S_agent === 0, "synthetic Q=0 -> I_final=0");
ok(synZ.I_finalRange.min === 0 && synZ.I_finalRange.max === 0, "synthetic Q=0 per-repeat range 0");
ok(synBy.get("no_memory").I_final === 0 && synBy.get("no_memory").rank === null, "synthetic no_memory 0 unranked");
ok(synA.rank === 1 && synZ.rank === 2 && synB.rank === 3, "synthetic ranks sorted by I_final");
ok(synA.I_finalRange.min === synA.I_final && synA.I_finalRange.max === synA.I_final, "flat per-repeat range equals headline");
/* Equal-cost synthetic: equal build/agent costs for two memory arms -> equal D and S */
const eqSim = {
  arms: [
    synthSimArm("raw_history", 0, 2),
    synthSimArm("a", 0.5, 1),
    synthSimArm("b", 0.5, 1),
    synthSimArm("no_memory", 0, 0),
  ],
};
const eqLb = { fields_total: 110, repeats_per_arm: 5, arms: [
  { arm: "raw_history" }, { arm: "a" }, { arm: "b" }, { arm: "no_memory" },
] };
const eqFo = { fields_total: 110, arms: [
  synthOutcome("raw_history", 110, 0, 0),
  synthOutcome("a", 55, 0, 55),
  synthOutcome("b", 55, 0, 55),
  synthOutcome("no_memory", 0, 0, 110),
] };
const eqIdx = M.memroiIndex(eqLb, eqFo, eqSim);
const eqA = eqIdx.rows.find((r) => r.arm === "a"), eqB = eqIdx.rows.find((r) => r.arm === "b");
approx(eqA.D_build, eqB.D_build, 1e-12, "equal-cost D_build equal");
approx(eqA.S_build, eqB.S_build, 1e-12, "equal-cost S_build equal");
approx(eqA.I_final, eqB.I_final, 1e-12, "equal-cost I_final equal");
ok(eqA.rank === 1 && eqB.rank === 2, "equal-cost tie-break by arm (a before b)");
compareIndexResult(eqIdx, independentMemroiIndex(eqLb, eqFo, eqSim), "equal-cost index", 1e-12);

/* median helper */
ok(M.median([3, 1, 2]) === 2, "median odd");
ok(M.median([1, 2, 3, 4]) === 2.5, "median even average");
ok(M.median([5]) === 5, "median single");
throws(() => M.median([]), /non-empty/, "median empty");
throws(() => M.median([1, NaN]), /finite/, "median NaN");
throws(() => M.median([1, "2"]), /finite/, "median string");
throws(() => M.median(null), /non-empty/, "median null");

/* Dynamic data: changing supermemory build changes medians? and matches independent */
const mutatedSim = cloneSim();
const supEntry = mutatedSim.arms.find((a) => a.arm === "supermemory");
for (let i = 0; i < 5; i++) {
  supEntry.memory_usd_per_repeat[i] = 0.1;
  supEntry.total_usd_per_repeat[i] = 0.1 + supEntry.agent_usd_per_repeat[i];
}
supEntry.memory_usd_mean = 0.1;
supEntry.total_usd_mean = 0.1 + supEntry.agent_usd_mean;
M.validateSimulated(lb, mutatedSim);
const mutatedIdx = M.memroiIndex(lb, outcomes, mutatedSim);
compareIndexResult(mutatedIdx, independentMemroiIndex(lb, fo, mutatedSim), "mutated index", 1e-9);
ok(mutatedIdx.rows.find((r) => r.arm === "supermemory").I_final !== idxBy.get("supermemory").I_final,
  "mutated prices change index");
ok(mutatedIdx.ranked.every((r, i) => r.rank === i + 1), "mutated ranks contiguous");
const mutatedSup = mutatedIdx.rows.find((r) => r.arm === "supermemory");
ok(mutatedSup.S_build > idxBy.get("supermemory").S_build, "mutated cheaper build raises S_build (less negative)");

/* Validation errors: all prefixed memroiIndex: */
const flatLb = { fields_total: 110, repeats_per_arm: 5, arms: synthLb.arms };
const flatFo = synthFo;
const flatSim = synthSim;
const cloneFlatOutcomes = () => JSON.parse(JSON.stringify(flatFo));
const cloneFlatSim = () => JSON.parse(JSON.stringify(flatSim));
const cloneFlatLb = () => JSON.parse(JSON.stringify(flatLb));
function memroiThrows(fn, re, message) {
  let err = null;
  try { fn(); } catch (e) { err = e; }
  ok(err != null, message + " should throw");
  if (err) {
    ok(/^memroiIndex:/.test(String(err.message)), message + " prefix memroiIndex: (" + err.message + ")");
    if (re) ok(re.test(String(err.message)), message + " error text: " + err.message);
  }
}
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: 0.5 }), /lambda/, "lambda < 1");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: NaN }), /lambda/, "lambda NaN");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: "10" }), /lambda/, "lambda string");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: true }), /lambda/, "lambda boolean");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { w: -0.1 }), /w/, "w below 0");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { w: 1.1 }), /w/, "w above 1");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { w: NaN }), /w/, "w NaN");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { w: "0.5" }), /w/, "w string");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, "bad"), /options/, "options not object");
memroiThrows(() => M.memroiIndex(null, flatFo, flatSim), /leaderboard/, "missing leaderboard");
memroiThrows(() => M.memroiIndex(lb, outcomes, { arms: "nope" }), /Map or an object/, "malformed simulated");
memroiThrows(() => M.memroiIndex(lb, { arms: "nope" }, sim), /Map or an object/, "malformed outcomes");
const badIdxOutcomes = JSON.parse(JSON.stringify(fo));
badIdxOutcomes.arms = badIdxOutcomes.arms.filter((a) => a.arm !== "ledgermind");
memroiThrows(() => M.memroiIndex(lb, badIdxOutcomes, sim), /missing outcome/, "index missing outcome");
const badIdxSim = JSON.parse(JSON.stringify(sim));
badIdxSim.arms = badIdxSim.arms.filter((a) => a.arm !== "ledgermind");
memroiThrows(() => M.memroiIndex(lb, outcomes, badIdxSim), /missing simulated/, "index missing simulated");
const negOut = cloneFlatOutcomes(); negOut.arms[1].correct_mean = -1;
memroiThrows(() => M.memroiIndex(flatLb, negOut, flatSim), /within 0\.\.110/, "index negative correct");
const nanOut = cloneFlatOutcomes(); nanOut.arms[1].correct_mean = NaN;
memroiThrows(() => M.memroiIndex(flatLb, nanOut, flatSim), /finite/, "index NaN correct");
const strOut = cloneFlatOutcomes(); strOut.arms[1].correct_mean = "55";
memroiThrows(() => M.memroiIndex(flatLb, strOut, flatSim), /finite/, "index string correct");
const boolOut = cloneFlatOutcomes(); boolOut.arms[1].incorrect_mean = true;
memroiThrows(() => M.memroiIndex(flatLb, boolOut, flatSim), /finite/, "index boolean incorrect");
const rangeOut = cloneFlatOutcomes(); rangeOut.arms[1].unknown_mean = 111;
memroiThrows(() => M.memroiIndex(flatLb, rangeOut, flatSim), /within 0\.\.110/, "index unknown above F");
const rangeOut2 = cloneFlatOutcomes(); rangeOut2.arms[1].unknown_mean = -1;
memroiThrows(() => M.memroiIndex(flatLb, rangeOut2, flatSim), /within 0\.\.110/, "index unknown below 0");
const negSim = cloneFlatSim(); negSim.arms[1].memory_usd_mean = -0.5;
memroiThrows(() => M.memroiIndex(flatLb, flatFo, negSim), />= 0/, "index negative build");
const negAgent = cloneFlatSim(); negAgent.arms[1].agent_usd_mean = -0.5;
memroiThrows(() => M.memroiIndex(flatLb, flatFo, negAgent), />= 0/, "index negative agent");
const nanSim = cloneFlatSim(); nanSim.arms[1].agent_usd_mean = NaN;
memroiThrows(() => M.memroiIndex(flatLb, flatFo, nanSim), /finite/, "index NaN agent");
const boolSim = cloneFlatSim(); boolSim.arms[1].agent_usd_mean = true;
memroiThrows(() => M.memroiIndex(flatLb, flatFo, boolSim), /finite/, "index boolean agent");
memroiThrows(() => M.memroiIndex({ fields_total: 110, arms: [] }, flatFo, flatSim), /list arms/, "empty leaderboard arms");
const badRepeatsLb = cloneFlatLb(); badRepeatsLb.repeats_per_arm = 4;
memroiThrows(() => M.memroiIndex(badRepeatsLb, flatFo, flatSim), /must have 4 entries/, "repeats_per_arm mismatch");
const badRepeats = cloneFlatLb(); badRepeats.repeats_per_arm = 0;
memroiThrows(() => M.memroiIndex(badRepeats, flatFo, flatSim), /repeats_per_arm/, "repeats_per_arm 0");
const boolRepeats = cloneFlatLb(); boolRepeats.repeats_per_arm = true;
memroiThrows(() => M.memroiIndex(boolRepeats, flatFo, flatSim), /repeats_per_arm/, "repeats_per_arm boolean");
const noRepeatsLb = cloneFlatLb(); delete noRepeatsLb.repeats_per_arm;
const badFoFields = cloneFlatOutcomes(); badFoFields.fields_total = 0;
memroiThrows(() => M.memroiIndex(noRepeatsLb, badFoFields, flatSim), /fields_total/, "fields_total 0");
const badFoFields2 = cloneFlatOutcomes(); badFoFields2.fields_total = "110";
memroiThrows(() => M.memroiIndex(noRepeatsLb, badFoFields2, flatSim), /fields_total/, "fields_total string");
/* Missing / malformed per-repeat arrays and values */
memroiThrows(() => {
  const o = cloneFlatOutcomes(); delete o.arms[1].correct_per_repeat;
  M.memroiIndex(flatLb, o, flatSim);
}, /correct_per_repeat/, "per-repeat missing correct");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); delete o.arms[1].incorrect_per_repeat;
  M.memroiIndex(flatLb, o, flatSim);
}, /incorrect_per_repeat/, "per-repeat missing incorrect");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); delete o.arms[1].unknown_per_repeat;
  M.memroiIndex(flatLb, o, flatSim);
}, /unknown_per_repeat/, "per-repeat missing unknown");
memroiThrows(() => {
  const s = cloneFlatSim(); delete s.arms[1].memory_usd_per_repeat;
  M.memroiIndex(flatLb, flatFo, s);
}, /memory_usd_per_repeat/, "per-repeat missing build");
memroiThrows(() => {
  const s = cloneFlatSim(); delete s.arms[1].agent_usd_per_repeat;
  M.memroiIndex(flatLb, flatFo, s);
}, /agent_usd_per_repeat/, "per-repeat missing agent");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat.pop();
  M.memroiIndex(flatLb, o, flatSim);
}, /must have 5 entries/, "per-repeat correct length");
memroiThrows(() => {
  const s = cloneFlatSim(); s.arms[1].memory_usd_per_repeat.pop();
  M.memroiIndex(flatLb, flatFo, s);
}, /must have 5 entries/, "per-repeat build length");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[2] = NaN;
  M.memroiIndex(flatLb, o, flatSim);
}, /finite/, "per-repeat NaN correct");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[2] = "55";
  M.memroiIndex(flatLb, o, flatSim);
}, /finite/, "per-repeat string correct");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); o.arms[1].incorrect_per_repeat[2] = true;
  M.memroiIndex(flatLb, o, flatSim);
}, /finite/, "per-repeat boolean incorrect");
memroiThrows(() => {
  const s = cloneFlatSim(); s.arms[1].memory_usd_per_repeat[0] = "0";
  M.memroiIndex(flatLb, flatFo, s);
}, /finite/, "per-repeat string build");
memroiThrows(() => {
  const s = cloneFlatSim(); s.arms[1].agent_usd_per_repeat[0] = false;
  M.memroiIndex(flatLb, flatFo, s);
}, /finite/, "per-repeat boolean agent");
memroiThrows(() => {
  const s = cloneFlatSim(); s.arms[1].memory_usd_per_repeat[1] = -0.001;
  M.memroiIndex(flatLb, flatFo, s);
}, />= 0/, "per-repeat negative build");
memroiThrows(() => {
  const s = cloneFlatSim(); s.arms[1].agent_usd_per_repeat[1] = -0.001;
  M.memroiIndex(flatLb, flatFo, s);
}, />= 0/, "per-repeat negative agent");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[0] = -1;
  M.memroiIndex(flatLb, o, flatSim);
}, /within 0\.\.110/, "per-repeat correct below 0");
memroiThrows(() => {
  const o = cloneFlatOutcomes(); o.arms[1].unknown_per_repeat[0] = 111;
  M.memroiIndex(flatLb, o, flatSim);
}, /within 0\.\.110/, "per-repeat unknown above F");
/* Median errors: zero/negative median and no memory arms */
const zeroBuildSim = cloneFlatSim();
for (const arm of ["a", "b", "z"]) zeroBuildSim.arms.find((x) => x.arm === arm).memory_usd_mean = 0;
for (const arm of ["a", "b", "z"]) zeroBuildSim.arms.find((x) => x.arm === arm).memory_usd_per_repeat = [0, 0, 0, 0, 0];
memroiThrows(() => M.memroiIndex(flatLb, flatFo, zeroBuildSim), /M_build median must be > 0/, "zero build median");
const zeroAgentSim = cloneFlatSim();
for (const arm of ["a", "b", "z"]) zeroAgentSim.arms.find((x) => x.arm === arm).agent_usd_mean = 0;
for (const arm of ["a", "b", "z"]) zeroAgentSim.arms.find((x) => x.arm === arm).agent_usd_per_repeat = [0, 0, 0, 0, 0];
memroiThrows(() => M.memroiIndex(flatLb, flatFo, zeroAgentSim), /M_agent median must be > 0/, "zero agent median");
const anchorsOnlyLb = { fields_total: 110, arms: [{ arm: "raw_history" }, { arm: "no_memory" }] };
memroiThrows(() => M.memroiIndex(anchorsOnlyLb, flatFo, flatSim), /no memory arms/, "no memory arms");

/* sortPlaneRows: independent plane sorting (descending by default, best left) */
ok(typeof M.sortPlaneRows === "function", "sortPlaneRows exported");
const planeInput = idx.ranked.slice();
const planeBefore = planeInput.map((r) => r.arm);
const buildDesc = M.sortPlaneRows(planeInput, "S_build", "desc");
const buildDefault = M.sortPlaneRows(planeInput, "S_build");
const agentDesc = M.sortPlaneRows(planeInput, "S_agent", "desc");
ok(JSON.stringify(planeInput.map((r) => r.arm)) === JSON.stringify(planeBefore), "sortPlaneRows does not mutate input or order");
ok(buildDesc !== planeInput, "sortPlaneRows returns a new array");
ok(buildDesc[0].arm === "ledgermind" && buildDesc[buildDesc.length - 1].arm === "supermemory",
  "S_build desc first ledgermind, last supermemory");
ok(agentDesc[0].arm === "langmem" && agentDesc[agentDesc.length - 1].arm === "supermemory",
  "S_agent desc first langmem, last supermemory");
ok(JSON.stringify(buildDefault.map((r) => r.arm)) === JSON.stringify(buildDesc.map((r) => r.arm)),
  "sortPlaneRows default is desc");
ok(JSON.stringify(buildDesc.map((r) => r.arm)) !== JSON.stringify(idx.ranked.map((r) => r.arm)),
  "S_build plane order differs from I_final order");
ok(JSON.stringify(agentDesc.map((r) => r.arm)) !== JSON.stringify(idx.ranked.map((r) => r.arm)),
  "S_agent plane order differs from I_final order");
ok(buildDesc[1].arm === "claude_mem" && buildDesc[2].arm === "langmem", "S_build desc claude_mem before langmem");
ok(agentDesc[1].arm === "ledgermind" && agentDesc[7].arm === "letta" && agentDesc[8].arm === "mem0_oss",
  "S_agent desc order positions");
for (const key of ["S_build", "S_agent"]) {
  const sorted = key === "S_build" ? buildDesc : agentDesc;
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1][key], cur = sorted[i][key];
    ok(prev > cur || (prev === cur && sorted[i - 1].arm.localeCompare(sorted[i].arm) < 0),
      key + " descending order at " + i);
  }
}
const buildAsc = M.sortPlaneRows(planeInput, "S_build", "asc");
ok(buildAsc[0].arm === "supermemory" && buildAsc[buildAsc.length - 1].arm === "ledgermind",
  "S_build asc first supermemory, last ledgermind");
ok(JSON.stringify(buildAsc.map((r) => r.arm)) === JSON.stringify(buildDesc.map((r) => r.arm).reverse()),
  "asc reverses distinct S_build values");
const planeTieRows = [
  { arm: "b", S_build: 10, S_agent: 1, I_final: 99, rank: 3 },
  { arm: "a", S_build: 10, S_agent: 1, I_final: -99, rank: 12 },
  { arm: "c", S_build: 20, S_agent: 1, I_final: 0, rank: 7 },
];
const tieDesc = M.sortPlaneRows(planeTieRows, "S_build", "desc").map((r) => r.arm);
ok(JSON.stringify(tieDesc) === JSON.stringify(["c", "a", "b"]), "sortPlaneRows desc tie-break by arm");
const tieAsc = M.sortPlaneRows(planeTieRows, "S_build", "asc").map((r) => r.arm);
ok(JSON.stringify(tieAsc) === JSON.stringify(["a", "b", "c"]), "sortPlaneRows asc tie-break by arm");
const planeShuffled = planeInput.slice().reverse();
ok(JSON.stringify(M.sortPlaneRows(planeShuffled, "S_agent", "desc").map((r) => r.arm)) ===
  JSON.stringify(agentDesc.map((r) => r.arm)), "sortPlaneRows ignores input order and rank/I_final");
const emptyPlane = [];
const emptySorted = M.sortPlaneRows(emptyPlane, "S_build");
ok(Array.isArray(emptySorted) && emptySorted.length === 0 && emptySorted !== emptyPlane,
  "sortPlaneRows empty array returns new empty array");
throws(() => M.sortPlaneRows(null, "S_build"), /array/, "sortPlaneRows null rows");
throws(() => M.sortPlaneRows("rows", "S_build"), /array/, "sortPlaneRows non-array rows");
throws(() => M.sortPlaneRows(planeInput, "I_final"), /key/, "sortPlaneRows bad key");
throws(() => M.sortPlaneRows(planeInput, "S_build", "sideways"), /dir/, "sortPlaneRows bad dir");
throws(() => M.sortPlaneRows(planeInput, "S_build", null), /dir/, "sortPlaneRows null dir");
throws(() => M.sortPlaneRows([null], "S_build"), /object/, "sortPlaneRows null row");
throws(() => M.sortPlaneRows([42], "S_build"), /object/, "sortPlaneRows non-object row");
throws(() => M.sortPlaneRows([[]], "S_build"), /object/, "sortPlaneRows array row");
throws(() => M.sortPlaneRows([{ arm: "a", S_build: NaN }], "S_build"), /finite/, "sortPlaneRows NaN");
throws(() => M.sortPlaneRows([{ arm: "a", S_build: Infinity }], "S_build"), /finite/, "sortPlaneRows Infinity");
throws(() => M.sortPlaneRows([{ arm: "a", S_build: "1" }], "S_build"), /finite/, "sortPlaneRows string value");
throws(() => M.sortPlaneRows([{ arm: "a" }], "S_build"), /finite/, "sortPlaneRows missing value");
throws(() => M.sortPlaneRows([{ arm: "a", S_build: 1 }], "S_agent"), /finite/, "sortPlaneRows missing S_agent");
throws(() => M.sortPlaneRows([{ S_build: 1 }], "S_build"), /arm/, "sortPlaneRows missing arm");
throws(() => M.sortPlaneRows([{ arm: "", S_build: 1 }], "S_build"), /arm/, "sortPlaneRows empty arm");
throws(() => M.sortPlaneRows([{ arm: "a", S_build: 1 }, null], "S_build"), /object/, "sortPlaneRows invalid tail row");

/* compareIndexRows tie-breaks and validation */
const rowOf = (arm, I_final, S_build, S_agent) => ({ arm, I_final, S_build, S_agent });
const tieRows = [
  rowOf("b", 40, 40, 50),
  rowOf("a", 40, 40, 50),
  rowOf("c", 40, 45, 30),
  rowOf("d", 40, 40, 55),
  rowOf("e", 45, 10, 10),
  rowOf("f", 40, 40, 50.0001),
];
const tieSorted = tieRows.slice().sort(M.compareIndexRows).map((r) => r.arm);
ok(JSON.stringify(tieSorted) === JSON.stringify(["e", "c", "d", "f", "a", "b"]), "compareIndexRows tie-break order");
throws(() => M.compareIndexRows(rowOf("x", NaN, 1, 1), rowOf("y", 1, 1, 1)), /finite/, "compareIndexRows NaN");
throws(() => M.compareIndexRows(rowOf("x", 1, "1", 1), rowOf("y", 1, 1, 1)), /finite/, "compareIndexRows string");
throws(() => M.compareIndexRows(null, rowOf("y", 1, 1, 1)), /object/, "compareIndexRows null");
throws(() => M.compareIndexRows(rowOf("", 1, 1, 1), rowOf("y", 1, 1, 1)), /arm/, "compareIndexRows empty arm");

/* Validation errors */
function cloneSim() { return JSON.parse(JSON.stringify(sim)); }
throws(() => { const s = cloneSim(); s.arms.pop(); M.validateSimulated(lb, s); }, /arms differ/, "missing arm");
throws(() => { const s = cloneSim(); s.arms[0].agent_usd_per_repeat.pop(); M.validateSimulated(lb, s); }, /per_repeat must list/, "weak repeats");
throws(() => { const s = cloneSim(); s.arms[2].total_usd_mean += 0.01; M.validateSimulated(lb, s); }, /total_usd_mean|per-repeat/, "total mismatch");
throws(() => { const s = cloneSim(); s.derived_from = "transcribed from table"; M.validateSimulated(lb, s); }, /transcribed/, "transcribed provenance");
throws(() => { const s = cloneSim(); s.arms[1].memory_usd_per_repeat[0] = -0.1; s.arms[1].memory_usd_mean = -0.1; M.validateSimulated(lb, s); }, /negative|does not match/, "negative price");
throws(() => { const s = cloneSim(); s.arms[1].agent_usd_per_repeat[0] = null; M.validateSimulated(lb, s); }, /expected a finite number|per-repeat/, "missing per-repeat price");
throws(() => { const s = cloneSim(); s.arms[1].agent_usd_per_repeat[0] = true; M.validateSimulated(lb, s); }, /expected a finite number/, "boolean price");
throws(() => { const s = cloneSim(); s.arms[1].source_runs[0] = "/abs/path/summary.json"; M.validateSimulated(lb, s); }, /relative paths/, "absolute source path");
throws(() => { const s = cloneSim(); s.arms[1].repeat_ids = [1, 1, 2, 3, 4]; M.validateSimulated(lb, s); }, /repeat_ids/, "duplicate repeat ids");
throws(() => { const s = cloneSim(); s.arms[1].memory_usd_mean = 0.01; M.validateSimulated(lb, s); }, /memory_usd_mean|total/, "sqlite-like zero/mismatch check");
throws(() => { const s = cloneSim(); s.arms.find((a) => a.arm === "sqlite_fts5").memory_usd_mean = 0.01; M.validateSimulated(lb, s); }, /memory|total/, "sqlite zero build");
throws(() => { const s = cloneSim(); s.schema_version = 2; M.validateSimulated(lb, s); }, /schema_version/, "schema version");
throws(() => { const s = cloneSim(); s.generated_by = "other"; M.validateSimulated(lb, s); }, /generated_by/, "generated_by");
throws(() => { const s = cloneSim(); s.dataset = "memroi/other"; M.validateSimulated(lb, s); }, /dataset/, "dataset alias");

const badFo = JSON.parse(JSON.stringify(fo));
badFo.arms[0].correct_mean += 1;
throws(() => M.validateOutcomes(lb, badFo), /sum|mismatch/, "outcomes sum/mean error");
const badFo2 = JSON.parse(JSON.stringify(fo));
badFo2.arms[1].correct_per_repeat.pop();
throws(() => M.validateOutcomes(lb, badFo2), /must have 5 entries/, "outcomes repeat length");
/* Outcomes per-repeat values must be real numbers (numeric strings / booleans reject) */
const strRepeatFo = JSON.parse(JSON.stringify(fo));
strRepeatFo.arms[0].correct_per_repeat[0] = String(strRepeatFo.arms[0].correct_per_repeat[0]);
throws(() => M.validateOutcomes(lb, strRepeatFo), /expected a finite number/, "outcomes numeric string per-repeat rejected");
const boolRepeatFo = JSON.parse(JSON.stringify(fo));
boolRepeatFo.arms[0].incorrect_per_repeat[0] = false;
throws(() => M.validateOutcomes(lb, boolRepeatFo), /expected a finite number/, "outcomes boolean per-repeat rejected");
const rangeRepeatFo = JSON.parse(JSON.stringify(fo));
rangeRepeatFo.arms[0].unknown_per_repeat[0] = 111;
throws(() => M.validateOutcomes(lb, rangeRepeatFo), /within 0\.\.110/, "outcomes range per-repeat rejected");
const strSim = cloneSim();
strSim.arms[1].memory_usd_per_repeat[0] = String(strSim.arms[1].memory_usd_per_repeat[0]);
throws(() => M.validateSimulated(lb, strSim), /expected a finite number/, "simulated numeric string per-repeat rejected");

M.validateOutcomes(lb, (() => { const c = JSON.parse(JSON.stringify(fo)); c.dataset = "memroi/memroi-runs"; return c; })());
throws(() => M.validateOutcomes(lb, (() => { const c = JSON.parse(JSON.stringify(fo)); c.dataset = "memroi/other"; return c; })()), /dataset/, "outcomes dataset alias");
ok(M.canonicalDataset("memroi/memroi-runs") === "memroi/memroi-benchmark", "historical dataset canonicalized");

console.log(`OK: ${passed} assertions passed`);

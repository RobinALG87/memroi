/* Node tests for spaces/leaderboard/assets/model.js (MemROI Index 1.2.0: one
   distance-to-ideal index with three axes, plus the independent axis sort).
   Run with: node tests/test_leaderboard_model.js
   Loads the committed Space data files and cross-checks every formula, rank,
   per-repeat range, λ/k grid, biggest lever and validator independently. */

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
function memroiThrows(fn, re, message) {
  let err = null;
  try { fn(); } catch (e) { err = e; }
  ok(err != null, message + " should throw");
  if (err) {
    ok(/^memroiIndex:/.test(String(err.message)), message + " prefix memroiIndex: (" + err.message + ")");
    if (re) ok(re.test(String(err.message)), message + " error text: " + err.message);
  }
}

const outcomes = M.validateOutcomes(lb, fo);
M.validateSimulated(lb, sim);
const simByArm = new Map(sim.arms.map((a) => [a.arm, a]));

/* ---------- §01–§02 exports and constants ---------- */
for (const fn of ["memroiIndex", "indexValue", "compareIndexRows", "sortAxisRows",
  "validateOutcomes", "validateSimulated", "indexRangeOf", "roleOf", "meanOf", "minOf", "maxOf",
  "canonicalDataset"]) {
  ok(typeof M[fn] === "function", fn + " exported");
}
ok(M.CANONICAL_DATASET === "memroi/memroi-benchmark" && M.FIELDS_DEFAULT === 110 &&
  M.GENERATED_BY === "tools/cost_snapshot.py", "model constants exported");
ok(M.INDEX_DEFAULTS && M.INDEX_DEFAULTS.lambda === 10 && M.INDEX_DEFAULTS.k === 1 &&
  !("w" in M.INDEX_DEFAULTS), "INDEX_DEFAULTS is lambda 10, k 1");
ok(JSON.stringify(M.INDEX_LAMBDA_PRESETS) === JSON.stringify([2, 5, 10, 20]), "INDEX_LAMBDA_PRESETS");
ok(JSON.stringify(M.INDEX_K_PRESETS) === JSON.stringify([1, 10, 40]), "INDEX_K_PRESETS");
ok(M.ROUNDS_TOTAL === 323, "ROUNDS_TOTAL is 323");
for (const oldExport of ["INDEX_W_PRESETS", "median", "signSafeIndex", "combineIndex", "sortPlaneRows",
  "LAYER1", "LAMBDA_AXIS", "baselineOf", "bookedBaselineOf", "ceilNStar", "perRepeatSpread",
  "perRepeatRoi", "deriveArm", "deriveArms", "bookedComparison", "lambdaSensitivity", "verdictKind",
  "verdictText", "csvCell", "csvView", "lowerIsBetterScore", "lowerIsBetterRepeatScore",
  "INDEX_RANGE_ZERO_SCORE"]) {
  ok(M[oldExport] === undefined, "old export removed: " + oldExport);
}
ok(M.indexValue(0.5, 4) === 25 && M.indexValue(-0.5, 4) === -100 && M.indexValue(0, 9) === 0 &&
  M.indexValue(1, 1) === 100, "indexValue sign-safe formula");
approx(M.indexValue(-2, 9), -600, 1e-12, "indexValue negative Q scales by sqrt(turn)");
ok(JSON.stringify(M.indexRangeOf([3, -2, 7])) === JSON.stringify({ min: -2, max: 7 }), "indexRangeOf");

const NEW_ORDER = ["ledgermind", "langmem", "claude_mem", "hindsight", "honcho", "reme", "graphiti",
  "mem0_oss", "letta", "memobase", "sqlite_fts5", "cognee", "supermemory"];

/* ---------- independent implementation of spec §1 (test-only) ---------- */
const ROUNDS = 323;
function independentIndex(lbArg, foArg, simArg, opts) {
  const o = opts || {};
  const lambda = o.lambda == null ? 10 : o.lambda;
  const k = o.k == null ? 1 : o.k;
  const fields = foArg.fields_total;
  const outBy = new Map(foArg.arms.map((a) => [a.arm, a]));
  const simBy = new Map(simArg.arms.map((a) => [a.arm, a]));
  const cNo = simBy.get("no_memory").agent_usd_mean;
  const R = ROUNDS / lbArg.probes_total;
  const pick = (q, t) => (q > 0 ? (100 * q) / Math.sqrt(t) : q < 0 ? 100 * q * Math.sqrt(t) : 0);
  const range = (xs) => ({ min: Math.min(...xs), max: Math.max(...xs) });
  const rows = lbArg.arms.map((a) => {
    const arm = a.arm;
    const out = outBy.get(arm), sim = simBy.get(arm);
    const role = arm === "raw_history" ? "baseline" : arm === "no_memory" ? "calibration" : "memory";
    const status = Array.isArray(a.memory_cost_status) ? a.memory_cost_status : [];
    const Q = (fields - out.unknown_mean - lambda * out.incorrect_mean) / fields;
    const agentX = sim.agent_usd_mean / cNo;
    const buildX = sim.memory_usd_mean / (R * k * cNo);
    const turnX = Math.max(agentX + buildX, 1);
    const repQ = [], repAgent = [], repBuild = [], repIndex = [];
    for (let j = 0; j < out.correct_per_repeat.length; j++) {
      const qj = (fields - out.unknown_per_repeat[j] - lambda * out.incorrect_per_repeat[j]) / fields;
      const aj = sim.agent_usd_per_repeat[j] / cNo;
      const bj = sim.memory_usd_per_repeat[j] / (R * k * cNo);
      repQ.push(qj);
      repAgent.push(aj);
      repBuild.push(bj);
      repIndex.push(pick(qj, Math.max(aj + bj, 1)));
    }
    const row = {
      arm, role, rank: null,
      F: fields, repeats: repQ.length,
      P: out.correct_mean, W: out.incorrect_mean, U: out.unknown_mean,
      accuracy: out.correct_mean / fields, errors: out.incorrect_mean / fields,
      unknown: out.unknown_mean / fields,
      C_build: sim.memory_usd_mean, C_agent: sim.agent_usd_mean,
      localBuild: role === "memory" && status.indexOf("not_applicable") !== -1,
      pRepeat: out.correct_per_repeat.slice(), wRepeat: out.incorrect_per_repeat.slice(),
      uRepeat: out.unknown_per_repeat.slice(), buildRepeat: sim.memory_usd_per_repeat.slice(),
      agentRepeat: sim.agent_usd_per_repeat.slice(),
      Q, agentX, buildX, turnX, index: pick(Q, turnX),
      indexRange: range(repIndex), QRange: range(repQ), agentXRange: range(repAgent),
      buildXRange: range(repBuild),
      ifAccuracy: null, ifBuild: null, ifAgent: null, lever: null,
      lambda, k,
    };
    if (role === "memory") {
      row.ifAccuracy = 100 / Math.sqrt(turnX);
      row.ifBuild = pick(Q, Math.max(agentX, 1));
      row.ifAgent = pick(Q, Math.max(1 + buildX, 1));
      const cands = [["accuracy", row.ifAccuracy], ["build", row.ifBuild], ["agent", row.ifAgent]];
      let best = cands[0];
      for (const c of cands.slice(1)) if (c[1] > best[1]) best = c;
      row.lever = { axis: best[0], index: best[1] };
    }
    return row;
  });
  const ranked = rows.filter((r) => r.role === "memory").sort((x, y) =>
    (y.index - x.index) || (y.Q - x.Q) || (x.turnX - y.turnX) || x.arm.localeCompare(y.arm));
  ranked.forEach((r, i) => { r.rank = i + 1; });
  const anchors = rows.filter((r) => r.role !== "memory");
  return {
    rows: ranked.concat(anchors), ranked, anchors,
    lambda, k, t: 1 - 1 / lambda, fieldsTotal: fields,
    roundsTotal: ROUNDS, probesTotal: lbArg.probes_total, turnsPerProbe: R,
    noMemoryAgentUsd: cNo,
  };
}

function sameRange(got, exp, tol, label) {
  approx(got.min, exp.min, tol, label + ".min");
  approx(got.max, exp.max, tol, label + ".max");
  ok(got.min <= got.max, label + " ordered");
}
function sameArray(got, exp, tol, label) {
  ok(Array.isArray(got) && got.length === exp.length, label + " length");
  for (let j = 0; j < exp.length; j++) approx(got[j], exp[j], tol, label + "[" + j + "]");
}
function compareIndexResult(got, ref, label, tol) {
  const ta = tol == null ? 1e-9 : tol;
  ok(JSON.stringify(got.ranked.map((r) => r.arm)) === JSON.stringify(ref.ranked.map((r) => r.arm)),
    label + " ranked order");
  ok(JSON.stringify(got.anchors.map((r) => r.arm)) === JSON.stringify(ref.anchors.map((r) => r.arm)),
    label + " anchors order");
  ok(got.rows.length === ref.rows.length, label + " row count");
  approx(got.lambda, ref.lambda, 1e-12, label + " lambda");
  ok(got.k === ref.k, label + " k");
  approx(got.t, ref.t, 1e-12, label + " t");
  ok(got.fieldsTotal === ref.fieldsTotal, label + " fieldsTotal");
  ok(got.roundsTotal === ref.roundsTotal, label + " roundsTotal");
  ok(got.probesTotal === ref.probesTotal, label + " probesTotal");
  approx(got.turnsPerProbe, ref.turnsPerProbe, 1e-12, label + " turnsPerProbe");
  approx(got.noMemoryAgentUsd, ref.noMemoryAgentUsd, 1e-12, label + " noMemoryAgentUsd");
  const refBy = new Map(ref.rows.map((r) => [r.arm, r]));
  for (const r of got.rows) {
    const e = refBy.get(r.arm);
    const l = label + " " + r.arm;
    ok(e != null, l + " has a reference row");
    ok(r.role === e.role && r.rank === e.rank, l + " role and rank");
    ok(r.F === e.F && r.repeats === e.repeats, l + " F and repeats");
    ok(r.localBuild === e.localBuild, l + " localBuild");
    for (const key of ["P", "W", "U", "accuracy", "errors", "unknown", "Q", "C_build", "C_agent",
      "agentX", "buildX", "turnX", "index", "lambda", "k"]) {
      approx(r[key], e[key], ta, l + " " + key);
    }
    sameRange(r.indexRange, e.indexRange, ta, l + " indexRange");
    sameRange(r.QRange, e.QRange, ta, l + " QRange");
    sameRange(r.agentXRange, e.agentXRange, ta, l + " agentXRange");
    sameRange(r.buildXRange, e.buildXRange, ta, l + " buildXRange");
    for (const key of ["ifAccuracy", "ifBuild", "ifAgent"]) {
      if (e[key] == null) ok(r[key] === null, l + " " + key + " null");
      else approx(r[key], e[key], ta, l + " " + key);
    }
    if (e.lever == null) {
      ok(r.lever === null, l + " lever null");
    } else {
      ok(r.lever != null && r.lever.axis === e.lever.axis, l + " lever axis");
      approx(r.lever.index, e.lever.index, ta, l + " lever index");
    }
    sameArray(r.pRepeat, e.pRepeat, 0, l + " pRepeat");
    sameArray(r.wRepeat, e.wRepeat, 0, l + " wRepeat");
    sameArray(r.uRepeat, e.uRepeat, 0, l + " uRepeat");
    sameArray(r.buildRepeat, e.buildRepeat, 0, l + " buildRepeat");
    sameArray(r.agentRepeat, e.agentRepeat, 0, l + " agentRepeat");
    ok(!("M_build" in r) && !("S_build" in r) && !("I_final" in r) && !("D_build" in r) &&
      !("t" in r) && !("w" in r) && !("agentRatioRaw" in r) && !("C_build_r" in r), l + " old fields absent");
  }
}

/* ---------- default run (λ=10, k=1): all 15 rows vs the independent implementation ---------- */
const idx = M.memroiIndex(lb, outcomes, sim);
compareIndexResult(idx, independentIndex(lb, fo, sim), "default index", 1e-9);
ok(idx.lambda === 10 && idx.k === 1 && idx.t === 0.9, "default lambda 10, k 1, t 0.9");
approx(idx.noMemoryAgentUsd, 0.01027248, 1e-12, "C_no is the no_memory agent mean");
approx(idx.turnsPerProbe, 323 / 24, 1e-12, "R = 323 / 24");
ok(idx.roundsTotal === 323 && idx.probesTotal === 24 && idx.fieldsTotal === 110, "rounds, probes, fields");
ok(!("medians" in idx) && !("w" in idx) && !("ranges" in idx) && !("weights" in idx) &&
  !("reference" in idx), "old result fields removed");
ok(JSON.stringify(idx.ranked.map((r) => r.arm)) === JSON.stringify(NEW_ORDER), "rank order at λ=10 k=1");
ok(idx.ranked.every((r, i) => r.rank === i + 1), "ranks 1..13 without gaps");
ok(idx.anchors.length === 2 && idx.anchors.every((r) => r.rank === null), "anchors unranked");
ok(idx.rows.length === 15, "15 index rows");
ok(JSON.stringify(idx.rows.map((r) => r.arm)) === JSON.stringify(NEW_ORDER.concat(["raw_history", "no_memory"])),
  "rows are ranked then anchors");

/* Control values from expected_values.txt (λ=10, k=1): index 6 dp, per-repeat range 4 dp, lever 3 dp */
const CONTROL_10_1 = {
  ledgermind: { index: 41.460473, lo: 36.5472, hi: 46.5667, axis: "build", lever: 56.296 },
  langmem: { index: 40.145769, lo: 37.7355, hi: 43.4023, axis: "build", lever: 61.448 },
  claude_mem: { index: 38.696874, lo: 36.4017, hi: 41.2982, axis: "build", lever: 55.728 },
  hindsight: { index: 32.722170, lo: 27.6679, hi: 39.8395, axis: "accuracy", lever: 58.623 },
  honcho: { index: 24.698394, lo: 20.3153, hi: 28.2579, axis: "accuracy", lever: 47.004 },
  reme: { index: 10.868426, lo: -5.4925, hi: 25.8553, axis: "accuracy", lever: 50.232 },
  graphiti: { index: 10.177212, lo: 0.6882, hi: 18.1364, axis: "accuracy", lever: 38.078 },
  mem0_oss: { index: 9.675995, lo: 9.0773, hi: 10.5502, axis: "accuracy", lever: 74.955 },
  letta: { index: 7.700361, lo: -10.5078, hi: 13.5840, axis: "accuracy", lever: 43.216 },
  memobase: { index: -1.999889, lo: -36.7509, hi: 8.8207, axis: "accuracy", lever: 72.731 },
  sqlite_fts5: { index: -6.132801, lo: -6.4300, hi: -5.1405, axis: "accuracy", lever: 71.152 },
  cognee: { index: -60.113207, lo: -182.2256, hi: 16.7132, axis: "accuracy", lever: 39.622 },
  supermemory: { index: -661.143719, lo: -770.7158, hi: -526.0515, axis: "accuracy", lever: 27.968 },
  raw_history: { index: 20.512745, lo: 20.5048, hi: 20.5256 },
  no_memory: { index: 0, lo: 0, hi: 0 },
};
const idxBy = new Map(idx.rows.map((r) => [r.arm, r]));
for (const [arm, e] of Object.entries(CONTROL_10_1)) {
  const r = idxBy.get(arm);
  approx(r.index, e.index, 1e-6, arm + " control index");
  approx(r.indexRange.min, e.lo, 1e-4, arm + " control range min");
  approx(r.indexRange.max, e.hi, 1e-4, arm + " control range max");
  if (e.axis) {
    ok(r.lever.axis === e.axis, arm + " control lever axis");
    approx(r.lever.index, e.lever, 1e-3, arm + " control lever");
  }
}
const led = idxBy.get("ledgermind");
approx(led.agentX, 1.955640, 1e-6, "ledgermind agentX");
approx(led.buildX, 1.649996, 1e-6, "ledgermind buildX");
approx(led.turnX, 3.605636, 1e-6, "ledgermind turnX");
ok(idxBy.get("sqlite_fts5").buildX === 0 && idxBy.get("sqlite_fts5").localBuild === true, "sqlite local build buildX 0");
approx(idxBy.get("raw_history").turnX, idxBy.get("raw_history").agentX, 1e-12, "raw_history turn = agentX");
ok(idxBy.get("no_memory").Q === 0 && idxBy.get("no_memory").index === 0 && idxBy.get("no_memory").agentX === 1,
  "no_memory: Q 0, index 0, agentX 1");

/* k = 10 and k = 40 (λ=10): index control values */
const CONTROL_10_10 = {
  langmem: 57.696126, ledgermind: 54.061961, claude_mem: 52.957014, hindsight: 46.552852,
  honcho: 31.257735, reme: 14.558590, graphiti: 13.938243, letta: 10.724190, mem0_oss: 10.098435,
  memobase: -1.809699, sqlite_fts5: -6.132801, cognee: -41.067072, supermemory: -462.390181,
  raw_history: 20.512745, no_memory: 0,
};
const CONTROL_10_40 = {
  langmem: 60.441709, ledgermind: 55.711926, claude_mem: 54.994782, hindsight: 48.675976,
  honcho: 32.072133, reme: 15.065768, graphiti: 14.476444, letta: 11.170414, mem0_oss: 10.136188,
  memobase: -1.792940, sqlite_fts5: -6.132801, cognee: -39.062941, supermemory: -441.809708,
  raw_history: 20.512745, no_memory: 0,
};
for (const [k, table] of [[10, CONTROL_10_10], [40, CONTROL_10_40]]) {
  const res = M.memroiIndex(lb, outcomes, sim, { lambda: 10, k });
  for (const [arm, val] of Object.entries(table)) {
    approx(res.rows.find((r) => r.arm === arm).index, val, 1e-6, "λ=10 k=" + k + " " + arm + " index");
  }
}
const rawAtK = [1, 10, 40].map((k) => M.memroiIndex(lb, outcomes, sim, { lambda: 10, k }).rows
  .find((r) => r.arm === "raw_history"));
for (const r of rawAtK) {
  approx(r.index, 20.512745, 1e-6, "raw_history index at k=" + r.k);
  approx(r.index, rawAtK[0].index, 1e-12, "raw_history index identical for every k");
  approx(r.indexRange.min, rawAtK[0].indexRange.min, 1e-12, "raw_history range identical for every k");
}

/* λ/k grid vs the independent implementation (all 12 cells) */
for (const lam of [2, 5, 10, 20]) {
  for (const k of [1, 10, 40]) {
    compareIndexResult(M.memroiIndex(lb, outcomes, sim, { lambda: lam, k }),
      independentIndex(lb, fo, sim, { lambda: lam, k }), "index λ=" + lam + " k=" + k, 1e-9);
  }
}
/* λ=1 is a valid custom setting (t=0) */
const idxLam1 = M.memroiIndex(lb, outcomes, sim, { lambda: 1, k: 1 });
ok(idxLam1.lambda === 1 && idxLam1.t === 0, "λ=1 accepted with t=0");
compareIndexResult(idxLam1, independentIndex(lb, fo, sim, { lambda: 1, k: 1 }), "index λ=1", 1e-9);
ok(idxLam1.ranked.every((r) => Number.isFinite(r.index)), "λ=1 finite index");
const lam20 = M.memroiIndex(lb, outcomes, sim, { lambda: 20 });
ok(lam20.ranked[0].arm === "claude_mem", "λ=20 top-1 claude_mem");
approx(lam20.rows.find((r) => r.arm === "claude_mem").index, 36.429479, 1e-6, "λ=20 claude_mem index");
ok(M.memroiIndex(lb, outcomes, sim, { lambda: 2 }).rows.find((r) => r.arm === "supermemory").index > 0,
  "supermemory index positive at λ=2");
ok(M.memroiIndex(lb, outcomes, sim).k === 1 && M.memroiIndex(lb, outcomes, sim, { k: 10 }).lambda === 10,
  "lambda and k default independently");
for (const k of M.INDEX_K_PRESETS) {
  ok(M.memroiIndex(lb, outcomes, sim, { k }).k === k, "k preset " + k + " accepted");
}

/* Probes: R = 323 / probes_total scales the build term only */
const probes12 = M.memroiIndex(Object.assign({}, lb, { probes_total: 12 }), outcomes, sim);
approx(probes12.turnsPerProbe, 323 / 12, 1e-12, "R follows probes_total");
approx(probes12.rows.find((r) => r.arm === "ledgermind").buildX, led.buildX / 2, 1e-12,
  "halving probes doubles R and halves buildX");
approx(probes12.rows.find((r) => r.arm === "ledgermind").agentX, led.agentX, 1e-12, "agentX ignores probes");

/* ---------- synthetic arms: ideal point, turn clamp, negative Q, Q = 0, anchors ---------- */
const synthLb = {
  fields_total: 110, repeats_per_arm: 5, probes_total: 24,
  arms: [
    { arm: "raw_history", memory_cost_status: ["not_applicable"] },
    { arm: "ideal", memory_cost_status: ["not_applicable"] },
    { arm: "a", memory_cost_status: ["not_applicable"] },
    { arm: "b", memory_cost_status: ["metered_proxy"] },
    { arm: "z", memory_cost_status: ["metered_proxy"] },
    { arm: "no_memory", memory_cost_status: ["not_applicable"] },
  ],
};
function synthOutcome(arm, P, W, U) {
  return {
    arm, correct_mean: P, incorrect_mean: W, unknown_mean: U,
    correct_per_repeat: [P, P, P, P, P],
    incorrect_per_repeat: [W, W, W, W, W],
    unknown_per_repeat: [U, U, U, U, U],
  };
}
const synthFo = {
  fields_total: 110,
  arms: [
    synthOutcome("raw_history", 110, 0, 0),
    synthOutcome("ideal", 110, 0, 0),
    synthOutcome("a", 55, 0, 55),        // Q = 0.5
    synthOutcome("b", 22, 44, 44),       // Q = (110 - 44 - 10 * 44) / 110 = -3.4
    synthOutcome("z", 99, 11, 0),        // Q = 0 at lambda = 10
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
    synthSimArm("raw_history", 0, 5),    // agentX 5
    synthSimArm("ideal", 0, 1),          // agentX 1, buildX 0: the ideal point
    synthSimArm("a", 0, 0.5),            // agentX 0.5: turn clamped to 1
    synthSimArm("b", 0.2, 2),            // buildX > 0, Q < 0
    synthSimArm("z", 0.4, 100),          // Q = 0
    synthSimArm("no_memory", 0, 1),      // C_no = 1
  ],
};
const synthIdx = M.memroiIndex(synthLb, synthFo, synthSim, { lambda: 10, k: 1 });
compareIndexResult(synthIdx, independentIndex(synthLb, synthFo, synthSim, { lambda: 10, k: 1 }),
  "synthetic index", 1e-12);
const sBy = new Map(synthIdx.rows.map((r) => [r.arm, r]));
approx(sBy.get("ideal").index, 100, 1e-12, "ideal arm scores exactly 100");
approx(sBy.get("ideal").agentX, 1, 1e-12, "ideal arm agentX 1");
ok(sBy.get("ideal").buildX === 0 && sBy.get("ideal").turnX === 1, "ideal arm buildX 0 and turnX 1");
ok(sBy.get("ideal").lever.axis === "accuracy" && sBy.get("ideal").lever.index === 100,
  "ideal arm: all three what-ifs tie at 100, accuracy wins the tie");
approx(sBy.get("a").turnX, 1, 1e-12, "turnX clamp at 1 for agentX < 1");
approx(sBy.get("a").index, 50, 1e-12, "clamped turn gives index = 100 Q");
ok(sBy.get("b").Q < 0 && sBy.get("b").index < 0, "negative Q gives a negative index");
approx(sBy.get("b").index, 100 * sBy.get("b").Q * Math.sqrt(sBy.get("b").turnX), 1e-9,
  "negative Q uses 100 Q sqrt(turnX)");
ok(sBy.get("b").buildX > 0, "buildX is positive for a metered build");
approx(sBy.get("z").Q, 0, 1e-12, "z Q = 0");
ok(sBy.get("z").index === 0, "Q = 0 gives index 0");
approx(sBy.get("raw_history").index, 100 / Math.sqrt(5), 1e-12, "raw_history index = 100 / sqrt(agentX)");
ok(sBy.get("no_memory").index === 0 && sBy.get("no_memory").rank === null &&
  sBy.get("no_memory").lever === null && sBy.get("no_memory").ifAccuracy === null, "no_memory anchor");
ok(sBy.get("raw_history").rank === null && sBy.get("raw_history").lever === null, "raw_history anchor unranked");
ok(JSON.stringify(synthIdx.ranked.map((r) => r.arm)) === JSON.stringify(["ideal", "a", "z", "b"]),
  "synthetic ranking by index");

/* ---------- ranking tie-breaks (compareIndexRows) ---------- */
const rowOf = (arm, index, Q, turnX) => ({ arm, index, Q, turnX });
const tieRows = [
  rowOf("b", 40, 0.5, 2),
  rowOf("a", 40, 0.5, 2),
  rowOf("c", 40, 0.6, 3),    // same index, higher Q wins
  rowOf("d", 40, 0.5, 1.5),  // same index and Q, smaller turnX first
  rowOf("e", 45, 0.1, 9),    // higher index first regardless of Q
  rowOf("f", 40, 0.5, 2.0000001),
];
const tieSorted = tieRows.slice().sort(M.compareIndexRows).map((r) => r.arm);
ok(JSON.stringify(tieSorted) === JSON.stringify(["e", "c", "d", "a", "b", "f"]),
  "compareIndexRows order: index, then Q, then turnX, then arm");
throws(() => M.compareIndexRows(rowOf("x", NaN, 0, 1), rowOf("y", 1, 0, 1)), /finite/, "compareIndexRows NaN index");
throws(() => M.compareIndexRows(rowOf("x", 1, "0", 1), rowOf("y", 1, 0, 1)), /finite/, "compareIndexRows string Q");
throws(() => M.compareIndexRows(null, rowOf("y", 1, 0, 1)), /object/, "compareIndexRows null");
throws(() => M.compareIndexRows(rowOf("", 1, 0, 1), rowOf("y", 1, 0, 1)), /arm/, "compareIndexRows empty arm");

/* ---------- axis sort (sortAxisRows) ---------- */
function axisReference(rows, key, dir) {
  return rows.slice().sort((a, b) => {
    const d = dir === "desc" ? b[key] - a[key] : a[key] - b[key];
    return d || a.arm.localeCompare(b.arm);
  }).map((r) => r.arm);
}
const axisInput = idx.ranked.slice();
const axisBefore = axisInput.map((r) => r.arm);
const accDesc = M.sortAxisRows(axisInput, "accuracy", "desc").map((r) => r.arm);
const agentAsc = M.sortAxisRows(axisInput, "agent", "asc").map((r) => r.arm);
const buildAsc = M.sortAxisRows(axisInput, "build", "asc").map((r) => r.arm);
ok(JSON.stringify(accDesc) === JSON.stringify(axisReference(axisInput, "Q", "desc")), "accuracy desc matches reference");
ok(JSON.stringify(agentAsc) === JSON.stringify(axisReference(axisInput, "agentX", "asc")), "agent asc matches reference");
ok(JSON.stringify(buildAsc) === JSON.stringify(axisReference(axisInput, "buildX", "asc")), "build asc matches reference");
ok(JSON.stringify(M.sortAxisRows(axisInput, "accuracy").map((r) => r.arm)) === JSON.stringify(accDesc),
  "accuracy default is desc");
ok(JSON.stringify(M.sortAxisRows(axisInput, "agent").map((r) => r.arm)) === JSON.stringify(agentAsc),
  "agent default is asc");
ok(JSON.stringify(M.sortAxisRows(axisInput, "build").map((r) => r.arm)) === JSON.stringify(buildAsc),
  "build default is asc");
ok(accDesc[0] === "claude_mem" && accDesc[accDesc.length - 1] === "supermemory",
  "accuracy desc: claude_mem first, supermemory last");
ok(agentAsc[0] === "hindsight" && agentAsc[agentAsc.length - 1] === "supermemory",
  "agent asc: hindsight first, supermemory last");
ok(buildAsc[0] === "sqlite_fts5" && buildAsc[buildAsc.length - 1] === "supermemory",
  "build asc: sqlite_fts5 first, supermemory last");
ok(JSON.stringify(M.sortAxisRows(axisInput, "build", "desc").map((r) => r.arm)) ===
  JSON.stringify(buildAsc.slice().reverse()), "build desc reverses asc on distinct values");
ok(JSON.stringify(axisInput.map((r) => r.arm)) === JSON.stringify(axisBefore), "sortAxisRows does not mutate input");
ok(M.sortAxisRows(axisInput, "build") !== axisInput, "sortAxisRows returns a new array");
ok(JSON.stringify(accDesc) !== JSON.stringify(axisBefore), "accuracy order differs from the index order");
const axisTie = [
  { arm: "b", Q: 0.1, agentX: 2, buildX: 1 },
  { arm: "a", Q: 0.1, agentX: 2, buildX: 1 },
  { arm: "c", Q: 0.2, agentX: 1, buildX: 0.5 },
];
ok(JSON.stringify(M.sortAxisRows(axisTie, "accuracy").map((r) => r.arm)) === JSON.stringify(["c", "a", "b"]),
  "accuracy desc ties break by arm");
ok(JSON.stringify(M.sortAxisRows(axisTie, "accuracy", "asc").map((r) => r.arm)) === JSON.stringify(["a", "b", "c"]),
  "accuracy asc ties break by arm");
ok(JSON.stringify(M.sortAxisRows(axisTie, "build").map((r) => r.arm)) === JSON.stringify(["c", "a", "b"]),
  "build asc (default) ties break by arm");
ok(JSON.stringify(M.sortAxisRows(axisTie, "agent", "desc").map((r) => r.arm)) === JSON.stringify(["a", "b", "c"]),
  "agent desc ties break by arm");
ok(Array.isArray(M.sortAxisRows([], "accuracy")) && M.sortAxisRows([], "accuracy").length === 0,
  "sortAxisRows empty array returns an empty array");
throws(() => M.sortAxisRows(null, "accuracy"), /array/, "sortAxisRows null rows");
throws(() => M.sortAxisRows(axisInput, "index"), /axis/, "sortAxisRows rejects index");
throws(() => M.sortAxisRows(axisInput, "S_build"), /axis/, "sortAxisRows rejects S_build");
throws(() => M.sortAxisRows(axisInput, undefined), /axis/, "sortAxisRows missing axis");
throws(() => M.sortAxisRows(axisInput, "build", "sideways"), /dir/, "sortAxisRows bad dir");
throws(() => M.sortAxisRows(axisInput, "build", null), /dir/, "sortAxisRows null dir");
throws(() => M.sortAxisRows([null], "build"), /object/, "sortAxisRows null row");
throws(() => M.sortAxisRows([42], "build"), /object/, "sortAxisRows non-object row");
throws(() => M.sortAxisRows([[]], "build"), /object/, "sortAxisRows array row");
throws(() => M.sortAxisRows([{ arm: "a", buildX: NaN }], "build"), /finite/, "sortAxisRows NaN");
throws(() => M.sortAxisRows([{ arm: "a", buildX: Infinity }], "build"), /finite/, "sortAxisRows Infinity");
throws(() => M.sortAxisRows([{ arm: "a", buildX: "1" }], "build"), /finite/, "sortAxisRows string value");
throws(() => M.sortAxisRows([{ arm: "a" }], "agent"), /finite/, "sortAxisRows missing agentX");
throws(() => M.sortAxisRows([{ buildX: 1 }], "build"), /arm/, "sortAxisRows missing arm");
throws(() => M.sortAxisRows([{ arm: "", buildX: 1 }], "build"), /arm/, "sortAxisRows empty arm");
throws(() => M.sortAxisRows([{ arm: "a", buildX: 1 }, null], "build"), /object/, "sortAxisRows invalid tail row");

/* ---------- invariants on the real data ---------- */
const noSupLb = Object.assign({}, lb, { arms: lb.arms.filter((a) => a.arm !== "supermemory") });
const noSupFo = Object.assign({}, fo, { arms: fo.arms.filter((a) => a.arm !== "supermemory") });
const noSupSim = Object.assign({}, sim, { arms: sim.arms.filter((a) => a.arm !== "supermemory") });
const withoutSup = M.memroiIndex(noSupLb, noSupFo, noSupSim);
for (const r of withoutSup.rows) {
  approx(r.index, idxBy.get(r.arm).index, 1e-12, "removing supermemory leaves " + r.arm + " index");
  approx(r.buildX, idxBy.get(r.arm).buildX, 1e-12, "removing supermemory leaves " + r.arm + " buildX");
}
ok(JSON.stringify(withoutSup.ranked.map((r) => r.arm)) === JSON.stringify(NEW_ORDER.slice(0, 12)),
  "removing supermemory keeps the other ranks");

const cloneSim = () => JSON.parse(JSON.stringify(sim));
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
for (const r of mutatedIdx.rows) {
  if (r.arm === "supermemory") continue;
  approx(r.index, idxBy.get(r.arm).index, 1e-12, "cheaper supermemory build leaves " + r.arm + " index");
}
ok(mutatedIdx.rows.find((r) => r.arm === "supermemory").index > idxBy.get("supermemory").index,
  "cheaper supermemory build raises its index");
ok(mutatedIdx.ranked.every((r, i) => r.rank === i + 1), "mutated ranks contiguous");
const beforeCall = JSON.stringify([lb, fo, sim]);
M.memroiIndex(lb, outcomes, sim, { lambda: 5, k: 40 });
ok(JSON.stringify([lb, fo, sim]) === beforeCall, "memroiIndex does not mutate its inputs");

/* ---------- memroiIndex validation (every message starts with memroiIndex:) ---------- */
const flatLb = { fields_total: 110, repeats_per_arm: 5, probes_total: 24, arms: synthLb.arms };
const flatFo = synthFo;
const flatSim = synthSim;
const cloneFlatOutcomes = () => JSON.parse(JSON.stringify(flatFo));
const cloneFlatSim = () => JSON.parse(JSON.stringify(flatSim));
const cloneFlatLb = () => JSON.parse(JSON.stringify(flatLb));
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: 0.5 }), /lambda/, "lambda < 1");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: NaN }), /lambda/, "lambda NaN");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: "10" }), /lambda/, "lambda string");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { lambda: true }), /lambda/, "lambda boolean");
for (const badK of [0, -1, NaN, Infinity, "1", true]) {
  memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, { k: badK }), /^memroiIndex: k must be a finite number > 0, got /,
    "k " + String(badK) + " rejected");
}
let kZeroMessage = null;
try { M.memroiIndex(flatLb, flatFo, flatSim, { k: 0 }); } catch (e) { kZeroMessage = String(e.message); }
ok(kZeroMessage === "memroiIndex: k must be a finite number > 0, got 0", "k 0 exact message: " + kZeroMessage);
memroiThrows(() => M.memroiIndex(flatLb, flatFo, flatSim, "bad"), /options/, "options not object");
memroiThrows(() => M.memroiIndex(null, flatFo, flatSim), /leaderboard/, "missing leaderboard");
memroiThrows(() => M.memroiIndex(lb, outcomes, { arms: "nope" }), /Map or an object/, "malformed simulated");
memroiThrows(() => M.memroiIndex(lb, { arms: "nope" }, sim), /Map or an object/, "malformed outcomes");
memroiThrows(() => M.memroiIndex({ fields_total: 110, arms: [] }, flatFo, flatSim), /list arms/, "empty leaderboard arms");
memroiThrows(() => M.memroiIndex({ fields_total: 110, probes_total: 24, arms: [{ arm: "raw_history" }] }, flatFo, flatSim),
  /must list no_memory/, "leaderboard without no_memory");
const noMemSim = cloneFlatSim();
noMemSim.arms = noMemSim.arms.filter((a) => a.arm !== "no_memory");
memroiThrows(() => M.memroiIndex(flatLb, flatFo, noMemSim), /missing simulated price for no_memory/,
  "missing no_memory price");
const zeroNoMemSim = cloneFlatSim();
zeroNoMemSim.arms.find((a) => a.arm === "no_memory").agent_usd_mean = 0;
memroiThrows(() => M.memroiIndex(flatLb, flatFo, zeroNoMemSim), /C_no/, "zero C_no");
const negNoMemSim = cloneFlatSim();
negNoMemSim.arms.find((a) => a.arm === "no_memory").agent_usd_mean = -1;
memroiThrows(() => M.memroiIndex(flatLb, flatFo, negNoMemSim), /C_no/, "negative C_no");
for (const badProbes of [0, -24, "24", NaN, undefined]) {
  const bad = cloneFlatLb();
  bad.probes_total = badProbes;
  memroiThrows(() => M.memroiIndex(bad, flatFo, flatSim), /probes_total/, "probes_total " + String(badProbes));
}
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
/* No medians: zero build for every memory arm is valid (buildX 0), zero agent is valid (turn clamp) */
const zeroBuildSim = cloneFlatSim();
for (const arm of ["ideal", "a", "b", "z"]) {
  const entry = zeroBuildSim.arms.find((x) => x.arm === arm);
  entry.memory_usd_mean = 0;
  entry.memory_usd_per_repeat = [0, 0, 0, 0, 0];
}
const zeroBuildIdx = M.memroiIndex(flatLb, flatFo, zeroBuildSim);
ok(zeroBuildIdx.rows.filter((r) => r.role === "memory").every((r) => r.buildX === 0),
  "zero build for every memory arm gives buildX 0");
const zeroAgentSim = cloneFlatSim();
zeroAgentSim.arms.find((x) => x.arm === "b").agent_usd_mean = 0;
zeroAgentSim.arms.find((x) => x.arm === "b").agent_usd_per_repeat = [0, 0, 0, 0, 0];
const zeroAgentIdx = M.memroiIndex(flatLb, flatFo, zeroAgentSim);
approx(zeroAgentIdx.rows.find((r) => r.arm === "b").turnX, 1, 1e-12, "zero agent clamps turnX to 1");

/* ---------- validators on the committed snapshots ---------- */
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

/* Node tests for spaces/leaderboard/assets/model.js (pure ROI model).
   Run with: node tests/test_leaderboard_model.js
   Loads the committed Space data files and cross-checks every formula,
   rank, spread, booked comparison and CSV row independently. */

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
const outByArm = new Map(fo.arms.map((a) => [a.arm, a]));

/* Independent reference implementation used by the test (does not call the model). */
function independentDerive(N, lam, k) {
  const F0 = F;
  const rawSim = simByArm.get("raw_history");
  const C_R0 = rawSim.agent_usd_mean;
  const V = (k * C_R0) / F0;
  const rows = lb.arms.map((a) => {
    const o = outByArm.get(a.arm);
    const s = simByArm.get(a.arm);
    const P = o.correct_mean, W = o.incorrect_mean, U = o.unknown_mean;
    const Q = F0 - U - lam * W;
    const build = s.memory_usd_mean;
    const agent0 = s.agent_usd_mean;
    const agent = k * agent0;
    const cAtN = build / N + agent;
    const role = a.arm === "raw_history" ? "baseline" : a.arm === "no_memory" ? "calibration" : "memory";
    const roi = role === "baseline" ? 0 : (Q * V) / cAtN - 1;
    const D = Q * V - agent;
    const delta = N * D - build;
    const nstar = role === "baseline" ? null : (D > 0 ? (build === 0 ? 0 : build / D) : null);
    const roiAt1 = role === "baseline" ? 0 : (Q * V) / (build + agent) - 1;
    const roiInf = role === "baseline" ? 0 : (Q * V) / agent - 1;
    const lambdaStar = W > 0 ? (F0 - U - cAtN / V) / W : null;
    const cpcf = P > 0 ? cAtN / P : null;
    return { arm: a.arm, role, P, W, U, Q, build, agent0, agent, total: build + agent, roi, delta, nstar, roiAt1, roiInf, lambdaStar, cpcf, D };
  });
  const mem = rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (b.roi - a.roi) || (b.P - a.P) || a.arm.localeCompare(b.arm));
  mem.forEach((r, i) => { r.rank = i + 1; });
  return rows;
}
function compareToIndependent(rows, N, lam, k, label) {
  const ref = independentDerive(N, lam, k);
  const refBy = new Map(ref.map((r) => [r.arm, r]));
  ok(rows.length === ref.length, label + ": row count");
  for (const r of rows) {
    const e = refBy.get(r.arm);
    if (e.rank == null) ok(r.rank == null, label + " " + r.arm + " rank null");
    else approx(r.rank, e.rank, 1e-12, label + " " + r.arm + " rank");
    approx(r.Q, e.Q, 1e-12, label + " " + r.arm + " Q");
    approx(r.roi, e.roi, 1e-9, label + " " + r.arm + " roi");
    approx(r.deltaAtN, e.delta, 1e-9, label + " " + r.arm + " delta");
    approx(r.agent, e.agent, 1e-12, label + " " + r.arm + " agent");
    approx(r.buildUsed, e.build, 1e-12, label + " " + r.arm + " build");
    approx(r.total, e.total, 1e-12, label + " " + r.arm + " total");
    approx(r.roiAt1, e.roiAt1, 1e-9, label + " " + r.arm + " roi1");
    approx(r.roiInf, e.roiInf, 1e-9, label + " " + r.arm + " roiInf");
    if (e.cpcf == null) ok(r.cpcfAtN == null, label + " " + r.arm + " cpcf null");
    else approx(r.cpcfAtN, e.cpcf, 1e-12, label + " " + r.arm + " cpcf");
    if (e.lambdaStar == null) ok(r.lambdaStar == null, label + " " + r.arm + " lambdaStar null");
    else approx(r.lambdaStar, e.lambdaStar, 1e-9, label + " " + r.arm + " lambdaStar");
    if (e.nstar == null) ok(r.nstarKind === "never" || r.nstarKind === "baseline", label + " " + r.arm + " nstar never");
    else {
      ok(r.nstarKind === "value" || r.nstarKind === "zero", label + " " + r.arm + " nstar kind");
      approx(r.nstarValue, e.nstar, 1e-9, label + " " + r.arm + " nstar value");
    }
  }
}

/* Default control values at λ=10, N=10, k=1 (Layer 1) */
const defaultRows = M.deriveArms(lb, outcomes, sim, 10, 10, 1);
compareToIndependent(defaultRows, 10, 10, 1, "default");
const byArm = new Map(defaultRows.map((r) => [r.arm, r]));
const expectedOrder = ["ledgermind", "langmem", "hindsight", "claude_mem", "mem0_oss", "honcho", "reme", "graphiti", "letta", "memobase", "sqlite_fts5", "cognee", "supermemory"];
const memoryByRank = defaultRows.filter((r) => r.role === "memory").slice().sort((a, b) => a.rank - b.rank);
ok(JSON.stringify(memoryByRank.map((r) => r.arm)) === JSON.stringify(expectedOrder), "default rank order");
const profitable = memoryByRank.filter((r) => r.roi > 0);
const destructive = memoryByRank.filter((r) => r.destructive);
const notYet = memoryByRank.filter((r) => !r.destructive && r.roi <= 0 && r.nstarKind === "value" && r.nstarValue > 10);
ok(profitable.length === 7, "7 profitable at N=10");
ok(notYet.length === 2 && notYet.map((r) => r.arm).join(",") === "graphiti,letta", "2 not yet: graphiti, letta");
ok(destructive.length === 4 && destructive.map((r) => r.arm).join(",") === "memobase,sqlite_fts5,cognee,supermemory", "4 destructive");
approx(byArm.get("ledgermind").roi, 3.4801, 0.01, "ledgermind ROI ~+348%");
approx(byArm.get("ledgermind").deltaAtN, 1.4930, 0.01, "ledgermind delta");
approx(byArm.get("ledgermind").nstarValue, 1.33, 0.01, "ledgermind N*");
approx(byArm.get("ledgermind").lambdaStar, 40.6, 0.2, "ledgermind lambda*");
approx(byArm.get("graphiti").nstarValue, 15.88, 0.05, "graphiti N*");
approx(byArm.get("letta").nstarValue, 22.01, 0.05, "letta N*");
ok(M.ceilNStar(byArm.get("graphiti").nstarValue) === 16, "graphiti ceil 16");
ok(M.ceilNStar(byArm.get("letta").nstarValue) === 23, "letta ceil 23");
ok(M.ceilNStar(byArm.get("ledgermind").nstarValue) === 2, "ledgermind ceil 2");
ok(/Pays back from reuse 2/.test(M.verdictText(byArm.get("ledgermind"), 10, 10)), "ledgermind verdict");
ok(/Not yet at N=10/.test(M.verdictText(byArm.get("graphiti"), 10, 10)), "graphiti verdict text");
ok(/Destroys value at λ=10/.test(M.verdictText(byArm.get("sqlite_fts5"), 10, 10)), "sqlite destructive verdict");
ok(byArm.get("sqlite_fts5").buildUsed === 0 && byArm.get("sqlite_fts5").localBuild === true, "sqlite build 0 + local build flag");
ok(!("upperBound" in byArm.get("sqlite_fts5")) && !("buildNotMetered" in byArm.get("sqlite_fts5")), "no upper-bound flags on derived rows");
ok(M.isUpperBoundArm === undefined, "isUpperBoundArm removed from model exports");
for (const r of defaultRows) {
  ok(r.localBuild === (r.arm === "sqlite_fts5"), "localBuild only for sqlite_fts5: " + r.arm);
}
ok(byArm.get("raw_history").roi === 0 && byArm.get("raw_history").nstarKind === "baseline", "raw_history baseline ROI 0");
ok(byArm.get("no_memory").roi === -1 && byArm.get("no_memory").nstarKind === "never", "no_memory calibration -100%");
approx(byArm.get("raw_history").baseK.V, simByArm.get("raw_history").agent_usd_mean / 110, 1e-12, "V from raw_history mean");
approx(simByArm.get("raw_history").agent_usd_mean, 0.2441, 0.0001, "raw_history simulated mean vs reference");
for (const arm of ["raw_history", "no_memory", "sqlite_fts5"]) {
  ok(simByArm.get(arm).memory_usd_mean === 0, arm + " simulated build 0");
}

/* N* rules: zero build, ceil edges */
ok(M.ceilNStar(0) === 0 && M.ceilNStar(0.17) === 1 && M.ceilNStar(1) === 1 && M.ceilNStar(1.83) === 2, "ceilNStar edges");
ok(M.ceilNStar(15.88) === 16 && M.ceilNStar(22.01) === 23, "ceilNStar large");
ok(M.verdictKind(byArm.get("sqlite_fts5"), 10) === "destructive", "verdict kind destructive");
const zeroCase = M.deriveArms(lb, outcomes, sim, 10, 1, 1).find((r) => r.arm === "sqlite_fts5");
ok(zeroCase.nstarKind === "zero" && zeroCase.nstarValue === 0, "sqlite λ=1 N*=0 zero-build");
ok(/Pays back from the 1st use; C_build = \$0/.test(M.verdictText(zeroCase, 10, 1)), "sqlite λ=1 verdict from 1st use C_build=$0");
ok(zeroCase.localBuild === true && !("upperBound" in zeroCase), "sqlite local build at λ=1 without upper-bound flag");
ok(M.verdictText(zeroCase, 10, 1).indexOf("upper") === -1, "sqlite λ=1 verdict has no upper-bound suffix");
const mem0Lam1 = M.deriveArms(lb, outcomes, sim, 10, 1, 1).find((r) => r.arm === "mem0_oss");
approx(mem0Lam1.nstarValue, 0.1662, 0.001, "mem0_oss λ=1 N*");
ok(M.verdictKind(mem0Lam1, 10) === "first-use", "mem0_oss λ=1 from 1st use");
const mem0Lam20 = M.deriveArms(lb, outcomes, sim, 10, 20, 1).find((r) => r.arm === "mem0_oss");
ok(mem0Lam20.nstarKind === "never" && mem0Lam20.destructive, "mem0_oss λ=20 never/destructive");

/* Grid over λ, N, k against independent implementation */
for (const lam of [1, 2, 5, 10, 20]) {
  for (const N of [1, 5, 10, 20]) {
    for (const k of [0.5, 1, 2, 10]) {
      const rows = M.deriveArms(lb, outcomes, sim, N, lam, k);
      compareToIndependent(rows, N, lam, k, "grid λ=" + lam + " N=" + N + " k=" + k);
    }
  }
}
const lam1 = M.deriveArms(lb, outcomes, sim, 10, 1, 1);
const sql1 = lam1.find((r) => r.arm === "sqlite_fts5");
ok(sql1.rank === 1, "sqlite_fts5 rank 1 at λ=1");
approx(sql1.roi, 7.335, 0.02, "sqlite_fts5 ROI at λ=1 ~+733%");
const mem0At1 = lam1.find((r) => r.arm === "mem0_oss");
ok(mem0At1.rank === 2, "mem0_oss rank 2 at λ=1");
const lam20 = M.deriveArms(lb, outcomes, sim, 10, 20, 1);
ok(lam20.filter((r) => r.role === "memory").slice().sort((a, b) => a.rank - b.rank)[0].arm === "ledgermind", "ledgermind leads at λ=20");
approx(byArm.get("ledgermind").roi, 3.4801, 0.01, "ledgermind λ=10");
approx(lam20.find((r) => r.arm === "ledgermind").roi, 2.341, 0.01, "ledgermind λ=20 ROI +234.1%");

/* k scaling: C_build fixed, C_agent and V scale */
const base1 = M.deriveArms(lb, outcomes, sim, 10, 10, 1);
const base2 = M.deriveArms(lb, outcomes, sim, 10, 10, 2);
for (const arm of ["ledgermind", "honcho", "sqlite_fts5"]) {
  const a1 = base1.find((r) => r.arm === arm), a2 = base2.find((r) => r.arm === arm);
  approx(a2.buildUsed, a1.buildUsed, 1e-12, arm + " C_build not scaled by k");
  approx(a2.agent, 2 * a1.agent, 1e-12, arm + " C_agent scaled by k");
  approx(a2.agentRatioRaw, a1.agentRatioRaw, 1e-12, arm + " relative agent ratio independent of k");
  approx(a2.total, a2.buildUsed + a2.agent, 1e-12, arm + " total = build + agent");
}
approx(base2.find((r) => r.arm === "ledgermind").roi, 5.10, 0.01, "ledgermind k=2 ROI +510.0%");
approx(M.deriveArms(lb, outcomes, sim, 10, 10, 10).find((r) => r.arm === "ledgermind").roi, 7.586, 0.01, "ledgermind k=10 ROI +758.6%");
ok(M.lambdaSensitivity(lb, outcomes, sim, 10, 1, [1, 2, 5, 10, 20])[1].find((r) => r.arm === "sqlite_fts5").rank === 1, "lambdaSensitivity helper");

/* N horizon control for ledgermind */
for (const [N, roi, delta] of [[1, -0.226, -0.056], [5, 1.924, 0.6323], [10, 3.4801, 1.4930], [20, 5.100, 3.2134]]) {
  const row = M.deriveArms(lb, outcomes, sim, N, 10, 1).find((r) => r.arm === "ledgermind");
  approx(row.roi, roi, 0.01, "ledgermind N=" + N + " ROI");
  approx(row.deltaAtN, delta, 0.01, "ledgermind N=" + N + " delta");
}

/* Honcho rounding identity: total = memory + agent, per repeat and mean */
const honcho = simByArm.get("honcho");
approx(honcho.total_usd_mean, honcho.memory_usd_mean + honcho.agent_usd_mean, 1e-8, "honcho mean total=memory+agent");
for (let i = 0; i < 5; i++) {
  approx(honcho.total_usd_per_repeat[i], honcho.memory_usd_per_repeat[i] + honcho.agent_usd_per_repeat[i], 1e-8, "honcho repeat " + (i + 1) + " total");
}
const honchoRow = byArm.get("honcho");
approx(honchoRow.total, honchoRow.buildUsed + honchoRow.agent, 1e-8, "honcho model C_total = build + agent");

/* Per-repeat direct spread and ROI/rank */
for (const r of stateMemory(base1)) {
  const s = simByArm.get(r.arm);
  ok(r.perRepeatBuild.length === 5 && r.perRepeatAgent.length === 5 && r.perRepeatTotal.length === 5, r.arm + " per-repeat lengths");
  for (let i = 0; i < 5; i++) {
    approx(r.perRepeatBuild[i], s.memory_usd_per_repeat[i], 1e-12, r.arm + " build per repeat");
    approx(r.perRepeatAgent[i], s.agent_usd_per_repeat[i], 1e-12, r.arm + " agent per repeat");
    approx(r.perRepeatTotal[i], s.total_usd_per_repeat[i], 1e-12, r.arm + " total per repeat");
    const o = outByArm.get(r.arm);
    const qr = 110 - o.unknown_per_repeat[i] - 10 * o.incorrect_per_repeat[i];
    approx(r.perRepeatQ[i], qr, 1e-12, r.arm + " Q per repeat");
    const V = simByArm.get("raw_history").agent_usd_mean / 110;
    const c = s.memory_usd_per_repeat[i] / 10 + s.agent_usd_per_repeat[i];
    approx(r.perRepeatRoi[i], (qr * V) / c - 1, 1e-9, r.arm + " ROI per repeat");
  }
  const vals = r.perRepeatRoi;
  approx(r.roiRange[0], Math.min(...vals), 1e-12, r.arm + " ROI range min");
  approx(r.roiRange[1], Math.max(...vals), 1e-12, r.arm + " ROI range max");
  ok(r.rankRange[0] <= r.rankRange[1], r.arm + " rank range order");
}
function stateMemory(rows) { return rows.filter((r) => r.role === "memory"); }
for (let i = 0; i < 5; i++) {
  const atRepeat = stateMemory(base1).slice().sort((a, b) =>
    (b.perRepeatRoi[i] - a.perRepeatRoi[i]) || (b.P - a.P) || a.arm.localeCompare(b.arm));
  atRepeat.forEach((r, idx) => approx(r.rankPerRepeat[i], idx + 1, 1e-12, r.arm + " rank repeat " + (i + 1)));
}
const sqliteSpread = byArm.get("sqlite_fts5");
ok(sqliteSpread.roiRange[0] < -1.4 && sqliteSpread.roiRange[1] < -1.3, "sqlite per-repeat ROI range");

/* Repeat ids can be listed in any order; mapping to repeat 1..5 is by id */
const shuffled = JSON.parse(JSON.stringify(sim));
for (const entry of shuffled.arms) {
  entry.repeat_ids = entry.repeat_ids.slice().reverse();
  entry.memory_usd_per_repeat = entry.memory_usd_per_repeat.slice().reverse();
  entry.agent_usd_per_repeat = entry.agent_usd_per_repeat.slice().reverse();
  entry.total_usd_per_repeat = entry.total_usd_per_repeat.slice().reverse();
  entry.source_runs = entry.source_runs.slice().reverse();
}
M.validateSimulated(lb, shuffled);
const shuffledRows = M.deriveArms(lb, outcomes, shuffled, 10, 10, 1);
for (const arm of expectedOrder) {
  const a = byArm.get(arm), b = shuffledRows.find((r) => r.arm === arm);
  approx(a.roi, b.roi, 1e-12, arm + " shuffled repeat ids ROI");
  ok(JSON.stringify(a.perRepeatQ) === JSON.stringify(b.perRepeatQ), arm + " shuffled repeat ids Q order");
  ok(JSON.stringify(a.perRepeatAgent) === JSON.stringify(b.perRepeatAgent), arm + " shuffled repeat ids agent order");
  ok(JSON.stringify(a.perRepeatRoi) === JSON.stringify(b.perRepeatRoi), arm + " shuffled repeat ids ROI per repeat order");
}

/* Booked vs simulated comparison (fixed Layer 1) */
const booked = M.bookedComparison(lb, outcomes, sim);
ok(booked.bookedProfitable === 4 && booked.simProfitable === 7, "booked 4 vs simulated 7 profitable");
ok(booked.memoryArms === 13, "13 memory arms in booked comparison");
approx(booked.C_R_booked, lb.arms.find((a) => a.arm === "raw_history").cost_agent_usd_mean, 1e-12, "booked baseline from leaderboard");
approx(booked.C_R_sim, simByArm.get("raw_history").agent_usd_mean, 1e-12, "sim baseline from cost-simulated");
approx(booked.C_R_booked, 0.1236, 1e-9, "booked baseline reference");
approx(booked.V_booked, 0.1236 / 110, 1e-12, "booked V");
approx(booked.V_sim, booked.C_R_sim / 110, 1e-12, "sim V");
const g = booked.byArm.get("graphiti"), l = booked.byArm.get("letta");
ok(g.rankBooked === 9 && g.rankSim === 8, "graphiti booked 9 -> sim 8");
ok(l.rankBooked === 8 && l.rankSim === 9, "letta booked 8 -> sim 9");
approx(l.bookedBuild, 0.1784, 1e-9, "letta booked build reference");
approx(l.simBuild, 0.39843169, 1e-6, "letta simulated build");
approx(g.roiBooked, -0.586, 0.01, "graphiti booked ROI -58.6%");
approx(booked.byArm.get("ledgermind").roiBooked, 1.461, 0.01, "ledgermind booked ROI +146.1%");
approx(booked.byArm.get("mem0_oss").roiBooked, -0.089, 0.01, "mem0_oss booked ROI -8.9%");
ok(booked.byArm.get("sqlite_fts5").bookedBuild === 0 && booked.byArm.get("sqlite_fts5").simBuild === 0, "sqlite build 0 both sources");
ok(booked.baseline.roiBooked === 0 && booked.baseline.roiSim === 0, "booked baseline ROI 0");

/* CSV view */
const csvRows = stateMemory(base1).slice().sort((a, b) => a.rank - b.rank);
const view = M.csvView(csvRows, defaultRows, { horizon: 10, lambda: 10, k: 1 });
ok(view.lines.length === 14, "CSV header + 13 rows");
ok(view.filename === "memroi-roi-at-n10-lambda10-agentx1.csv", "CSV filename");
for (const token of ["layer1_roi_at_10", "layer1_verdict", "horizon_n", "lambda_error", "agent_price_multiplier", "c_build_usd_used", "c_agent_usd_k", "c_total_usd", "repeat_ids", "source_runs"]) {
  ok(view.header.includes(token), "CSV header includes " + token);
}
ok(!view.header.includes("upper_bound") && view.header.includes("local_build"), "CSV header uses local_build, not upper_bound");
ok(view.lines.join("\n").toLowerCase().indexOf("upper bound") === -1, "CSV lines contain no upper-bound wording");
ok(view.lines.join("\n").toLowerCase().indexOf("not metered") === -1, "CSV lines contain no not-metered wording");
function parseCsvLine(line) {
  const out = []; let cur = ""; let q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) {
      if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; }
      else if (ch === '"') q = false;
      else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}
const col = Object.fromEntries(view.header.map((h, i) => [h, i]));
for (const line of view.lines.slice(1)) {
  const cells = parseCsvLine(line);
  const arm = cells[col.arm];
  const build = Number(cells[col.c_build_usd_used]);
  const agentK = Number(cells[col.c_agent_usd_k]);
  const total = Number(cells[col.c_total_usd]);
  approx(total, build + agentK, 1e-12, "CSV " + arm + " c_total == c_build + c_agent(k)");
  approx(Number(cells[col.c_agent_usd_mean]), Number(simByArm.get(arm).agent_usd_mean), 1e-12, "CSV " + arm + " agent mean");
  approx(Number(cells[col.lambda_error]), 10, 1e-12, "CSV lambda");
  approx(Number(cells[col.horizon_n]), 10, 1e-12, "CSV N");
  approx(Number(cells[col.agent_price_multiplier]), 1, 1e-12, "CSV k");
  ok(cells[col.repeat_ids] === "1|2|3|4|5", "CSV repeat_ids " + arm);
  ok(cells[col.source_runs].split("|").every((p) => !p.startsWith("/")), "CSV relative source_runs " + arm);
  ok(cells[col.local_build] === (arm === "sqlite_fts5" ? "true" : "false"), "CSV local_build " + arm);
  ok(cells[col.verdict].toLowerCase().indexOf("upper bound") === -1, "CSV verdict no upper bound " + arm);
}
const rowsK2 = stateMemory(M.deriveArms(lb, outcomes, sim, 5, 5, 2)).slice().sort((a, b) => a.rank - b.rank);
const viewK2 = M.csvView(rowsK2, defaultRows, { horizon: 5, lambda: 5, k: 2 });
ok(viewK2.filename === "memroi-roi-at-n5-lambda5-agentx2.csv", "CSV filename k/N/λ");
const ledCell = parseCsvLine(viewK2.lines.find((line) => line.includes(",ledgermind,")));
approx(Number(ledCell[col.c_agent_usd_k]), 2 * simByArm.get("ledgermind").agent_usd_mean, 1e-12, "CSV k=2 agent");
approx(Number(ledCell[col.c_build_usd_used]), simByArm.get("ledgermind").memory_usd_mean, 1e-12, "CSV k=2 build unscaled");
ok(Number(ledCell[col.c_total_usd]) === Number(ledCell[col.c_build_usd_used]) + Number(ledCell[col.c_agent_usd_k]), "CSV k=2 total identity exact float");

/* ---------- §01 MemROI Index (memory histogram) ---------- */
ok(typeof M.memroiIndex === "function" && typeof M.lowerIsBetterScore === "function" && typeof M.compareIndexRows === "function", "index helpers exported");
ok(M.INDEX_RANGE_ZERO_SCORE === 100, "zero-range score constant");

function independentIndex(lbArg, foArg, simArg) {
  const fields = foArg.fields_total;
  const outBy = new Map(foArg.arms.map((a) => [a.arm, a]));
  const simBy = new Map(simArg.arms.map((a) => [a.arm, a]));
  const raw = lbArg.arms.map((a) => {
    const o = outBy.get(a.arm), s = simBy.get(a.arm);
    const role = a.arm === "raw_history" ? "baseline" : a.arm === "no_memory" ? "calibration" : "memory";
    return {
      arm: a.arm, role, P: o.correct_mean, buildUsed: s.memory_usd_mean, agent0: s.agent_usd_mean,
      total: s.memory_usd_mean + s.agent_usd_mean,
      rank: null,
      localBuild: role === "memory" && Array.isArray(a.memory_cost_status) && a.memory_cost_status.includes("not_applicable"),
      pRepeat: o.correct_per_repeat, buildRepeat: s.memory_usd_per_repeat, agentRepeat: s.agent_usd_per_repeat,
    };
  });
  const minB = Math.min(...raw.map((r) => r.buildUsed)), maxB = Math.max(...raw.map((r) => r.buildUsed));
  const minA = Math.min(...raw.map((r) => r.agent0)), maxA = Math.max(...raw.map((r) => r.agent0));
  const lower = (v, lo, hi) => (hi > lo ? Math.min(100, Math.max(0, 100 * (hi - v) / (hi - lo))) : 100);
  const lowerLinear = (v, lo, hi) => (hi > lo ? 100 * (hi - v) / (hi - lo) : 100);
  for (const r of raw) {
    r.A = fields > 0 ? 100 * r.P / fields : 0;
    r.B = lower(r.buildUsed, minB, maxB);
    r.G = lower(r.agent0, minA, maxA);
    r.I = (r.A + r.B + r.G) / 3;
    r.iPerRepeat = r.pRepeat.map((p, j) => {
      const A_r = fields > 0 ? 100 * p / fields : 0;
      const B_r = lowerLinear(r.buildRepeat[j], minB, maxB);
      const G_r = lowerLinear(r.agentRepeat[j], minA, maxA);
      return (A_r + B_r + G_r) / 3;
    });
    r.iRange = { min: Math.min(...r.iPerRepeat), max: Math.max(...r.iPerRepeat) };
  }
  const ranked = raw.filter((r) => r.role === "memory").slice().sort((x, y) =>
    (y.I - x.I) || (y.A - x.A) || ((x.buildUsed + x.agent0) - (y.buildUsed + y.agent0)) || x.arm.localeCompare(y.arm));
  ranked.forEach((r, i) => { r.rank = i + 1; });
  return {
    rows: ranked.concat(raw.filter((r) => r.role !== "memory")),
    ranked,
    reference: raw.filter((r) => r.role !== "memory"),
    ranges: { F: fields, build: { min: minB, max: maxB }, agent: { min: minA, max: maxA } },
  };
}

const idx = M.memroiIndex(lb, outcomes, sim);
const idxRef = independentIndex(lb, fo, sim);
ok(idx.ranked.length === 13 && idx.reference.length === 2 && idx.rows.length === 15, "index row counts 13 ranked + 2 anchors");
const indexOrder = ["ledgermind", "sqlite_fts5", "langmem", "hindsight", "mem0_oss", "claude_mem", "honcho", "reme", "memobase", "graphiti", "letta", "cognee", "supermemory"];
ok(JSON.stringify(idx.ranked.map((r) => r.arm)) === JSON.stringify(indexOrder), "index rank order");
ok(idx.ranked.every((r, i) => r.rank === i + 1), "index ranks 1..13 without gaps");
ok(idx.reference.every((r) => r.rank === null && r.arm !== "sqlite_fts5"), "anchors ranked null");
const idxBy = new Map(idx.rows.map((r) => [r.arm, r]));
const refIdxBy = new Map(idxRef.rows.map((r) => [r.arm, r]));
for (const r of idx.rows) {
  const e = refIdxBy.get(r.arm);
  ok(r.role === e.role, "index role " + r.arm);
  approx(r.A, e.A, 1e-12, "index A " + r.arm);
  approx(r.B, e.B, 1e-12, "index B " + r.arm);
  approx(r.G, e.G, 1e-12, "index G " + r.arm);
  approx(r.I, e.I, 1e-12, "index I " + r.arm);
  approx(r.buildUsed, e.buildUsed, 1e-12, "index build " + r.arm);
  approx(r.agent0, e.agent0, 1e-12, "index agent0 " + r.arm);
  approx(r.total, e.total, 1e-12, "index total " + r.arm);
  ok(r.localBuild === e.localBuild, "index localBuild " + r.arm);
  if (e.rank === null) ok(r.rank === null, "index rank null " + r.arm);
  else approx(r.rank, e.rank, 1e-12, "index rank " + r.arm);
  ok(Array.isArray(r.iPerRepeat) && r.iPerRepeat.length === 5, "index iPerRepeat length " + r.arm);
  for (let j = 0; j < 5; j++) {
    ok(Number.isFinite(r.iPerRepeat[j]), "index iPerRepeat finite " + r.arm + " repeat " + j);
    approx(r.iPerRepeat[j], e.iPerRepeat[j], 1e-12, "index iPerRepeat " + r.arm + " repeat " + j);
  }
  approx(r.iRange.min, e.iRange.min, 1e-12, "index iRange min " + r.arm);
  approx(r.iRange.max, e.iRange.max, 1e-12, "index iRange max " + r.arm);
  ok(r.iRange.min <= r.iRange.max, "index iRange ordered " + r.arm);
  ok(r.iRange.min <= r.I && r.I <= r.iRange.max, "index I inside iRange " + r.arm);
  const meanIr = r.iPerRepeat.reduce((sum, v) => sum + v, 0) / r.iPerRepeat.length;
  /* 1e-6 covers snapshot rounding of the mean fields (max diff ~5.7e-7); synthetic fixtures use 1e-12. */
  approx(meanIr, r.I, 1e-6, "index mean(I_r) ~ I " + r.arm);
}
approx(idx.ranges.F, 110, 1e-12, "index ranges F");
approx(idx.ranges.build.min, 0, 1e-12, "index build min");
approx(idx.ranges.build.max, 1.00324868, 1e-9, "index build max");
approx(idx.ranges.agent.min, 0.01027248, 1e-9, "index agent min");
approx(idx.ranges.agent.max, 0.2441337, 1e-9, "index agent max");
ok(idx.weights.A === 1 / 3 && idx.weights.B === 1 / 3 && idx.weights.G === 1 / 3, "index equal weights 1/3");
/* Control table from the plan §3.3 (one decimal display values) */
const controlTable = {
  ledgermind: [96.7, 77.3, 95.8, 89.9], sqlite_fts5: [69.3, 100.0, 95.7, 88.3],
  langmem: [95.6, 66.6, 96.5, 86.2], hindsight: [82.0, 77.5, 98.8, 86.1],
  mem0_oss: [62.0, 97.8, 97.3, 85.7], claude_mem: [98.0, 58.7, 92.1, 82.9],
  honcho: [82.4, 70.7, 91.4, 81.5], reme: [74.0, 73.1, 95.5, 80.9],
  memobase: [21.5, 94.8, 97.8, 71.3], graphiti: [70.9, 50.7, 89.8, 70.5],
  letta: [52.2, 60.3, 93.5, 68.7], cognee: [59.6, 48.0, 93.0, 66.9],
  supermemory: [52.4, 0.0, 80.1, 44.2],
};
for (const [arm, vals] of Object.entries(controlTable)) {
  const r = idxBy.get(arm);
  approx(r.A, vals[0], 0.05, arm + " control A");
  approx(r.B, vals[1], 0.05, arm + " control B");
  approx(r.G, vals[2], 0.05, arm + " control G");
  approx(r.I, vals[3], 0.05, arm + " control I");
}
const sqlIdx = idxBy.get("sqlite_fts5");
ok(sqlIdx.rank === 2 && sqlIdx.buildUsed === 0 && sqlIdx.B === 100 && sqlIdx.localBuild === true, "sqlite_fts5 #2, $0 build, B=100");
ok(idxBy.get("ledgermind").rank === 1 && idxBy.get("supermemory").rank === 13 && idxBy.get("supermemory").B === 0, "ledgermind #1, supermemory #13 B=0");
const rawIdx = idxBy.get("raw_history"), noIdx = idxBy.get("no_memory");
ok(rawIdx.A === 100 && rawIdx.B === 100 && rawIdx.G === 0 && rawIdx.rank === null, "raw_history anchor values");
ok(noIdx.A === 0 && noIdx.B === 100 && noIdx.G === 100 && noIdx.rank === null, "no_memory anchor values");
approx(rawIdx.I, 200 / 3, 1e-12, "raw_history anchor I");
approx(noIdx.I, 200 / 3, 1e-12, "no_memory anchor I");

/* Control 5-repeat I_r min–max from the plan (descriptive range, 2 decimals) */
const controlRanges = {
  ledgermind: [89.13, 90.23], sqlite_fts5: [88.23, 88.54],
  langmem: [85.53, 86.78], hindsight: [85.49, 86.79],
  mem0_oss: [85.35, 86.07], claude_mem: [82.44, 83.35],
  honcho: [81.07, 81.80], reme: [79.08, 82.80],
  memobase: [68.27, 74.20], graphiti: [69.22, 72.07],
  letta: [66.21, 70.70], cognee: [63.56, 69.76],
  supermemory: [41.96, 48.71], raw_history: [66.64, 66.71],
  no_memory: [66.63, 66.69],
};
for (const [arm, vals] of Object.entries(controlRanges)) {
  const r = idxBy.get(arm);
  approx(r.iRange.min, vals[0], 0.01, arm + " control iRange min");
  approx(r.iRange.max, vals[1], 0.01, arm + " control iRange max");
}
/* sqlite_fts5: $0 build on every repeat -> B_r = 100 on every repeat */
const sqlOut = outByArm.get("sqlite_fts5");
const sqlSim = simByArm.get("sqlite_fts5");
for (let j = 0; j < 5; j++) {
  ok(sqlSim.memory_usd_per_repeat[j] === 0, "sqlite repeat " + j + " build is 0");
  const A_r = 100 * sqlOut.correct_per_repeat[j] / F;
  const G_r = 100 * (idx.ranges.agent.max - sqlSim.agent_usd_per_repeat[j]) /
    (idx.ranges.agent.max - idx.ranges.agent.min);
  approx(sqlIdx.iPerRepeat[j], (A_r + 100 + G_r) / 3, 1e-12, "sqlite iPerRepeat uses B_r=100 repeat " + j);
}

/* Dynamic ranges: mutate simulated data (per-repeat, mean, total) and validate */
const mutatedSim = cloneSim();
const supEntry = mutatedSim.arms.find((a) => a.arm === "supermemory");
for (let i = 0; i < 5; i++) {
  const agentR = supEntry.agent_usd_per_repeat[i];
  supEntry.memory_usd_per_repeat[i] = 0.1;
  supEntry.total_usd_per_repeat[i] = 0.1 + agentR;
}
supEntry.memory_usd_mean = 0.1;
supEntry.total_usd_mean = 0.1 + supEntry.agent_usd_mean;
M.validateSimulated(lb, mutatedSim);
const mutatedIdx = M.memroiIndex(lb, outcomes, mutatedSim);
const mutatedRef = independentIndex(lb, fo, mutatedSim);
for (const r of mutatedIdx.rows) {
  const e = mutatedRef.rows.find((x) => x.arm === r.arm);
  approx(r.A, e.A, 1e-12, "mutated A " + r.arm);
  approx(r.B, e.B, 1e-12, "mutated B " + r.arm);
  approx(r.G, e.G, 1e-12, "mutated G " + r.arm);
  approx(r.I, e.I, 1e-12, "mutated I " + r.arm);
  for (let j = 0; j < 5; j++) {
    approx(r.iPerRepeat[j], e.iPerRepeat[j], 1e-12, "mutated iPerRepeat " + r.arm + " repeat " + j);
  }
  approx(r.iRange.min, e.iRange.min, 1e-12, "mutated iRange min " + r.arm);
  approx(r.iRange.max, e.iRange.max, 1e-12, "mutated iRange max " + r.arm);
}
approx(mutatedIdx.ranges.build.max, 0.52180661, 1e-9, "mutated build max changes to cognee");
ok(Math.abs(mutatedIdx.ranked.find((r) => r.arm === "supermemory").B - idxBy.get("supermemory").B) > 1, "mutated build changes supermemory B");
ok(mutatedIdx.ranked.find((r) => r.arm === "supermemory").rank < idxBy.get("supermemory").rank, "mutated prices change rank dynamically");
ok(JSON.stringify(mutatedIdx.ranked.map((r) => r.arm)) !== JSON.stringify(idx.ranked.map((r) => r.arm)), "mutated data changes index order");

/* Zero ranges -> score 100; lowerIsBetterScore validation */
ok(M.lowerIsBetterScore(0.2, 0.2, 0.2) === 100, "zero range -> 100");
ok(M.lowerIsBetterScore(0, 0, 0) === 100, "zero range at 0 -> 100");
ok(M.lowerIsBetterScore(0, 0, 10) === 100, "min -> 100");
ok(M.lowerIsBetterScore(10, 0, 10) === 0, "max -> 0");
ok(M.lowerIsBetterScore(5, 0, 10) === 50, "midpoint -> 50");
throws(() => M.lowerIsBetterScore(NaN, 0, 10), /finite/, "lowerIsBetterScore NaN");
throws(() => M.lowerIsBetterScore(Infinity, 0, 10), /finite/, "lowerIsBetterScore Infinity");
throws(() => M.lowerIsBetterScore(true, 0, 10), /finite/, "lowerIsBetterScore boolean");
throws(() => M.lowerIsBetterScore("1", 0, 10), /finite/, "lowerIsBetterScore string");
throws(() => M.lowerIsBetterScore(1, 0, NaN), /finite/, "lowerIsBetterScore max NaN");

const flatLb = { fields_total: 110, arms: [
  { arm: "raw_history", memory_cost_status: ["not_applicable"] },
  { arm: "a", memory_cost_status: ["metered_proxy"] },
  { arm: "no_memory", memory_cost_status: ["not_applicable"] },
] };
const flatOutcomes = { fields_total: 110, arms: [
  { arm: "raw_history", correct_mean: 110, correct_per_repeat: [110, 110, 110, 110, 110] },
  { arm: "a", correct_mean: 55, correct_per_repeat: [55, 55, 55, 55, 55] },
  { arm: "no_memory", correct_mean: 0, correct_per_repeat: [0, 0, 0, 0, 0] },
] };
const flatSim = { arms: [
  { arm: "raw_history", memory_usd_mean: 0, agent_usd_mean: 1,
    memory_usd_per_repeat: [0, 0, 0, 0, 0], agent_usd_per_repeat: [1, 1, 1, 1, 1] },
  { arm: "a", memory_usd_mean: 0, agent_usd_mean: 1,
    memory_usd_per_repeat: [0, 0, 0, 0, 0], agent_usd_per_repeat: [1, 1, 1, 1, 1] },
  { arm: "no_memory", memory_usd_mean: 0, agent_usd_mean: 1,
    memory_usd_per_repeat: [0, 0, 0, 0, 0], agent_usd_per_repeat: [1, 1, 1, 1, 1] },
] };
const flatIdx = M.memroiIndex(flatLb, flatOutcomes, flatSim);
ok(flatIdx.rows.every((r) => r.B === 100 && r.G === 100), "flat ranges yield B=G=100 for all rows");
approx(flatIdx.rows.find((r) => r.arm === "a").I, (50 + 100 + 100) / 3, 1e-12, "flat row I");
ok(flatIdx.rows.find((r) => r.arm === "a").localBuild === false, "metered arm localBuild false");
ok(flatIdx.rows.find((r) => r.arm === "raw_history").localBuild === false, "reference arm localBuild false");
/* Flat ranges -> B_r = G_r = 100 on every repeat; I_r linear and equal to I */
for (const r of flatIdx.rows) {
  ok(Array.isArray(r.iPerRepeat) && r.iPerRepeat.length === 5, "flat iPerRepeat length " + r.arm);
  ok(r.iRange.min === r.I && r.iRange.max === r.I, "flat iRange equals I " + r.arm);
  for (let j = 0; j < 5; j++) {
    approx(r.iPerRepeat[j], r.I, 1e-12, "flat iPerRepeat " + r.arm + " repeat " + j);
  }
  const meanIr = r.iPerRepeat.reduce((sum, v) => sum + v, 0) / 5;
  approx(meanIr, r.I, 1e-12, "flat mean(I_r) equals I " + r.arm);
}
/* Synthetic varying prices: unclamped linear per-repeat scores keep mean(I_r) == I */
const linOutcomes = {
  fields_total: 110,
  arms: [
    { arm: "raw_history", correct_mean: 109.4, correct_per_repeat: [110, 108, 110, 109, 110] },
    { arm: "a", correct_mean: 55, correct_per_repeat: [50, 60, 55, 57, 53] },
    { arm: "no_memory", correct_mean: 0, correct_per_repeat: [0, 0, 0, 0, 0] },
  ],
};
const linSim = { arms: [
  { arm: "raw_history", memory_usd_mean: 0.2, agent_usd_mean: 1.0,
    memory_usd_per_repeat: [0.1, 0.3, 0.2, 0.15, 0.25],
    agent_usd_per_repeat: [0.9, 1.1, 1.0, 0.95, 1.05] },
  { arm: "a", memory_usd_mean: 2.0, agent_usd_mean: 0.5,
    memory_usd_per_repeat: [1.5, 2.5, 2.0, 1.8, 2.2],
    agent_usd_per_repeat: [0.4, 0.6, 0.5, 0.45, 0.55] },
  { arm: "no_memory", memory_usd_mean: 0.0, agent_usd_mean: 0.25,
    memory_usd_per_repeat: [0, 0, 0, 0, 0],
    agent_usd_per_repeat: [0.2, 0.3, 0.25, 0.22, 0.28] },
] };
const linIdx = M.memroiIndex(flatLb, linOutcomes, linSim);
for (const r of linIdx.rows) {
  const meanIr = r.iPerRepeat.reduce((sum, v) => sum + v, 0) / 5;
  approx(meanIr, r.I, 1e-12, "linear mean(I_r) equals I " + r.arm);
  ok(r.iRange.min <= r.I && r.I <= r.iRange.max, "linear I inside iRange " + r.arm);
}

/* Missing/invalid index inputs throw instead of silently falling back */
const badIdxOutcomes = JSON.parse(JSON.stringify(fo));
badIdxOutcomes.arms = badIdxOutcomes.arms.filter((a) => a.arm !== "ledgermind");
throws(() => M.memroiIndex(lb, badIdxOutcomes, sim), /missing outcome/, "index missing outcome");
const badIdxSim = JSON.parse(JSON.stringify(sim));
badIdxSim.arms = badIdxSim.arms.filter((a) => a.arm !== "ledgermind");
throws(() => M.memroiIndex(lb, outcomes, badIdxSim), /missing simulated/, "index missing simulated");
const negOut = JSON.parse(JSON.stringify(flatOutcomes));
negOut.arms[1].correct_mean = -1;
throws(() => M.memroiIndex(flatLb, negOut, flatSim), /within 0..110|negative|must be/, "index negative correct");
const nanOut = JSON.parse(JSON.stringify(flatOutcomes));
nanOut.arms[1].correct_mean = NaN;
throws(() => M.memroiIndex(flatLb, nanOut, flatSim), /finite/, "index NaN correct");
const strOut = JSON.parse(JSON.stringify(flatOutcomes));
strOut.arms[1].correct_mean = "55";
throws(() => M.memroiIndex(flatLb, strOut, flatSim), /finite/, "index string correct");
const negSim = JSON.parse(JSON.stringify(flatSim));
negSim.arms[1].memory_usd_mean = -0.5;
throws(() => M.memroiIndex(flatLb, flatOutcomes, negSim), />= 0|negative/, "index negative build");
const nanSim = JSON.parse(JSON.stringify(flatSim));
nanSim.arms[1].agent_usd_mean = NaN;
throws(() => M.memroiIndex(flatLb, flatOutcomes, nanSim), /finite/, "index NaN agent");
const boolSim = JSON.parse(JSON.stringify(flatSim));
boolSim.arms[1].agent_usd_mean = true;
throws(() => M.memroiIndex(flatLb, flatOutcomes, boolSim), /finite/, "index boolean agent");
throws(() => M.memroiIndex(lb, outcomes, { arms: "nope" }), /Map or an object/, "index malformed simulated");

/* Per-repeat validation directly inside memroiIndex */
const cloneFlatOutcomes = () => JSON.parse(JSON.stringify(flatOutcomes));
const cloneFlatSim = () => JSON.parse(JSON.stringify(flatSim));
const cloneFlatLb = () => JSON.parse(JSON.stringify(flatLb));
throws(() => {
  const o = cloneFlatOutcomes(); delete o.arms[1].correct_per_repeat;
  M.memroiIndex(flatLb, o, flatSim);
}, /memroiIndex: a correct_per_repeat must have 5 entries/, "per-repeat missing correct_per_repeat");
throws(() => {
  const s = cloneFlatSim(); delete s.arms[1].memory_usd_per_repeat;
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a memory_usd_per_repeat must have 5 entries/, "per-repeat missing memory_usd_per_repeat");
throws(() => {
  const s = cloneFlatSim(); delete s.arms[1].agent_usd_per_repeat;
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a agent_usd_per_repeat must have 5 entries/, "per-repeat missing agent_usd_per_repeat");
throws(() => {
  const l = cloneFlatLb(); l.repeats_per_arm = 5;
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat.pop();
  M.memroiIndex(l, o, flatSim);
}, /memroiIndex: a correct_per_repeat must have 5 entries/, "per-repeat correct length mismatch");
throws(() => {
  const s = cloneFlatSim(); s.arms[1].memory_usd_per_repeat.pop();
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a memory_usd_per_repeat must have 5 entries/, "per-repeat build length mismatch");
throws(() => {
  const s = cloneFlatSim(); s.arms[1].agent_usd_per_repeat.pop();
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a agent_usd_per_repeat must have 5 entries/, "per-repeat agent length mismatch");
throws(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[2] = NaN;
  M.memroiIndex(flatLb, o, flatSim);
}, /memroiIndex: a correct_per_repeat\[2\]: expected a finite number/, "per-repeat NaN correct");
throws(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[2] = "55";
  M.memroiIndex(flatLb, o, flatSim);
}, /memroiIndex: a correct_per_repeat\[2\]: expected a finite number/, "per-repeat string correct");
throws(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[2] = true;
  M.memroiIndex(flatLb, o, flatSim);
}, /memroiIndex: a correct_per_repeat\[2\]: expected a finite number/, "per-repeat boolean correct");
throws(() => {
  const s = cloneFlatSim(); s.arms[1].memory_usd_per_repeat[0] = "0";
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a memory_usd_per_repeat\[0\]: expected a finite number/, "per-repeat string build");
throws(() => {
  const s = cloneFlatSim(); s.arms[1].agent_usd_per_repeat[0] = true;
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a agent_usd_per_repeat\[0\]: expected a finite number/, "per-repeat boolean agent");
throws(() => {
  const s = cloneFlatSim(); s.arms[1].memory_usd_per_repeat[1] = -0.001;
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a memory_usd_per_repeat must be >= 0/, "per-repeat negative build");
throws(() => {
  const s = cloneFlatSim(); s.arms[1].agent_usd_per_repeat[1] = -0.001;
  M.memroiIndex(flatLb, flatOutcomes, s);
}, /memroiIndex: a agent_usd_per_repeat must be >= 0/, "per-repeat negative agent");
throws(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[0] = -1;
  M.memroiIndex(flatLb, o, flatSim);
}, /memroiIndex: a correct_per_repeat must be within 0\.\.110/, "per-repeat correct below 0");
throws(() => {
  const o = cloneFlatOutcomes(); o.arms[1].correct_per_repeat[0] = 111;
  M.memroiIndex(flatLb, o, flatSim);
}, /memroiIndex: a correct_per_repeat must be within 0\.\.110/, "per-repeat correct above F");
throws(() => {
  const l = cloneFlatLb(); l.repeats_per_arm = 4;
  M.memroiIndex(l, flatOutcomes, flatSim);
}, /memroiIndex: raw_history correct_per_repeat must have 4 entries/, "repeats_per_arm mismatch");
throws(() => {
  const l = cloneFlatLb(); l.repeats_per_arm = 0;
  M.memroiIndex(l, flatOutcomes, flatSim);
}, /memroiIndex: repeats_per_arm must be a positive integer/, "repeats_per_arm invalid");
throws(() => {
  const l = cloneFlatLb(); l.repeats_per_arm = true;
  M.memroiIndex(l, flatOutcomes, flatSim);
}, /memroiIndex: repeats_per_arm must be a positive integer/, "repeats_per_arm boolean");

/* compareIndexRows tie-breaks and validation */
const rowOf = (arm, I, A, b, a) => ({ arm, I, A, buildUsed: b, agent0: a });
const tieRows = [
  rowOf("b", 80, 80, 0.1, 0.1),
  rowOf("a", 80, 80, 0.1, 0.1),
  rowOf("c", 80, 90, 0.5, 0.5),
  rowOf("d", 80, 80, 0.2, 0.1),
  rowOf("e", 90, 10, 1, 1),
];
const tieSorted = tieRows.slice().sort(M.compareIndexRows).map((r) => r.arm);
ok(JSON.stringify(tieSorted) === JSON.stringify(["e", "c", "a", "b", "d"]), "compareIndexRows tie-break order");
throws(() => M.compareIndexRows(rowOf("x", NaN, 1, 1, 1), rowOf("y", 1, 1, 1, 1)), /finite/, "compareIndexRows NaN");
throws(() => M.compareIndexRows(null, rowOf("y", 1, 1, 1, 1)), /object/, "compareIndexRows null");
throws(() => M.compareIndexRows(rowOf("", 1, 1, 1, 1), rowOf("y", 1, 1, 1, 1)), /arm/, "compareIndexRows empty arm");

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

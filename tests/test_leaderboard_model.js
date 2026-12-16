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

/* ---------- §01–§02 MemROI indices: S_build, S_agent, I_final ---------- */
ok(typeof M.memroiIndex === "function" && typeof M.median === "function" && typeof M.compareIndexRows === "function",
  "new index helpers exported");
ok(M.INDEX_DEFAULTS && M.INDEX_DEFAULTS.lambda === 10 && M.INDEX_DEFAULTS.w === 0.5, "INDEX_DEFAULTS");
ok(JSON.stringify(M.INDEX_LAMBDA_PRESETS) === JSON.stringify([2, 5, 10, 20]), "INDEX_LAMBDA_PRESETS");
ok(JSON.stringify(M.INDEX_W_PRESETS) === JSON.stringify([0.5, 0.75, 0.25]), "INDEX_W_PRESETS");
ok(M.lowerIsBetterScore === undefined && M.lowerIsBetterRepeatScore === undefined &&
  M.INDEX_RANGE_ZERO_SCORE === undefined, "old index exports removed");
ok(M.LAMBDA_AXIS.join(",") === "1,2,5,10,20", "sensitivity LAMBDA_AXIS kept");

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

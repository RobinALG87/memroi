"use strict";
/* MemROI Leaderboard: renders data/leaderboard.json (snapshot of dataset
   memroi/memroi-benchmark @ v9-season1) plus the derived data/field-outcomes.json
   snapshot with the three field outcomes (correct / wrong / unknown).
   All numbers come from the JSON files or from the ROI model in deriveArm;
   ARM_META below carries only display metadata (group, kind, hue, lightL, doc).
   Accuracy comes solely from the independent rubric review (reviewer:
   opencode/deepseek-v4.1-flash): P = correct_mean,
   W = incorrect_mean, U = unknown_mean (means over 5 repeats), with P
   cross-checked against manual_fields_correct_mean from the snapshot. */

const GH = "https://github.com/sl4m3/memroi";
const HF_DATASET = "https://huggingface.co/datasets/memroi/memroi-benchmark";
const CANONICAL_DATASET = "memroi/memroi-benchmark";
/* data/leaderboard.json is a byte-identical snapshot of v9-season1 and keeps
   the historical "dataset": "memroi/memroi-runs"; display the canonical id. */
function canonicalDataset(id) {
  return id === "memroi/memroi-runs" ? CANONICAL_DATASET : (id || CANONICAL_DATASET);
}

/* kindLabel/blurb from the Arms table in the repo README.
   hue: permanent color slot per arm — the only place arm colors are defined.
   lightL: lightness used in the light theme with S = 85% (dark stays 65%/62%).
   hasConfig: configs/<arm>.json exists in the repo (the 3 built-in arms
   ship no per-arm config file). */
const ARM_META = {
  no_memory:    { group: "built-in", kindLabel: "offline control",       blurb: "Lower-bound control, no injection",                  hue: 42,  lightL: 34, hasConfig: false },
  raw_history:  { group: "built-in", kindLabel: "offline",               blurb: "Whole event prefix, bounded by context window",      hue: 210, lightL: 49, hasConfig: false },
  sqlite_fts5:  { group: "built-in", kindLabel: "offline",               blurb: "FTS5 BM25, top_k=8, 4096-token injection budget",    hue: 114, lightL: 30, hasConfig: false },
  mem0_oss:     { group: "external", kindLabel: "in-process",            blurb: "pip install '.[mem0]'",                              hue: 282, lightL: 56, hasConfig: true },
  ledgermind:   { group: "external", kindLabel: "local hooks/binary",    blurb: "Local hooks/binary",                                 hue: 186, lightL: 32, hasConfig: true },
  reme:         { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 138, lightL: 30, hasConfig: true },
  hindsight:    { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 330, lightL: 53, hasConfig: true },
  cognee:       { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 90,  lightL: 29, hasConfig: true },
  claude_mem:   { group: "external", kindLabel: "local worker/plugin",   blurb: "Local worker/plugin",                                hue: 18,  lightL: 47, hasConfig: true, doc: "CLAUDE_MEM" },
  memobase:     { group: "external", kindLabel: "local service + SDK",   blurb: "pip install '.[memobase]'",                          hue: 234, lightL: 58, hasConfig: true },
  honcho:       { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 162, lightL: 30, hasConfig: true },
  letta:        { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 258, lightL: 58, hasConfig: true },
  supermemory:  { group: "external", kindLabel: "local server/plugin",   blurb: "Local server/plugin",                                hue: 66,  lightL: 27, hasConfig: true, doc: "SUPERMEMORY" },
  graphiti:     { group: "external", kindLabel: "local service",         blurb: "pip install '.[graphiti]'",                          hue: 306, lightL: 50, hasConfig: true, doc: "GRAPHITI" },
  langmem:      { group: "external", kindLabel: "in-process",            blurb: "pip install '.[langmem]'",                           hue: 354, lightL: 55, hasConfig: true, doc: "LANGMEM" },
};
for (const arm of Object.keys(ARM_META)) {
  const m = ARM_META[arm];
  m.shape = m.group === "built-in" ? "diamond-hatched" : "circle";
}
const FALLBACK_META = { group: "external", kindLabel: "external", blurb: "", hue: 0, lightL: 35, hasConfig: false, shape: "circle" };
function meta(arm) { return ARM_META[arm] || FALLBACK_META; }
function isBuiltin(arm) { return meta(arm).group === "built-in"; }
function markerClass(arm) { return isBuiltin(arm) ? "marker marker-builtin" : "marker marker-ext"; }
function roleOf(arm) {
  if (arm === "raw_history") return "baseline";
  if (arm === "no_memory") return "calibration";
  return "memory";
}
function armMetaOf(x) { return typeof x === "string" ? meta(x) : (x || FALLBACK_META); }
function armStyle(x) {
  const m = armMetaOf(x);
  const hue = m.hue == null ? FALLBACK_META.hue : m.hue;
  const l = m.lightL == null ? FALLBACK_META.lightL : m.lightL;
  return "--h:" + hue + ";--l:" + l;
}
function setArmVars(el, x) {
  if (!el) return;
  const m = armMetaOf(x);
  el.style.setProperty("--h", String(m.hue == null ? FALLBACK_META.hue : m.hue));
  el.style.setProperty("--l", String(m.lightL == null ? FALLBACK_META.lightL : m.lightL));
}
function markerHtml(x) {
  const arm = typeof x === "string" ? x : x.arm;
  const cls = isBuiltin(arm) ? "marker marker-builtin hatch" : "marker marker-ext";
  return '<span class="' + cls + '" style="' + armStyle(x) + '" aria-hidden="true"></span>';
}

const STATUS_SHORT = {
  not_applicable: "not metered",
  metered_proxy: "metered · proxy",
  metered_generation_gate: "metered · gen gate",
  metered_gateway_decision_telemetry: "metered · gateway",
};
function statusList(list) {
  if (Array.isArray(list)) return list;
  return list == null ? [] : [list];
}
function statusShort(list) {
  const arr = statusList(list);
  if (!arr.length) return "—";
  return arr.map((s) => STATUS_SHORT[s] || s).join(" · ");
}
function statusFull(list) { return statusList(list).join(", "); }

const state = {
  data: null,
  base: null,
  baseK: null,
  outcomes: null,
  rows: [],
  horizon: 10,
  lambdaErr: 10,
  agentPrice: 1,
  filter: "all",         // all | built-in | external (memory arms only)
  sortKey: "rank",
  sortDir: 1,
  expanded: new Set(),
};
state.horizon = storedHorizon();
state.lambdaErr = storedLambda();
state.agentPrice = storedAgentPrice();

/* ---------- formatting ---------- */
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmt1(v) { return v == null ? "—" : Number(v).toFixed(1); }
function fmtPct(frac) { return frac == null ? "—" : (Number(frac) * 100).toFixed(2) + "%"; }
function fmtPct1(frac) { return frac == null ? "—" : (Number(frac) * 100).toFixed(1) + "%"; }
function fmtPctInt(frac) { return frac == null ? "—" : Number(frac * 100).toFixed(0) + "%"; }
function fmtFields(v) {
  if (v == null) return "—";
  return Number.isInteger(Number(v)) ? String(Number(v)) : fmt1(v);
}
function fmtMoney(v) { return v == null ? "—" : "$" + Number(v).toFixed(4); }
function fmtPerField(v) {
  if (v == null) return "—";
  let s = Number(v).toFixed(6).replace(/0+$/, "").replace(/\.$/, ".0");
  return "$" + s;
}
function fmtK(k) { return String(Number(k)); }
function fmtSignedFields(v) {
  if (v == null) return "—";
  const n = Number(v);
  if (Math.abs(n) < 0.05) return "0.0";
  return (n > 0 ? "+" : "−") + Math.abs(n).toFixed(1);
}
function fmtRangeFields(min, max) {
  if (min == null || max == null) return "—";
  return fmtFields(min) + "–" + fmtFields(max);
}
function fmtRangeMoney(min, max) {
  if (min == null || max == null) return "—";
  return fmtMoney(min) + "–" + fmtMoney(max);
}
function fmtRatio(v) { return v == null ? "—" : Number(v).toFixed(2) + "×"; }
function fmtROIValue(roi) {
  if (roi == null) return "−100%";
  if (Number(roi) === -1) return "−100%";
  const pct = Number(roi) * 100;
  const s = pct.toFixed(1);
  if (s === "0.0" || s === "-0.0") return "0%";
  return (pct > 0 ? "+" + s : s.replace("-", "−")) + "%";
}
function fmtROI(row) { return row ? fmtROIValue(row.roi) : "—"; }
function fmtLambda(v) { return v == null ? "—" : String(Number(v)); }
function fmtLambdaStar(v) {
  if (v == null) return "—";
  return Number(v).toFixed(1).replace("-", "−");
}
function fmtQ(v) {
  if (v == null) return "—";
  const s = Number.isInteger(Number(v)) ? String(Number(v)) : Number(v).toFixed(1);
  return s.replace("-", "−");
}
function fmtNStar(row) {
  if (!row || row.nstarKind === "baseline") return "—";
  if (row.nstarKind === "never") return "never";
  const v = row.nstarValue;
  if (v == null) return "never";
  if (v === 0) return "0";
  if (v < 1) return v.toFixed(2);
  return v.toFixed(1);
}
function fmtDeltaMoney(v) {
  if (v == null) return "—";
  const n = Number(v);
  if (n > 0) return "$+" + n.toFixed(4);
  if (n < 0) return "$−" + Math.abs(n).toFixed(4);
  return "$0.0000";
}
function corpusShort(v) {
  const m = /v(\d+)$/.exec(String(v || ""));
  return m ? "v" + m[1] : String(v || "");
}

/* ---------- tooltip ---------- */
const tooltipEl = document.getElementById("tooltip");
let tipTarget = null;
function tipHtml(arm, text) {
  return '<div class="tip-head">' + markerHtml(arm) +
    esc(arm) + "</div>" + esc(text).replace(/\n/g, "<br>");
}
function showTip(el, x, y) {
  const arm = el.getAttribute("data-arm");
  const text = el.getAttribute("data-tip");
  if (!arm || !text) return;
  tipTarget = el;
  tooltipEl.innerHTML = tipHtml(arm, text);
  tooltipEl.hidden = false;
  moveTip(x, y);
}
function moveTip(x, y) {
  if (tooltipEl.hidden) return;
  const pad = 14, w = tooltipEl.offsetWidth, h = tooltipEl.offsetHeight;
  let left = x + pad, top = y + pad;
  if (left + w > window.innerWidth - 8) left = x - w - pad;
  if (top + h > window.innerHeight - 8) top = y - h - pad;
  tooltipEl.style.left = Math.max(8, left) + "px";
  tooltipEl.style.top = Math.max(8, top) + "px";
}
function hideTip() { tipTarget = null; tooltipEl.hidden = true; }
document.addEventListener("mouseover", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t && t !== tipTarget) showTip(t, e.clientX, e.clientY);
});
document.addEventListener("mousemove", (e) => { if (tipTarget) moveTip(e.clientX, e.clientY); });
document.addEventListener("mouseout", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t && !(t.contains(e.relatedTarget))) hideTip();
});
document.addEventListener("focusin", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t) { const r = t.getBoundingClientRect(); showTip(t, r.left + r.width / 2, r.bottom); }
});
document.addEventListener("focusout", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t && t === tipTarget) hideTip();
});

/* ---------- ROI model ---------- */
function meanOf(arr) {
  if (!arr || !arr.length) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += Number(arr[i]);
  return s / arr.length;
}
function minOf(arr) { return Math.min.apply(null, arr); }
function maxOf(arr) { return Math.max.apply(null, arr); }
function buildCostUsed(arm) {
  const reported = arm.memory_cost_usd_mean;
  if (reported == null) return 0;
  const status = arm.memory_cost_status || [];
  if (status.indexOf("not_applicable") !== -1) return 0;
  return Number(reported);
}
function baselineOf(d) {
  const raw = (d.arms || []).find((a) => a.arm === "raw_history");
  if (!raw) return null;
  const F = Number(d.fields_total) || 110;
  const C_R = Number(raw.cost_agent_usd_mean);
  if (!(C_R > 0)) return null;
  // V is the baseline price of one field (and of abstention, lambda_A);
  // CPCF_R is kept as an alias of V for the older naming.
  const V = C_R / F;
  return { F: F, C_R: C_R, C_R0: C_R, V: V, V0: V, CPCF_R: V };
}
function validateOutcomes(lb, fo) {
  if (!fo || !Array.isArray(fo.arms)) throw new Error("field-outcomes: missing arms");
  const F = Number(fo.fields_total) || 110;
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
    for (const key of ["correct_per_repeat", "incorrect_per_repeat", "unknown_per_repeat"]) {
      if (!Array.isArray(o[key]) || o[key].length !== 5) {
        throw new Error("field-outcomes: " + key + " must have 5 entries for " + arm.arm);
      }
    }
    out.set(arm.arm, o);
  }
  return out;
}
function manualRange(arm, outcomesForArm) {
  let per = outcomesForArm && outcomesForArm.correct_per_repeat;
  if (!per || !per.length) per = arm.manual_fields_correct_per_repeat || [];
  if (!per.length) return null;
  return [Math.min.apply(null, per), Math.max.apply(null, per)];
}
function roiFormulaAtN(Q, buildUsed, agent, n, base) {
  const cAtN = buildUsed / n + agent;
  if (!(cAtN > 0)) return null;
  return (Q * base.V) / cAtN - 1;
}
function lambdaStarAtN(F, U, W, buildUsed, agent, n, base) {
  if (!(W > 0)) return null;
  const cAtN = buildUsed / n + agent;
  return (F - U - cAtN / base.V) / W;
}
function perRepeatSpread(arm, buildUsed, agent0, k, R) {
  const rawMem = arm.memory_cost_usd_per_repeat;
  const memArr = Array.isArray(rawMem) && rawMem.length === R
    ? rawMem.map((v) => Number(v)) : null;
  const rawCost = arm.cost_usd_per_repeat;
  const costOk = Array.isArray(rawCost) && rawCost.length === R &&
    rawCost.every((v) => v != null && Number.isFinite(Number(v)));
  const costArr = costOk ? rawCost.map((v) => Number(v)) : null;

  let perRepeatBuild;
  if (!(buildUsed > 0)) {
    perRepeatBuild = new Array(R).fill(0);
  } else if (memArr && memArr.every((v) => Number.isFinite(v)) && meanOf(memArr) > 0) {
    const meanMem = meanOf(memArr);
    perRepeatBuild = memArr.map((v) => v * (buildUsed / meanMem));
  } else {
    perRepeatBuild = new Array(R).fill(buildUsed);
  }

  let perRepeatAgent0;
  if (costArr) {
    const rawAgent = costArr.map((v, i) => v - (memArr && Number.isFinite(memArr[i]) ? memArr[i] : 0));
    const meanRawAgent = meanOf(rawAgent);
    if (meanRawAgent > 0) {
      perRepeatAgent0 = rawAgent.map((v) => v * (agent0 / meanRawAgent));
    } else {
      perRepeatAgent0 = new Array(R).fill(agent0);
    }
  } else {
    perRepeatAgent0 = new Array(R).fill(agent0);
  }
  const perRepeatAgent = perRepeatAgent0.map((v) => k * v);
  const perRepeatTotal = perRepeatBuild.map((b, i) => b + perRepeatAgent[i]);
  return {
    perRepeatBuild: perRepeatBuild,
    perRepeatAgent: perRepeatAgent,
    perRepeatTotal: perRepeatTotal,
    buildRange: [minOf(perRepeatBuild), maxOf(perRepeatBuild)],
    agentRange: [minOf(perRepeatAgent), maxOf(perRepeatAgent)],
    totalRange: [minOf(perRepeatTotal), maxOf(perRepeatTotal)],
  };
}
function deriveArm(arm, outcomes, baseK, N, lam, k) {
  const m = meta(arm.arm);
  const F = baseK.F;
  const o = outcomes && typeof outcomes.get === "function" ? outcomes.get(arm.arm) : (outcomes || {})[arm.arm];
  if (!o) throw new Error("missing outcomes for " + arm.arm);
  // P/W/U are the means from the outcomes snapshot; A is only P/F for display.
  const P = Number(o.correct_mean), W = Number(o.incorrect_mean), U = Number(o.unknown_mean);
  const Q = F - U - lam * W;
  const A = F > 0 ? P / F : 0;
  const buildReported = arm.memory_cost_usd_mean == null ? null : Number(arm.memory_cost_usd_mean);
  const buildUsed = buildCostUsed(arm);
  const agent0 = Number(arm.cost_agent_usd_mean);
  const agent = k * agent0;
  const total = buildUsed + agent;
  const role = roleOf(arm.arm);
  const cAtN = buildUsed / N + agent;
  const cpcfAtN = P > 0 ? cAtN / P : null;
  const roi = role === "baseline" ? 0 : roiFormulaAtN(Q, buildUsed, agent, N, baseK);
  const roiForSort = roi == null ? -1 : roi;
  const D = Q * baseK.V - agent;
  const deltaAtN = N * D - buildUsed;
  const destructive = role === "memory" && Q <= 0;
  const lambdaStar = lambdaStarAtN(F, U, W, buildUsed, agent, N, baseK);
  let nstarKind, nstarValue, nstarForSort;
  if (role === "baseline") {
    nstarKind = "baseline"; nstarValue = null; nstarForSort = Infinity;
  } else if (!(D > 0)) {
    nstarKind = "never"; nstarValue = null; nstarForSort = Infinity;
  } else if (buildUsed === 0) {
    nstarKind = "value"; nstarValue = 0; nstarForSort = 0;
  } else {
    nstarKind = "value"; nstarValue = buildUsed / D; nstarForSort = nstarValue;
  }
  const perRepeatOutcomes = [];
  for (let i = 0; i < 5; i++) {
    perRepeatOutcomes.push({
      correct: o.correct_per_repeat[i],
      wrong: o.incorrect_per_repeat[i],
      unknown: o.unknown_per_repeat[i],
    });
  }
  const repeats = Number(arm.repeats) || 5;
  const spread = perRepeatSpread(arm, buildUsed, agent0, k, repeats);
  const correctRange = manualRange(arm, o) || [P, P];
  const statusRaw = arm.memory_cost_status || [];
  return {
    arm: arm.arm, group: m.group, kindLabel: m.kindLabel, blurb: m.blurb,
    hue: m.hue, lightL: m.lightL == null ? FALLBACK_META.lightL : m.lightL,
    hasConfig: m.hasConfig, doc: m.doc || null,
    repeats: repeats, role: role, rank: null,
    P: P, W: W, U: U, Q: Q, A: A, F: F,
    destructive: destructive, lambdaStar: lambdaStar,
    buildReported: buildReported, buildUsed: buildUsed, agent0: agent0,
    agent: agent, total: total,
    cpcfAtN: cpcfAtN, roi: roi, roiForSort: roiForSort,
    D: D, deltaAtN: deltaAtN,
    nstarKind: nstarKind, nstarValue: nstarValue, nstarForSort: nstarForSort,
    range: correctRange, correctRange: correctRange,
    perRepeatManual: arm.manual_fields_correct_per_repeat || [],
    perRepeatOutcomes: perRepeatOutcomes,
    perRepeatMemoryCost: arm.memory_cost_usd_per_repeat || [],
    perRepeatBuild: spread.perRepeatBuild,
    perRepeatAgent: spread.perRepeatAgent,
    perRepeatTotal: spread.perRepeatTotal,
    buildRange: spread.buildRange,
    agentRange: spread.agentRange,
    totalRange: spread.totalRange,
    memoryStatus: statusRaw.join(", "),
    memoryStatusShort: statusShort(statusRaw),
    memoryStatusFull: statusFull(statusRaw),
    agentVsRaw: agent0 / baseK.C_R0,
    agentDeltaRaw: agent - baseK.C_R,
    rawAgentK: baseK.C_R,
    correctVsRaw: 0,
  };
}
function deriveArms(d, outcomes, N, lam, k) {
  const base = baselineOf(d);
  if (!base) return [];
  const baseK = {
    F: base.F,
    C_R0: base.C_R0,
    C_R: k * base.C_R0,
    V0: base.V0,
    V: k * base.V0,
    CPCF_R: k * base.V0,
  };
  const rows = d.arms.map((a) => deriveArm(a, outcomes, baseK, N, lam, k));
  const raw = rows.find((r) => r.arm === "raw_history");
  const rawP = raw ? raw.P : base.F;
  for (const r of rows) {
    r.correctVsRaw = r.P - rawP;
    r.agentVsRaw = r.agent0 / base.C_R0;
    r.agentDeltaRaw = r.agent - baseK.C_R;
    r.rawAgentK = baseK.C_R;
  }
  const memory = rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (b.roiForSort - a.roiForSort) || (b.P - a.P) || a.arm.localeCompare(b.arm));
  memory.forEach((r, i) => { r.rank = i + 1; });
  return rows;
}
function refreshDerived() {
  if (!state.data || !state.base || !state.outcomes) { state.rows = []; return; }
  const k = state.agentPrice;
  const base = state.base;
  state.baseK = {
    F: base.F,
    C_R0: base.C_R0,
    C_R: k * base.C_R0,
    V0: base.V0,
    V: k * base.V0,
    CPCF_R: k * base.V0,
  };
  state.rows = deriveArms(state.data, state.outcomes, state.horizon, state.lambdaErr, k);
  document.querySelectorAll(".js-roi-n").forEach((el) => { el.textContent = String(state.horizon); });
  document.querySelectorAll(".js-roi-lambda").forEach((el) => { el.textContent = String(state.lambdaErr); });
  document.querySelectorAll(".js-agent-price").forEach((el) => { el.textContent = fmtK(k); });
  const readout = document.getElementById("agent-price-readout");
  if (readout && state.baseK) {
    readout.textContent = "raw_history C_R(k) = " + fmtMoney(state.baseK.C_R) + "/run · k = " + fmtK(k) + "×";
  }
}
function clampHorizon(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1) return null;
  return n;
}
function clampLambda(raw) { return clampHorizon(raw); }
function clampAgentPrice(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || !(n > 0)) return null;
  return n;
}
function storedHorizon() {
  try {
    const n = clampHorizon(localStorage.getItem("memroi-roi-n"));
    return n == null ? 10 : n;
  } catch (e) { return 10; }
}
function storedLambda() {
  try {
    const n = clampLambda(localStorage.getItem("memroi-roi-lambda"));
    return n == null ? 10 : n;
  } catch (e) { return 10; }
}
function storedAgentPrice() {
  try {
    const k = clampAgentPrice(localStorage.getItem("memroi-agent-price"));
    return k == null ? 1 : k;
  } catch (e) { return 1; }
}
function visibleRows() {
  return state.rows.filter((r) => {
    if (r.role !== "memory") return false;
    if (state.filter === "all") return true;
    return r.group === state.filter;
  });
}
function buildText(row) {
  return row.buildReported == null ? "— (not metered; $0 in formulas)" : fmtMoney(row.buildReported);
}
function roiTip(row) {
  return "ROI@" + state.horizon + ", λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×: " + fmtROI(row) +
    "\nCorrect: " + fmt1(row.P) + " · Wrong: " + fmt1(row.W) + " · Unknown: " + fmt1(row.U) +
    "\nQ: " + fmtQ(row.Q) + " effective fields" +
    "\nC_build: " + buildText(row) + "\nC_agent(k): " + fmtMoney(row.agent) +
    "\nC_total(k): " + fmtMoney(row.total) +
    "\nΔ$@" + state.horizon + ": " + fmtDeltaMoney(row.deltaAtN) +
    "\nN*: " + fmtNStar(row);
}

/* ---------- hero / footer / method versions ---------- */
function renderHero(d) {
  document.getElementById("hero-badge").textContent = "v" + d.benchmark_version + " · " + d.dataset_revision;
  document.getElementById("masthead-meta").textContent =
    "Benchmark " + d.benchmark_version + " · " + String(d.dataset_revision).toUpperCase();
  document.getElementById("sp-arms").textContent = String(d.arms_total);
  document.getElementById("sp-repeats").textContent = String(d.repeats_per_arm);
  document.getElementById("sp-fields").textContent = String(d.fields_total);
  document.getElementById("sp-protocol").textContent = "v" + d.protocol_version;
  document.getElementById("sp-rubric").textContent = "v" + d.rubric_version;
  document.getElementById("sp-corpus").textContent = corpusShort(d.corpus_version);
  document.getElementById("sp-benchmark").textContent = String(d.benchmark_version);
  document.getElementById("sp-generated").textContent = String(d.generated_at);
  document.getElementById("sp-revision").textContent = String(d.dataset_revision);
  const datasetId = canonicalDataset(d.dataset);
  document.getElementById("sp-dataset").textContent = datasetId;
  document.getElementById("hero-snapshot-line").textContent =
    "Snapshot generated " + d.generated_at + " from " + datasetId + " @ " + d.dataset_revision +
    ". Source of truth is the dataset, not this page.";
  document.getElementById("footer-meta").innerHTML =
    "MemROI benchmark " + esc(d.benchmark_version) + " · dataset revision " + esc(d.dataset_revision) +
    " · snapshot " + esc(d.generated_at) +
    " · Space code Apache-2.0 · data CC BY 4.0 · source: <code>spaces/leaderboard/</code> in the GitHub repo";
  document.querySelectorAll(".js-protocol").forEach((el) => { el.textContent = "v" + d.protocol_version; });
  document.querySelectorAll(".js-rubric").forEach((el) => { el.textContent = "v" + d.rubric_version; });
  document.querySelectorAll(".js-corpus").forEach((el) => { el.textContent = corpusShort(d.corpus_version); });
  const memoryArms = d.arms.filter((a) => roleOf(a.arm) === "memory");
  const cB = memoryArms.filter((a) => isBuiltin(a.arm)).length;
  document.getElementById("count-all").textContent = String(memoryArms.length);
  document.getElementById("count-builtin").textContent = String(cB);
  document.getElementById("count-external").textContent = String(memoryArms.length - cB);
}

/* ---------- reference strips (baseline / calibration) ---------- */
function refStripHtml(row, badge, caption) {
  return '<div class="ref-top">' +
    markerHtml(row) +
    '<span class="arm-id">' + esc(row.arm) + '</span>' +
    '<span class="arm-badge">' + esc(badge) + "</span></div>" +
    '<div class="ref-stats">' +
    "<span><b>" + esc(fmtFields(row.P)) + "/" + row.F + " · " + esc(fmtPct1(row.A)) + "</b></span>" +
    "<span>Correct <b>" + esc(fmtFields(row.P)) + "</b> · Wrong <b>" + esc(fmtFields(row.W)) +
    "</b> · Unknown <b>" + esc(fmtFields(row.U)) + "</b></span>" +
    "<span>Q <b>" + esc(fmtQ(row.Q)) + "</b></span>" +
    "<span>C_build <b>" + (row.buildReported == null ? "—" : esc(fmtMoney(row.buildReported))) + "</b> ($0 in formulas)</span>" +
    "<span>C_agent(k) <b>" + esc(fmtMoney(row.agent)) + "</b></span>" +
    "<span>C_total(k) <b>" + esc(fmtMoney(row.total)) + "</b></span>" +
    "<span>N* <b>" + esc(fmtNStar(row)) + "</b></span>" +
    "<span>ROI <b>" + esc(fmtROI(row)) + "</b></span>" +
    "</div>" +
    '<p class="caption">' + esc(caption) + "</p>";
}
function renderReferences(rows) {
  const base = rows.find((r) => r.arm === "raw_history");
  const calib = rows.find((r) => r.arm === "no_memory");
  const baseEl = document.getElementById("baseline-strip");
  const calibEl = document.getElementById("calibration-strip");
  if (base && baseEl) {
    setArmVars(baseEl, base);
    baseEl.innerHTML = refStripHtml(base, "baseline",
      "Baseline: reuse the raw history instead of a memory system — 110 correct · 0 wrong · 0 unknown · Q 110 at any λ; all ROI is relative to this. C_R(k) = " +
      fmtMoney(base.agent) + "/run at k = " + fmtK(state.agentPrice) + "×.");
  }
  if (calib && calibEl) {
    setArmVars(calibEl, calib);
    // Calibration has Q = 0, so its ROI is the −100% reference; N* follows the formula (never).
    calibEl.innerHTML = refStripHtml(calib, "calibration",
      "Calibration: the fields cannot be guessed without memory — 0 correct · 0 wrong · 110 unknown · Q 0; not ranked. ROI shown is the −100% reference; C_agent(k) and C_total(k) include k = " +
      fmtK(state.agentPrice) + "×.");
  }
}

/* ---------- ROI diverging bars (13 memory arms) ---------- */
function renderRoiBars(rows) {
  const wrap = document.getElementById("roi-bars");
  const visible = rows.slice().sort((a, b) =>
    (b.roiForSort - a.roiForSort) || (b.P - a.P) || a.arm.localeCompare(b.arm));
  if (!visible.length) { wrap.innerHTML = '<p class="caption">No arms in this view.</p>'; return; }
  const plotted = visible.filter((r) => !r.destructive);
  const destructiveRows = visible.filter((r) => r.destructive);
  // The domain is computed from non-destructive rows only (zero always inside);
  // destructive rows get empty hatched tracks below, never a giant bar.
  let lo, hi;
  if (plotted.length) {
    lo = Math.min(0, ...plotted.map((r) => r.roiForSort));
    hi = Math.max(0, ...plotted.map((r) => r.roiForSort));
  } else {
    lo = -1; hi = 0;
  }
  if (!(hi > lo)) { hi = lo + 1; }
  const pad = (hi - lo) * 0.05;
  lo -= pad; hi += pad;
  const pctOf = (v) => ((v - lo) / (hi - lo)) * 100;
  const zeroPct = pctOf(0);
  const html = plotted.map((r) => {
    const v = r.roiForSort;
    const pv = pctOf(v);
    const left = v >= 0 ? zeroPct : pv;
    const width = Math.abs(pv - zeroPct);
    const fillClass = "bar-fill roi-fill arm-fill" + (isBuiltin(r.arm) ? " hatch" : "") + (v === 0 ? " roi-fill-zero" : "");
    return '<div class="bar-row" tabindex="0" role="img" data-arm="' + esc(r.arm) + '" data-tip="' + esc(roiTip(r)) + '"' +
      ' aria-label="' + esc(r.arm + ": ROI at " + state.horizon + " reuses, λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×, " + fmtROI(r) + ", Q " + fmtQ(r.Q)) + '">' +
      '<span class="bar-label" title="' + esc(r.arm) + '">' + esc(r.arm) + "</span>" +
      '<span class="bar-track roi-track"><span class="roi-zero" style="left:' + zeroPct.toFixed(2) + '%" aria-hidden="true"></span>' +
      '<span class="' + fillClass + '" style="' + armStyle(r) + ";left:" + left.toFixed(2) + "%;width:" + width.toFixed(2) + '%"></span></span>' +
      '<span class="bar-value">' + esc(fmtROI(r)) + "</span></div>";
  }).join("");
  const destHtml = destructiveRows.map((r) => {
    const tip = roiTip(r) + "\ndestructive: Q ≤ 0, ROI " + fmtROI(r) + " by the formula (shown as ≤ −100%)";
    return '<div class="bar-row roi-destructive" tabindex="0" role="img" data-arm="' + esc(r.arm) + '" data-tip="' + esc(tip) + '"' +
      ' aria-label="' + esc(r.arm + ": destructive at λ=" + fmtLambda(state.lambdaErr) + ", Q " + fmtQ(r.Q) + ", ROI " + fmtROI(r) + " (≤ −100%)") + '">' +
      '<span class="bar-label" title="' + esc(r.arm) + '">' + esc(r.arm) + "</span>" +
      '<span class="bar-track roi-track roi-destructive-track hatch" aria-hidden="true">' +
      '<span class="roi-zero" style="left:' + zeroPct.toFixed(2) + '%"></span></span>' +
      '<span class="bar-value destructive">destructive</span></div>';
  }).join("");
  wrap.innerHTML = html + destHtml;
}

/* ---------- 02 Performance & Cost tables (all 15 arms) ---------- */
function rangePct(v, scaleMax) {
  if (!(scaleMax > 0)) return 0;
  return Math.max(0, Math.min(100, (Number(v) / scaleMax) * 100));
}
function renderRangeCell(min, max, mean, scaleMax, text, row, ariaLabel) {
  const left = rangePct(min, scaleMax);
  const right = rangePct(max, scaleMax);
  const width = Math.max(0, right - left);
  const meanPct = rangePct(mean, scaleMax);
  return '<td class="range-cell" title="' + esc(ariaLabel) + '" aria-label="' + esc(ariaLabel) + '">' +
    '<span class="range-num">' + esc(text) + "</span>" +
    '<span class="range-track" aria-hidden="true">' +
    '<span class="range-span" style="' + armStyle(row) + ";left:" + left.toFixed(2) + "%;width:" + width.toFixed(2) + '%"></span>' +
    '<span class="range-mean" style="' + armStyle(row) + ";left:" + meanPct.toFixed(2) + '%"></span>' +
    "</span></td>";
}
function rankArmBadge(row, reference) {
  if (reference) {
    if (row.role === "baseline") return "baseline";
    if (row.role === "calibration") return "calibration";
  }
  return row.group;
}
function perfRowHtml(r, rankLabel, reference) {
  const badge = rankArmBadge(r, reference);
  const rangeText = fmtRangeFields(r.correctRange[0], r.correctRange[1]);
  const aria = "Correct range " + rangeText + " fields, mean " + fmt1(r.P) + " of " + r.F;
  return '<tr class="arm-row' + (reference ? " ref-row" : "") + '" style="' + armStyle(r) + '">' +
    '<td class="mono rank-num">' + esc(rankLabel) + "</td>" +
    '<td><div class="arm-cell">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(badge) + "</span></div></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.P)) + " / " + r.F + " · " + esc(fmtPct1(r.A)) + "</span></td>" +
    renderRangeCell(r.correctRange[0], r.correctRange[1], r.P, r.F, rangeText, r, aria) +
    '<td><span class="num-main">' + esc(fmt1(r.W)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.U)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtSignedFields(r.correctVsRaw)) + "</span></td></tr>";
}
function renderPerformance(rows) {
  const tbody = document.getElementById("perf-body");
  if (!tbody) return;
  const memory = rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (b.P - a.P) || a.arm.localeCompare(b.arm));
  const raw = rows.find((r) => r.arm === "raw_history");
  const calib = rows.find((r) => r.arm === "no_memory");
  const parts = memory.map((r, i) => perfRowHtml(r, String(i + 1), false));
  if (raw || calib) {
    parts.push('<tr class="ref-sep"><td colspan="7">Reference — not ranked</td></tr>');
    if (raw) parts.push(perfRowHtml(raw, "—", true));
    if (calib) parts.push(perfRowHtml(calib, "—", true));
  }
  tbody.innerHTML = parts.join("");
}
function costRowHtml(r, rankLabel, reference, scaleMax) {
  const badge = rankArmBadge(r, reference);
  const rangeText = fmtRangeMoney(r.totalRange[0], r.totalRange[1]);
  const buildMain = r.buildReported == null ? "—" : fmtMoney(r.buildReported);
  const aria = "C_total range " + rangeText + ", mean " + fmtMoney(r.total);
  return '<tr class="arm-row' + (reference ? " ref-row" : "") + '" style="' + armStyle(r) + '">' +
    '<td class="mono rank-num">' + esc(rankLabel) + "</td>" +
    '<td><div class="arm-cell">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(badge) + "</span></div></td>" +
    '<td><span class="num-main">' + esc(fmtMoney(r.total)) + "</span></td>" +
    renderRangeCell(r.totalRange[0], r.totalRange[1], r.total, scaleMax, rangeText, r, aria) +
    '<td title="' + esc(r.memoryStatusFull) + '"><span class="num-main">' + esc(buildMain) +
    '</span><span class="sub">' + esc(r.memoryStatusShort) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtMoney(r.agent)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtRatio(r.agentVsRaw)) + "</span></td></tr>";
}
function renderCostTable(rows) {
  const tbody = document.getElementById("cost-body");
  if (!tbody) return;
  const scaleMax = Math.max(0, ...rows.map((r) => Math.max(r.total, r.totalRange[1]))) || 1;
  const memory = rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (a.total - b.total) || a.arm.localeCompare(b.arm));
  const raw = rows.find((r) => r.arm === "raw_history");
  const calib = rows.find((r) => r.arm === "no_memory");
  const parts = memory.map((r, i) => costRowHtml(r, String(i + 1), false, scaleMax));
  if (raw || calib) {
    parts.push('<tr class="ref-sep"><td colspan="7">Reference — not ranked</td></tr>');
    if (raw) parts.push(costRowHtml(raw, "—", true, scaleMax));
    if (calib) parts.push(costRowHtml(calib, "—", true, scaleMax));
  }
  tbody.innerHTML = parts.join("");
  const cap = document.getElementById("cost-caption");
  if (cap) {
    cap.textContent = "One build + one run; C_agent and C_total include k = " + fmtK(state.agentPrice) +
      "× (agent price multiplier); C_build is not scaled. The range is a derived per-repeat spread normalized to the snapshot means (see §05 Method), not a separate per-repeat bill. Does not depend on N, λ or the filter.";
  }
}

/* ---------- stacked cost bars (all 15 arms) ---------- */
function renderCostStack(rows) {
  const wrap = document.getElementById("cost-stack");
  const sorted = rows.slice().sort((a, b) => (b.total - a.total) || a.arm.localeCompare(b.arm));
  const maxTotal = Math.max(0, ...sorted.map((r) => r.total)) || 1;
  wrap.innerHTML = sorted.map((r) => {
    const buildPct = (r.buildUsed / maxTotal) * 100;
    const agentPct = (r.agent / maxTotal) * 100;
    const hatch = isBuiltin(r.arm) ? " hatch" : "";
    const badge = r.role === "baseline" ? ' <span class="arm-badge">baseline</span>'
      : r.role === "calibration" ? ' <span class="arm-badge">calibration</span>' : "";
    const tip = "C_build: " + buildText(r) + "\nC_agent(k=" + fmtK(state.agentPrice) + "×): " + fmtMoney(r.agent) +
      "\nC_total(k=" + fmtK(state.agentPrice) + "×): " + fmtMoney(r.total) +
      (r.memoryStatusFull ? "\nMetering: " + r.memoryStatusFull : "");
    return '<div class="bar-row bar-row-cost" style="' + armStyle(r) + '" tabindex="0" role="img" data-arm="' + esc(r.arm) + '" data-tip="' + esc(tip) + '"' +
      ' aria-label="' + esc(r.arm + ": total cost " + fmtMoney(r.total) + " at k = " + fmtK(state.agentPrice) + "×") + '">' +
      '<span class="bar-label" title="' + esc(r.arm) + '">' + esc(r.arm) + badge + "</span>" +
      '<span class="bar-track stack-track">' +
      '<span class="stack-seg stack-seg-build' + hatch + (r.buildUsed === 0 ? " stack-seg-zero" : "") + '" style="' + armStyle(r) + ";width:" + buildPct.toFixed(2) + '%"></span>' +
      '<span class="stack-seg stack-seg-agent' + hatch + '" style="' + armStyle(r) + ";width:" + agentPct.toFixed(2) + '%"></span>' +
      "</span>" +
      '<span class="bar-value">' + esc(fmtMoney(r.total)) + "</span></div>";
  }).join("");
}

/* ---------- ROI curves SVG (13 memory arms, N = 1..20) ---------- */
function niceTicks(lo, hi) {
  const rawStep = (hi - lo) / 5;
  if (!(rawStep > 0)) return [lo, hi];
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) ticks.push(v);
  if (!ticks.some((v) => Math.abs(v) < 1e-12)) ticks.push(0);
  return ticks.sort((a, b) => a - b);
}
function fmtTickPct(v) {
  const pct = v * 100;
  const s = Number.isInteger(pct) ? String(pct) : pct.toFixed(1);
  return s.replace("-", "−") + "%";
}
function renderRoiCurves(rows) {
  const wrap = document.getElementById("roi-curves");
  const note = document.getElementById("roi-note");
  const base = state.baseK;
  if (!base) { wrap.innerHTML = ""; return; }
  const memory = rows.filter((r) => r.role === "memory");
  const plotted = memory.filter((r) => !r.destructive);
  const destructiveArms = memory.filter((r) => r.destructive);
  const series = new Map();
  const allVals = [0];
  for (const r of plotted) {
    const pts = [];
    for (let n = 1; n <= 20; n++) {
      const v = roiFormulaAtN(r.Q, r.buildUsed, r.agent, n, base);
      pts.push(v);
      if (v != null) allVals.push(v);
    }
    series.set(r.arm, pts);
  }
  let lo = Math.min(...allVals), hi = Math.max(...allVals);
  if (!plotted.length) { lo = -0.1; hi = 0.1; }
  else if (!(hi > lo)) { hi = lo + 1; }
  const pad = (hi - lo) * 0.08;
  lo -= pad; hi += pad;
  const W = 760, H = 440, mg = { l: 66, r: 132, t: 20, b: 52 };
  const iw = W - mg.l - mg.r, ih = H - mg.t - mg.b;
  const X = (n) => mg.l + ((n - 1) / 19) * iw;
  const Y = (v) => mg.t + ih - ((v - lo) / (hi - lo)) * ih;
  const N = state.horizon;
  const inRange = N >= 1 && N <= 20;
  let s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="ROI curves for 1 to 20 reuses at λ=' + fmtLambda(state.lambdaErr) + ', k=' + fmtK(state.agentPrice) + '×, ' + plotted.length + ' non-destructive memory arms plotted; baseline raw_history is 0%">';
  for (const gy of niceTicks(lo, hi)) {
    const y = Y(gy);
    s += '<line class="gridline" x1="' + mg.l + '" y1="' + y.toFixed(1) + '" x2="' + (W - mg.r) + '" y2="' + y.toFixed(1) + '"/>' +
      '<text class="axis-label" x="' + (mg.l - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end">' + esc(fmtTickPct(gy)) + "</text>";
  }
  for (const gx of [1, 5, 10, 15, 20]) {
    s += '<line class="gridline" x1="' + X(gx).toFixed(1) + '" y1="' + mg.t + '" x2="' + X(gx).toFixed(1) + '" y2="' + (mg.t + ih) + '"/>' +
      '<text class="axis-label" x="' + X(gx).toFixed(1) + '" y="' + (H - mg.b + 18) + '" text-anchor="middle">' + gx + "</text>";
  }
  s += '<text class="axis-title" x="' + (mg.l + iw / 2) + '" y="' + (H - 8) + '" text-anchor="middle">Reuses of the built memory (N)</text>';
  s += '<text class="axis-title" transform="rotate(-90 18 ' + (mg.t + ih / 2) + ')" x="18" y="' + (mg.t + ih / 2) + '" text-anchor="middle">ROI vs raw_history</text>';
  const y0 = Y(0);
  s += '<line class="zero-line" x1="' + mg.l + '" y1="' + y0.toFixed(1) + '" x2="' + (W - mg.r) + '" y2="' + y0.toFixed(1) + '"/>' +
    '<text class="axis-label" x="' + (mg.l + 6) + '" y="' + (y0 - 7).toFixed(1) + '">baseline 0%</text>';
  if (inRange) {
    s += '<line class="now-line" x1="' + X(N).toFixed(1) + '" y1="' + mg.t + '" x2="' + X(N).toFixed(1) + '" y2="' + (mg.t + ih) + '"/>' +
      '<text class="axis-label" x="' + (X(N) + 5).toFixed(1) + '" y="' + (mg.t + 12).toFixed(1) + '">N=' + N + "</text>";
  }
  // Curves (non-destructive series only at the current λ).
  for (const r of plotted) {
    const pts = series.get(r.arm);
    const d = pts.map((v, i) => (i === 0 ? "M " : " L ") + X(i + 1).toFixed(1) + " " + Y(v).toFixed(1)).join("");
    s += '<path d="' + d + '" fill="none" stroke-width="2" stroke-linejoin="round" class="svg-stroke" style="' + armStyle(r) + '"/>';
  }
  // Focusable points at the current horizon.
  if (inRange) {
    for (const r of plotted) {
      const v = roiFormulaAtN(r.Q, r.buildUsed, r.agent, N, base);
      if (v == null) continue;
      const x = X(N), y = Y(v);
      const label = r.arm + ": ROI at " + N + " reuses, λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×, " + fmtROIValue(v) + ", Q " + fmtQ(r.Q);
      let shape;
      if (isBuiltin(r.arm)) {
        const pts = x.toFixed(1) + "," + (y - 6).toFixed(1) + " " + (x + 6).toFixed(1) + "," + y.toFixed(1) + " " +
          x.toFixed(1) + "," + (y + 6).toFixed(1) + " " + (x - 6).toFixed(1) + "," + y.toFixed(1);
        shape = '<polygon class="svg-fill" points="' + pts + '" style="stroke:var(--surface);stroke-width:1.2"/>';
      } else {
        shape = '<circle class="svg-fill" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="4.5" style="stroke:var(--surface);stroke-width:1.2"/>';
      }
      s += '<g class="pt" tabindex="0" role="img" aria-label="' + esc(label) + '" data-arm="' + esc(r.arm) +
        '" data-tip="' + esc(roiTip(r)) + '" style="' + armStyle(r) + '">' +
        '<circle class="focus-ring" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="11"/>' + shape + "</g>";
    }
  }
  // End labels with anti-collision (min 11px step, sorted by Y).
  const labels = plotted.map((r) => {
    const yEnd = Y(roiFormulaAtN(r.Q, r.buildUsed, r.agent, 20, base));
    return { arm: r.arm, hue: r.hue, y: yEnd, adj: yEnd };
  }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) {
    if (labels[i].adj < labels[i - 1].adj + 11) labels[i].adj = labels[i - 1].adj + 11;
  }
  const maxY = mg.t + ih - 2;
  if (labels.length && labels[labels.length - 1].adj > maxY) {
    labels[labels.length - 1].adj = maxY;
    for (let i = labels.length - 2; i >= 0; i--) {
      if (labels[i].adj > labels[i + 1].adj - 11) labels[i].adj = labels[i + 1].adj - 11;
    }
  }
  for (const L of labels) {
    const lx = W - mg.r + 10;
    if (Math.abs(L.adj - L.y) > 1.5) {
      s += '<line class="curve-leader" x1="' + (W - mg.r + 1).toFixed(1) + '" y1="' + L.y.toFixed(1) +
        '" x2="' + (lx - 4).toFixed(1) + '" y2="' + L.adj.toFixed(1) + '"/>';
    }
    s += '<text class="curve-label" x="' + lx + '" y="' + (L.adj + 4).toFixed(1) + '">' + esc(L.arm) + "</text>";
  }
  s += "</svg>";
  wrap.innerHTML = s;
  const destText = destructiveArms.length
    ? " Not plotted at λ=" + fmtLambda(state.lambdaErr) + " (Q ≤ 0): " +
      destructiveArms.map((r) => r.arm + " (Q " + fmtQ(r.Q) + ")").join(", ") + "."
    : " All 13 memory arms are non-destructive at λ=" + fmtLambda(state.lambdaErr) + ".";
  note.textContent = "Lines are ROI(N) at λ=" + fmtLambda(state.lambdaErr) + " and agent price × k=" + fmtK(state.agentPrice) +
    "× for N = 1…20 reuses of the " +
    plotted.length + " non-destructive memory arms; raw_history is the 0% line and no_memory (calibration) has no curve." + destText + " " +
    (inRange ? "The dashed marker is the current horizon N = " + N + "." : "Current N outside chart range — no marker is drawn.");
}

/* ---------- table ---------- */
const SORT_KEYS = {
  rank: (r) => r.rank,
  arm: (r) => r.arm,
  correct: (r) => r.P,
  wrong: (r) => r.W,
  unknown: (r) => r.U,
  manual: (r) => r.P,   // alias of correct
  build: (r) => r.buildUsed,
  agent: (r) => r.agent,
  total: (r) => r.total,
  nstar: (r) => r.nstarForSort,
  roi: (r) => r.roiForSort,
};
function getSortValue(row, key) {
  const get = SORT_KEYS[key];
  return get ? get(row) : row.rank;
}
function sortArms(rows) {
  const dir = state.sortDir;
  return rows.slice().sort((a, b) => {
    const va = getSortValue(a, state.sortKey), vb = getSortValue(b, state.sortKey);
    if (va == null && vb == null) return (a.rank || 0) - (b.rank || 0);
    if (va == null) return 1;
    if (vb == null) return -1;
    let c = 0;
    if (va !== vb) c = typeof va === "string" ? va.localeCompare(vb) : va - vb;
    if (c === 0) c = (a.rank || 0) - (b.rank || 0);
    return c * dir;
  });
}
function detailHtml(row) {
  const m = meta(row.arm);
  let cards = "";
  for (let i = 0; i < row.repeats; i++) {
    const o = row.perRepeatOutcomes[i] || {};
    const cor = o.correct;
    const b = row.perRepeatBuild[i];
    const a = row.perRepeatAgent[i];
    const t = row.perRepeatTotal[i];
    const buildLine = row.buildReported == null
      ? fmtMoney(b) + " (not metered)"
      : fmtMoney(b);
    cards += '<div class="repeat-card"><strong>Repeat ' + (i + 1) + "</strong>" +
      '<div class="sub">' + esc(fmt1(cor)) + " correct · " + esc(fmt1(o.wrong)) + " wrong · " +
      esc(fmt1(o.unknown)) + " unknown / " + row.F + '</div>' +
      '<div class="mini-track"><div class="mini-fill" style="' + armStyle(row) + ";width:" +
      (cor == null ? 0 : Math.max(0, (cor / row.F) * 100)).toFixed(1) + '%"></div></div>' +
      "<div>C_build: " + esc(buildLine) + "</div>" +
      "<div>C_agent(k): " + esc(fmtMoney(a)) + "</div>" +
      "<div>C_total(k): " + esc(fmtMoney(t)) + "</div></div>";
  }
  let links = "";
  if (m.doc) links += '<a href="' + GH + "/blob/main/docs/" + esc(m.doc) + '.md" target="_blank" rel="noopener">docs/' + esc(m.doc) + ".md ↗</a>";
  if (m.hasConfig) links += '<a href="' + GH + "/blob/main/configs/" + esc(row.arm) + '.json" target="_blank" rel="noopener">configs/' + esc(row.arm) + ".json ↗</a>";
  const roiDetail = row.destructive
    ? "≤ −100% (" + fmtROI(row) + ")"
    : fmtROI(row);
  const destNote = row.destructive ? ' · <strong class="destructive">destructive (Q ≤ 0)</strong>' : "";
  return '<div class="detail-card">' +
    '<h4>' + markerHtml(row) +
    '<span class="arm-id">' + esc(row.arm) + "</span>" +
    '<span class="arm-badge" style="' + armStyle(row) + '">' + esc(m.group) + " · " + esc(m.kindLabel) + "</span></h4>" +
    '<p class="small" style="margin:0">' + esc(m.blurb) + " · ROI rank " + row.rank + " · " + esc(row.memoryStatusFull) + "</p>" +
    '<p class="small" style="margin:10px 0 0">Correct <strong>' + esc(fmt1(row.P)) +
    "</strong> · Wrong <strong>" + esc(fmt1(row.W)) + "</strong> · Unknown <strong>" + esc(fmt1(row.U)) +
    "</strong> · Q <strong>" + esc(fmtQ(row.Q)) + "</strong> · λ*@" + state.horizon + " <strong>" +
    esc(fmtLambdaStar(row.lambdaStar)) + "</strong> · CPCF@" + state.horizon + " <strong>" + esc(fmtPerField(row.cpcfAtN)) +
    "</strong> · N* <strong>" + esc(fmtNStar(row)) + "</strong> · Δ$@" + state.horizon + " <strong>" +
    esc(fmtDeltaMoney(row.deltaAtN)) + "</strong> · ROI@" + state.horizon + ", λ=" + fmtLambda(state.lambdaErr) +
    ", k=" + fmtK(state.agentPrice) + "× <strong>" + esc(roiDetail) + "</strong>" + destNote +
    " · C_agent vs raw_history <strong>" + esc(fmtRatio(row.agentVsRaw)) +
    "</strong> · Δ vs raw_history <strong>" + esc(fmtSignedFields(row.correctVsRaw)) + "</strong></p>" +
    '<p class="small" style="margin:8px 0 0">Per-repeat build/agent/total are a derived spread, normalized to the snapshot means — not a separate bill.</p>' +
    '<div class="repeats">' + cards + "</div>" +
    (links ? '<div class="detail-links">' + links + "</div>" : "") +
    "</div>";
}
function renderTable() {
  const tbody = document.getElementById("board-body");
  const rows = sortArms(visibleRows());
  const memoryTotal = state.rows.filter((r) => r.role === "memory").length;
  document.getElementById("board-count").textContent =
    "Showing " + rows.length + " of " + memoryTotal + " memory arms" +
    (state.filter === "all" ? "" : " (" + state.filter + ")") +
    " · sorted by " + state.sortKey + (state.sortDir === 1 ? " ascending" : " descending") +
    " · ROI rank at N = " + state.horizon + ", λ = " + fmtLambda(state.lambdaErr) +
    ", agent price × = " + fmtK(state.agentPrice) + "×.";
  tbody.innerHTML = rows.map((r) => {
    const m = meta(r.arm);
    const expanded = state.expanded.has(r.arm);
    const rangeText = fmtRangeFields(r.correctRange[0], r.correctRange[1]);
    let row = '<tr class="arm-row" style="' + armStyle(r) + '">' +
      '<td class="mono">' + r.rank + "</td>" +
      '<td><div class="arm-cell">' +
      '<button type="button" class="expand-btn" data-expand="' + esc(r.arm) + '" aria-expanded="' + expanded +
      '" aria-label="' + (expanded ? "Hide" : "Show") + " details for " + esc(r.arm) + '">' +
      markerHtml(r) +
      '<span class="arm-id">' + esc(r.arm) + '</span><span aria-hidden="true">' + (expanded ? "▾" : "▸") + "</span></button>" +
      '<span class="arm-badge">' + esc(m.group) + " · " + esc(m.kindLabel) + "</span></div></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(r.P)) + " · " + esc(fmtPct(r.A)) +
      '</span><span class="sub range">' + esc(rangeText) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(r.W)) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(r.U)) + "</span></td>" +
      "<td title=\"" + esc(r.memoryStatusFull) + "\"><span class=\"num-main\">" +
      (r.buildReported == null ? "—" : esc(fmtMoney(r.buildReported))) +
      '</span><span class="sub">' + esc(r.memoryStatusShort) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmtMoney(r.agent)) +
      '</span><span class="sub">' + esc(fmtRatio(r.agentVsRaw)) + " raw_history</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmtMoney(r.total)) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmtNStar(r)) + "</span></td>" +
      "<td><span class=\"num-main" + (r.destructive ? " destructive" : "") + "\">" +
      esc(r.destructive ? "≤ −100%" : fmtROI(r)) + "</span>" +
      (r.destructive ? '<span class="sub">destructive</span>' : "") +
      '<span class="sub">Δ$@' + state.horizon + ": " +
      esc(fmtDeltaMoney(r.deltaAtN)) + "</span></td></tr>";
    if (expanded) {
      row += '<tr class="detail-row" style="' + armStyle(r) + '" id="detail-' + esc(r.arm) + '"><td colspan="10">' +
        detailHtml(r) + "</td></tr>";
    }
    return row;
  }).join("");
}
function updateSortHeaders() {
  document.querySelectorAll("#board-table thead th[data-sort]").forEach((th) => {
    const active = th.getAttribute("data-sort") === state.sortKey;
    if (active) th.setAttribute("aria-sort", state.sortDir === 1 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
    const arrow = th.querySelector(".sort-arrow");
    if (arrow) arrow.textContent = active ? (state.sortDir === 1 ? "▲" : "▼") : "";
  });
}

/* ---------- view CSV ---------- */
function csvCell(v) {
  const s = v == null ? "" : String(v);
  return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}
function downloadViewCsv() {
  const rows = sortArms(visibleRows());
  const header = ["rank_roi", "arm", "group", "correct_mean", "wrong_mean", "unknown_mean",
    "q_effective_fields", "lambda_error", "horizon_n", "c_build_usd_used", "c_build_usd_reported",
    "c_agent_usd_mean", "c_total_usd", "n_star", "roi_at_n", "delta_usd_at_n", "cpcf_at_n",
    "lambda_star_at_n", "destructive",
    "agent_price_multiplier", "agent_vs_raw_history", "correct_vs_raw_history",
    "correct_min", "correct_max", "c_build_per_repeat_min", "c_build_per_repeat_max",
    "c_agent_per_repeat_min", "c_agent_per_repeat_max", "c_total_per_repeat_min", "c_total_per_repeat_max"];
  const lines = [header.join(",")];
  for (const r of rows) {
    const nstar = r.nstarKind === "value" ? r.nstarValue : r.nstarKind;
    lines.push([
      r.rank, r.arm, r.group, r.P, r.W, r.U, r.Q, state.lambdaErr, state.horizon,
      r.buildUsed, r.buildReported == null ? "" : r.buildReported,
      r.agent, r.total, nstar,
      r.roi == null ? "" : r.roi, r.deltaAtN, r.cpcfAtN == null ? "" : r.cpcfAtN,
      r.lambdaStar == null ? "" : r.lambdaStar, r.destructive ? "true" : "false",
      state.agentPrice, r.agentVsRaw, r.correctVsRaw,
      r.correctRange[0], r.correctRange[1],
      r.buildRange[0], r.buildRange[1],
      r.agentRange[0], r.agentRange[1],
      r.totalRange[0], r.totalRange[1],
    ].map(csvCell).join(","));
  }
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  const safeK = String(state.agentPrice).replace(/[^0-9A-Za-z._-]/g, "_");
  a.download = "memroi-roi-at-n" + state.horizon + "-lambda" + state.lambdaErr + "-agentx" + safeK + ".csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- unified dynamic render ---------- */
function renderDynamic() {
  if (!state.data) return;
  renderReferences(state.rows);
  renderRoiBars(visibleRows());
  renderPerformance(state.rows);
  renderCostTable(state.rows);
  renderCostStack(state.rows);
  renderRoiCurves(state.rows);
  renderTable();
}

/* ---------- horizon controls ---------- */
function syncHorizonControls(opts) {
  const o = opts || {};
  const input = document.getElementById("horizon-n");
  if (o.updateInput !== false && input) input.value = String(state.horizon);
  if (o.updateInput !== false && input) input.removeAttribute("aria-invalid");
  document.querySelectorAll("[data-horizon-preset]").forEach((btn) => {
    const pressed = o.syncPresets !== false && Number(btn.getAttribute("data-horizon-preset")) === state.horizon;
    btn.setAttribute("aria-pressed", String(pressed));
  });
}
function applyHorizon(n, opts) {
  const o = opts || {};
  state.horizon = n;
  try { localStorage.setItem("memroi-roi-n", String(n)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncHorizonControls(o);
}
function revertHorizonInput() {
  const input = document.getElementById("horizon-n");
  if (input) {
    input.value = String(state.horizon);
    input.removeAttribute("aria-invalid");
  }
}
function syncLambdaControls(opts) {
  const o = opts || {};
  const input = document.getElementById("error-penalty-lambda");
  if (o.updateInput !== false && input) input.value = String(state.lambdaErr);
  if (o.updateInput !== false && input) input.removeAttribute("aria-invalid");
  document.querySelectorAll("[data-lambda-preset]").forEach((btn) => {
    const pressed = o.syncPresets !== false && Number(btn.getAttribute("data-lambda-preset")) === state.lambdaErr;
    btn.setAttribute("aria-pressed", String(pressed));
  });
}
function applyLambda(lam, opts) {
  const o = opts || {};
  state.lambdaErr = lam;
  try { localStorage.setItem("memroi-roi-lambda", String(lam)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncLambdaControls(o);
}
function revertLambdaInput() {
  const input = document.getElementById("error-penalty-lambda");
  if (input) {
    input.value = String(state.lambdaErr);
    input.removeAttribute("aria-invalid");
  }
}
function syncAgentControls(opts) {
  const o = opts || {};
  const input = document.getElementById("agent-price");
  if (o.updateInput !== false && input) input.value = fmtK(state.agentPrice);
  if (o.updateInput !== false && input) input.removeAttribute("aria-invalid");
  document.querySelectorAll("[data-agent-preset]").forEach((btn) => {
    const preset = Number(btn.getAttribute("data-agent-preset"));
    const pressed = o.syncPresets !== false && Math.abs(preset - state.agentPrice) < 1e-9;
    btn.setAttribute("aria-pressed", String(pressed));
  });
}
function applyAgentPrice(k, opts) {
  const o = opts || {};
  state.agentPrice = k;
  try { localStorage.setItem("memroi-agent-price", String(k)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncAgentControls(o);
}
function revertAgentInput() {
  const input = document.getElementById("agent-price");
  if (input) {
    input.value = fmtK(state.agentPrice);
    input.removeAttribute("aria-invalid");
  }
}

/* ---------- controls ---------- */
function wireSegmented(attr, onChange) {
  document.querySelectorAll("[data-" + attr + "]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-" + attr + "]").forEach((b) => b.setAttribute("aria-pressed", "false"));
      btn.setAttribute("aria-pressed", "true");
      onChange(btn.getAttribute("data-" + attr));
    });
  });
}
function syncThemeBtn() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  const btn = document.getElementById("theme-toggle");
  document.getElementById("theme-toggle-label").textContent = isLight ? "☾ Dark" : "☀ Light";
  btn.setAttribute("aria-pressed", String(isLight));
  btn.setAttribute("aria-label", isLight ? "Switch to dark theme" : "Switch to light theme");
}
function initControls() {
  wireSegmented("filter", (v) => {
    state.filter = v;
    if (state.data) { renderRoiBars(visibleRows()); renderTable(); }
  });
  wireSegmented("horizon-preset", (v) => {
    const n = clampHorizon(v);
    if (n != null) applyHorizon(n, {});
  });
  const input = document.getElementById("horizon-n");
  input.addEventListener("input", () => {
    const n = clampHorizon(input.value);
    if (n == null) { input.setAttribute("aria-invalid", "true"); return; }
    input.removeAttribute("aria-invalid");
    applyHorizon(n, { updateInput: false });
  });
  input.addEventListener("change", () => {
    if (clampHorizon(input.value) == null) revertHorizonInput();
    else syncHorizonControls({ updateInput: false });
  });
  input.addEventListener("blur", () => {
    if (clampHorizon(input.value) == null) revertHorizonInput();
  });
  wireSegmented("lambda-preset", (v) => {
    const lam = clampLambda(v);
    if (lam != null) applyLambda(lam, {});
  });
  const lambdaInput = document.getElementById("error-penalty-lambda");
  lambdaInput.addEventListener("input", () => {
    const lam = clampLambda(lambdaInput.value);
    if (lam == null) { lambdaInput.setAttribute("aria-invalid", "true"); return; }
    lambdaInput.removeAttribute("aria-invalid");
    applyLambda(lam, { updateInput: false });
  });
  lambdaInput.addEventListener("change", () => {
    if (clampLambda(lambdaInput.value) == null) revertLambdaInput();
    else syncLambdaControls({ updateInput: false });
  });
  lambdaInput.addEventListener("blur", () => {
    if (clampLambda(lambdaInput.value) == null) revertLambdaInput();
  });
  wireSegmented("agent-preset", (v) => {
    const k = clampAgentPrice(v);
    if (k != null) applyAgentPrice(k, {});
  });
  const agentInput = document.getElementById("agent-price");
  agentInput.addEventListener("input", () => {
    const k = clampAgentPrice(agentInput.value);
    if (k == null) { agentInput.setAttribute("aria-invalid", "true"); return; }
    agentInput.removeAttribute("aria-invalid");
    applyAgentPrice(k, { updateInput: false });
  });
  agentInput.addEventListener("change", () => {
    if (clampAgentPrice(agentInput.value) == null) revertAgentInput();
    else syncAgentControls({ updateInput: false });
  });
  agentInput.addEventListener("blur", () => {
    if (clampAgentPrice(agentInput.value) == null) revertAgentInput();
  });
  document.getElementById("view-csv-btn").addEventListener("click", () => {
    if (state.data) downloadViewCsv();
  });
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("memroi-theme", next); } catch (e) { /* storage unavailable */ }
    syncThemeBtn();
  });
  syncThemeBtn();
  syncHorizonControls({});
  syncLambdaControls({});
  syncAgentControls({});
  document.querySelectorAll("[data-sortbtn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sortbtn");
      if (state.sortKey === key) state.sortDir = state.sortDir === 1 ? -1 : 1;
      else { state.sortKey = key; state.sortDir = 1; }
      updateSortHeaders();
      if (state.data) renderTable();
    });
  });
  document.getElementById("board-body").addEventListener("click", (e) => {
    const btn = e.target.closest ? e.target.closest("[data-expand]") : null;
    if (!btn || !state.data) return;
    const arm = btn.getAttribute("data-expand");
    if (state.expanded.has(arm)) state.expanded.delete(arm); else state.expanded.add(arm);
    renderTable();
    const again = document.querySelector('[data-expand="' + arm + '"]');
    if (again) again.focus();
  });
}

/* ---------- init ---------- */
/* Flat 15-segment color bar under the masthead: stable ARM_META order
   (decorative; never re-sorted by the current horizon). */
function renderColorbar(rows) {
  const names = Object.keys(ARM_META);
  if (rows) {
    for (const r of rows) {
      const name = typeof r === "string" ? r : r.arm;
      if (name && names.indexOf(name) === -1) names.push(name);
    }
  }
  document.getElementById("colorbar").innerHTML = names.map(
    (arm) => '<span class="cb-seg" style="' + armStyle(arm) + '"></span>').join("");
}
renderColorbar();
initControls();
updateSortHeaders();
function fetchJson(url, source) {
  return fetch(url)
    .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .catch((e) => { e.source = source; throw e; });
}
function showOutcomesError() {
  document.getElementById("field-outcomes-error").hidden = false;
}
Promise.all([
  fetchJson("data/leaderboard.json", "leaderboard"),
  fetchJson("data/field-outcomes.json", "outcomes"),
])
  .then(([d, fo]) => {
    const base = baselineOf(d);
    if (!base) { const e = new Error("missing baseline"); e.source = "leaderboard"; throw e; }
    state.data = d;
    state.base = base;
    let outcomes;
    try {
      outcomes = validateOutcomes(d, fo);
    } catch (e) {
      renderHero(d);
      showOutcomesError();
      return;
    }
    state.outcomes = outcomes;
    renderHero(d);
    refreshDerived();
    renderColorbar(state.rows);
    renderDynamic();
    syncHorizonControls({});
    syncLambdaControls({});
    syncAgentControls({});
  })
  .catch((e) => {
    if (e.source === "outcomes") {
      showOutcomesError();
      return;
    }
    document.getElementById("load-error").hidden = false;
    document.getElementById("sp-generated").textContent = "load failed — see dataset";
  });
